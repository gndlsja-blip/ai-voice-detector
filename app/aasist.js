// ============================================================
//  AI 탐지모델 (AASIST, clovaai/aasist · MIT 라이선스) 브라우저 추론
//  · 앞단(싱크 필터 + 합성곱 6단): aasist.wasm (WebAssembly SIMD, 가중치 포함)
//  · 뒷단(그래프 어텐션): 이 파일의 자바스크립트
//  · 입력: 16kHz 음성 64,600샘플(약 4초) → 출력: [합성 점수, 실제 점수]
//  · 학습 데이터: ASVspoof 2019 LA (영어, 스튜디오 녹음). 한국어·전화망 검증 전
//
//  AASIST 모델 구조와 가중치(aasist.wasm에 포함)의 원 저작권 고지:
//  Copyright (c) 2021-present NAVER Corp.
//
//  Permission is hereby granted, free of charge, to any person obtaining a copy
//  of this software and associated documentation files (the "Software"), to deal
//  in the Software without restriction, including without limitation the rights
//  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//  copies of the Software, and to permit persons to whom the Software is
//  furnished to do so, subject to the following conditions:
//
//  The above copyright notice and this permission notice shall be included in
//  all copies or substantial portions of the Software.
//
//  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
//  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//  THE SOFTWARE.
// ============================================================
(function (global) {
  'use strict';
  var NS = 64600;
  var ex = null, W = null, IDX = null, CFG = null, wptr = 0, loading = null;

  function load(base) {
    if (loading) return loading;
    base = base || '';
    loading = Promise.all([
      fetch(base + 'aasist.wasm').then(function (r) { if (!r.ok) throw new Error('aasist.wasm ' + r.status); return r.arrayBuffer(); }),
      fetch(base + 'aasist-weights.json').then(function (r) { if (!r.ok) throw new Error('index ' + r.status); return r.json(); })
    ]).then(function (res) {
      return WebAssembly.instantiate(res[0], {}).then(function (inst) {
        ex = inst.instance.exports; IDX = res[1].idx; CFG = res[1].cfg;
        // 가중치는 aasist.wasm 안에 데이터로 들어 있음 (앞단은 그 자리를 그대로 쓰고, 뒷단용으로 한 번 복사)
        wptr = ex.weights();
        W = new Float32Array(ex.memory.buffer, wptr, ex.nweights()).slice();
        return true;
      });
    });
    loading.catch(function () { loading = null; });
    return loading;
  }

  function t(name) { var e = IDX[name]; if (!e) throw new Error('weight ' + name); var n = 1; e[1].forEach(function (d) { n *= d; }); return W.subarray(e[0], e[0] + n); }
  function ptr(name) { var e = IDX[name]; return e ? wptr + e[0] * 4 : 0; }
  function shape(name) { return IDX[name][1]; }

  // ---------------------------------------------------------- 작은 행렬 연산 (행 우선 Float32Array)
  function linear(x, N, din, pre) {           // pre.weight [out][din], pre.bias
    var w = t(pre + '.weight'), b = t(pre + '.bias'), dout = b.length, y = new Float32Array(N * dout);
    for (var i = 0; i < N; i++) for (var o = 0; o < dout; o++) {
      var s = b[o], xo = i * din, wo = o * din;
      for (var k = 0; k < din; k++) s += x[xo + k] * w[wo + k];
      y[i * dout + o] = s;
    }
    return y;
  }
  var SA = 1.6732632423543772, SS = 1.0507009873554805;
  function bnSelu(x, d, pre) {
    var s = t(pre + '.s'), b = t(pre + '.b');
    for (var i = 0; i < x.length; i++) { var v = x[i] * s[i % d] + b[i % d]; x[i] = v > 0 ? SS * v : SS * SA * (Math.exp(v) - 1); }
    return x;
  }
  function add(a, b) { for (var i = 0; i < a.length; i++) a[i] += b[i]; return a; }
  // 노드 쌍 곱 → tanh(att_proj) → 가중치 벡터와 내적 → (온도) → j 방향 softmax
  function attention(x, N, d, projName, wOf, temp) {
    var pw = t(projName + '.weight'), pb = t(projName + '.bias'), dout = pb.length;
    var att = new Float32Array(N * N), pair = new Float32Array(d);
    for (var i = 0; i < N; i++) for (var j = 0; j < N; j++) {
      for (var k = 0; k < d; k++) pair[k] = x[i * d + k] * x[j * d + k];
      var aw = wOf(i, j), s = 0;
      for (var o = 0; o < dout; o++) {
        var z = pb[o], wo = o * d;
        for (k = 0; k < d; k++) z += pair[k] * pw[wo + k];
        s += Math.tanh(z) * aw[o];
      }
      att[i * N + j] = s / temp;
    }
    for (i = 0; i < N; i++) softmax(att, i * N, N, 1);
    return att;
  }
  function softmax(a, off, n, stride) {
    var mx = -Infinity, i, s = 0;
    for (i = 0; i < n; i++) if (a[off + i * stride] > mx) mx = a[off + i * stride];
    for (i = 0; i < n; i++) { var e = Math.exp(a[off + i * stride] - mx); a[off + i * stride] = e; s += e; }
    for (i = 0; i < n; i++) a[off + i * stride] /= s;
  }
  function matmulAtt(att, x, N, d) {            // (N×N)·(N×d)
    var y = new Float32Array(N * d);
    for (var i = 0; i < N; i++) for (var j = 0; j < N; j++) {
      var a = att[i * N + j]; if (!a) continue;
      for (var k = 0; k < d; k++) y[i * d + k] += a * x[j * d + k];
    }
    return y;
  }

  function gat(x, N, d, pre, temp) {
    var aw = t(pre + '.att_weight');
    var att = attention(x, N, d, pre + '.att_proj', function () { return aw; }, temp);
    var out = add(linear(matmulAtt(att, x, N, d), N, d, pre + '.proj_with_att'), linear(x, N, d, pre + '.proj_without_att'));
    return bnSelu(out, t(pre + '.proj_with_att.bias').length, pre + '.bn');
  }
  function pool(h, N, d, pre, k) {
    var w = t(pre + '.proj.weight'), b = t(pre + '.proj.bias')[0], sc = new Float64Array(N);
    for (var i = 0; i < N; i++) { var s = b; for (var q = 0; q < d; q++) s += h[i * d + q] * w[q]; sc[i] = 1 / (1 + Math.exp(-s)); }
    var n = Math.max(Math.floor(N * k), 1);
    var order = []; for (i = 0; i < N; i++) order.push(i);
    order.sort(function (a, c) { return sc[c] - sc[a] || a - c; });
    var y = new Float32Array(n * d);
    for (i = 0; i < n; i++) { var src = order[i]; for (q = 0; q < d; q++) y[i * d + q] = h[src * d + q] * sc[src]; }
    return { h: y, N: n };
  }
  function htrg(x1, N1, x2, N2, master, din, pre, temp) {
    var a = linear(x1, N1, din, pre + '.proj_type1'), b = linear(x2, N2, din, pre + '.proj_type2');
    var N = N1 + N2, x = new Float32Array(N * din); x.set(a); x.set(b, N1 * din);
    var w11 = t(pre + '.att_weight11'), w22 = t(pre + '.att_weight22'), w12 = t(pre + '.att_weight12');
    var att = attention(x, N, din, pre + '.att_proj', function (i, j) {
      return (i < N1 && j < N1) ? w11 : ((i >= N1 && j >= N1) ? w22 : w12);
    }, temp);
    // 마스터 노드 갱신
    var pm = t(pre + '.att_projM.weight'), pmb = t(pre + '.att_projM.bias'), wM = t(pre + '.att_weightM'), dout = pmb.length;
    var am = new Float32Array(N);
    for (var i = 0; i < N; i++) {
      var s = 0;
      for (var o = 0; o < dout; o++) {
        var z = pmb[o];
        for (var k = 0; k < din; k++) z += x[i * din + k] * master[k] * pm[o * din + k];
        s += Math.tanh(z) * wM[o];
      }
      am[i] = s / temp;
    }
    softmax(am, 0, N, 1);
    var agg = new Float32Array(din);
    for (i = 0; i < N; i++) for (k = 0; k < din; k++) agg[k] += am[i] * x[i * din + k];
    var newMaster = add(linear(agg, 1, din, pre + '.proj_with_attM'), linear(master, 1, din, pre + '.proj_without_attM'));
    var out = add(linear(matmulAtt(att, x, N, din), N, din, pre + '.proj_with_att'), linear(x, N, din, pre + '.proj_without_att'));
    bnSelu(out, dout, pre + '.bn');
    return { a: out.subarray(0, N1 * dout), b: out.subarray(N1 * dout), m: newMaster };
  }

  // ---------------------------------------------------------- 전체 추론
  function infer(wav) {
    if (!ex) throw new Error('모델이 로드되지 않았습니다.');
    if (wav.length !== NS) throw new Error('입력 길이는 64600샘플이어야 합니다.');
    var m0 = ex.mark();
    var xp = ex.alloc(NS + 1024);
    var mem = function () { return new Float32Array(ex.memory.buffer); };
    var M = mem(); M.fill(0, xp >> 2, (xp >> 2) + NS + 1024); M.set(wav, xp >> 2);
    // 싱크 필터를 4의 배수(72개)로 0 채움
    var sp = ex.alloc(72 * 129); M = mem(); M.fill(0, sp >> 2, (sp >> 2) + 72 * 129); M.set(t('sinc'), sp >> 2);
    var fbn = t('fbn');
    var H = 23, Wd = Math.floor((NS - 128) / 3);
    var cur = ex.alloc(H * Wd);
    ex.front(xp, sp, fbn[0], fbn[1], cur);
    var C = 1;
    for (var i = 0; i < 6; i++) {
      var p = 'e' + i + '.', Cout = shape(p + 'c1.w')[0];
      var nxt = ex.alloc(Cout * H * Math.floor(Wd / 3));
      if (!nxt) throw new Error('메모리 부족');
      ex.block(cur, C, H, Wd, ptr(p + 'c1.w'), ptr(p + 'c1.b'), ptr(p + 'bn2.s'), ptr(p + 'bn2.b'),
        ptr(p + 'c2.w'), ptr(p + 'c2.b'), ptr(p + 'ds.w'), ptr(p + 'ds.b'), Cout, nxt);
      cur = nxt; C = Cout; Wd = Math.floor(Wd / 3);
    }
    var e = new Float32Array(ex.memory.buffer, cur, C * H * Wd).slice();
    ex.reset(m0);

    var D = C, k, h, w, c;
    var eS = new Float32Array(H * D), eT = new Float32Array(Wd * D), pos = t('pos_S');
    for (c = 0; c < D; c++) for (h = 0; h < H; h++) for (w = 0; w < Wd; w++) {
      var v = Math.abs(e[(c * H + h) * Wd + w]);
      if (v > eS[h * D + c]) eS[h * D + c] = v;
      if (v > eT[w * D + c]) eT[w * D + c] = v;
    }
    for (k = 0; k < eS.length; k++) eS[k] += pos[k];
    var pr = CFG.pool_ratios, tp = CFG.temperatures, g0 = CFG.gat_dims[0], g1 = CFG.gat_dims[1];
    var S = pool(gat(eS, H, D, 'GAT_layer_S', tp[0]), H, g0, 'pool_S', pr[0]);
    var T = pool(gat(eT, Wd, D, 'GAT_layer_T', tp[1]), Wd, g0, 'pool_T', pr[1]);

    function branch(n1, n2, masterName, hS, hT, n3) {
      var r = htrg(T.h, T.N, S.h, S.N, t(masterName), g0, 'HtrgGAT_layer_ST' + n1, tp[2]);
      var s1 = pool(r.b, S.N, g1, 'pool_' + hS, pr[2]), t1 = pool(r.a, T.N, g1, 'pool_' + hT, pr[2]);
      var r2 = htrg(t1.h, t1.N, s1.h, s1.N, r.m, g1, 'HtrgGAT_layer_ST' + n2, tp[2]);
      return { T: add(t1.h, r2.a), TN: t1.N, S: add(s1.h, r2.b), SN: s1.N, m: add(r.m, r2.m) };
    }
    var b1 = branch('11', '12', 'master1', 'hS1', 'hT1'), b2 = branch('21', '22', 'master2', 'hS2', 'hT2');
    function mx(a, b) { var y = new Float32Array(a.length); for (var i = 0; i < a.length; i++) y[i] = a[i] > b[i] ? a[i] : b[i]; return y; }
    var oT = mx(b1.T, b2.T), oS = mx(b1.S, b2.S), ms = mx(b1.m, b2.m);
    function stat(x, N) {
      var amax = new Float32Array(g1), avg = new Float32Array(g1);
      for (var i = 0; i < N; i++) for (var q = 0; q < g1; q++) { var v = x[i * g1 + q]; if (Math.abs(v) > amax[q]) amax[q] = Math.abs(v); avg[q] += v / N; }
      return [amax, avg];
    }
    var st = stat(oT, b1.TN), ss = stat(oS, b1.SN), hid = new Float32Array(5 * g1);
    hid.set(st[0], 0); hid.set(st[1], g1); hid.set(ss[0], 2 * g1); hid.set(ss[1], 3 * g1); hid.set(ms, 4 * g1);
    var logits = linear(hid, 1, 5 * g1, 'out_layer');
    var a = logits[0], b = logits[1], m = Math.max(a, b);
    var pSpoof = Math.exp(a - m) / (Math.exp(a - m) + Math.exp(b - m));
    return { logits: [a, b], pSpoof: pSpoof };
  }

  // ---------------------------------------------------------- 16kHz 변환 (창 함수 싱크 보간 · 앤티에일리어싱)
  // x의 [from, from+lenOut/r) 구간만 변환. r = 16000 / sr
  function resample16k(x, sr, from, lenOut) {
    var r = 16000 / sr, y = new Float32Array(lenOut);
    if (sr === 16000) { y.set(x.subarray(from, Math.min(x.length, from + lenOut))); return y; }
    var fc = 0.5 * Math.min(1, r) * 0.94, ZC = 10, half = ZC / (2 * fc), SUB = 256;
    var nTab = Math.ceil(half * SUB) + 2, tab = new Float32Array(nTab);
    for (var i = 0; i < nTab; i++) {
      var u = i / SUB, s = u === 0 ? 1 : Math.sin(2 * Math.PI * fc * u) / (2 * Math.PI * fc * u);
      var wv = u >= half ? 0 : 0.42 + 0.5 * Math.cos(Math.PI * u / half) + 0.08 * Math.cos(2 * Math.PI * u / half);
      tab[i] = 2 * fc * s * wv;
    }
    var hw = Math.ceil(half);
    for (var n = 0; n < lenOut; n++) {
      var tpos = from + n / r, c = Math.floor(tpos), acc = 0;
      for (var k = c - hw; k <= c + hw + 1; k++) {
        if (k < 0 || k >= x.length) continue;
        var d = Math.abs(tpos - k) * SUB, di = d | 0;
        if (di + 1 >= nTab) continue;
        acc += x[k] * (tab[di] + (tab[di + 1] - tab[di]) * (d - di));
      }
      y[n] = acc;
    }
    return y;
  }

  // 발화 시작점부터 4초 구간을 최대 maxWin개 잘라 평균 P(합성)을 냄. 짧으면 원본 학습 방식대로 반복해 채움
  function scoreAudio(x, sr, startSec, maxWin) {
    maxWin = maxWin || 3;
    var t0 = Date.now(), from = Math.max(0, Math.floor((startSec - 0.3) * sr));
    var avail16 = Math.floor((x.length - from) * 16000 / sr);
    if (avail16 < 16000) throw new Error('음성이 너무 짧습니다(1초 이상 필요).');
    var nWin = Math.max(1, Math.min(maxWin, Math.floor(avail16 / NS)));
    var len = Math.min(avail16, nWin * NS), y = resample16k(x, sr, from, len), ps = [];
    for (var w = 0; w < nWin; w++) {
      var seg;
      if (len >= (w + 1) * NS) seg = y.subarray(w * NS, (w + 1) * NS);
      else { seg = new Float32Array(NS); for (var i = 0; i < NS; i++) seg[i] = y[i % len]; }
      ps.push(infer(seg).pSpoof);
    }
    var mean = ps.reduce(function (a, b) { return a + b; }, 0) / ps.length;
    return { pSpoof: mean, windows: ps, coveredSec: Math.min(len, nWin * NS) / 16000, ms: Date.now() - t0 };
  }

  global.AASIST = { load: load, infer: infer, scoreAudio: scoreAudio, resample16k: resample16k, NS: NS, ready: function () { return !!ex; } };
})(typeof window !== 'undefined' ? window : self);
