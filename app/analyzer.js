// ============================================================
//  AI 발신자 음성 판별 - 분석 엔진 (데스크톱판 AiVoiceDetector.cs 와 동일 로직)
//  판별 기준: L .15 / A .20 / D .30 / P .15 / C .20 신뢰도 가중 융합
//  AI >= 0.55 -> 음성AI 챗봇, 사람 < 0.35 -> 상담사, 그 사이 회색지대
// ============================================================
(function (global) {
  'use strict';

  var T_AI = 0.55, T_HUMAN = 0.35;
  // 판정 가능 조건: 발화 2초 이상 + 근거가 있는 판별 방법 2개 이상 + 근거량 0.15 이상
  //   (기존 '근거량 0.30' 고정 기준은 탐지모델·쉼 분석이 기권하면 거의 모든 파일을 판정 보류로 만들었음)
  var MIN_EVIDENCE = 0.15, MIN_MODULES = 2, MIN_SPEECH_SEC = 2.0;

  var MOD = {
    L: { name: '청취기반 판별', w: 0.15 },
    A: { name: '신호 음향 분석', w: 0.20 },
    D: { name: 'AI 탐지모델', w: 0.30 },
    P: { name: '출처 증명', w: 0.15 },
    C: { name: '절차맥락 검증', w: 0.20 }
  };

  var META_KW = ['text-to-speech', 'text to speech', 'tts', 'sapi', 'microsoft speech', 'polly', 'elevenlabs',
    'synthes', 'typecast', 'clova', 'wavenet', 'xtts', 'coqui', 'speechify', 'resemble', 'vall-e', 'bark'];

  // ---------------------------------------------------------- WAV 읽기
  // 반환: {samples(Float32Array mono), sampleRate, channels, bits, meta(string), totalSec, truncated} / WAV가 아니면 null
  // maxSec: 앞부분만 변환 (분석은 앞 60초만 쓰므로 긴 파일 전체를 변환하지 않음 → 태블릿 로딩 단축)
  function readWav(buf, maxSec) {
    var dv = new DataView(buf);
    function tag(o) { return String.fromCharCode(dv.getUint8(o), dv.getUint8(o + 1), dv.getUint8(o + 2), dv.getUint8(o + 3)); }
    if (buf.byteLength < 44 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') return null;
    var pos = 12, fmt = 0, ch = 0, sr = 0, bits = 0, dataPos = -1, dataLen = 0, meta = '';
    while (pos + 8 <= buf.byteLength) {
      var id = tag(pos), len = dv.getInt32(pos + 4, true), body = pos + 8;
      if (len < 0 || body + len > buf.byteLength) len = buf.byteLength - body;
      if (id === 'fmt ') {
        fmt = dv.getUint16(body, true); ch = dv.getInt16(body + 2, true);
        sr = dv.getInt32(body + 4, true); bits = dv.getInt16(body + 14, true);
        if (fmt === 0xFFFE && len >= 26) fmt = dv.getUint16(body + 24, true); // WAVE_FORMAT_EXTENSIBLE
      } else if (id === 'data') {
        dataPos = body; dataLen = len;
      } else {
        var end = Math.min(pos + len + 8, buf.byteLength);
        for (var q = pos; q < end; q++) meta += String.fromCharCode(dv.getUint8(q));
      }
      pos = body + len + (len & 1);
    }
    if (dataPos < 0 || sr <= 0 || ch <= 0) throw new Error('WAV 구조를 읽을 수 없습니다.');
    if (fmt !== 1 && fmt !== 3) throw new Error('압축된 WAV(코덱 ' + fmt + ')는 지원하지 않습니다.');
    var bps = bits / 8, totalFrames = Math.floor(dataLen / (bps * ch)), frames = totalFrames;
    if (maxSec > 0 && frames > Math.floor(maxSec * sr)) frames = Math.floor(maxSec * sr);
    var mono = new Float32Array(frames);
    for (var i = 0; i < frames; i++) {
      var s = 0;
      for (var c = 0; c < ch; c++) {
        var o = dataPos + (i * ch + c) * bps, v;
        if (fmt === 3 && bits === 32) v = dv.getFloat32(o, true);
        else if (fmt === 3 && bits === 64) v = dv.getFloat64(o, true);
        else if (bits === 16) v = dv.getInt16(o, true) / 32768;
        else if (bits === 24) {
          var t = dv.getUint8(o) | (dv.getUint8(o + 1) << 8) | (dv.getUint8(o + 2) << 16);
          if (t & 0x800000) t |= 0xFF000000;
          v = t / 8388608;
        }
        else if (bits === 32) v = dv.getInt32(o, true) / 2147483648;
        else if (bits === 8) v = (dv.getUint8(o) - 128) / 128;
        else throw new Error(bits + '비트 WAV는 지원하지 않습니다.');
        s += v;
      }
      mono[i] = s / ch;
    }
    return { samples: mono, sampleRate: sr, channels: ch, bits: bits, meta: meta,
      totalSec: totalFrames / sr, truncated: frames < totalFrames };
  }

  // ---------------------------------------------------------- 보조 함수
  function ramp(x, aiEnd, humanEnd) {
    var t = (x - aiEnd) / (humanEnd - aiEnd);
    if (t < 0) t = 0; if (t > 1) t = 1;
    return 0.9 - 0.8 * t;
  }
  function clamp(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }
  function percentile(v, p) {
    var s = Float64Array.from(v).sort();
    var i = Math.round(p * (s.length - 1));
    return s[Math.max(0, Math.min(s.length - 1, i))];
  }
  function resample(x, sr, target) {
    var k = Math.round(sr / target); if (k < 1) k = 1;
    var sm = x, i;
    if (k > 1) {
      sm = new Float32Array(x.length); var acc = 0;
      for (i = 0; i < x.length; i++) {
        acc += x[i]; if (i >= k) acc -= x[i - k];
        sm[i] = acc / Math.min(i + 1, k);
      }
    }
    var n = Math.floor(x.length * target / sr), y = new Float32Array(n), ratio = sr / target;
    for (i = 0; i < n; i++) {
      var p = i * ratio, j = Math.floor(p), fr = p - j;
      var a0 = sm[Math.min(j, sm.length - 1)], a1 = sm[Math.min(j + 1, sm.length - 1)];
      y[i] = a0 + (a1 - a0) * fr;
    }
    return y;
  }
  function closeGaps(m, maxGap) {
    var last = -1;
    for (var i = 0; i < m.length; i++) {
      if (!m[i]) continue;
      if (last >= 0 && i - last - 1 > 0 && i - last - 1 <= maxGap) for (var j = last + 1; j < i; j++) m[j] = 1;
      last = i;
    }
  }
  function removeShort(m, minLen) {
    var i = 0;
    while (i < m.length) {
      if (!m[i]) { i++; continue; }
      var j = i; while (j < m.length && m[j]) j++;
      if (j - i < minLen) for (var k = i; k < j; k++) m[k] = 0;
      i = j;
    }
  }
  // 정규화 자기상관 F0 추정 -> [f0, corr]
  // 속도 최적화: 구간을 한 번만 평균 제거해 복사하고, 지연 구간 에너지는 누적합으로 계산
  //   (계산 결과는 이전과 같고, 태블릿에서 가장 오래 걸리던 단계가 약 3배 빨라짐)
  var pY = null, pE = null, pR = null;
  function pitch(x, st, win, minLag, maxLag, sr) {
    if (st + win + maxLag + 1 >= x.length) return [0, 0];
    var mean = 0, i, lag, L = win + maxLag + 2;
    for (i = 0; i < win; i++) mean += x[st + i];
    mean /= win;
    if (!pY || pY.length < L) { pY = new Float64Array(L); pE = new Float64Array(L + 1); pR = new Float64Array(maxLag + 2); }
    var y = pY, ce = pE, r = pR;
    ce[0] = 0;
    for (i = 0; i < L; i++) { var v = x[st + i] - mean; y[i] = v; ce[i + 1] = ce[i] + v * v; }
    var e0 = ce[win];
    if (e0 < 1e-7) return [0, 0];
    for (lag = minLag - 1; lag <= maxLag + 1; lag++) {
      var s = 0, s1 = 0, s2 = 0, s3 = 0, w4 = win - (win & 3);
      for (i = 0; i < w4; i += 4) {
        s += y[i] * y[i + lag]; s1 += y[i + 1] * y[i + 1 + lag];
        s2 += y[i + 2] * y[i + 2 + lag]; s3 += y[i + 3] * y[i + 3 + lag];
      }
      for (; i < win; i++) s += y[i] * y[i + lag];
      s = s + s1 + s2 + s3;
      var e1 = ce[lag + win] - ce[lag];
      r[lag] = s / Math.sqrt(e0 * e1 + 1e-12);
    }
    var mx = 0;
    for (lag = minLag; lag <= maxLag; lag++) if (r[lag] > mx) mx = r[lag];
    if (mx <= 0) return [0, 0];
    var best = -1;
    for (lag = minLag; lag <= maxLag; lag++)
      if (r[lag] >= 0.9 * mx && r[lag] >= r[lag - 1] && r[lag] >= r[lag + 1]) { best = lag; break; }
    if (best < 0) return [0, 0];
    var a = r[best - 1], b = r[best], c = r[best + 1], den = a - 2 * b + c;
    var shift = Math.abs(den) > 1e-9 ? 0.5 * (a - c) / den : 0;
    return [sr / (best + clamp(shift, -0.5, 0.5)), b];
  }
  function F(mod, name, value, ref, score, conf, subW, aiText, humanText) {
    return { mod: mod, name: name, value: value, ref: ref, score: score, conf: conf, subW: subW, aiText: aiText, humanText: humanText };
  }
  function judge(f) {
    if (f.score === null) return f.pending ? '분석 중' : '기권';
    if (f.refOnly) return '참고(미반영)';
    if (f.score >= 0.6) return 'AI 경향';
    if (f.score <= 0.4) return '사람 경향';
    return '중립';
  }
  function explain(f) {
    if (f.score === null || f.refOnly) return f.aiText;
    return f.score >= 0.5 ? f.aiText : f.humanText;
  }
  function f1(v) { return v.toFixed(1); }
  function f2(v) { return v.toFixed(2); }
  function pct(v, d) { return (v * 100).toFixed(d) + '%'; }

  // ---------------------------------------------------------- 분석
  // a: {samples, sampleRate, channels, bits, meta, fromMic, compressed}
  // 경계 근처 프레임을 이어 붙여(히스테리시스) 발화 구간이 샘플레이트·음량 차이로 쪼개지지 않게 함
  function growSpeech(m, db, lowThr) {
    for (var pass = 0; pass < 2; pass++) {
      var i;
      for (i = 1; i < m.length; i++) if (!m[i] && m[i - 1] && db[i] > lowThr) m[i] = 1;
      for (i = m.length - 2; i >= 0; i--) if (!m[i] && m[i + 1] && db[i] > lowThr) m[i] = 1;
    }
  }

  var MAX_ANALYSIS_SEC = 60;

  // ---------------------------------------------------------- 주파수 대역 상한 (원본 샘플레이트 기준)
  function fftInPlace(re, im) {
    var n = re.length, i, j = 0, len, k, t;
    for (i = 1; i < n; i++) {
      var bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (len = 2; len <= n; len <<= 1) {
      var ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), half = len >> 1;
      for (i = 0; i < n; i += len) {
        var cr = 1, ci = 0;
        for (k = 0; k < half; k++) {
          var a0 = i + k, b0 = a0 + half;
          var vr = re[b0] * cr - im[b0] * ci, vi = re[b0] * ci + im[b0] * cr;
          re[b0] = re[a0] - vr; im[b0] = im[a0] - vi; re[a0] += vr; im[a0] += vi;
          t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }
  // 발화 프레임 평균 스펙트럼에서 최대치 대비 -70dB 이상 남아 있는 가장 높은 주파수(kHz). 원본이 18kHz 이하면 null
  function bandwidth(x, sr) {
    if (sr <= 18000) return null;
    var N = 2048, P = new Float64Array(N / 2), cnt = 0, st, i, k;
    var step = Math.max(N / 2, Math.floor((x.length - N) / 150));   // 최대 약 150프레임 (평균 스펙트럼에 충분)
    var re = new Float64Array(N), im = new Float64Array(N);
    for (st = 0; st + N < x.length; st += step) {
      var e = 0;
      for (i = 0; i < N; i++) e += x[st + i] * x[st + i];
      if (e / N < 1e-5) continue;
      for (i = 0; i < N; i++) { re[i] = x[st + i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / N)); im[i] = 0; }
      fftInPlace(re, im);
      for (k = 0; k < N / 2; k++) P[k] += re[k] * re[k] + im[k] * im[k];
      cnt++;
    }
    if (cnt < 5) return null;
    var mx = -1e9, db = new Float64Array(N / 2);
    for (k = 1; k < N / 2; k++) { db[k] = 10 * Math.log10(P[k] / cnt + 1e-20); if (db[k] > mx) mx = db[k]; }
    for (k = N / 2 - 1; k > 0; k--) if (db[k] > mx - 70) return k * sr / N / 1000;
    return null;
  }

  function run(a) {
    var x = a.samples, sr = a.sampleRate, f, i, truncated = !!a.truncated;
    if (x.length > MAX_ANALYSIS_SEC * sr) { x = x.subarray(0, MAX_ANALYSIS_SEC * sr); truncated = true; }
    if (sr > 16000) { x = resample(x, sr, 16000); sr = 16000; }
    var hop = Math.floor(sr / 100), ef = Math.floor(sr / 50), win = Math.floor(sr * 3 / 100);
    var n = Math.trunc((x.length - win) / hop);
    if (n < 80) throw new Error('음성이 너무 짧습니다. 1초 이상 입력해 주세요.');

    var db = new Float64Array(n), zcr = new Float64Array(n);
    for (f = 0; f < n; f++) {
      var st = f * hop, e = 0, zc = 0;
      for (i = 0; i < ef && st + i < x.length; i++) {
        var v = x[st + i]; e += v * v;
        if (i > 0 && ((x[st + i] >= 0) !== (x[st + i - 1] >= 0)) && Math.abs(v) > 1e-5) zc++;
      }
      db[f] = 20 * Math.log10(Math.sqrt(e / ef) + 1e-9);
      zcr[f] = zc / ef;
    }
    var p10 = percentile(db, 0.10), peak = percentile(db, 0.95);
    var thr = Math.max(Math.max(p10 + 10, peak - 30), -70);
    var sp = new Uint8Array(n);
    for (f = 0; f < n; f++) sp[f] = db[f] > thr ? 1 : 0;
    growSpeech(sp, db, thr - 6);
    closeGaps(sp, 8); removeShort(sp, 5);

    var first = sp.indexOf(1), last = sp.lastIndexOf(1);
    if (first < 0) throw new Error('음성이 감지되지 않았습니다. 마이크 입력 또는 파일을 확인해 주세요.');
    var speechFrames = 0; for (f = 0; f < n; f++) speechFrames += sp[f];

    var R = {
      features: [], modules: [], fused: null, evidence: 0, kind: '', verdict: '', route: '', hardRule: null,
      speechMask: sp, hopSec: hop / sr, duration: a.totalSec || a.samples.length / a.sampleRate,
      speechSec: speechFrames * (hop / sr), reasons: []
    };

    // ---- 비발화 구간 (무음/잡음)
    var nsCount = 0, zeroCount = 0, nsEnergy = 0;
    for (f = 0; f < n; f++) {
      if (sp[f]) continue;
      var s0 = f * hop;
      for (i = 0; i < hop && s0 + i < x.length; i++) {
        var w = x[s0 + i]; nsCount++; nsEnergy += w * w;
        if (Math.abs(w) < 1.6e-5) zeroCount++;
      }
    }
    var nsSec = nsCount / sr;
    var zeroRatio = nsCount > 0 ? zeroCount / nsCount : 0;
    var noiseDb = nsCount > 0 ? 20 * Math.log10(Math.sqrt(nsEnergy / nsCount) + 1e-9) : p10;

    // ---- F0
    var minLag = Math.floor(sr / 400), maxLag = Math.floor(sr / 70);
    var f0 = new Float64Array(n);
    for (f = 0; f < n; f++) {
      if (!sp[f]) continue;
      var pr = pitch(x, f * hop, win, minLag, maxLag, sr);
      if (pr[1] >= 0.6 && pr[0] > 0) f0[f] = pr[0];
    }
    var vf = []; for (f = 0; f < n; f++) if (f0[f] > 0) vf.push(f0[f]);
    var medF0 = 0, stdSt = 0, jitter = 0, voiced = 0;
    if (vf.length > 0) {
      medF0 = percentile(vf, 0.5);
      for (f = 0; f < n; f++) if (f0[f] > 0 && (f0[f] < medF0 * 0.6 || f0[f] > medF0 * 1.7)) f0[f] = 0;
      var stl = [], jd = [];
      for (f = 0; f < n; f++) {
        if (f0[f] <= 0) continue;
        stl.push(12 * Math.log2(f0[f] / medF0));
        if (f > 0 && f0[f - 1] > 0) {
          var d = Math.abs(f0[f] - f0[f - 1]) / f0[f - 1];
          if (d < 0.12) jd.push(d);
        }
      }
      voiced = stl.length;
      if (stl.length > 1) {
        var m = stl.reduce(function (p, q) { return p + q; }, 0) / stl.length;
        stdSt = Math.sqrt(stl.reduce(function (p, q) { return p + (q - m) * (q - m); }, 0) / stl.length);
      }
      if (jd.length > 0) jitter = jd.reduce(function (p, q) { return p + q; }, 0) / jd.length * 100;
    }
    var voicedSec = voiced * R.hopSec;

    // ---- 호흡음
    var onsets = 0, breathOnsets = 0;
    for (f = Math.max(1, first); f <= last; f++) {
      if (!(sp[f] && !sp[f - 1])) continue;
      onsets++;
      var cnt = 0;
      for (var g = Math.max(0, f - 40); g < f - 2; g++)
        if (!sp[g] && db[g] > noiseDb + 6 && zcr[g] > 0.15) cnt++;
      if (cnt >= 3) breathOnsets++;
    }

    // ---- 쉼(pause)
    var pauses = [];
    i = first;
    while (i <= last) {
      if (sp[i]) { i++; continue; }
      var j = i; while (j <= last && !sp[j]) j++;
      if (j - i >= 25) pauses.push((j - i) * R.hopSec);   // 0.25초 이상: 문장·구 사이 쉼만 사용
      i = j;
    }
    var pauseCv = 0, pauseMean = 0;
    if (pauses.length >= 1) {
      pauseMean = pauses.reduce(function (p, q) { return p + q; }, 0) / pauses.length;
      var sd = Math.sqrt(pauses.reduce(function (p, q) { return p + (q - pauseMean) * (q - pauseMean); }, 0) / pauses.length);
      pauseCv = sd / pauseMean;
    }

    // ================= 특징 -> 점수
    var FS = R.features, vConf = clamp(voicedSec / 3.0, 0.2, 0.85);

    // L. 청취기반 판별
    if (voiced >= 30) {
      // 억양: 좁으면 AI 근거, 넓다고 사람 근거는 아님(최신 TTS는 억양이 풍부함) → 단방향
      var f0Score = stdSt <= 1.5 ? 0.85 : (stdSt >= 2.5 ? 0.45 : 0.85 - 0.4 * (stdSt - 1.5));
      FS.push(F('L', '억양 변화폭(F0 표준편차)', f1(stdSt) + ' 반음 (평균 ' + medF0.toFixed(0) + 'Hz)', 'AI ≤1.5반음 (넓다고 사람 근거는 아님)',
        f0Score, vConf, 0.35,
        '억양 변화폭이 ' + f1(stdSt) + '반음으로 좁아 단조로운 합성 음성과 비슷합니다.',
        '억양 변화폭이 ' + f1(stdSt) + '반음으로 단조롭지 않습니다(최신 합성 음성도 억양이 풍부해 사람 근거로는 약함).'));
      // 피치 미세떨림: 사람의 정상 범위를 벗어나면 양쪽 모두 AI 근거
      //   너무 매끄러움(<0.55%): 보코더 평활화 / 너무 불규칙(>1.7%): 신경망 보코더의 프레임 간 피치 흔들림
      var jScore = jitter < 0.7 ? ramp(jitter, 0.55, 0.7) : (jitter > 1.4 ? ramp(jitter, 1.7, 1.4) : 0.1);
      jScore = Math.max(0.3, jScore);
      FS.push(F('L', '피치 미세떨림(jitter 근사)', f2(jitter) + ' %', '사람 0.7~1.4% · AI <0.55% 또는 >1.7%',
        jScore, vConf, 0.45,
        jitter < 0.7
          ? '성대 진동의 미세 떨림이 ' + f2(jitter) + '%로 지나치게 매끄러워 보코더가 만든 음성의 특징을 보입니다.'
          : '피치가 프레임마다 ' + f2(jitter) + '%씩 흔들려 사람 발성 범위(0.7~1.4%)를 벗어납니다. 신경망 음성합성기의 흔적입니다.',
        '성대 진동의 미세 떨림이 ' + f2(jitter) + '%로 사람 발성의 정상 범위(0.7~1.4%) 안에 있습니다.'));
    } else {
      FS.push(F('L', '억양/피치 분석', '유성음 부족', '유성음 0.3초 이상 필요', null, 0, 0.8,
        '유성음 구간이 짧아 억양·떨림 분석을 하지 못했습니다.', ''));
    }
    if (onsets >= 2) {
      var br = breathOnsets / onsets;
      FS.push(F('L', '발화 전 호흡음', breathOnsets + '/' + onsets + ' 구간에서 검출', '사람: 들숨 소리 존재 / AI: 없음',
        br >= 0.34 ? 0.2 : 0.6, 0.35, 0.2,
        '발화 사이에 들숨 소리가 거의 없습니다(약한 AI 근거 — 조용한 화자도 없을 수 있음).',
        '발화 사이에 들숨 소리가 검출되어 사람 화자의 근거가 됩니다.'));
    }

    // A. 신호 음향 분석
    // MP3·AAC 등 압축 파일은 디코딩 과정에서 조용한 구간이 0이 되기 쉬워 기준을 완화
    var zHuman = a.compressed ? 0.2 : 0.02, zAi = a.compressed ? 0.6 : 0.5;
    var zConf = nsSec >= 0.3 ? 0.9 : 0.4, zScore = ramp(zeroRatio, zAi, zHuman);
    if (zScore < 0.5) zConf *= 0.6;   // 디지털 0이 없다고 사람이라는 강한 증거는 아님
    if (a.fromMic) zConf *= 0.6;      // OS/브라우저 잡음제거가 무음을 0으로 만들 수 있음
    FS.push(F('A', '무음 구간 디지털 0 비율', pct(zeroRatio, 1) + ' (비발화 ' + f1(nsSec) + '초)',
      '사람 ≤' + pct(zHuman, 0) + ' ↔ AI ≥' + pct(zAi, 0) + (a.compressed ? ' (압축 파일 기준)' : ''),
      zScore, zConf, 0.4,
      '말하지 않는 구간의 ' + pct(zeroRatio, 0) + '가 완전한 0 신호입니다. 실제 마이크 녹음에는 항상 미세한 잡음이 있어 합성 음성의 전형적 흔적입니다.',
      '말하지 않는 구간에도 마이크 잡음이 남아 있어 실제 녹음 환경의 흔적이 보입니다.'));
    // 녹음 음량과 무관하도록 발화 크기 대비 잡음 크기(신호 대 잡음비)로 판단
    var snr = peak - noiseDb;
    FS.push(F('A', '배경 잡음 (신호 대 잡음비)', noiseDb <= -120 ? '완전 무음 (∞ dB)' : snr.toFixed(0) + ' dB (잡음 ' + noiseDb.toFixed(0) + ' dBFS)', '사람 ≤35dB ↔ AI ≥65dB',
      ramp(snr, 65, 35), nsSec >= 0.2 ? 0.8 : 0.4, 0.2,
      '말소리에 비해 배경 잡음이 비정상적으로 작아 실제 공간이 아닌 디지털로 생성된 음성일 가능성이 높습니다.',
      '말소리에 비해 실제 공간의 배경 잡음이 충분히 남아 있어 사람이 마이크로 말한 녹음에 가깝습니다.'));
    // 주파수 대역 상한: 음성합성기는 보통 20~24kHz로 생성되어 10~12kHz에서 대역이 잘립니다
    var bw = bandwidth(a.samples.length > MAX_ANALYSIS_SEC * a.sampleRate ? a.samples.subarray(0, MAX_ANALYSIS_SEC * a.sampleRate) : a.samples, a.sampleRate);
    if (bw === null) {
      FS.push(F('A', '주파수 대역 상한', '판단 불가', '원본 44.1/48kHz 파일에서 확인 가능', null, 0, 0.4,
        '샘플레이트가 낮아(' + a.sampleRate.toLocaleString('ko-KR') + 'Hz) 대역 상한으로 출처를 판단할 수 없습니다.', ''));
    } else {
      var bs, bc, bwAi, bwHu;
      if (bw >= 9.5 && bw <= 12.5) { bs = 0.85; bc = 0.75; }
      else if (bw >= 14) { bs = 0.25; bc = 0.5; }
      else if (bw <= 8.5) { bs = 0.4; bc = 0.3; }
      else { bs = 0.6; bc = 0.4; }
      bwAi = '음성이 ' + bw.toFixed(1) + 'kHz에서 잘려 있습니다. 20~24kHz로 생성하는 음성합성기의 출력 대역과 일치합니다.';
      bwHu = bw >= 14
        ? '음성이 ' + bw.toFixed(1) + 'kHz까지 이어져 마이크 원음 수준의 넓은 대역입니다.'
        : '음성이 ' + bw.toFixed(1) + 'kHz에서 잘려 있어 전화·16kHz 녹음 수준의 대역입니다(출처 판단 근거는 약함).';
      FS.push(F('A', '주파수 대역 상한', bw.toFixed(1) + ' kHz', 'AI 9.5~12.5kHz · 마이크 원음 ≥14kHz',
        bs, bc, 0.4, bwAi, bwHu));
    }

    // D. AI 탐지모델
    // 탐지모델(AASIST)은 별도 스레드에서 이어서 분석하고, 결과가 오면 이 항목을 바꾼 뒤 finalize()로 다시 판정
    var dF = F('D', '딥러닝 위·변조 탐지모델 (AASIST)', '분석 중…', '공개 모델 · 영어 학습 · 한국어 검증 전', null, 0, 1.0,
      '탐지모델이 백그라운드에서 분석 중입니다. 결과가 나오면 이 줄이 갱신됩니다.', '');
    dF.pending = true; FS.push(dF);
    R.speechStartSec = first * R.hopSec;

    // P. 출처 증명
    var metaHit = null;
    if (a.meta) {
      var low = a.meta.toLowerCase();
      for (i = 0; i < META_KW.length; i++) if (low.indexOf(META_KW[i]) >= 0) { metaHit = META_KW[i]; break; }
    }
    if (a.fromMic) {
      FS.push(F('P', '입력 경로', '실시간 마이크 입력', '스피커 재생 입력은 구분 불가', 0.3, 0.3, 1.0, '',
        '실시간 마이크 입력입니다(스피커로 재생한 AI 음성도 같은 경로이므로 약한 근거).'));
    } else if (a.compressed) {
      FS.push(F('P', '파일 형식', '압축 오디오 → ' + a.sampleRate.toLocaleString('ko-KR') + ' Hz로 디코딩', '원본 샘플레이트 확인 불가',
        0.4, 0.1, 1.0, '', '압축 파일이라 원본 형식 정보를 확인하기 어렵습니다(판단 근거 약함).'));
    } else {
      var osr = a.sampleRate, sc, why;
      if (osr === 22050 || osr === 24000) { sc = 0.7; why = 'TTS 엔진의 대표 출력 샘플레이트'; }
      else if (osr === 8000) { sc = 0.45; why = '전화망 대역 (판단 근거 약함)'; }
      else { sc = 0.4; why = '일반 녹음 샘플레이트 (판단 근거 약함)'; }
      FS.push(F('P', '샘플레이트', osr.toLocaleString('ko-KR') + ' Hz / ' + a.channels + 'ch / ' + a.bits + 'bit', why,
        sc, (osr === 22050 || osr === 24000) ? 0.4 : 0.2, 1.0,
        '파일 형식이 ' + why + '와 같습니다.', '파일 형식은 일반 녹음과 같아 출처상 특이점이 없습니다.'));
    }
    FS.push(F('P', '파일 메타데이터 AI 흔적', metaHit ? '검출: "' + metaHit + '"' : '없음', '있으면 AI 확정 / 없다고 사람 증거는 아님',
      null, 0, 0,
      metaHit ? '파일 메타데이터에 음성합성 도구 흔적("' + metaHit + '")이 있어 출처 증명 하드룰로 AI 확정합니다.' : '메타데이터에 AI 흔적이 없습니다(없다고 사람이라는 증거는 아님).', ''));
    FS.push(F('P', '오디오 워터마크', '검출기 미탑재', 'AudioSeal·SynthID 등 연동 시 활성화', null, 0, 0,
      '워터마크 검출기는 데모에 포함되지 않았습니다.', ''));

    // C. 절차맥락 검증
    if (pauses.length >= 3) {
      FS.push(F('C', '쉼 길이 규칙성(변동계수)', f2(pauseCv) + ' (쉼 ' + pauses.length + '회, 평균 ' + f2(pauseMean) + '초)', '사람 ≥0.6 ↔ AI ≤0.15',
        ramp(pauseCv, 0.15, 0.6), pauses.length >= 5 ? 0.6 : 0.45, 1.0,
        '문장 사이 쉼의 길이가 거의 일정합니다(변동계수 ' + f2(pauseCv) + '). 문장부호마다 정해진 길이로 쉬는 합성 음성의 패턴입니다.',
        '쉼의 길이가 들쭉날쭉합니다(변동계수 ' + f2(pauseCv) + '). 생각하며 말하는 사람의 패턴입니다.'));
    } else {
      FS.push(F('C', '쉼 길이 규칙성', '쉼 ' + pauses.length + '회', '0.25초 이상 쉼 3회 이상 필요', null, 0, 1.0,
        '문장 사이 쉼이 3회 미만이라 타이밍 규칙성을 판단하지 못했습니다. 두세 문장 이상 말하면 정확도가 올라갑니다.', ''));
    }

    R.metaHit = metaHit; R.truncated = truncated;
    finalize(R);
    return R;
  }


  // ---------------------------------------------------------- 융합·판정·근거 요약 (탐지모델 결과가 나중에 도착하면 다시 호출)
  function finalize(R) {
    var FS = R.features, metaHit = R.metaHit, truncated = R.truncated;
    R.modules = []; R.reasons = []; R.hardRule = null; R.fused = null; R.evidence = 0;
    // ================= 모듈 융합
    ['L', 'A', 'D', 'P', 'C'].forEach(function (k) {
      var num = 0, den = 0, wAll = 0;
      FS.forEach(function (ft) {
        if (ft.mod !== k) return;
        wAll += ft.subW;
        if (ft.score === null || ft.conf <= 0) return;
        num += ft.subW * ft.conf * ft.score; den += ft.subW * ft.conf;
      });
      var mr = { key: k, name: MOD[k].name, w: MOD[k].w, s: null, c: 0, note: null };
      if (den > 0) { mr.s = num / den; mr.c = wAll > 0 ? den / wAll : 0; }
      else if (k === 'D') {
        var df = FS.filter(function (ft) { return ft.mod === 'D'; })[0] || {};
        mr.note = df.pending ? '분석 중…' : (df.refOnly ? '참고용 · 판정 미반영' : '사용 불가 → 기권');
      }
      else mr.note = '근거 부족 → 기권';
      R.modules.push(mr);
    });
    var fn = 0, fd = 0;
    R.modules.forEach(function (mr) { if (mr.s !== null) { fn += mr.w * mr.c * mr.s; fd += mr.w * mr.c; } });
    R.evidence = fd;
    R.fused = fd > 0 ? fn / fd : null;

    // ================= 판정
    if (metaHit) { R.kind = 'AI'; R.hardRule = '출처 증명 하드룰: 메타데이터에 음성합성 흔적'; }
    else if (R.fused === null || R.evidence < MIN_EVIDENCE || R.speechSec < MIN_SPEECH_SEC ||
      R.modules.filter(function (mr) { return mr.s !== null; }).length < MIN_MODULES) { R.kind = 'GRAY'; R.hardRule = '증거 부족'; }
    else if (R.fused >= T_AI) R.kind = 'AI';
    else if (R.fused < T_HUMAN) R.kind = 'HUMAN';
    else R.kind = 'GRAY';

    if (R.kind === 'AI') { R.verdict = 'AI(합성) 음성으로 판별'; R.route = '→ 내부 음성AI 챗봇으로 연결'; }
    else if (R.kind === 'HUMAN') { R.verdict = '사람 음성으로 판별'; R.route = '→ 상담사 연결'; }
    else { R.verdict = '판정 보류 (회색지대)'; R.route = '→ 챌린지 후 재판정 (데모: 사람 우선, 상담사 연결)'; }

    // ================= 근거 요약
    if (R.hardRule && R.kind === 'AI') R.reasons.push(R.hardRule);
    if (R.hardRule === '증거 부족')
      R.reasons.push('판단 근거가 부족합니다(발화 ' + f1(R.speechSec) + '초, 근거량 ' + f2(R.evidence) + '). 발화 2초 이상, 근거가 있는 판별 방법 2개 이상이 필요합니다. 2~3문장, 10초 정도 말해 주세요.');
    var scored = FS.filter(function (ft) { return ft.score !== null && ft.conf > 0; })
      .map(function (ft) { return { f: ft, c: MOD[ft.mod].w * ft.subW * ft.conf * (ft.score - 0.5) }; });
    var pick;
    if (R.kind === 'AI') pick = scored.filter(function (s) { return s.c > 0; }).sort(function (p, q) { return q.c - p.c; });
    else if (R.kind === 'HUMAN') pick = scored.filter(function (s) { return s.c < 0; }).sort(function (p, q) { return p.c - q.c; });
    else pick = scored.sort(function (p, q) { return Math.abs(q.c) - Math.abs(p.c); });
    pick.slice(0, 4).forEach(function (s) { R.reasons.push('[' + MOD[s.f.mod].name + '] ' + explain(s.f)); });
    FS.forEach(function (ft) { if (ft.score === null && ft.mod === 'C') R.reasons.push('[참고] ' + ft.aiText); });
    if (truncated) R.reasons.push('[참고] 파일이 길어 앞 ' + MAX_ANALYSIS_SEC + '초만 분석했습니다.');

    FS.forEach(function (ft) { ft.judge = judge(ft); ft.explain = explain(ft); ft.modName = MOD[ft.mod].name; });
    return R;
  }

  // ---------------------------------------------------------- 탐지모델 결과를 판정에 반영 (판별 화면·평가 화면 공용)
  // res: AASIST.scoreAudio 결과 / err: 실패 메시지 / use: 판정 반영 여부
  function setModel(R, res, err, use) {
    var f = R.features.filter(function (z) { return z.mod === 'D'; })[0];
    if (!f) return R;
    f.pending = false; f.refOnly = false;
    if (!res) {
      f.score = null; f.conf = 0;
      if (!err) { f.pending = true; f.value = '분석 중…'; }
      else { f.value = '실행 실패'; f.aiText = 'AI 탐지모델을 실행하지 못해 이 방법은 기권 처리했습니다: ' + err; }
      return finalize(R);
    }
    var p = res.pSpoof, n = res.windows.length;
    f.value = '합성 확률 ' + Math.round(p * 100) + '% · 4초×' + n + '구간';
    f.score = 0.1 + 0.8 * p;
    var spread = n > 1 ? Math.max.apply(null, res.windows) - Math.min.apply(null, res.windows) : 0;
    var base = 'AI 탐지모델(AASIST)이 합성 음성일 확률을 ' + Math.round(p * 100) + '%로 봤습니다' +
      (n > 1 ? ' (구간별 ' + res.windows.map(function (q) { return Math.round(q * 100) + '%'; }).join(' · ') + ')' : '') + '. ';
    var caveat = '영어 스튜디오 녹음(ASVspoof 2019)으로 학습한 공개 모델이라 한국어·전화·태블릿 녹음에서는 사람 음성도 합성으로 보는 경우가 있습니다.';
    if (use) {
      f.conf = (n >= 2 ? 0.35 : 0.25) * (spread > 0.5 ? 0.6 : 1);
      f.aiText = base + caveat; f.humanText = base + '합성 음성의 흔적을 거의 찾지 못했습니다.';
    } else {
      f.refOnly = true; f.conf = 0;
      f.aiText = '참고용(판정 미반영): ' + base + caveat + ' 결과 카드 아래에서 켜면 판정에 반영됩니다.';
    }
    return finalize(R);
  }

  global.AIVD = { readWav: readWav, run: run, finalize: finalize, setModel: setModel, F: F, MAX_SEC: MAX_ANALYSIS_SEC, T_AI: T_AI, T_HUMAN: T_HUMAN, MOD: MOD };
})(typeof window !== "undefined" ? window : self);
