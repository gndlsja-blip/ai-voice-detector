// ============================================================
//  성능 평가 화면: 정답(사람/AI)을 아는 음성 파일을 일괄 판별해
//  오탐률·미탐률·보류율·AUC·EER과 권장 기준값을 계산
//  · 음성은 기기 밖으로 나가지 않으며, 점수 결과만 localStorage에 저장
// ============================================================
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var KEY = 'aivd.eval.v1';
  var items = [], seq = 0, running = false, opKey = 'sig', distKey = 'sig', filterKey = 'all';
  var LABEL = { H: '사람', A: 'AI' }, KIND = { AI: 'AI', HUMAN: '사람', GRAY: '보류' };

  function css(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
  function pct(x) { return x === null || isNaN(x) ? '—' : (x * 100).toFixed(x < 0.1 && x > 0 ? 1 : 0) + '%'; }
  function f2(x) { return x === null || x === undefined ? '—' : x.toFixed(2); }

  // ---------------------------------------------------------- 저장
  function save() {
    try {
      localStorage.setItem(KEY, JSON.stringify(items.filter(function (it) { return it.status === 'done' || it.status === 'err'; })
        .map(function (it) { var o = {}; for (var k in it) if (k !== 'file') o[k] = it[k]; return o; })));
    } catch (e) { }
  }
  function restore() {
    try {
      var a = JSON.parse(localStorage.getItem(KEY) || '[]');
      if (Array.isArray(a)) a.forEach(function (o) { if (o && (o.label === 'H' || o.label === 'A') && typeof o.name === 'string') { o.id = ++seq; items.push(o); } });
    } catch (e) { }
  }

  // ---------------------------------------------------------- 워커 (판별 화면과 같은 worker.js · 별도 인스턴스)
  function makeRunner() {
    var w = null, cb = {}, n = 0;
    function get() {
      if (w === false || typeof Worker === 'undefined') return null;
      if (!w) {
        try { w = new Worker('worker.js'); } catch (e) { w = false; return null; }
        w.onmessage = function (e) { var d = e.data, f = cb[d.job]; if (f) { delete cb[d.job]; f(d); } };
        w.onerror = function (ev) { if (ev && ev.preventDefault) ev.preventDefault(); var all = cb; cb = {}; w = false; for (var k in all) all[k]({ ok: false, message: '백그라운드 실행 실패' }); };
      }
      return w;
    }
    return function (msg, transfer) {
      return new Promise(function (res) {
        var ww = get();
        if (!ww) { res(null); return; }
        msg.job = 'e' + (++n); cb[msg.job] = res;
        try { ww.postMessage(msg, transfer || []); } catch (e) { delete cb[msg.job]; res(null); }
      });
    };
  }
  var sigRun = makeRunner(), modelRun = makeRunner();

  var actx = null;
  function decode(buf) {
    var w = AIVD.readWav(buf, AIVD.MAX_SEC);
    if (w) return Promise.resolve(w);
    if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
    return new Promise(function (res, rej) {
      actx.decodeAudioData(buf, function (ab) {
        var n = Math.min(ab.length, Math.floor(AIVD.MAX_SEC * ab.sampleRate)), ch = ab.numberOfChannels, s = new Float32Array(n);
        if (ch === 1) s.set(ab.getChannelData(0).subarray(0, n));
        else for (var c = 0; c < ch; c++) { var d = ab.getChannelData(c); for (var i = 0; i < n; i++) s[i] += d[i] / ch; }
        res({ samples: s, sampleRate: ab.sampleRate, channels: ch, bits: 32, meta: '', compressed: true, totalSec: ab.length / ab.sampleRate, truncated: n < ab.length });
      }, function () { rej(new Error('열 수 없는 오디오 형식')); });
    });
  }

  function evalOne(it) {
    return it.file.arrayBuffer().then(decode).then(function (a) {
      it.dur = a.totalSec || a.samples.length / a.sampleRate;
      var msg = { samples: a.samples, sampleRate: a.sampleRate, channels: a.channels, bits: a.bits, meta: a.meta || '',
        compressed: !!a.compressed, fromMic: false, totalSec: a.totalSec || 0, truncated: !!a.truncated };
      // 분석 엔진: 워커가 없으면 화면 스레드에서
      var sig = sigRun(msg).then(function (d) {
        if (d === null) return AIVD.run(a);
        if (!d.ok) throw new Error(d.message);
        return d.result;
      });
      return sig.then(function (R) {
        var sr = a.sampleRate, from = Math.max(0, Math.floor((R.speechStartSec - 0.3) * sr));
        var seg = a.samples.slice(from, Math.min(a.samples.length, from + Math.ceil(13.5 * sr)));
        var startSec = R.speechStartSec - from / sr;
        return modelRun({ type: 'model', samples: seg, sampleRate: sr, startSec: startSec }, [seg.buffer]).then(function (d) {
          var res = d && d.ok ? d.model : null, err = res ? null : (d ? d.message : '워커를 쓸 수 없음');
          AIVD.setModel(R, res, err, false); it.fused0 = R.fused; it.kind0 = R.kind;
          AIVD.setModel(R, res, err, true); it.fused1 = R.fused; it.kind1 = R.kind;
          it.p = res ? res.pSpoof : null; it.nwin = res ? res.windows.length : 0; it.merr = err || '';
          it.speech = R.speechSec;
        });
      });
    });
  }

  function runQueue() {
    if (running) { running = false; $('evRun').textContent = '멈추는 중…'; return; }
    running = true; $('evStatus').textContent = '평가 중…'; render();
    var t0 = Date.now(), doneAtStart = items.filter(function (i) { return i.status !== 'wait'; }).length;
    (function next() {
      var it = items.filter(function (i) { return i.status === 'wait' && i.file; })[0];
      if (!it || !running) { running = false; render(); return; }
      it.status = 'run'; render();
      evalOne(it).then(function () { it.status = 'done'; }, function (e) { it.status = 'err'; it.err = (e && e.message) || String(e); })
        .then(function () {
          delete it.file; save();
          var finished = items.filter(function (i) { return i.status === 'done' || i.status === 'err'; }).length - doneAtStart;
          var left = items.filter(function (i) { return i.status === 'wait'; }).length;
          var per = (Date.now() - t0) / Math.max(1, finished);
          $('evStatus').textContent = left ? '남은 파일 ' + left + '개 · 약 ' + Math.ceil(per * left / 1000) + '초 남음' : '';
          render();
          setTimeout(next, 0);
        });
    })();
  }

  function addFiles(list, label) {
    var n = 0;
    Array.prototype.forEach.call(list, function (f) {
      if (!/^audio\//.test(f.type) && !/\.(wav|mp3|m4a|aac|ogg|flac|webm)$/i.test(f.name)) return;
      items.push({ id: ++seq, name: f.name, label: label, file: f, status: 'wait' }); n++;
    });
    if (!n) $('evStatus').textContent = '음성 파일이 아닙니다.';
    render();
  }

  // ---------------------------------------------------------- 지표
  function scoreOf(it, k) { return k === 'model' ? it.p : (k === 'both' ? it.fused1 : it.fused0); }
  function kindOf(it, k) {
    if (k === 'model') return it.p === null || it.p === undefined ? null : (it.p >= 0.5 ? 'AI' : 'HUMAN');
    return k === 'both' ? it.kind1 : it.kind0;
  }
  function done() { return items.filter(function (it) { return it.status === 'done'; }); }
  function stats(k) {
    var D = done(), H = [], A = [], cm = { H: { AI: 0, HUMAN: 0, GRAY: 0 }, A: { AI: 0, HUMAN: 0, GRAY: 0 } };
    D.forEach(function (it) {
      var kd = kindOf(it, k); if (kd) cm[it.label][kd]++;
      var s = scoreOf(it, k); if (s !== null && s !== undefined) (it.label === 'H' ? H : A).push(s);
    });
    var nH = cm.H.AI + cm.H.HUMAN + cm.H.GRAY, nA = cm.A.AI + cm.A.HUMAN + cm.A.GRAY;
    var r = { cm: cm, nH: nH, nA: nA, H: H, A: A,
      fpr: nH ? cm.H.AI / nH : null, fnr: nA ? cm.A.HUMAN / nA : null, tpr: nA ? cm.A.AI / nA : null,
      gray: nH + nA ? (cm.H.GRAY + cm.A.GRAY) / (nH + nA) : null };
    var dec = cm.H.AI + cm.H.HUMAN + cm.A.AI + cm.A.HUMAN;
    r.acc = dec ? (cm.H.HUMAN + cm.A.AI) / dec : null;
    if (H.length && A.length) {
      var gt = 0;
      A.forEach(function (a) { H.forEach(function (h) { gt += a > h ? 1 : (a === h ? 0.5 : 0); }); });
      r.auc = gt / (A.length * H.length);
      var th = H.concat(A).concat([Infinity]).sort(function (p, q) { return p - q; }), best = null;
      th.forEach(function (t) {
        var fp = H.filter(function (h) { return h >= t; }).length / H.length, fn = A.filter(function (a) { return a < t; }).length / A.length;
        if (!best || Math.abs(fp - fn) < Math.abs(best.fp - best.fn)) best = { t: t, fp: fp, fn: fn };
      });
      r.eer = (best.fp + best.fn) / 2; r.eerT = best.t;
      // 오탐 5% 이하가 되는 가장 낮은 AI 기준 / AI를 사람으로 넘기는 비율 5% 이하인 가장 높은 사람 기준
      var tAI = null, tH = null;
      th.forEach(function (t) { if (tAI === null && H.filter(function (h) { return h >= t; }).length / H.length <= 0.05) tAI = t; });
      th.forEach(function (t) { if (A.filter(function (a) { return a < t; }).length / A.length <= 0.05) tH = t; });
      r.tAI = tAI; r.tAItpr = tAI === null || tAI === Infinity ? 0 : A.filter(function (a) { return a >= tAI; }).length / A.length;
      r.tH = tH; r.tHshare = tH === null ? 0 : H.filter(function (h) { return h < tH; }).length / H.length;
    }
    return r;
  }

  // ---------------------------------------------------------- 그리기
  function render() {
    var nH = items.filter(function (i) { return i.label === 'H'; }).length, nA = items.length - nH;
    var nDone = items.filter(function (i) { return i.status === 'done' || i.status === 'err'; }).length;
    var nWait = items.filter(function (i) { return i.status === 'wait' && i.file; }).length;
    $('nH').textContent = nH; $('nA').textContent = nA;
    $('evBar').style.width = items.length ? (nDone / items.length * 100) + '%' : '0';
    $('evRun').disabled = !running && !nWait;
    $('evRun').textContent = running ? '일시정지' : (nDone && nWait ? '이어서 평가' : '평가 시작');
    $('evCopy').disabled = !nDone; $('evClear').disabled = running || !items.length;
    if (!running && !$('evStatus').dataset.keep) {
      var lost = items.filter(function (i) { return i.status === 'wait' && !i.file; }).length;
      $('evStatus').textContent = !items.length ? '파일을 추가하면 평가를 시작할 수 있습니다.'
        : nWait ? '대기 ' + nWait + '개 · 평가 시작을 누르세요.' + (lost ? '' : '')
          : '완료 ' + nDone + '개' + (items.some(function (i) { return i.status === 'err'; }) ? ' · 오류 ' + items.filter(function (i) { return i.status === 'err'; }).length + '개는 집계에서 제외' : '');
    }
    renderOp(); renderDist(); renderFiles();
  }

  function renderOp() {
    var s = stats(opKey);
    if (!s.nH && !s.nA) {
      $('kpis').innerHTML = '<div class="kpi" style="grid-column:1/-1"><span>사람·AI 음성을 각각 1개 이상 평가하면 성능 지표가 표시됩니다.</span></div>';
      $('cm').innerHTML = ''; return;
    }
    function kpi(v, label, cls) { return '<div class="kpi ' + (cls || '') + '"><b>' + v + '</b><span>' + label + '</span></div>'; }
    $('kpis').innerHTML =
      kpi(pct(s.fpr), '오탐률 · 사람을 AI로', s.fpr === null ? '' : (s.fpr > 0.05 ? 'bad' : 'good')) +
      kpi(pct(s.tpr), 'AI 탐지율 · AI를 AI로', s.tpr === null ? '' : (s.tpr >= 0.8 ? 'good' : 'bad')) +
      kpi(pct(s.gray), '보류율 · 회색지대') +
      kpi(s.auc === undefined ? '—' : s.auc.toFixed(3), 'AUC · 1에 가까울수록 좋음');
    var cm = s.cm;
    $('cm').innerHTML = '<tr><th>정답 \\ 판정</th><th>AI</th><th>보류</th><th>사람</th><th>합계</th></tr>' +
      ['H', 'A'].map(function (l) {
        var c = cm[l], n = c.AI + c.GRAY + c.HUMAN;
        function cell(v, bad) { return '<td' + (bad && v ? ' style="color:var(--red);font-weight:700"' : '') + '>' + v + (n ? ' <span style="color:var(--sub)">(' + pct(v / n) + ')</span>' : '') + '</td>'; }
        return '<tr><td>' + LABEL[l] + ' 음성</td>' + cell(c.AI, l === 'H') + cell(c.GRAY) + cell(c.HUMAN, l === 'A') + '<td>' + n + '</td></tr>';
      }).join('');
  }

  var distRO = null;
  function renderDist() {
    var svg = $('distSvg'), W = svg.clientWidth, Hh = svg.clientHeight, s = stats(distKey);
    if (!W) return;
    var sub = css('--sub'), line = css('--line'), red = css('--red'), green = css('--green'), blue = css('--blue'), text = css('--text');
    var L = W < 520 ? 56 : 80, R = 16, top = 16, bottom = 34, x = function (v) { return L + (W - L - R) * Math.max(0, Math.min(1, v)); };
    var rows = [{ k: 'H', y: top + (Hh - top - bottom) * 0.27, c: green, v: s.H }, { k: 'A', y: top + (Hh - top - bottom) * 0.75, c: red, v: s.A }];
    var h = '';
    for (var g = 0; g <= 10; g += (W < 520 ? 5 : 1)) {
      var gx = x(g / 10);
      h += '<line x1="' + gx + '" x2="' + gx + '" y1="' + top + '" y2="' + (Hh - bottom) + '" stroke="' + line + '"/>' +
        '<text x="' + gx + '" y="' + (Hh - bottom + 18) + '" fill="' + sub + '" font-size="12" text-anchor="middle">' + (g / 10).toFixed(1) + '</text>';
    }
    var lines = distKey === 'model' ? [[0.5, '0.5']] : [[AIVD.T_HUMAN, '사람 기준 ' + AIVD.T_HUMAN], [AIVD.T_AI, 'AI 기준 ' + AIVD.T_AI]];
    if (s.eerT !== undefined && isFinite(s.eerT)) lines.push([s.eerT, 'EER ' + s.eerT.toFixed(2), true]);
    lines.forEach(function (ln, i) {
      var lx = x(ln[0]);
      h += '<line x1="' + lx + '" x2="' + lx + '" y1="' + top + '" y2="' + (Hh - bottom) + '" stroke="' + (ln[2] ? blue : text) + '" stroke-width="1.5" stroke-dasharray="' + (ln[2] ? '2 3' : '5 4') + '"/>';
      if (W >= 520) h += '<text x="' + (lx + 4) + '" y="' + (top + 12 + i * 14) + '" fill="' + (ln[2] ? blue : sub) + '" font-size="12">' + esc(ln[1]) + '</text>';
    });
    rows.forEach(function (r) {
      h += '<text x="' + (L - 10) + '" y="' + (r.y + 4) + '" fill="' + text + '" font-size="13" font-weight="600" text-anchor="end">' + LABEL[r.k] + ' ' + r.v.length + '</text>';
      var span = (Hh - top - bottom) * 0.17;
      r.v.forEach(function (v, i) {
        var j = ((i * 0.6180339887) % 1 - 0.5) * 2 * span;
        h += '<circle cx="' + x(v).toFixed(1) + '" cy="' + (r.y + j).toFixed(1) + '" r="4.5" fill="' + r.c + '" fill-opacity=".55" stroke="' + r.c + '"/>';
      });
    });
    if (!s.H.length && !s.A.length)
      h += '<text x="' + (W / 2) + '" y="' + (Hh / 2) + '" fill="' + sub + '" font-size="14" text-anchor="middle">평가가 끝나면 점수 분포가 표시됩니다</text>';
    svg.innerHTML = h;

    var rec = [];
    var name = { sig: '신호 분석 융합점수', model: '탐지모델 합성 확률', both: '신호+탐지모델 융합점수' }[distKey];
    if (s.H.length && s.A.length) {
      if (s.H.length < 30 || s.A.length < 30) rec.push('<li class="warn">표본이 적습니다(사람 ' + s.H.length + ' · AI ' + s.A.length + '). 아래 수치는 방향을 보는 용도로만 쓰세요.</li>');
      rec.push('<li>구분 능력: AUC <b>' + s.auc.toFixed(3) + '</b> · EER <b>' + pct(s.eer) + '</b> (' + name + ' ' + (isFinite(s.eerT) ? s.eerT.toFixed(2) : '—') + '에서 오탐률과 미탐률이 같아짐)</li>');
      rec.push('<li>오탐률 5% 이하로 맞추려면 AI 기준을 <b>' + (s.tAI === null || !isFinite(s.tAI) ? '설정 불가' : s.tAI.toFixed(2) + ' 이상') + '</b>' +
        (s.tAI !== null && isFinite(s.tAI) ? ' → 이때 AI 탐지율 <b>' + pct(s.tAItpr) + '</b>' : '') + '</li>');
      rec.push('<li>AI를 사람으로 넘기는 비율을 5% 이하로 맞추려면 사람 기준을 <b>' + (s.tH === null ? '설정 불가' : s.tH.toFixed(2) + ' 미만') + '</b>' +
        (s.tH !== null ? ' → 이때 바로 상담사 연결되는 사람 비율 <b>' + pct(s.tHshare) + '</b>' : '') + '</li>');
      var lost = done().length - s.H.length - s.A.length;
      if (lost > 0) rec.push('<li>근거 부족으로 점수가 없는 파일 ' + lost + '개는 분포에서 빠졌습니다(현재 기준 성능에는 보류로 집계).</li>');
    } else rec.push('<li style="color:var(--sub)">사람·AI 음성을 각각 1개 이상 평가하면 권장 기준값을 계산합니다.</li>');
    $('recs').innerHTML = rec.join('');
  }

  function renderFiles() {
    var list = items.filter(function (it) {
      if (filterKey === 'all') return true;
      if (it.status !== 'done') return false;
      var k = opKey === 'both' ? it.kind1 : it.kind0;
      if (filterKey === 'gray') return k === 'GRAY';
      return (it.label === 'H' && k === 'AI') || (it.label === 'A' && k === 'HUMAN');
    });
    var head = '<tr><th>정답</th><th>파일</th><th>길이</th><th>신호 분석</th><th>탐지모델</th><th>신호+탐지</th><th>판정 (' + (opKey === 'both' ? '탐지모델 포함' : '신호 분석') + ')</th><th></th></tr>';
    if (!list.length) { $('files').innerHTML = head + '<tr><td colspan="8" style="text-align:center;color:var(--sub);padding:24px">' + (items.length ? '해당하는 파일이 없습니다.' : '추가한 파일이 여기에 표시됩니다.') + '</td></tr>'; return; }
    $('files').innerHTML = head + list.map(function (it) {
      var k = opKey === 'both' ? it.kind1 : it.kind0, wrong = it.status === 'done' && ((it.label === 'H' && k === 'AI') || (it.label === 'A' && k === 'HUMAN'));
      var verdict = it.status === 'done' ? (KIND[k] || '—') + (wrong ? ' ✕' : (k === 'GRAY' ? '' : ' ✓'))
        : it.status === 'run' ? '분석 중…' : it.status === 'err' ? '<span title="' + esc(it.err || '') + '" style="color:var(--orange)">오류</span>' : (it.file ? '대기' : '<span style="color:var(--faint)">파일 다시 필요</span>');
      return '<tr class="' + (wrong ? 'wrong' : '') + '"><td><button class="lab ' + it.label + '" data-id="' + it.id + '" aria-label="정답 바꾸기">' + LABEL[it.label] + '</button></td>' +
        '<td class="name" title="' + esc(it.name) + '">' + esc(it.name) + '</td>' +
        '<td>' + (it.dur ? it.dur.toFixed(1) + '초' : '') + '</td><td>' + f2(it.fused0) + '</td>' +
        '<td>' + (it.p === null || it.p === undefined ? (it.merr ? '<span title="' + esc(it.merr) + '">실패</span>' : '—') : Math.round(it.p * 100) + '%') + '</td>' +
        '<td>' + f2(it.fused1) + '</td><td>' + verdict + '</td>' +
        '<td><button class="x" data-del="' + it.id + '" aria-label="삭제"' + (it.status === 'run' ? ' disabled' : '') + '>×</button></td></tr>';
    }).join('');
  }

  function csv() {
    var rows = [['file', 'label', 'duration_sec', 'signal_score', 'signal_verdict', 'model_p_synthetic', 'combined_score', 'combined_verdict', 'error']];
    items.forEach(function (it) {
      if (it.status !== 'done' && it.status !== 'err') return;
      rows.push([it.name, it.label === 'H' ? 'human' : 'ai', it.dur ? it.dur.toFixed(2) : '', it.fused0 == null ? '' : it.fused0.toFixed(4), it.kind0 || '',
        it.p == null ? '' : it.p.toFixed(4), it.fused1 == null ? '' : it.fused1.toFixed(4), it.kind1 || '', it.err || it.merr || '']);
    });
    return rows.map(function (r) { return r.map(function (v) { v = String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }).join(','); }).join('\n');
  }

  // ---------------------------------------------------------- 화면 전환 (#eval)
  function route() {
    var ev = location.hash === '#eval';
    $('evalView').hidden = !ev; $('mainView').hidden = ev;
    $('tabEval').classList.toggle('on', ev); $('tabMain').classList.toggle('on', !ev);
    $('tabEval').setAttribute('aria-current', ev ? 'page' : 'false'); $('tabMain').setAttribute('aria-current', ev ? 'false' : 'page');
    if (ev) render();
    else window.dispatchEvent(new Event('resize'));   // 숨겨져 있던 파형을 다시 그림
  }
  $('tabMain').addEventListener('click', function (e) {
    e.preventDefault();
    try { history.replaceState(null, '', location.pathname + location.search); } catch (x) { location.hash = ''; }
    route();
  });

  // ---------------------------------------------------------- 이벤트
  function seg(id, set) {
    $(id).addEventListener('click', function (e) {
      var b = e.target.closest('button'); if (!b) return;
      Array.prototype.forEach.call(this.children, function (c) { c.classList.toggle('on', c === b); });
      set(b.dataset.k); render();
    });
  }
  seg('segOp', function (k) {
    opKey = k;
    $('opCap').textContent = 'AI ≥ 0.55 → 챗봇 · 사람 < 0.35 → 상담사 · 그 사이는 보류' + (k === 'both' ? ' · 탐지모델 점수를 판정에 반영한 경우' : ' · 판별 화면의 기본 설정');
  });
  seg('segDist', function (k) { distKey = k; });
  seg('segFilter', function (k) { filterKey = k; });
  ['H', 'A'].forEach(function (l) {
    var btn = $('add' + l), inp = $('ev' + l);
    btn.addEventListener('click', function () { inp.click(); });
    inp.addEventListener('change', function () { addFiles(this.files, l); this.value = ''; });
    btn.addEventListener('dragover', function (e) { e.preventDefault(); e.stopPropagation(); btn.classList.add('drag'); });
    btn.addEventListener('dragleave', function () { btn.classList.remove('drag'); });
    btn.addEventListener('drop', function (e) { e.preventDefault(); e.stopPropagation(); btn.classList.remove('drag'); addFiles(e.dataTransfer.files, l); });
  });
  $('evRun').addEventListener('click', runQueue);
  $('evClear').addEventListener('click', function () {
    if (this.dataset.confirm !== '1') { this.dataset.confirm = '1'; this.textContent = '한 번 더 누르면 삭제'; var b = this; setTimeout(function () { b.dataset.confirm = ''; b.textContent = '모두 지우기'; }, 3000); return; }
    this.dataset.confirm = ''; this.textContent = '모두 지우기';
    items = []; save(); $('evCsvBox').hidden = true; render();
  });
  $('evCopy').addEventListener('click', function () {
    var text = csv(), box = $('evCsvBox');
    function shown(msg) { box.value = text; box.hidden = false; box.select(); $('evStatus').textContent = msg; }
    if (navigator.clipboard && navigator.clipboard.writeText)
      navigator.clipboard.writeText(text).then(function () { $('evStatus').textContent = 'CSV를 복사했습니다. 엑셀에 붙여 넣으세요.'; box.hidden = true; },
        function () { shown('자동 복사가 막혀 아래에 표시했습니다. 선택해서 복사하세요.'); });
    else shown('아래 내용을 선택해서 복사하세요.');
  });
  $('files').addEventListener('click', function (e) {
    var b = e.target.closest('button'); if (!b) return;
    var id = +(b.dataset.id || b.dataset.del), it = items.filter(function (i) { return i.id === id; })[0]; if (!it) return;
    if (b.dataset.del) items = items.filter(function (i) { return i !== it; });
    else it.label = it.label === 'H' ? 'A' : 'H';
    save(); render();
  });
  window.addEventListener('hashchange', route);
  if (window.ResizeObserver) { distRO = new ResizeObserver(function () { if (!$('evalView').hidden) renderDist(); }); distRO.observe($('distFig')); }
  if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', function () { if (!$('evalView').hidden) renderDist(); });

  restore();
  route();
  window.__aivdEval = { add: addFiles, run: runQueue, get items() { return items; }, stats: stats };
})();
