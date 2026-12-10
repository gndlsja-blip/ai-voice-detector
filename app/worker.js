// 백그라운드 스레드 (태블릿에서 분석 중 화면이 멈추지 않도록)
//  · 기본: 신호 분석 엔진 실행
//  · type 'model': AI 탐지모델(AASIST) 실행 — 별도 워커 인스턴스에서 돌려 기본 판정을 늦추지 않음
importScripts('analyzer.js');
var modelReady = null;
self.onmessage = function (e) {
  var d = e.data;
  if (d && d.type === 'model') {
    if (!modelReady) { importScripts('aasist.js'); modelReady = self.AASIST.load(''); }
    modelReady.then(function () {
      var r = self.AASIST.scoreAudio(d.samples, d.sampleRate, d.startSec || 0, 3);
      self.postMessage({ ok: true, job: d.job, model: r });
    }).catch(function (err) {
      modelReady = null;
      self.postMessage({ ok: false, job: d.job, model: true, message: (err && err.message) || String(err) });
    });
    return;
  }
  try { self.postMessage({ ok: true, job: d.job, result: self.AIVD.run(d) }); }
  catch (err) { self.postMessage({ ok: false, job: d.job, message: err.message }); }
};
