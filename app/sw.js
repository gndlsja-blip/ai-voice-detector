// AI 음성 판별 - 오프라인 실행용 서비스 워커
//  · 화면·분석 코드(html, js): 네트워크 우선 → 새 버전이 바로 반영되고, 오프라인이면 저장본 사용
//  · 예시 음성·아이콘 등 큰/고정 파일: 저장본 우선 → 즉시 열리고, 뒤에서 조용히 갱신
var CACHE = 'aivd-v4';
var CORE = ['./', 'index.html', 'analyzer.js', 'worker.js', 'eval.js', 'aasist.js', 'aasist.wasm', 'aasist-weights.json', 'manifest.webmanifest', 'icon-512.png', 'samples.js'];
var STATIC = /\/(samples\.js|icon-512\.png|manifest\.webmanifest|aasist\.wasm|aasist-weights\.json)$/;

self.addEventListener('install', function (e) {
  e.waitUntil(caches.open(CACHE).then(function (c) {
    // 하나가 실패해도 나머지는 저장 (addAll은 하나만 실패해도 전부 취소됨)
    return Promise.all(CORE.map(function (u) { return c.add(u).catch(function () { }); }));
  }).then(function () { return self.skipWaiting(); }));
});

self.addEventListener('activate', function (e) {
  e.waitUntil(caches.keys().then(function (keys) {
    return Promise.all(keys.filter(function (k) { return k.indexOf('aivd-') === 0 && k !== CACHE; })
      .map(function (k) { return caches.delete(k); }));
  }).then(function () { return self.clients.claim(); }));
});

function put(req, res) {
  if (res && res.ok && res.type === 'basic') {
    var copy = res.clone();
    caches.open(CACHE).then(function (c) { c.put(req, copy); });
  }
  return res;
}
function fromCache(req) {
  return caches.match(req).then(function (r) {
    return r || caches.match(req, { ignoreSearch: true }).then(function (r2) {
      if (r2) return r2;
      if (req.mode === 'navigate') return caches.match('index.html');
      return Response.error();
    });
  });
}

self.addEventListener('fetch', function (e) {
  var req = e.request, url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin) return;
  if (STATIC.test(url.pathname)) {
    e.respondWith(fromCache(req).then(function (hit) {
      var net = fetch(req).then(function (res) { return put(req, res); });
      if (hit && hit.type !== 'error') { e.waitUntil(net.catch(function () { })); return hit; }
      return net;
    }));
    return;
  }
  e.respondWith(fetch(req).then(function (res) { return put(req, res); }).catch(function () { return fromCache(req); }));
});
