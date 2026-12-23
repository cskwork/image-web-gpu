/**
 * 분석을 시작한 뒤 이 페이지가 다른 서버로 보낸 요청을 센다.
 * "사진과 영상을 보내지 않는다"는 설명을 사용자가 직접 확인할 수 있게 한다.
 */

/** 다른 출처로 나간 http(s) 요청의 호스트 목록 (data:, blob:은 네트워크를 쓰지 않는다) */
export function externalHosts(entries, { origin, since }) {
  return entries
    .filter((entry) => entry.startTime >= since)
    .map((entry) => new URL(entry.name, origin))
    .filter((url) => /^https?:$/.test(url.protocol) && url.origin !== origin)
    .map((url) => url.host);
}

export function createNetworkLedger(onChange) {
  let since = Infinity;
  let hosts = [];

  const observer = new PerformanceObserver((list) => {
    const found = externalHosts(list.getEntries(), { origin: location.origin, since });
    if (found.length === 0) return;
    hosts = [...hosts, ...found];
    onChange(hosts);
  });
  observer.observe({ type: 'resource' });

  return {
    start() {
      since = performance.now();
      hosts = [];
      onChange(hosts);
    },
  };
}
