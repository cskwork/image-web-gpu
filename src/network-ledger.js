import { isModelHost } from './config.js';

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

/**
 * 센 결과를 문장으로 바꾼다. 모델 파일을 받는 요청을 사진을 보낸 것으로 읽지 않도록 나누어 말한다.
 * @param {string[]} hosts - 요청마다 하나씩 들어 있는 호스트
 * @param {'camera' | 'photo'} source
 */
export function ledgerMessage(hosts, source) {
  const others = hosts.filter((host) => !isModelHost(host));
  const list = (items) => [...new Set(items)].join(', ');
  if (others.length > 0) {
    return {
      isSafe: false,
      claim: '모델 파일과 관계없는 요청이 있습니다.',
      detail: `분석을 시작한 뒤 ${list(others)}에 ${others.length}건을 요청했습니다.`,
    };
  }
  return {
    isSafe: true,
    claim: source === 'camera' ? '영상을 어디에도 보내지 않았습니다.' : '사진을 어디에도 보내지 않았습니다.',
    detail: hosts.length === 0
      ? '분석을 시작한 뒤 다른 서버와 통신한 기록이 없습니다.'
      : `모델 파일을 내려받는 요청만 ${hosts.length}건 있었습니다(${list(hosts)}).`,
  };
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
