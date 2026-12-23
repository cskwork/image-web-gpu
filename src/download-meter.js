/**
 * 여러 파일을 내려받을 때의 전체 진행률.
 * 이미 저장된 파일은 등록하지 않으므로 표시되는 용량은 실제로 받을 양이다.
 */

const MB = 1e6; // 모델 목록에 적힌 용량과 같은 단위

export function createDownloadMeter() {
  const files = new Map(); // url → { size, received }

  const sum = (key) => [...files.values()].reduce((total, f) => total + f[key], 0);

  return {
    expect(url, size) {
      files.set(url, { size, received: 0 });
    },
    update(url, received) {
      const file = files.get(url);
      if (file) file.received = Math.min(received, file.size);
    },
    percent() {
      const total = sum('size');
      return total > 0 ? Math.floor((sum('received') / total) * 100) : 0;
    },
    label() {
      const total = sum('size');
      const digits = total < 10 * MB ? 1 : 0;
      return `${(sum('received') / MB).toFixed(digits)} / ${(total / MB).toFixed(digits)} MB`;
    },
  };
}
