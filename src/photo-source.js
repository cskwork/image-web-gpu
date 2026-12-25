/**
 * 사진 파일 검사와 디코딩. 파일은 브라우저 메모리에서만 다룬다.
 */

export const MAX_PHOTOS = 12;
const MAX_FILE_BYTES = 30 * 1024 * 1024;
const MAX_SIDE = 1280; // 판정과 화면 표시에 충분한 크기로 줄여 메모리를 아낀다

/**
 * 고른 파일을 분석할 것과 거절할 것으로 나눈다.
 * @returns {{ accepted: File[], rejected: { name: string, reason: string }[] }}
 */
export function sortPhotoFiles(files) {
  const accepted = [];
  const rejected = [];
  for (const file of files) {
    const reason = rejectReason(file, accepted.length);
    if (reason) rejected.push({ name: file.name, reason });
    else accepted.push(file);
  }
  return { accepted, rejected };
}

function rejectReason(file, acceptedCount) {
  if (!file.type.startsWith('image/')) return '이미지 파일이 아닙니다';
  if (file.size === 0) return '빈 파일입니다';
  if (file.size > MAX_FILE_BYTES) return '30 MB보다 큽니다';
  if (acceptedCount >= MAX_PHOTOS) return `한 번에 ${MAX_PHOTOS}장까지 분석합니다`;
  return null;
}

/** 거절된 파일을 한 번에 알린다 */
export function rejectionMessage(rejected) {
  if (rejected.length === 0) return '';
  const [first] = rejected;
  const name = first.name.length > 40 ? `${first.name.slice(0, 37)}...` : first.name;
  return rejected.length === 1
    ? `“${name}” 파일을 분석하지 못했습니다. 이유: ${first.reason}.`
    : `파일 ${rejected.length}개를 분석하지 못했습니다. 첫 번째 파일 “${name}”의 이유: ${first.reason}.`;
}

/**
 * 분석 결과를 적을 항목을 고른다. 모델이나 크기를 바꿔 다시 분석하면 앞 결과를 남겨 비교할 수 있게 한다.
 * @param {string} setup - 모델과 이미지 크기를 나타내는 값
 * @returns {object|null} 덮어쓸 항목. 새 항목이 필요하면 null
 */
export function entryForRun(photos, photo, setup) {
  if (!photo.verdict) return photo;
  return photos.find((other) => other.image === photo.image && other.setup === setup) ?? null;
}

/** 이미지를 방향 정보대로 펼치고 줄여서 캔버스로 돌려준다 */
export async function decodePhoto(blob) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas;
}
