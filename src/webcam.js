/**
 * 웹캠 스트림 관리와 프레임 캡처
 */

let stream = null;
let ticket = 0; // 권한 창이 열려 있는 동안 중지했는지 구별한다

const WARM_UP_MS = 500; // 첫 프레임이 검게 나오는 카메라가 있다

/**
 * @param {HTMLVideoElement} video
 * @param {{ onEnded: () => void }} options - 카메라가 분리되거나 권한이 회수되었을 때 호출
 */
export async function startWebcam(video, { onEnded }) {
  stopWebcam(video);
  const mine = ticket;
  const opened = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
  });
  if (mine !== ticket) {
    opened.getTracks().forEach((track) => track.stop());
    throw new Error('카메라를 여는 동안 중지했습니다.');
  }
  stream = opened;
  stream.getVideoTracks()[0].addEventListener('ended', onEnded);

  video.srcObject = stream;
  await video.play();
  await new Promise((resolve) => setTimeout(resolve, WARM_UP_MS));
}

export function stopWebcam(video) {
  ticket += 1;
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
}

/** 영상 중앙을 정사각형으로 잘라 JPEG data URL로 만든다 */
export function captureFrame(video, resolution) {
  const { videoWidth: width, videoHeight: height } = video;
  const size = Math.min(width, height);
  if (!size) throw new Error('카메라 프레임이 아직 준비되지 않았습니다.');
  return toDataURL(video, [(width - size) / 2, (height - size) / 2, size, size], resolution, resolution);
}

/** 사진은 자르지 않고 긴 변을 해상도에 맞춘다 */
export function frameToDataURL(canvas, resolution) {
  const scale = Math.min(1, resolution / Math.max(canvas.width, canvas.height));
  const width = Math.max(1, Math.round(canvas.width * scale));
  const height = Math.max(1, Math.round(canvas.height * scale));
  return toDataURL(canvas, [0, 0, canvas.width, canvas.height], width, height);
}

function toDataURL(source, crop, width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  canvas.getContext('2d').drawImage(source, ...crop, 0, 0, width, height);
  return canvas.toDataURL('image/jpeg', 0.85);
}
