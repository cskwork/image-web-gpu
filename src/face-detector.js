/**
 * 얼굴 감지 엔진 (MediaPipe Face Landmarker, 약 3.8 MB)
 * 모델 실행과 프레임 반복만 맡고, 판정 규칙은 face-rules.js에 있다.
 *
 * WASM은 설치된 패키지에 들어 있는 파일을 같은 출처에서 제공한다. CDN의 버전이 바뀌어도 영향을 받지 않는다.
 */

import { FaceLandmarker } from '@mediapipe/tasks-vision';
import wasmLoaderPath from '../node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_internal.js?url';
import wasmBinaryPath from '../node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_internal.wasm?url';
import { FACE_MODEL_URL } from './config.js';
import { createDownloadMeter } from './download-meter.js';
import { createLiveJudge, judgeStill, readFaceMetrics } from './face-rules.js';
import { fetchWithCache } from './model-cache.js';

// requestAnimationFrame은 탭이 가려지면 멈춘다. 다른 탭에서 일하는 동안에도 판정해야 하므로 타이머를 쓴다.
const FRAME_INTERVAL_MS = 50;

let landmarker = null;
let runningMode = 'IMAGE';
let liveRun = null;

export const isReady = () => landmarker !== null;

export async function prepare(_modelId, { onProgress, signal } = {}) {
  if (landmarker) return;

  onProgress?.({ status: 'preparing', progress: 0, detail: '' });
  let meter = null;
  const response = await fetchWithCache(
    FACE_MODEL_URL,
    { mode: 'cors', credentials: 'omit', signal },
    (received, total) => {
      if (!meter) {
        meter = createDownloadMeter();
        meter.expect(FACE_MODEL_URL, total);
      }
      meter.update(FACE_MODEL_URL, received);
      onProgress?.({ status: 'loading', progress: meter.percent(), detail: meter.label() });
    },
  );
  const model = new Uint8Array(await response.arrayBuffer());
  signal?.throwIfAborted();
  onProgress?.({ status: 'preparing', progress: 100, detail: '' });

  const created = await createLandmarker(model, 'GPU').catch((err) => {
    console.warn('GPU로 얼굴 감지를 실행하지 못해 CPU로 전환합니다:', err);
    return createLandmarker(model, 'CPU');
  });
  if (signal?.aborted) {
    created.close();
    signal.throwIfAborted();
  }
  landmarker = created;
  runningMode = 'IMAGE';
}

function createLandmarker(model, delegate) {
  return FaceLandmarker.createFromOptions(
    { wasmLoaderPath, wasmBinaryPath },
    {
      baseOptions: { modelAssetBuffer: model, delegate },
      runningMode: 'IMAGE',
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    },
  );
}

async function useMode(mode) {
  if (runningMode === mode) return;
  await landmarker.setOptions({ runningMode: mode });
  runningMode = mode;
}

/** @param {HTMLCanvasElement} canvas */
export async function analyzePhoto(canvas) {
  await useMode('IMAGE');
  return judgeStill(readFaceMetrics(landmarker.detect(canvas)));
}

/** 카메라 영상을 계속 판정한다. 새 프레임마다 onVerdict를 부른다 */
export async function startLive(video, { onVerdict, onError }) {
  const run = (liveRun = {});
  await useMode('VIDEO');
  const judge = createLiveJudge();
  let lastFrameAt = -1;

  const timer = setInterval(() => {
    if (liveRun !== run) {
      clearInterval(timer);
      return;
    }
    if (video.readyState < 2 || video.currentTime === lastFrameAt) return;
    lastFrameAt = video.currentTime;
    try {
      const now = performance.now();
      onVerdict(judge(readFaceMetrics(landmarker.detectForVideo(video, now)), now));
    } catch (err) {
      onError(err);
    }
  }, FRAME_INTERVAL_MS);
}

export function stopLive() {
  liveRun = null;
}
