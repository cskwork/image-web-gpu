/**
 * 얼굴 감지 엔진 (MediaPipe Face Landmarker 3.8 MB + 사람을 찾는 EfficientDet-Lite0 4.6 MB)
 * 모델 실행과 프레임 반복만 맡고, 판정 규칙은 face-rules.js에 있다.
 *
 * WASM은 설치된 패키지에 들어 있는 파일을 같은 출처에서 제공한다. CDN의 버전이 바뀌어도 영향을 받지 않는다.
 */

import { FaceLandmarker, ObjectDetector } from '@mediapipe/tasks-vision';
import wasmLoaderPath from '../node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_internal.js?url';
import wasmBinaryPath from '../node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_internal.wasm?url';
import { FACE_MODEL_URL, PERSON_MODEL_URL } from './config.js';
import { createDownloadMeter } from './download-meter.js';
import { createLiveJudge, judgeStill, readFaceMetrics } from './face-rules.js';
import { fetchWithCache, isCached } from './model-cache.js';

// requestAnimationFrame은 탭이 가려지면 멈춘다. 다른 탭에서 일하는 동안에도 판정해야 하므로 타이머를 쓴다.
const FRAME_INTERVAL_MS = 50;
const PERSON_INTERVAL_MS = 500; // 얼굴이 없는 동안 사람이 있는지 다시 확인하는 간격
const PERSON_SCORE = 0.3; // 놓치면 있는 사람을 "자리 비움"이라고 하므로 낮게 잡는다
const MAX_FACES = 4; // 사진에서 가장 큰 얼굴을 고르기 위해 여러 개를 찾는다

let landmarker = null;
let personDetector = null;
let runningMode = 'IMAGE';
let liveRun = null;

export const isReady = () => landmarker !== null;

export async function prepare(_modelId, { onProgress, signal } = {}) {
  if (landmarker) return;

  onProgress?.({ status: 'preparing', progress: 0, detail: '' });
  const [faceModel, personModel] = await downloadModels([FACE_MODEL_URL, PERSON_MODEL_URL], { onProgress, signal });
  signal?.throwIfAborted();
  onProgress?.({ status: 'preparing', progress: 100, detail: '' });

  const created = await createLandmarker(faceModel, 'GPU').catch((err) => {
    console.warn('GPU로 얼굴 감지를 실행하지 못해 CPU로 전환합니다:', err);
    return createLandmarker(faceModel, 'CPU');
  });
  let detector = null;
  try {
    signal?.throwIfAborted();
    detector = await createPersonDetector(personModel);
    signal?.throwIfAborted();
    // 첫 실행에는 GPU 준비 시간이 섞이므로 빈 그림으로 한 번 돌려, 화면에 보이는 시간이 분석 시간만 나타내게 한다
    const blank = Object.assign(document.createElement('canvas'), { width: 256, height: 256 });
    blank.getContext('2d').fillRect(0, 0, 256, 256);
    created.detect(blank);
    detector.detect(blank);
  } catch (err) {
    created.close();
    detector?.close();
    throw err;
  }
  landmarker = created;
  personDetector = detector;
  runningMode = 'IMAGE';
}

/** 저장되지 않은 파일의 크기를 먼저 물어 전체 진행률을 하나로 보여준다 */
async function downloadModels(urls, { onProgress, signal }) {
  const options = { mode: 'cors', credentials: 'omit', signal };
  const meter = createDownloadMeter();
  await Promise.all(urls.map(async (url) => {
    if (await isCached(url)) return;
    const head = await fetch(url, { ...options, method: 'HEAD' });
    if (!head.ok) throw new Error(`Fetch failed: ${head.status} ${url.split('/').pop()}`);
    meter.expect(url, Number(head.headers.get('content-length')) || 0);
  }));
  return Promise.all(urls.map(async (url) => {
    const response = await fetchWithCache(url, options, (received) => {
      meter.update(url, received);
      onProgress?.({ status: 'loading', progress: meter.percent(), detail: meter.label() });
    });
    return new Uint8Array(await response.arrayBuffer());
  }));
}

function createLandmarker(model, delegate) {
  return FaceLandmarker.createFromOptions(
    { wasmLoaderPath, wasmBinaryPath },
    {
      baseOptions: { modelAssetBuffer: model, delegate },
      runningMode: 'IMAGE',
      numFaces: MAX_FACES,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    },
  );
}

function createPersonDetector(model) {
  return ObjectDetector.createFromOptions(
    { wasmLoaderPath, wasmBinaryPath },
    {
      baseOptions: { modelAssetBuffer: model, delegate: 'CPU' },
      runningMode: 'IMAGE',
      categoryAllowlist: ['person'],
      scoreThreshold: PERSON_SCORE,
    },
  );
}

const countPeople = (image) => personDetector.detect(image).detections.length;

async function useMode(mode) {
  if (runningMode === mode) return;
  // 영상에서는 앞에 앉은 한 사람만 따라간다. 빈 얼굴 자리를 매 프레임 다시 찾지 않아 가볍다
  await landmarker.setOptions({ runningMode: mode, numFaces: mode === 'VIDEO' ? 1 : MAX_FACES });
  runningMode = mode;
}

/** @param {HTMLCanvasElement} canvas */
export async function analyzePhoto(canvas) {
  await useMode('IMAGE');
  const startedAt = performance.now();
  const result = landmarker.detect(canvas);
  const people = Math.max(countPeople(canvas), result.faceLandmarks.length);
  return { ...judgeStill(readFaceMetrics(result), people), elapsedMs: performance.now() - startedAt };
}

/** 카메라 영상을 계속 판정한다. 새 프레임마다 onVerdict를 부른다 */
export async function startLive(video, { onVerdict, onError }) {
  const run = (liveRun = {});
  await useMode('VIDEO');
  const judge = createLiveJudge();
  let lastFrameAt = -1;
  let people = 0;
  let peopleCheckedAt = -Infinity;

  const timer = setInterval(() => {
    if (liveRun !== run) {
      clearInterval(timer);
      return;
    }
    if (video.readyState < 2 || video.currentTime === lastFrameAt) return;
    lastFrameAt = video.currentTime;
    try {
      const now = performance.now();
      const metrics = readFaceMetrics(landmarker.detectForVideo(video, now));
      if (!metrics && now - peopleCheckedAt >= PERSON_INTERVAL_MS) {
        people = countPeople(video);
        peopleCheckedAt = now;
      }
      onVerdict({ ...judge(metrics, now, people), elapsedMs: performance.now() - now });
    } catch (err) {
      onError(err);
    }
  }, FRAME_INTERVAL_MS);
}

export function stopLive() {
  liveRun = null;
}
