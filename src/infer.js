/**
 * 비전 언어 모델 엔진 (LFM2-VL, ONNX Runtime Web)
 * 한 장을 모델에 보여주고 짧은 질문의 답으로 판정한다. 얼굴 감지 엔진과 함수 구성이 같다.
 */

import { judgeByQuestions } from './focus-analyzer.js';
import { captureFrame, frameToDataURL } from './webcam.js';
import { getWebGPUInference } from './webgpu-inference.js';

const MAX_NEW_TOKENS = 8; // 예 / 아니요만 읽으면 되므로 뒤에 붙는 설명은 생성하지 않는다
const RETRY_MS = 1500;

const ANSWER_TIMEOUT_MS = 120_000; // CPU로 실행할 때도 넘지 않을 만큼 길게 잡는다

const engine = getWebGPUInference();
let liveRun = null;
let queue = Promise.resolve();

export const isReady = (modelId) => engine.isModelLoaded() && engine.getCurrentModelId() === modelId;

export async function prepare(modelId, { onProgress, signal } = {}) {
  await queue; // 실행 중인 추론이 끝나야 이전 세션을 해제할 수 있다
  await engine.loadModel(modelId, { progressCallback: onProgress, signal });
}

/** GPU가 응답하지 않으면 추론이 끝나지 않으므로 화면이 계속 기다리지 않게 한다. 런타임은 새로고침해야 복구된다 */
function answerInTime(answer) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => {
      engine.dispose();
      reject(new DOMException('모델이 제한 시간 안에 답하지 않았습니다.', 'TimeoutError'));
    }, ANSWER_TIMEOUT_MS);
  });
  return Promise.race([answer, timeout]).finally(() => clearTimeout(timer));
}

/** ONNX 세션은 동시에 실행할 수 없으므로 한 건씩 차례로 판정한다 */
function judge(dataURL) {
  const run = queue.then(() => {
    engine.clearImageCache(); // 이미지 임베딩은 같은 이미지에 대한 질문끼리만 다시 쓴다
    return judgeByQuestions((question) => answerInTime(engine.generate(
      [{ role: 'user', content: [{ type: 'image', value: dataURL }, { type: 'text', value: question }] }],
      { maxNewTokens: MAX_NEW_TOKENS },
    )));
  });
  queue = run.catch(() => {});
  return run;
}

export async function analyzePhoto(canvas, { resolution }) {
  return judge(frameToDataURL(canvas, resolution));
}

/** 한 프레임의 판정이 끝나면 바로 다음 프레임을 판정한다 */
export async function startLive(video, { getResolution, onVerdict, onAnalyzing, onError }) {
  const run = (liveRun = {});
  const isCurrent = () => liveRun === run;

  (async () => {
    while (isCurrent()) {
      try {
        onAnalyzing();
        const verdict = await judge(captureFrame(video, getResolution()));
        if (isCurrent()) onVerdict(verdict);
      } catch (err) {
        if (!isCurrent()) return;
        onError(err);
        await new Promise((resolve) => setTimeout(resolve, RETRY_MS)); // 오류가 반복될 때 GPU를 계속 쓰지 않는다
      }
    }
  })();
}

export function stopLive() {
  liveRun = null;
}
