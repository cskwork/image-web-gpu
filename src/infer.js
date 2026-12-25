/**
 * 비전 언어 모델 엔진 (LFM2-VL, ONNX Runtime Web)
 * 한 장을 모델에 보여주고 짧은 질문의 답으로 판정한다. 얼굴 감지 엔진과 함수 구성이 같다.
 */

import { cleanQuestion, judgeByQuestions } from './focus-analyzer.js';
import { captureFrame, frameToDataURL } from './webcam.js';
import { getWebGPUInference } from './webgpu-inference.js';

const MAX_NEW_TOKENS = 8; // 예 / 아니요만 읽으면 되므로 뒤에 붙는 설명은 생성하지 않는다
const MAX_ANSWER_TOKENS = 96; // 직접 쓴 질문에는 한두 문장까지 답하게 한다
const WARM_UP_SIZE = 384;
const RETRY_MS = 1500;

const ANSWER_TIMEOUT_MS = 120_000; // CPU로 실행할 때도 넘지 않을 만큼 길게 잡는다

const engine = getWebGPUInference();
let liveRun = null;
let queue = Promise.resolve();

export const isReady = (modelId) => engine.isModelLoaded() && engine.getCurrentModelId() === modelId;

export async function prepare(modelId, { onProgress, signal } = {}) {
  await queue; // 실행 중인 추론이 끝나야 이전 세션을 해제할 수 있다
  await engine.loadModel(modelId, { progressCallback: onProgress, signal });
  signal?.throwIfAborted();
  // 첫 실행에는 GPU 셰이더를 만드는 시간이 섞인다. 화면에 보이는 시간이 분석 시간만 나타내게 빈 그림으로 먼저 돌린다
  onProgress?.({ status: 'preparing', progress: 100, detail: '' });
  const blank = Object.assign(document.createElement('canvas'), { width: WARM_UP_SIZE, height: WARM_UP_SIZE });
  await judge(frameToDataURL(blank, WARM_UP_SIZE));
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
function enqueue(dataURL, useAsk) {
  const run = queue.then(async () => {
    engine.clearImageCache(); // 이미지 임베딩은 같은 이미지에 대한 질문끼리만 다시 쓴다
    const startedAt = performance.now();
    const result = await useAsk((question, maxNewTokens) => answerInTime(engine.generate(
      [{ role: 'user', content: [{ type: 'image', value: dataURL }, { type: 'text', value: question }] }],
      { maxNewTokens },
    )));
    return { ...result, elapsedMs: performance.now() - startedAt };
  });
  queue = run.catch(() => {});
  return run;
}

const judge = (dataURL) =>
  enqueue(dataURL, (ask) => judgeByQuestions((question) => ask(question, MAX_NEW_TOKENS)));

export async function analyzePhoto(canvas, { resolution }) {
  return judge(frameToDataURL(canvas, resolution));
}

/** 사용자가 쓴 질문 하나에 답한다. 답은 다듬지 않고 그대로 보여준다 */
export async function askPhoto(canvas, question, { resolution }) {
  return enqueue(frameToDataURL(canvas, resolution), async (ask) => ({
    answer: String((await ask(cleanQuestion(question), MAX_ANSWER_TOKENS)) ?? '').trim(),
  }));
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
