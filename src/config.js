/**
 * 분석 모델 목록과 선택 규칙
 * 얼굴 감지(MediaPipe, 모든 기기) + 비전 언어 모델 450M / 1.6B (데스크톱)
 */

export const FACE_MODEL_ID = 'face-landmarker';
export const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
// 얼굴이 없을 때 사람도 없는지 확인한다. 이것이 없으면 뒤돌아선 사람을 "자리 비움"이라고 말하게 된다
export const PERSON_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite';

const HF_450M = 'https://huggingface.co/onnx-community/LFM2-VL-450M-ONNX/resolve/main';
const HF_1_6B = 'https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main';

// 분할된 외부 데이터 파일 개수 (2GB 초과 시)
export const EXTERNAL_DATA_FILE_COUNTS = {
  'decoder_fp16': 2,
};

// 모델 아키텍처별 컴포넌트 이름 매핑
const ARCH_450M = {
  embedTokens: 'embed_tokens',
  visionEncoder: 'vision_encoder',
  decoder: 'decoder_model_merged',
  cacheType: 'float16',
};

const ARCH_1_6B = {
  embedTokens: 'embed_tokens',
  visionEncoder: 'embed_images',
  decoder: 'decoder',
  cacheType: 'float32',
};

// 모델 구성 (UI에는 기술명을 숨기고 용도/크기만 표시)
export const MODELS = {
  // === 얼굴 감지 (WebGPU 불필요) ===
  [FACE_MODEL_ID]: {
    id: FACE_MODEL_ID,
    kind: 'face',
    label: '얼굴 감지',
    summary: '고개 방향과 눈을 재서 실시간으로 판정합니다. WebGPU가 없어도 됩니다.',
    size: '약 8.4 MB',
  },
  // === 450M 모델 ===
  'LFM2-VL-450M-Q4F16': {
    id: 'LFM2-VL-450M-Q4F16',
    path: HF_450M,
    kind: 'vlm',
    label: '비전 모델 기본',
    summary: '장면 전체를 보고 정해진 질문 세 개에 답합니다. 사진 화면에서는 질문을 직접 쓸 수도 있습니다.',
    size: '약 316 MB',
    isEnglishOnly: true, // 한국어로 물으면 중국어로 엉뚱한 답을 한다 (2026-12-25 확인)
    arch: ARCH_450M,
    quantization: { decoder: 'q4f16', visionEncoder: 'q4f16' },
  },
  // === 1.6B 모델 (데스크톱/고성능) ===
  'LFM2.5-VL-1.6B-merge-linear-Q4-Q4': {
    id: 'LFM2.5-VL-1.6B-merge-linear-Q4-Q4',
    path: HF_1_6B,
    kind: 'vlm',
    label: '비전 모델 고성능',
    summary: '같은 방식의 더 큰 모델입니다. 메모리를 더 많이 씁니다.',
    size: '약 1.8 GB',
    arch: ARCH_1_6B,
    quantization: { decoder: 'q4', visionEncoder: 'q4' },
  },
  'LFM2.5-VL-1.6B-merge-linear-Q4-FP16': {
    id: 'LFM2.5-VL-1.6B-merge-linear-Q4-FP16',
    path: HF_1_6B,
    kind: 'vlm',
    label: '비전 모델 고정밀',
    summary: '고성능 모델에서 이미지를 읽는 부분의 정밀도를 높였습니다.',
    size: '약 2.3 GB',
    arch: ARCH_1_6B,
    quantization: { decoder: 'q4', visionEncoder: 'fp16' },
  },
};

const ENV_DEFAULT_MODEL = import.meta.env?.VITE_DEFAULT_MODEL;

export function getModelConfig(modelId) {
  return MODELS[modelId];
}

/** 휴대전화에서는 비전 언어 모델이 메모리 부족으로 종료되므로 얼굴 감지만 제공한다 (ADR 0001) */
export function getAvailableModels({ isMobile = false } = {}) {
  return Object.values(MODELS).filter((m) => !isMobile || m.kind === 'face');
}

/** 처음 고를 모델: 사용자가 저장한 선택 → 빌드 설정 → 얼굴 감지 */
export function chooseModelId({ isMobile = false, saved = null, envDefault = ENV_DEFAULT_MODEL } = {}) {
  const ids = getAvailableModels({ isMobile }).map((m) => m.id);
  return [saved, envDefault].find((id) => ids.includes(id)) ?? FACE_MODEL_ID;
}

/** 비전 언어 모델의 ONNX 그래프 파일 이름 (양자화 접미사 포함) */
export function graphNames({ arch, quantization }) {
  const { decoder, visionEncoder } = quantization;
  return {
    embedTokens: `${arch.embedTokens}_${decoder.includes('f16') ? decoder : 'fp16'}`,
    visionEncoder: `${arch.visionEncoder}_${visionEncoder}`,
    decoder: `${arch.decoder}_${decoder}`,
  };
}

/** 그래프 하나를 이루는 파일의 URL. 가중치는 모두 외부 데이터 파일에 있다 */
export function graphFiles(basePath, name) {
  const count = EXTERNAL_DATA_FILE_COUNTS[name] ?? 1;
  const data = Array.from({ length: count }, (_, i) => `${name}.onnx_data${i ? `_${i}` : ''}`);
  return {
    graph: `${basePath}/onnx/${name}.onnx`,
    data: data.map((path) => ({ path, url: `${basePath}/onnx/${path}` })),
  };
}

/** 모델 파일을 받는 서버. 이 밖으로 나간 요청은 모델 내려받기가 아니다 */
export const isModelHost = (host) => {
  const known = new Set(Object.values(MODELS).flatMap(requiredUrls).map((url) => new URL(url).host));
  return known.has(host) || host.endsWith('.hf.co');
};

/** 모델이 브라우저에 모두 저장되어 있는지 판정할 때 쓰는 파일 목록 */
export function requiredUrls(model) {
  if (model.kind === 'face') return [FACE_MODEL_URL, PERSON_MODEL_URL];
  return Object.values(graphNames(model)).flatMap((name) => {
    const { graph, data } = graphFiles(model.path, name);
    return [graph, ...data.map((d) => d.url)];
  });
}
