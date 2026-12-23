/**
 * 얼굴 감지 결과를 집중 · 산만 · 부재로 판정하는 규칙.
 * MediaPipe나 DOM에 의존하지 않으며, 시각은 인자로 받아 테스트할 수 있다.
 */

import { FocusStatus } from './focus-analyzer.js';

export const LIMITS = {
  yaw: 40, // 고개 좌우 (도)
  pitch: 35, // 고개 위아래 (도)
  blink: 0.45, // 눈 감김 점수, 양쪽 눈 모두 넘어야 한다
  lookOut: 0.6, // 시선이 바깥쪽을 향한 점수
  lookDown: 0.7, // 시선이 아래를 향한 점수
  quality: 0.03, // 눈 관련 점수 합. 뒤통수나 머리카락만 보이면 0에 가깝다
};

const EYES_CLOSED_MS = 800; // 이보다 짧으면 깜빡임으로 본다
const HOLD_MS = 400; // 새 판정이 이만큼 유지되어야 등을 바꾼다
const SMOOTHING = 0.15;

const EYE_SCORES = [
  'eyeBlinkLeft', 'eyeBlinkRight',
  'eyeLookDownLeft', 'eyeLookDownRight',
  'eyeLookInLeft', 'eyeLookInRight',
  'eyeLookOutLeft', 'eyeLookOutRight',
  'eyeLookUpLeft', 'eyeLookUpRight',
  'eyeSquintLeft', 'eyeSquintRight',
  'eyeWideLeft', 'eyeWideRight',
];

/** FaceLandmarker 결과에서 판정에 쓰는 값만 뽑는다. 얼굴이 없으면 null */
export function readFaceMetrics(result) {
  const landmarks = result?.faceLandmarks?.[0];
  if (!landmarks?.length) return null;

  const scores = new Map(
    (result.faceBlendshapes?.[0]?.categories ?? []).map((c) => [c.categoryName, c.score]),
  );
  const score = (name) => scores.get(name) ?? 0;
  const { yaw, pitch } = headPose(landmarks, result.facialTransformationMatrixes?.[0]?.data);

  return {
    yaw: Math.abs(yaw),
    pitch: Math.abs(pitch),
    blink: Math.min(score('eyeBlinkLeft'), score('eyeBlinkRight')),
    lookOut: Math.max(score('eyeLookOutLeft'), score('eyeLookOutRight')),
    lookDown: (score('eyeLookDownLeft') + score('eyeLookDownRight')) / 2,
    quality: EYE_SCORES.reduce((sum, name) => sum + score(name), 0),
    box: boundingBox(landmarks),
  };
}

function headPose(landmarks, matrix) {
  const toDegrees = 180 / Math.PI;
  if (matrix?.length >= 16) {
    return {
      yaw: Math.atan2(matrix[8], matrix[10]) * toDegrees,
      pitch: Math.asin(Math.max(-1, Math.min(1, -matrix[9]))) * toDegrees,
    };
  }
  // 변환 행렬이 없으면 코와 양쪽 귀 사이의 거리 비율로 추정한다
  const [nose, leftEar, rightEar] = [landmarks[1], landmarks[234], landmarks[454]];
  const left = Math.hypot(nose.x - leftEar.x, nose.y - leftEar.y);
  const right = Math.hypot(nose.x - rightEar.x, nose.y - rightEar.y);
  return { yaw: (left / (right + 0.001) - 1) * 60, pitch: (nose.y - 0.5) * 40 };
}

function boundingBox(landmarks) {
  const xs = landmarks.map((p) => p.x);
  const ys = landmarks.map((p) => p.y);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return { x, y, width: Math.max(...xs) - x, height: Math.max(...ys) - y };
}

function decide(metrics, eyesClosed) {
  if (!metrics) return [FocusStatus.ABSENT, '얼굴이 보이지 않습니다.'];
  if (metrics.quality < LIMITS.quality) return [FocusStatus.DISTRACTED, '얼굴을 뚜렷하게 확인할 수 없습니다.'];
  if (eyesClosed) return [FocusStatus.DISTRACTED, '눈을 감고 있습니다.'];
  if (metrics.yaw > LIMITS.yaw) return [FocusStatus.DISTRACTED, '고개가 옆으로 돌아가 있습니다.'];
  if (metrics.pitch > LIMITS.pitch) return [FocusStatus.DISTRACTED, '고개가 위나 아래를 향해 있습니다.'];
  if (metrics.lookOut > LIMITS.lookOut || metrics.lookDown > LIMITS.lookDown) {
    return [FocusStatus.DISTRACTED, '시선이 화면을 벗어나 있습니다.'];
  }
  return [FocusStatus.FOCUSED, '얼굴과 시선이 화면을 향해 있습니다.'];
}

const toVerdict = ([status, reason], metrics) => ({
  status,
  reason,
  evidence: evidenceOf(metrics),
  box: metrics?.box ?? null,
});

/** 사진 한 장의 판정: 지속 시간을 알 수 없으므로 보이는 그대로 판정한다 */
export function judgeStill(metrics) {
  return toVerdict(decide(metrics, (metrics?.blink ?? 0) > LIMITS.blink), metrics);
}

/**
 * 연속 프레임의 판정기. 고개 각도를 평활화하고, 깜빡임과 순간적인 흔들림을 걸러낸다.
 * 카메라를 다시 켤 때마다 새로 만든다.
 */
export function createLiveJudge() {
  let pose = null;
  let eyesClosedSince = null;
  let settled = null; // 현재 켜진 등의 [status, reason]
  let candidate = null; // { status, since }

  return (raw, now) => {
    let metrics = raw;
    if (raw) {
      const mix = (prev, next) => prev * (1 - SMOOTHING) + next * SMOOTHING;
      pose = pose
        ? { yaw: mix(pose.yaw, raw.yaw), pitch: mix(pose.pitch, raw.pitch) }
        : { yaw: raw.yaw, pitch: raw.pitch };
      metrics = { ...raw, ...pose };
      eyesClosedSince = raw.blink > LIMITS.blink ? eyesClosedSince ?? now : null;
    } else {
      pose = null;
      eyesClosedSince = null;
    }

    const eyesClosed = eyesClosedSince !== null && now - eyesClosedSince > EYES_CLOSED_MS;
    const next = decide(metrics, eyesClosed);

    if (!settled || next[0] === settled[0]) {
      settled = next;
      candidate = null;
    } else if (candidate?.status !== next[0]) {
      candidate = { status: next[0], since: now };
    } else if (now - candidate.since >= HOLD_MS) {
      settled = next;
      candidate = null;
    }
    return toVerdict(settled, metrics);
  };
}

/** 판정에 쓴 값과 기준을 화면에 보여주기 위한 목록 */
function evidenceOf(metrics) {
  if (!metrics) return [{ label: '얼굴', text: '찾지 못함' }];
  const row = (label, key, unit = '') => ({
    label,
    value: metrics[key],
    limit: LIMITS[key],
    unit,
    exceeded: metrics[key] > LIMITS[key],
  });
  return [
    row('고개 좌우', 'yaw', '°'),
    row('고개 위아래', 'pitch', '°'),
    row('눈 감김', 'blink'),
    row('바깥쪽 시선', 'lookOut'),
    row('아래쪽 시선', 'lookDown'),
  ];
}
