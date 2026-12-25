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

/** FaceLandmarker 결과에서 판정에 쓰는 값만 뽑는다. 여러 명이면 가장 크게 나온 얼굴을 고른다. 얼굴이 없으면 null */
export function readFaceMetrics(result) {
  const faces = (result?.faceLandmarks ?? []).map((points, index) => ({ points, index, box: boundingBox(points) }));
  if (faces.length === 0) return null;
  const area = ({ box }) => box.width * box.height;
  const { points: landmarks, index, box } = faces.reduce((a, b) => (area(b) > area(a) ? b : a));

  const scores = new Map(
    (result.faceBlendshapes?.[index]?.categories ?? []).map((c) => [c.categoryName, c.score]),
  );
  const score = (name) => scores.get(name) ?? 0;
  const { yaw, pitch } = headPose(landmarks, result.facialTransformationMatrixes?.[index]?.data);

  return {
    yaw: Math.abs(yaw),
    pitch: Math.abs(pitch),
    isDown: pitch > 0,
    blink: Math.min(score('eyeBlinkLeft'), score('eyeBlinkRight')),
    lookOut: Math.max(score('eyeLookOutLeft'), score('eyeLookOutRight')),
    lookDown: (score('eyeLookDownLeft') + score('eyeLookDownRight')) / 2,
    quality: EYE_SCORES.reduce((sum, name) => sum + score(name), 0),
    box,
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

/**
 * 확실히 본 것만 말한다. 얼굴을 못 찾은 것과 사람이 없는 것은 다르고,
 * 고개를 숙이거나 돌리면 눈꺼풀 점수를 믿을 수 없으므로 고개를 눈보다 먼저 본다.
 */
function decide(metrics, eyesClosed, people) {
  if (!metrics) {
    return people > 0
      ? [FocusStatus.UNKNOWN, '사람은 보이지만 얼굴을 찾지 못했습니다.']
      : [FocusStatus.ABSENT, '사람이 보이지 않습니다.'];
  }
  if (metrics.quality < LIMITS.quality) return [FocusStatus.UNKNOWN, '얼굴을 뚜렷하게 확인할 수 없습니다.'];
  if (metrics.pitch > LIMITS.pitch) {
    return [FocusStatus.DISTRACTED, metrics.isDown ? '고개를 숙이고 있습니다.' : '고개를 들어 위를 보고 있습니다.'];
  }
  if (metrics.yaw > LIMITS.yaw) return [FocusStatus.DISTRACTED, '고개가 옆으로 돌아가 있습니다.'];
  if (eyesClosed) return [FocusStatus.DISTRACTED, '눈을 감았거나 아래를 내려다보고 있습니다.'];
  if (metrics.lookOut > LIMITS.lookOut || metrics.lookDown > LIMITS.lookDown) {
    return [FocusStatus.DISTRACTED, '시선이 화면을 벗어나 있습니다.'];
  }
  return [FocusStatus.FOCUSED, '얼굴과 시선이 화면을 향해 있습니다.'];
}

const toVerdict = ([status, reason], metrics, people) => ({
  status,
  reason,
  evidence: evidenceOf(metrics, people),
  box: metrics?.box ?? null,
});

/**
 * 사진 한 장의 판정: 지속 시간을 알 수 없으므로 보이는 그대로 판정한다
 * @param {number} people - 사진에서 찾은 사람 수
 */
export function judgeStill(metrics, people = 0) {
  const [status, reason] = decide(metrics, (metrics?.blink ?? 0) > LIMITS.blink, people);
  let advice = '';
  if (status === FocusStatus.UNKNOWN) advice = ' 한 사람의 얼굴이 크게 나온 사진을 넣어 보세요.';
  else if (people > 1) advice = ` ${people}명 중 얼굴이 가장 크게 나온 한 명만 판정했습니다.`;
  return toVerdict([status, reason + advice], metrics, people);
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

  /** people은 얼굴이 없을 때만 쓴다 */
  return (raw, now, people = 0) => {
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
    const next = decide(metrics, eyesClosed, people);

    if (!settled || next[0] === settled[0]) {
      settled = next;
      candidate = null;
    } else if (candidate?.status !== next[0]) {
      candidate = { status: next[0], since: now };
    } else if (now - candidate.since >= HOLD_MS) {
      settled = next;
      candidate = null;
    }
    return toVerdict(settled, metrics, people);
  };
}

/** 판정에 쓴 값과 기준을 화면에 보여주기 위한 목록 */
function evidenceOf(metrics, people) {
  if (!metrics) {
    return [
      { label: '얼굴', text: '찾지 못함' },
      { label: '사람', text: people > 0 ? `${people}명 보임` : '찾지 못함' },
    ];
  }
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
    row('눈꺼풀 내림', 'blink'),
    row('바깥쪽 시선', 'lookOut'),
    row('아래쪽 시선', 'lookDown'),
  ];
}
