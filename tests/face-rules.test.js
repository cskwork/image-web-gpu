import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createLiveJudge, judgeStill, readFaceMetrics } from '../src/face-rules.js';

const facing = {
  yaw: 2, pitch: 5, blink: 0.05, lookOut: 0.1, lookDown: 0.1, quality: 0.8,
  box: { x: 0.3, y: 0.2, width: 0.3, height: 0.5 },
};

/** 같은 측정값을 50 ms 간격으로 흘려보내고 마지막 판정을 돌려준다 */
function feed(judge, metrics, from, to) {
  let verdict;
  for (let now = from; now <= to; now += 50) verdict = judge(metrics, now);
  return verdict;
}

test('a still photo is judged from what is visible', () => {
  assert.equal(judgeStill(null).status, 'absent');
  assert.equal(judgeStill(facing).status, 'focused');
  assert.equal(judgeStill({ ...facing, yaw: 58 }).status, 'distracted');
  assert.equal(judgeStill({ ...facing, pitch: 36 }).status, 'distracted');
  assert.equal(judgeStill({ ...facing, lookOut: 0.61 }).status, 'distracted');
  assert.equal(judgeStill({ ...facing, lookDown: 0.71 }).status, 'distracted');
  assert.equal(judgeStill({ ...facing, blink: 0.6 }).status, 'distracted');
});

test('a person without a readable face is never called absent or distracted', () => {
  for (const [metrics, people] of [[null, 2], [null, 1], [{ ...facing, quality: 0.01 }, 1]]) {
    const { status, reason } = judgeStill(metrics, people);
    assert.equal(status, 'unknown');
    assert.match(reason, /얼굴이 크게 나온 사진을 넣어 보세요/);
  }
  assert.deepEqual(judgeStill(null, 2).evidence.at(-1), { label: '사람', text: '2명 보임' });
  assert.equal(judgeStill(null, 0).status, 'absent');
});

test('a lowered head is described as a lowered head, not as closed eyes', () => {
  // 손을 내려다보며 일하는 바리스타 사진에서 잰 값
  const barista = { ...facing, yaw: 36, pitch: 47, isDown: true, blink: 0.77, lookDown: 0.45 };
  assert.equal(judgeStill(barista, 1).reason, '고개를 숙이고 있습니다.');
  assert.match(judgeStill({ ...barista, isDown: false }, 1).reason, /위를 보고/);
  // 고개가 기준 안에 있으면 눈꺼풀만으로 졸고 있는지 아래를 보는지 구별할 수 없다
  assert.match(judgeStill({ ...facing, blink: 0.6 }).reason, /눈을 감았거나 아래를/);
});

test('with several people the result says that it is about one of them', () => {
  assert.match(judgeStill(facing, 2).reason, /2명 중 얼굴이 가장 크게 나온 한 명만/);
  assert.doesNotMatch(judgeStill(facing, 1).reason, /명만/);
});

test('a value exactly on the limit is not over it', () => {
  assert.equal(judgeStill({ ...facing, yaw: 40, pitch: 35, blink: 0.45, lookOut: 0.6, lookDown: 0.7 }).status, 'focused');
});

test('evidence marks only the value that passed its limit', () => {
  const { evidence } = judgeStill({ ...facing, yaw: 58 });
  assert.deepEqual(evidence.filter((row) => row.exceeded).map((row) => row.label), ['고개 좌우']);
  assert.equal(evidence.length, 5);
  assert.deepEqual(judgeStill(null).evidence.map((row) => row.text), ['찾지 못함', '찾지 못함']);
});

test('live: a blink is ignored, eyes closed for longer are not', () => {
  const judge = createLiveJudge();
  feed(judge, facing, 0, 1000);
  const closed = { ...facing, blink: 0.9 };
  assert.equal(feed(judge, closed, 1050, 1500).status, 'focused');
  assert.equal(feed(judge, facing, 1550, 1600).status, 'focused');
  assert.equal(feed(judge, closed, 1650, 3000).status, 'distracted');
});

test('live: one lost frame does not change the lamp', () => {
  const judge = createLiveJudge();
  feed(judge, facing, 0, 1000);
  assert.equal(judge(null, 1050).status, 'focused');
  assert.equal(judge(facing, 1100).status, 'focused');
  assert.equal(feed(judge, null, 1150, 1700).status, 'absent');
});

test('live: a person who turns away is not called absent', () => {
  const judge = createLiveJudge();
  feed(judge, facing, 0, 1000);
  let verdict;
  for (let now = 1050; now <= 1700; now += 50) verdict = judge(null, now, 1);
  assert.equal(verdict.status, 'unknown');
});

test('live: a new judge starts without the previous run', () => {
  const first = createLiveJudge();
  feed(first, null, 0, 1000);
  assert.equal(createLiveJudge()(facing, 1050).status, 'focused');
  assert.equal(createLiveJudge()({ ...facing, yaw: 60 }, 1050).status, 'distracted');
});

test('readFaceMetrics reads pose from the matrix and takes the weaker blink', () => {
  const landmarks = Array.from({ length: 478 }, (_, i) => ({ x: 0.2 + (i % 5) * 0.1, y: 0.3 + (i % 3) * 0.1 }));
  const rad = (50 * Math.PI) / 180;
  const matrix = new Array(16).fill(0);
  matrix[8] = -Math.sin(rad);
  matrix[10] = Math.cos(rad);
  const metrics = readFaceMetrics({
    faceLandmarks: [landmarks],
    faceBlendshapes: [{ categories: [
      { categoryName: 'eyeBlinkLeft', score: 0.9 }, { categoryName: 'eyeBlinkRight', score: 0.2 },
    ] }],
    facialTransformationMatrixes: [{ data: matrix }],
  });
  assert.equal(Math.round(metrics.yaw), 50);
  assert.equal(metrics.blink, 0.2);
  assert.ok(Math.abs(metrics.box.width - 0.4) < 1e-9);
  assert.equal(readFaceMetrics({ faceLandmarks: [] }), null);
});

test('readFaceMetrics picks the largest face and its own scores', () => {
  const face = (size) => [{ x: 0.1, y: 0.1 }, { x: 0.1 + size, y: 0.1 + size }];
  const matrix = (pitch) => {
    const data = new Array(16).fill(0);
    data[9] = -Math.sin((pitch * Math.PI) / 180);
    data[10] = 1;
    return { data };
  };
  const metrics = readFaceMetrics({
    faceLandmarks: [face(0.1), face(0.4)],
    faceBlendshapes: [0.1, 0.8].map((score) => ({ categories: [
      { categoryName: 'eyeBlinkLeft', score }, { categoryName: 'eyeBlinkRight', score },
    ] })),
    facialTransformationMatrixes: [matrix(-10), matrix(47)],
  });
  assert.equal(metrics.blink, 0.8);
  assert.equal(Math.round(metrics.pitch), 47);
  assert.equal(metrics.isDown, true);
  assert.ok(Math.abs(metrics.box.width - 0.4) < 1e-9);
});
