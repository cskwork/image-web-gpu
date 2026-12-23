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
  assert.equal(judgeStill({ ...facing, quality: 0.01 }).status, 'distracted');
  assert.match(judgeStill({ ...facing, blink: 0.6 }).reason, /눈을 감고/);
});

test('a value exactly on the limit is not over it', () => {
  assert.equal(judgeStill({ ...facing, yaw: 40, pitch: 35, blink: 0.45, lookOut: 0.6, lookDown: 0.7 }).status, 'focused');
});

test('evidence marks only the value that passed its limit', () => {
  const { evidence } = judgeStill({ ...facing, yaw: 58 });
  assert.deepEqual(evidence.filter((row) => row.exceeded).map((row) => row.label), ['고개 좌우']);
  assert.equal(evidence.length, 5);
  assert.deepEqual(judgeStill(null).evidence, [{ label: '얼굴', text: '찾지 못함' }]);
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
