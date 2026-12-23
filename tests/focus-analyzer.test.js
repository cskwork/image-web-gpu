import { test } from 'node:test';
import assert from 'node:assert/strict';
import { FocusStatus, judgeByQuestions, parseYesNo, QUESTIONS } from '../src/focus-analyzer.js';

/** 정해진 답을 돌려주고, 받은 질문을 기록하는 모델 */
function modelAnswering(answers) {
  const asked = [];
  const ask = async (question) => {
    asked.push(question);
    return answers[asked.length - 1];
  };
  return { ask, asked };
}

test('yes / no answers are read with punctuation, quotes, markdown and trailing text', () => {
  for (const answer of ['Yes', 'yes.', '"Yes"', '**Yes**', ' Yes, there is.']) assert.equal(parseYesNo(answer), true, answer);
  for (const answer of ['No', 'NO!', '"no."', "No, the person's eyes"]) assert.equal(parseYesNo(answer), false, answer);
  for (const answer of ['', null, undefined, 'focused', 'Nobody', 'yesterday']) assert.equal(parseYesNo(answer), null, String(answer));
});

test('answers map to the three lamps', async () => {
  const status = async (...answers) => (await judgeByQuestions(modelAnswering(answers).ask)).status;
  assert.equal(await status('Yes.', 'Yes.', 'Yes.'), FocusStatus.FOCUSED);
  assert.equal(await status('Yes.', 'Yes.', 'No.'), FocusStatus.DISTRACTED);
  assert.equal(await status('Yes.', 'No.'), FocusStatus.DISTRACTED);
  assert.equal(await status('No.'), FocusStatus.ABSENT);
});

test('questions stop at the first no', async () => {
  const { ask, asked } = modelAnswering(['No.']);
  const { evidence } = await judgeByQuestions(ask);
  assert.deepEqual(asked, [QUESTIONS.person]);
  assert.deepEqual(evidence, [{ label: '사람이 있나요?', text: '아니요' }]);
});

test('an answer that is neither yes nor no is unknown and shown as it is', async () => {
  const { status, evidence } = await judgeByQuestions(modelAnswering(['Yes.', 'maybe']).ask);
  assert.equal(status, FocusStatus.UNKNOWN);
  assert.equal(evidence.at(-1).text, 'maybe');
  assert.equal((await judgeByQuestions(modelAnswering(['']).ask)).status, FocusStatus.UNKNOWN);
});
