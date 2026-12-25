import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createDownloadMeter } from '../src/download-meter.js';
import { analysisErrorMessage, cameraErrorMessage, modelErrorMessage } from '../src/error-messages.js';
import { cleanQuestion, hasKorean, MAX_QUESTION_LENGTH } from '../src/focus-analyzer.js';
import { externalHosts, ledgerMessage } from '../src/network-ledger.js';
import { formatSeconds } from '../src/views/dom.js';
import { entryForRun, MAX_PHOTOS, rejectionMessage, sortPhotoFiles } from '../src/photo-source.js';

const MB = 1e6;
const file = (name, type = 'image/jpeg', size = MB) => ({ name, type, size });

test('download meter weighs files by size and ignores unregistered ones', () => {
  const meter = createDownloadMeter();
  assert.equal(meter.percent(), 0);
  meter.expect('a', 30 * MB);
  meter.expect('b', 10 * MB);
  meter.update('a', 30 * MB);
  meter.update('cached', 99 * MB);
  assert.equal(meter.percent(), 75);
  assert.equal(meter.label(), '30 / 40 MB');
  meter.update('b', 11 * MB);
  assert.equal(meter.percent(), 100);
});

test('photo files are sorted into accepted and rejected with a reason', () => {
  const { accepted, rejected } = sortPhotoFiles([
    file('ok.jpg'), file('doc.pdf', 'application/pdf'), file('empty.png', 'image/png', 0),
    file('huge.png', 'image/png', 32 * MB), file('no-type', ''),
  ]);
  assert.deepEqual(accepted.map((f) => f.name), ['ok.jpg']);
  assert.deepEqual(rejected.map((r) => r.name), ['doc.pdf', 'empty.png', 'huge.png', 'no-type']);
});

test('photos over the limit are rejected, and rejected files do not use up the limit', () => {
  const many = Array.from({ length: MAX_PHOTOS + 2 }, (_, i) => file(`${i}.jpg`));
  const { accepted, rejected } = sortPhotoFiles([file('x.pdf', 'application/pdf'), ...many]);
  assert.equal(accepted.length, MAX_PHOTOS);
  assert.equal(rejected.length, 3);
});

test('rejection message names the file and shortens a long name', () => {
  assert.equal(rejectionMessage([]), '');
  assert.match(rejectionMessage([{ name: 'a.pdf', reason: '이미지 파일이 아닙니다' }]), /a\.pdf.*이미지 파일이 아닙니다/);
  const long = rejectionMessage([{ name: 'x'.repeat(300), reason: 'r' }, { name: 'b', reason: 'r' }]);
  assert.ok(long.length < 120);
  assert.match(long, /2개/);
});

test('external hosts exclude own files, inline data and earlier requests', () => {
  const entries = [
    { name: 'https://huggingface.co/model', startTime: 5 },
    { name: 'https://app.test/font.woff2', startTime: 20 },
    { name: 'data:image/jpeg;base64,xx', startTime: 20 },
    { name: 'blob:https://app.test/1', startTime: 20 },
    { name: 'https://elsewhere.test/upload', startTime: 21 },
  ];
  assert.deepEqual(externalHosts(entries, { origin: 'https://app.test', since: 10 }), ['elsewhere.test']);
});

test('errors say what to do next', () => {
  assert.match(cameraErrorMessage({ name: 'NotAllowedError' }), /권한을 허용/);
  assert.match(cameraErrorMessage({ name: 'NotFoundError' }), /사진으로 분석/);
  assert.match(cameraErrorMessage(null, { supported: false }), /HTTPS/);
  assert.match(modelErrorMessage(new TypeError('Failed to fetch'), { online: false }), /인터넷/);
  assert.match(modelErrorMessage(new Error('Fetch failed: 503')), /내려받지 못했습니다/);
  assert.match(analysisErrorMessage({ name: 'TimeoutError' }), /새로고침/);
  assert.match(analysisErrorMessage(new Error('Session already started')), /새로고침/);
  assert.match(analysisErrorMessage(new Error('x')), /다시 시도/);
  assert.match(modelErrorMessage(new Error('out of memory'), { isVision: true }), /얼굴 감지로/);
});

test('downloading a model is not described as sending the photo', () => {
  const hosts = ['huggingface.co', 'huggingface.co', 'storage.googleapis.com'];
  const during = ledgerMessage(hosts, 'photo');
  assert.equal(during.isSafe, true);
  assert.equal(during.claim, '사진을 어디에도 보내지 않았습니다.');
  assert.match(during.detail, /모델 파일을 내려받는 요청만 3건.*huggingface\.co, storage\.googleapis\.com/);
  assert.match(ledgerMessage([], 'camera').claim, /영상을 어디에도/);
});

test('a request to an unknown server is never hidden behind the privacy sentence', () => {
  const { isSafe, claim, detail } = ledgerMessage(['huggingface.co', 'elsewhere.test'], 'photo');
  assert.equal(isSafe, false);
  assert.doesNotMatch(claim, /보내지 않았습니다/);
  assert.match(detail, /elsewhere\.test에 1건/);
});

test('a second model keeps the first result, the same model replaces it', () => {
  const image = {};
  const face = { image, setup: 'face', verdict: {} };
  const vision = { image, setup: 'vision@256', verdict: {} };
  const other = { image: {}, setup: 'vision@512', verdict: {} };
  const photos = [vision, face, other];
  assert.equal(entryForRun(photos, face, 'face'), face);
  assert.equal(entryForRun(photos, face, 'vision@256'), vision);
  assert.equal(entryForRun(photos, face, 'vision@512'), null);
  const waiting = { image, setup: '', verdict: null };
  assert.equal(entryForRun([waiting], waiting, 'vision@512'), waiting);
});

test('times are shown precisely enough to compare', () => {
  assert.equal(formatSeconds(68), '0.07초');
  assert.equal(formatSeconds(1128), '1.13초');
  assert.equal(formatSeconds(12_340), '12.3초');
});

test('a question is trimmed, shortened and checked for Korean', () => {
  assert.equal(cleanQuestion('  What   is this? \n'), 'What is this?');
  assert.equal(cleanQuestion(' \n '), '');
  assert.equal(cleanQuestion('x'.repeat(500)).length, MAX_QUESTION_LENGTH);
  assert.equal(hasKorean('이 사람은?'), true);
  assert.equal(hasKorean('Is he 30?'), false);
});
