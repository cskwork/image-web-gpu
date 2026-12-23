import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createDownloadMeter } from '../src/download-meter.js';
import { analysisErrorMessage, cameraErrorMessage, modelErrorMessage } from '../src/error-messages.js';
import { externalHosts } from '../src/network-ledger.js';
import { MAX_PHOTOS, rejectionMessage, sortPhotoFiles } from '../src/photo-source.js';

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
