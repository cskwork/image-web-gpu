import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chooseModelId, FACE_MODEL_ID, getAvailableModels, graphNames, MODELS, requiredUrls } from '../src/config.js';

const VLM = 'LFM2-VL-450M-Q4F16';

test('the model choice prefers the saved one, then the build default, then face detection', () => {
  assert.equal(chooseModelId({}), FACE_MODEL_ID);
  assert.equal(chooseModelId({ envDefault: VLM }), VLM);
  assert.equal(chooseModelId({ saved: FACE_MODEL_ID, envDefault: VLM }), FACE_MODEL_ID);
  assert.equal(chooseModelId({ saved: 'removed-model' }), FACE_MODEL_ID);
});

test('phones only get face detection, even with a saved vision model', () => {
  assert.deepEqual(getAvailableModels({ isMobile: true }).map((m) => m.id), [FACE_MODEL_ID]);
  assert.equal(chooseModelId({ isMobile: true, saved: VLM, envDefault: VLM }), FACE_MODEL_ID);
});

test('graph names match the files published for each model', () => {
  assert.deepEqual(graphNames(MODELS[VLM]), {
    embedTokens: 'embed_tokens_q4f16', visionEncoder: 'vision_encoder_q4f16', decoder: 'decoder_model_merged_q4f16',
  });
  assert.deepEqual(graphNames(MODELS['LFM2.5-VL-1.6B-merge-linear-Q4-FP16']), {
    embedTokens: 'embed_tokens_fp16', visionEncoder: 'embed_images_fp16', decoder: 'decoder_q4',
  });
  assert.equal(requiredUrls(MODELS[VLM]).length, 6);
});

test('the production CSP allows every model host, including the Hugging Face download host', () => {
  const vercel = JSON.parse(readFileSync(new URL('../vercel.json', import.meta.url), 'utf8'));
  const csp = vercel.headers[0].headers.find((h) => h.key === 'Content-Security-Policy').value;
  const directive = (name) => csp.split(';').map((d) => d.trim().split(' ')).find(([key]) => key === name).slice(1);
  const connect = directive('connect-src');
  const hosts = new Set(Object.values(MODELS).flatMap(requiredUrls).map((url) => new URL(url).origin));
  for (const origin of hosts) assert.ok(connect.includes(origin), `${origin} is blocked`);
  // huggingface.co는 큰 파일을 us.aws.cdn.hf.co 같은 하위 도메인으로 넘긴다
  assert.ok(connect.includes('https://*.hf.co'));
  // 실행 코드는 같은 출처에서만 불러온다
  assert.deepEqual(directive('script-src'), ["'self'", "'wasm-unsafe-eval'"]);
});
