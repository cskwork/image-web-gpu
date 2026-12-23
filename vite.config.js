import { readFileSync } from 'node:fs';
import { defineConfig } from 'vite';

const isolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

// `npm run preview`는 배포와 같은 헤더(CSP 포함)로 응답한다. 모델 다운로드가 CSP에 막히는 문제를 배포 전에 찾기 위해서다.
const vercel = JSON.parse(readFileSync(new URL('./vercel.json', import.meta.url), 'utf8'));
const productionHeaders = Object.fromEntries(vercel.headers[0].headers.map(({ key, value }) => [key, value]));

export default defineConfig({
  root: '.',
  publicDir: 'public',

  server: {
    port: 3000,
    headers: isolationHeaders,
  },

  preview: {
    headers: productionHeaders,
  },

  optimizeDeps: {
    exclude: ['@huggingface/transformers', 'onnxruntime-web'],
  },

  build: {
    target: 'esnext',
    outDir: 'dist',
  },

  resolve: {
    alias: {
      '@': '/src',
    },
  },
});
