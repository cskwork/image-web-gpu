# AI Focus Monitor (WebGPU)

A webcam and photo demo that runs vision models entirely in the browser and shows with a three-lamp signal whether one person at a desk is looking at the screen, is looking elsewhere, or is away. The default model reads face landmarks. On desktop, a vision-language model can answer short yes/no questions instead.

**Live demo:** https://image-web-gpu.vercel.app

No camera or no WebGPU? The photo mode and the 8.4 MB face models work without either.

## Problem

Most webcam AI demos upload frames to a server. This app downloads the model weights once and caches them in the browser. After that, every frame is analysed on the visitor's own GPU, and no video leaves the device. The hard parts are running a 316 MB to 2.3 GB multimodal model inside a browser tab, and keeping a phone from crashing on the same page.

## Architecture

```mermaid
flowchart LR
    cam["webcam.js<br/>camera"] --> app["app.js<br/>flow control"]
    photo["photo-source.js<br/>files, drop, paste, samples"] --> app
    app -->|"same five functions"| face["face-detector.js<br/>MediaPipe Face Landmarker"]
    app -->|"same five functions"| infer["infer.js<br/>LFM2-VL on ONNX Runtime"]
    face --> rules["face-rules.js<br/>angles and eye scores"]
    infer --> q["focus-analyzer.js<br/>short yes/no questions"]
    infer --> vlm["vl-model.js, vl-processor.js"]
    rules --> verdict["verdict<br/>status, reason, evidence"]
    q --> verdict
    verdict --> views["views/*"]
    verdict --> store[("session-store.js<br/>localStorage, camera only")]
    hf[("Hugging Face,<br/>Google Storage")] -->|fetch once| cache[("model-cache.js<br/>IndexedDB / OPFS")]
    cache --> face
    cache --> vlm
```

The input (camera or photo) and the model (face landmarks or vision model) are independent choices. Both engines export `isReady`, `prepare`, `analyzePhoto`, `startLive`, and `stopLive`, and both return the same verdict shape, so `app.js` has no model-specific branches in its flow. More detail is in [docs/architecture.md](docs/architecture.md).

## Key technical decisions

- **Verdicts show their evidence and their time.** The face path lists each measured value next to its limit. The vision path shows the model's answer to each question. Each result shows how long the analysis took on this device. A photo analysed again with another model or image size gets its own line in the list, so the two can be compared.
- **"No face" is not "nobody".** The face model misses small, turned, and lowered faces. When it finds none, a person detector (EfficientDet-Lite0, 4.6 MB) decides between "away" and "cannot tell". The rules name only what is visible: a lowered head is reported as a lowered head, not as closed eyes.
- **Own questions.** With a vision model selected, the photo screen has a field for the visitor's own question. The answer is shown as it is and does not change the verdict. The 450M model answers Korean questions with unrelated Chinese text, so the page asks for English.
- **Yes/no questions instead of one three-way question.** The 450M model answered "focused" even for an empty chair when it had to pick one word out of three. See [ADR 0004](docs/adr/0004-yes-no-questions-instead-of-one-word.md).
- **The "nothing is sent" claim can be checked.** `src/network-ledger.js` counts requests to other origins from the moment analysis starts and shows the result. Requests to the model hosts are named as model downloads; a request to any other host replaces the privacy sentence with a warning. The Content Security Policy limits the page to its own origin and the two model hosts.
- **`npm run preview` serves the production headers.** `vite.config.js` reads them from `vercel.json`. The CSP had blocked every vision-model download on the live site, because Hugging Face redirects large files to `*.hf.co` hosts that were not listed. A unit test now checks the CSP against the model registry.
- **A custom ONNX Runtime runner instead of a Transformers.js pipeline.** `src/vl-model.js` loads three separate sessions (token embeddings, vision encoder, decoder) and runs the decode loop by hand with conv-state and KV caches. `src/vl-processor.js` ports the LFM2-VL Python image processor. Transformers.js is used only for the tokenizer. One per-model `arch` entry in `src/config.js` covers both the 450M and 1.6B file layouts.
- **Weight caching depends on file size.** In `src/model-cache.js`, files that fit in memory are streamed into one pre-allocated buffer and stored in IndexedDB. The Cache API was dropped because large writes failed on Safari (commit `3fb8ac5`). Files over the limit (2 GB on desktop, 50 MB on mobile) are streamed into OPFS and handed to ONNX Runtime as a blob URL. If OPFS is unavailable, the runtime gets the remote URL directly. See [ADR 0002](docs/adr/0002-size-based-weight-caching.md).
- **Face landmarks are the default, and the only model on phones.** LFM2-VL-450M and then SmolVLM-256M both crashed mobile browsers on memory (commits `175426d`, `ab56c58`). The MediaPipe face and person models are about 8.4 MB together, need no WebGPU, and give a first verdict within seconds. The rules for head pose, closed eyes, and gaze are in `src/face-rules.js`. See [ADR 0001](docs/adr/0001-mobile-face-landmarks-instead-of-vlm.md).
- **WebGPU with a WASM fallback.** Sessions are created with `executionProviders: ['webgpu', 'wasm']` (`src/vl-model.js`). The UI probes `navigator.gpu.requestAdapter()`, shows a "WebGPU 없음" badge when it is missing, and warns next to each vision model that it will be very slow. WASM threads are pinned to 1 because worker threads failed on a `document` access error (commit `b87f0ac`).
- **The heavy runtimes load on demand.** `infer.js` and `face-detector.js` are loaded with dynamic `import()` from `src/app.js`. The entry chunk is about 35 kB (15 kB gzipped, build of 2026-12-25). The MediaPipe WASM is served from the app's own origin, at the version pinned in `package-lock.json`.

## Models

| Path | Model | Download | Source |
|------|-------|----------|--------|
| Desktop | LFM2-VL-450M, Q4F16 | ~316 MB | `onnx-community/LFM2-VL-450M-ONNX` |
| Desktop | LFM2.5-VL-1.6B, Q4 decoder and Q4 vision encoder | ~1.8 GB | `LiquidAI/LFM2.5-VL-1.6B-ONNX` |
| Desktop | LFM2.5-VL-1.6B, Q4 decoder and FP16 vision encoder | ~2.3 GB | `LiquidAI/LFM2.5-VL-1.6B-ONNX` |
| All devices (default) | MediaPipe Face Landmarker, float16 | ~3.8 MB | Google Storage, version 1 |
| All devices (default) | EfficientDet-Lite0, int8, people only | ~4.6 MB | Google Storage, version 1 |

Sizes are the labels from `src/config.js`. The face path also downloads its WASM runtime (11.5 MB, about 3.4 MB compressed) and the vision path downloads the ONNX Runtime WASM (25 MB, about 5.8 MB compressed).

## Run locally

Requires Node 22 (the version used in CI). For the GPU path, use Chrome or Edge with WebGPU.

```bash
npm ci
npm run dev        # http://localhost:3000, served with COOP/COEP headers
npm test           # node:test unit tests
npm run build      # production bundle in dist/
npm run preview    # serves dist/ with the production headers from vercel.json
```

Set `VITE_DEFAULT_MODEL` to one of the model IDs in `src/config.js` to change the default model. A visitor's own choice is saved in `localStorage` and wins over it.

## Testing

`npm test` (Node's built-in `node --test`) on 2026-12-25 with Node 22.22.3: **59 passed, 0 failed, 0 skipped**, in 7 files.

| File | What it covers |
|------|----------------|
| `tests/face-rules.test.js` | Limits, still photos, people without a readable face, several people, blinks, held changes, a clean start for each run, and reading the MediaPipe result |
| `tests/focus-analyzer.test.js` | Reading yes/no answers and mapping them to a verdict |
| `tests/config.test.js` | Model choice per device, published file names, and the production CSP against every model host |
| `tests/helpers.test.js` | Download progress, photo file checks, separate results per model, the request counter and its sentence, question checks, and error messages |
| `tests/app-photos.test.js` | The page flow in `app.js` with a stub DOM and engine: photos added while a model is prepared, cancelled, or fails, the way from a camera error to photos, the place of the notice, and the rule that keeps a long file name inside its column |
| `tests/vl-processor.test.js` | Pre-processing: smart resize, the 64-256 image-token budget, the tile grid, patch normalisation to [-1, 1], and the padding mask |
| `tests/session-store.test.js` | The session tally, the 20-entry history, and corrupt-storage handling |

`npm run build` also passed on the same date. GitHub Actions (`.github/workflows/ci.yml`) runs `npm ci`, `npm test`, and `npm run build` on pull requests and on pushes to `main`. No lint or typecheck step is configured.

Not covered by automated tests: WebGPU sessions, model download and caching, the camera, and MediaPipe. These need a real browser and GPU.

## Limitations and next steps

- The verdict is a heuristic: short model answers, or face-landmark rules. Its accuracy has not been measured. The two paths use different methods, so their verdicts are not comparable.
- "Focused" only means that open eyes face the screen. The app cannot tell whether someone is concentrating.
- It is made for one person at a desk. Standing work and groups do not fit, and the first screen and the photo screen say so. With several people in a photo, only the largest face is judged. On live video the app follows one face and does not say when there are more.
- The production build contains two ONNX Runtime WebGPU `.wasm` files (21.6 MB and 25.0 MB): one from `onnxruntime-web` 1.24.3, which runs the model, and one from the `onnxruntime-web` 1.22.0-dev build nested under `@huggingface/transformers` 3.8.1, which is used only for the tokenizer. Removing the duplicate would save about 21.6 MB of deploy size.
- Mobile detection uses the user-agent string and screen width, so tablets with large screens get the desktop VLM path.

## Privacy

Frames are processed on the device and are not sent to any server. Model weights are downloaded from Hugging Face (VLM) or Google Storage (MediaPipe), and both are stored in the browser until the visitor deletes them. Photos stay in page memory and are gone after a reload. The camera session keeps its counts and last 20 verdicts in `localStorage`, without images. The app has no backend and no analytics.

## License

MIT
