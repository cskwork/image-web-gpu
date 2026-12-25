# Architecture

The app is a static Vite site with no backend. Everything below runs in the visitor's browser tab.

## Components

| Module | Role |
|--------|------|
| `src/app.js` | Flow control. It holds the page state (input, phase, model, photos), routes `#camera` and `#photo`, and connects inputs, engines, and views. |
| `src/config.js` | The model registry, the rule for the first model choice, and the names of the files each model needs. |
| `src/face-detector.js` | Face engine: runs MediaPipe Face Landmarker on a canvas or a video, and a MediaPipe person detector to tell a hidden face from an empty chair. |
| `src/infer.js` | Vision engine: runs LFM2-VL through `webgpu-inference.js`, one image at a time. |
| `src/face-rules.js` | Pure rules: turns landmarks, eye scores, and the head matrix into a verdict with evidence. |
| `src/focus-analyzer.js` | Status names and labels, and the yes/no questions for the vision model. |
| `src/session-store.js` | The tally, focus rate, and last 20 verdicts in `localStorage`. |
| `src/photo-source.js` | Checks files, decodes them with their EXIF orientation, and scales them to at most 1280 px. |
| `src/webcam.js` | Opens and closes the camera and captures frames as JPEG data URLs. |
| `src/model-cache.js` | Stores weights in IndexedDB or OPFS. It does not import an AI runtime, so the page can show saved models before one is loaded. |
| `src/network-ledger.js` | Counts requests to other origins since analysis started, and words the result: model downloads are named, any other host is a warning. |
| `src/download-meter.js`, `src/error-messages.js` | Progress across several files, and errors as sentences with a next step. |
| `src/views/*` | DOM rendering: signal, verdict and evidence, session, photo list, model list. |
| `src/webgpu-inference.js`, `src/vl-model.js`, `src/vl-processor.js` | The LFM2-VL runner: session loading, prompt and decode loop, and image preprocessing. |

## The engine contract

`app.js` loads an engine with dynamic `import()`. Both export the same functions, and the vision engine adds `askPhoto`:

| Function | Meaning |
|----------|---------|
| `isReady(modelId)` | The model can be used now. |
| `prepare(modelId, { onProgress, signal })` | Downloads and initialises. `signal` cancels it. |
| `analyzePhoto(canvas, { resolution })` | Resolves to one verdict. |
| `askPhoto(canvas, question, { resolution })` | Vision engine only. Resolves to `{ answer, elapsedMs }` for a question the visitor wrote. |
| `startLive(video, handlers)` / `stopLive()` | Calls `onVerdict` until stopped. |

A verdict is `{ status, reason, evidence, box, elapsedMs }`. `elapsedMs` is the measured analysis time. `status` is `focused`, `distracted`, `absent`, or `unknown`. `evidence` is a list of measured values with limits, or of text answers.

## Camera flow

1. **Prepare.** The start button downloads the selected model if needed, with progress and a cancel button in the camera frame. The camera permission is asked after that.
2. **Judge.** The face engine reads the newest video frame every 50 ms. The vision engine captures a centre square at the chosen size, asks its questions, and then captures the next frame.
3. **Show.** The lamp, tab title, and favicon change with the status. The session records every vision verdict, and one face verdict every 3 seconds.

Each start gets a new run object. Results from an earlier run are ignored, and a camera that opens after the visitor has left the page section is closed at once.

## Photo flow

Files come from the picker, a drop, a paste, or the three sample images. Photos are analysed one by one and never touch the camera session. The list keeps the newest 12 in memory. "이 사진 다시 분석" ("이 사진 분석" for a photo that is still waiting) runs the selected photo. A different model or image size adds a new line above the earlier result (`entryForRun`), so the two can be compared; the same setup replaces its own line. "이 모델로 사진 분석" on the model board does the same after the visitor picks a model there.

A photo added while a model is prepared, or while another photo is judged, appears in the list at once and waits its turn. If the visitor cancels the preparation or it fails, the waiting photos stay in the list as "분석 전" and nothing restarts by itself. A photo added after the cancel starts a new run.

## Face rules

- No face and no person: **absent**. No face but a person (detector score of at least 0.3): **unknown**. On live video the person check runs at most every 500 ms, and only while no face is found.
- The 14 eye scores sum to less than 0.03 (for example, only hair is visible): **unknown**.
- Both eye-blink scores are above 0.45: **distracted**. Live video needs this for more than 800 ms, so blinks are ignored.
- The head yaw is above 40° or the pitch above 35°, or the eye-look-out score is above 0.6 or the eye-look-down score above 0.7: **distracted**. Live angles are smoothed.
- Otherwise: **focused**.

The head angle is checked before the eyelids, because a lowered head also raises the blink score. In a photo with several faces, the largest one is judged and the reason says so.

On live video, a new status must hold for 400 ms before the lamp changes.

## Vision model steps

1. `VLModel.load` fetches the tokenizer and config, asks for the size of every file that is not cached yet, and then downloads and opens three ONNX graphs: token embeddings, vision encoder, and decoder. Progress is the share of bytes received.
2. `processImage` produces `pixel_values [tiles, 1024, 768]`, `pixel_attention_mask`, and `spatial_shapes`. All capture sizes stay on the single-tile path.
3. The `<image>` token positions in the text embeddings are replaced 1:1 with image embeddings. The decoder runs autoregressively with conv-state and KV caches (float16 for 450M, float32 for 1.6B), picks the argmax token, and stops at EOS or after 8 new tokens.
4. `judgeByQuestions` maps the answers to a verdict. See [ADR 0004](adr/0004-yes-no-questions-instead-of-one-word.md).

## Weight cache and memory

| Situation | Where the bytes go | Code |
|-----------|-------------------|------|
| A file at or under the threshold (2 GB on desktop, 50 MB on mobile) | Streamed into one pre-allocated `ArrayBuffer`, passed to ONNX Runtime, and written to IndexedDB `onnx-model-cache/files` | `downloadAsBuffer`, `fetchWithCache` |
| A file over the threshold, with OPFS available | Streamed chunk by chunk into an OPFS file named `onnx_<base64 url>`, then passed to ONNX Runtime as a blob URL | `streamToOPFS` |
| A file over the threshold, without OPFS | The remote URL is passed to ONNX Runtime as external data | `loadExternalData` |

Incomplete entries are detected on read. For IndexedDB, the stored `expectedSize` is compared with the buffer length. For OPFS, the file size is compared with the `HEAD` `content-length`. Incomplete entries are downloaded again. The face model uses the same store. "저장된 모델 삭제" (delete saved models) empties IndexedDB, the `onnx_*` OPFS files, and a legacy Cache API bucket. Cache usage is read from `navigator.storage.estimate()`. Switching models calls `session.release()` on all three sessions before the new ones are created.

## External dependencies

| Dependency | Used for |
|------------|----------|
| `onnxruntime-web` 1.24.3 | Model execution with the WebGPU provider and a WASM fallback |
| `@huggingface/transformers` 3.8.1 | `AutoTokenizer` only. Its fetch is pointed at files that were already downloaded. |
| `@mediapipe/tasks-vision` ^0.10.33 | Face landmarks. Its WASM files are bundled from the installed package. |
| Hugging Face, Google Storage | Model weights at runtime |
| Vite 5 | Dev server and build. `optimizeDeps` excludes ONNX Runtime and Transformers.js. |
| Vercel | Hosting. `vercel.json` sets the COOP, COEP, and CSP headers. `vite.config.js` reuses them for `npm run preview`. |

## Failure handling

Errors appear in one notice directly under the main buttons, above the sample photos. If it is outside the window, the page scrolls just far enough to show it.

- **No WebGPU.** The badge shows "WebGPU 없음" and the default face model works as usual. Vision models stay selectable with a warning, because ONNX Runtime can fall back to single-threaded WASM.
- **No camera.** A denied permission, a missing camera, and a camera in use each get their own message and a button that opens the photo mode.
- **The camera disappears while running.** Monitoring stops and the page says so.
- **A model fails to load.** The message separates offline, a failed download, and a failed start. For a vision model it offers a switch to the face model. Sessions that were already created are released.
- **Cancel.** The download stops at once. Files that were already complete stay saved, so the next try continues from there.
- **Analysis errors.** An answer that takes longer than two minutes is given up. ONNX Runtime cannot recover from that without a reload, so the message says so and offers the face model. The vision engine waits 1.5 s before the next frame. After three errors in a row the camera is turned off with a message. A photo that fails stays in the list and can be tried again.
- **Bad files.** Files that are not images, are empty, are larger than 30 MB, or cannot be decoded are rejected, and the other files are still analysed. The notice gives the name and the reason. For several files it gives the count and the name and reason of the first one.
- **Storage.** A corrupt or invalid saved session is ignored. A storage quota error on save returns `false` and does not throw. IndexedDB read and write errors fall back to the network.
