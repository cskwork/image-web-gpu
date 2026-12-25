# Product

<!-- impeccable:product-schema 1 -->

> Context note: written during an unattended portfolio revamp (2026-09-24). No
> interview channel was available, so facts marked **[inferred]** come from the
> code, README, and live site rather than from the owner. Everything else is read
> directly from the repository.

## Platform

web

## Users

- **[inferred]** Primary: developers, AI practitioners, and portfolio reviewers who
  want to see a vision model run fully inside the browser on their own webcam.
  They arrive curious, stay for one or two minutes, and judge whether the demo
  works and feels trustworthy.
- **[inferred]** Secondary: a knowledge worker who wants to keep an eye on their own
  attention during a desk session (self-monitoring, not supervising others).

## Product Purpose

A browser app that watches the webcam, or looks at photos the visitor picks, and
classifies the one person at the desk as looking at the screen (집중), not looking at it (화면 안 봄), or away
(자리 비움). When a person is visible but the face is not, it says so (판정 불가) and lights no lamp. The camera mode keeps a running tally, a focus rate, and a timestamped
history. Success is: a visitor gets a first verdict within a minute, with or without a
camera or WebGPU, and nothing leaves the device.

## Positioning

All inference runs on the visitor's own device. MediaPipe face and person models (about
8.4 MB, real time) is the default everywhere. Desktop can switch to LiquidAI LFM2-VL
vision-language models through ONNX Runtime Web on WebGPU. No frames are sent to a server.

## Operating Context

- Any current browser runs the face model. The vision models need desktop Chrome or
  Edge with WebGPU to be usable.
- First use downloads model weights (about 8.4 MB for the face and person models,
  316 MB to 2.3 GB for the vision models) from Hugging Face or Google Storage and caches them in the
  browser (OPFS/IndexedDB). A clear-cache control exists.
- The camera mode requires camera permission; the photo mode does not. The site is served with COOP/COEP headers
  (cross-origin isolation), so every asset must be same-origin or CORS/CORP-clean.

## Capabilities and Constraints

- Inputs: live camera, or photos (picker, drop, paste, three AI-generated samples).
- Model choice: 얼굴 감지 (약 8.4 MB, all devices); on desktop also 비전 모델 기본
  (약 316 MB), 고성능 (약 1.8 GB), 고정밀 (약 2.3 GB).
- Capture resolution choice (desktop): 256, 384 (recommended), 448, 512 px.
- Live states: 대기 중, 분석 중, 집중 중, 화면 안 봄, 자리 비움, 판정 불가. A photo can also be
  분석 전 or 분석 실패.
- Every verdict shows its evidence (measured values against limits, or the model's answers) and the measured analysis time.
- The same photo keeps one result per model and image size. With a vision model, visitors can ask their own question about a photo (English only for the 450M model).
- A counter shows requests to other servers since analysis started, and names model downloads as such.
- Session stats (camera only): total, focused, distracted, absent, focus rate, last 20 history rows.
- Frontend only: no backend, no accounts, no analytics.
- Korean UI (lang="ko").

## Brand Commitments

- Name in UI: "AI 근무 집중도 모니터" / "AI 집중도 분석".
- Voice: plain, factual Korean. Technical model names stay out of primary UI labels
  (existing decision recorded in config.js).

## Evidence on Hand

- Working demo at https://image-web-gpu.vercel.app.
- No testimonials, benchmarks, accuracy numbers, or customer claims exist. Do not
  invent accuracy percentages or speed figures.

## Product Principles

1. **Local by construction.** Never imply or introduce server processing of frames.
2. **Honest about cost.** Model size, download time, and device limits are shown before
   the visitor commits.
3. **The verdict is the product.** Current state must be readable at a glance, from a
   distance, while the person is working in another window.
4. **Self-observation, not surveillance.** **[inferred]** Framing stays on the user
   watching their own focus.

## Accessibility & Inclusion

- **[inferred]** Status must not rely on color alone (label + shape), and live verdict
  changes should be announced politely to assistive technology.
- Respect reduced motion.
