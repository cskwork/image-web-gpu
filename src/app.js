/**
 * AI 근무 집중도 모니터 - 화면 흐름 제어
 *
 * 입력(카메라 · 사진)과 분석 모델(얼굴 감지 · 비전 언어 모델)을 연결한다.
 * 무거운 AI 런타임은 모델을 준비할 때 동적 import로 불러온다.
 */

import { chooseModelId, FACE_MODEL_ID, getAvailableModels, getModelConfig, requiredUrls } from './config.js';
import { analysisErrorMessage, cameraErrorMessage, modelErrorMessage } from './error-messages.js';
import { cleanQuestion, hasKorean, STATUS_LABELS } from './focus-analyzer.js';
import { cachedUrls, clearModelCache, getCacheInfo } from './model-cache.js';
import { createNetworkLedger, ledgerMessage } from './network-ledger.js';
import { decodePhoto, entryForRun, MAX_PHOTOS, rejectionMessage, sortPhotoFiles } from './photo-source.js';
import { clearSession, createSession, loadSession, recordVerdict, saveSession } from './session-store.js';
import { startWebcam, stopWebcam } from './webcam.js';
import { $, formatSeconds } from './views/dom.js';
import { hidePreparation, placePreparation, renderModelList, renderPreparation, setBadge } from './views/model-view.js';
import { createThumbnail, drawPhoto, renderAnswers, renderPhotoList, runLabel } from './views/photo-view.js';
import { renderSession, renderSessionNote } from './views/session-view.js';
import { drawFaceBox, setAnalyzing, setSignal } from './views/signal-view.js';
import { renderVerdict, resetVerdict } from './views/verdict-view.js';

const IS_MOBILE =
  /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
  (navigator.maxTouchPoints > 0 && screen.width < 1024);

const MODEL_STORAGE_KEY = 'focus-monitor:model:v1';
const FACE_LOG_INTERVAL_MS = 3000; // 얼굴 감지는 초당 여러 번 판정하므로 기록은 3초마다 남긴다
const FACE_RENDER_INTERVAL_MS = 200;
const MAX_CONSECUTIVE_ERRORS = 3;

// 두 엔진은 isReady / prepare / analyzePhoto / startLive / stopLive를 똑같이 제공한다
const ENGINE_LOADERS = {
  face: () => import('./face-detector.js'),
  vlm: () => import('./infer.js'),
};
const engines = {};

const storage = (() => {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
})();

const models = getAvailableModels({ isMobile: IS_MOBILE });

const state = {
  source: null, // 'camera' | 'photo' | null(첫 화면)
  phase: 'idle', // 'idle' | 'preparing' | 'opening' | 'live' | 'judging'
  modelId: chooseModelId({ isMobile: IS_MOBILE, saved: readSavedModel() }),
  cachedIds: new Set(), // 모든 파일이 저장된 모델
  hasCachedFiles: false,
  hasWebGPU: false,
  session: createSession(),
  photos: [], // 최근 것이 앞에 온다
  photo: null, // 화면에 보이는 사진
  queue: [], // 분석을 기다리는 사진
};

let preparation = null; // 모델 준비를 취소하는 AbortController
let cameraRun = null; // 카메라를 켤 때마다 새 값. 늦게 끝난 이전 실행을 구별한다
let noticeAction = null;

const selectedModel = () => getModelConfig(state.modelId);
const engineOf = (model) => engines[model.kind];
const isModelReady = () => Boolean(engineOf(selectedModel())?.isReady(state.modelId));
const getResolution = () => Number.parseInt($('resolution-select').value, 10);

const ledger = createNetworkLedger((hosts) => {
  $('ledger').classList.remove('hidden');
  const { isSafe, claim, detail } = ledgerMessage(hosts, state.source);
  $('ledger').classList.toggle('is-warning', !isSafe);
  $('ledger-claim').textContent = claim;
  $('ledger-detail').textContent = detail;
});

// ========================================
// 화면 전환 (첫 화면 / #camera / #photo)
// ========================================

function applyRoute({ moveFocus = true } = {}) {
  const requested = location.hash.slice(1);
  const source = ['camera', 'photo'].includes(requested) ? requested : null;
  if (source === state.source) return;

  const cameFromLanding = state.source === null;
  leaveSource();
  state.source = source;
  $('landing').classList.toggle('hidden', source !== null);
  $('app').classList.toggle('hidden', source === null);
  if (source === null) return;

  $('app').dataset.source = source;
  for (const name of ['camera', 'photo']) {
    if (name === source) $(`source-${name}`).setAttribute('aria-current', 'page');
    else $(`source-${name}`).removeAttribute('aria-current');
  }
  renderSession(state.session);
  if (source === 'photo') showPhoto(state.photo);
  else showCameraIdle();
  renderControls();

  if (cameFromLanding) {
    window.scrollTo(0, 0);
    if (moveFocus) $(source === 'camera' ? 'btn-start' : 'btn-pick').focus({ preventScroll: true });
    refreshCache();
  }
}

/** 이전 화면에서 진행하던 일을 모두 멈춘다 */
function leaveSource() {
  hideNotice();
  state.queue = [];
  cancelPreparation();
  stopCamera();
  setSignal(null);
  $('ledger').classList.add('hidden');
}

// ========================================
// 안내 메시지
// ========================================

function showNotice(message, { error = false, action = null } = {}) {
  $('app-notice-text').textContent = message;
  $('app-notice').classList.toggle('is-error', error);
  $('app-notice').classList.remove('hidden');
  $('app-notice-action').classList.toggle('hidden', !action);
  $('app-notice-action').textContent = action?.label ?? '';
  noticeAction = action?.run ?? null;
  $('app-notice').scrollIntoView({ block: 'nearest' }); // 이미 다 보이면 화면은 움직이지 않는다
}

function hideNotice() {
  $('app-notice').classList.add('hidden');
}

/** 결과를 바꾼 단추가 아래쪽에 있어도 사진과 등이 보이게 한다. 이미 보이면 움직이지 않는다 */
const revealStage = () => $('video-wrapper').scrollIntoView({ block: 'nearest' });

const announce = (text) => { $('live-announcer').textContent = text; };

// ========================================
// 조작부
// ========================================

function setPhase(phase) {
  state.phase = phase;
  renderControls();
}

function renderControls() {
  const { phase } = state;
  const busy = phase !== 'idle';
  const model = selectedModel();

  $('btn-start').classList.toggle('active', phase === 'live');
  $('btn-start').disabled = phase === 'preparing' || phase === 'judging';
  $('btn-start-label').textContent =
    { live: '카메라 끄기', preparing: '모델 준비 중', opening: '카메라 열기 취소' }[phase] ?? '카메라 시작';

  $('btn-pick').disabled = busy;
  $('btn-reanalyze').disabled = busy;
  $('btn-clear-photos').disabled = state.photos.length === 0;
  for (const button of document.querySelectorAll('.sample')) button.disabled = busy;

  const locked = phase === 'preparing' || phase === 'opening' || phase === 'judging';
  renderModelList(models, {
    selectedId: state.modelId, cachedIds: state.cachedIds, hasWebGPU: state.hasWebGPU, disabled: locked,
  }, selectModel);
  $('resolution-group').classList.toggle('hidden', model.kind !== 'vlm');
  const hasPhoto = state.source === 'photo' && state.photo !== null;
  $('btn-load-model').disabled = locked || (isModelReady() && !hasPhoto);
  $('btn-load-model').textContent = hasPhoto ? '이 모델로 사진 분석' : isModelReady() ? '준비 완료' : '모델 미리 준비';
  $('btn-clear-cache').disabled = locked || !state.hasCachedFiles;

  if (phase === 'preparing') setBadge('model-badge', '모델 준비 중');
  else if (isModelReady()) setBadge('model-badge', `${model.label} 준비됨`, 'success');
  else setBadge('model-badge', `${model.label} 준비 전`);
  $('cost-note').textContent = costNote(model);
  renderAsk();
}

/** 질문 칸은 질문을 읽을 수 있는 모델과 사진이 모두 있을 때만 보인다 */
function renderAsk() {
  const model = selectedModel();
  $('ask').classList.toggle('hidden', model.kind !== 'vlm' || !state.photo);
  $('ask-hint').textContent = `${model.isEnglishOnly ? '이 모델에는 영어로 물어야 합니다. ' : ''}답이 틀릴 수 있으며 위의 판정에는 쓰지 않습니다.`;
  $('ask-hint').classList.remove('is-error');
  $('btn-ask').disabled = state.phase !== 'idle';
  $('btn-ask').textContent = isModelReady() || state.cachedIds.has(model.id) ? '묻기' : '모델 받고 묻기';
  renderAnswers(state.photo?.answers ?? []);
}

function costNote(model) {
  if (isModelReady()) return `분석 모델: ${model.label}`;
  if (state.cachedIds.has(model.id)) return `분석 모델: ${model.label}. 이 브라우저에 저장된 파일을 사용합니다.`;
  return `분석 모델: ${model.label}. 시작하면 모델 파일(${model.size})과 실행 파일을 내려받습니다.`;
}

/** 누른 버튼이 작업 중에 비활성화되면 키보드 초점이 사라지므로, 끝난 뒤 돌려준다 */
function returnFocus(opener) {
  const current = document.activeElement;
  if (current === document.body || current === $('btn-cancel-load')) opener?.focus({ preventScroll: true });
}

// ========================================
// 분석 모델
// ========================================

function readSavedModel() {
  try {
    return storage?.getItem(MODEL_STORAGE_KEY) ?? null;
  } catch {
    return null;
  }
}

function selectModel(modelId) {
  if (state.phase === 'live') stopCamera();
  state.modelId = modelId;
  try {
    storage?.setItem(MODEL_STORAGE_KEY, modelId);
  } catch {
    /* 저장할 수 없어도 이번 방문에는 선택이 유지된다 */
  }
  hideNotice();
  renderControls();
}

/** 비전 모델이 실패했을 때 안내에 붙이는 버튼 */
const faceFallback = (model) =>
  (model.kind === 'vlm' ? { label: '얼굴 감지로 바꾸기', run: () => selectModel(FACE_MODEL_ID) } : null);

/**
 * 선택한 모델을 쓸 수 있게 한다. 끝나면 이전 단계로 되돌리지 않고 idle로 둔다.
 * @param {string} slotId - 진행률을 보여줄 자리
 * @returns {Promise<object|null>} 준비된 엔진. 취소했거나 실패하면 null
 */
async function prepareModel(slotId = 'video-wrapper') {
  const model = selectedModel();
  if (isModelReady()) return engineOf(model);

  placePreparation(slotId);
  const controller = (preparation = new AbortController());
  const opener = document.activeElement;
  setPhase('preparing');
  const onProgress = (progress) => {
    if (!controller.signal.aborted) renderPreparation(model.label, progress);
  };
  onProgress({ status: 'preparing' });
  $('prep').scrollIntoView({ block: 'nearest' });
  $('btn-cancel-load').focus({ preventScroll: true });
  try {
    engines[model.kind] ??= await ENGINE_LOADERS[model.kind]();
    controller.signal.throwIfAborted();
    await engines[model.kind].prepare(model.id, { onProgress, signal: controller.signal });
    return controller.signal.aborted ? null : engines[model.kind];
  } catch (err) {
    if (controller.signal.aborted) return null;
    console.error('모델 준비 실패:', err);
    state.queue = []; // 저절로 다시 내려받지 않는다. 사진은 목록에 남아 다시 분석할 수 있다
    const isVision = model.kind === 'vlm';
    showNotice(modelErrorMessage(err, { online: navigator.onLine, isVision }), {
      error: true,
      action: faceFallback(model),
    });
    return null;
  } finally {
    preparation = null;
    setPhase('idle');
    returnFocus(opener);
    hidePreparation();
    refreshCache();
  }
}

function cancelPreparation() {
  if (!preparation) return;
  state.queue = []; // 취소가 끝나기 전에 새로 추가한 사진만 이어서 분석한다
  preparation.abort();
  $('prep-title').textContent = '모델 준비를 취소하고 있습니다';
}

async function handleLoadModel() {
  hideNotice();
  if (state.source === 'photo' && state.photo) {
    await analyzePhotos([state.photo], 'board-progress');
    return;
  }
  await prepareModel('board-progress');
  analyzePhotos([]); // 준비하거나 취소하는 동안 추가된 사진을 이어서 처리한다
}

async function refreshCache() {
  const [urls, info] = await Promise.all([cachedUrls(), getCacheInfo()]);
  state.cachedIds = new Set(models.filter((m) => requiredUrls(m).every((url) => urls.has(url))).map((m) => m.id));
  const mb = (info?.used ?? 0) / 1e6;
  state.hasCachedFiles = urls.size > 0;
  $('cache-info').textContent = !state.hasCachedFiles
    ? '저장된 모델이 없습니다.'
    : `${mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${mb.toFixed(0)} MB`} 사용 중`;
  renderControls();
}

async function handleClearCache() {
  if (!confirm('이 브라우저에 저장된 모델 파일을 삭제할까요?\n다음에 사용할 때 다시 내려받습니다.')) return;
  await clearModelCache();
  await refreshCache();
}

async function checkWebGPU() {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    state.hasWebGPU = Boolean(adapter);
    const name = adapter?.info?.description || adapter?.info?.vendor;
    if (adapter) setBadge('webgpu-badge', name ? `WebGPU: ${name}` : 'WebGPU 사용 가능', 'success');
  } catch {
    state.hasWebGPU = false;
  }
  if (!state.hasWebGPU) setBadge('webgpu-badge', 'WebGPU 없음');
  if (IS_MOBILE) $('webgpu-badge').classList.add('hidden'); // 휴대전화의 얼굴 감지에는 필요 없는 정보다
  renderControls();
}

// ========================================
// 카메라
// ========================================

function showCameraIdle() {
  $('video-wrapper').dataset.view = 'idle';
  $('camera-idle-text').textContent = '카메라가 꺼져 있습니다. 시작하면 브라우저가 카메라 권한을 묻습니다.';
  resetVerdict('대기 중', '카메라를 시작하면 앞에 앉은 한 사람이 화면을 보고 있는지 계속 판정합니다.', { idle: true });
}

/** 카메라를 쓸 수 없을 때 안내에 붙이는 버튼 */
const photoFallback = { label: '사진으로 분석', run: showPhotoSource };

function showPhotoSource() {
  location.hash = '#photo';
  applyRoute(); // hashchange를 기다리지 않고 화면을 바꿔야 사라진 버튼의 초점을 옮길 수 있다
  $('btn-pick').focus();
}

async function startCamera() {
  if (state.phase !== 'idle') return;
  hideNotice();
  const run = (cameraRun = {});
  const engine = await prepareModel();
  if (!engine || cameraRun !== run) {
    analyzePhotos([]); // 취소가 끝나기 전에 사진 화면에서 추가된 사진을 처리한다
    return;
  }

  const video = $('webcam-video');
  setPhase('opening');
  try {
    await startWebcam(video, {
      onEnded: () => {
        if (cameraRun !== run) return;
        stopCamera();
        showNotice('카메라 연결이 끊겼습니다. 연결을 확인한 뒤 다시 시작하세요.', { error: true, action: photoFallback });
      },
    });
  } catch (err) {
    if (cameraRun !== run) return;
    console.error('카메라 시작 실패:', err);
    stopCamera();
    showNotice(cameraErrorMessage(err, { supported: Boolean(navigator.mediaDevices?.getUserMedia) }), {
      error: true,
      action: photoFallback,
    });
    return;
  }
  if (cameraRun !== run) return; // 권한 창이 열려 있는 동안 다른 화면으로 옮긴 경우

  $('video-wrapper').dataset.view = 'camera';
  resetVerdict('분석 중', '첫 판정을 기다리고 있습니다.');
  setPhase('live');
  ledger.start();
  const handlers = createLiveHandlers(selectedModel().kind === 'face' ? FACE_LOG_INTERVAL_MS : 0);
  engine.startLive(video, { getResolution, ...handlers }).catch((err) => {
    if (cameraRun === run) failLive(err);
  });
}

function createLiveHandlers(logInterval) {
  let shown = null;
  let shownAt = -Infinity;
  let loggedAt = -Infinity;
  let errors = 0;

  return {
    onAnalyzing: () => setAnalyzing(true),
    onVerdict(verdict) {
      errors = 0;
      const now = performance.now();
      const changed = verdict.status !== shown?.status;
      setAnalyzing(false);
      setSignal(verdict.status, { inTab: true });
      drawLiveBox(verdict);
      if (changed) announce(`현재 상태: ${STATUS_LABELS[verdict.status]}`);
      if (changed || now - shownAt >= FACE_RENDER_INTERVAL_MS) {
        renderVerdict(verdict, `${new Date().toLocaleTimeString('ko-KR')} · 한 번 분석에 ${formatSeconds(verdict.elapsedMs)}`);
        shown = verdict;
        shownAt = now;
      }
      if (now - loggedAt >= logInterval) {
        loggedAt = now;
        state.session = recordVerdict(state.session, verdict.status, verdict.reason);
        saveSession(storage, state.session);
        renderSession(state.session);
      }
    },
    onError(err) {
      setAnalyzing(false);
      errors += 1;
      if (errors < MAX_CONSECUTIVE_ERRORS) {
        console.warn('프레임 분석 실패:', err);
        return;
      }
      failLive(err);
    },
  };
}

function failLive(err) {
  console.error('실시간 분석 중단:', err);
  stopCamera();
  showNotice(`카메라를 껐습니다. ${analysisErrorMessage(err)}`, { error: true, action: faceFallback(selectedModel()) });
}

function drawLiveBox({ box, status }) {
  const canvas = $('face-overlay-canvas');
  const { videoWidth, videoHeight } = $('webcam-video');
  if (canvas.width !== videoWidth || canvas.height !== videoHeight) {
    canvas.width = videoWidth;
    canvas.height = videoHeight;
  }
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  drawFaceBox(canvas, box, status);
}

function stopCamera() {
  cameraRun = null;
  for (const engine of Object.values(engines)) engine.stopLive();
  stopWebcam($('webcam-video'));
  if (state.phase !== 'live' && state.phase !== 'opening') return;
  setAnalyzing(false);
  setSignal(null);
  showCameraIdle();
  setPhase('idle');
}

function handleResetSession() {
  if (!confirm('집계와 분석 기록을 모두 지우고 새 세션을 시작할까요?')) return;
  clearSession(storage);
  state.session = createSession();
  renderSessionNote(null);
  renderSession(state.session);
}

function restoreSession() {
  const saved = loadSession(storage);
  if (!saved || saved.stats.total === 0) return;
  state.session = saved;
  renderSessionNote(saved.startedAt);
}

// ========================================
// 사진
// ========================================

/** 목록에서 지난 사진을 고른다 */
function selectPhoto(photo) {
  showPhoto(photo);
  renderControls();
  revealStage();
}

function showPhoto(photo) {
  state.photo = photo;
  renderPhotoList(state.photos, photo, selectPhoto);
  renderAsk();
  $('btn-reanalyze').classList.toggle('hidden', !photo);
  $('btn-reanalyze').textContent = photo?.verdict || photo?.failed ? '이 사진 다시 분석' : '이 사진 분석';
  if (!photo) {
    $('video-wrapper').dataset.view = 'idle';
    $('camera-idle-text').textContent = IS_MOBILE
      ? ''
      : '사진을 여기에 끌어다 놓거나 붙여 넣어도 됩니다.';
    resetVerdict('대기 중', '사진을 고르거나 예시 사진을 눌러 보세요.', { idle: true });
    setSignal(null);
    return;
  }

  $('video-wrapper').dataset.view = 'photo';
  drawPhoto(photo);
  if (photo.verdict) {
    renderVerdict(photo.verdict, `${runLabel(photo)} · ${photo.name}`);
    setSignal(photo.verdict.status);
  } else {
    resetVerdict(photo.failed ? '분석 실패' : '분석 전', photo.failed ? '이 사진을 분석하지 못했습니다. 다시 분석해 보세요.' : photo.name);
    setSignal(null);
  }
}

/** 목록의 한 줄. 같은 사진을 다른 모델로 분석한 줄끼리는 image와 answers를 함께 쓴다 */
const createEntry = ({ name, image, answers }) => ({
  name, image, answers, thumbnail: createThumbnail(image), verdict: null, setup: '', modelLabel: '', failed: false,
});

/** @param {{ name: string, blob: Blob }[]} items */
async function addPhotos(items, rejected = []) {
  const added = [];
  for (const { name, blob } of items) {
    try {
      const image = await decodePhoto(blob);
      added.push(createEntry({ name, image, answers: [] }));
    } catch {
      rejected.push({ name, reason: '이 브라우저가 열 수 없는 이미지 형식입니다' });
    }
  }
  if (state.source !== 'photo') return;
  if (rejected.length > 0) showNotice(rejectionMessage(rejected), { error: true });
  if (added.length === 0) return;

  state.photos = [...added.toReversed(), ...state.photos].slice(0, MAX_PHOTOS);
  if (state.phase !== 'idle') {
    // 모델 준비나 다른 사진의 분석이 끝날 때까지 기다리므로, 받았다는 사실을 바로 보여 준다
    if (state.photo) renderPhotoList(state.photos, state.photo, selectPhoto);
    else showPhoto(added[0]);
    announce(`사진 ${added.length}장을 목록에 추가했습니다. 차례가 되면 분석합니다.`);
  }
  await analyzePhotos(added);
}

function handleFiles(files) {
  if (files.length === 0) return;
  hideNotice();
  const { accepted, rejected } = sortPhotoFiles(files);
  addPhotos(accepted.map((file) => ({ name: file.name || '붙여 넣은 이미지', blob: file })), rejected);
}

/** 사진을 한 장씩 차례로 분석한다. 분석 중에 추가된 사진은 뒤에 이어서 처리한다 */
async function analyzePhotos(photos, slotId) {
  state.queue.push(...photos);
  if (state.phase !== 'idle' || state.queue.length === 0) return;

  showPhoto(state.queue[0]);
  if (!slotId) revealStage();
  const engine = await prepareModel(slotId);
  if (!engine) {
    analyzePhotos([]); // 취소가 끝나기 전에 추가된 사진이 있으면 다시 시작한다
    return;
  }

  const run = currentRun();
  const opener = document.activeElement;
  ledger.start();
  setPhase('judging');
  revealStage();
  while (state.queue.length > 0) {
    const queued = state.queue.shift();
    if (!state.photos.includes(queued)) continue; // 목록에서 지워진 사진
    const photo = entryForRun(state.photos, queued, run.setup) ?? addRunEntry(queued);
    showPhoto(photo);
    resetVerdict('분석 중', photo.name);
    setAnalyzing(true);
    await nextPaint(); // 얼굴 감지는 동기 실행이므로 진행 표시를 먼저 그린다
    try {
      photo.verdict = await engine.analyzePhoto(photo.image, { resolution: run.resolution });
      photo.setup = run.setup;
      photo.modelLabel = run.label;
      photo.failed = false;
    } catch (err) {
      console.error('사진 분석 실패:', err);
      photo.verdict = null;
      photo.failed = true;
      showNotice(analysisErrorMessage(err), { error: true, action: faceFallback(selectedModel()) });
    }
    setAnalyzing(false);
    if (state.source !== 'photo') break;
    if (state.photos.includes(photo)) {
      showPhoto(photo);
      announce(photo.verdict ? `${photo.name}: ${STATUS_LABELS[photo.verdict.status]}. ${photo.verdict.reason}` : `${photo.name}: 분석 실패`);
    }
  }
  setPhase('idle');
  returnFocus(opener);
}

/** 지금 고른 모델과 크기. 얼굴 감지는 크기를 쓰지 않는다 */
function currentRun() {
  const { id, kind, label } = selectedModel();
  const resolution = getResolution();
  return kind === 'vlm'
    ? { resolution, setup: `${id}@${resolution}`, label: `${label} ${resolution}px` }
    : { resolution, setup: id, label };
}

/** 같은 사진의 새 결과를 앞 결과 바로 위에 놓는다 */
function addRunEntry(photo) {
  const entry = createEntry(photo);
  state.photos = state.photos.toSpliced(state.photos.indexOf(photo), 0, entry).slice(0, MAX_PHOTOS);
  return entry;
}

async function handleAsk(event) {
  event.preventDefault();
  const input = $('ask-input');
  const question = cleanQuestion(input.value);
  const { photo } = state;
  if (state.phase !== 'idle' || !photo) return;
  const problem = !question ? '질문을 먼저 써 주세요.'
    : selectedModel().isEnglishOnly && hasKorean(question) ? '이 모델은 한국어 질문을 이해하지 못합니다. 영어로 써 주세요.'
      : '';
  if (problem) {
    $('ask-hint').textContent = problem;
    $('ask-hint').classList.add('is-error');
    input.focus();
    announce(problem);
    return;
  }

  hideNotice();
  const engine = await prepareModel('ask-progress');
  if (!engine) {
    analyzePhotos([]);
    return;
  }
  const run = currentRun();
  ledger.start();
  setPhase('judging');
  $('btn-ask').textContent = '답하는 중';
  try {
    const { answer, elapsedMs } = await engine.askPhoto(photo.image, question, { resolution: run.resolution });
    photo.answers.unshift({ question, answer, elapsedMs, modelLabel: run.label });
    announce(`${question} ${answer}`);
  } catch (err) {
    console.error('질문 실패:', err);
    showNotice(analysisErrorMessage(err), { error: true, action: faceFallback(selectedModel()) });
  }
  setPhase('idle');
  if (state.source === 'photo') input.focus({ preventScroll: true });
  analyzePhotos([]); // 답하는 동안 추가된 사진을 이어서 처리한다
}

/** requestAnimationFrame은 가려진 탭에서 멈추므로 타이머로 한 번 그릴 시간을 준다 */
const nextPaint = () => new Promise((resolve) => { setTimeout(resolve, 60); });

async function handleSample(button) {
  const { sample, name } = button.dataset;
  button.disabled = true; // 받는 동안 여러 번 눌러도 한 번만 추가한다. 이후에는 renderControls가 관리한다
  hideNotice();
  try {
    const response = await fetch(`/samples/${sample}.webp`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await addPhotos([{ name, blob: await response.blob() }]);
  } catch (err) {
    console.error('예시 사진을 불러오지 못함:', err);
    showNotice('예시 사진을 불러오지 못했습니다. 인터넷 연결을 확인한 뒤 다시 누르세요.', { error: true });
  } finally {
    renderControls();
    returnFocus(button);
  }
}

function handleClearPhotos() {
  state.photos = [];
  state.queue = [];
  hideNotice();
  showPhoto(null);
  renderControls();
  $('btn-pick').focus(); // 누른 버튼은 비활성화되어 초점을 잃는다
}

function bindPhotoInputs() {
  const input = $('photo-input');
  $('btn-pick').addEventListener('click', () => input.click());
  input.addEventListener('change', () => {
    const files = [...input.files];
    input.value = ''; // 같은 파일을 다시 골라도 change가 일어나도록 비운다
    handleFiles(files);
  });

  // 놓을 위치가 어긋나도 브라우저가 파일을 열어 화면을 떠나지 않도록 창 전체에서 받는다
  const frame = $('video-wrapper');
  const carriesFiles = (event) => event.dataTransfer?.types.includes('Files');
  window.addEventListener('dragover', (event) => {
    if (!carriesFiles(event)) return;
    event.preventDefault();
    frame.classList.toggle('is-drop-target', state.source === 'photo');
  });
  window.addEventListener('dragleave', (event) => {
    if (!event.relatedTarget) frame.classList.remove('is-drop-target');
  });
  window.addEventListener('drop', (event) => {
    if (!carriesFiles(event)) return;
    event.preventDefault();
    frame.classList.remove('is-drop-target');
    if (state.source === 'photo') handleFiles([...event.dataTransfer.files]);
  });
  document.addEventListener('paste', (event) => {
    if (state.source === 'photo') handleFiles([...event.clipboardData.files]);
  });
  for (const button of document.querySelectorAll('.sample')) {
    button.addEventListener('click', () => handleSample(button));
  }
}

// ========================================
// 초기화
// ========================================

function init() {
  $('btn-start').addEventListener('click', () => (['live', 'opening'].includes(state.phase) ? stopCamera() : startCamera()));
  $('btn-load-model').addEventListener('click', handleLoadModel);
  $('btn-cancel-load').addEventListener('click', cancelPreparation);
  $('btn-clear-cache').addEventListener('click', handleClearCache);
  $('btn-reset-session').addEventListener('click', handleResetSession);
  $('btn-reanalyze').addEventListener('click', () => {
    hideNotice();
    analyzePhotos([state.photo]);
  });
  $('ask').addEventListener('submit', handleAsk);
  $('ask-input').addEventListener('input', renderAsk);
  $('btn-clear-photos').addEventListener('click', handleClearPhotos);
  $('app-notice-close').addEventListener('click', hideNotice);
  $('app-notice-action').addEventListener('click', () => {
    hideNotice();
    noticeAction?.();
  });
  bindPhotoInputs();

  restoreSession();
  applyRoute({ moveFocus: false });
  window.addEventListener('hashchange', () => applyRoute());
  checkWebGPU();
}

init();
