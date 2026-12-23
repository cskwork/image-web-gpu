/**
 * 신호등과 화면 안 상태 표시, 탭 제목과 아이콘
 */

import { FocusStatus, STATUS_LABELS } from '../focus-analyzer.js';
import { $ } from './dom.js';

const APP_TITLE = document.title;
const DEFAULT_FAVICON = '/favicon.svg';
const LAMPS = {
  [FocusStatus.ABSENT]: { color: '#ff4d3f', y: 8 },
  [FocusStatus.DISTRACTED]: { color: '#ffb020', y: 16 },
  [FocusStatus.FOCUSED]: { color: '#1fd1ad', y: 24 },
};

let lit = 'idle';

/**
 * 등을 즉시 켜고, 이전 등은 한 박자 동안 잔광을 남긴다.
 * @param {string|null} status - null이면 모두 끈다
 * @param {{ inTab?: boolean }} options - 다른 탭에서도 보이도록 탭 제목과 아이콘에 반영할지 여부
 */
export function setSignal(status, { inTab = false } = {}) {
  const next = status in LAMPS ? status : 'idle';
  const label = status ? STATUS_LABELS[status] : '대기 중';
  setChip(label, next);
  if (next === lit) return;

  const head = $('signal-head');
  const previous = head.querySelector(`[data-lamp="${lit}"]`);
  if (previous) {
    previous.classList.remove('is-decaying');
    void previous.offsetWidth; // 애니메이션 재시작
    previous.classList.add('is-decaying');
    setTimeout(() => previous.classList.remove('is-decaying'), 600);
  }

  lit = next;
  head.dataset.state = next;
  head.setAttribute('aria-label', `판정 신호: ${label}`);
  document.title = inTab && next !== 'idle' ? `[${label}] ${APP_TITLE}` : APP_TITLE;
  setFavicon(inTab ? next : 'idle');
}

export function setAnalyzing(analyzing) {
  $('signal-head').dataset.analyzing = String(analyzing);
  if (analyzing) setChip('분석 중', 'analyzing');
}

function setChip(label, state) {
  $('focus-label').textContent = label;
  $('focus-icon').className = `focus-icon ${state}`;
}

function setFavicon(state) {
  const link = document.querySelector('link[rel="icon"]');
  if (state === 'idle') {
    link.href = DEFAULT_FAVICON;
    return;
  }
  const lamps = Object.entries(LAMPS)
    .map(([status, { color, y }]) => `<circle cx='16' cy='${y}' r='4' fill='${status === state ? color : '#2a3038'}'/>`)
    .join('');
  const svg = `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect x='8' y='1' width='16' height='30' rx='4' fill='#0d0f12'/>${lamps}</svg>`;
  link.href = `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

/** 얼굴 위치 상자. 상태는 등과 글자로도 표시되므로 색은 보조 정보다 */
export function drawFaceBox(canvas, box, status) {
  if (!box) return;
  const ctx = canvas.getContext('2d');
  const padding = 0.03;
  ctx.strokeStyle = LAMPS[status]?.color ?? '#aab1bb';
  ctx.lineWidth = Math.max(2, canvas.width / 320);
  ctx.beginPath();
  ctx.roundRect(
    (box.x - padding) * canvas.width,
    (box.y - padding) * canvas.height,
    (box.width + padding * 2) * canvas.width,
    (box.height + padding * 2) * canvas.height,
    canvas.width / 80,
  );
  ctx.stroke();
}
