/**
 * 카메라 세션의 집계와 기록
 */

import { STATUS_LABELS } from '../focus-analyzer.js';
import { focusRate, HISTORY_LIMIT } from '../session-store.js';
import { $, el } from './dom.js';

const clock = (at) => new Date(at).toLocaleTimeString('ko-KR');

export function renderSession({ stats, history }) {
  for (const key of ['total', 'focused', 'distracted', 'absent']) $(`stat-${key}`).textContent = stats[key];

  const unreadable = stats.total - stats.focused - stats.distracted - stats.absent;
  $('tally-note').classList.toggle('hidden', unreadable === 0);
  $('tally-note').textContent = `얼굴을 확인하지 못한 ${unreadable}번은 전체에만 더했습니다.`;

  const rate = focusRate(stats);
  $('focus-rate-value').textContent = rate === null ? '--%' : `${rate}%`;
  $('focus-rate-fill').style.transform = `scaleX(${(rate ?? 0) / 100})`;
  $('signal-rate').textContent = rate === null ? '--' : String(rate);
  $('btn-reset-session').disabled = stats.total === 0;

  $('step-row').replaceChildren(...stepCells(history));
  $('history-list').replaceChildren(
    ...(history.length > 0
      ? history.map(historyItem)
      : [el('p', { className: 'history-empty', textContent: '아직 분석 기록이 없습니다.' })]),
  );
}

export function renderSessionNote(startedAt) {
  const note = $('session-note');
  note.classList.toggle('hidden', startedAt === null);
  if (startedAt === null) return;
  const started = new Date(startedAt).toLocaleString('ko-KR', {
    month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit',
  });
  note.textContent = `${started}에 시작한 세션을 이어서 집계합니다.`;
}

function stepCells(history) {
  const ordered = [...history].reverse(); // 오래된 것부터
  const offset = HISTORY_LIMIT - ordered.length;
  return Array.from({ length: HISTORY_LIMIT }, (_, i) => {
    const entry = ordered[i - offset];
    if (!entry) return el('li', { className: 'step', ariaHidden: 'true' });
    const title = `${clock(entry.at)} ${STATUS_LABELS[entry.status]}`;
    const isNewest = i === HISTORY_LIMIT - 1;
    return el('li', {
      className: `step${isNewest ? ' is-now' : ''}`, title, ariaLabel: title, dataset: { status: entry.status },
    });
  });
}

function historyItem(entry) {
  return el('div', { className: 'history-item' },
    el('div', { className: `history-dot ${entry.status}` }),
    el('div', { className: 'history-body' },
      el('div', { className: 'history-text', textContent: entry.text }),
      el('div', { className: 'history-meta' },
        el('span', { className: 'history-time', textContent: clock(entry.at) }),
        el('span', { className: `history-status ${entry.status}`, textContent: STATUS_LABELS[entry.status] }))));
}
