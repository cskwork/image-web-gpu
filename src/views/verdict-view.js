/**
 * 현재 판정과 그 근거
 */

import { STATUS_LABELS } from '../focus-analyzer.js';
import { $, el } from './dom.js';

export function renderVerdict({ status, reason, evidence }, meta) {
  $('current-status').className = `verdict ${status}`;
  $('verdict-word').textContent = STATUS_LABELS[status];
  $('current-description').textContent = reason;
  $('verdict-meta').textContent = meta;
  $('evidence').classList.remove('hidden');
  $('evidence-list').replaceChildren(...evidence.map(evidenceRow));
}

/** @param {{ idle?: boolean }} options - 아직 분석할 것이 없는 상태. 좁은 화면에서는 자리를 차지하지 않는다 */
export function resetVerdict(word, description, { idle = false } = {}) {
  $('current-status').className = idle ? 'verdict is-idle' : 'verdict';
  $('verdict-word').textContent = word;
  $('current-description').textContent = description;
  $('verdict-meta').textContent = '';
  $('evidence').classList.add('hidden');
}

function evidenceRow({ label, text, value, limit, unit, exceeded }) {
  const row = el('div', { className: 'evidence-row' }, el('dt', { textContent: label }));
  if (text !== undefined) {
    row.append(el('dd', { className: 'evidence-text', textContent: text }));
    return row;
  }

  const format = (n) => (unit === '°' ? `${Math.round(n)}°` : n.toFixed(2));
  const fill = el('span', { className: 'evidence-fill' });
  fill.style.transform = `scaleX(${Math.min(1, value / (limit * 1.5))})`; // 눈금은 기준의 1.5배까지
  row.classList.toggle('is-exceeded', exceeded);
  row.append(
    el('dd', { className: 'evidence-value' }, format(value), el('small', { textContent: ` / 기준 ${format(limit)}${exceeded ? ' 초과' : ''}` })),
    el('dd', { className: 'evidence-scale', ariaHidden: 'true' }, fill),
  );
  return row;
}
