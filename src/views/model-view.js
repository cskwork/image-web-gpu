/**
 * 분석 모델 표지판과 준비 과정 표시
 */

import { $, el } from './dom.js';

export function renderModelList(models, { selectedId, cachedIds, hasWebGPU, disabled }, onSelect) {
  const list = $('model-list');
  const focusedId = list.contains(document.activeElement) ? document.activeElement.value : null;

  list.replaceChildren(...models.map((model) => {
    const input = el('input', {
      type: 'radio', name: 'model', value: model.id, checked: model.id === selectedId, disabled,
      onchange: () => onSelect(model.id),
    });
    const warning = model.kind === 'vlm' && !hasWebGPU ? ' WebGPU가 없어 매우 느립니다.' : '';
    return el('label', { className: 'model-option' },
      input,
      el('span', { className: 'model-option-body' },
        el('strong', { textContent: model.label }),
        el('span', { textContent: model.summary + warning })),
      el('span', { className: 'model-option-size' },
        model.size,
        cachedIds.has(model.id) ? el('small', { textContent: '저장됨' }) : ''));
  }));

  if (focusedId) list.querySelector(`input[value="${CSS.escape(focusedId)}"]`)?.focus();
}

/** 진행률을 누른 단추가 있는 자리로 옮긴다 */
export function placePreparation(slotId) {
  $(slotId).append($('prep'));
}

export function renderPreparation(modelLabel, { status, progress, detail }) {
  const bar = $('progress-bar');
  $('prep').classList.remove('hidden');
  $('prep-title').textContent = `${status === 'loading' ? '내려받는 중' : '실행 준비 중'}: ${modelLabel}`;
  $('progress-text').textContent = status === 'loading' ? `${detail} · ${progress}%` : '잠시만 기다려 주세요.';
  setBadge('model-badge', status === 'loading' ? `모델 받는 중 ${progress}%` : '모델 준비 중');
  if (status === 'loading') bar.value = progress;
  else bar.removeAttribute('value'); // 끝나는 시점을 알 수 없는 단계
}

export function hidePreparation() {
  $('prep').classList.add('hidden');
}

export function setBadge(id, text, tone = 'neutral') {
  const badge = $(id);
  badge.textContent = text;
  badge.className = `badge badge-${tone}`;
}
