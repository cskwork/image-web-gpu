/**
 * 고른 사진과 목록
 */

import { STATUS_LABELS } from '../focus-analyzer.js';
import { $, el, formatSeconds } from './dom.js';
import { drawFaceBox } from './signal-view.js';

export function drawPhoto(photo) {
  const canvas = $('photo-canvas');
  canvas.width = photo.image.width;
  canvas.height = photo.image.height;
  canvas.getContext('2d').drawImage(photo.image, 0, 0);
  if (photo.verdict) drawFaceBox(canvas, photo.verdict.box, photo.verdict.status);
  canvas.setAttribute('aria-label', `고른 사진: ${photo.name}`);
}

export function renderPhotoList(photos, selected, onSelect) {
  $('btn-clear-photos').disabled = photos.length === 0;
  $('photo-list').replaceChildren(
    ...(photos.length > 0
      ? photos.map((photo) => photoItem(photo, photo === selected, onSelect))
      : [el('li', { className: 'history-empty', textContent: '아직 분석한 사진이 없습니다.' })]),
  );
}

function photoItem(photo, isSelected, onSelect) {
  const { verdict } = photo;
  const status = verdict ? STATUS_LABELS[verdict.status] : photo.failed ? '분석 실패' : '분석 전';
  const button = el('button', { type: 'button', className: 'photo-item', onclick: () => onSelect(photo) },
    photo.thumbnail,
    el('span', { className: 'photo-item-body' },
      el('span', { className: 'photo-item-name', textContent: photo.name, title: photo.name }),
      el('span', { className: 'history-meta' },
        el('span', { className: `history-status ${verdict?.status ?? ''}`, textContent: status }),
        verdict ? el('span', { textContent: runLabel(photo) }) : '')));
  if (isSelected) button.setAttribute('aria-current', 'true');
  return el('li', {}, button);
}

/** "비전 모델 기본 256px · 0.84초" */
export function runLabel({ modelLabel, verdict }) {
  return verdict?.elapsedMs === undefined ? modelLabel : `${modelLabel} · ${formatSeconds(verdict.elapsedMs)}`;
}

/** 직접 쓴 질문과 답. 최근 것이 앞에 온다 */
export function renderAnswers(answers) {
  $('answer-list').replaceChildren(...answers.map(({ question, answer, modelLabel, elapsedMs }) => el('div', { className: 'answer' },
    el('dt', { textContent: question }),
    el('dd', { textContent: answer || '모델이 답을 내놓지 않았습니다.' }),
    el('dd', { className: 'answer-meta', textContent: `${modelLabel} · ${formatSeconds(elapsedMs)}` }))));
}

export function createThumbnail(image) {
  const canvas = el('canvas', { className: 'photo-thumb', width: 128, height: 96, ariaHidden: 'true' });
  const scale = Math.max(canvas.width / image.width, canvas.height / image.height);
  const width = image.width * scale;
  const height = image.height * scale;
  canvas.getContext('2d').drawImage(image, (canvas.width - width) / 2, (canvas.height - height) / 2, width, height);
  return canvas;
}
