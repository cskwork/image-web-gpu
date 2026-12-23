/**
 * 모델 파일 캐시 (IndexedDB, 대용량은 OPFS)
 * AI 런타임에 의존하지 않으므로 런타임을 내려받기 전에도 저장 상태를 확인할 수 있다.
 */

import { log } from './debug.js';

// IndexedDB 캐시 (Safari 호환 - Cache API는 Safari에서 대용량 파일 저장 실패)
const DB_NAME = 'onnx-model-cache';
const DB_VERSION = 1;
const STORE_NAME = 'files';

// 모바일 감지
const IS_MOBILE = typeof navigator !== 'undefined' && (
  /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
  (navigator.maxTouchPoints > 0 && (typeof screen !== 'undefined' && screen.width < 1024))
);
// 모바일: 50MB 이상은 OPFS 스트리밍 또는 URL 직접 전달
// 데스크톱: 2GB까지 JS 버퍼링 + IDB 캐시
export const LARGE_FILE_THRESHOLD = IS_MOBILE ? 50 * 1024 * 1024 : 2 * 1024 * 1024 * 1024;

// OPFS 지원 여부 (Safari 17+, Chrome 86+)
let _opfsSupported = null;
async function isOPFSSupported() {
  if (_opfsSupported !== null) return _opfsSupported;
  try {
    const root = await navigator.storage.getDirectory();
    const testHandle = await root.getFileHandle('__opfs_test__', { create: true });
    const writable = await testHandle.createWritable();
    await writable.close();
    await root.removeEntry('__opfs_test__');
    _opfsSupported = true;
  } catch {
    _opfsSupported = false;
  }
  return _opfsSupported;
}

/**
 * OPFS에 fetch 스트림을 JS 메모리 없이 직접 저장
 * @returns {string|null} blob URL (성공 시) 또는 null (실패 시)
 */
export async function streamToOPFS(url, fetchOptions, onProgress) {
  if (!(await isOPFSSupported())) return null;

  // 파일명을 URL 해시로 생성 (충돌 방지)
  const safeKey = 'onnx_' + btoa(url).replace(/[^a-zA-Z0-9]/g, '').slice(0, 60);

  try {
    const root = await navigator.storage.getDirectory();

    // 이미 캐시된 파일 확인
    try {
      const existing = await root.getFileHandle(safeKey);
      const file = await existing.getFile();
      // HEAD 요청으로 원본 크기 확인
      const headResp = await fetch(url, { method: 'HEAD', ...fetchOptions });
      const expectedSize = parseInt(headResp.headers.get('content-length') || '0', 10);
      if (file.size > 0 && (!expectedSize || file.size >= expectedSize)) {
        log(`[OPFS HIT] ${url.split('/').pop()} (${(file.size / 1e6).toFixed(1)} MB)`);
        return URL.createObjectURL(file);
      }
      // 불완전 -> 삭제 후 재다운로드
      await root.removeEntry(safeKey);
    } catch { /* 파일 없음 - 정상 */ }

    // 스트리밍 다운로드 -> OPFS 직접 쓰기
    const response = await fetch(url, fetchOptions);
    if (!response.ok) return null;

    const contentLength = parseInt(response.headers.get('content-length') || '0', 10);
    const fileHandle = await root.getFileHandle(safeKey, { create: true });
    const writable = await fileHandle.createWritable();
    const reader = response.body.getReader();
    let received = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      await writable.write(value);
      received += value.length;
      if (onProgress && contentLength) onProgress(received, contentLength);
    }

    await writable.close();

    // 저장된 파일의 blob URL 반환
    const file = await (await root.getFileHandle(safeKey)).getFile();
    log(`[OPFS SAVED] ${url.split('/').pop()} (${(file.size / 1e6).toFixed(1)} MB)`);
    return URL.createObjectURL(file);
  } catch (e) {
    if (e?.name === 'AbortError') throw e;
    log(`[OPFS ERROR] ${e.message}`);
    return null;
  }
}

/**
 * OPFS 캐시 전체 삭제
 */
async function clearOPFS() {
  try {
    if (!(await isOPFSSupported())) return;
    const root = await navigator.storage.getDirectory();
    for await (const [name] of root.entries()) {
      if (name.startsWith('onnx_')) await root.removeEntry(name);
    }
    log('[OPFS CLEARED]');
  } catch (e) {
    log(`[OPFS CLEAR ERROR] ${e.message}`);
  }
}

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idbGet(key) {
  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } catch { return null; }
}

async function idbPut(key, value) {
  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onabort = () => reject(tx.error); // 저장 공간이 부족하면 error 없이 abort만 온다
    });
  } catch (e) {
    console.warn('[IDB WRITE ERROR]', e);
  }
}

async function idbGetAllKeys() {
  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAllKeys();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
  } catch { return []; }
}

async function idbClear() {
  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => resolve(true);
      tx.onerror = () => reject(tx.error);
    });
  } catch { return false; }
}

/**
 * 다운로드 -> ArrayBuffer 직접 반환 (메모리 최적화)
 * chunks 배열 없이 사전 할당 버퍼에 바로 쓴다.
 * 피크 메모리: contentLength 1배 (이전: 3-5배)
 */
async function downloadAsBuffer(url, options = {}, onProgress) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`Fetch failed: ${response.status}`);

  const contentLength = parseInt(response.headers.get('content-length') || '0', 10);

  // 진행률 불필요하거나 크기 모르면 한번에 읽기
  if (!contentLength || !onProgress) {
    return { buffer: await response.arrayBuffer(), contentLength };
  }

  // 사전 할당 버퍼에 직접 스트리밍 (chunk 배열 없이)
  const reader = response.body.getReader();
  const buffer = new Uint8Array(contentLength);
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer.set(value, received);
    received += value.length;
    onProgress(received, contentLength);
  }

  return { buffer: buffer.buffer, contentLength };
}

/**
 * IndexedDB 캐시 기반 fetch (Safari/Chrome 모두 호환)
 * 메모리 최적화: ArrayBuffer를 한 번만 할당, clone/copy 없음
 */
export async function fetchWithCache(url, options = {}, onProgress = null) {
  if (!url.startsWith('http://') && !url.startsWith('https://')) {
    return fetch(url, options);
  }

  const fileName = url.split('/').pop();

  // 1. IndexedDB 캐시 확인
  try {
    const cached = await idbGet(url);
    if (cached && cached.buffer) {
      const expectedSize = cached.expectedSize || 0;
      if (expectedSize > 0 && cached.buffer.byteLength < expectedSize) {
        log(`[IDB INCOMPLETE] ${fileName}: ${(cached.buffer.byteLength / 1e6).toFixed(1)} / ${(expectedSize / 1e6).toFixed(1)} MB`);
      } else {
        log(`[IDB HIT] ${fileName} (${(cached.buffer.byteLength / 1e6).toFixed(1)} MB)`);
        return new Response(cached.buffer, { status: 200 });
      }
    }
  } catch (e) {
    log(`[IDB READ ERROR] ${e.message}`);
  }

  // 2. 다운로드 (단일 ArrayBuffer로 직접 수신)
  log(`[Network] ${fileName}...`);
  const { buffer, contentLength } = await downloadAsBuffer(url, options, onProgress);

  // 3. IDB 저장. 끝까지 기다려야 '저장됨' 표시가 실제 상태와 일치한다. 실패해도 이번 실행은 계속한다
  await idbPut(url, { buffer, expectedSize: contentLength, savedAt: Date.now() })
    .then(() => log(`[IDB SAVED] ${fileName} (${(buffer.byteLength / 1e6).toFixed(1)} MB)`))
    .catch((e) => log(`[IDB SAVE FAIL] ${fileName}: ${e.message}`));

  // 4. Response 래핑 (buffer 참조만 전달, 복사 없음)
  return new Response(buffer, { status: 200 });
}

/** 저장된 파일의 URL 목록 */
export async function cachedUrls() {
  return new Set(await idbGetAllKeys());
}

export async function isCached(url) {
  return (await cachedUrls()).has(url);
}

/**
 * 모델 캐시 삭제
 */
export async function clearModelCache() {
  const idbCleared = await idbClear();
  await clearOPFS();
  try { await caches.delete('onnx-models-v1'); } catch {}
  log(idbCleared ? 'Model cache cleared' : 'No cache to clear');
  return idbCleared;
}

/**
 * 캐시 사용량 조회
 */
export async function getCacheInfo() {
  try {
    // navigator.storage.estimate로 전체 사용량 조회 (버퍼 로드 없이)
    let used = 0;
    let available = 0;

    if (navigator.storage?.estimate) {
      const est = await navigator.storage.estimate();
      used = est.usage || 0;
      available = est.quota || 0;
    } else {
      // 폴백: IDB에서 expectedSize 합산 (버퍼 로드 없이)
      const keys = await idbGetAllKeys();
      for (const key of keys) {
        const entry = await idbGet(key);
        if (entry) used += entry.expectedSize || 0;
      }
    }

    return { used, available };
  } catch (e) {
    log('Error getting cache info:', e);
    return null;
  }
}
