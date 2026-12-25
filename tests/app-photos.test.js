/**
 * 모델을 준비하는 동안 추가한 사진이 사라지지 않는지 확인한다.
 * 실제 app.js를 최소한의 가짜 DOM과 가짜 얼굴 감지 엔진으로 실행한다.
 */
import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';

registerHooks({
  load(url, context, next) {
    if (!url.endsWith('/src/face-detector.js')) return next(url, context);
    return {
      format: 'module',
      shortCircuit: true,
      source: ['isReady', 'prepare', 'analyzePhoto', 'startLive', 'stopLive']
        .map((name) => `export const ${name} = (...args) => globalThis.fakeEngine.${name}(...args);`).join('\n'),
    };
  },
});

class FakeElement extends EventTarget {
  dataset = {};
  style = {};
  attributes = {};
  children = [];
  textContent = '';
  className = '';
  classes = new Set();
  classList = {
    add: (name) => this.classes.add(name),
    remove: (name) => this.classes.delete(name),
    toggle: (name, on = !this.classes.has(name)) => (on ? this.classes.add(name) : this.classes.delete(name)),
  };
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  contains() { return false; }
  querySelector() { return null; }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; }
  scrollIntoView() { this.scrolled = (this.scrolled ?? 0) + 1; }
  focus() { document.activeElement = this; }
  getContext() { return { drawImage() {}, clearRect() {} }; }
}

const elements = new Map();
const byId = (id) => {
  if (!elements.has(id)) elements.set(id, new FakeElement());
  return elements.get(id);
};
const favicon = new FakeElement();
const fakeDocument = Object.assign(new EventTarget(), {
  title: 'test',
  body: new FakeElement(),
  activeElement: null,
  getElementById: byId,
  createElement: () => new FakeElement(),
  querySelector: () => favicon,
  querySelectorAll: () => [],
});
fakeDocument.activeElement = fakeDocument.body;
byId('resolution-select').value = '384';

const fakeWindow = Object.assign(new EventTarget(), { localStorage: null, scrollTo() {} });
const define = (name, value) => Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
define('document', fakeDocument);
define('window', fakeWindow);
define('screen', { width: 1440 });
define('location', { hash: '#photo', origin: 'http://localhost' });
define('navigator', { userAgent: 'test', maxTouchPoints: 0, onLine: true, storage: undefined });
define('PerformanceObserver', class { observe() {} });
define('createImageBitmap', async () => ({ width: 100, height: 100, close() {} }));

const verdict = { status: 'focused', reason: '', evidence: [], box: null };
let ready;
let preparations; // prepare 호출마다 { finish, fail }

globalThis.fakeEngine = {
  isReady: () => ready,
  prepare: () => new Promise((resolve, reject) => {
    preparations.push({ finish() { ready = true; resolve(); }, fail: () => reject(new Error('네트워크 오류')) });
  }),
  analyzePhoto: async () => verdict,
  startLive: async () => {},
  stopLive() {},
};

const click = (id) => byId(id).dispatchEvent(new Event('click'));
const drop = (...files) => fakeWindow.dispatchEvent(Object.assign(new Event('drop'), {
  dataTransfer: { types: ['Files'], files: files.map((file) => (typeof file === 'string' ? { name: file, type: 'image/webp', size: 1 } : file)) },
}));
const goTo = (source) => {
  location.hash = `#${source}`;
  fakeWindow.dispatchEvent(new Event('hashchange'));
};
/** 화면에 그려진 목록: ['이름: 상태'] */
const shownList = () => byId('photo-list').children.map((item) => item.children[0]?.children?.[1])
  .filter(Boolean)
  .map(({ children: [name, meta] }) => `${name.textContent}: ${meta.children[0].textContent}`);

async function until(condition, message) {
  for (let i = 0; i < 100; i += 1) {
    if (condition()) return;
    await new Promise((resolve) => { setTimeout(resolve, 10); });
  }
  assert.fail(`${message}. 목록: ${JSON.stringify(shownList())}`);
}
const untilList = (expected) => until(() => shownList().join() === expected.join(), `기대한 목록: ${expected}`);
const untilPreparing = (count) => until(() => preparations.length === count, `모델 준비 ${count}회를 기다림`);

ready = false;
preparations = [];
await import('../src/app.js');

beforeEach(async () => {
  goTo('camera');
  preparations.forEach(({ fail }) => fail()); // 앞 시험이 중간에 실패해도 영향이 남지 않게 한다
  await until(() => !byId('btn-pick').disabled, '앞 시험의 작업이 끝나기를 기다림');
  goTo('photo');
  click('btn-clear-photos');
  ready = false;
  preparations = [];
});

test('a photo dropped during preparation is listed at once and analysed afterwards', async () => {
  drop('first');
  await untilPreparing(1);
  drop('second');
  await untilList(['second: 분석 전', 'first: 분석 전']);
  preparations[0].finish();
  await untilList(['second: 집중 중', 'first: 집중 중']);
});

for (const [name, stop] of [
  ['cancelled', () => { click('btn-cancel-load'); preparations[0].fail(); }],
  ['failed', () => preparations[0].fail()],
]) {
  test(`photos stay listed when the preparation is ${name}, and it does not restart by itself`, async () => {
    drop('first');
    await untilPreparing(1);
    drop('second');
    await untilList(['second: 분석 전', 'first: 분석 전']);
    stop();
    await until(() => !byId('btn-pick').disabled, '조작부가 다시 켜지기를 기다림');
    await new Promise((resolve) => { setTimeout(resolve, 30); });
    assert.deepEqual(shownList(), ['second: 분석 전', 'first: 분석 전']);
    assert.equal(preparations.length, 1);
  });
}

for (const button of ['btn-start', 'btn-load-model']) {
  test(`a photo dropped while a camera-screen preparation (${button}) is being cancelled is analysed`, async () => {
    goTo('camera');
    click(button);
    await untilPreparing(1);
    goTo('photo');
    drop('first');
    await untilList(['first: 분석 전']);
    preparations[0].fail(); // 취소가 이제 끝난다
    await untilPreparing(2);
    preparations[1].finish();
    await untilList(['first: 집중 중']);
  });
}

test('the notice about a rejected file stays while the model is prepared for the others', async () => {
  drop('first', { name: 'note.pdf', type: 'application/pdf', size: 1 });
  await untilPreparing(1);
  assert.match(byId('app-notice-text').textContent, /note\.pdf/);
  assert.equal(byId('app-notice').classes.has('hidden'), false);
});

test('a photo dropped after leaving and returning during preparation is analysed', async () => {
  drop('first');
  await untilPreparing(1);
  goTo('camera');
  goTo('photo');
  drop('second');
  await untilList(['second: 분석 전', 'first: 분석 전']);
  preparations[0].fail();
  await untilPreparing(2);
  preparations[1].finish();
  await untilList(['second: 집중 중', 'first: 분석 전']);
});

test('the button says "again" only for a photo that was analysed, and the model name comes before a long file name', async () => {
  drop('first');
  await untilPreparing(1);
  assert.equal(byId('btn-reanalyze').textContent, '이 사진 분석');
  preparations[0].finish();
  await untilList(['first: 집중 중']);
  assert.equal(byId('btn-reanalyze').textContent, '이 사진 다시 분석');
  assert.equal(byId('verdict-meta').textContent, '얼굴 감지 · first');
});

test('the photo button on a camera error opens the photo screen and moves the focus there', async () => {
  goTo('camera');
  ready = true;
  click('btn-start'); // 가짜 navigator에는 카메라가 없다
  await until(() => byId('app-notice-action').textContent === '사진으로 분석', '카메라 오류 안내를 기다림');
  click('app-notice-action');
  assert.equal(location.hash, '#photo');
  assert.equal(byId('app').dataset.source, 'photo');
  assert.equal(document.activeElement, byId('btn-pick'));
});

test('the result column cannot grow with a long file name', () => {
  // 실제 배치는 브라우저에서만 잴 수 있으므로, 가로 넘침을 막는 규칙이 지워지지 않는지 확인한다
  const css = readFileSync(new URL('../styles.css', import.meta.url), 'utf8');
  const [, readout] = css.match(/^\.readout \{([^}]*)\}/m);
  assert.match(readout, /grid-template-columns: minmax\(0, 1fr\);/);
});

test('a notice is placed above the sample photos and is brought into view', () => {
  // 예시 사진 아래에 두면 첫 화면 밖에 나타나 실패를 알아차릴 수 없다
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  const order = ['class="stage-controls"', 'id="app-notice"', 'class="samples only-photo"'].map((part) => html.indexOf(part));
  assert.ok(order[0] > 0 && order[0] < order[1] && order[1] < order[2], `순서: ${order}`);

  const before = byId('app-notice').scrolled ?? 0;
  drop({ name: 'note.pdf', type: 'application/pdf', size: 1 });
  return until(() => byId('app-notice').scrolled === before + 1, '안내가 보이는 위치로 화면을 옮기기를 기다림');
});

test('clearing the list moves the focus from the disabled button to the photo button', async () => {
  ready = true;
  drop('first');
  await untilList(['first: 집중 중']);
  await until(() => !byId('btn-pick').disabled, '분석이 끝나기를 기다림');
  byId('btn-clear-photos').focus();
  click('btn-clear-photos');
  assert.equal(document.activeElement, byId('btn-pick'));
});

test('choosing an earlier photo in the list brings the picture and the lamps into view', async () => {
  ready = true;
  drop('first');
  await untilList(['first: 집중 중']);
  await until(() => !byId('btn-pick').disabled, '분석이 끝나기를 기다림');
  const before = byId('video-wrapper').scrolled;
  byId('photo-list').children[0].children[0].onclick();
  assert.equal(byId('video-wrapper').scrolled, before + 1);
});

test('progress appears where the preparation was started', async () => {
  goTo('camera');
  click('btn-load-model');
  await untilPreparing(1);
  assert.equal(byId('board-progress').children.at(-1), byId('prep'));
});
