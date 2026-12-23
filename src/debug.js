/** 콘솔에서 setDebug(true)로 켜는 진단 로그 */
let enabled = false;

export const isDebug = () => enabled;

export function setDebug(value) {
  enabled = Boolean(value);
  console.log(`Debug logging ${enabled ? 'enabled' : 'disabled'}`);
}

export const log = (...args) => { if (enabled) console.log(...args); };
