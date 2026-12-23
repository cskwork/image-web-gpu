/**
 * 오류를 사용자가 다음에 할 일을 알 수 있는 문장으로 바꾼다.
 */

const CAMERA_DENIED = '카메라 권한이 거부되었습니다. 주소창의 카메라 아이콘에서 권한을 허용하거나 사진으로 분석해 보세요.';
const CAMERA_MISSING = '연결된 카메라를 찾을 수 없습니다. 카메라를 연결하거나 사진으로 분석해 보세요.';
const CAMERA_BUSY = '다른 앱이 카메라를 사용하고 있습니다. 화상회의 앱을 종료한 뒤 다시 시작하세요.';

const CAMERA_MESSAGES = {
  NotAllowedError: CAMERA_DENIED,
  SecurityError: CAMERA_DENIED,
  NotFoundError: CAMERA_MISSING,
  OverconstrainedError: CAMERA_MISSING,
  NotReadableError: CAMERA_BUSY,
  AbortError: CAMERA_BUSY,
};

export function cameraErrorMessage(err, { supported = true } = {}) {
  if (!supported) {
    return '이 브라우저에서는 카메라를 쓸 수 없습니다. HTTPS 주소인지 확인하거나 사진으로 분석해 보세요.';
  }
  return CAMERA_MESSAGES[err?.name] ?? '카메라를 켜지 못했습니다. 연결 상태를 확인하거나 사진으로 분석해 보세요.';
}

export function modelErrorMessage(err, { online = true, isVision = false } = {}) {
  if (!online) return '인터넷에 연결되어 있지 않아 모델을 받지 못했습니다. 연결한 뒤 다시 시도하세요.';
  if (/failed to fetch|networkerror|load failed|fetch failed|network error/i.test(String(err?.message ?? err))) {
    return '모델 파일을 내려받지 못했습니다. 네트워크나 광고 차단 프로그램을 확인한 뒤 다시 시도하세요.';
  }
  return isVision
    ? '모델을 실행할 준비를 마치지 못했습니다. 메모리가 부족할 수 있으니 다른 탭을 닫거나 얼굴 감지로 바꿔 보세요.'
    : '얼굴 감지를 실행할 준비를 마치지 못했습니다. 페이지를 새로고침한 뒤 다시 시도하세요.';
}

export function analysisErrorMessage(err) {
  // 'Session already started'는 응답하지 않은 추론이 런타임을 계속 잡고 있을 때 나온다
  if (err?.name === 'TimeoutError' || /session already started/i.test(String(err?.message ?? err))) {
    return '모델이 응답하지 않습니다. 페이지를 새로고침하거나 얼굴 감지로 바꿔 보세요.';
  }
  return '분석하지 못했습니다. 다시 시도하거나 다른 모델을 골라 보세요.';
}
