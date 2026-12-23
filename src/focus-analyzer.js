/**
 * 판정 상태와, 비전 언어 모델의 답을 판정으로 바꾸는 규칙
 */

export const FocusStatus = {
  FOCUSED: 'focused',
  DISTRACTED: 'distracted',
  ABSENT: 'absent',
  UNKNOWN: 'unknown',
};

export const STATUS_LABELS = {
  [FocusStatus.FOCUSED]: '집중 중',
  [FocusStatus.DISTRACTED]: '주의 산만',
  [FocusStatus.ABSENT]: '자리 비움',
  [FocusStatus.UNKNOWN]: '판정 불가',
};

/**
 * 모델에게 차례로 묻는 질문. 세 상태 중 하나를 고르게 하면 모델이 빈 의자나 옆모습에도 "focused"라고 답하므로
 * 예 / 아니요로 답할 수 있는 질문으로 나눈다 (docs/adr/0004).
 */
export const QUESTIONS = {
  person: 'Is there a person in this image? Answer yes or no.',
  ahead: 'Is the person looking straight ahead? Answer yes or no.',
  eyesOpen: "Are the person's eyes open? Answer yes or no.",
};

/** "Yes.", "**No**, the person ..." → true / false. 예나 아니요로 시작하지 않으면 null */
export function parseYesNo(answer) {
  const word = String(answer ?? '').toLowerCase().match(/^[^a-z]*(yes|no)\b/)?.[1];
  return word ? word === 'yes' : null;
}

// 순서대로 묻고, "아니요"가 나오면 그 자리에서 판정한다
const STEPS = [
  { question: QUESTIONS.person, label: '사람이 있나요?', ifNo: [FocusStatus.ABSENT, '사람이 없다고 모델이 답했습니다.'] },
  { question: QUESTIONS.ahead, label: '정면을 보고 있나요?', ifNo: [FocusStatus.DISTRACTED, '정면을 보고 있지 않다고 모델이 답했습니다.'] },
  { question: QUESTIONS.eyesOpen, label: '눈을 뜨고 있나요?', ifNo: [FocusStatus.DISTRACTED, '눈을 뜨고 있지 않다고 모델이 답했습니다.'] },
];

/**
 * @param {(question: string) => Promise<string>} ask - 같은 이미지에 대해 질문하고 답을 받는다
 */
export async function judgeByQuestions(ask) {
  const evidence = [];
  const verdict = ([status, reason]) => ({ status, reason, evidence, box: null });

  for (const { question, label, ifNo } of STEPS) {
    const answer = String((await ask(question)) ?? '').trim();
    const isYes = parseYesNo(answer);
    if (isYes === null) {
      evidence.push({ label, text: answer.slice(0, 60) || '답 없음' });
      return verdict([FocusStatus.UNKNOWN, '모델이 예나 아니요로 답하지 않았습니다.']);
    }
    evidence.push({ label, text: isYes ? '예' : '아니요' });
    if (!isYes) return verdict(ifNo);
  }
  return verdict([FocusStatus.FOCUSED, '사람이 눈을 뜨고 정면을 보고 있다고 모델이 답했습니다.']);
}
