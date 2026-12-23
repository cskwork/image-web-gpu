export const $ = (id) => document.getElementById(id);

/** 요소를 만들고 자식을 붙인다. 문자열은 텍스트 노드가 되므로 파일 이름 같은 입력도 안전하다 */
export function el(tag, props = {}, ...children) {
  const { dataset, ...rest } = props;
  const node = Object.assign(document.createElement(tag), rest);
  Object.assign(node.dataset, dataset);
  node.append(...children);
  return node;
}
