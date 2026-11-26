'use strict';

(() => {
const MEDIA = Object.freeze({
  urlencoded: 'URL 编码表单', multipart: '多部分表单', json: 'JSON', text: '文本',
  binary: '二进制', other: '其他', unknown: '未知', not_observed: '未观测到',
});
const BODY = Object.freeze({
  empty: '空正文', urlencoded_pairs: '表单键值对', json_object: 'JSON 对象',
  json_array: 'JSON 数组', json_scalar: 'JSON 标量', multipart_parts: '多部分字段',
  opaque: '不透明正文', not_observed: '未观测到', unknown: '未知',
});
const COUNT = Object.freeze({
  '0': '0', '1': '1', '2-3': '2–3', '4-7': '4–7', '8-15': '8–15',
  '16+': '16+', unknown: '未知', not_observed: '未观测到',
});
const LENGTH = Object.freeze({
  '0-255': '0–255 bytes', '256-1023': '256–1,023 bytes',
  '1024-4095': '1,024–4,095 bytes', '4096-16383': '4,096–16,383 bytes',
  '16384+': '16,384 bytes 以上', unknown: '未知', not_observed: '未观测到',
});
const ENCODING = Object.freeze({
  none: '无编码层', url_percent: 'URL 查询编码', form_urlencoded: '表单 URL 编码',
  json_utf8: 'JSON UTF-8', multipart: '多部分编码', mixed: '查询与正文混合编码',
  unknown: '未知', not_observed: '未观测到',
});
const PARAMETER_STATE = Object.freeze({ observed: '已观测', partial: '部分观测', not_observed: '未观测到' });
const ROLE = Object.freeze({
  security_token_hint: '安全令牌', credential_hint: '凭据', account_identifier_hint: '账户标识',
  contact_hint: '联系方式', query_text_hint: '查询文本', filter_choice_hint: '筛选项',
  sort_direction_hint: '排序选项', pagination_hint: '分页参数', record_identifier_hint: '记录标识',
  form_field: '表单字段', json_field: 'JSON 字段', json_value: 'JSON 值',
  query_parameter: '查询参数', unknown: '未知角色',
});

function label(labels, value) {
  return typeof value === 'string' && Object.hasOwn(labels, value) ? labels[value] : '未知';
}

function requestShapeSummary(shape) {
  if (!shape || typeof shape !== 'object' || Array.isArray(shape)) return '未观测';
  const v1 = shape.schema === 'bba-http-request-shape-v1';
  const v2 = shape.schema === 'bba-http-request-shape-v2';
  if (!v1 && !v2) return '未观测（请求形状版本不受支持）';
  if (shape.state === 'invalid') return '请求形状记录无效，未纳入摘要';
  const media = label(MEDIA, shape.media_type_class);
  if (shape.state === 'not_observed') {
    let summary = `正文未观测；媒体类型 ${media}`;
    if (v2) summary += `；编码 ${label(ENCODING, shape.encoding_chain)}；参数投影 ${label(PARAMETER_STATE, shape.parameter_projection_state)}`;
    return summary;
  }
  if (shape.state !== 'observed') return '请求形状记录无效，未纳入摘要';
  let summary = `已观测：类型 ${media}；结构 ${label(BODY, shape.body_shape)}；项数 ${label(COUNT, shape.item_count_bucket)}；正文长度 ${label(LENGTH, shape.body_length_bucket)}`;
  if (!v2) return summary;
  summary += `；编码 ${label(ENCODING, shape.encoding_chain)}；参数投影 ${label(PARAMETER_STATE, shape.parameter_projection_state)}`;
  const roles = [...new Set((Array.isArray(shape.parameters) ? shape.parameters : [])
    .map(item => item && typeof item === 'object' ? item.role : null)
    .filter(value => typeof value === 'string' && Object.hasOwn(ROLE, value)))];
  if (roles.length) {
    const shown = roles.slice(0, 3).map(role => ROLE[role]);
    const more = roles.length > shown.length ? ` 等 ${roles.length} 类` : '';
    summary += `（参数角色：${shown.join('、')}${more}）`;
  }
  if (shape.parameters_truncated === true) summary += '；参数列表已截断';
  return summary;
}

const api = Object.freeze({ requestShapeSummary });
if (typeof module === 'object' && module.exports) module.exports = api;
if (typeof globalThis === 'object') {
  Object.defineProperty(globalThis, 'BBAHttpShapePresentation', {
    value: api, configurable: false, enumerable: false, writable: false,
  });
}
})();
