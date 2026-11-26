'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { requestShapeSummary } = require('./http-shape-presentation.js');

test('keeps v1 HTTP request summaries readable', () => {
  assert.equal(requestShapeSummary({
    schema: 'bba-http-request-shape-v1', state: 'observed', media_type_class: 'urlencoded',
    body_shape: 'urlencoded_pairs', item_count_bucket: '2-3', body_length_bucket: '0-255',
  }), '已观测：类型 URL 编码表单；结构 表单键值对；项数 2–3；正文长度 0–255 bytes');
});

test('explains v2 encoding and abstract parameter roles without showing raw keys or values', () => {
  const summary = requestShapeSummary({
    schema: 'bba-http-request-shape-v2', state: 'observed', media_type_class: 'urlencoded',
    body_shape: 'urlencoded_pairs', item_count_bucket: '2-3', body_length_bucket: '0-255',
    encoding_chain: 'form_urlencoded', charset_class: 'utf8',
    parameter_projection_state: 'observed', parameters_truncated: false,
    parameters: [
      { role: 'contact_hint' }, { role: 'record_identifier_hint' },
      { role: 'record_identifier_hint' }, { role: 'private-user-key' },
    ],
  });
  assert.equal(summary,
    '已观测：类型 URL 编码表单；结构 表单键值对；项数 2–3；正文长度 0–255 bytes；编码 表单 URL 编码；参数投影 已观测（参数角色：联系方式、记录标识）');
  assert.doesNotMatch(summary, /email|private-user-key|alice|42/);
});

test('reports incomplete and invalid request shapes without inventing an empty body', () => {
  assert.equal(requestShapeSummary({
    schema: 'bba-http-request-shape-v2', state: 'not_observed', media_type_class: 'json',
    body_shape: 'not_observed', encoding_chain: 'unknown', parameter_projection_state: 'partial',
  }), '正文未观测；媒体类型 JSON；编码 未知；参数投影 部分观测');
  assert.equal(requestShapeSummary({
    schema: 'bba-http-request-shape-v2', state: 'invalid',
  }), '请求形状记录无效，未纳入摘要');
  assert.equal(requestShapeSummary({ schema: 'unknown-v99', state: 'observed' }), '未观测（请求形状版本不受支持）');
});
