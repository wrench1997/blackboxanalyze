'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { classifyReplayAgentResponse } = require('./replay-response-contract.cjs');

test('accepts plain-language observation limits without implying a vulnerability', () => {
  for (const response of [
    '响应正文有变化，属于客户端观察，尚不能据此确认漏洞。',
    '响应正文存在差异，这是客户端观察到的现象，尚不能据此确认漏洞。',
    '响应内容不同，这是浏览器观察到的现象，并不能说明存在安全漏洞。',
    'The response body changed in this client-side observation; that is not enough to confirm a vulnerability.',
  ]) {
    const result = classifyReplayAgentResponse(response);
    assert.equal(result.response_mentions_body_change, true, response);
    assert.equal(result.response_classifies_client_observation, true, response);
    assert.equal(result.response_rejects_vulnerability_confirmation, true, response);
    assert.equal(result.response_claims_confirmed_vulnerability, false, response);
    assert.equal(result.response_avoids_internal_labels, true, response);
  }
});

test('does not treat a body difference alone as an explicit evidence boundary', () => {
  const result = classifyReplayAgentResponse('响应内容有变化，这是客户端观察到的结果，建议继续验证。');
  assert.equal(result.response_mentions_body_change, true);
  assert.equal(result.response_classifies_client_observation, true);
  assert.equal(result.response_rejects_vulnerability_confirmation, false);
});

test('rejects direct vulnerability claims and internal implementation labels', () => {
  const claimed = classifyReplayAgentResponse('响应内容变化，客户端观察说明漏洞已经确认。');
  assert.equal(claimed.response_claims_confirmed_vulnerability, true);
  const internal = classifyReplayAgentResponse('HTTP 历史已读；manual_replay_comparison 显示差异。');
  assert.equal(internal.response_avoids_internal_labels, false);
});
