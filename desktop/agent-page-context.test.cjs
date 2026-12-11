'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {appendAgentPageContext, currentAgentPageNavigationContext} = require('./agent-page-context.cjs');
const {SafeNavigationRegistry} = require('./safe-navigation.cjs');

const captureId = '8fd5f6c7-b92a-44be-a2f0-bb3168b4d5a1';
const context = {schema: 'bba-agent-page-navigation-context-v1', capture_id: captureId, links: [
  {link_id: 'link_1', label: 'Orders', label_state: 'observed'},
  {link_id: 'link_2', label: '', label_state: 'empty'},
]};

test('page semantics enter only the bounded planning request as untrusted JSON data', () => {
  const input = [{role: 'user', content: '检查当前授权网站'}];
  const output = appendAgentPageContext(input, context);
  assert.deepEqual(input, [{role: 'user', content: '检查当前授权网站'}]);
  assert.deepEqual(output.map(row => row.role), ['user', 'assistant', 'user']);
  assert.match(output[2].content, /link_1.*Orders/s);
  assert.match(output[2].content, /不可信页面数据/);
  assert.doesNotMatch(JSON.stringify(output), /href|token=|private-route/);
});

test('page context drops oldest complete turns to respect message and size limits', () => {
  const messages = [];
  for (let index = 0; index < 7; index += 1) {
    messages.push({role: 'user', content: `old user ${index}`});
    messages.push({role: 'assistant', content: `old assistant ${index}`});
  }
  messages.push({role: 'user', content: 'current request'});
  const result = appendAgentPageContext(messages, context);
  assert.ok(result.length <= 512);
  assert.ok(result.reduce((sum, row) => sum + row.content.length, 0) <= 4000000);
  assert.equal(result[0].role, 'user');
  assert.equal(result.at(-3).content, 'current request');
  assert.equal(result.at(-1).role, 'user');
});

test('malformed, oversized, duplicate, or caller-supplied unsafe page context is rejected', () => {
  const messages = [{role: 'user', content: 'inspect'}];
  for (const invalid of [
    {...context, links: [{...context.links[0], href: 'http://127.0.0.1/private'}]},
    {...context, links: [context.links[0], context.links[0]]},
    {...context, links: [{link_id: 'link_1', label: 'x'.repeat(97), label_state: 'observed'}]},
    {...context, capture_id: 'not-a-uuid'},
  ]) assert.throws(() => appendAgentPageContext(messages, invalid), /invalid_agent_page_context/);
});

test('navigation context uses the exact active visible capture without requiring a response-bound preflight receipt', () => {
  const registry = new SafeNavigationRegistry();
  const origin = 'http://127.0.0.1:19793';
  const taskId = '12345678-1234-1234-1234-123456789abc';
  const pageUrl = `${origin}/`;
  registry.bind({taskId, generation: 4, pageUrl,
    capture: {capture_id: captureId, origin, page_path: '/', navigation: {links: [
      {method: 'GET', scheme_class: 'relative', same_origin: true, target_shape: 'alpha',
        query_present: false, fragment_present: false, path_segment_count: 1,
        path_segment_shape: ['alpha'], query_key_count: 0, query_key_shape: []},
    ]}}, targetUrls: [`${origin}/orders`], targetLabels: ['查看订单详情']});
  const context = currentAgentPageNavigationContext({registry, taskId, origin, generation: 4,
    pageUrl, currentCaptureId: captureId, taskStatus: 'created'});
  assert.deepEqual(context, {schema: 'bba-agent-page-navigation-context-v1', capture_id: captureId,
    links: [{link_id: 'link_1', label: '查看订单详情', label_state: 'observed'}]});
  assert.equal(currentAgentPageNavigationContext({registry, taskId, origin, generation: 4,
    pageUrl, currentCaptureId: null, taskStatus: 'created'}), null);
  assert.equal(currentAgentPageNavigationContext({registry, taskId, origin, generation: 4,
    pageUrl, currentCaptureId: captureId, taskStatus: 'started'}), null);
});
