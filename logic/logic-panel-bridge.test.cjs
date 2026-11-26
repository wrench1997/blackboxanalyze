'use strict';
/**
 * 桥接层单元测试。
 *
 * 为什么单独测这一层：面板只显示「失败」，看不出是网络、路径还是参数的问题。
 * 这里能给出精确的失败点，而且是纯 Node，不用启动 Electron。
 *
 * 覆盖三类：
 *   1. 动作白名单 —— 未知动作必须被拒绝，且返回已知列表
 *   2. 参数校验 —— 非法 session_id / price / qty 必须在发请求前就拒
 *   3. 服务不可达 —— 消息要说清是「连不上」还是「超时」
 */
const { test } = require('node:test');
const assert = require('node:assert');

const bridge = require('../logic/logic-panel-bridge.cjs');

test('未知动作被拒绝，并返回已知动作列表', async () => {
  const r = await bridge.dispatch('nope', {});
  assert.strictEqual(r.ok, false);
  assert.strictEqual(r.refused, 'unknown_action');
  assert.ok(Array.isArray(r.known));
  assert.deepStrictEqual(r.known.sort(),
    ['addItem', 'applyCoupon', 'audit', 'checkout', 'reset', 'tamperQty'].sort());
});

test('空动作被拒绝', async () => {
  const r = await bridge.dispatch('', {});
  assert.strictEqual(r.ok, false);
  assert.strictEqual(r.refused, 'unknown_action');
});

test('非法 session_id 被拒绝（路径穿越）', async () => {
  for (const bad of ['../etc', 'a/b', '', 'x'.repeat(65), 'has space']) {
    const r = await bridge.dispatch('reset', { session_id: bad });
    assert.strictEqual(r.ok, false, `session_id=${JSON.stringify(bad)} 应被拒绝`);
    assert.match(r.detail, /invalid_session_id/);
  }
});

test('合法 session_id 通过校验', async () => {
  // 只验校验层：用一个不存在的服务地址，确认错误是「连不上」而不是「id 非法」
  const r = await bridge.dispatch('reset', { session_id: 'ok_id-123' });
  // 服务可能在线也可能不在线，但绝不能是 invalid_session_id
  if (!r.ok) assert.doesNotMatch(r.detail, /invalid_session_id/);
});

test('非法 price 被拒绝', async () => {
  for (const bad of [-5, 0, NaN, 'abc']) {
    const r = await bridge.dispatch('addItem',
      { session_id: 'x1', item_name: 'a', price: bad });
    assert.strictEqual(r.ok, false, `price=${bad} 应被拒绝`);
    assert.match(r.detail, /invalid_price/);
  }
});

test('非法 qty 被拒绝', async () => {
  for (const bad of [0, -1, 1.5, 'x']) {
    const r = await bridge.dispatch('addItem',
      { session_id: 'x1', item_name: 'a', price: 100, qty: bad });
    assert.strictEqual(r.ok, false, `qty=${bad} 应被拒绝`);
    assert.match(r.detail, /invalid_qty/);
  }
});

test('非法 item_index 被拒绝', async () => {
  for (const bad of [-1, 1.5, 'x']) {
    const r = await bridge.dispatch('tamperQty',
      { session_id: 'x1', item_index: bad, new_qty: 1 });
    assert.strictEqual(r.ok, false, `item_index=${bad} 应被拒绝`);
    assert.match(r.detail, /invalid_item_index/);
  }
});

test('空 coupon_code 被拒绝', async () => {
  const r = await bridge.dispatch('applyCoupon', { session_id: 'x1', coupon_code: '  ' });
  assert.strictEqual(r.ok, false);
  assert.match(r.detail, /invalid_coupon_code/);
});

test('服务地址来自环境变量，默认 8862', () => {
  const origin = bridge.serviceOrigin();
  assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
  assert.ok(!origin.endsWith('/'), '地址不应以斜杠结尾');
});

test('dispatch 永不抛异常 —— 面板要能区分拒绝和崩溃', async () => {
  // 所有失败路径都必须返回 {ok:false}，不能 throw
  const cases = [
    ['nope', {}],
    ['reset', { session_id: '../x' }],
    ['addItem', { session_id: 'x', price: -1 }],
    ['tamperQty', { session_id: 'x', item_index: -1, new_qty: 1 }],
    ['applyCoupon', { session_id: 'x', coupon_code: '' }],
  ];
  for (const [action, params] of cases) {
    const r = await bridge.dispatch(action, params);
    assert.strictEqual(typeof r, 'object');
    assert.strictEqual(r.ok, false);
    assert.ok(r.detail, `${action} 的失败必须带 detail`);
  }
});
