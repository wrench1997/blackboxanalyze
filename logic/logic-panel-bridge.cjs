'use strict';
/**
 * 逻辑漏洞面板的桥接层。
 *
 * 为什么需要这一层
 * ----------------
 * `app/logic_flaw_lab.py` 有 7 个 API 端点，`web/logic_lab/` 有完整网页，
 * 但桌面 UI 的 8 个 tab 里一个都没有 —— 逻辑检测在桌面端不可达。
 *
 * 这个文件是面板到服务的那一段：面板只发 `{action, params}`，
 * 这里负责拼 URL、转发、把服务端的错误翻成面板能显示的形状。
 *
 * 为什么不让面板直接调 audit-call
 * -------------------------------
 * 那需要把 7 个 /api/logic-lab/* 路径全加进 main.cjs 的白名单。
 * 白名单是安全边界，加 7 条等于放大攻击面。这里只暴露 5 个语义动作，
 * 面板拿不到任意路径的能力。
 *
 * 会话 id
 * -------
 * 服务端按 session_id 存状态（购物车、券、事件流）。面板每次「重置」
 * 生成新 id，这样两个面板不会互相污染。
 */

/** 服务端地址。和 audit-call 用同一个来源，避免两处配置漂移。 */
function serviceOrigin() {
  return String(process.env.BBA_TASK_API_ORIGIN
    || process.env.BBA_AUDIT_API
    || 'http://127.0.0.1:8862').replace(/\/+$/, '');
}

/** 会话 id 只允许安全字符 —— 它会被拼进 URL。 */
function safeSessionId(value) {
  const id = String(value || '').trim();
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) throw new Error('invalid_session_id');
  return id;
}

let customTransport = null;

function setTransport(fn) {
  customTransport = typeof fn === 'function' ? fn : null;
}

/**
 * 一次 POST。返回解析后的 JSON。
 *
 * 服务端 4xx 会把 detail 放在 body 里，这里把它提出来当作错误消息 ——
 * 面板显示「HTTP 400」对用户没有意义，显示「数量必须为正」才有。
 */
async function post(path, body) {
  if (customTransport) return await customTransport(path, body, 120000);
  const url = serviceOrigin() + path;
  let response;
  try {
    response = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body === undefined ? {} : body),
      signal: AbortSignal.timeout(120000),
    });
  } catch (error) {
    const timedOut = error && error.name === 'TimeoutError';
    throw new Error(timedOut
      ? 'logic_service_timeout: 审计服务 120 秒未响应（首次调用要加载模型）'
      : 'logic_service_offline: 连不上审计服务 ' + serviceOrigin());
  }
  const text = await response.text();
  let parsed = null;
  try { parsed = text ? JSON.parse(text) : null; } catch { parsed = { raw: text.slice(0, 400) }; }
  if (!response.ok) {
    const detail = (parsed && (parsed.detail || parsed.error)) || text.slice(0, 200);
    throw new Error(`logic_service_${response.status}: ${String(detail).slice(0, 300)}`);
  }
  return parsed;
}

/**
 * 面板能发的动作。
 *
 * 每个动作只接受它需要的字段，多余的丢掉 —— 面板传什么都不能改变
 * 服务端看到的形状。
 */
const ACTIONS = {
  /** 重置会话：清空购物车、券、事件流。 */
  async reset(params) {
    const id = safeSessionId(params.session_id);
    return post(`/api/logic-lab/sessions/${id}/reset`);
  },

  /** 加商品。 */
  async addItem(params) {
    const id = safeSessionId(params.session_id);
    const price = Number(params.price);
    const qty = Number(params.qty === undefined ? 1 : params.qty);
    if (!Number.isFinite(price) || price <= 0) throw new Error('invalid_price');
    if (!Number.isInteger(qty) || qty <= 0) throw new Error('invalid_qty');
    return post(`/api/logic-lab/sessions/${id}/add-item`, {
      item_name: String(params.item_name || '商品').slice(0, 60),
      price: Math.trunc(price),
      qty,
    });
  },

  /** 篡改数量 —— 这是漏洞触发点之一。 */
  async tamperQty(params) {
    const id = safeSessionId(params.session_id);
    const index = Number(params.item_index);
    const qty = Number(params.new_qty);
    if (!Number.isInteger(index) || index < 0) throw new Error('invalid_item_index');
    if (!Number.isInteger(qty)) throw new Error('invalid_qty');
    return post(`/api/logic-lab/sessions/${id}/tamper-qty`, {
      item_index: index, new_qty: qty,
    });
  },

  /** 应用优惠券 —— 另一个漏洞触发点。 */
  async applyCoupon(params) {
    const id = safeSessionId(params.session_id);
    const code = String(params.coupon_code || '').trim().slice(0, 60);
    if (!code) throw new Error('invalid_coupon_code');
    return post(`/api/logic-lab/sessions/${id}/apply-coupon`, { coupon_code: code });
  },

  /** 结算。 */
  async checkout(params) {
    const id = safeSessionId(params.session_id);
    return post(`/api/logic-lab/sessions/${id}/checkout`);
  },

  /**
   * 跑 AI 审计 —— 面板的终点。
   *
   * 首次调用要加载 170MB 模型，可能几十秒到几分钟。超时设 120 秒，
   * 超时消息明确说「首次要加载模型」，否则用户以为是卡死。
   */
  async audit(params) {
    const id = safeSessionId(params.session_id);
    return post(`/api/logic-lab/sessions/${id}/ai-audit`);
  },
};

/**
 * 分发。返回 `{ok:true, ...}` 或 `{ok:false, refused, detail}`。
 *
 * 为什么不直接 throw：面板要区分「门禁拒绝」和「程序坏了」。
 * 前者是正常结果（显示原因），后者是 bug（显示堆栈）。
 */
async function dispatch(action, params) {
  const name = String(action || '');
  const handler = ACTIONS[name];
  if (!handler) {
    return { ok: false, refused: 'unknown_action',
             detail: `不认识的逻辑动作：${name}`, known: Object.keys(ACTIONS) };
  }
  try {
    const result = await handler(params || {});
    return { ok: true, action: name, result };
  } catch (error) {
    return { ok: false, refused: 'logic_request_failed',
             detail: String(error && error.message || error).slice(0, 400) };
  }
}

module.exports = { dispatch, ACTIONS, serviceOrigin, setTransport };
