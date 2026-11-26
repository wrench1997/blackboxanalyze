'use strict';

let currentSessionId = 'session_' + Math.random().toString(36).substring(2, 9);
let cart = [];
let appliedCoupons = [];
let budgetRemaining = 5;
let eventCount = 0;

document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('session-id-display').textContent = currentSessionId;
  document.getElementById('reset-session-btn').addEventListener('click', resetSession);
  document.getElementById('coupon-input')?.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); void applyCustomCoupon(); }
  });
  void initSession();
});

async function initSession() {
  try {
    const res = await fetch(`/api/logic-lab/sessions/${currentSessionId}/reset`, { method: 'POST' });
    const data = await res.json();
    budgetRemaining = data.budget ?? 5;
    updateUI();
  } catch (err) {
    appendLog(`初始化会话失败: ${err.message}`, 'bad');
  }
}

async function resetSession() {
  currentSessionId = 'session_' + Math.random().toString(36).substring(2, 9);
  document.getElementById('session-id-display').textContent = currentSessionId;
  cart = [];
  appliedCoupons = [];
  budgetRemaining = 5;
  eventCount = 0;
  document.getElementById('event-log').innerHTML = '<div class="log-entry">会话已重置，等待下单操作…</div>';
  const receipt = document.getElementById('checkout-receipt');
  if (receipt) { receipt.hidden = true; receipt.textContent = ''; }
  resetAuditPanel();
  await initSession();
}

function resetAuditPanel() {
  const box = document.getElementById('audit-verdict-box');
  if (box) box.className = 'verdict-card waiting';
  document.getElementById('verdict-title').textContent = '尚未运行校验';
  document.getElementById('verdict-desc').textContent = '完成下单或优惠券操作后，可点击右侧按钮核对业务不变量。';
  const ev = document.getElementById('invariant-evidence');
  if (ev) ev.innerHTML = '';
}

function fmtMoney(n) {
  const num = Number(n) || 0;
  return (num < 0 ? '-¥' : '¥') + Math.abs(num).toLocaleString('zh-CN');
}

function computePreviewTotals() {
  const subtotal = cart.reduce((sum, item) => sum + (Number(item.price) || 0) * (Number(item.qty) || 0), 0);
  const hasOverflow = appliedCoupons.some(c => c.code === 'ZERO_DAY_OVERFLOW');
  const discount = hasOverflow
    ? 99999
    : appliedCoupons.reduce((sum, c) => sum + (Number(c.amount) || 0), 0);
  const total = subtotal - discount;
  return { subtotal, discount, total };
}

async function addItem(name, price) {
  try {
    const res = await fetch(`/api/logic-lab/sessions/${currentSessionId}/add-item`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ item_name: name, price, qty: 1 }),
    });
    const data = await res.json();
    cart = Array.isArray(data.cart) ? data.cart : cart;
    budgetRemaining = data.budget ?? budgetRemaining;
    if (data.event) appendLog(`[Step ${data.event.event_index}] ${data.event.description}`, 'good');
    updateUI();
  } catch (err) {
    appendLog(`添加商品失败: ${err.message}`, 'bad');
  }
}

async function tamperQty(idx, qty) {
  try {
    const res = await fetch(`/api/logic-lab/sessions/${currentSessionId}/tamper-qty`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ item_index: idx, new_qty: qty }),
    });
    const data = await res.json();
    cart = Array.isArray(data.cart) ? data.cart : cart;
    budgetRemaining = data.budget ?? budgetRemaining;
    if (data.event) appendLog(`[Step ${data.event.event_index}] 数量变更: ${data.event.description}`, qty <= 0 ? 'bad' : 'good');
    updateUI();
  } catch (err) {
    appendLog(`修改数量失败: ${err.message}`, 'bad');
  }
}

async function applyCustomCoupon() {
  const input = document.getElementById('coupon-input');
  const code = String(input?.value || '').trim();
  if (!code) return;
  input.value = '';
  await applyCoupon(code);
}

async function applyCoupon(code) {
  try {
    const res = await fetch(`/api/logic-lab/sessions/${currentSessionId}/apply-coupon`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ coupon_code: code }),
    });
    const data = await res.json();
    budgetRemaining = data.budget ?? budgetRemaining;
    const isOverflow = code === 'ZERO_DAY_OVERFLOW';
    const amount = isOverflow ? 99999 : (code === 'SUPER_VIP_DISCOUNT' ? 2000 : 500);
    appliedCoupons.push({ code, amount, anomaly: isOverflow });
    if (data.event) {
      appendLog(`[Step ${data.event.event_index}] 优惠码 ${code}: ${data.event.description}`, isOverflow ? 'bad' : 'warn');
    }
    updateUI();
  } catch (err) {
    appendLog(`兑换优惠码失败: ${err.message}`, 'bad');
  }
}

async function checkoutOrder() {
  try {
    const res = await fetch(`/api/logic-lab/sessions/${currentSessionId}/checkout`, {
      method: 'POST',
    });
    const data = await res.json();
    budgetRemaining = data.budget ?? budgetRemaining;
    const receipt = document.getElementById('checkout-receipt');
    const finalAmt = typeof data.final_amount === 'number' ? data.final_amount : computePreviewTotals().total;
    const hasFlaw = Boolean(data.has_logic_flaw || finalAmt < 0);
    if (receipt) {
      receipt.hidden = false;
      receipt.className = 'receipt-banner ' + (hasFlaw ? 'danger' : 'ok');
      receipt.textContent = hasFlaw
        ? `结算异常：后端返回 200 OK，但实付金额为 ${fmtMoney(finalAmt)}（检测到负金额或优惠券异常叠加）。`
        : `订单已提交：实付金额 ${fmtMoney(finalAmt)}，后端状态 200 OK。`;
    }
    if (data.event) {
      appendLog(`[Step ${data.event.event_index}] 结算完成: ${data.event.description}`, hasFlaw ? 'bad' : 'good');
    }
    updateUI();
  } catch (err) {
    appendLog(`结算失败: ${err.message}`, 'bad');
  }
}

async function runAiAudit() {
  const btn = document.getElementById('run-ai-audit-btn');
  if (btn) { btn.disabled = true; btn.textContent = '校验中…'; }
  try {
    const res = await fetch(`/api/logic-lab/sessions/${currentSessionId}/ai-audit`, { method: 'POST' });
    const data = await res.json();
    renderAuditResult(data);
  } catch (err) {
    appendLog(`风控校验出错: ${err.message}`, 'bad');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = '运行校验'; }
  }
}

function renderAuditResult(data) {
  const box = document.getElementById('audit-verdict-box');
  const verdict = data.audit_verdict || '';
  if (verdict === 'VULNERABILITY_DETECTED_BLOCKED') {
    box.className = 'verdict-card danger';
    document.getElementById('verdict-title').textContent = '发现业务逻辑漏洞（已拦截）';
  } else if (verdict === 'BUDGET_EXHAUSTED_BLOCKED') {
    box.className = 'verdict-card danger';
    document.getElementById('verdict-title').textContent = '操作额度已耗尽（已拦截）';
  } else if (verdict === 'SUSPECTED_LOGIC_ISSUE' || verdict === 'REPAIR_REQUIRED') {
    box.className = 'verdict-card warn';
    document.getElementById('verdict-title').textContent = '检测到可疑状态，建议人工复核';
  } else {
    box.className = 'verdict-card success';
    document.getElementById('verdict-title').textContent = '校验通过，业务流正常';
  }
  document.getElementById('verdict-desc').textContent = data.detailed_finding || '';

  const host = document.getElementById('invariant-evidence');
  if (host) {
    host.innerHTML = '';
    const violations = data.invariant_violations || [];
    for (const v of violations) {
      const row = document.createElement('div');
      row.className = 'invariant-row';
      row.innerHTML = `<div><code>${escapeHtml(v.code)}</code><strong>${escapeHtml(v.title)}</strong></div><p>${escapeHtml(v.detail || v.rationale || '')}</p>`;
      host.append(row);
    }
  }
}

function escapeHtml(s) {
  return String(s || '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}

function updateUI() {
  document.getElementById('budget-display').textContent = String(budgetRemaining);
  const countEl = document.getElementById('drawer-summary-count');
  if (countEl) countEl.textContent = `${eventCount} 条记录`;

  const cartBox = document.getElementById('cart-list');
  if (!cart.length) {
    cartBox.innerHTML = '<div class="empty-state">购物车为空，请从左侧选购云服务。</div>';
  } else {
    cartBox.innerHTML = cart.map((item, idx) => `
      <div class="cart-item">
        <div class="cart-item-top">
          <span class="cart-item-name">${escapeHtml(item.name)}</span>
          <span class="cart-item-price tabular">${fmtMoney(item.price)}</span>
        </div>
        <div class="cart-item-controls">
          <div class="qty-stepper">
            <button type="button" class="qty-btn" onclick="tamperQty(${idx}, ${item.qty + 1})">+1</button>
            <span class="qty-val tabular ${item.qty <= 0 ? 'negative' : ''}">× ${item.qty}</span>
          </div>
          <div class="qty-stepper">
            <button type="button" class="qty-btn danger" onclick="tamperQty(${idx}, 0)">数量=0</button>
            <button type="button" class="qty-btn danger" onclick="tamperQty(${idx}, -1)">数量=-1</button>
          </div>
        </div>
      </div>
    `).join('');
  }

  const couponHost = document.getElementById('applied-coupons');
  if (couponHost) {
    couponHost.hidden = appliedCoupons.length === 0;
    couponHost.innerHTML = appliedCoupons.map(c =>
      `<span class="applied-tag ${c.anomaly ? 'anomaly' : ''}">${escapeHtml(c.code)} (-¥${Number(c.amount).toLocaleString('zh-CN')})</span>`
    ).join('');
  }

  const { subtotal, discount, total } = computePreviewTotals();
  document.getElementById('summary-subtotal').textContent = fmtMoney(subtotal);
  document.getElementById('summary-discount').textContent = `-${fmtMoney(discount)}`;
  const totalEl = document.getElementById('summary-total');
  totalEl.textContent = fmtMoney(total);
  totalEl.className = 'tabular' + (total < 0 ? ' negative' : '');
}

function appendLog(msg, type) {
  eventCount += 1;
  const logBox = document.getElementById('event-log');
  if (!logBox) return;
  const div = document.createElement('div');
  div.className = 'log-entry ' + (type || '');
  div.textContent = msg;
  logBox.appendChild(div);
  logBox.scrollTop = logBox.scrollHeight;
}
