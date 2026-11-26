'use strict';
/**
 * 逻辑漏洞面板。
 *
 * 后端 `app/logic_flaw_lab.py` 有 7 个端点、`web/logic_lab/` 有完整网页，
 * 但桌面 UI 一直没有入口。这个文件把那条链接到面板上。
 *
 * 面板只做四件事：加商品、篡改数量、应用券、结算+审计。
 * 它不做判定 —— 判定在服务端（不变量 + 模型），面板只负责显示。
 *
 * 结论分两层显示
 * --------------
 * 「模型说的」和「不变量说的」分开列。上一轮修的就是「模型漏判但不变量抓到」，
 * 用户需要看出是哪一层抓到的，否则会以为模型变强了。
 */
(function () {
  const panel = document.getElementById('logic-panel');
  if (!panel) return;

  const els = {
    meta: document.getElementById('logic-meta'),
    reset: document.getElementById('logic-reset'),
    item: document.getElementById('logic-item'),
    add: document.getElementById('logic-add'),
    qty: document.getElementById('logic-qty'),
    tamper: document.getElementById('logic-tamper'),
    coupon: document.getElementById('logic-coupon'),
    apply: document.getElementById('logic-apply'),
    checkout: document.getElementById('logic-checkout'),
    audit: document.getElementById('logic-audit'),
    auditHint: document.getElementById('logic-audit-hint'),
    status: document.getElementById('logic-status'),
    result: document.getElementById('logic-result'),
  };

  /** 会话 id：只允许安全字符，服务端会把它拼进 URL。 */
  let sessionId = null;
  let busy = false;
  /** 本地记购物车，只为了显示 —— 判定不依赖它。 */
  let cart = [];
  let coupons = [];

  function newSessionId() {
    const rand = Math.random().toString(36).slice(2, 10);
    return 'ui_' + Date.now().toString(36) + '_' + rand;
  }

  function setStatus(text, tone) {
    if (!els.status) return;
    els.status.textContent = text;
    els.status.dataset.tone = tone || 'idle';
  }

  function setMeta(text) {
    if (els.meta) els.meta.textContent = text;
  }

  function request(method, params) {
    return window.__TAURI__.core.invoke('dsh_request', {
      method: 'logic-request',
      params: { method, params: params || {} },
    });
  }

  /**
   * 统一调用：发请求，处理 {ok:false} 和异常。
   *
   * 桥接层对「门禁拒绝」返回 {ok:false, refused}，对「程序坏了」抛异常。
   * 两种情况都要显示，但文案不同 —— 前者是正常结果，后者要报 bug。
   */
  async function call(method, params, label) {
    if (busy) return null;
    busy = true;
    setStatus(label + '…', 'busy');
    try {
      const response = await request(method, params);
      if (!response || response.ok !== true) {
        const detail = (response && response.detail) || '未知原因';
        setStatus(label + '失败：' + String(detail).slice(0, 160), 'refused');
        return null;
      }
      return response.result;
    } catch (error) {
      setStatus(label + '失败：' + String(error && error.message || error).slice(0, 160), 'refused');
      return null;
    } finally {
      busy = false;
    }
  }

  function renderCart() {
    if (!els.meta) return;
    const parts = [];
    if (cart.length) {
      parts.push('购物车 ' + cart.map(c => `${c.name}×${c.qty}`).join('、'));
    } else {
      parts.push('购物车空');
    }
    if (coupons.length) parts.push('券 ' + coupons.join('、'));
    setMeta(parts.join(' · '));
  }

  // ---------- 四个操作 ----------

  async function doReset() {
    sessionId = newSessionId();
    cart = [];
    coupons = [];
    const result = await call('reset', { session_id: sessionId }, '重置');
    if (result === null) return;
    renderCart();
    if (els.result) els.result.textContent = '';
    setStatus('会话已重置', 'ok');
  }

  async function doAdd() {
    if (!sessionId) await doReset();
    if (!sessionId) return;
    const price = Number(els.item.value);
    const name = (els.item.options[els.item.selectedIndex] || {}).text || '商品';
    const result = await call('addItem',
      { session_id: sessionId, item_name: name, price, qty: 1 }, '加入商品');
    if (result === null) return;
    cart.push({ name, price, qty: 1 });
    renderCart();
    setStatus(`已加入 ${name}`, 'ok');
  }

  async function doTamper() {
    if (!sessionId || !cart.length) { setStatus('先加一个商品', 'refused'); return; }
    const qty = Number(els.qty.value);
    if (!Number.isInteger(qty)) { setStatus('数量必须是整数', 'refused'); return; }
    const result = await call('tamperQty',
      { session_id: sessionId, item_index: cart.length - 1, new_qty: qty }, '篡改数量');
    if (result === null) return;
    cart[cart.length - 1].qty = qty;
    renderCart();
    setStatus(`数量已改成 ${qty}`, 'ok');
  }

  async function doApply() {
    if (!sessionId) { setStatus('先加一个商品', 'refused'); return; }
    const code = els.coupon.value;
    const result = await call('applyCoupon',
      { session_id: sessionId, coupon_code: code }, '应用券');
    if (result === null) return;
    coupons.push(code);
    renderCart();
    setStatus(`已应用 ${code}`, 'ok');
  }

  async function doCheckout() {
    if (!sessionId) { setStatus('先加一个商品', 'refused'); return; }
    const result = await call('checkout', { session_id: sessionId }, '结算');
    if (result === null) return;
    const price = result.final_price;
    const flawed = result.has_logic_flaw;
    setStatus(`结算完成：实付 ¥${price}${flawed ? '（状态不自洽）' : ''}`,
      flawed ? 'refused' : 'ok');
  }

  // ---------- 审计：面板的终点 ----------

  async function doAudit() {
    if (!sessionId) { setStatus('先走完前面的步骤', 'refused'); return; }
    if (els.auditHint) els.auditHint.textContent = '正在加载模型并推理，请等…';
    const result = await call('audit', { session_id: sessionId }, '审计');
    if (els.auditHint) els.auditHint.textContent = '首次审计要加载模型，可能几十秒。';
    if (result === null) return;
    renderAudit(result);
    setStatus('审计完成', 'ok');
  }

  /**
   * 渲染审计结论。
   *
   * 三层信息，顺序就是用户关心的顺序：
   *   1. 结论（阻断 / 存疑 / 放行）
   *   2. 哪一层抓到的（模型 / 不变量）
   *   3. 证据（每条违反的 code + 为什么 + 观测值）
   */
  function renderAudit(data) {
    if (!els.result) return;
    els.result.textContent = '';

    const verdict = String(data.audit_verdict || '');
    const pred = data.ai_prediction || {};
    const violations = data.invariant_violations || [];
    const modelFlagged = Boolean(data.model_flagged);

    const box = document.createElement('div');
    box.className = 'logic-verdict';
    if (verdict === 'VULNERABILITY_DETECTED_BLOCKED') box.classList.add('danger');
    else if (verdict === 'SUSPECTED_LOGIC_ISSUE') box.classList.add('warn');
    else if (verdict === 'CLEAN_PASS') box.classList.add('ok');
    else box.classList.add('warn');

    const title = document.createElement('strong');
    title.textContent = ({
      VULNERABILITY_DETECTED_BLOCKED: '逻辑漏洞已确认并阻断',
      SUSPECTED_LOGIC_ISSUE: '存疑，需人工复核',
      BUDGET_EXHAUSTED_BLOCKED: '预算耗尽，已阻断',
      REPAIR_REQUIRED: '需要修复',
      CLEAN_PASS: '业务流验证正常',
    })[verdict] || verdict || '未知结论';
    box.append(title);

    const finding = document.createElement('p');
    finding.className = 'logic-finding';
    finding.textContent = String(data.detailed_finding || '').slice(0, 400);
    box.append(finding);

    // 哪一层抓到的 —— 这一行是这一轮加强的核心
    const layers = document.createElement('div');
    layers.className = 'logic-layers';
    const modelChip = document.createElement('span');
    modelChip.className = 'logic-chip ' + (modelFlagged ? 'on' : 'off');
    modelChip.textContent = modelFlagged
      ? `模型：${pred.next_action} / ${pred.ask_reason}`
      : '模型：放行';
    const invChip = document.createElement('span');
    invChip.className = 'logic-chip ' + (violations.length ? 'on' : 'off');
    invChip.textContent = violations.length
      ? `不变量：${violations.length} 条违反 / ${data.invariant_checked || 0} 条检查`
      : `不变量：全部通过 / ${data.invariant_checked || 0} 条检查`;
    layers.append(modelChip, invChip);
    box.append(layers);

    els.result.append(box);

    // 证据：每条违反一行
    if (violations.length) {
      const list = document.createElement('div');
      list.className = 'logic-evidence';
      for (const v of violations) {
        const row = document.createElement('div');
        row.className = 'logic-evidence-row';
        const code = document.createElement('code');
        code.textContent = v.code;
        const name = document.createElement('strong');
        name.textContent = v.title;
        const why = document.createElement('p');
        why.className = 'logic-why';
        why.textContent = v.rationale;
        const detail = document.createElement('p');
        detail.className = 'logic-detail';
        detail.textContent = v.detail;
        row.append(code, name, why, detail);
        list.append(row);
      }
      els.result.append(list);
    }
  }

  // ---------- 接线 ----------

  if (els.reset) els.reset.addEventListener('click', doReset);
  if (els.add) els.add.addEventListener('click', doAdd);
  if (els.tamper) els.tamper.addEventListener('click', doTamper);
  if (els.apply) els.apply.addEventListener('click', doApply);
  if (els.checkout) els.checkout.addEventListener('click', doCheckout);
  if (els.audit) els.audit.addEventListener('click', doAudit);

  // 面板第一次打开时建会话 —— 收起状态下不该发请求。
  let booted = false;
  const observer = new MutationObserver(() => {
    if (booted || panel.hidden) return;
    booted = true;
    void doReset();
  });
  observer.observe(panel, { attributes: true, attributeFilter: ['hidden'] });

  renderCart();
})();
