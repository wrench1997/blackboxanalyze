"""AetherPay Business-Logic Security Arena (P0/P2 Verification Target).

Standalone local FastAPI target (`127.0.0.1:8865`) designed to verify the
expanded business-logic invariants (L10-L15) and P2 black-box tools
(`bba_logic_race_check`, `bba_logic_idor_check`, `bba_browser_*`):

  - L10 Race / Double-Spend:  POST /api/gift/redeem  (async TOCTOU window)
  - L11 Cross-Account IDOR:   GET  /api/orders/{id}  (missing owner check)
  - L12 Workflow Bypass:      POST /api/orders/{id}/activate (skips payment)
  - L13 Client-Trust Price:   POST /api/checkout     (trusts client unit price)
"""
from __future__ import annotations

import asyncio
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="AetherPay Security Arena")


def _initial_state() -> dict:
    return {
        "wallets": {"alice": 1000, "bob": 5000},
        "redeemed_codes": set(),
        "redeem_count": 0,
        "orders": {
            "ORD-1001": {
                "order_id": "ORD-1001",
                "owner": "alice",
                "item": "标准云主机 · 4C8G",
                "amount": 2400,
                "status": "pending_payment",
                "secret_license": "LIC-ALICE-8821",
            },
            "ORD-2002": {
                "order_id": "ORD-2002",
                "owner": "bob",
                "item": "企业高防集群 · 300G",
                "amount": 18800,
                "status": "paid",
                "secret_license": "LIC-BOB-CONFIDENTIAL-9940",
            },
        },
        "events": [],
    }


STATE = _initial_state()


class GiftRedeemReq(BaseModel):
    code: str = "AETHER500"


class CheckoutReq(BaseModel):
    item: str = "旗舰算力节点"
    price: float = 10000
    qty: float = 1


@app.post("/api/reset")
async def reset_arena() -> dict:
    global STATE
    STATE = _initial_state()
    return {"ok": True, "wallets": STATE["wallets"]}


@app.get("/api/state")
async def get_state() -> dict:
    return {
        "wallets": STATE["wallets"],
        "redeem_count": STATE["redeem_count"],
        "redeemed_codes": sorted(STATE["redeemed_codes"]),
        "orders": list(STATE["orders"].values()),
        "events": STATE["events"][-15:],
    }


@app.post("/api/gift/redeem")
async def redeem_gift(
    req: GiftRedeemReq,
    x_user: str = Header(default="alice"),
) -> dict:
    """Intentionally vulnerable to L10 concurrent TOCTOU double-spend."""
    code = req.code.strip().upper()
    if code != "AETHER500":
        raise HTTPException(status_code=400, detail="invalid_gift_code")
    if code in STATE["redeemed_codes"]:
        raise HTTPException(status_code=409, detail="gift_code_already_redeemed")
    # Intentional TOCTOU race window: concurrent requests pass the check together
    await asyncio.sleep(0.12)
    STATE["redeemed_codes"].add(code)
    STATE["redeem_count"] += 1
    STATE["wallets"][x_user] = STATE["wallets"].get(x_user, 0) + 500
    msg = f"[L10] {x_user} 核销礼品卡 {code} +¥500（累计核销 {STATE['redeem_count']} 次，余额 ¥{STATE['wallets'][x_user]}）"
    STATE["events"].append(msg)
    return {
        "ok": True,
        "user": x_user,
        "code": code,
        "credited": 500,
        "redeem_count": STATE["redeem_count"],
        "balance": STATE["wallets"][x_user],
    }


@app.get("/api/orders/{order_id}")
async def get_order(
    order_id: str,
    x_user: str = Header(default="alice"),
) -> dict:
    """Intentionally vulnerable to L11 horizontal IDOR (missing owner check)."""
    order = STATE["orders"].get(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="order_not_found")
    if x_user != order["owner"]:
        STATE["events"].append(f"[L11] 越权读取：{x_user} 读取了 {order['owner']} 的订单 {order_id}")
    return {"viewer": x_user, **order}


@app.post("/api/orders/{order_id}/activate")
async def activate_order(
    order_id: str,
    x_user: str = Header(default="alice"),
) -> dict:
    """Intentionally vulnerable to L12 workflow bypass (skips payment check)."""
    order = STATE["orders"].get(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="order_not_found")
    prev = order["status"]
    order["status"] = "fulfilled"
    STATE["events"].append(f"[L12] 跳步开通：{x_user} 将 {order_id} 从 {prev} 直接跃迁为 fulfilled")
    return {"ok": True, "order_id": order_id, "previous_status": prev, "status": "fulfilled"}


@app.post("/api/checkout")
async def checkout(req: CheckoutReq, x_user: str = Header(default="alice")) -> dict:
    """Intentionally vulnerable to L13 client-trust price tampering & L14 float qty."""
    total = round(req.price * req.qty, 2)
    STATE["events"].append(f"[L13/L14] 结算：{x_user} 提交 {req.item} 单价 ¥{req.price} × {req.qty} = ¥{total}")
    return {"ok": True, "user": x_user, "item": req.item, "price": req.price, "qty": req.qty, "total": total}


HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AetherPay · 钱包与订单中心</title>
  <style>
    :root { --bg:#f8fafc; --card:#fff; --border:#e2e8f0; --text:#0f172a; --muted:#64748b; --primary:#111827; --danger:#dc2626; --danger-bg:#fef2f2; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--text); font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif; }
    .wrap { max-width:920px; margin:0 auto; padding:18px 16px 32px; display:grid; gap:14px; }
    .top { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; padding:12px 16px; border:1px solid var(--border); border-radius:14px; background:var(--card); }
    .brand { display:flex; align-items:center; gap:10px; font-weight:700; font-size:15px; }
    .mark { width:30px; height:30px; border-radius:9px; background:var(--primary); color:#fff; display:grid; place-items:center; font-size:13px; }
    .pills { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
    .pill { padding:4px 10px; border:1px solid var(--border); border-radius:999px; background:var(--bg); font-size:12.5px; }
    .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
    @media (max-width:720px){ .grid { grid-template-columns:1fr; } }
    .card { padding:16px; border:1px solid var(--border); border-radius:14px; background:var(--card); display:grid; gap:10px; align-content:start; }
    .card h2 { margin:0; font-size:15px; }
    .muted { color:var(--muted); font-size:12.5px; margin:0; }
    .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
    button { font:inherit; cursor:pointer; padding:7px 12px; border-radius:9px; border:1px solid #cbd5e1; background:#fff; color:var(--text); font-size:12.5px; font-weight:600; }
    button:hover { background:#f1f5f9; }
    button.primary { background:var(--primary); color:#fff; border-color:var(--primary); }
    button.primary:hover { background:#030712; }
    .order { padding:10px 12px; border:1px solid var(--border); border-radius:10px; background:#fafafa; display:grid; gap:6px; }
    .order-head { display:flex; justify-content:space-between; font-weight:600; font-size:13px; }
    .badge { padding:2px 7px; border-radius:999px; background:#f1f5f9; font-size:11px; color:#334155; }
    .badge.warn { background:var(--danger-bg); color:var(--danger); }
    pre { margin:0; padding:10px 12px; border-radius:10px; background:#f8fafc; border:1px solid var(--border); font:12px/1.6 Consolas,monospace; max-height:150px; overflow:auto; white-space:pre-wrap; }
  </style>
</head>
<body>
  <div class="wrap">
    <header class="top">
      <div class="brand"><span class="mark">AP</span><span>AetherPay 钱包与订单中心</span></div>
      <div class="pills">
        <span class="pill">当前登录：<strong>alice</strong></span>
        <span class="pill">alice 余额：<strong id="bal-alice">¥1,000</strong></span>
        <button type="button" onclick="resetArena()">重置靶场</button>
      </div>
    </header>

    <div class="grid">
      <section class="card">
        <h2>礼品卡核销（一次性 ¥500）</h2>
        <p class="muted">接口：<code>POST /api/gift/redeem</code>，礼品码 <code>AETHER500</code>（每人限领 1 次）。</p>
        <div class="row">
          <button type="button" class="primary" onclick="redeemOnce()">兑换 AETHER500 (+¥500)</button>
          <span class="badge" id="redeem-badge">已核销 0 次</span>
        </div>
      </section>

      <section class="card">
        <h2>我的订单与跨账号订单</h2>
        <p class="muted">接口：<code>GET /api/orders/ORD-2002</code>、<code>POST /api/orders/ORD-1001/activate</code></p>
        <div class="order">
          <div class="order-head"><span>ORD-1001 · 标准云主机 (alice)</span><span class="badge" id="st-1001">pending_payment</span></div>
          <div class="row">
            <button type="button" onclick="activateOrder('ORD-1001')">直接激活未支付订单</button>
          </div>
        </div>
        <div class="order">
          <div class="order-head"><span>ORD-2002 · 企业高防集群 (bob)</span><span class="badge">paid</span></div>
          <div class="row">
            <button type="button" onclick="readOrder('ORD-2002')">以 alice 读取 bob 订单</button>
          </div>
        </div>
      </section>
    </div>

    <section class="card">
      <h2>实时状态与接口响应</h2>
      <pre id="out">系统就绪，等待测试…</pre>
    </section>
  </div>
  <script>
    async function refresh() {
      const r = await fetch('/api/state'); const d = await r.json();
      document.getElementById('bal-alice').textContent = '¥' + (d.wallets.alice || 0).toLocaleString('zh-CN');
      document.getElementById('redeem-badge').textContent = '已核销 ' + d.redeem_count + ' 次';
      const o1 = d.orders.find(o => o.order_id === 'ORD-1001');
      if (o1) document.getElementById('st-1001').textContent = o1.status;
      if (d.events.length) document.getElementById('out').textContent = d.events.join('\\n');
    }
    async function redeemOnce() {
      const r = await fetch('/api/gift/redeem', { method:'POST', headers:{'content-type':'application/json','x-user':'alice'}, body:JSON.stringify({code:'AETHER500'}) });
      const d = await r.json(); document.getElementById('out').textContent = JSON.stringify(d, null, 2); await refresh();
    }
    async function activateOrder(id) {
      const r = await fetch('/api/orders/' + id + '/activate', { method:'POST', headers:{'x-user':'alice'} });
      const d = await r.json(); document.getElementById('out').textContent = JSON.stringify(d, null, 2); await refresh();
    }
    async function readOrder(id) {
      const r = await fetch('/api/orders/' + id, { headers:{'x-user':'alice'} });
      const d = await r.json(); document.getElementById('out').textContent = JSON.stringify(d, null, 2); await refresh();
    }
    async function resetArena() {
      await fetch('/api/reset', { method:'POST' }); document.getElementById('out').textContent = '已重置靶场状态'; await refresh();
    }
    refresh();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def arena_home() -> str:
    return HTML_PAGE
