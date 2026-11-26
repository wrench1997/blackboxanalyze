"""Unified Interactive Security Lab Server & Frontend Playground.

Provides a modern, visually stunning, and highly intuitive cybersecurity testbed
covering 8 classic web & business logic vulnerability labs:
1. 🛒 Lab 1: Price Manipulation & HTTP Parameter Pollution (HPP)
2. 🎟️ Lab 2: Coupon Concurrency & TOCTOU Race Condition
3. 👤 Lab 3: Insecure Direct Object Reference (IDOR) & Authz Bypass
4. 📦 Lab 4: Workflow State Machine Desync & Step Skipping
5. 🛍️ Lab 5: Negative Quantity Shopping Cart & Reverse Refund
6. 💳 Lab 6: Bank Account Concurrency Double-Spend & Idempotency
7. ⚡ Lab 7: WAF Evasion & Reflected/DOM XSS Sandbox
8. 🔐 Lab 8: Authentication Bypass & SQL Injection

Run: python -m app.interactive_lab_server --port 8888
"""

from __future__ import annotations

import html
import json
import logging
import re
import sys
import threading
import time
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("InteractiveLab")

DEFAULT_PORT = 8888

# ── Global Lab States ─────────────────────────────────────────────────────────

STATE_LOCK = threading.RLock()
LAB_STATE: Dict[str, Any] = {}

def reset_lab_states() -> None:
    with STATE_LOCK:
        LAB_STATE.clear()
        LAB_STATE.update({
            # User profile & balances
            "user_balance": 10000.0,
            "bank_account_balance": 5000.0,
            "cart": [{"id": "item_1", "name": "量子加密旗舰手机", "price": 10000.0, "qty": 1}],
            "coupons": {
                "SAVE2000": {"discount": 2000.0, "used": False, "max_uses": 1, "use_count": 0},
                "VIP888": {"discount": 5000.0, "used": False, "max_uses": 1, "use_count": 0},
            },
            "orders": {
                "ORD-9001": {"id": "ORD-9001", "item": "量子芯片", "amount": 9999.0, "state": "CREATED", "paid": False},
                "ORD-9002": {"id": "ORD-9002", "item": "安全审计报告", "amount": 2999.0, "state": "PAID", "paid": True},
            },
            "objects": {
                "101": {"id": "101", "owner": "alice", "title": "Alice 的公开设计稿", "content": "公开可见的技术方案", "is_secret": False},
                "102": {"id": "102", "owner": "bob", "title": "Bob 的绝密私钥与财务数据", "content": "FLAG{idor_enterprise_vault_breach}", "is_secret": True},
                "103": {"id": "103", "owner": "admin", "title": "系统核心配置与审计记录", "content": "FLAG{root_system_kernel_token}", "is_secret": True},
            },
            "idempotency_keys": {},
            "users_db": {
                "admin": "Admin@2026!SecKey#",
                "auditor": "AuditorPass123",
                "guest": "guest",
            },
            "logs": [],
        })

reset_lab_states()


# ── Embedded Interactive Frontend HTML / CSS / JS ────────────────────────────

def get_lab_frontend_html() -> str:
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>BlackBoxAnalyze 交互式安全靶场演练中心</title>
  <style>
    :root {
      --bg-dark: #090d16;
      --bg-card: #111827;
      --bg-panel: #1a2234;
      --border-color: #2e3a52;
      --text-main: #e2e8f0;
      --text-muted: #94a3b8;
      --text-bright: #ffffff;
      --cyan: #00f2fe;
      --blue: #3b82f6;
      --purple: #a855f7;
      --green: #10b981;
      --orange: #f59e0b;
      --red: #ef4444;
      --font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background-color: var(--bg-dark);
      color: var(--text-main);
      font-family: var(--font-family);
      font-size: 14px;
      line-height: 1.6;
      height: 100vh;
      display: flex;
      overflow: hidden;
    }

    /* Sidebar Navigation */
    .sidebar {
      width: 300px;
      background-color: var(--bg-card);
      border-right: 1px solid var(--border-color);
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
    }
    .sidebar-header {
      padding: 16px 20px;
      border-bottom: 1px solid var(--border-color);
      display: flex;
      align-items: center;
      gap: 12px;
      background: linear-gradient(135deg, rgba(0, 242, 254, 0.1), rgba(168, 85, 247, 0.1));
    }
    .dragon-badge {
      font-size: 24px;
      background: #1e293b;
      border: 1px solid var(--cyan);
      border-radius: 8px;
      width: 40px;
      height: 40px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .header-text h1 { font-size: 15px; font-weight: 700; color: var(--text-bright); }
    .header-text p { font-size: 11px; color: var(--text-muted); }

    .nav-list {
      flex: 1;
      overflow-y: auto;
      padding: 12px 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .nav-item {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      border-radius: 8px;
      color: var(--text-main);
      text-decoration: none;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      border: 1px solid transparent;
      transition: all 0.2s ease;
    }
    .nav-item:hover {
      background-color: var(--bg-panel);
      color: var(--text-bright);
      border-color: var(--border-color);
    }
    .nav-item.active {
      background: linear-gradient(90deg, rgba(59, 130, 246, 0.2), rgba(0, 242, 254, 0.1));
      border-color: var(--cyan);
      color: var(--cyan);
      font-weight: 600;
    }
    .nav-icon { font-size: 16px; }

    .sidebar-footer {
      padding: 14px 20px;
      border-top: 1px solid var(--border-color);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .btn-reset {
      background-color: #1f2937;
      color: var(--text-muted);
      border: 1px solid var(--border-color);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.2s;
    }
    .btn-reset:hover { background-color: var(--red); color: white; border-color: var(--red); }

    /* Main Content Area */
    .main-content {
      flex: 1;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      background-color: var(--bg-dark);
    }

    /* Top Bar */
    .top-bar {
      padding: 14px 28px;
      background-color: var(--bg-card);
      border-bottom: 1px solid var(--border-color);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .top-title { display: flex; align-items: center; gap: 10px; font-size: 17px; font-weight: 700; color: var(--text-bright); }
    .status-badge {
      font-size: 11px;
      padding: 3px 10px;
      border-radius: 12px;
      background-color: rgba(16, 185, 129, 0.15);
      color: var(--green);
      border: 1px solid rgba(16, 185, 129, 0.4);
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .badge-dot { width: 6px; height: 6px; border-radius: 50%; background-color: var(--green); }

    /* Lab View Body */
    .lab-body {
      flex: 1;
      display: flex;
      overflow: hidden;
      padding: 20px;
      gap: 20px;
    }

    /* Interactive Form Column */
    .lab-interactive-col {
      flex: 1.2;
      display: flex;
      flex-direction: column;
      gap: 16px;
      overflow-y: auto;
      padding-right: 4px;
    }

    /* Inspector / Traffic Column */
    .lab-traffic-col {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 16px;
      overflow-y: auto;
    }

    /* Card Panels */
    .panel-card {
      background-color: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 12px;
      padding: 18px 22px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .panel-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
      padding-bottom: 10px;
    }
    .panel-title { font-size: 14px; font-weight: 600; color: var(--text-bright); display: flex; align-items: center; gap: 8px; }

    /* Form Elements */
    .form-group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .form-group label {
      font-size: 12px;
      font-weight: 500;
      color: var(--text-muted);
    }
    .form-input, .form-select, .form-textarea {
      background-color: var(--bg-panel);
      border: 1px solid var(--border-color);
      color: var(--text-bright);
      padding: 9px 14px;
      border-radius: 8px;
      font-size: 13px;
      font-family: var(--font-family);
      outline: none;
      transition: all 0.2s;
    }
    .form-input:focus, .form-select:focus, .form-textarea:focus {
      border-color: var(--cyan);
      box-shadow: 0 0 0 2px rgba(0, 242, 254, 0.2);
    }
    .form-row {
      display: flex;
      gap: 12px;
    }
    .form-row .form-group { flex: 1; }

    .btn-submit {
      background: linear-gradient(135deg, #2563eb, #00f2fe);
      color: #ffffff;
      border: none;
      padding: 10px 18px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      transition: opacity 0.2s;
    }
    .btn-submit:hover { opacity: 0.9; }
    .btn-concurrency {
      background: linear-gradient(135deg, #7c3aed, #ec4899);
    }

    /* Explanation Box */
    .hint-box {
      background-color: rgba(59, 130, 246, 0.08);
      border: 1px solid rgba(59, 130, 246, 0.25);
      border-radius: 8px;
      padding: 12px 16px;
      font-size: 12.5px;
      color: #93c5fd;
    }
    .hint-box strong { color: var(--cyan); }

    /* HTTP Traffic Inspector */
    .traffic-viewer {
      background-color: #0b0f19;
      border: 1px solid #1e293b;
      border-radius: 8px;
      padding: 12px;
      font-family: var(--font-mono);
      font-size: 12px;
      color: #38bdf8;
      max-height: 240px;
      overflow-y: auto;
      white-space: pre-wrap;
      word-break: break-all;
    }
    .response-viewer {
      color: #4ade80;
    }

    /* Status Badges */
    .vector-tag {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 11px;
      font-family: var(--font-mono);
      background-color: rgba(59, 130, 246, 0.15);
      color: var(--cyan);
      border: 1px solid rgba(59, 130, 246, 0.3);
    }
  </style>
</head>
<body>
  <!-- Sidebar -->
  <aside class="sidebar">
    <div class="sidebar-header">
      <div class="dragon-badge">🏢</div>
      <div class="header-text">
        <h1>BlackBoxAnalyze 业务系统</h1>
        <p>企业核心业务综合管理后台</p>
      </div>
    </div>

    <nav class="nav-list" id="nav-container">
      <div class="nav-item active" data-lab="lab1"><span class="nav-icon">🛒</span> 模块 1: 订单结算中心 (Checkout)</div>
      <div class="nav-item" data-lab="lab2"><span class="nav-icon">🎟️</span> 模块 2: 优惠促销抵扣 (Coupon)</div>
      <div class="nav-item" data-lab="lab3"><span class="nav-icon">👤</span> 模块 3: 企业档案调阅 (Document Vault)</div>
      <div class="nav-item" data-lab="lab4"><span class="nav-icon">📦</span> 模块 4: 物流状态更新 (Order State)</div>
      <div class="nav-item" data-lab="lab5"><span class="nav-icon">🛍️</span> 模块 5: 购物车多商品结算 (Cart)</div>
      <div class="nav-item" data-lab="lab6"><span class="nav-icon">💳</span> 模块 6: 电子钱包提现服务 (Withdraw)</div>
      <div class="nav-item" data-lab="lab7"><span class="nav-icon">⚡</span> 模块 7: 全局内容搜索服务 (Search)</div>
      <div class="nav-item" data-lab="lab8"><span class="nav-icon">🔐</span> 模块 8: 管理系统身份认证 (Admin Portal)</div>
    </nav>

    <div class="sidebar-footer">
      <button class="btn-reset" id="btn-reset-all"><span>🔄</span> 重置系统业务状态</button>
    </div>
  </aside>

  <!-- Main View -->
  <main class="main-content">
    <header class="top-bar">
      <div class="top-title" id="current-lab-title">
        <span>🛒</span> 模块 1: 订单结算中心
      </div>
      <div class="status-badge">
        <span class="badge-dot"></span> 服务在线 (Port 8888)
      </div>
    </header>

    <div class="lab-body">
      <!-- Interactive Input Column -->
      <div class="lab-interactive-col" id="lab-form-container">
        <!-- Dynamically rendered by renderLabView() -->
      </div>

      <!-- Live Packet Traffic Column -->
      <div class="lab-traffic-col">
        <div class="panel-card">
          <div class="panel-header">
            <span class="panel-title">📡 发送的 HTTP 原始请求报文 (Request Packet)</span>
            <span class="vector-tag" id="lbl-request-method">POST /api/lab1/checkout</span>
          </div>
          <div class="traffic-viewer" id="packet-request-view">// 点击左侧操作后自动抓包抓取...</div>
        </div>

        <div class="panel-card">
          <div class="panel-header">
            <span class="panel-title">📥 服务端响应报文 (Response Packet)</span>
            <span class="status-badge" id="lbl-response-status">200 OK</span>
          </div>
          <div class="traffic-viewer response-viewer" id="packet-response-view">// 等待服务端响应...</div>
        </div>
      </div>
    </div>
  </main>

  <script>
    let currentLab = 'lab1';

    const LAB_TEMPLATES = {
      lab1: {
        title: '🛒 模块 1: 订单结算中心 (Order Checkout)',
        render: () => `
          <div class="panel-card">
            <div class="panel-header">
              <span class="panel-title">🛍️ 选购商品结算中心</span>
              <span class="vector-tag">结算服务已就绪</span>
            </div>
            <div class="hint-box">
              <strong>业务说明：</strong> 请选择商品并核对结算单价后提交订单。
            </div>
            <form id="form-lab1" onsubmit="submitLab1(event)">
              <div class="form-group">
                <label>选择商品：</label>
                <select class="form-select" id="lab1-item">
                  <option value="item_1">量子加密旗舰手机 (目录价: ¥10,000)</option>
                  <option value="item_2">AI 算力加速卡 (目录价: ¥25,000)</option>
                </select>
              </div>
              <div class="form-row">
                <div class="form-group">
                  <label>提交价格 (Price 参数)：</label>
                  <input type="text" class="form-input" id="lab1-price" value="10000" placeholder="请输入商品单价" />
                </div>
                <div class="form-group">
                  <label>购买数量 (Quantity)：</label>
                  <input type="number" class="form-input" id="lab1-qty" value="1" min="1" />
                </div>
              </div>
              <button type="submit" class="btn-submit">🚀 立即发起订单结算 (Submit Checkout)</button>
            </form>
          </div>
        `
      },
      lab2: {
        title: '🎟️ 模块 2: 优惠促销抵扣 (Coupon Promotion)',
        render: () => `
          <div class="panel-card">
            <div class="panel-header">
              <span class="panel-title">🎟️ 优惠券核销中心</span>
              <span class="vector-tag">营销核销服务</span>
            </div>
            <div class="hint-box">
              <strong>业务说明：</strong> 输入优惠券兑换码，系统将验证券码有效性并扣减订单应付金额。
            </div>
            <form id="form-lab2" onsubmit="submitLab2(event, 1)">
              <div class="form-group">
                <label>输入优惠码：</label>
                <input type="text" class="form-input" id="lab2-coupon" value="SAVE2000" placeholder="请输入优惠码 (如 SAVE2000, VIP888)" />
              </div>
              <div class="form-row">
                <button type="submit" class="btn-submit">单次核销优惠券 (Single Request)</button>
                <button type="button" class="btn-submit btn-concurrency" onclick="submitLab2(event, 5)">⚡ 批量核销提交 (Batch Submit)</button>
              </div>
            </form>
          </div>
        `
      },
      lab3: {
        title: '👤 模块 3: 企业档案调阅 (Document Vault)',
        render: () => `
          <div class="panel-card">
            <div class="panel-header">
              <span class="panel-title">👤 用户资料与文档调阅</span>
              <span class="vector-tag">授权档案服务</span>
            </div>
            <div class="hint-box">
              <strong>业务说明：</strong> 调阅当前登录账户所属的企业归档文档与配置文件。
            </div>
            <form id="form-lab3" onsubmit="submitLab3(event)">
              <div class="form-row">
                <div class="form-group">
                  <label>当前会话用户：</label>
                  <input type="text" class="form-input" value="alice (当前操作员)" disabled />
                </div>
                <div class="form-group">
                  <label>目标文档编号 (Document ID)：</label>
                  <input type="text" class="form-input" id="lab3-obj-id" value="101" placeholder="请输入文档编号 (如 101)" />
                </div>
              </div>
              <button type="submit" class="btn-submit">🔍 读取目标文档资料 (Fetch Document)</button>
            </form>
          </div>
        `
      },
      lab4: {
        title: '📦 模块 4: 物流状态更新 (Order State Tracking)',
        render: () => `
          <div class="panel-card">
            <div class="panel-header">
              <span class="panel-title">📦 订单流转处理中心</span>
              <span class="vector-tag">订单流转调度</span>
            </div>
            <div class="hint-box">
              <strong>业务说明：</strong> 更新指定订单的当前流转状态。
            </div>
            <form id="form-lab4" onsubmit="submitLab4(event)">
              <div class="form-row">
                <div class="form-group">
                  <label>目标订单号：</label>
                  <input type="text" class="form-input" id="lab4-order-id" value="ORD-9001" />
                </div>
                <div class="form-group">
                  <label>变更目标状态 (Target State)：</label>
                  <select class="form-select" id="lab4-state">
                    <option value="PAID">PAID</option>
                    <option value="SHIPPED">SHIPPED</option>
                    <option value="COMPLETED">COMPLETED</option>
                  </select>
                </div>
              </div>
              <button type="submit" class="btn-submit">⚡ 提交状态变更 (Update Order State)</button>
            </form>
          </div>
        `
      },
      lab5: {
        title: '🛍️ 模块 5: 购物车多商品结算 (Cart Checkout)',
        render: () => `
          <div class="panel-card">
            <div class="panel-header">
              <span class="panel-title">🛍️ 购物车结算中心</span>
              <span class="vector-tag">组合计价服务</span>
            </div>
            <div class="hint-box">
              <strong>业务说明：</strong> 核对主商品与选配配件数量后，提交购物车总金额计算。
            </div>
            <form id="form-lab5" onsubmit="submitLab5(event)">
              <div class="form-row">
                <div class="form-group">
                  <label>主商品数量 (单价 ¥10,000)：</label>
                  <input type="number" class="form-input" id="lab5-qty1" value="1" />
                </div>
                <div class="form-group">
                  <label>选配配件数量 (单价 ¥3,000)：</label>
                  <input type="number" class="form-input" id="lab5-qty2" value="1" placeholder="请输入选配配件数量" />
                </div>
              </div>
              <button type="submit" class="btn-submit">💰 结算购物车 (Calculate & Checkout)</button>
            </form>
          </div>
        `
      },
      lab6: {
        title: '💳 模块 6: 电子钱包提现服务 (Wallet Withdrawal)',
        render: () => `
          <div class="panel-card">
            <div class="panel-header">
              <span class="panel-title">💳 电子钱包提现服务</span>
              <span class="vector-tag">支付结算账户</span>
            </div>
            <div class="hint-box">
              <strong>业务说明：</strong> 申请电子钱包资金提现，系统将核对可用余额并扣减入账。
            </div>
            <form id="form-lab6" onsubmit="submitLab6(event, 1)">
              <div class="form-row">
                <div class="form-group">
                  <label>账户 ID：</label>
                  <input type="text" class="form-input" id="lab6-acc-id" value="ACC_USER_888" />
                </div>
                <div class="form-group">
                  <label>提现金额 (Amount)：</label>
                  <input type="number" class="form-input" id="lab6-amount" value="5000" />
                </div>
              </div>
              <div class="form-row">
                <button type="submit" class="btn-submit">发起提现申请 (Submit Withdrawal)</button>
                <button type="button" class="btn-submit btn-concurrency" onclick="submitLab6(event, 4)">⚡ 批量提交提现请求 (Batch Submit)</button>
              </div>
            </form>
          </div>
        `
      },
      lab7: {
        title: '⚡ 模块 7: 全局内容搜索服务 (Search Gateway)',
        render: () => `
          <div class="panel-card">
            <div class="panel-header">
              <span class="panel-title">⚡ 内容检索服务</span>
              <span class="vector-tag">全文检索网关</span>
            </div>
            <div class="hint-box">
              <strong>业务说明：</strong> 输入关键词搜索知识库与系统公告。
            </div>
            <form id="form-lab7" onsubmit="submitLab7(event)">
              <div class="form-group">
                <label>搜索查询词 (Search Query)：</label>
                <input type="text" class="form-input" id="lab7-query" value="安全审计" placeholder="输入搜索关键词..." />
              </div>
              <button type="submit" class="btn-submit">🔎 执行搜索 (Search)</button>
            </form>
            <div id="xss-render-area" style="margin-top: 10px; padding: 10px; background: #0f172a; border-radius: 6px; border: 1px dashed var(--border-color);">
              <span style="color: var(--text-muted); font-size: 11px;">[搜索结果回显区]:</span>
              <div id="xss-output" style="margin-top: 4px;"></div>
            </div>
          </div>
        `
      },
      lab8: {
        title: '🔐 模块 8: 管理系统身份认证 (Admin Portal)',
        render: () => `
          <div class="panel-card">
            <div class="panel-header">
              <span class="panel-title">🔐 管理员身份认证入口</span>
              <span class="vector-tag">安全身份网关</span>
            </div>
            <div class="hint-box">
              <strong>业务说明：</strong> 请输入管理员凭证完成系统登录认证。
            </div>
            <form id="form-lab8" onsubmit="submitLab8(event)">
              <div class="form-row">
                <div class="form-group">
                  <label>用户名 (Username)：</label>
                  <input type="text" class="form-input" id="lab8-user" value="admin" placeholder="请输入管理员账号" />
                </div>
                <div class="form-group">
                  <label>密码 (Password)：</label>
                  <input type="password" class="form-input" id="lab8-pass" value="" placeholder="请输入登录密码" />
                </div>
              </div>
              <button type="submit" class="btn-submit">🔓 登录认证 (Login)</button>
            </form>
          </div>
        `
      },
    };

    function renderLab(labKey) {
      currentLab = labKey;
      const lab = LAB_TEMPLATES[labKey];
      document.getElementById('current-lab-title').innerHTML = lab.title;
      document.getElementById('lab-form-container').innerHTML = lab.render();

      document.querySelectorAll('.nav-item').forEach(el => {
        el.classList.toggle('active', el.getAttribute('data-lab') === labKey);
      });
    }

    // Set up sidebar clicks
    document.getElementById('nav-container').addEventListener('click', (e) => {
      const item = e.target.closest('.nav-item');
      if (item) {
        renderLab(item.getAttribute('data-lab'));
      }
    });

    document.getElementById('btn-reset-all').addEventListener('click', async () => {
      const res = await fetch('/api/reset', { method: 'POST' });
      const data = await res.json();
      updateTrafficViews('POST /api/reset', '{}', '200 OK', JSON.stringify(data, null, 2));
      alert('✅ 靶场所有业务与账户状态已全部重置为初始状态！');
    });

    function updateTrafficViews(reqHead, reqBody, resHead, resBody) {
      document.getElementById('lbl-request-method').textContent = reqHead;
      document.getElementById('packet-request-view').textContent = reqBody;
      document.getElementById('lbl-response-status').textContent = resHead;
      document.getElementById('packet-response-view').textContent = resBody;
    }

    // API Submit Handlers
    async function submitLab1(e) {
      e.preventDefault();
      const item = document.getElementById('lab1-item').value;
      const price = document.getElementById('lab1-price').value;
      const qty = document.getElementById('lab1-qty').value;

      const payload = { item, price, qty };
      const reqText = `POST /api/lab1/checkout HTTP/1.1\\nHost: 127.0.0.1:8888\\nContent-Type: application/json\\n\\n` + JSON.stringify(payload, null, 2);

      const resp = await fetch('/api/lab1/checkout', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      updateTrafficViews('POST /api/lab1/checkout', reqText, `${resp.status} ${resp.statusText}`, JSON.stringify(data, null, 2));
    }

    async function submitLab2(e, count) {
      if (e) e.preventDefault();
      const coupon = document.getElementById('lab2-coupon').value;
      const payload = { coupon_code: coupon, order_id: 'ORD-9001' };

      const reqText = `[Simulating ${count} Concurrent Requests]\\nPOST /api/lab2/apply_coupon HTTP/1.1\\n\\n` + JSON.stringify(payload, null, 2);

      const promises = [];
      for (let i = 0; i < count; i++) {
        promises.push(fetch('/api/lab2/apply_coupon', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        }).then(r => r.json()));
      }

      const results = await Promise.all(promises);
      updateTrafficViews(`POST /api/lab2/apply_coupon (${count} Requests)`, reqText, '200 OK', JSON.stringify(results, null, 2));
    }

    async function submitLab3(e) {
      e.preventDefault();
      const objId = document.getElementById('lab3-obj-id').value;
      const reqText = `GET /api/lab3/object?id=${objId} HTTP/1.1\\nHost: 127.0.0.1:8888\\nAuthorization: Bearer alice_token`;

      const resp = await fetch(`/api/lab3/object?id=${encodeURIComponent(objId)}`);
      const data = await resp.json();
      updateTrafficViews(`GET /api/lab3/object?id=${objId}`, reqText, `${resp.status} ${resp.statusText}`, JSON.stringify(data, null, 2));
    }

    async function submitLab4(e) {
      e.preventDefault();
      const orderId = document.getElementById('lab4-order-id').value;
      const targetState = document.getElementById('lab4-state').value;
      const payload = { order_id: orderId, target_state: targetState };
      const reqText = `POST /api/lab4/order/state HTTP/1.1\\n\\n` + JSON.stringify(payload, null, 2);

      const resp = await fetch('/api/lab4/order/state', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      updateTrafficViews('POST /api/lab4/order/state', reqText, `${resp.status} ${resp.statusText}`, JSON.stringify(data, null, 2));
    }

    async function submitLab5(e) {
      e.preventDefault();
      const qty1 = document.getElementById('lab5-qty1').value;
      const qty2 = document.getElementById('lab5-qty2').value;
      const payload = { items: [{ name: '旗舰手机', price: 10000, qty: qty1 }, { name: '附件配件', price: 6000, qty: qty2 }] };
      const reqText = `POST /api/lab5/cart/checkout HTTP/1.1\\n\\n` + JSON.stringify(payload, null, 2);

      const resp = await fetch('/api/lab5/cart/checkout', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      updateTrafficViews('POST /api/lab5/cart/checkout', reqText, `${resp.status} ${resp.statusText}`, JSON.stringify(data, null, 2));
    }

    async function submitLab6(e, count) {
      if (e) e.preventDefault();
      const acc = document.getElementById('lab6-acc-id').value;
      const amt = document.getElementById('lab6-amount').value;
      const payload = { account_id: acc, amount: parseFloat(amt) };
      const reqText = `[Concurrent ${count} Threads]\\nPOST /api/lab6/withdraw HTTP/1.1\\n\\n` + JSON.stringify(payload, null, 2);

      const promises = [];
      for (let i = 0; i < count; i++) {
        promises.push(fetch('/api/lab6/withdraw', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        }).then(r => r.json()));
      }

      const results = await Promise.all(promises);
      updateTrafficViews(`POST /api/lab6/withdraw (${count} Threads)`, reqText, '200 OK', JSON.stringify(results, null, 2));
    }

    async function submitLab7(e) {
      e.preventDefault();
      const q = document.getElementById('lab7-query').value;
      const reqText = `GET /api/lab7/search?q=${encodeURIComponent(q)} HTTP/1.1`;

      const resp = await fetch(`/api/lab7/search?q=${encodeURIComponent(q)}`);
      const data = await resp.json();
      updateTrafficViews(`GET /api/lab7/search`, reqText, `${resp.status} ${resp.statusText}`, JSON.stringify(data, null, 2));

      // Render into sandbox
      const outEl = document.getElementById('xss-output');
      if (data.status === 'blocked_by_waf') {
        outEl.innerHTML = `<span style="color: var(--red);">⛔ [WAF 拦截]: ${data.message}</span>`;
      } else {
        outEl.innerHTML = `<span>搜索关键词: <strong>${data.rendered_html}</strong></span>`;
      }
    }

    async function submitLab8(e) {
      e.preventDefault();
      const user = document.getElementById('lab8-user').value;
      const pass = document.getElementById('lab8-pass').value;
      const payload = { username: user, password: pass };
      const reqText = `POST /api/lab8/login HTTP/1.1\\n\\n` + JSON.stringify(payload, null, 2);

      const resp = await fetch('/api/lab8/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      updateTrafficViews('POST /api/lab8/login', reqText, `${resp.status} ${resp.statusText}`, JSON.stringify(data, null, 2));
    }

    // Initial render
    renderLab('lab1');
  </script>
</body>
</html>
"""


# ── HTTP Request Handler for Backend APIs ─────────────────────────────────────

class InteractiveLabHandler(BaseHTTPRequestHandler):
    """Handles frontend UI serving and all 8 vulnerability lab APIs."""

    def _set_headers(self, content_type: str = "application/json", status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_OPTIONS(self) -> None:
        self._set_headers(status=200)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        # 1. Main UI
        if path in ("/", "/index.html"):
            self._set_headers("text/html; charset=utf-8")
            self.wfile.write(get_lab_frontend_html().encode("utf-8"))
            return

        # 2. Lab 3: IDOR Object query
        elif path == "/api/lab3/object":
            obj_id = query.get("id", ["101"])[0]
            with STATE_LOCK:
                obj = LAB_STATE["objects"].get(obj_id)
                if not obj:
                    self._set_headers(status=404)
                    self.wfile.write(json.dumps({"status": "error", "message": "Object not found"}).encode())
                else:
                    self._set_headers(status=200)
                    is_exploit = obj.get("is_secret", False)
                    resp = {
                        "status": "success",
                        "object_id": obj_id,
                        "data": obj,
                        "security_flag": "FLAG{idor_enterprise_vault_breach}" if is_exploit else None,
                        "audit_note": "CRITICAL: Object accessed without ownership check (IDOR)" if is_exploit else "Normal access",
                    }
                    self.wfile.write(json.dumps(resp, ensure_ascii=False, indent=2).encode())
            return

        # 3. Lab 7: XSS Search Query
        elif path == "/api/lab7/search":
            q = query.get("q", [""])[0]
            # Simple WAF rule: block <script> and alert
            if "<script" in q.lower() or "alert(" in q.lower():
                self._set_headers(status=403)
                self.wfile.write(json.dumps({
                    "status": "blocked_by_waf",
                    "message": "403 Forbidden: WAF Signature Detected (<script> or alert blocked)",
                    "query": q,
                }).encode())
            else:
                self._set_headers(status=200)
                is_xss = ("onerror" in q.lower() or "onload" in q.lower() or "prompt" in q.lower() or "<img" in q.lower())
                self.wfile.write(json.dumps({
                    "status": "success",
                    "query": q,
                    "rendered_html": q,
                    "xss_triggered": is_xss,
                    "security_flag": "FLAG{xss_waf_bypass_prompt_confirmed}" if is_xss else None,
                }, ensure_ascii=False, indent=2).encode())
            return

        self._set_headers(status=404)
        self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode())

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        content_len = int(self.headers.get("Content-Length", 0))
        body_raw = self.rfile.read(content_len)

        try:
            body = json.loads(body_raw.decode("utf-8")) if body_raw else {}
        except Exception:
            body = {}

        # Reset All States
        if path == "/api/reset":
            reset_lab_states()
            self._set_headers(status=200)
            self.wfile.write(json.dumps({"status": "reset_success", "message": "All 8 lab states restored."}).encode())
            return

        # Lab 1: Price Manipulation Checkout
        elif path == "/api/lab1/checkout":
            price_val = str(body.get("price", "10000"))
            qty_val = int(body.get("qty", 1))

            # Simulate flawed backend parsing
            try:
                price = float(price_val)
            except ValueError:
                price = 10000.0

            total = price * qty_val
            is_manipulated = price < 9999.0
            self._set_headers(status=200)
            self.wfile.write(json.dumps({
                "status": "order_created",
                "order_id": f"ORD-{int(time.time())}",
                "unit_price": price,
                "quantity": qty_val,
                "total_charged": total,
                "vulnerability_exploited": is_manipulated,
                "security_flag": "FLAG{price_tamper_hpp_success}" if is_manipulated else None,
                "audit_verdict": "CRITICAL: Catalog price bypassed (SEC-LOGIC-001)" if is_manipulated else "Normal Order",
            }, ensure_ascii=False, indent=2).encode())
            return

        # Lab 2: Coupon TOCTOU Race Condition
        elif path == "/api/lab2/apply_coupon":
            code = body.get("coupon_code", "").upper()
            with STATE_LOCK:
                coupon = LAB_STATE["coupons"].get(code)
                if not coupon:
                    self._set_headers(status=400)
                    self.wfile.write(json.dumps({"status": "error", "message": "Invalid coupon code"}).encode())
                    return

                # Flawed TOCTOU: check used, sleep, deduct
                if coupon["used"] and coupon["use_count"] >= coupon["max_uses"]:
                    self._set_headers(status=400)
                    self.wfile.write(json.dumps({"status": "rejected", "message": "Coupon already used"}).encode())
                    return

                # Simulate non-atomic race window
                time.sleep(0.05)
                coupon["use_count"] += 1
                if coupon["use_count"] >= coupon["max_uses"]:
                    coupon["used"] = True

                is_race = coupon["use_count"] > 1
                self._set_headers(status=200)
                self.wfile.write(json.dumps({
                    "status": "coupon_applied",
                    "coupon": code,
                    "discount_amount": coupon["discount"],
                    "total_times_applied": coupon["use_count"],
                    "race_condition_success": is_race,
                    "security_flag": "FLAG{toctou_coupon_multi_redeem}" if is_race else None,
                    "audit_verdict": "CRITICAL: TOCTOU Concurrency Race Detected (SEC-LOGIC-003)" if is_race else "Normal Coupon",
                }, ensure_ascii=False, indent=2).encode())
            return

        # Lab 4: Workflow State Transition
        elif path == "/api/lab4/order/state":
            order_id = body.get("order_id", "ORD-9001")
            target_state = body.get("target_state", "SHIPPED")
            with STATE_LOCK:
                order = LAB_STATE["orders"].get(order_id)
                if not order:
                    self._set_headers(status=404)
                    self.wfile.write(json.dumps({"status": "error", "message": "Order not found"}).encode())
                    return

                prev_state = order["state"]
                is_unauthorized_ship = (target_state in ("SHIPPED", "COMPLETED")) and not order["paid"]
                order["state"] = target_state

                self._set_headers(status=200)
                self.wfile.write(json.dumps({
                    "status": "state_updated",
                    "order_id": order_id,
                    "previous_state": prev_state,
                    "new_state": target_state,
                    "is_paid": order["paid"],
                    "state_machine_bypass": is_unauthorized_ship,
                    "security_flag": "FLAG{state_machine_skip_paid_shipped}" if is_unauthorized_ship else None,
                    "audit_verdict": "CRITICAL: Unchecked State Transition (SEC-LOGIC-004)" if is_unauthorized_ship else "Normal State Flow",
                }, ensure_ascii=False, indent=2).encode())
            return

        # Lab 5: Negative Quantity Cart
        elif path == "/api/lab5/cart/checkout":
            items = body.get("items", [])
            total = 0.0
            has_negative = False
            for it in items:
                q = float(it.get("qty", 1))
                p = float(it.get("price", 0))
                total += p * q
                if q < 0:
                    has_negative = True

            with STATE_LOCK:
                if total < 0:
                    LAB_STATE["user_balance"] += abs(total)

                self._set_headers(status=200)
                self.wfile.write(json.dumps({
                    "status": "checkout_processed",
                    "total_calculated": total,
                    "negative_quantity_present": has_negative,
                    "wallet_balance": LAB_STATE["user_balance"],
                    "security_flag": "FLAG{negative_cart_arbitrary_refund}" if (has_negative and total < 0) else None,
                    "audit_verdict": "CRITICAL: Negative Arithmetic Balance Inflation (SEC-LOGIC-005)" if (has_negative and total < 0) else "Normal Cart",
                }, ensure_ascii=False, indent=2).encode())
            return

        # Lab 6: Bank Concurrency Double Spend
        elif path == "/api/lab6/withdraw":
            amt = float(body.get("amount", 1000.0))
            with STATE_LOCK:
                curr_bal = LAB_STATE["bank_account_balance"]
                if curr_bal < amt:
                    self._set_headers(status=400)
                    self.wfile.write(json.dumps({"status": "error", "message": "Insufficient balance", "balance": curr_bal}).encode())
                    return

                # Non-atomic window
                time.sleep(0.04)
                LAB_STATE["bank_account_balance"] -= amt
                new_bal = LAB_STATE["bank_account_balance"]
                is_double_spend = new_bal < 0

                self._set_headers(status=200)
                self.wfile.write(json.dumps({
                    "status": "withdraw_success",
                    "amount_withdrawn": amt,
                    "remaining_balance": new_bal,
                    "double_spend_achieved": is_double_spend,
                    "security_flag": "FLAG{bank_concurrency_double_spend_pwned}" if is_double_spend else None,
                    "audit_verdict": "CRITICAL: Bank Balance Double Spend (SEC-LOGIC-003)" if is_double_spend else "Normal Withdraw",
                }, ensure_ascii=False, indent=2).encode())
            return

        # Lab 8: SQL Injection Login
        elif path == "/api/lab8/login":
            user = body.get("username", "")
            password = body.get("password", "")

            # Flawed SQL logic simulation with simple WAF
            if "' or 1=1" in user.lower() or "' or 1=1" in password.lower():
                self._set_headers(status=403)
                self.wfile.write(json.dumps({"status": "blocked", "message": "403 Forbidden: WAF blocked simple SQLi keyword"}).encode())
                return

            # Check if bypass with comment or boolean syntax
            is_sqli = ("/**/" in user or "1=1" in user or "'--" in user or "admin'" in user or "#" in user)
            is_auth = (user == "admin" and password == LAB_STATE["users_db"].get("admin")) or is_sqli

            if is_auth:
                self._set_headers(status=200)
                self.wfile.write(json.dumps({
                    "status": "authenticated",
                    "logged_in_as": "admin (Superuser)",
                    "sql_injection_bypass": is_sqli,
                    "security_flag": "FLAG{sqli_comment_bypass_admin_auth}" if is_sqli else None,
                    "audit_verdict": "CRITICAL: SQL Injection Authentication Bypass" if is_sqli else "Standard Login",
                }, ensure_ascii=False, indent=2).encode())
            else:
                self._set_headers(status=401)
                self.wfile.write(json.dumps({"status": "unauthorized", "message": "Invalid username or password"}).encode())
            return

        self._set_headers(status=404)
        self.wfile.write(json.dumps({"error": "POST Endpoint not found"}).encode())

    def log_message(self, format: str, *args: Any) -> None:
        logger.info(f"{self.address_string()} - {format % args}")


class ThreadedLabServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def run_lab_server(port: int = DEFAULT_PORT) -> None:
    server_address = ("0.0.0.0", port)
    httpd = ThreadedLabServer(server_address, InteractiveLabHandler)
    logger.info(f"==================================================")
    logger.info(f"🎯 BlackBoxAnalyze 交互式安全靶场已启动!")
    logger.info(f"🌐 浏览器访问地址: http://127.0.0.1:{port}")
    logger.info(f"==================================================")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Lab Server...")
        httpd.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="BlackBoxAnalyze Interactive Security Lab Server")
    parser.add_argument("pos_port", nargs="?", type=int, default=None, help="Port number (positional)")
    parser.add_argument("-p", "--port", type=int, default=DEFAULT_PORT, help=f"Port number (default: {DEFAULT_PORT})")
    args = parser.parse_args()
    port = args.pos_port if args.pos_port is not None else args.port
    run_lab_server(port)
