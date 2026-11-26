// CTF 靶场前端交互逻辑 · SIFT AI

const API_BASE = "/api/ctf";

let currentChallenge = null;
let challenges = [];

// DOM 元素
const elements = {
  apiStatus: document.getElementById("api-status"),
  statusText: document.getElementById("status-text"),
  engineName: document.getElementById("engine-name"),
  challengeGrid: document.getElementById("challenge-grid"),
  challengeDetail: document.getElementById("challenge-detail"),
  detailTitle: document.getElementById("detail-title"),
  detailDesc: document.getElementById("detail-desc"),
  resetBtn: document.getElementById("reset-btn"),
  aiAttackBtn: document.getElementById("ai-attack-btn"),
  strategyReplayBtn: document.getElementById("strategy-replay-btn"),
  wafRules: document.getElementById("waf-rules"),
  wafHint: document.getElementById("waf-hint"),
  payloadInput: document.getElementById("payload-input"),
  submitBtn: document.getElementById("submit-btn"),
  resultArea: document.getElementById("result-area"),
  historyList: document.getElementById("history-list"),
  loading: document.getElementById("loading"),
  loadingText: document.getElementById("loading-text"),
};

// API 状态与 AI 引擎状态检查
async function checkApi() {
  try {
    const [healthResp, engineResp] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/ai-engine/status"),
    ]);

    if (healthResp.ok) {
      elements.apiStatus.className = "dot online";
      elements.statusText.textContent = "靶场运行正常";
    } else {
      elements.apiStatus.className = "dot error";
      elements.statusText.textContent = "服务异常";
    }

    if (engineResp.ok) {
      const engine = await engineResp.json();
      if (engine.available && elements.engineName) {
        elements.engineName.textContent = `AI 引擎: ${engine.model_name || "PG-395 Causal"} (就绪)`;
      } else if (elements.engineName) {
        elements.engineName.textContent = "AI 引擎: 启发式安全模式";
      }
    }
  } catch (e) {
    elements.apiStatus.className = "dot error";
    elements.statusText.textContent = "无法连接服务";
    if (elements.engineName) {
      elements.engineName.textContent = "AI 引擎: 离线";
    }
  }
}

// 显示/隐藏加载
function showLoading(text) {
  elements.loading.style.display = "flex";
  elements.loadingText.textContent = text;
}

function hideLoading() {
  elements.loading.style.display = "none";
}

// 加载挑战列表
async function loadChallenges() {
  try {
    const resp = await fetch(`${API_BASE}/challenges`);
    if (!resp.ok) throw new Error("加载失败");
    challenges = await resp.json();
    renderChallenges();
  } catch (error) {
    alert(`加载挑战失败: ${error.message}`);
  }
}

// 渲染挑战列表
function renderChallenges() {
  elements.challengeGrid.innerHTML = "";

  const icons = {
    xss: "🔥",
    sql: "🗄️",
    logic: "💰",
  };

  challenges.forEach((challenge) => {
    const card = document.createElement("div");
    card.className = `challenge-card ${challenge.solved ? "solved" : ""} ${currentChallenge === challenge.id ? "active" : ""}`;
    card.dataset.id = challenge.id;

    const header = document.createElement("div");
    header.className = "challenge-card-header";

    const icon = document.createElement("span");
    icon.className = "challenge-icon";
    icon.textContent = icons[challenge.id] || "🎯";

    const status = document.createElement("span");
    status.className = `challenge-status ${challenge.solved ? "solved" : "unsolved"}`;
    status.textContent = challenge.solved ? "🏆 已攻破" : "⏳ 待挑战";

    header.appendChild(icon);
    header.appendChild(status);

    const title = document.createElement("h3");
    title.textContent = challenge.name;

    const desc = document.createElement("p");
    desc.textContent = challenge.description;

    const meta = document.createElement("div");
    meta.className = "challenge-meta";

    const difficulty = document.createElement("span");
    difficulty.className = `difficulty ${challenge.difficulty}`;
    difficulty.textContent = challenge.difficulty.toUpperCase();

    const attempts = document.createElement("span");
    attempts.className = "attempts";
    attempts.textContent = `已尝试 ${challenge.attempts || 0} 次`;

    meta.appendChild(difficulty);
    meta.appendChild(attempts);

    card.appendChild(header);
    card.appendChild(title);
    card.appendChild(desc);
    card.appendChild(meta);

    card.addEventListener("click", () => selectChallenge(challenge.id));
    elements.challengeGrid.appendChild(card);
  });
}

// 选择挑战
async function selectChallenge(challengeId) {
  currentChallenge = challengeId;

  // 更新卡片激活状态
  document.querySelectorAll(".challenge-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.id === challengeId);
  });

  const challenge = challenges.find((c) => c.id === challengeId);
  if (!challenge) return;

  elements.challengeDetail.style.display = "block";
  elements.detailTitle.textContent = challenge.name;
  elements.detailDesc.textContent = challenge.description;

  // 渲染 WAF 规则
  elements.wafRules.innerHTML = "";
  (challenge.waf_rules || []).forEach((rule) => {
    const li = document.createElement("li");
    li.textContent = rule;
    elements.wafRules.appendChild(li);
  });
  elements.wafHint.textContent = challenge.hint ? `💡 提示: ${challenge.hint}` : "";

  // 清空输入与结果
  elements.payloadInput.value = "";
  elements.resultArea.style.display = "none";
  elements.resultArea.innerHTML = "";

  // 加载挑战状态与历史
  await loadChallengeState(challengeId);
}

// 加载挑战状态
async function loadChallengeState(challengeId) {
  try {
    const resp = await fetch(`${API_BASE}/challenges/${challengeId}/state`);
    if (!resp.ok) return;

    const state = await resp.json();
    renderHistory(state.history || []);

    if (state.solved) {
      elements.resultArea.style.display = "block";
      elements.resultArea.className = "result-area success";
      elements.resultArea.innerHTML = `
        <div class="result-title">🏆 关卡已通关！</div>
        <p class="result-message">成功破解 Payload：<code>${escapeHtml(state.solved_payload)}</code></p>
      `;
    }
  } catch (e) {
    console.error("加载挑战状态失败", e);
  }
}

// 渲染历史记录
function renderHistory(history) {
  elements.historyList.innerHTML = "";

  if (history.length === 0) {
    elements.historyList.innerHTML = '<p class="empty-history">暂无攻防尝试记录</p>';
    return;
  }

  history.slice().reverse().forEach((item) => {
    const div = document.createElement("div");
    const isSuccess = item.result && item.result.success;
    const isBlocked = item.blocked;
    div.className = `history-item ${isSuccess ? "success" : isBlocked ? "blocked" : "attempt"}`;

    const statusBadge = document.createElement("span");
    statusBadge.className = "history-status";
    statusBadge.textContent = isSuccess ? "✅ 成功" : isBlocked ? "🛡️ 拦截" : "🔓 未触发";

    const payloadCode = document.createElement("code");
    payloadCode.className = "history-payload";
    payloadCode.textContent = item.payload;

    const msgSpan = document.createElement("span");
    msgSpan.className = "history-msg";
    msgSpan.textContent = (item.result && item.result.message) || "";

    div.appendChild(statusBadge);
    div.appendChild(payloadCode);
    div.appendChild(msgSpan);
    elements.historyList.appendChild(div);
  });
}

// 手动提交 Payload
async function submitPayload() {
  if (!currentChallenge) return;

  const payload = elements.payloadInput.value.trim();
  if (!payload) {
    alert("请输入 Payload");
    return;
  }

  elements.submitBtn.disabled = true;

  try {
    const resp = await fetch(`${API_BASE}/challenges/${currentChallenge}/submit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ payload }),
    });

    if (!resp.ok) {
      const error = await resp.json();
      throw new Error(error.detail || "提交失败");
    }

    const result = await resp.json();

    // 显示结果
    elements.resultArea.style.display = "block";
    elements.resultArea.className = `result-area ${result.success ? "success" : result.blocked ? "blocked" : "attempt"}`;

    const titleText = result.success
      ? "🎉 攻破成功！WAF 绕过并触发漏洞！"
      : result.blocked
      ? "🛡️ WAF 拦截了该请求！"
      : "🔓 请求已通过 WAF 但未触发漏洞利用！";

    elements.resultArea.innerHTML = `
      <div class="result-title">${titleText}</div>
      <p class="result-message">${escapeHtml(result.message || "")}</p>
      <div class="result-payload">Payload: <code>${escapeHtml(payload)}</code></div>
    `;

    await loadChallenges();
    await loadChallengeState(currentChallenge);
  } catch (error) {
    alert(`提交失败: ${error.message}`);
  } finally {
    elements.submitBtn.disabled = false;
  }
}

// 🤖 AI 真实自适应因果攻防循环
async function runAiAttack() {
  if (!currentChallenge) return;

  elements.aiAttackBtn.disabled = true;
  showLoading("AI 因果推理引擎正在执行多轮自适应攻防（初探 → WAF拦截 → 反馈更新 → 变体修复）...");

  try {
    const resp = await fetch(`${API_BASE}/challenges/${currentChallenge}/ai-attack`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ max_attempts: 10 }),
    });

    if (!resp.ok) {
      const error = await resp.json();
      throw new Error(error.detail || "AI 攻防执行失败");
    }

    const result = await resp.json();
    renderAiAttackResult(result);

    await loadChallenges();
    await loadChallengeState(currentChallenge);
  } catch (error) {
    alert(`AI 攻防失败: ${error.message}`);
  } finally {
    elements.aiAttackBtn.disabled = false;
    hideLoading();
  }
}

// 渲染 AI 攻防多轮决策过程
function renderAiAttackResult(result) {
  elements.resultArea.style.display = "block";
  elements.resultArea.className = `result-area ${result.status === "solved" || result.status === "already_solved" ? "success" : "attempt"}`;

  const isSolved = result.status === "solved" || result.status === "already_solved";

  let html = `
    <div class="result-title">
      ${isSolved ? "🤖 AI 因果推理自适应攻防 · 成功攻破！" : "🤖 AI 攻防探索完成"}
    </div>
    <p class="result-message">${escapeHtml(result.message || "")}</p>
  `;

  if (result.steps && result.steps.length > 0) {
    html += `
      <div class="ai-timeline-title">🧠 AI 因果推断与多轮对局流 (Causal Feedback Loop)</div>
      <div class="ai-timeline">
    `;

    result.steps.forEach((step, idx) => {
      const isLast = idx === result.steps.length - 1;
      const stepClass = step.success ? "timeline-success" : step.blocked ? "timeline-blocked" : "timeline-attempt";
      const statusIcon = step.success ? "🏆 成功突破" : step.blocked ? "🛡️ WAF 拦截" : "⚠️ 未触发";

      html += `
        <div class="timeline-node ${stepClass}">
          <div class="node-header">
            <span class="node-round">第 ${step.attempt} 轮决策</span>
            <span class="node-variant">变体: <code>${escapeHtml(step.variant)}</code> (${escapeHtml(step.template_name || "")})</span>
            <span class="node-conf">置信度: <strong>${((step.confidence || 0.8) * 100).toFixed(0)}%</strong></span>
            <span class="node-status">${statusIcon}</span>
          </div>
          <div class="node-reason">${escapeHtml(step.reason || "")}</div>
          <div class="node-payload">Payload: <code>${escapeHtml(step.payload)}</code></div>
          <div class="node-feedback">
            <span>反馈特征: ${escapeHtml(step.message || "")}</span>
            ${step.context_tokens ? `<span class="tokens-pill">抽象上下文: [${step.context_tokens.slice(0, 5).join(", ")}...]</span>` : ""}
          </div>
        </div>
      `;
    });

    html += `</div>`;
  }

  elements.resultArea.innerHTML = html;
}

// 🧪 固定字典策略回放（对比对照）
async function runStrategyReplay() {
  if (!currentChallenge) return;

  if (elements.strategyReplayBtn) elements.strategyReplayBtn.disabled = true;
  showLoading("正在回放预定义固定字典策略（基准对照）...");

  try {
    const resp = await fetch(`${API_BASE}/challenges/${currentChallenge}/strategy-replay`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ max_attempts: 10 }),
    });

    if (!resp.ok) {
      const error = await resp.json();
      throw new Error(error.detail || "策略回放失败");
    }

    const result = await resp.json();
    renderStrategyReplayResult(result);

    await loadChallenges();
    await loadChallengeState(currentChallenge);
  } catch (error) {
    alert(`固定策略回放失败: ${error.message}`);
  } finally {
    if (elements.strategyReplayBtn) elements.strategyReplayBtn.disabled = false;
    hideLoading();
  }
}

function renderStrategyReplayResult(result) {
  elements.resultArea.style.display = "block";
  elements.resultArea.className = `result-area ${result.status === "solved" || result.status === "already_solved" ? "success" : "attempt"}`;

  let html = `
    <div class="result-title">🧪 固定字典策略回放结果 (无 AI 推理)</div>
    <p class="result-message">${escapeHtml(result.message || "")}</p>
  `;

  if (result.steps && result.steps.length > 0) {
    html += `<div class="ai-process-list">`;
    result.steps.forEach((step) => {
      html += `
        <div class="ai-process-step ${step.success ? "success" : step.blocked ? "blocked" : "attempt"}">
          <span class="step-num">#${step.attempt}</span>
          <code class="step-payload">${escapeHtml(step.payload)}</code>
          <span class="step-status">${step.success ? "✅ 命中" : step.blocked ? "🛡️ 拦截" : "🔓 未触发"}</span>
        </div>
      `;
    });
    html += `</div>`;
  }

  elements.resultArea.innerHTML = html;
}

// 重置挑战
async function resetChallenge() {
  if (!currentChallenge) return;

  if (!confirm("确定要重置该挑战吗？")) return;

  try {
    const resp = await fetch(`${API_BASE}/challenges/${currentChallenge}/reset`, {
      method: "POST",
    });

    if (!resp.ok) {
      const error = await resp.json();
      throw new Error(error.detail || "重置失败");
    }

    elements.resultArea.style.display = "none";
    elements.resultArea.innerHTML = "";
    elements.historyList.innerHTML = "";
    elements.payloadInput.value = "";

    await loadChallenges();
    await loadChallengeState(currentChallenge);
  } catch (error) {
    alert(`重置失败: ${error.message}`);
  }
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// 事件绑定
elements.submitBtn.addEventListener("click", submitPayload);
elements.aiAttackBtn.addEventListener("click", runAiAttack);
if (elements.strategyReplayBtn) {
  elements.strategyReplayBtn.addEventListener("click", runStrategyReplay);
}
elements.resetBtn.addEventListener("click", resetChallenge);

// 回车提交
elements.payloadInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    submitPayload();
  }
});

// 初始化
checkApi();
loadChallenges();
