const state = {
  meta: null,
  tasks: [],
  currentTaskId: null,
  currentDetail: null,
  blindMode: true,
  diffMode: false,
  manualScored: false,
  viewMode: "annotate", // 'annotate' | 'stats'
  preference: null,
  dimensions: { A: {}, B: {} },
};

const $ = (id) => document.getElementById(id);

function showToast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.className = "toast show" + (isError ? " error" : "");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => { el.className = "toast"; }, 3600);
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); detail = j.detail || JSON.stringify(j); } catch {}
    throw new Error(detail);
  }
  return res.json();
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderCodeLines(code) {
  if (!code || !code.trim()) return "";
  return code.split("\n").map((line, i) =>
    `<div class="code-line"><span class="ln">${i + 1}</span><span>${escapeHtml(line)}</span></div>`
  ).join("");
}

function renderMarkdownSafe(text) {
  if (!text) return "";
  const parts = String(text).split(/(```[\s\S]*?```)/g);
  return parts.map((part) => {
    if (part.startsWith("```") && part.endsWith("```")) {
      const inner = part.slice(3, -3).replace(/^[a-zA-Z0-9_+-]*\n/, "");
      return `<pre class="md-code">${escapeHtml(inner)}</pre>`;
    }
    let safe = escapeHtml(part);
    safe = safe.replace(/`([^`\n]+)`/g, '<code class="md-inline">$1</code>');
    safe = safe.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
    return safe
      .split(/\n{2,}/)
      .map((p) => `<p>${p.replace(/\n/g, "<br/>")}</p>`)
      .join("");
  }).join("");
}

function renderResponses() {
  const t = state.currentDetail?.task;
  if (!t) return;
  if (!state.diffMode) {
    $("resp-a-body").innerHTML = renderMarkdownSafe(t.response_a);
    $("resp-b-body").innerHTML = renderMarkdownSafe(t.response_b);
    return;
  }
  const linesA = String(t.response_a).split("\n");
  const linesB = String(t.response_b).split("\n");
  const setA = new Set(linesA);
  const setB = new Set(linesB);
  $("resp-a-body").innerHTML = linesA
    .map((l) => `<div class="diff-line ${setB.has(l) ? "" : "unique-a"}">${escapeHtml(l) || " "}</div>`)
    .join("");
  $("resp-b-body").innerHTML = linesB
    .map((l) => `<div class="diff-line ${setA.has(l) ? "" : "unique-b"}">${escapeHtml(l) || " "}</div>`)
    .join("");
}

function setDimensionScore(side, key, val, markManual = true) {
  if (markManual) state.manualScored = true;
  state.dimensions[side][key] = val;
  const valEl = $(`val-${side}-${key}`);
  if (valEl) valEl.textContent = String(val);
  document.querySelectorAll(`.score-pill[data-side="${side}"][data-key="${key}"]`).forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.v) === val);
  });
  updateRewardDisplay(side);
}

function applyPreset(side, val, markManual = true) {
  for (const d of state.meta.reward_dimensions || []) {
    setDimensionScore(side, d.key, val, markManual);
  }
}

function initRubrics() {
  const dims = state.meta.reward_dimensions || [];
  state.manualScored = false;
  for (const side of ["A", "B"]) {
    const container = $(`rubric-${side.toLowerCase()}`);
    container.innerHTML = "";
    state.dimensions[side] = {};
    for (const d of dims) {
      state.dimensions[side][d.key] = 3;
      const div = document.createElement("div");
      div.className = "rubric-item";
      div.title = d.desc;
      const pillsHtml = [1, 2, 3, 4, 5]
        .map((v) => `<button type="button" class="score-pill${v === 3 ? " active" : ""}" data-side="${side}" data-key="${d.key}" data-v="${v}">${v}</button>`)
        .join("");
      div.innerHTML = `
        <label><span>${escapeHtml(d.label)}</span><b id="val-${side}-${d.key}">3</b></label>
        <div class="score-pills">${pillsHtml}</div>
      `;
      div.querySelectorAll(".score-pill").forEach((btn) => {
        btn.addEventListener("click", () => setDimensionScore(side, d.key, Number(btn.dataset.v), true));
      });
      container.appendChild(div);
    }
    updateRewardDisplay(side);
  }
}

function computeAvgReward(side) {
  const vals = Object.values(state.dimensions[side] || {});
  if (!vals.length) return 3.0;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

function updateRewardDisplay(side) {
  const avg = computeAvgReward(side);
  $(`reward-${side.toLowerCase()}-val`).textContent = avg.toFixed(2);
}

function populateSelects() {
  const types = state.meta.task_types || {};
  const rules = state.meta.invariants || [];

  for (const selId of ["filter-type", "new-type", "ro-type", "export-type"]) {
    const sel = $(selId);
    const keepFirst = selId !== "new-type" && selId !== "ro-type";
    if (!keepFirst) sel.innerHTML = "";
    for (const [k, v] of Object.entries(types)) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = v.label;
      sel.appendChild(opt);
    }
  }

  for (const selId of ["filter-rule", "ann-rule", "new-rule", "ro-rule"]) {
    const sel = $(selId);
    if (selId !== "filter-rule") sel.innerHTML = "";
    for (const r of rules) {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = `${r.id} · ${r.name}`;
      sel.appendChild(opt);
    }
  }
}

async function loadTasks(selectFirst = false) {
  const params = new URLSearchParams();
  const status = $("filter-status").value;
  const type = $("filter-type").value;
  const rule = $("filter-rule").value;
  const search = $("filter-search").value.trim();
  if (status && status !== "all") params.set("status", status);
  if (type && type !== "all") params.set("task_type", type);
  if (rule && rule !== "all") params.set("rule_id", rule);
  if (search) params.set("search", search);

  const data = await api(`/api/rlhf/tasks?${params.toString()}`);
  state.tasks = data.tasks || [];
  $("queue-count").textContent = `队列: ${state.tasks.length} / 总计 ${data.total}`;
  renderTaskList();

  if (state.tasks.length === 0) {
    state.currentTaskId = null;
    $("task-workspace").style.display = "none";
    $("empty-state").style.display = "block";
    return;
  }

  $("empty-state").style.display = "none";
  if (selectFirst || !state.tasks.some((t) => t.task_id === state.currentTaskId)) {
    await selectTask(state.tasks[0].task_id);
  }
}

function renderTaskList() {
  const list = $("task-list");
  list.innerHTML = "";
  for (const t of state.tasks) {
    const item = document.createElement("div");
    item.className = "task-item" + (t.task_id === state.currentTaskId ? " selected" : "");
    const typeLabel = state.meta.task_types[t.task_type]?.label || t.task_type;
    item.innerHTML = `
      <div class="task-item-top">
        <span class="badge ${t.status}">${t.status === "annotated" ? "已标注" : "待标注"}</span>
        <span class="badge rule">${escapeHtml(t.rule_id)}</span>
      </div>
      <div class="task-title">${escapeHtml(t.title)}</div>
      <div style="font-size:11px;color:var(--muted);margin-top:3px">${escapeHtml(typeLabel)}</div>
    `;
    item.addEventListener("click", () => selectTask(t.task_id));
    list.appendChild(item);
  }
}

async function selectTask(taskId) {
  state.currentTaskId = taskId;
  renderTaskList();
  const detail = await api(`/api/rlhf/tasks/${encodeURIComponent(taskId)}`);
  state.currentDetail = detail;
  const t = detail.task;

  $("task-workspace").style.display = "block";
  $("ws-status").textContent = t.status === "annotated" ? "已标注" : "待标注";
  $("ws-status").className = `badge ${t.status}`;
  $("ws-type").textContent = state.meta.task_types[t.task_type]?.label || t.task_type;
  $("ws-rule").textContent = t.rule_id;
  $("ws-lang").textContent = t.language;
  $("ws-split").textContent = t.split || "auto";
  $("ws-origin").textContent = `来源: ${t.source_origin}`;
  $("verifier-result").style.display = "none";
  $("ws-title").textContent = t.title;
  $("ws-prompt").textContent = t.prompt;

  const codeWrap = $("ws-code-wrap");
  if (t.context_code && t.context_code.trim()) {
    codeWrap.style.display = "block";
    codeWrap.innerHTML = renderCodeLines(t.context_code);
  } else {
    codeWrap.style.display = "none";
  }

  const cpg = t.cpg_evidence || {};
  if (Object.keys(cpg).length > 0) {
    $("ws-cpg-details").style.display = "block";
    $("ws-cpg").textContent = JSON.stringify(cpg, null, 2);
  } else {
    $("ws-cpg-details").style.display = "none";
  }

  renderResponses();
  updateBlindBadges();
  updateProgressBar();
  runAutoVerifierPills(taskId);

  // Reset or restore latest annotation
  const latest = (detail.annotations || [])[0];
  if (latest) {
    initRubrics();
    setPreference(latest.preference, false);
    $("ann-margin").value = String(latest.margin || 2);
    $("ann-rule").value = latest.verified_rule_id || t.rule_id;
    $("ann-gold").value = latest.gold_override || "";
    $("ann-critique").value = latest.critique || "";
    $("ann-hallucination").checked = Boolean(latest.hallucination_flag);
    $("ann-history-hint").textContent = `已有 ${detail.annotations.length} 条标注记录 · 最新 SHA256: ${latest.record_sha256.slice(0, 12)}...`;
    for (const side of ["A", "B"]) {
      const savedDims = latest.dimensions?.[side] || {};
      for (const d of state.meta.reward_dimensions) {
        setDimensionScore(side, d.key, savedDims[d.key] ?? 3, true);
      }
    }
  } else {
    initRubrics();
    setPreference(null, false);
    $("ann-margin").value = "2";
    $("ann-rule").value = t.rule_id;
    $("ann-gold").value = "";
    $("ann-critique").value = "";
    $("ann-hallucination").checked = false;
    $("ann-history-hint").textContent = "尚未标注 · 点击「选 A / 选 B」或 1-5 分按钮即可快速打分";
  }
}

function updateProgressBar() {
  const idx = state.tasks.findIndex((t) => t.task_id === state.currentTaskId);
  const total = state.tasks.length;
  const annotatedCount = state.tasks.filter((t) => t.status === "annotated").length;
  const pct = total ? Math.round((annotatedCount / total) * 100) : 0;
  $("ws-progress-text").textContent = `当前第 ${idx + 1}/${total} 条 · 本队列已标 ${annotatedCount} (${pct}%)`;
  $("ws-progress-fill").style.width = `${pct}%`;
}

async function runAutoVerifierPills(taskId) {
  $("vpills-a").innerHTML = "";
  $("vpills-b").innerHTML = "";
  try {
    const res = await api(`/api/rlhf/tasks/${encodeURIComponent(taskId)}/verify`, { method: "POST" });
    if (state.currentTaskId !== taskId) return;
    for (const side of ["A", "B"]) {
      const r = res[side];
      const box = $(`vpills-${side.toLowerCase()}`);
      const pills = (r.checks || []).map((c) =>
        `<span class="vpill ${c.passed ? "ok" : "bad"}" title="${escapeHtml(c.detail)}">${c.passed ? "✅" : "❌"} ${escapeHtml(c.name)}</span>`
      );
      pills.push(`<span class="vpill">~${r.estimated_tokens} tok</span>`);
      box.innerHTML = pills.join("");
    }
  } catch {}
}

function updateBlindBadges() {
  const t = state.currentDetail?.task;
  if (!t) return;
  $("model-a-badge").textContent = state.blindMode ? "盲测隐藏" : t.model_a;
  $("model-b-badge").textContent = state.blindMode ? "盲测隐藏" : t.model_b;
}

function setPreference(pref, autoSuggestScores = true) {
  state.preference = pref;
  document.querySelectorAll(".pref-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.pref === pref);
  });
  const cardA = $("card-a");
  const cardB = $("card-b");
  cardA.classList.remove("chosen", "rejected");
  cardB.classList.remove("chosen", "rejected");
  if (pref === "A_BETTER") {
    cardA.classList.add("chosen");
    cardB.classList.add("rejected");
    if (autoSuggestScores && !state.manualScored) {
      applyPreset("A", 4, false);
      applyPreset("B", 2, false);
    }
  } else if (pref === "B_BETTER") {
    cardB.classList.add("chosen");
    cardA.classList.add("rejected");
    if (autoSuggestScores && !state.manualScored) {
      applyPreset("B", 4, false);
      applyPreset("A", 2, false);
    }
  } else if (pref === "TIE_BOTH_GOOD" && autoSuggestScores && !state.manualScored) {
    applyPreset("A", 4, false);
    applyPreset("B", 4, false);
  } else if (pref === "BOTH_BAD" && autoSuggestScores && !state.manualScored) {
    applyPreset("A", 1, false);
    applyPreset("B", 1, false);
  }
}

async function submitCurrentAnnotation() {
  if (!state.currentTaskId) return;
  if (!state.preference) {
    showToast("请先选择 DPO 偏好裁决（快捷键 1 / 2 / 3 / 4）", true);
    return;
  }
  const payload = {
    annotator: $("annotator-input").value.trim() || "security-auditor",
    mode: "dpo_rlhf",
    preference: state.preference,
    margin: Number($("ann-margin").value),
    gold_override: $("ann-gold").value,
    reward_a: Number(computeAvgReward("A").toFixed(2)),
    reward_b: Number(computeAvgReward("B").toFixed(2)),
    dimensions: state.dimensions,
    verified_rule_id: $("ann-rule").value,
    critique: $("ann-critique").value,
    hallucination_flag: $("ann-hallucination").checked,
  };

  try {
    const res = await api(`/api/rlhf/tasks/${encodeURIComponent(state.currentTaskId)}/annotate`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    showToast(`标注已保存 (SHA256: ${res.record_sha256.slice(0, 12)}...)`);
    await loadTasks(true);
  } catch (err) {
    showToast(`提交失败: ${err.message}`, true);
  }
}

async function loadStats() {
  const s = await api("/api/rlhf/stats");
  $("stats-cards").innerHTML = `
    <div class="stat-card"><b>${s.total_tasks}</b><span>总标注任务</span></div>
    <div class="stat-card"><b>${s.annotated_tasks}</b><span>已完成标注</span></div>
    <div class="stat-card"><b>${s.completion_rate}%</b><span>完成率</span></div>
    <div class="stat-card"><b>${s.avg_reward_a} / ${s.avg_reward_b}</b><span>A / B 平均 Reward</span></div>
    <div class="stat-card"><b>${s.hallucination_reports}</b><span>幻觉拦截标记</span></div>
  `;

  const lbBody = $("leaderboard-table").querySelector("tbody");
  lbBody.innerHTML = "";
  for (const [model, rec] of Object.entries(s.model_leaderboard || {})) {
    const total = rec.wins + rec.losses + rec.ties;
    const rate = total ? ((rec.wins / total) * 100).toFixed(1) + "%" : "-";
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(model)}</td><td>${rec.wins}</td><td>${rec.losses}</td><td>${rec.ties}</td><td><b>${rate}</b></td>`;
    lbBody.appendChild(tr);
  }

  const typeBody = $("type-table").querySelector("tbody");
  typeBody.innerHTML = "";
  for (const row of s.by_task_type || []) {
    const label = state.meta.task_types[row.task_type]?.label || row.task_type;
    const rate = row.total ? ((row.annotated / row.total) * 100).toFixed(1) + "%" : "0%";
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(label)}</td><td>${row.total}</td><td>${row.annotated}</td><td>${rate}</td>`;
    typeBody.appendChild(tr);
  }

  const ruleBox = $("rule-coverage");
  ruleBox.innerHTML = (s.by_rule_id || [])
    .map((r) => `<span class="badge rule" style="padding:4px 10px;font-size:12px">${escapeHtml(r.rule_id)}: ${r.count}</span>`)
    .join("");

  const [qa, iaa] = await Promise.all([api("/api/rlhf/qa"), api("/api/rlhf/iaa")]);
  const biasWarn = qa.length_bias_warning ? " ⚠️ 长度偏差过大" : " ✅ 正常";
  $("qa-cards").innerHTML = `
    <div class="stat-card"><b>${qa.avg_prompt_tokens} / ${qa.avg_chosen_tokens} / ${qa.avg_rejected_tokens}</b><span>Prompt/Chosen/Rej 均 Token</span></div>
    <div class="stat-card"><b>${qa.length_bias_ratio}x${biasWarn}</b><span>Chosen/Rejected 长度比</span></div>
    <div class="stat-card"><b>${qa.over_max_seq_len_count}</b><span>超 ${qa.max_seq_len} Token 样本</span></div>
    <div class="stat-card"><b>${qa.split_counts?.train || 0} / ${qa.split_counts?.val || 0} / ${qa.split_counts?.holdout || 0}</b><span>Train / Val / Holdout</span></div>
    <div class="stat-card"><b>${iaa.cohens_kappa ?? "-"} (${iaa.raw_agreement ?? "-"}%)</b><span>IAA Kappa / 一致率</span></div>
  `;
  const dis = iaa.disagreements || [];
  $("iaa-disagreements").innerHTML = dis.length
    ? `⚠️ 发现 <b>${dis.length}</b> 条多人标注分歧待仲裁: ` + dis.map((d) => `<span class="badge pending">${escapeHtml(d.task_id)}</span>`).join(" ")
    : "✅ 当前无多人标注分歧（或尚未开启多人交叉盲标）。";
}

function openModal(id) { $(id).classList.add("open"); }
function closeModal(id) { $(id).classList.remove("open"); }
window.closeModal = closeModal;

function buildExportQuery() {
  const fmt = $("export-format").value;
  const tt = $("export-type").value;
  const sp = $("export-split").value;
  const mm = $("export-margin").value;
  const sys = $("export-sys").checked ? "true" : "false";
  return `format=${encodeURIComponent(fmt)}&task_type=${encodeURIComponent(tt)}&split=${encodeURIComponent(sp)}&min_margin=${encodeURIComponent(mm)}&include_system_prompt=${sys}`;
}

async function refreshExportPreview() {
  const data = await api(`/api/rlhf/export?${buildExportQuery()}`);
  $("export-meta").textContent = `格式: ${data.format} · 去重后可导出样本: ${data.count} · SHA256: ${data.dataset_sha256}`;
  $("export-lf-info").textContent = JSON.stringify(data.llamafactory_dataset_info || {}, null, 2);
  $("export-preview").textContent = data.jsonl || "(暂无符合筛选条件的已标注数据)";
}

function navigateQueue(delta) {
  if (!state.tasks.length) return;
  const idx = state.tasks.findIndex((t) => t.task_id === state.currentTaskId);
  const nextIdx = Math.max(0, Math.min(state.tasks.length - 1, idx + delta));
  if (nextIdx !== idx) selectTask(state.tasks[nextIdx].task_id);
}

async function boot() {
  state.meta = await api("/api/rlhf/meta");
  populateSelects();
  initRubrics();

  // Filters
  for (const id of ["filter-status", "filter-type", "filter-rule"]) {
    $(id).addEventListener("change", () => loadTasks(true));
  }
  $("filter-search").addEventListener("input", () => loadTasks(true));

  // Preference buttons
  document.querySelectorAll(".pref-btn").forEach((btn) => {
    btn.addEventListener("click", () => setPreference(btn.dataset.pref));
  });

  $("btn-submit").addEventListener("click", submitCurrentAnnotation);

  $("btn-blind-toggle").addEventListener("click", () => {
    state.blindMode = !state.blindMode;
    $("btn-blind-toggle").textContent = `盲测 A/B: ${state.blindMode ? "开" : "关"}`;
    $("btn-blind-toggle").classList.toggle("active", state.blindMode);
    updateBlindBadges();
  });

  $("btn-diff-toggle").addEventListener("click", () => {
    state.diffMode = !state.diffMode;
    $("btn-diff-toggle").classList.toggle("active", state.diffMode);
    renderResponses();
  });

  $("btn-prev-task").addEventListener("click", () => navigateQueue(-1));
  $("btn-next-task").addEventListener("click", () => navigateQueue(1));

  document.querySelectorAll(".quick-choose").forEach((btn) => {
    btn.addEventListener("click", () => setPreference(btn.dataset.choose));
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.side, Number(btn.dataset.preset), true));
  });

  $("btn-view-toggle").addEventListener("click", async () => {
    state.viewMode = state.viewMode === "annotate" ? "stats" : "annotate";
    $("annotate-view").style.display = state.viewMode === "annotate" ? "block" : "none";
    $("stats-view").style.display = state.viewMode === "stats" ? "block" : "none";
    $("btn-view-toggle").textContent = state.viewMode === "annotate" ? "数据看板" : "返回标注";
    if (state.viewMode === "stats") await loadStats();
  });

  const importSeeds = async () => {
    try {
      const res = await api("/api/rlhf/import/project-seeds", { method: "POST" });
      showToast(`已导入 ${res.inserted} 条项目种子任务（跳过重复 ${res.skipped} 条）`);
      await loadTasks(true);
    } catch (err) {
      showToast(`导入失败: ${err.message}`, true);
    }
  };
  $("btn-seed-import").addEventListener("click", importSeeds);
  $("btn-empty-seed").addEventListener("click", importSeeds);

  $("btn-rollout-modal").addEventListener("click", () => openModal("modal-rollout"));
  $("btn-run-rollout").addEventListener("click", async () => {
    try {
      showToast("正在调用模型采样生成 A/B 候选...");
      const res = await api("/api/rlhf/rollout", {
        method: "POST",
        body: JSON.stringify({
          endpoint: $("ro-endpoint").value.trim(),
          model: $("ro-model").value.trim(),
          api_key: $("ro-apikey").value.trim(),
          title: $("ro-title").value.trim() || "在线采样对比任务",
          task_type: $("ro-type").value,
          rule_id: $("ro-rule").value,
          language: $("ro-lang").value.trim() || "python",
          prompt: $("ro-prompt").value.trim(),
          context_code: $("ro-code").value,
          temperature_a: Number($("ro-ta").value || 0.2),
          temperature_b: Number($("ro-tb").value || 0.8),
        }),
      });
      closeModal("modal-rollout");
      showToast(`采样完成，已创建任务 ${res.task_id}`);
      await loadTasks(true);
    } catch (err) {
      showToast(`采样失败: ${err.message}`, true);
    }
  });

  $("btn-run-verifier").addEventListener("click", async () => {
    if (!state.currentTaskId) return;
    try {
      const res = await api(`/api/rlhf/tasks/${encodeURIComponent(state.currentTaskId)}/verify`, { method: "POST" });
      const box = $("verifier-result");
      box.style.display = "block";
      const fmtSide = (label, r) =>
        `[${label}] 通过=${r.passed} | 得分=${r.score} | ~${r.estimated_tokens} tokens\n` +
        r.checks.map((c) => `  ${c.passed ? "✅" : "❌"} ${c.name}: ${c.detail}`).join("\n");
      box.textContent = fmtSide("候选 A", res.A) + "\n\n" + fmtSide("候选 B", res.B);
    } catch (err) {
      showToast(`Verifier 运行失败: ${err.message}`, true);
    }
  });

  $("btn-new-task").addEventListener("click", () => openModal("modal-import"));
  $("btn-create-task").addEventListener("click", async () => {
    try {
      await api("/api/rlhf/tasks", {
        method: "POST",
        body: JSON.stringify({
          title: $("new-title").value.trim(),
          task_type: $("new-type").value,
          rule_id: $("new-rule").value,
          language: $("new-lang").value.trim() || "python",
          prompt: $("new-prompt").value.trim(),
          context_code: $("new-code").value,
          response_a: $("new-resp-a").value.trim(),
          response_b: $("new-resp-b").value.trim(),
          model_a: $("new-model-a").value.trim() || "Model-A",
          model_b: $("new-model-b").value.trim() || "Model-B",
        }),
      });
      closeModal("modal-import");
      showToast("任务创建成功");
      await loadTasks(true);
    } catch (err) {
      showToast(`创建失败: ${err.message}`, true);
    }
  });

  $("btn-import-jsonl").addEventListener("click", async () => {
    try {
      const res = await api("/api/rlhf/import/jsonl", {
        method: "POST",
        body: JSON.stringify({ content: $("jsonl-input").value }),
      });
      closeModal("modal-import");
      showToast(`批量导入 ${res.inserted} 条任务`);
      await loadTasks(true);
    } catch (err) {
      showToast(`导入失败: ${err.message}`, true);
    }
  });

  $("btn-export-modal").addEventListener("click", async () => {
    openModal("modal-export");
    await refreshExportPreview();
  });
  $("btn-preview-export").addEventListener("click", refreshExportPreview);
  for (const id of ["export-format", "export-type", "export-split", "export-margin", "export-sys"]) {
    $(id).addEventListener("change", refreshExportPreview);
  }
  $("btn-download-export").addEventListener("click", () => {
    window.location.href = `/api/rlhf/export?${buildExportQuery()}&file_format=jsonl&download=1`;
  });
  $("btn-download-parquet").addEventListener("click", () => {
    window.location.href = `/api/rlhf/export?${buildExportQuery()}&file_format=parquet&download=1`;
  });

  // Keyboard shortcuts (ignored when typing in input/textarea)
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (e.ctrlKey && e.key === "Enter") {
      e.preventDefault();
      submitCurrentAnnotation();
      return;
    }
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "1") setPreference("A_BETTER");
    else if (e.key === "2") setPreference("B_BETTER");
    else if (e.key === "3") setPreference("TIE_BOTH_GOOD");
    else if (e.key === "4") setPreference("BOTH_BAD");
    else if (e.key === "j" || e.key === "J") navigateQueue(1);
    else if (e.key === "k" || e.key === "K") navigateQueue(-1);
  });

  await loadTasks(true);
}

boot().catch((err) => showToast(`初始化失败: ${err.message}`, true));
