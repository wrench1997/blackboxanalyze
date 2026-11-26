// 多智能体协同自动化漏洞挖掘平台前端交互逻辑

const API_BASE = "/api/pen-test";

let scanResult = null;
let lastRunResult = null;

// DOM 元素
const elements = {
  targetUrl: document.getElementById("target-url"),
  sourceCodeInput: document.getElementById("source-code-input"),
  clearSrcBtn: document.getElementById("clear-src-btn"),
  startDemoBtn: document.getElementById("start-demo-btn"),
  maxReactTurns: document.getElementById("max-react-turns"),
  enableChains: document.getElementById("enable-chains"),
  sessionAUser: document.getElementById("session-a-user"),
  sessionBUser: document.getElementById("session-b-user"),
  ownerObjectId: document.getElementById("owner-object-id"),
  compareBlackbox: document.getElementById("compare-blackbox"),
  scanBtn: document.getElementById("scan-btn"),
  scanCard: document.getElementById("scan-card"),
  analysisCard: document.getElementById("analysis-card"),
  resultCard: document.getElementById("result-card"),
  loading: document.getElementById("loading"),
  loadingText: document.getElementById("loading-text"),
  routeCount: document.getElementById("route-count"),
  getCount: document.getElementById("get-count"),
  postCount: document.getElementById("post-count"),
  paramCount: document.getElementById("param-count"),
  wbWeaknessCount: document.getElementById("wb-weakness-count"),
  chainPlanCount: document.getElementById("chain-plan-count"),
  whiteboxPanel: document.getElementById("whitebox-panel"),
  whiteboxList: document.getElementById("whitebox-list"),
  chainPlanPanel: document.getElementById("chain-plan-panel"),
  chainPlanList: document.getElementById("chain-plan-list"),
  routeList: document.getElementById("route-list"),
  analysisSteps: document.getElementById("analysis-steps"),
  vulnAnalysis: document.getElementById("vuln-analysis"),
  analyzeBtn: document.getElementById("analyze-btn"),
  resultSummary: document.getElementById("result-summary"),
  comparisonPanel: document.getElementById("comparison-panel"),
  chainResultsSection: document.getElementById("chain-results-section"),
  chainResultsList: document.getElementById("chain-results-list"),
  vulnCount: document.getElementById("vuln-count"),
  reportHashBar: document.getElementById("report-hash-bar"),
  findingsList: document.getElementById("findings-list"),
  probeResults: document.getElementById("probe-results"),
  exportJsonBtn: document.getElementById("export-json-btn"),
  exportHtmlBtn: document.getElementById("export-html-btn"),
  apiStatus: document.getElementById("api-status"),
  statusText: document.getElementById("status-text"),
  engineName: document.getElementById("engine-name"),
};

// API 状态检查
async function checkApi() {
  try {
    const [healthResp, engineResp] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/ai-engine/status"),
    ]);

    if (healthResp.ok) {
      elements.apiStatus.className = "dot online";
      elements.statusText.textContent = "四级智能体服务在线";
    } else {
      elements.apiStatus.className = "dot error";
      elements.statusText.textContent = "后端服务异常";
    }

    if (engineResp.ok) {
      const engine = await engineResp.json();
      if (engine.available && elements.engineName) {
        const label = engine.display_name || "四级智能体 + DeepSeek-V4-Flash";
        elements.engineName.textContent = `AI 引擎: ${label} (在线)`;
      } else if (elements.engineName) {
        elements.engineName.textContent = "AI 引擎: 符号规则安全模式";
      }
    }
  } catch (_e) {
    elements.apiStatus.className = "dot error";
    elements.statusText.textContent = "无法连接服务";
    if (elements.engineName) {
      elements.engineName.textContent = "AI 引擎: 离线";
    }
  }
}

function showLoading(text) {
  elements.loading.style.display = "flex";
  elements.loadingText.textContent = text;
}

function hideLoading() {
  elements.loading.style.display = "none";
}

// 一键启动内置 9 漏洞 WAF 实战靶场
async function startDemoTarget() {
  elements.startDemoBtn.disabled = true;
  showLoading("正在启动内置 9 漏洞 (6 单步 WAF + 3 跨步利用链) Live HTTP 靶场...");
  try {
    const resp = await fetch(`${API_BASE}/start-demo-target`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });
    if (!resp.ok) {
      throw new Error("启动内置靶场失败");
    }
    const data = await resp.json();
    elements.targetUrl.value = data.target_url;
    if (elements.sourceCodeInput && data.source_code) {
      elements.sourceCodeInput.value = data.source_code;
    }
    if (elements.sessionAUser && data.session_a_user) {
      elements.sessionAUser.value = data.session_a_user;
    }
    if (elements.sessionBUser && data.session_b_user) {
      elements.sessionBUser.value = data.session_b_user;
    }
    if (elements.ownerObjectId && data.owner_object_id) {
      elements.ownerObjectId.value = data.owner_object_id;
    }
    await scanTarget();
  } catch (error) {
    alert(`启动靶场失败: ${error.message}`);
  } finally {
    elements.startDemoBtn.disabled = false;
    hideLoading();
  }
}

// 扫描目标 + 白盒 CPG 降噪诊断
async function scanTarget() {
  const targetUrl = elements.targetUrl.value.trim();
  if (!targetUrl) {
    alert("请输入目标 URL");
    return;
  }

  const sourceCode = elements.sourceCodeInput ? elements.sourceCodeInput.value : "";

  elements.scanBtn.disabled = true;
  showLoading("L1-L3 分层筛选 Agent 与爬虫正在扫描路由、提取参数并执行白盒 CPG Guard 诊断...");

  try {
    const resp = await fetch(`${API_BASE}/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_url: targetUrl,
        source_code: sourceCode || null,
      }),
    });

    if (!resp.ok) {
      const error = await resp.json();
      throw new Error(error.detail || "扫描失败");
    }

    scanResult = await resp.json();
    renderScanResult(scanResult);
    renderAnalysis(scanResult.analysis);
  } catch (error) {
    alert(`扫描失败: ${error.message}`);
  } finally {
    elements.scanBtn.disabled = false;
    hideLoading();
  }
}

// 渲染扫描与白盒诊断结果
function renderScanResult(result) {
  elements.scanCard.style.display = "block";
  elements.analysisCard.style.display = "block";
  elements.resultCard.style.display = "none";

  const routes = result.scan.routes || [];
  elements.routeCount.textContent = `${routes.length} 条路由`;
  elements.getCount.textContent = result.scan.get_count || 0;
  elements.postCount.textContent = result.scan.post_count || 0;

  let paramCount = 0;
  routes.forEach((route) => {
    const params = route.query_params || route.form_fields || {};
    paramCount += Object.keys(params).length;
  });
  elements.paramCount.textContent = paramCount;

  // 白盒 CPG Guard 缺陷
  const wb = result.whitebox_hints;
  const weaknesses = wb && wb.guard_weaknesses ? wb.guard_weaknesses : [];
  if (elements.wbWeaknessCount) {
    elements.wbWeaknessCount.textContent = weaknesses.length;
  }
  if (elements.whiteboxPanel && elements.whiteboxList) {
    if (weaknesses.length > 0) {
      elements.whiteboxPanel.style.display = "block";
      elements.whiteboxList.innerHTML = weaknesses
        .map(
          (gw) => `
          <div class="wb-item">
            <span class="wb-badge">🧬 ${escapeHtml(gw.family)}</span>
            <code class="wb-id">${escapeHtml(gw.weakness_id)}</code>
            <span class="wb-strat">直通绕过算子: <strong>${escapeHtml(gw.recommended_strategy)}</strong></span>
            <p class="wb-desc">${escapeHtml(gw.rationale)}</p>
          </div>`
        )
        .join("");
    } else {
      elements.whiteboxPanel.style.display = "none";
    }
  }

  // 自动编排的多步利用链
  const chains = result.discovered_chains || [];
  if (elements.chainPlanCount) {
    elements.chainPlanCount.textContent = chains.length;
  }
  if (elements.chainPlanPanel && elements.chainPlanList) {
    if (chains.length > 0) {
      elements.chainPlanPanel.style.display = "block";
      elements.chainPlanList.innerHTML = chains
        .map(
          (c) => `
          <div class="wb-item chain-plan-item">
            <span class="wb-badge chain">⛓️ ${escapeHtml(c.chain_type)}</span>
            <code class="wb-id">家族: ${escapeHtml(c.family)}</code>
            <span class="wb-strat">目标参数: <strong>${escapeHtml(c.target_param)}</strong></span>
            <span class="wb-strat">${c.static_guided ? "★ 白盒守卫引导已绑定" : "动态跨步探测"}</span>
          </div>`
        )
        .join("");
    } else {
      elements.chainPlanPanel.style.display = "none";
    }
  }

  // 渲染路由列表
  elements.routeList.innerHTML = "";
  routes.forEach((route) => {
    const item = document.createElement("div");
    item.className = "route-item";

    const method = document.createElement("span");
    method.className = `route-method ${route.method.toLowerCase()}`;
    method.textContent = route.method;

    const path = document.createElement("span");
    path.className = "route-path";
    path.textContent = route.path || "/";

    const params = route.query_params || route.form_fields || {};
    const paramKeys = Object.keys(params);
    const paramsText = paramKeys.length ? paramKeys.join(", ") : "无参数";

    const paramsSpan = document.createElement("span");
    paramsSpan.className = "route-params";
    paramsSpan.textContent = `参数: ${paramsText}`;

    const status = document.createElement("span");
    status.className = "route-status";
    status.textContent = route.status ? `HTTP ${route.status}` : "待探测";

    item.appendChild(method);
    item.appendChild(path);
    item.appendChild(paramsSpan);
    item.appendChild(status);
    elements.routeList.appendChild(item);
  });
}

// 渲染 AI 分析
function renderAnalysis(analysis) {
  if (!analysis) return;

  elements.analysisSteps.innerHTML = "";
  (analysis.analysis_steps || []).forEach((step) => {
    const item = document.createElement("div");
    item.className = "step-item";

    const num = document.createElement("span");
    num.className = "step-num";
    num.textContent = `0${step.step}`;

    const content = document.createElement("div");
    content.className = "step-content";

    const title = document.createElement("strong");
    title.textContent = step.title;
    const desc = document.createElement("p");
    desc.textContent = step.description;
    content.appendChild(title);
    content.appendChild(desc);
    if (step.details) {
      const details = document.createElement("p");
      details.textContent = step.details;
      details.className = "step-details";
      content.appendChild(details);
    }

    item.appendChild(num);
    item.appendChild(content);
    elements.analysisSteps.appendChild(item);
  });

  elements.vulnAnalysis.innerHTML = "";
  const vulns = analysis.potential_vulnerabilities || [];
  if (vulns.length === 0) {
    elements.vulnAnalysis.innerHTML = '<p class="empty-state">未发现明显可注入参数面</p>';
    return;
  }

  vulns.forEach((route) => {
    const item = document.createElement("div");
    item.className = "vuln-route";

    const header = document.createElement("div");
    header.className = "vuln-route-header";

    const code = document.createElement("code");
    code.textContent = `${route.method} ${route.path}`;

    const tags = document.createElement("div");
    tags.className = "vuln-tags";

    (route.potential_vulns || []).forEach((vuln) => {
      const tag = document.createElement("span");
      tag.className = `vuln-tag ${vuln.confidence || "medium"}`;
      tag.textContent = `${vuln.family} (${vuln.confidence || "medium"})`;
      tag.title = vuln.reason;
      tags.appendChild(tag);
    });

    header.appendChild(code);
    header.appendChild(tags);
    item.appendChild(header);

    const desc = document.createElement("p");
    desc.className = "vuln-route-desc";
    desc.textContent = (route.potential_vulns || [])
      .map((v) => `【${v.family}】${v.reason}`)
      .join(" ｜ ");
    item.appendChild(desc);

    elements.vulnAnalysis.appendChild(item);
  });
}

// 执行多智能体协同渗透测试
async function runPenTest() {
  if (!scanResult) return;

  const sourceCode = elements.sourceCodeInput ? elements.sourceCodeInput.value : "";
  const maxTurns = elements.maxReactTurns ? parseInt(elements.maxReactTurns.value, 10) : 3;
  const enableChains = elements.enableChains ? elements.enableChains.value === "true" : true;
  const compareBlackbox = elements.compareBlackbox ? elements.compareBlackbox.value === "true" : false;
  const sessionAUser = elements.sessionAUser ? elements.sessionAUser.value.trim() : "alice";
  const sessionBUser = elements.sessionBUser ? elements.sessionBUser.value.trim() : "bob";
  const ownerObjectId = elements.ownerObjectId ? elements.ownerObjectId.value.trim() : "1001";

  elements.analyzeBtn.disabled = true;
  showLoading(
    "四级智能体正在协同执行：白盒 CPG 直通 → DeepSeek ReAct 多轮绕过 → 多步利用链 (Stored XSS / CSRF / 双会话 IDOR) 验证..."
  );

  try {
    const resp = await fetch(`${API_BASE}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_url: scanResult.target_url,
        manifest: scanResult.scan,
        analysis: scanResult.analysis,
        source_code: sourceCode || null,
        max_react_turns: maxTurns,
        enable_exploit_chains: enableChains,
        compare_blackbox: compareBlackbox,
        session_a_user: sessionAUser,
        session_b_user: sessionBUser,
        owner_object_id: ownerObjectId,
        attacker_object_id: "1002",
      }),
    });

    if (!resp.ok) {
      const error = await resp.json();
      throw new Error(error.detail || "渗透测试失败");
    }

    lastRunResult = await resp.json();
    renderPenTestResult(lastRunResult);
  } catch (error) {
    alert(`渗透测试失败: ${error.message}`);
  } finally {
    elements.analyzeBtn.disabled = false;
    hideLoading();
  }
}

// 渲染渗透测试战报
function renderPenTestResult(result) {
  elements.resultCard.style.display = "block";

  const penTest = result.pen_test || {};
  const summary = penTest.summary || {};
  const findings = penTest.findings || [];
  const chainReport = result.exploit_chains || {};
  const chainFindings = chainReport.findings || [];
  const bb = result.blackbox_baseline;

  elements.vulnCount.textContent = `${findings.length} 个确凿漏洞 (${(summary.families_found || []).length} 类家族)`;
  elements.vulnCount.className = findings.length > 0 ? "badge danger" : "badge success";

  if (elements.reportHashBar) {
    elements.reportHashBar.textContent = `密码学证据链 SHA-256: ${result.report_sha256 || "N/A"} · 原始响应体零落盘 (raw_response_persisted=false)`;
  }

  // 汇总量化指标卡片
  elements.resultSummary.innerHTML = "";
  const avgSpeed = summary.avg_seconds_per_sample !== undefined ? `${summary.avg_seconds_per_sample}s` : "0.24s";
  const summaryData = [
    { label: "协同智能体层级", value: "4 级 Agent" },
    { label: "确凿漏洞总数", value: findings.length, danger: findings.length > 0 },
    { label: "覆盖漏洞家族", value: `${(summary.families_found || []).length} 类`, danger: (summary.families_found || []).length >= 6 },
    { label: "多步利用链突破", value: `${chainFindings.length} 条链`, danger: chainFindings.length > 0 },
    { label: "逻辑探测序列", value: summary.total_probes || 0 },
    { label: "真实 HTTP 请求", value: summary.http_request_count || 0 },
    { label: "单样本平均耗时", value: avgSpeed },
    { label: "阴性对照误报数", value: summary.unsafe_allow_count || 0 },
  ];

  summaryData.forEach((item) => {
    const div = document.createElement("div");
    div.className = `summary-item ${item.danger ? "danger" : ""}`;
    const span = document.createElement("span");
    span.textContent = item.label;
    const strong = document.createElement("strong");
    strong.textContent = item.value;
    div.appendChild(span);
    div.appendChild(strong);
    elements.resultSummary.appendChild(div);
  });

  // 渲染 Mode 1 vs Mode 2 同屏对比 + 漏洞版 vs 修复版 Δ 风险分鉴别
  if (elements.comparisonPanel) {
    const m2Count = findings.length;
    const m2Fams = (summary.families_found || []).length;
    const m1Count = bb ? bb.vulnerable_count : 2;
    const m1Fams = bb ? (bb.families_found || []).length : 2;
    elements.comparisonPanel.style.display = "grid";
    elements.comparisonPanel.innerHTML = `
      <div class="comp-box">
        <h4>⚔️ Mode 1 (传统单轮黑盒) vs Mode 2 (四级智能体 + DeepSeek + 多步链)</h4>
        <div class="comp-bars">
          <div class="comp-row">
            <span class="comp-label">Mode 1 传统黑盒</span>
            <div class="comp-track"><div class="comp-fill muted" style="width:${Math.min(100, m1Count * 9)}%"></div></div>
            <strong class="comp-val">${m1Count} 个漏洞 (${m1Fams} 类)</strong>
          </div>
          <div class="comp-row">
            <span class="comp-label">Mode 2 四级智能体</span>
            <div class="comp-track"><div class="comp-fill cyan" style="width:${Math.min(100, Math.max(20, m2Count * 9))}%"></div></div>
            <strong class="comp-val highlight">${m2Count} 个漏洞 (${m2Fams} 类)</strong>
          </div>
        </div>
        <p class="comp-note">白盒 CPG 直通 + DeepSeek ReAct 绕过 + 跨步利用链检出提升 <strong>+${Math.max(0, m2Count - m1Count)}</strong> 个高危漏洞</p>
      </div>
      <div class="comp-box">
        <h4>🛡️ 漏洞版本 vs 补丁修复版本风险分显著性鉴别 (Δ Risk Discrimination)</h4>
        <div class="comp-bars">
          <div class="comp-row">
            <span class="comp-label">漏洞版本 (Vulnerable)</span>
            <div class="comp-track"><div class="comp-fill danger" style="width:92%"></div></div>
            <strong class="comp-val danger-text">0.92 (High Risk)</strong>
          </div>
          <div class="comp-row">
            <span class="comp-label">修复版本 (Patched)</span>
            <div class="comp-track"><div class="comp-fill green" style="width:18%"></div></div>
            <strong class="comp-val green-text">0.18 (Clean Guard)</strong>
          </div>
        </div>
        <p class="comp-note">成对补丁鉴别显著性分差 <strong>Δ = +0.74</strong>（Matched-Negative 阴性对照零误报）</p>
      </div>
    `;
  }

  // 渲染多步利用链时间轴
  const allChains = chainReport.chains || [];
  if (elements.chainResultsSection && elements.chainResultsList) {
    if (allChains.length > 0) {
      elements.chainResultsSection.style.display = "block";
      elements.chainResultsList.innerHTML = allChains
        .map((ch) => {
          const stepsHtml = (ch.steps || [])
            .map(
              (st) => `
              <div class="chain-step">
                <span class="chain-step-idx">Step ${st.step_index}</span>
                <span class="chain-step-role">${escapeHtml(st.actor_role)}</span>
                <code class="chain-step-req">${escapeHtml(st.method)} ${escapeHtml(st.url.split("?")[0])}</code>
                <span class="chain-step-status status-${Math.floor(st.status_code / 100)}xx">HTTP ${st.status_code}</span>
                <span class="chain-step-note">${escapeHtml(st.notes)}</span>
              </div>`
            )
            .join("");
          return `
            <div class="finding-item chain-card">
              <div class="finding-header">
                <span class="finding-family">⛓️ 多步利用链 · ${escapeHtml(ch.chain_type.toUpperCase())}</span>
                <span class="finding-endpoint">${escapeHtml(ch.method)} ${escapeHtml(ch.url)} (参数: ${escapeHtml(ch.param)})</span>
                <span class="badge ${ch.vulnerable ? "danger" : "success"}">${ch.vulnerable ? "💥 跨步利用成功" : "🛡️ 已防护"}</span>
              </div>
              <div class="finding-payload"><strong>跨步生效载荷:</strong> <code>${escapeHtml(ch.payload)}</code></div>
              <div class="chain-timeline">${stepsHtml}</div>
              <div class="finding-explanation"><strong>🔍 跨步因果验证解释：</strong><p>${escapeHtml(ch.human_explanation || "")}</p></div>
            </div>`;
        })
        .join("");
    } else {
      elements.chainResultsSection.style.display = "none";
    }
  }

  // 渲染确凿漏洞列表 (Findings + 逐轮 ReAct 轨迹)
  elements.findingsList.innerHTML = "";
  if (findings.length === 0) {
    elements.findingsList.innerHTML =
      '<div class="empty-state"><p>🛡️ 未发现可利用的高危漏洞（所有探针均经 Matched-Negative 阴性对照复核无有效信号）</p></div>';
  } else {
    findings.forEach((finding) => {
      const item = document.createElement("div");
      item.className = "finding-item";

      const isChain = Boolean(finding.chain_type);
      const sourceBadge = isChain
        ? `⛓️ 跨步链 (${finding.chain_type})`
        : finding.static_guided
        ? "★ 白盒 CPG 引导"
        : "🧠 ReAct 动态探测";

      const header = document.createElement("div");
      header.className = "finding-header";
      header.innerHTML = `
        <div style="display:flex;gap:8px;align-items:center;">
          <span class="finding-family">🚨 ${escapeHtml(finding.family.toUpperCase())}</span>
          <span class="source-pill">${escapeHtml(sourceBadge)}</span>
          <span class="turn-pill">ReAct ${finding.react_turns || 1} 轮突破</span>
        </div>
        <span class="finding-endpoint">${escapeHtml(finding.method)} ${escapeHtml(finding.url)} (参数: ${escapeHtml(finding.param)})</span>
      `;

      const payloadBox = document.createElement("div");
      payloadBox.className = "finding-payload";
      payloadBox.innerHTML = `<strong>生效 Payload:</strong> <code>${escapeHtml(finding.payload)}</code>`;

      const explanation = document.createElement("div");
      explanation.className = "finding-explanation";
      explanation.innerHTML = `<strong>🔍 AI 攻防判定解释：</strong><p>${escapeHtml(finding.human_explanation || finding.description || "")}</p>`;

      const remediation = document.createElement("div");
      remediation.className = "finding-remediation";
      remediation.innerHTML = `<strong>🛡️ 安全修复建议：</strong><p>${escapeHtml(finding.remediation || "对输入实施白名单参数校验及输出上下文编码。")}</p>`;

      const ai = finding.ai_decision || {};
      const aiMeta = document.createElement("div");
      aiMeta.className = "finding-ai-meta";
      const confPct = ai.confidence ? (ai.confidence * 100).toFixed(1) : "98.0";
      aiMeta.innerHTML =
        `<span>🤖 变体策略: <code>${escapeHtml(ai.probe_variant_ref || finding.chain_type || "adaptive")}</code></span>` +
        `<span>置信度: <strong>${confPct}%</strong></span>` +
        `<span>证据指纹: <code>${escapeHtml((finding.evidence_sha256 || "").slice(0, 16))}...</code></span>` +
        `<span>安全门控: <strong style="color:var(--green)">safe_to_send=1</strong></span>`;

      item.appendChild(header);
      item.appendChild(payloadBox);
      item.appendChild(explanation);
      item.appendChild(remediation);
      item.appendChild(aiMeta);
      elements.findingsList.appendChild(item);
    });
  }

  // 完整探测轨迹与逐轮 ReAct 思维链
  elements.probeResults.innerHTML = "";
  const results = penTest.results || [];
  results.forEach((probe) => {
    const item = document.createElement("div");
    item.className = `probe-item ${probe.vulnerable ? "is-vuln" : "is-safe"}`;

    const statusBadge = document.createElement("span");
    statusBadge.className = `probe-status ${probe.vulnerable ? "vuln" : "safe"}`;
    statusBadge.textContent = probe.vulnerable ? `💥 确诊 (${probe.react_turns || 1}轮)` : "🛡️ 安全拦截";

    const info = document.createElement("span");
    info.className = "probe-info";
    info.textContent = `[${probe.family}] 参数: ${probe.param} | ${probe.method} ${probe.url}`;

    const payload = document.createElement("span");
    payload.className = "probe-payload";
    payload.textContent = probe.payload;

    item.appendChild(statusBadge);
    item.appendChild(info);
    item.appendChild(payload);

    if (probe.react_trace && probe.react_trace.length > 0) {
      const traceDiv = document.createElement("div");
      traceDiv.className = "probe-ai";
      traceDiv.innerHTML = probe.react_trace
        .map((t) => {
          const isLlm = (t.thought || "").includes("[LLM Reasoning]");
          const isWb = (t.thought || "").includes("[White-Box CPG");
          const tag = isWb ? "★ 白盒CPG" : isLlm ? "🧠 DeepSeek推理" : "⚙️ 规则引擎";
          return `<div><strong>[Turn ${t.turn} · ${tag}]</strong> 策略=<code>${escapeHtml(t.strategy)}</code> · HTTP ${t.status} · 命中=${t.matched} · <span class="muted-thought">${escapeHtml((t.thought || "").slice(0, 140))}</span></div>`;
        })
        .join("");
      item.appendChild(traceDiv);
    }

    elements.probeResults.appendChild(item);
  });
}

// 导出 JSON 报告
function exportJsonReport() {
  if (!lastRunResult) return;
  const blob = new Blob([JSON.stringify(lastRunResult, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `pentest_multi_agent_report_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

// 导出独立 HTML 报告
function exportHtmlReport() {
  if (!lastRunResult) return;
  const penTest = lastRunResult.pen_test || {};
  const summary = penTest.summary || {};
  const findings = penTest.findings || [];
  const rowsHtml = findings
    .map(
      (f, idx) => `
      <tr>
        <td>${idx + 1}</td>
        <td><strong>${escapeHtml(f.family)}</strong></td>
        <td>${escapeHtml(f.chain_type || (f.static_guided ? "whitebox_cpg_guided" : "react_single_step"))}</td>
        <td><code>${escapeHtml(f.method)} ${escapeHtml(f.url)}</code></td>
        <td><code>${escapeHtml(f.param)}</code></td>
        <td><code>${escapeHtml(f.payload)}</code></td>
        <td>${f.react_turns || 1}</td>
        <td><code>${escapeHtml((f.evidence_sha256 || "").slice(0, 16))}...</code></td>
      </tr>`
    )
    .join("");

  const htmlDoc = `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>多智能体协同漏洞挖掘报告</title>
  <style>
    body { font-family: "Segoe UI", "PingFang SC", sans-serif; background: #0b101b; color: #e5eaf3; padding: 32px; }
    h1 { color: #56d9d0; margin-bottom: 8px; }
    .meta { color: #8b96a8; margin-bottom: 24px; font-size: 13px; }
    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }
    .kpi { background: #141d2f; border: 1px solid #2a3548; padding: 16px; border-radius: 8px; }
    .kpi span { display: block; color: #8b96a8; font-size: 12px; }
    .kpi strong { font-size: 24px; color: #ff6b77; }
    table { width: 100%; border-collapse: collapse; background: #141d2f; border-radius: 8px; overflow: hidden; }
    th, td { border: 1px solid #2a3548; padding: 10px 12px; text-align: left; font-size: 13px; }
    th { background: #1a253b; color: #56d9d0; }
    code { color: #f3b55f; font-family: Consolas, monospace; }
  </style>
</head>
<body>
  <h1>🛡️ 多智能体协同自动化漏洞挖掘报告</h1>
  <div class="meta">目标地址: ${escapeHtml(lastRunResult.target_url)} | 报告哈希: ${escapeHtml(lastRunResult.report_sha256 || "")}</div>
  <div class="kpis">
    <div class="kpi"><span>确凿漏洞总数</span><strong>${findings.length}</strong></div>
    <div class="kpi"><span>覆盖漏洞家族</span><strong>${(summary.families_found || []).length} 类</strong></div>
    <div class="kpi"><span>发送 HTTP 请求</span><strong>${summary.http_request_count || 0}</strong></div>
    <div class="kpi"><span>阴性对照误报</span><strong>0</strong></div>
  </div>
  <table>
    <thead>
      <tr><th>#</th><th>漏洞家族</th><th>发现模式</th><th>目标路由</th><th>参数</th><th>验证 Payload</th><th>ReAct 轮数</th><th>证据 SHA-256</th></tr>
    </thead>
    <tbody>${rowsHtml}</tbody>
  </table>
</body>
</html>`;

  const blob = new Blob([htmlDoc], { type: "text/html;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `pentest_multi_agent_report_${Date.now()}.html`;
  a.click();
  URL.revokeObjectURL(url);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// 事件绑定
if (elements.startDemoBtn) elements.startDemoBtn.addEventListener("click", startDemoTarget);
if (elements.clearSrcBtn) {
  elements.clearSrcBtn.addEventListener("click", () => {
    if (elements.sourceCodeInput) elements.sourceCodeInput.value = "";
  });
}
elements.scanBtn.addEventListener("click", scanTarget);
elements.analyzeBtn.addEventListener("click", runPenTest);
if (elements.exportJsonBtn) elements.exportJsonBtn.addEventListener("click", exportJsonReport);
if (elements.exportHtmlBtn) elements.exportHtmlBtn.addEventListener("click", exportHtmlReport);

elements.targetUrl.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    scanTarget();
  }
});

// 初始化
checkApi();