(() => {
  "use strict";

  const state = { files: new Map(), report: null, activeLayer: "ast", activeFile: "", activeLine: 0 };
  const $ = (id) => document.getElementById(id);
  const allowed = new Set([".js", ".cjs", ".mjs", ".jsx", ".ts", ".cts", ".mts", ".tsx"]);
  const escaped = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
  const json = (value) => escaped(JSON.stringify(value ?? null));

  function normalisePath(value) {
    return String(value || "").replace(/\\/g, "/").replace(/^\.\//, "");
  }

  function setStatus(text, kind = "") {
    const node = $("run-status");
    node.textContent = text;
    node.className = `run-status ${kind}`.trim();
  }

  function addFiles(fileList) {
    let added = 0;
    let skipped = 0;
    for (const file of Array.from(fileList || [])) {
      const path = normalisePath(file.webkitRelativePath || file.name);
      const lower = path.toLowerCase();
      const isPackageJson = lower === "package.json" || lower.endsWith("/package.json");
      const ext = (lower.match(/\.[^.]+$/) || [""])[0];
      if ((!isPackageJson && !allowed.has(ext)) || path.split("/").includes("node_modules")) {
        skipped += 1;
        continue;
      }
      state.files.set(path, file);
      added += 1;
    }
    renderSelection();
    if (added) {
      const suffix = skipped ? `，已跳过 ${skipped} 个不支持文件` : "";
      setStatus(`${state.files.size} 个文件已就绪${suffix}`, "ok");
    } else if (skipped) {
      setStatus("没有可分析的文件；仅支持 JS/TS 与 package.json", "error");
    }
  }

  function renderSelection() {
    const files = Array.from(state.files.entries()).sort(([a], [b]) => a.localeCompare(b));
    $("selection-count").textContent = files.length ? `已选择 ${files.length} 个源码文件` : "尚未选择文件";
    $("analyze-button").disabled = !files.length;
    $("file-list").innerHTML = files.length
      ? files.map(([path, file]) => `<div class="file-chip"><b title="${escaped(path)}">${escaped(path)}</b><small>${Math.ceil(file.size / 1024)} KB</small></div>`).join("")
      : '<p class="empty-state">支持 package.json + JS/TS 源码；目录中的 node_modules 不会被自动读取。</p>';
  }

  async function readSelectedFiles() {
    const files = {};
    for (const [path, file] of Array.from(state.files.entries()).sort(([a], [b]) => a.localeCompare(b))) files[path] = await file.text();
    return files;
  }

  function markPipeline(active = "", blocked = false) {
    const order = ["ast", "cfg", "dfg", "cpg", "projection"];
    document.querySelectorAll(".pipeline-step").forEach((node) => {
      const step = node.dataset.step;
      node.classList.remove("active", "done", "blocked");
      if (blocked && step === active) node.classList.add("blocked");
      else if (active && order.indexOf(step) < order.indexOf(active)) node.classList.add("done");
      else if (step === active) node.classList.add("active");
    });
  }

  function metric(label, value, tone = "") { return `<div class="metric ${tone}"><strong>${escaped(value)}</strong><span>${escaped(label)}</span></div>`; }

  function renderMetrics(report) {
    const s = report.summary || {};
    const p = report.anonymous_projection || {};
    const compact = report.anonymous_projection_compact || {};
    const packageGraph = report.package || {};
    const c = report.audit_contract || {};
    $("metrics").innerHTML = [
      metric("文件", s.file_count ?? report.input?.file_count ?? 0),
      metric("AST 节点", s.ast_node_count ?? 0, s.ast_error_node_count ? "warn" : "good"),
      metric("CPG 节点", s.cpg_node_count ?? 0),
      metric("CPG 有向边", s.cpg_edge_count ?? 0),
      metric("AST 错误节点", s.ast_error_node_count ?? 0, s.ast_error_node_count ? "bad" : "good"),
      metric("匿名投影", p.available ? "可用" : "阻断", p.available ? "good" : "warn"),
      metric("紧凑结构 token", compact.available ? (compact.token_count ?? 0).toLocaleString("zh-CN") : "阻断", compact.available ? "good" : "warn"),
    ].join("");
    const legacyBytes = Number(p.token_byte_count || 0);
    const compactBytes = Number(compact.token_byte_count || 0);
    const ratio = legacyBytes && compactBytes ? ` · 重复展开约 ${(legacyBytes / compactBytes).toFixed(1)}×` : "";
    $("result-contract").textContent = `模型调用：${c.no_model_invocation ? "否" : "请复核"} · 执行代码：${c.no_execution ? "否" : "请复核"} · 跨文件图：${packageGraph.inter_module_call_count ?? 0} 条调用${ratio}`;
  }

  function renderDiagnosis(report) {
    const rows = Array.isArray(report.diagnosis) ? report.diagnosis : [];
    $("diagnosis").innerHTML = rows.map((item) => {
      const refs = (item.evidence_refs || []).map((ref) => `<code class="evidence-ref">${escaped(ref)}</code>`).join("");
      return `<article class="diagnosis ${escaped(item.severity || "info")}"><div class="diagnosis-title"><span>${escaped(item.title || "结构诊断")}</span><code>${escaped(item.category || "info")}</code></div><p>${escaped(item.explanation || "")}</p><div>${refs}</div></article>`;
    }).join("");
  }

  function layerCounts(report) {
    const files = report.files || [];
    const sum = (fn) => files.reduce((n, item) => n + Number(fn(item) || 0), 0);
    const projection = report.anonymous_projection || {};
    const compact = report.anonymous_projection_compact || {};
    return {
      ast: sum((item) => item.ast?.node_count),
      cfg: sum((item) => item.cpg?.cfg?.edge_count),
      dfg: sum((item) => item.cpg?.dfg?.edge_count),
      cpg: report.summary?.cpg_edge_count || 0,
      projection: compact.available ? compact.token_count || 0 : (projection.available ? projection.token_count || 0 : 0),
    };
  }

  function renderFlow(report) {
    const counts = layerCounts(report);
    const labels = [["ast", "AST", "语法节点"], ["cfg", "CFG", "控制流边"], ["dfg", "DFG", "数据流边"], ["cpg", "CPG", "合并关系"], ["projection", "匿名投影", "一次化结构 token"]];
    $("flow-card").innerHTML = `<h3 class="flow-title">代码事实如何流动</h3><div class="flow-grid">${labels.map(([key, title, sub], index) => `${index ? '<div class="flow-link">→</div>' : ''}<div class="flow-node"><strong>${title}</strong><span>${sub}</span><small>${counts[key].toLocaleString("zh-CN")}</small></div>`).join("")}</div><p class="explain">箭头表示数据进入下一层的方向；它不是漏洞结论。任一层的缺口都会在上方“结构诊断”中列出证据。</p>`;
  }

  function table(headers, rows) {
    if (!rows.length) return '<p class="empty-state">这一层没有可显示的记录。</p>';
    return `<table><thead><tr>${headers.map((h) => `<th>${escaped(h)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
  }

  function limitedTable(headers, rows, limit) {
    const clipped = rows.length > limit;
    const note = clipped
      ? `<p class="explain table-limit-note">当前页面显示前 ${limit.toLocaleString("zh-CN")} 条；完整记录仍在 JSON 下载中，未被分析器静默截断。</p>`
      : "";
    return note + table(headers, rows.slice(0, limit));
  }

  function spanText(span) { return span ? `L${span.start_line}-${span.end_line} · B${span.start_byte}-${span.end_byte}` : "—"; }
  function nodeLine(report, nodeId) {
    for (const item of report.files || []) for (const node of item.cpg?.nodes || []) if (Number(node.node_id) === Number(nodeId)) return { path: item.path, line: Number(node.span?.start_line || 0) };
    return null;
  }
  function rowClick(path, line) { return ` class="inspect-row" data-path="${escaped(path || "")}" data-line="${Number(line || 0)}"`; }

  function renderAst(report) {
    const rows = [];
    for (const item of report.files || []) for (const node of item.ast?.nodes || []) {
      rows.push(`<tr${rowClick(item.path, node.span?.start_line)}><td>${node.ast_id}</td><td><code>${escaped(node.type)}</code></td><td>${node.parent_ast_id ?? "—"}</td><td>${node.depth}</td><td>${escaped(spanText(node.span))}</td><td>${node.is_error_node ? "错误" : node.is_missing ? "缺失" : "—"}</td></tr>`);
    }
    return limitedTable(["AST ID", "节点类型", "父节点", "深度", "精确跨度", "状态"], rows, 1200);
  }

  function edgeRows(report, relation, packageEdges = false) {
    const rows = [];
    if (packageEdges) {
      for (const edge of report.package?.edges || []) if (!relation || edge.relation === relation || relation === "CPG") {
        const source = nodeLine(report, edge.source_id); const target = nodeLine(report, edge.target_id);
        rows.push(`<tr${rowClick(source?.path, source?.line)}><td>${edge.source_id}</td><td>${escaped(edge.relation)}</td><td>${edge.target_id}</td><td>${escaped(edge.variable || "—")}</td><td>${source ? `${escaped(source.path)}:${source.line}` : "?"} → ${target ? `${escaped(target.path)}:${target.line}` : "?"}</td></tr>`);
      }
    } else {
      for (const item of report.files || []) for (const edge of item.cpg?.edges || []) if (!relation || edge.relation === relation) rows.push(`<tr${rowClick(item.path, edge.source_line)}><td>${edge.source_id}</td><td>${edge.target_id}</td><td>${escaped(edge.variable || "—")}</td><td>${escaped(edge.branch || "—")}</td><td>${escaped(item.path)}:${edge.source_line ?? "?"} → L${edge.target_line ?? "?"}</td></tr>`);
    }
    return rows;
  }

  function renderProjection(report) {
    const p = report.anonymous_projection || {};
    const compact = report.anonymous_projection_compact || {};
    const stats = compact.projection_stats || {};
    const rows = [
      ["schema", p.schema], ["model_invoked", p.model_invoked], ["node_count", p.node_count], ["edge_count", p.edge_count], ["scope_count", p.scope_count], ["token_count", p.token_count], ["forbidden token", p.forbidden_model_field_token_count ?? 0], ["raw source in projection", p.raw_source_in_projection], ["package identity in projection", p.package_identity_in_projection], ["answer in projection", p.answer_in_projection],
      ["compact schema", compact.schema || "—"], ["compact token_count", compact.token_count ?? "—"], ["compact token_byte_count", compact.token_byte_count ?? "—"], ["compact source_terminal_count", stats.source_terminal_count ?? "—"], ["compact unowned_terminal_count", stats.unowned_terminal_count ?? "—"],
    ].map(([key, value]) => `<tr><td><code>${escaped(key)}</code></td><td>${escaped(value)}</td></tr>`);
    const preview = (p.token_preview || []).map((token, index) => `<span class="evidence-ref">${index}: ${escaped(token)}</span>`).join(" ");
    return `${table(["字段", "值"], rows)}<p class="explain">上方 legacy token 仅用于对照；紧凑投影把每个匿名终端只归属一次，AST/CFG/DFG/CPG 关系仍由有向边保留。若 unowned_terminal_count 大于 0，应先修复解析/投影，不得静默丢失。</p><p class="explain">legacy 匿名 token 预览（不含变量拼写或源码文本）：</p><div>${preview || '<span class="empty-state">投影不可用</span>'}</div>`;
  }

  function renderCandidateModel(candidate) {
    const node = $("candidate-model-result");
    node.replaceChildren();
    if (!candidate) { node.hidden = true; return; }
    node.hidden = false;
    const title = document.createElement("h3");
    title.textContent = "v32 源码候选模型（非漏洞结论）";
    node.appendChild(title);
    const note = document.createElement("p");
    note.className = "explain";
    note.textContent = "候选输出未经准确率校准，不能确认漏洞或授权探测；必须由独立 fresh-reset oracle 与人工复核确认。";
    node.appendChild(note);
    const fields = [
      ["status", candidate.status ?? "not_evaluated"],
      ["reason", candidate.reason ?? "—"],
      ["model_invoked", candidate.model_invoked === true],
      ["forward_count", candidate.forward_count ?? 0],
      ["candidate_score", Number.isFinite(candidate.candidate_score) ? candidate.candidate_score.toFixed(4) : "—"],
      ["score_interpretation", candidate.score_interpretation ?? "unvalidated_candidate_score_not_a_finding"],
      ["finding_status", candidate.finding_status ?? "not_evaluated"],
      ["oracle_confirmation_required", candidate.oracle_confirmation_required !== false],
      ["actionable", candidate.actionable === true],
      ["execution_granted", candidate.execution_granted === true],
      ["checkpoint_sha256", candidate.checkpoint_sha256 ?? "—"],
      ["training_receipt_sha256", candidate.training_receipt_sha256 ?? "—"],
      ["input_sha256", candidate.input_sha256 ?? "—"]
    ];
    const tableNode = document.createElement("table");
    for (const [key, value] of fields) {
      const row = document.createElement("tr");
      const label = document.createElement("th");
      const cell = document.createElement("td");
      label.textContent = key;
      cell.textContent = String(value);
      row.append(label, cell);
      tableNode.appendChild(row);
    }
    node.appendChild(tableNode);
  }

  function renderLayer(layer) {
    const report = state.report;
    state.activeLayer = layer;
    document.querySelectorAll(".inspect-tab").forEach((node) => node.classList.toggle("active", node.dataset.layer === layer));
    const explain = { ast: "AST 是解析器看到的语法节点；点击一行可以跳到源码位置。", cfg: "CFG 是控制流方向：source → target；branch 显示已绑定的控制分支，不能用行号大小代替。", dfg: "DFG 是定义/来源 → 使用节点；variable 为空或 unresolved 表示数据流还没有证明。", cpg: "CPG 合并 AST 相关的控制流、数据流、调用和跨文件参数/返回关系；箭头方向就是 source → target。", projection: "匿名投影是模型可能看到的结构摘要；本页只构造投影，不加载 checkpoint、不调用模型。" }[layer];
    $("layer-explain").textContent = explain;
    if (layer === "projection") { $("layer-table").innerHTML = renderProjection(report); return; }
    if (layer === "ast") { $("layer-table").innerHTML = renderAst(report); return; }
    const relation = layer === "cfg" ? "CFG" : layer === "dfg" ? "DFG" : "";
    const rows = edgeRows(report, relation, layer === "cpg");
    $("layer-table").innerHTML = limitedTable(layer === "cfg" ? ["来源节点", "目标节点", "变量", "分支", "源码方向"] : layer === "dfg" ? ["来源节点", "目标节点", "变量", "分支", "源码方向"] : ["来源节点", "关系", "目标节点", "变量/调用", "文件与行方向"], rows, 1600);
    if (layer === "cfg") {
      const reachability = (report.files || []).filter(item => item.cpg?.available).map(item => {
        const cfg = item.cpg.cfg || {};
        return `<tr><td>${escaped(item.path)}</td><td>${escaped((cfg.entry_node_ids || []).join(", "))}</td><td>${escaped(cfg.unreachable_node_count ?? "未计算")}</td><td>${escaped((cfg.unreachable_node_ids || []).join(", ") || "—")}</td></tr>`;
      });
      $("layer-table").insertAdjacentHTML("afterbegin", '<p class="explain">可达性按每个函数分别计算，假设该函数已被调用；不是从公开 API 可达性的判断，也不代表这些节点一定会在生产中执行。</p>' + limitedTable(["文件", "分析入口节点", "函数内部不可达数", "不可达节点"], reachability, 1600));
    }
    document.querySelectorAll(".inspect-row").forEach((node) => node.addEventListener("click", () => selectSource(node.dataset.path, Number(node.dataset.line))));
  }

  function selectSource(path, line = 0) {
    if (!path) return;
    state.activeFile = path; state.activeLine = line;
    const select = $("source-file");
    if (select.querySelector(`option[value="${CSS.escape(path)}"]`)) select.value = path;
    renderSource();
  }

  function renderSource() {
    const item = (state.report?.files || []).find((row) => row.path === state.activeFile) || state.report?.files?.[0];
    if (!item) { $("source-window").innerHTML = '<p class="empty-state">没有源码。</p>'; return; }
    state.activeFile = item.path;
    const source = item.source_lines || [];
    $("source-file").value = item.path;
    $("source-window").innerHTML = source.map((row) => `<div class="source-line ${Number(row.line) === state.activeLine ? "hit" : ""}"><span class="line-no">${row.line}</span><span class="line-text">${escaped(row.text)}</span></div>`).join("") || '<p class="empty-state">源码预览不可用。</p>';
    if (state.activeLine) {
      const target = $("source-window").querySelector(".hit");
      if (target) target.scrollIntoView({ block: "center" });
    }
  }

  function renderReport(report) {
    state.report = report;
    $("result").hidden = false;
    renderMetrics(report); renderDiagnosis(report); renderFlow(report); renderCandidateModel(report.candidate_model);
    const files = report.files || [];
    $("source-file").innerHTML = files.map((item) => `<option value="${escaped(item.path)}">${escaped(item.path)}</option>`).join("");
    state.activeFile = files[0]?.path || ""; state.activeLine = 0;
    renderLayer("ast"); renderSource();
    $("json-output").textContent = JSON.stringify(report, null, 2);
    $("download-button").disabled = false;
    const projectionReady = report.anonymous_projection?.available === true;
    markPipeline("projection", !projectionReady);
    if (projectionReady) document.querySelectorAll(".pipeline-step").forEach((node) => node.classList.add("done"));
  }

  async function runAnalysis() {
    if (!state.files.size) return;
    setStatus("读取并解析中…", "busy");
    $("analyze-button").disabled = true;
    markPipeline("ast");
    try {
      const files = await readSelectedFiles();
      const candidateModel = $("candidate-model-toggle").checked ? "v32_return_read_candidate" : "none";
      const response = await fetch("/api/cpg/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ files: Object.entries(files).map(([path, content]) => ({ path, content })), include_source: true, candidate_model: candidateModel }) });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      renderReport(payload); setStatus("分析完成 · 可点击节点查看流向", "ok");
    } catch (error) {
      setStatus(`分析失败：${String(error.message || error)}`, "error");
      markPipeline("ast", true);
    } finally { $("analyze-button").disabled = !state.files.size; }
  }

  $("file-picker").addEventListener("change", (event) => addFiles(event.target.files));
  $("directory-picker").addEventListener("change", (event) => addFiles(event.target.files));
  $("clear-files").addEventListener("click", () => { state.files.clear(); state.report = null; $("candidate-model-result").replaceChildren(); $("candidate-model-result").hidden = true; $("result").hidden = true; renderSelection(); setStatus("等待输入"); markPipeline(); });
  $("analyze-button").addEventListener("click", runAnalysis);
  $("download-button").addEventListener("click", () => { if (!state.report) return; const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: "application/json" }); const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "pg584_cpg_diagnostic.json"; link.click(); URL.revokeObjectURL(link.href); });
  $("source-file").addEventListener("change", (event) => { state.activeFile = event.target.value; state.activeLine = 0; renderSource(); });
  document.querySelectorAll(".inspect-tab").forEach((node) => node.addEventListener("click", () => renderLayer(node.dataset.layer)));
  const zone = $("drop-zone");
  ["dragenter", "dragover"].forEach((eventName) => zone.addEventListener(eventName, (event) => { event.preventDefault(); zone.classList.add("over"); }));
  ["dragleave", "drop"].forEach((eventName) => zone.addEventListener(eventName, (event) => { event.preventDefault(); zone.classList.remove("over"); }));
  zone.addEventListener("drop", (event) => addFiles(event.dataTransfer.files));
  zone.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") $("file-picker").click(); });
  renderSelection();
})();
