/* PG-581-INFER workbench: full blind-eval detail for researchers. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  let state = { lane: "d2", rows: [], sort: { key: null, dir: 1 }, sel: null, detail: null, overview: null };

  async function get(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(url + " -> " + r.status);
    return r.json();
  }
  async function post(url, body) {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(url + " -> " + r.status);
    return r.json();
  }
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function badge(text, cls) { return '<span class="badge ' + cls + '">' + esc(text) + "</span>"; }
  function statusBadge(s) {
    if (s === "scored") return badge("scored", "ok");
    if (s === "scored_noisy") return badge("scored_noisy", "warn");
    if (!s || s === "predicted") return badge("predicted", "dim");
    return badge(s, "bad");
  }

  async function init() {
    loadLogicRepair();
    $("logic-repair-refresh").addEventListener("click", loadLogicRepair);
    window.setInterval(() => { if (!document.hidden) loadLogicRepair(); }, 5000);
    state.overview = await get("/api/infer/overview");
    renderLineage();
    document.querySelectorAll("#lanetabs button").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#lanetabs button").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.lane = b.dataset.lane;
        state.sel = null;
        loadTargets();
      });
    });
    $("statusfilter").addEventListener("change", renderTable);
    $("search").addEventListener("input", renderTable);
    await loadTargets();
    await loadVerdicts();
  }

  async function loadLogicRepair() {
    try {
      const r = await get("/api/infer/logic-repair");
      const b = r.behavior_label_completion || {};
      const freshCount = Number(b.behavior_observation_count ?? b.independent_verified_count ?? 0);
      const freshTotal = Number(b.pair_count || 293);
      const freshCoverage = b.behavior_observation_coverage == null ?
        (freshTotal > 0 ? freshCount / freshTotal : 0) : Number(b.behavior_observation_coverage);
      const coverage = (freshCoverage * 100).toFixed(2) + "%（" + freshCount + "/" + freshTotal + "）";
      $("logic-repair-status").textContent = "状态：" + r.status +
        " · 真实数据训练：" + (r.trained ? "已运行" : "未运行") +
        " · 独立 holdout：" + (r.holdout ? JSON.stringify(r.holdout) : "未评测") +
        " · 新鲜双侧行为证据：" + coverage +
        " · 可编码：" + (b.model_compatible_pair_count == null ? "未检查" : b.model_compatible_pair_count) +
        " · 待补证据：" + (b.review_queue_count == null ? "未生成" : b.review_queue_count);
      $("logic-repair-architecture").textContent = r.architecture.join(" → ");
      const names = {position_order_sensitive:"顺序敏感性",behavior_pair_fit:"样例对训练检查",checkpoint_inference:"检查点实际推理"};
      const d = r.diagnostic_training || {};
      const diagnostic = d.iterations ? "诊断训练已运行：" + d.device + "、" + d.pairs + " 对样例、" + d.iterations + " 步，loss " + Number(d.initial_loss).toFixed(4) + " → " + Number(d.final_loss).toFixed(4) + "。 " : "";
      const behavior = b.training_ready ? "真实库训练门：通过" : "真实库训练门：阻断（unknown/兼容性不足）";
      const queue = b.independent_pending_count == null ? "" : "；独立证据待补：" + b.independent_pending_count + " 对（处理 " + (b.independent_processed_count || 0) + "/293）";
      const codeCoverage = b.code_behavior_annotation_coverage == null ? "未运行" :
        (Number(b.code_behavior_annotation_coverage) * 100).toFixed(2) + "%（" + (b.code_behavior_annotation_count || 0) + "/" + (b.pair_count || 0) + "）";
      const codeGate = b.code_behavior_annotation_gate ? "通过" : "阻断";
      const sourceCoverage = b.source_behavior_witness_coverage == null ? "未运行" :
        (Number(b.source_behavior_witness_coverage) * 100).toFixed(2) + "%（" + (b.source_behavior_witness_count || 0) + "/" + (b.pair_count || 0) + "）";
      $("logic-repair-checks").textContent = "独立双侧行为核验：" + (b.independent_verified_count || 0) + "/293；已处理 " + (b.independent_processed_count || 0) + "/293；待补 " + (b.independent_pending_count ?? 293) + "。模型输入：匿名算子、分支和绑定关系。历史诊断：" + diagnostic + behavior + queue + "；代码级双侧 witness：" + codeCoverage + "，门：" + codeGate +
        "；旧版可信标签：" + sourceCoverage + "；当前行为桥接：" + freshCount + "/" + freshTotal + "，状态 " + (b.behavior_observation_status || r.status || "未运行") +
        "；" + Object.entries(r.checks || {}).map(([k,v]) => (names[k] || k)+"："+(v === true ? "通过" : String(v))).join("；") + "。" + r.legacy_note;
    } catch (e) {
      $("logic-repair-status").textContent = "实验状态读取失败：" + e.message;
    }
  }

  function renderLineage() {
    const o = state.overview;
    const parts = [
      "PG543 dist(100可测,98CVE)",
      "PG544 D2盲测(" + (o.lanes.d2.counts ? o.lanes.d2.counts.predicted_targets : "?") + "目标)",
      "PG545 CCMR(" + (o.lanes.ccmr.counts ? o.lanes.ccmr.counts.predicted_targets : "?") + "目标)",
      "PG580 挖矿(" + o.mining.counts.clean + "/400,label精度" + o.mining.label_precision + ")",
      "裁决" + o.verdicts.count + "条(" + (o.verdicts.head_sha || "-") + ")",
    ];
    $("lineage").textContent = parts.join("  →  ");
    const cards = [
      ["D2 Top-1(干净)", metric(o.lanes.d2.metrics, "json5/top1_tolerant_clean_diff_only")],
      ["D2 Top-5(干净)", metric(o.lanes.d2.metrics, "json5/top5_tolerant_clean_diff_only")],
      ["CCMR Top-1", metric(o.lanes.ccmr.metrics, "A1/top1_tolerant")],
      ["CCMR Top-5", metric(o.lanes.ccmr.metrics, "A1/top5_tolerant")],
      ["D2 paired", metric(o.lanes.d2.metrics, "paired_vuln_above_fixed_rate")],
      ["挖矿clean", o.mining.counts.clean + "/" + o.mining.counts.target],
    ];
    $("cards").innerHTML = cards.map(([k, v]) => '<div class="infer-card"><b>' + esc(fmt(v)) + "</b><span>" + esc(k) + "</span></div>").join("");
    const ev = [];
    for (const [lane, spec] of Object.entries(o.lanes)) {
      const e = spec.evidence || {};
      ev.push("<div><b>" + esc(lane) + "</b> " + esc(spec.title || "") +
        "<br>checkpoints: <code>" + esc(JSON.stringify(e.checkpoint_sha256 || {})) + "</code>" +
        "<br>forbidden_opened: <code>" + esc(JSON.stringify(e.forbidden_paths_opened || [])) + "</code>" +
        "<br>doc: " + esc(spec.status || "") + " shas=" + esc(JSON.stringify(spec.shas || {})) + "</div>");
    }
    $("evidence").innerHTML = ev.join("") +
      "<div style='margin-top:6px'>模型输入为封闭词表/浮点事件流（单测证明包名·版本·CVE进不去）；预测冻结落盘后才建真值；audit mismatch以各lane报告为准。</div>";
  }
  function metric(m, k) { return m && m[k] != null ? m[k] : null; }
  function fmt(v) {
    if (v == null) return "-";
    if (typeof v === "number") return (Math.round(v * 1000) / 10) + "%";
    return String(v);
  }

  async function loadTargets() {
    const data = await get("/api/infer/targets?lane=" + state.lane);
    state.rows = data.targets;
    const statuses = [...new Set(state.rows.map((r) => r.status || "predicted"))].sort();
    $("statusfilter").innerHTML = '<option value="">全部</option>' + statuses.map((s) => '<option>' + esc(s) + "</option>").join("");
    renderTable();
  }

  function columns() {
    if (state.lane === "mine") return ["target_id", "cve_id", "package", "removed_lines", "changed_files", "regex_candidates", "audit_verdict"];
    return ["target_id", "cve_id", "package", "candidate_count", "status", "top1", "top5"];
  }
  function cell(r, k) {
    if (k === "status") return statusBadge(r.status);
    if (k === "top1" || k === "top5") {
      const f = r.per_fold || {};
      const first = f[Object.keys(f).sort()[0]];
      if (!first) return '<span class="badge dim">-</span>';
      const v = first[k === "top1" ? "top1_tolerant" : "top5_tolerant"];
      return v ? badge("hit", "ok") : badge("miss", "");
    }
    if (k === "audit_verdict") {
      if (!r.audit_verdict) return '<span class="badge dim">unsampled</span>';
      const cls = r.audit_verdict === "excellent" || r.audit_verdict === "ok" ? "ok" : (r.audit_verdict === "noisy" ? "bad" : "warn");
      return badge(r.audit_verdict, cls);
    }
    return esc(r[k]);
  }

  function filtered() {
    const q = $("search").value.trim().toLowerCase();
    const st = $("statusfilter").value;
    let rows = state.rows.filter((r) => (!st || (r.status || "predicted") === st) &&
      (!q || (r.cve_id + " " + r.package).toLowerCase().includes(q)));
    const { key, dir } = state.sort;
    if (key) rows = [...rows].sort((a, b) => {
      const x = a[key], y = b[key];
      if (x == null) return 1; if (y == null) return -1;
      return (x < y ? -1 : x > y ? 1 : 0) * dir;
    });
    return rows;
  }

  function renderTable() {
    const cols = columns();
    $("thead").innerHTML = cols.map((c) => "<th data-k='" + c + "'>" + esc(c) + "</th>").join("");
    document.querySelectorAll("#thead th").forEach((th) => th.addEventListener("click", () => {
      const k = th.dataset.k;
      if (state.sort.key === k) state.sort.dir *= -1; else state.sort = { key: k, dir: 1 };
      renderTable();
    }));
    const rows = filtered();
    $("count").textContent = rows.length + "/" + state.rows.length;
    $("tbody").innerHTML = rows.map((r) =>
      "<tr class='row" + (state.sel === r.target_id ? " sel" : "") + "' data-id='" + esc(r.target_id) + "'>" +
      cols.map((c) => "<td>" + cell(r, c) + "</td>").join("") + "</tr>").join("");
    document.querySelectorAll("#tbody tr").forEach((tr) => tr.addEventListener("click", () => selectTarget(tr.dataset.id)));
  }

  async function selectTarget(id) {
    state.sel = id;
    renderTable();
    const d = await get("/api/infer/target/" + state.lane + "/" + id);
    state.detail = d;
    renderDetail(d);
  }

  function topListHTML(items, truth, slug, root) {
    return items.map((it, i) => {
      const hit = truthHit(it, truth);
      return "<div class='topitem' data-file='" + esc(it.file) + "' data-line='" + it.line + "'>" +
        "<span class='rank'>#" + (i + 1) + "</span>" +
        "<span class='mono'>" + esc(it.file) + ":" + it.line + "</span>" +
        (hit ? badge("truth±3", "ok") : "") +
        "<span class='score'>" + Number(it.score).toFixed(3) + "</span></div>";
    }).join("");
  }
  function truthHit(it, truth) {
    const ls = (truth || {})[it.file];
    return !!ls && ls.some((t) => Math.abs(t - it.line) <= 3);
  }

  function renderDetail(d) {
    let html = "";
    if (state.lane === "mine") {
      const p = d.pair;
      html += "<h3>" + esc(p.cve_id) + " · " + esc(p.package) + "</h3>" +
        "<div>脆弱 <b>" + esc(p.vulnerable_version) + "</b> → 修复 <b>" + esc(p.fixed_version) + "</b> · " +
        "removed " + p.removed_lines + "行 / " + p.changed_files + "文件 · 候选" + p.regex_candidates +
        " · 审计 " + (d.audit_verdict ? badge(d.audit_verdict, d.audit_verdict === "ok" || d.audit_verdict === "excellent" ? "ok" : "warn") : badge("unsampled", "dim")) + "</div>" +
        "<div class='vbtns' data-rank='0'>G1b复核：<button data-v='confirm'>确认标签</button><button data-v='challenge'>质疑标签</button><button data-v='unsure'>存疑</button></div>" +
        "<div class='toolbar'><button id='cvuln'>看漏洞版文件</button><button id='cfix'>看修复版文件</button></div><div id='code'></div>";
      $("detail").innerHTML = html;
      document.querySelector("#cvuln").addEventListener("click", () => mineFile(d, "mine_vuln", d.slug));
      document.querySelector("#cfix").addEventListener("click", () => mineFile(d, "mine_fixed", d.fixed_slug));
      wireVerdicts(d.target_id, 0);
      return;
    }
    html += "<h3>" + esc(d.cve_id) + " · " + esc(d.package) + "@" + esc(d.version || "") + " " + statusBadge(d.status) + "</h3>";
    html += "<div>候选 " + (d.candidate_count == null ? "-" : d.candidate_count) +
      (d.slices_kept != null ? " · 切片" + d.slices_kept : "") +
      (d.diff_stats ? " · diff删除" + d.diff_stats.removed_lines + "行/" + d.diff_stats.changed_files + "文件" +
        (d.diff_stats.noisy ? " " + badge("noisy-diff", "warn") : "") : "") + "</div>";
    const folds = Object.keys(d.fold_mean_top || {}).sort();
    if (!folds.length) {
      html += "<p style='opacity:.65'>无候选（bundle跳过或纯函数无effect），模型不可见此包——分母保留，见status。</p>";
    } else {
      html += "<div class='toolbar'>fold " + folds.map((f, i) =>
        "<button data-fold='" + esc(f) + "' class='" + (i === 0 ? "active" : "") + "'>" + esc(f) + "</button>").join("") + "</div>";
      html += "<div id='toplist'></div><div id='code'></div>";
      const ck = d.per_checkpoint_top || {};
      html += "<h4>检查点Top-1对照</h4><table class='infer-table'><thead><tr><th>ckpt</th><th>top1</th><th>score</th></tr></thead><tbody>" +
        Object.keys(ck).sort().map((k) => {
          const t = ck[k][0];
          return "<tr><td class='mono'>" + esc(k) + "</td><td class='mono'>" +
            (t ? esc(t.file) + ":" + t.line : "-") + "</td><td>" + (t ? Number(t.score).toFixed(3) : "-") + "</td></tr>";
        }).join("") + "</tbody></table>";
      if (d.score_max) html += "<div class='seedbacks'>各ckpt池内max分: " + esc(JSON.stringify(d.score_max)) + "</div>";
    }
    html += "<div class='vbtns' data-rank='1'>Top-1裁决：<button data-v='confirm'>命中确认</button><button data-v='challenge'>脱靶质疑</button><button data-v='unsure'>存疑</button></div>";
    $("detail").innerHTML = html;
    const buttons = document.querySelectorAll("#detail [data-fold]");
    const show = (f) => {
      buttons.forEach((x) => x.classList.toggle("active", x.dataset.fold === f));
      const items = (d.fold_mean_top[f] || []).slice(0, 20);
      document.querySelector("#toplist").innerHTML = topListHTML(items, d.truth, d.slug, d.code_root);
      document.querySelectorAll("#toplist .topitem").forEach((el) => el.addEventListener("click", () => {
        loadCode(d.code_root, d.slug, el.dataset.file, Number(el.dataset.line), d.truth);
      }));
      if (items.length) loadCode(d.code_root, d.slug, items[0].file, items[0].line, d.truth);
    };
    buttons.forEach((x) => x.addEventListener("click", () => show(x.dataset.fold)));
    if (folds.length) show(folds[0]);
    wireVerdicts(d.target_id, 1);
  }

  async function mineFile(d, root, slug) {
    const data = await get("/api/infer/code?root=" + root + "&slug=" + encodeURIComponent(slug) + "&rel=&center=1&radius=8");
    const files = data.listing || [];
    document.querySelector("#code").innerHTML = "<div class='mono' style='font-size:12px'>包内js（前" + files.length + "）：</div>" +
      files.slice(0, 60).map((f) => "<div class='topitem' data-file='" + esc(f) + "'><span class='mono'>" + esc(f) + "</span></div>").join("");
    document.querySelectorAll("#code .topitem").forEach((el) => el.addEventListener("click", async () => {
      const code = await get("/api/infer/code?root=" + root + "&slug=" + encodeURIComponent(slug) + "&rel=" + encodeURIComponent(el.dataset.file) + "&center=1&radius=14");
      renderCode(code, {}, []);
    }));
  }

  async function loadCode(root, slug, file, line, truth) {
    const code = await get("/api/infer/code?root=" + root + "&slug=" + encodeURIComponent(slug) + "&rel=" + encodeURIComponent(file) + "&center=" + line + "&radius=10");
    renderCode(code, truth || {}, currentTopLines());
  }
  function currentTopLines() {
    const active = document.querySelector("#detail [data-fold].active");
    const f = active ? active.dataset.fold : Object.keys(state.detail.fold_mean_top || {}).sort()[0];
    return ((state.detail.fold_mean_top || {})[f] || []).slice(0, 5);
  }

  function renderCode(code, truth, tops) {
    const truthSet = new Set();
    Object.entries(truth).forEach(([f, ls]) => { if (f === code.rel) ls.forEach((l) => { for (let k = -3; k <= 3; k++) truthSet.add(l + k); }); });
    const topMap = {};
    tops.forEach((t, i) => { if (t.file === code.rel) topMap[t.line] = i + 1; });
    const html = "<div class='mono' style='font-size:12px;opacity:.7'>" + esc(code.rel) + "（" + code.start + "-" + code.end + "/" + code.total_lines + "）· 红=真值±3 · 蓝=Top</div>" +
      "<div class='codebox'>" + code.lines.map((l) => {
        let cls = "";
        if (truthSet.has(l.n)) cls += " truth";
        if (topMap[l.n] === 1) cls += " top1"; else if (topMap[l.n]) cls += " topk";
        if (l.n === code.center) cls += " center";
        return "<div class='ln" + cls + "'><span class='no'>" + l.n + "</span><span>" + esc(l.code) + "</span></div>";
      }).join("") + "</div>";
    document.querySelector("#code").innerHTML = html;
  }

  function wireVerdicts(targetId, rank) {
    document.querySelectorAll("#detail .vbtns button").forEach((b) => b.addEventListener("click", async () => {
      const note = window.prompt("备注（可选，500字内）:", "") || "";
      try {
        const r = await post("/api/infer/verdict", { lane: state.lane, target_id: targetId, rank: rank, verdict: b.dataset.v, note: note });
        alert("已记录 seq=" + r.seq + " sha=" + r.sha.slice(0, 12));
        await loadVerdicts();
      } catch (e) { alert("失败: " + e.message); }
    }));
  }

  async function loadVerdicts() {
    const data = await get("/api/infer/verdicts");
    $("vcount").textContent = "(" + data.count + ")";
    $("verdicts").innerHTML = data.verdicts.slice(-15).reverse().map((v) =>
      "#" + v.seq + " " + esc(v.lane) + "/" + esc(v.target_id) + " " + esc(v.verdict) +
      (v.rank != null ? " rank" + v.rank : "") + " " + esc(v.note || "") +
      " <span style='opacity:.5'>" + esc(v.ts) + "</span>").join("<br>") || "<span style='opacity:.5'>暂无</span>";
  }

  document.addEventListener("DOMContentLoaded", () => init().catch((e) => {
    document.querySelector(".infer-wrap").insertAdjacentHTML("afterbegin", "<p style='color:#f87171'>加载失败: " + esc(e.message) + "</p>");
  }));
})();
