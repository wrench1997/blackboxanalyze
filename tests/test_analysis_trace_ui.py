from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_analysis_trace_mounts_all_pipeline_stages():
    index = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert 'id="analysis-trace-flow"' in index
    assert 'id="analysis-trace-detail"' in index
    for stage in ("SOURCE", "AST", "CFG", "DFG", "CPG", "MEMORY", "AI DECISION"):
        assert f'label: "{stage}"' in script
    assert "renderAnalysisTrace(ledger)" in script


def test_analysis_trace_renders_escaped_abstract_evidence_only():
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    start = script.index("function buildAnalysisTrace")
    end = script.index("function renderResearchLedger")
    trace = script[start:end]

    assert "escapeHtml(selected.input)" in trace
    assert "escapeHtml(selected.output)" in trace
    assert "escapeHtml(selected.decision)" in trace
    assert "candidate_fact_count" in trace
    assert "candidate_fact_coverage" in trace
    assert "parser_failure_count" in trace
    assert "semantic_feature_distinct_values" in trace
    assert "cfg_pred_count" in trace
    assert "dfg_to_sink" in trace
    assert "具体流向" in trace
    assert "detail.append(flowline)" in trace


def test_pg569_ui_keeps_capability_and_promotion_closed():
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert 'latest.experiment_id === "PG-569-HGCC"' in script
    assert "表示预检通过 · 尚未训练" in script
    assert "不代表模型、CVE 或生产检测能力" in script
    assert "promotionClosed" in script


def test_analysis_trace_has_narrow_screen_contract():
    styles = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    mobile_start = styles.index("@media (max-width: 760px)")
    mobile = styles[mobile_start:]
    assert ".analysis-trace-detail-grid { grid-template-columns: 1fr; }" in mobile
    assert ".analysis-trace-card { flex-basis: 160px; min-width: 160px; }" in mobile


def test_analysis_trace_exposes_local_cve_pair_selector():
    index = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    styles = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    assert 'id="analysis-trace-case-select"' in index
    assert 'id="analysis-trace-case-meta"' in index
    assert 'api("/api/research/analysis-trace/catalog")' in script
    assert 'model-readout?case_id=${encodeURIComponent(selectedCaseId)}' in script
    assert "selectedAnalysisTraceCase" in script
    assert "model_readout_available" in script
    assert ".analysis-trace-case-bar" in styles


def test_analysis_only_surface_removes_legacy_navigation_noise():
    index = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    styles = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    assert '<body class="analysis-only">' in index
    assert 'data-view="corpus"' not in index
    assert 'data-view="training"' not in index
    assert 'data-view="runs"' not in index
    assert 'data-view="hypotheses"' not in index
    assert 'data-view="evidence"' not in index
    assert 'href="/pen-test"' not in index
    assert 'href="/ctf-lab"' not in index
    assert "body.analysis-only #view-overview { display: none !important; }" in styles
    assert "MODEL-GATED TRACE" in index
