from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]


def test_trace_playback_is_gated_by_the_model_readout_endpoint():
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert 'api(`/api/research/analysis-trace/model-readout?case_id=${encodeURIComponent(selectedCaseId)}`)' in script
    assert 'analysisTraceState.modelStatus = "loading"' in script
    assert 'analysisTraceState.modelStatus = "completed"' in script
    assert 'analysisTraceState.modelStatus = "blocked"' in script
    assert 'if (analysisTraceState.modelStatus !== "completed") return;' in script
    assert "analysisTraceState.timer = window.setTimeout(advanceAnalysisTrace, 950);" in script


def test_trace_model_helper_is_real_cuda_read_only_and_quarantined():
    helper = (ROOT / "experiments" / "analysis_trace_model_readout.py").read_text(encoding="utf-8")

    assert "torch.cuda.is_available()" in helper
    assert 'torch.cuda.get_device_name(0)' in helper
    assert 'map_location="cpu", weights_only=True' in helper
    assert 'torch.inference_mode()' in helper
    assert 'device="cuda:0"' in helper
    assert '"cpu_fallback": False' in helper
    assert '"network_calls": 0' in helper
    assert '"package_code_executions": 0' in helper
    assert '"docker_started": False' in helper
    assert '"wire_created": 0' in helper
    assert '"payloads_generated": 0' in helper
    assert '"postgresql_written": False' in helper
    assert '"promotion_allowed": False' in helper
    assert '"runtime_audit": {' in helper
    assert '"model_context": {' in helper
    assert '"memory_source": "current_package_anonymous_snapshot"' in helper
    assert '"persistent_memory_read": False' in helper
    assert '"cross_case_memory_read": False' in helper
    assert '"text_field_count": 0' in helper
    assert '"excluded_from_model_context"' in helper


def test_model_endpoint_uses_bounded_subprocess_and_sanitized_statuses():
    main = (ROOT / "app" / "main.py").read_text(encoding="utf-8")

    assert '@app.get("/api/research/analysis-trace/model-readout")' in main
    assert "timeout=120" in main
    assert '"model_inference_blocked"' in main
    assert '"inference_timeout"' in main
    assert '"inference_failed"' in main
    assert '"promotion_allowed": False' in main


def test_frontend_separates_model_semantics_from_ui_and_runtime_metadata():
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert '"input=anonymous_numeric_tensors"' in script
    assert '"case_metadata_in_context=false"' in script
    assert '"device_metadata_in_context=false"' in script
    assert '"memory_source=current_package_anonymous_snapshot"' in script
    assert '"persistent_memory_read=false"' in script
    assert '"cross_case_memory_read=false"' in script
    assert '审计元数据（不入模）' in script
    assert 'ui_case=${selectedCase?.cve_id || "—"} (evaluator/UI only)' in script
    assert 'modelReadout.model?.device' not in script


def test_local_cve_catalog_is_allowlisted_and_has_real_source_pairs():
    catalog_path = ROOT / "research" / "analysis_trace_cve_catalog_v1.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    entries = catalog["entries"]
    assert len(entries) >= 8
    assert len({entry["case_id"] for entry in entries}) == len(entries)
    assert all(entry["cve_id"].startswith("CVE-") for entry in entries)
    assert all(entry["vulnerable_version"] != entry["fixed_version"] for entry in entries)
    assert all((ROOT / entry["source_dir"]).is_dir() for entry in entries)
    assert all((ROOT / entry["fixed_dir"]).is_dir() for entry in entries)
    assert all(len(entry["source_tarball_sha256"]) == 64 for entry in entries)
    assert all(len(entry["fixed_tarball_sha256"]) == 64 for entry in entries)
    assert all(isinstance(entry.get("analysis"), dict) for entry in entries)
    assert all(int(entry["analysis"]["parser_failure_count"]) == 0 for entry in entries)
    assert catalog["runtime_policy"]["arbitrary_paths_allowed"] is False
    assert catalog["runtime_policy"]["arbitrary_urls_allowed"] is False
    assert catalog["promotion"]["vulnerability_claim_allowed"] is False


def test_selected_model_case_is_bound_to_internal_witness_allowlist():
    helper = (ROOT / "experiments" / "analysis_trace_model_readout.py").read_text(encoding="utf-8")
    builder = (ROOT / "experiments" / "analysis_trace_model_input.py").read_text(encoding="utf-8")
    main = (ROOT / "app" / "main.py").read_text(encoding="utf-8")

    assert "MODEL_CASES = {" in builder
    assert 'choices=tuple(MODEL_CASES)' in builder
    assert '"--witness-id"' in main
    assert '"--input-path"' in main
    assert '"passed_to_model_subprocess": False' in main
    assert "MODEL_CASES" not in helper
    assert '"--input-path"' in helper
    assert '"case_representation_unavailable"' in main
    assert 'package_metadata_in_model_context' in main


def test_pg569_ledger_exports_bounded_semantic_aggregates():
    research_ops = (ROOT / "app" / "research_ops.py").read_text(encoding="utf-8")

    assert '"semantic_schema"' in research_ops
    assert '"semantic_feature_distinct_values"' in research_ops
    assert '"semantic_degenerate_fields"' in research_ops
    assert "[:64]" in research_ops
