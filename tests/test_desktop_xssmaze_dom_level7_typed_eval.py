from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_desktop_xssmaze_dom_level7_typed_eval as typed_eval


def _source_report() -> dict:
    return {
        "schema": "bba-desktop-xssmaze-browser-source-preflight-v1",
        "run_id": "20261020T000000Z-source",
        "status": "diagnostic_only_passed",
        "source_page_selector": "dom-level7",
        "raw_page_query_persisted": False,
        "target_catalog_contacted": False,
        "target_answer_key_contacted": False,
        "training_eligible": False,
        "model_forwards": 0,
        "optimizer_steps": 0,
        "target": {
            "image_id": typed_eval.pinned.TARGET_IMAGE_ID,
            "source_revision": typed_eval.pinned.TARGET_REVISION,
            "isolation_attested": True,
        },
        "browser": {
            "image_id": typed_eval.BROWSER_IMAGE_ID,
            "isolation_attested": True,
        },
        "page_capture": {
            "page_path_sha256": typed_eval.ROUTE_PATH_SHA256,
            "analysis_input_sha256": "a" * 64,
            "main_document": {"route_class": "dom-level7", "status": 200},
            "candidate_assessment": {
                "complete_local_javascript_source": True,
                "training_eligible": False,
            },
        },
    }


def test_opt_in_gate_precedes_source_file_and_docker_access(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_XSSMAZE_DOM_TYPED_EVAL", raising=False)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preflight must stay inert without explicit opt-in")

    monkeypatch.setattr(typed_eval.pinned, "_docker", forbidden)
    monkeypatch.setattr(typed_eval, "source_preflight_evidence", forbidden)
    report = typed_eval.run_eval("missing.json")
    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["model_forwards"] == 0
    assert report["training_eligible"] is False
    assert report["eval_accessed"] is False
    assert report["target_catalog_contacted"] is False


def test_source_preflight_must_be_complete_and_inside_source_preflight_directory(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    source_root = root / "research" / "source_preflight"
    source_root.mkdir(parents=True)
    report_path = source_root / "report.json"
    report_path.write_text(json.dumps(_source_report()), encoding="utf-8")
    monkeypatch.setattr(typed_eval, "ROOT", root)
    monkeypatch.setattr(typed_eval, "SOURCE_PREFLIGHT_ROOT", source_root)

    evidence = typed_eval.source_preflight_evidence(report_path)
    assert evidence["path"].endswith("report.json")
    assert evidence["complete_local_javascript_source"] is True
    assert evidence["page_path_sha256"] == typed_eval.ROUTE_PATH_SHA256

    incomplete = _source_report()
    incomplete["page_capture"]["candidate_assessment"]["complete_local_javascript_source"] = False
    report_path.write_text(json.dumps(incomplete), encoding="utf-8")
    with pytest.raises(typed_eval.EvalContractError, match="source_preflight_contract_not_complete"):
        typed_eval.source_preflight_evidence(report_path)

    elsewhere = root / "elsewhere.json"
    elsewhere.write_text(json.dumps(_source_report()), encoding="utf-8")
    with pytest.raises(typed_eval.EvalContractError, match="source_preflight_path_out_of_scope"):
        typed_eval.source_preflight_evidence(elsewhere)


def test_lane_matrix_is_same_local_route_with_two_independent_negative_controls():
    lanes = typed_eval.build_lanes("a" * 32)
    assert [lane["role"] for lane in lanes] == ["candidate", "reference", "hard_negative"]
    parsed = [typed_eval.urlsplit(lane["target_url"]) for lane in lanes]
    assert all((url.scheme, url.hostname, url.port, url.path) == ("http", "127.0.0.1", 3000, typed_eval.ROUTE_PATH) for url in parsed)
    assert parsed[0].fragment != parsed[2].fragment
    assert "oracle/" in parsed[0].fragment
    assert "oracle/" in parsed[2].fragment
    assert '<svg/onload="fetch(' in parsed[0].fragment
    assert '<svg/onload="fetch(' in parsed[2].fragment
    assert parsed[1].fragment == "bba-safe-reference"
    assert typed_eval.parse_qsl(parsed[0].query) == []
    assert typed_eval.parse_qsl(parsed[1].query) == []
    assert typed_eval.parse_qsl(parsed[2].query, keep_blank_values=True) == [("set_csp", "script-src 'none'")]
    assert [lane["expected_oracle_requests"] for lane in lanes] == [1, 0, 0]
    assert all(len(lane["token"]) == 32 for lane in lanes)
    assert len({lane["token"] for lane in lanes}) == 3


def test_document_preflight_strips_fragment_and_checks_csp_without_echoing_url(monkeypatch):
    lanes = typed_eval.build_lanes("b" * 32)
    observed = []

    def fake_exec(_browser, _script, *, input_text, timeout):
        observed.append(json.loads(input_text))
        return json.dumps({
            "status": 200,
            "content_type_class": "html",
            "csp_header_present": len(observed) == 2,
        }).encode()

    monkeypatch.setattr(typed_eval.browser_runtime, "_exec_capture", fake_exec)
    candidate = typed_eval._document_summary("browser", lanes[0]["target_url"], csp_expected=False)
    hard_negative = typed_eval._document_summary("browser", lanes[2]["target_url"], csp_expected=True)
    assert candidate["status"] == hard_negative["status"] == 200
    assert candidate["csp_header_present"] is False
    assert hard_negative["csp_header_present"] is True
    assert "#" not in observed[0]["url"]
    assert "oracle/" not in observed[0]["url"]
    assert "<svg" not in observed[0]["url"]


def test_document_preflight_rejects_external_and_wrong_route_before_docker(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("invalid route must be rejected before Docker execution")

    monkeypatch.setattr(typed_eval.browser_runtime, "_exec_capture", forbidden)
    with pytest.raises(typed_eval.EvalContractError, match="document_route_out_of_scope"):
        typed_eval._document_summary("browser", "https://example.com/", csp_expected=False)


def test_new_typed_eval_runner_never_invokes_target_catalog():
    assert "/map/json" not in typed_eval.__doc__
    assert "_read_catalog" not in typed_eval.run_eval.__code__.co_names
    assert "target_catalog_contacted" in typed_eval._empty_report("run", "blocked")


def test_browser_shape_helper_retains_only_bounded_dom_shape(monkeypatch):
    observed = {}

    def fake_exec(_browser, script, *, input_text, timeout):
        observed["script"] = script
        observed["input"] = json.loads(input_text)
        observed["timeout"] = timeout
        return json.dumps({
            "browser_exit_code": 0,
            "oracle_hits": 1,
            "oracle_requests": 1,
            "sidecar_requests": 1,
            "page_output_bytes": 500,
            "page_output_shape": {
                "svg_element_count": 1,
                "onload_attribute_count": 1,
                "token_marker_present": True,
                "token_in_script": False,
                "token_in_body_text": False,
                "percent_encoded_svg_marker_present": False,
                "html_entity_svg_marker_present": False,
                "output_truncated": False,
            },
        }).encode()

    monkeypatch.setattr(typed_eval.browser_runtime, "_exec_capture", fake_exec)
    token = "a" * 32
    result = typed_eval._run_browser_with_dom_shape("browser", {"token": token, "mode": "get"})
    assert result["page_output_shape"]["token_marker_present"] is True
    assert token not in json.dumps(result)
    assert "Buffer.concat(pageOutputChunks)" in observed["script"]
    assert "262144-pageOutputRetainedBytes" in observed["script"]
    assert observed["input"]["token"] == token
    assert observed["timeout"] == 60


def test_typed_mismatch_reasons_preserve_browser_observed_failure_class():
    assert typed_eval._typed_mismatch_reason("candidate", 0, {
        "percent_encoded_svg_marker_present": True,
        "svg_element_count": 0,
    }) == "fragment_markup_percent_encoded_and_not_parsed"
    assert typed_eval._typed_mismatch_reason("hard_negative", 0, {
        "token_marker_present": False,
    }) == "csp_blocks_page_source_before_marker_reaches_sink"
