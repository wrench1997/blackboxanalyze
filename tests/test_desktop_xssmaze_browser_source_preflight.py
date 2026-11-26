from __future__ import annotations

import json
from types import SimpleNamespace

from scripts import preflight_desktop_xssmaze_browser_source as preflight


def test_browser_source_preflight_is_inert_without_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_XSSMAZE_BROWSER_SOURCE_PREFLIGHT", raising=False)

    def forbidden_docker_call(*_args, **_kwargs):
        raise AssertionError("explicit opt-in must be checked before Docker access")

    monkeypatch.setattr(preflight.pinned, "_docker", forbidden_docker_call)
    report = preflight.run_preflight()
    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["target_contacted"] is False
    assert report["training_eligible"] is False
    assert report["model_forwards"] == 0
    assert report["optimizer_steps"] == 0


def test_source_page_selector_is_fixed_and_report_never_echoes_query_or_path(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_XSSMAZE_BROWSER_SOURCE_PREFLIGHT", raising=False)

    def forbidden_docker_call(*_args, **_kwargs):
        raise AssertionError("page selection must remain inert without explicit opt-in")

    monkeypatch.setattr(preflight.pinned, "_docker", forbidden_docker_call)
    assert preflight.SOURCE_PAGES == {
        "root": ("/", ""),
        "basic-level1": ("/basic/level1/", "query="),
        "dom-level7": ("/dom/level7/", ""),
    }
    report = preflight.run_preflight(page="basic-level1")
    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["source_page_selector"] == "basic-level1"
    assert report["page_query_present"] is True
    assert report["raw_page_query_persisted"] is False
    assert report["document_captured"] is False
    rendered = json.dumps(report)
    assert "/basic/level1/" not in rendered
    assert "query=" not in rendered


def test_unknown_source_page_selector_fails_before_docker(monkeypatch):
    monkeypatch.setenv("BBA_DESKTOP_XSSMAZE_BROWSER_SOURCE_PREFLIGHT", "1")

    def forbidden_docker_call(*_args, **_kwargs):
        raise AssertionError("unknown page selectors must fail before Docker access")

    monkeypatch.setattr(preflight.pinned, "_docker", forbidden_docker_call)
    report = preflight.run_preflight(page="/basic/level1/?query=payload")
    assert report["status"] == "blocked_source_page_selector_invalid"
    assert report["source_page_selector"] == "unknown"
    assert report["target_contacted"] is False
    assert report["raw_page_query_persisted"] is False
    assert "/basic/level1/" not in json.dumps(report)
    assert "payload" not in json.dumps(report)


def test_browser_source_request_policy_is_get_only_same_origin_root_and_local_javascript():
    assert preflight._request_policy("GET", "http://127.0.0.1:3000/", "Document") == "allowed_document_get"
    assert preflight._request_policy("GET", "http://127.0.0.1:3000/static/app.js?v=1", "Script") == "allowed_script_get"
    assert preflight._request_policy("POST", "http://127.0.0.1:3000/", "Document") == "blocked_method"
    assert preflight._request_policy("GET", "http://example.com/app.js", "Script") == "blocked_external_origin"
    assert preflight._request_policy("GET", "http://127.0.0.1:3000/?probe=x", "Document") == "blocked_document_route"
    assert preflight._request_policy("GET", "http://127.0.0.1:3000/map/json", "Document") == "blocked_forbidden_route"
    assert preflight._request_policy("GET", "http://127.0.0.1:3000/solutions", "Document") == "blocked_forbidden_route"
    assert preflight._request_policy("GET", "http://127.0.0.1:3000/reset", "Document") == "blocked_forbidden_route"
    assert preflight._request_policy("GET", "http://127.0.0.1:3000/site.css", "Script") == "blocked_non_script_resource"
    assert preflight._request_policy("GET", "http://127.0.0.1:3000/api/data", "Fetch") == "blocked_non_script_resource"


def test_browser_source_capture_can_follow_only_explicit_query_free_same_origin_page_paths():
    origin = "http://127.0.0.1:9090"
    assert preflight._request_policy(
        "GET", origin + "/login", "Document", expected_origin=origin, document_paths=("/login",),
    ) == "allowed_document_get"
    assert preflight._request_policy(
        "GET", origin + "/learn", "Document", expected_origin=origin, document_paths=("/login",),
    ) == "blocked_document_route"


def test_browser_source_allows_only_the_exact_authorized_query_document_url():
    origin = "http://127.0.0.1:9090"
    exact = origin + "/search?q=alpha%20beta"
    assert preflight._request_policy(
        "GET", exact, "Document", expected_origin=origin,
        document_paths=("/search",), document_urls=(exact,),
    ) == "allowed_document_get"
    assert preflight._request_policy(
        "GET", origin + "/search?q=alpha%20gamma", "Document", expected_origin=origin,
        document_paths=("/search",), document_urls=(exact,),
    ) == "blocked_document_route"
    assert preflight._request_policy(
        "GET", origin + "/search", "Document", expected_origin=origin,
        document_paths=("/search",), document_urls=(exact,),
    ) == "blocked_document_route"
    assert preflight._request_policy(
        "GET", exact + "#fragment", "Document", expected_origin=origin,
        document_paths=("/search",), document_urls=(exact,),
    ) == "blocked_document_route"
    assert preflight._request_policy(
        "POST", exact, "Document", expected_origin=origin,
        document_paths=("/search",), document_urls=(exact,),
    ) == "blocked_method"
    assert preflight._request_policy(
        "GET", origin + "/login?next=/", "Document", expected_origin=origin, document_paths=("/login",),
    ) == "blocked_document_route"


def test_capture_page_rejects_non_loopback_origin_before_launching_docker(monkeypatch):
    def forbidden_subprocess(*_args, **_kwargs):
        raise AssertionError("invalid origins must fail before Chromium launch")

    monkeypatch.setattr(preflight.subprocess, "run", forbidden_subprocess)
    try:
        preflight.capture_page("browser", origin="https://example.com", page_path="/")
    except preflight.BrowserCaptureFailure as exc:
        assert exc.category == "capture_origin_invalid"
    else:
        raise AssertionError("external origins must not be capturable")


def test_capture_page_encodes_query_and_passes_only_an_exact_document_allowlist(monkeypatch):
    seen = {}

    def capture_subprocess(args, **kwargs):
        seen["config"] = json.loads(kwargs["input"].decode("utf-8"))
        return SimpleNamespace(returncode=0, stdout=b'{"capture":{},"telemetry":{}}')

    monkeypatch.setattr(preflight.subprocess, "run", capture_subprocess)
    result = preflight.capture_page(
        "browser", origin="http://127.0.0.1:3000", page_path="/search",
        allowed_document_paths=("/search",), page_query="q=alpha beta",
    )
    expected = "http://127.0.0.1:3000/search?q=alpha%20beta"
    assert seen["config"]["pageUrl"] == expected
    assert seen["config"]["allowedDocumentUrls"] == [expected]
    assert "alpha beta" not in json.dumps(result)


def test_capture_page_rejects_ambiguous_or_fragment_query_before_chromium(monkeypatch):
    def forbidden_subprocess(*_args, **_kwargs):
        raise AssertionError("invalid query must fail before Chromium launch")

    monkeypatch.setattr(preflight.subprocess, "run", forbidden_subprocess)
    for query in ("?q=alpha", "q=alpha#fragment", "q=alpha\nnext=route"):
        try:
            preflight.capture_page(
                "browser", origin="http://127.0.0.1:3000", page_path="/search",
                page_query=query,
            )
        except preflight.BrowserCaptureFailure as exc:
            assert exc.category == "capture_page_path_invalid"
        else:
            raise AssertionError("ambiguous or fragment query must fail closed")


def test_analysis_summary_drops_source_text_and_raw_path():
    summary = preflight._analysis_summary({
        "schema": "bba-browser-source-analysis-v1",
        "classification": "static_surfaces_not_vulnerability_evidence",
        "coverage": "parsed_main_frame_scripts",
        "input_sha256": "a" * 64,
        "origin": "http://127.0.0.1:3000",
        "page_path": "/private/route",
        "backend_source": "not_provided",
        "dom": {"element_count": 12, "form_count": 1, "control_count": 2,
                "link_count": 3, "script_element_count": 1, "inline_event_handler_count": 0},
        "document_structure": {"doctype": "html", "html_lang": "present", "title_shape": "alpha",
            "head_count": 1, "meta_count": 2, "section_count": 1},
        "omitted_script_count": 0,
        "scripts": [{
            "path": "/private/route.js",
            "source": "secret source must never appear",
            "source_sha256": "b" * 64,
            "byte_length": 19,
            "parse_status": "parsed",
            "ast_node_count": 8,
            "surfaces": [{"category": "dom_text_write", "line": 2, "column": 3}],
            "cpg": {"status": "projected", "model_binding": "not_registered"},
        }],
    })
    rendered = json.dumps(summary)
    assert "secret source" not in rendered
    assert "/private/route" not in rendered
    assert summary["scripts"][0]["path_sha256"] == preflight._sha("/private/route.js")
    assert summary["scripts"][0]["surface_class_counts"] == {"dom_text_write": 1}
    assert summary["model_binding"] == "not_registered"


def test_javascript_coverage_requires_consistent_dom_and_main_frame_inventory():
    analysis = {"coverage": "parsed_main_frame_scripts", "omitted_script_count": 0}
    summary = {"dom_counts": {"script_element_count": 0}, "scripts": []}
    telemetry = {
        "script_element_count": 0,
        "parsed_main_frame_script_count": 0,
        "captured_main_frame_script_count": 0,
        "omitted_script_count": 0,
    }
    assert preflight._javascript_source_complete(analysis, telemetry, summary) is True

    telemetry["parsed_main_frame_script_count"] = 4
    assert preflight._javascript_source_complete(analysis, telemetry, summary) is False

    telemetry["captured_main_frame_script_count"] = 4
    summary["scripts"] = [{"parse_status": "parsed"}] * 4
    assert preflight._javascript_source_complete(analysis, telemetry, summary) is True
    telemetry["omitted_script_count"] = 4
    analysis["omitted_script_count"] = 4
    assert preflight._javascript_source_complete(analysis, telemetry, summary) is False

    telemetry["parsed_main_frame_script_count"] = 0
    telemetry["captured_main_frame_script_count"] = 0
    telemetry["omitted_script_count"] = 0
    analysis["omitted_script_count"] = 0
    summary["scripts"] = []
    telemetry["script_element_count"] = 1
    assert preflight._javascript_source_complete(analysis, telemetry, summary) is False

    summary["dom_counts"]["script_element_count"] = 1
    summary["scripts"] = [{"parse_status": "parsed"}]
    telemetry.update({
        "script_element_count": 1,
        "parsed_main_frame_script_count": 1,
        "captured_main_frame_script_count": 1,
    })
    assert preflight._javascript_source_complete(analysis, telemetry, summary) is True

    analysis["omitted_script_count"] = 1
    assert preflight._javascript_source_complete(analysis, telemetry, summary) is False


def test_capture_script_enforces_request_interception_and_does_not_submit_forms():
    assert "Fetch.enable" in preflight._CAPTURE_JS
    assert "Fetch.failRequest" in preflight._CAPTURE_JS
    assert "if(!mainFrameId){closeBrowser();return fail('main_frame_id_missing');}" in preflight._CAPTURE_JS
    assert "if(contextFrame!==mainFrameId)continue;" in preflight._CAPTURE_JS
    assert "captureEventIndex:parsedScripts.length" in preflight._CAPTURE_JS
    assert "for(const item of inlineByDocument)" in preflight._CAPTURE_JS
    assert "Debugger.getScriptSource',{scriptId:item.scriptId}" in preflight._CAPTURE_JS
    assert "unsupportedMainFrameScripts" in preflight._CAPTURE_JS
    assert "captured_main_frame_script_count:capturedMainFrameScriptEvents.size" in preflight._CAPTURE_JS
    assert "const lateMainFrameScripts=parsedScripts.filter" in preflight._CAPTURE_JS
    assert "uncoveredMainFrameScriptCount" in preflight._CAPTURE_JS
    assert "request.method!=='GET'" in preflight._CAPTURE_JS
    assert "allowedDocumentUrls.includes(u.origin+u.pathname+u.search)" in preflight._CAPTURE_JS
    assert "ws.send({id,method,params})" in preflight._CAPTURE_JS
    assert "origin=parsedOrigin.origin;pagePath=cfg.pagePath;pageUrl=parsedPageUrl.href" in preflight._CAPTURE_JS
    assert "cfg.allowedDocumentUrls.includes(parsedPageUrl.href)" in preflight._CAPTURE_JS
    assert "new WebSocket" not in preflight._CAPTURE_JS
    assert "document.forms" not in preflight._CAPTURE_JS
    assert "map/json" not in preflight._CAPTURE_JS
    assert "method:'Browser.close'" in preflight._CAPTURE_JS
    assert "chrome_shutdown_forced" in preflight._CAPTURE_JS
