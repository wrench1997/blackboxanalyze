from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.browser_source_analysis import analyze_capture
from app.browser_source_successor import build_successor
from scripts.desktop_train_browser_source import IsolatedChromiumSourceRecorder


ORIGIN = "http://127.0.0.1:18761"


def _dom_capture(*, scripts=None):
    scripts = scripts if scripts is not None else [{
        "executable": True, "srcPresent": True, "srcUrl": ORIGIN + "/app.js?secret=not-persisted",
    }]
    return {
        "dom": {"element_count": 2, "form_count": 0, "control_count": 0,
            "link_count": 0, "script_element_count": len(scripts), "inline_event_handler_count": 0},
        "navigation": {"link_count": 0, "path_segment_count": 1, "path_segment_shape": ["alpha"],
            "query_key_count": 0, "query_key_shape": [], "form_action_shape": "empty",
            "navigation_event": "not_observed", "links": []},
        "script_inventory": scripts,
        "script_inventory_omitted_count": 0,
    }


class _FakeCDP:
    def __init__(self, dom_capture, source_by_id=None):
        self.handlers = {}
        self.dom_capture = dom_capture
        self.source_by_id = source_by_id or {"script-1": "function show(x){ node.textContent=x; }"}
        self.calls = []
        self.on_get_source = None
        self.detached = False

    def on(self, name, callback):
        self.handlers[name] = callback

    def emit(self, name, params):
        self.handlers[name](params)

    def send(self, name, params=None):
        params = params or {}
        self.calls.append((name, params))
        if name == "Page.getFrameTree":
            return {"frameTree": {"frame": {"id": "main"}}}
        if name == "Page.createIsolatedWorld":
            return {"executionContextId": 42}
        if name == "Runtime.evaluate":
            return {"result": {"value": self.dom_capture}}
        if name == "Debugger.getScriptSource":
            if self.on_get_source:
                self.on_get_source(params["scriptId"])
            return {"scriptSource": self.source_by_id[params["scriptId"]]}
        return {}

    def detach(self):
        self.detached = True


class _FakeContext:
    def __init__(self, cdp):
        self.cdp = cdp

    def new_cdp_session(self, _page):
        return self.cdp


class _FakePage:
    def __init__(self, cdp):
        self.context = _FakeContext(cdp)
        self.url = ORIGIN + "/profile"


def _recorder(*, dom=None, source_by_id=None):
    cdp = _FakeCDP(dom or _dom_capture(), source_by_id)
    recorder = IsolatedChromiumSourceRecorder(_FakePage(cdp), ORIGIN, "(() => ({}))()")
    cdp.emit("Page.frameNavigated", {"frame": {"id": "main"}})
    return recorder, cdp


def _script(script_id, url, *, frame="main", **extra):
    return {"scriptId": script_id, "url": url, "scriptLanguage": "JavaScript",
        "executionContextAuxData": {"frameId": frame, "isDefault": True}, **extra}


def test_collector_uses_actual_main_frame_cdp_source_and_never_fetches_script_again():
    recorder, cdp = _recorder()
    cdp.emit("Debugger.scriptParsed", _script("script-1", ORIGIN + "/app.js?secret=not-persisted"))
    cdp.emit("Debugger.scriptParsed", _script("iframe-script", "https://outside.invalid/private.js", frame="child"))

    capture = recorder.capture("/profile", navigation_event="page_load")
    analysis = analyze_capture(capture, ORIGIN)
    result = build_successor(capture, analysis, {"target_origin": ORIGIN, "config": {"max_actions": 12}},
        action_count=0)["record"]

    binding = capture["script_dom_binding"]
    assert binding["state"] == "matched_by_url_and_source_fingerprint"
    assert binding["matched_external_count"] == 1
    assert binding["runtime_script_count"] == 1
    assert capture["scripts"] == [{"path": "/app.js", "source": "function show(x){ node.textContent=x; }"}]
    assert analysis["coverage"] == "parsed_main_frame_scripts"
    assert "node.textContent" not in json.dumps(analysis)
    assert "node.textContent" not in json.dumps(result)
    assert "secret=not-persisted" not in json.dumps(analysis)
    assert "secret=not-persisted" not in json.dumps(result)
    assert [name for name, _args in cdp.calls].count("Debugger.getScriptSource") == 1
    assert not any(name.startswith("Network.") for name, _args in cdp.calls)
    recorder.close()
    assert cdp.detached


def test_url_less_main_frame_script_binds_to_exact_inline_dom_source():
    inline_source = "document.body.textContent = 'ready';"
    recorder, cdp = _recorder(
        dom=_dom_capture(scripts=[{
            "executable": True,
            "srcPresent": False,
            "source": inline_source,
        }]),
        source_by_id={"anonymous": inline_source},
    )
    cdp.emit("Debugger.scriptParsed", _script("anonymous", ""))

    capture = recorder.capture("/profile", navigation_event="page_load")
    analysis = analyze_capture(capture, ORIGIN)
    record = build_successor(capture, analysis,
        {"target_origin": ORIGIN, "config": {"max_actions": 12}}, action_count=0)["record"]

    binding = capture["script_dom_binding"]
    assert binding["state"] == "matched_by_url_and_source_fingerprint"
    assert binding["matched_inline_count"] == 1
    assert binding["unmatched_dom_count"] == 0
    assert binding["unmatched_runtime_count"] == 0
    assert capture["scripts"][0]["source_kind"] == "runtime_url_missing_main_frame"
    assert analysis["coverage"] == "parsed_main_frame_scripts"
    assert record["observations"]["javascript_surface"]["source_coverage_class"] == "complete"
    assert inline_source not in json.dumps(analysis)
    assert inline_source not in json.dumps(record)
    recorder.close()


def test_url_less_child_frame_script_cannot_complete_main_frame_source_binding():
    inline_source = "document.body.textContent = 'ready';"
    recorder, cdp = _recorder(
        dom=_dom_capture(scripts=[{
            "executable": True,
            "srcPresent": False,
            "source": inline_source,
        }]),
        source_by_id={"child-script": inline_source},
    )
    cdp.emit("Debugger.scriptParsed", _script("child-script", "", frame="child"))

    capture = recorder.capture("/profile", navigation_event="page_load")
    analysis = analyze_capture(capture, ORIGIN)

    assert capture["scripts"] == []
    assert capture["script_dom_binding"]["state"] == "partial"
    assert capture["script_dom_binding"]["unmatched_dom_count"] == 1
    assert analysis["coverage"] == "partial"
    recorder.close()


def test_collector_keeps_source_above_legacy_per_script_cap_without_truncating():
    large_source = "/*" + ("x" * 180_000) + "*/"
    recorder, _cdp = _recorder(source_by_id={'script-1': large_source})
    _cdp.emit("Debugger.scriptParsed", _script("script-1", ORIGIN + "/app.js?secret=not-persisted"))

    capture = recorder.capture("/profile", navigation_event="page_load")

    assert len(capture["scripts"][0]["source"].encode("utf-8")) == len(large_source)
    assert capture["script_dom_binding"]["state"] == "matched_by_url_and_source_fingerprint"
    recorder.close()


def test_dom_capture_keeps_inline_source_above_legacy_cap_in_real_chromium():
    import os

    from playwright.sync_api import sync_playwright

    source = "/*" + ("x" * 180_000) + "*/"
    html = "<html><body><script>" + source + "</script></body></html>"
    dom_capture = (Path(__file__).resolve().parents[1] / "desktop" / "dom-capture.js").read_text(encoding="utf-8")
    chrome = Path(os.environ.get("CHROME_EXECUTABLE", r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    if not chrome.is_file():
        pytest.skip("local Chrome executable unavailable")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chrome), headless=True)
        try:
            page = browser.new_page()
            page.set_content(html, wait_until="domcontentloaded")
            capture = page.evaluate(dom_capture)
            multibyte_page = browser.new_page()
            multibyte_source = "/*" + ("€" * 350_000) + "*/"
            multibyte_page.set_content(
                "<html><body><script>" + multibyte_source + "</script></body></html>",
                wait_until="domcontentloaded",
            )
            multibyte_capture = multibyte_page.evaluate(dom_capture)
        finally:
            browser.close()

    script = capture["script_inventory"][0]
    assert script["executable"] is True
    assert script.get("sourceUnavailable") is not True
    assert script["source"] == source
    assert capture["script_inventory_omitted_count"] == 0
    assert "capture_error" not in capture

    oversized_script = multibyte_capture["script_inventory"][0]
    assert oversized_script.get("sourceUnavailable") is True
    assert "source" not in oversized_script
    assert multibyte_capture["script_inventory_omitted_count"] == 1
    assert "capture_error" not in multibyte_capture


def test_real_chromium_captures_url_less_main_frame_eval_source_without_side_fetch():
    import os
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from playwright.sync_api import sync_playwright

    chrome = Path(os.environ.get("CHROME_EXECUTABLE",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    if not chrome.is_file():
        pytest.skip("local Chrome executable unavailable")

    class Handler(BaseHTTPRequestHandler):
        document = (b'<!doctype html><html><body><script>'
            b'eval("window.__runtimeFixture = 1;");'
            b'</script></body></html>')

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(self.document)))
            self.end_headers()
            self.wfile.write(self.document)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    dom_script = (Path(__file__).resolve().parents[1] / "desktop" /
        "dom-capture.js").read_text(encoding="utf-8")
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=str(chrome), headless=True)
            page = browser.new_page()
            recorder = IsolatedChromiumSourceRecorder(page, origin, dom_script)
            try:
                page.goto(origin + "/candidate", wait_until="load")
                capture = recorder.capture("/candidate", navigation_event="page_load")
                analysis = analyze_capture(capture, origin)
            finally:
                recorder.close()
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    runtime_scripts = [script for script in capture["scripts"] if "source_kind" in script]
    assert len(runtime_scripts) == 1
    assert runtime_scripts[0]["source_kind"] == "runtime_url_missing_main_frame"
    assert runtime_scripts[0]["path"] == "/__runtime__/url-missing-main-frame/1.js"
    assert capture["script_dom_binding"]["state"] == "partial"
    assert capture["script_dom_binding"]["unmatched_runtime_reason_counts"]["script_url_missing"] == 1
    assert capture["omitted_script_count"] == 0
    assert analysis["coverage"] == "partial"
    assert "runtimeFixture" not in json.dumps(analysis)


def test_out_of_scope_runtime_stays_unread_and_url_missing_main_frame_source_is_parsed():
    runtime_source = (
        "const input = location.hash; const secret = 'not-persisted'; "
        "document.body.innerHTML = input;"
    )
    recorder, cdp = _recorder(source_by_id={
        "script-1": "function show(x){ node.textContent=x; }",
        "foreign": "window.externalSecret = 'must-not-be-read';",
        "anonymous": runtime_source,
    })
    cdp.emit("Debugger.scriptParsed", _script("script-1", ORIGIN + "/app.js?secret=not-persisted"))
    cdp.emit("Debugger.scriptParsed", _script("foreign", "https://outside.invalid/private.js"))
    cdp.emit("Debugger.scriptParsed", _script("anonymous", ""))

    capture = recorder.capture("/profile", navigation_event="page_load")
    analysis = analyze_capture(capture, ORIGIN)
    record = build_successor(capture, analysis,
        {"target_origin": ORIGIN, "config": {"max_actions": 12}}, action_count=0)["record"]
    binding = capture["script_dom_binding"]

    assert binding["state"] == "partial"
    assert binding["matched_external_count"] == 1
    assert binding["unmatched_runtime_reason_counts"]["script_url_out_of_scope_or_unsupported"] == 1
    assert binding["unmatched_runtime_reason_counts"]["script_url_missing"] == 1
    assert capture["omitted_script_count"] == 1
    assert capture["scripts"][1] == {
        "path": "/__runtime__/url-missing-main-frame/1.js",
        "source": runtime_source,
        "source_kind": "runtime_url_missing_main_frame",
    }
    assert analysis["coverage"] == "partial"
    assert analysis["scripts"][1]["source_kind"] == "runtime_url_missing_main_frame"
    assert analysis["scripts"][1]["api_observations"]["source_categories"] == ["input"]
    assert record["observations"]["javascript_surface"]["source_coverage_class"] == "partial"
    assert record["observations"]["javascript_surface"]["source_category"] == "input"
    fetched_script_ids = [args["scriptId"] for name, args in cdp.calls
        if name == "Debugger.getScriptSource"]
    assert fetched_script_ids == ["script-1", "anonymous"]
    assert not any(name.startswith("Network.") for name, _args in cdp.calls)
    assert "outside.invalid" not in json.dumps(capture)
    assert "must-not-be-read" not in json.dumps(analysis)
    assert "not-persisted" not in json.dumps(analysis)
    assert "not-persisted" not in json.dumps(record)
    assert "secret=not-persisted" not in json.dumps(capture)
    recorder.close()


def test_binding_reports_why_dom_scripts_are_unmatched_without_retaining_source_or_urls():
    dom = _dom_capture(scripts=[
        {"executable": True, "srcPresent": True,
         "srcUrl": "https://outside.invalid/private-script.js"},
        {"executable": True, "srcPresent": True,
         "srcUrl": ORIGIN + "/not-loaded.js?private=marker"},
        {"executable": True, "srcPresent": False,
         "source": "const privateValue='not-persisted';"},
        {"executable": True, "srcPresent": False, "sourceUnavailable": True},
    ])
    recorder, _cdp = _recorder(dom=dom)
    capture = recorder.capture("/profile", navigation_event="page_load")

    binding = capture["script_dom_binding"]
    assert binding["state"] == "partial"
    assert binding["unmatched_dom_count"] == 4
    assert binding["unmatched_dom_reason_counts"] == {
        "source_unavailable": 1,
        "external_source_out_of_scope_or_unsupported": 1,
        "external_source_not_runtime_matched": 1,
        "inline_source_not_runtime_matched": 1,
        "dom_source_unavailable": 0,
        "inventory_truncated": 0,
    }
    analysis = analyze_capture(capture, ORIGIN)
    record = build_successor(capture, analysis, {"config": {"max_actions": 4}},
        action_count=0)["record"]
    assert record["observations"]["javascript_surface"]["source_coverage_class"] == "partial"
    rendered = json.dumps({"capture": capture, "analysis": analysis, "record": record})
    for private in ("outside.invalid", "private-script.js", "not-loaded.js", "private=marker",
                    "privateValue", "not-persisted"):
        assert private not in rendered

    invalid_binding = dict(binding, unmatched_dom_reason_counts={
        **binding["unmatched_dom_reason_counts"], "inline_source_not_runtime_matched": 0})
    invalid_capture = dict(capture, script_dom_binding=invalid_binding)
    with pytest.raises(ValueError, match="unmatched_dom_reason_count_mismatch"):
        analyze_capture(invalid_capture, ORIGIN)
    recorder.close()


def test_page_change_during_cdp_source_read_aborts_capture():
    recorder, cdp = _recorder()
    cdp.emit("Debugger.scriptParsed", _script("script-1", ORIGIN + "/app.js"))
    cdp.on_get_source = lambda _script_id: cdp.emit(
        "Debugger.scriptParsed", _script("late-script", ORIGIN + "/late.js"))

    with pytest.raises(RuntimeError, match="browser_source_page_changed_during_capture"):
        recorder.capture("/profile", navigation_event="page_load")
    recorder.close()


def test_recorder_rejects_mismatched_route_and_origin_before_cdp_capture():
    recorder, cdp = _recorder()
    with pytest.raises(RuntimeError, match="browser_source_target_route_mismatch"):
        recorder.capture("/other", navigation_event="page_load")
    assert not any(name == "Runtime.evaluate" for name, _args in cdp.calls)
    recorder.close()
