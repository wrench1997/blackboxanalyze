from __future__ import annotations

import asyncio
import html
import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from app.lab_active_probe import (
    ADAPTER_ONLY_FAMILIES,
    ALL_FAMILIES,
    build_probe_plan,
    crawl_target,
    run_active_lab_scan,
    validate_active_lab_target,
)
from app.lab_active_probe import _fetch


BASE = "http://127.0.0.1:8765"


def _manifest() -> dict:
    return {
        "schema_version": "sift-lab-crawl-manifest-v1",
        "target_origin": BASE,
        "routes": [
            {"method": "GET", "path": "/vuln/xss", "url": f"{BASE}/vuln/xss?q=base", "field_names": ["q"], "field_values": {"q": "base"}},
            {"method": "GET", "path": "/vuln/sql", "url": f"{BASE}/vuln/sql?id=1", "field_names": ["id"], "field_values": {"id": "1"}},
            {"method": "GET", "path": "/vuln/ssrf", "url": f"{BASE}/vuln/ssrf?url=http%3A%2F%2Fexample.invalid", "field_names": ["url"], "field_values": {"url": "http://example.invalid"}},
            {"method": "GET", "path": "/vuln/traversal", "url": f"{BASE}/vuln/traversal?file=synthetic", "field_names": ["file"], "field_values": {"file": "synthetic"}},
            {"method": "GET", "path": "/vuln/redirect", "url": f"{BASE}/vuln/redirect?next=/safe", "field_names": ["next"], "field_values": {"next": "/safe"}},
            {"method": "POST", "path": "/vuln/csrf", "url": f"{BASE}/vuln/csrf", "field_names": ["amount"], "field_values": {"amount": "1"}},
        ],
    }


def _response(request: httpx.Request) -> httpx.Response:
    parsed = urlsplit(str(request.url))
    query = {key: values[0] for key, values in parse_qs(parsed.query, keep_blank_values=True).items()}
    path = parsed.path
    if path == "/":
        body = b"""
        <a href='/vuln/xss?q=base'>xss</a>
        <a href='/vuln/sql?id=1'>sql</a>
        <a href='/vuln/ssrf?url=http%3A%2F%2Fexample.invalid'>ssrf</a>
        <a href='/vuln/traversal?file=synthetic'>traversal</a>
        <a href='/vuln/redirect?next=/safe'>redirect</a>
        <form method='post' action='/vuln/csrf'><input name='amount' value='1'></form>
        <a href='https://outside.invalid/nope'>outside</a>
        """
        return httpx.Response(200, headers={"content-type": "text/html"}, content=body, request=request)
    if path == "/vuln/xss":
        value = query.get("q", "")
        return httpx.Response(200, headers={"content-type": "text/html"}, content=f"<div>{value if '<span' in value else html.escape(value)}</div>".encode(), request=request)
    if path == "/vuln/sql":
        differential = "OR 1=1" in query.get("id", "") or query.get("id") == "'"
        body = {"shape": "differential" if differential else "baseline", "rows": 2 if differential else 1}
        return httpx.Response(200, headers={"content-type": "application/json"}, json=body, request=request)
    if path == "/vuln/ssrf":
        differential = "/internal/metadata" in query.get("url", "")
        body = {"marker": "SSRF_DIFFERENTIAL" if differential else "NO_INTERNAL_FETCH"}
        return httpx.Response(200, headers={"content-type": "application/json"}, json=body, request=request)
    if path == "/vuln/traversal":
        differential = ".." in query.get("file", "")
        body = {"marker": "TRAVERSAL_DIFFERENTIAL" if differential else "SAFE_FILE"}
        return httpx.Response(200, headers={"content-type": "application/json"}, json=body, request=request)
    if path == "/vuln/redirect":
        if query.get("next") == f"{BASE}/redirect-sink":
            return httpx.Response(302, headers={"location": f"{BASE}/redirect-sink"}, request=request)
        return httpx.Response(200, headers={"content-type": "application/json"}, json={"ok": True}, request=request)
    if path == "/vuln/csrf" and request.method == "POST":
        return httpx.Response(200, headers={"content-type": "application/json"}, json={"state_changed": True}, request=request)
    return httpx.Response(404, headers={"content-type": "application/json"}, json={"error": "not_found"}, request=request)


def _run(coro):
    return asyncio.run(coro)


def test_active_target_reuses_local_scope_gate(monkeypatch):
    assert validate_active_lab_target(f"{BASE}/start?q=base") == f"{BASE}/start?q=base"
    with pytest.raises(ValueError):
        validate_active_lab_target("https://outside.invalid/")
    with pytest.raises(ValueError):
        validate_active_lab_target(f"{BASE}/start?token=secret")


def test_scanner_projection_preserves_only_task_browser_receipt_reference():
    task_id = '11111111-1111-4111-8111-111111111111'
    receipt_ref = {
        'task_id': task_id, 'action_id': 'action-1',
        'preflight_sha256': 'a' * 64, 'session_id': 'fixture-session',
        'request_sha256': 'b' * 64, 'receipt_sha256': 'c' * 64,
        'execution_surface': 'electron_visible_browserview_session_fetch',
        'ignored': 'must not be copied',
    }

    def handler(request):
        return httpx.Response(200, headers={'content-type': 'application/json'},
            json={'rows': 1}, request=request,
            extensions={'bba_execution_receipt_ref': receipt_ref})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _fetch(client, 'GET', BASE + '/reset')

    projection, _body = _run(run())
    assert projection['task_browser_execution'] == {
        key: receipt_ref[key] for key in (
            'task_id', 'action_id', 'preflight_sha256', 'session_id',
            'request_sha256', 'receipt_sha256', 'execution_surface')
    }


def test_crawler_keeps_same_origin_links_and_forms_only():
    transport = httpx.MockTransport(_response)

    async def run():
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            return await crawl_target(client, BASE + "/", max_routes=20)

    manifest = _run(run())
    paths = {row["path"] for row in manifest["routes"]}
    assert {"/", "/vuln/xss", "/vuln/sql", "/vuln/ssrf", "/vuln/traversal", "/vuln/redirect", "/vuln/csrf"} <= paths
    assert all(urlsplit(row["url"]).netloc == "127.0.0.1:8765" for row in manifest["routes"])
    assert any(item["reason"] == "cross_origin_or_invalid_form" for item in manifest["skipped"]) is False


def test_plan_is_field_grounded_and_keeps_adapter_only_families_non_sendable():
    plan = build_probe_plan(_manifest(), families=ALL_FAMILIES, marker="sift-plan-01")
    assert any(item["family"] == "reflected_xss" and item["wire_send_allowed"] for item in plan)
    assert any(item["family"] == "sql_injection" and item["wire_send_allowed"] for item in plan)
    assert any(item["family"] == "ssrf_internal" and item["payload_ref"] == "ssrf.loopback_metadata" for item in plan)
    assert any(item["family"] == "path_traversal" for item in plan)
    assert any(item["family"] == "open_redirect" for item in plan)
    adapter_rows = [item for item in plan if item["family"] in ADAPTER_ONLY_FAMILIES]
    assert adapter_rows
    assert all(item["wire_send_allowed"] is False and item["status"] == "requires_target_adapter" for item in adapter_rows)
    authz_rows = [item for item in plan if item["family"] == "authorization_object"]
    assert authz_rows and all(item["wire_send_allowed"] is False and item["status"] == "requires_target_adapter" for item in authz_rows)
    for item in plan:
        if item.get("payload_manifest"):
            assert item["model_context_excludes_wire_payload"] is True
            assert all(str(key).casefold() not in {"authorization", "cookie", "token", "password"} for key in (item.get("candidate", {}).get("headers") or {}))


def test_sql_probe_variant_filters_the_scanner_to_the_model_selected_shape():
    boolean_plan=build_probe_plan(_manifest(),families=['sql_injection'],
        marker='sql-variant-01',probe_variant='boolean_shape')
    quote_plan=build_probe_plan(_manifest(),families=['sql_injection'],
        marker='sql-variant-02',probe_variant='quote_boundary')
    assert boolean_plan and quote_plan
    assert {row['variant'] for row in boolean_plan}=={'boolean_shape'}
    assert {row['variant'] for row in quote_plan}=={'quote_boundary'}
    assert len(boolean_plan)+len(quote_plan)==4
    with pytest.raises(ValueError,match='invalid_sql_probe_variant'):
        build_probe_plan(_manifest(),families=['sql_injection'],probe_variant='union_exfiltration')
    with pytest.raises(ValueError,match='invalid_sql_probe_variant'):
        build_probe_plan(_manifest(),families=['reflected_xss'],probe_variant='quote_boundary')
    with pytest.raises(ValueError,match='invalid_sql_probe_variant'):
        build_probe_plan(_manifest(),families=['sql_injection','reflected_xss'],
            probe_variant='quote_boundary')


def test_active_scan_sends_multiple_probe_families_and_never_stores_bodies():
    transport = httpx.MockTransport(_response)
    result = _run(
        run_active_lab_scan(
            BASE + "/",
            operator_confirmed=True,
            allow_stateful=True,
            fresh_reset_attested=True,
            families=["reflected_xss", "sql_injection", "ssrf_internal", "path_traversal", "open_redirect", "csrf_state_change", "command_injection", "ldap_injection"],
            max_routes=20,
            max_probes=64,
            http_transport=transport,
        )
    )
    assert result["counts"]["sent"] >= 6
    assert result["counts"]["candidate"] >= 5
    assert result["counts"]["adapter_required"] >= 1
    assert result["counts"]["confirmed_positive"] == 0
    assert result["typed_oracle"]["available"] is False
    assert result["promotion"] == {"training": False, "memory": False, "payload_catalog": False, "vulnerability_claim": False}
    for probe in result["probes"]:
        assert probe.get("raw_response_body_stored", False) is False
        if probe.get("status") == "sent":
            encoded = json.dumps(probe).casefold()
            assert '"raw_response_body":' not in encoded
            assert '"response_body":' not in encoded


def test_stateful_probe_abstains_without_explicit_stateful_lane():
    transport = httpx.MockTransport(_response)
    result = _run(
        run_active_lab_scan(
            BASE + "/",
            operator_confirmed=True,
            allow_stateful=False,
            families=["csrf_state_change"],
            max_routes=20,
            max_probes=16,
            http_transport=transport,
        )
    )
    assert result["counts"]["sent"] == 0
    assert result["counts"]["blocked"] >= 1
    assert all(item["decision"] == "abstain" for item in result["probes"])


def test_active_scan_requires_operator_confirmation_before_network():
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return _response(request)

    with pytest.raises(ValueError, match="operator_confirmed"):
        _run(
            run_active_lab_scan(
                BASE + "/",
                operator_confirmed=False,
                http_transport=httpx.MockTransport(handler),
            )
        )
    assert called is False
