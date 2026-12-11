"""验证 bba_pen_test（app.pen_test_server）放开非 localhost 目标并保持同源收敛。"""

from __future__ import annotations

import os
import pytest

import asyncio
import httpx
from app.pen_test_server import (
    _detect_waf_block,
    _extract_tech_fingerprints,
    _validate_target_url,
    analyze_target,
    build_probe_plan,
)


def test_validate_target_url_allows_remote_and_lan_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BBA_REQUIRE_LOOPBACK_PROBES", raising=False)
    assert _validate_target_url("https://example.com/search?q=1") == "https://example.com/search?q=1"
    assert _validate_target_url("http://192.168.10.25:8080/login") == "http://192.168.10.25:8080/login"
    assert _validate_target_url("http://127.0.0.1:8082/lab/1") == "http://127.0.0.1:8082/lab/1"


def test_validate_target_url_keeps_same_origin_confinement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BBA_REQUIRE_LOOPBACK_PROBES", raising=False)
    assert (
        _validate_target_url("https://example.com/api/v1/user", allowed_target_url="https://example.com:443/")
        == "https://example.com/api/v1/user"
    )
    with pytest.raises(ValueError, match="同源"):
        _validate_target_url("https://evil.example.org/steal", allowed_target_url="https://example.com/")


def test_validate_target_url_respects_opt_in_loopback_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BBA_REQUIRE_LOOPBACK_PROBES", "1")
    assert _validate_target_url("http://127.0.0.1:8082/") == "http://127.0.0.1:8082/"
    with pytest.raises(ValueError, match="localhost"):
        _validate_target_url("https://example.com/")


def test_build_probe_plan_accepts_remote_target_and_filters_cross_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BBA_REQUIRE_LOOPBACK_PROBES", raising=False)
    manifest = {
        "target_url": "https://app.example.com/",
        "routes": [
            {"method": "GET", "url": "https://app.example.com/search?q=test", "path": "/search", "query_params": {"q": "test"}},
            {"method": "GET", "url": "https://thirdparty.other.com/track?id=1", "path": "/track", "query_params": {"id": "1"}},
        ],
    }
    analysis = {"recommended_families": ["reflected_xss"], "potential_vulnerabilities": []}
    plan = build_probe_plan(manifest, analysis)
    assert len(plan) == 1
    assert plan[0]["route"]["url"] == "https://app.example.com/search?q=test"


def test_p1_p2_fingerprints_surface_inventory_and_waf_detection() -> None:
    fps = _extract_tech_fingerprints(
        {"Server": "nginx/1.24.0", "Set-Cookie": "JSESSIONID=1; Path=/, rememberMe=deleteMe; Path=/"},
        "<html><body>Powered by ylcms/3.2.1 & jeaf <script src='jquery-3.6.0.min.js'></script></body></html>",
        "https://app.example.com/cms/index.html",
    )
    comp_map = {item["component"]: item["version"] for item in fps}
    assert comp_map["nginx"] == "1.24.0"
    assert comp_map["ylcms"] == "3.2.1"
    assert comp_map["Apache Shiro"] is None
    assert comp_map["jQuery"] == "3.6.0"

    manifest = {
        "target_url": "https://app.example.com/",
        "get_count": 2,
        "post_count": 2,
        "fingerprints": fps,
        "routes": [
            {"method": "GET", "url": "https://app.example.com/loadAdverts.js.shtml?siteId=1", "path": "/loadAdverts.js.shtml", "query_params": {"siteId": "1"}},
            {"method": "POST", "url": "https://app.example.com/cms/upload", "path": "/cms/upload", "query_params": {"file": "a.png"}, "has_file_upload": True},
            {"method": "POST", "url": "https://app.example.com/cms/sitemanage/login", "path": "/cms/sitemanage/login", "query_params": {"user": "admin"}, "has_auth_fields": True},
        ],
    }
    analysis = asyncio.run(analyze_target(manifest))
    assert analysis["fingerprints"] == fps
    assert "/cms/upload" in analysis["surface_inventory"]["file_upload_routes"]
    assert "/cms/sitemanage/login" in analysis["surface_inventory"]["auth_routes"]
    assert "/loadAdverts.js.shtml" in analysis["surface_inventory"]["loader_or_ssrf_routes"]
    assert "ssrf_internal" in analysis["recommended_families"]
    assert "authorization_object" in analysis["recommended_families"]

    waf_resp = httpx.Response(403, headers={"Server": "cloudflare"}, text="Access Denied - Web Application Firewall")
    waf = _detect_waf_block(waf_resp, "sql_injection")
    assert waf["waf_detected"] is True
    assert waf["vendor"] == "Cloudflare"
    assert "comment_inject" in waf["evasion_hints"]
    assert "chunked_transfer" in waf["evasion_hints"]
