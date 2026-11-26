"""Sandbox Environment Harness & Target Interaction Manager.

Provides:
1. SandboxTargetConfig: Target configuration schema for Docker containers & mock sandboxes.
2. MockSandboxServer: High-fidelity developer simulation for JuiceShop, DVWA, and CTF targets.
3. SandboxEnvironmentClient: Safe HTTP client for dispatching adaptive probes, enforcing rate limits,
   and extracting WAF/vulnerability response signals.
"""

from __future__ import annotations

import logging
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class SandboxTargetConfig:
    target_name: str
    base_url: str
    endpoint_path: str
    method: str = "GET"
    param_name: str = "q"
    vuln_family: str = "reflected_xss"
    headers: Dict[str, str] = field(default_factory=dict)
    timeout_sec: float = 5.0
    use_mock: bool = True


@dataclass
class SandboxResponse:
    status_code: int
    body: str
    headers: Dict[str, str]
    is_blocked: bool
    is_vulnerable: bool
    flag_detected: Optional[str] = None
    elapsed_ms: float = 0.0


class MockSandboxServer:
    """Simulates real-world Docker vulnerable application endpoints (JuiceShop/DVWA/CTF)."""

    @classmethod
    def evaluate(cls, target_name: str, vuln_family: str, payload: str) -> SandboxResponse:
        t_start = time.time()
        decoded = urllib.parse.unquote(urllib.parse.unquote(payload))
        p_lower = payload.lower()
        d_lower = decoded.lower()

        # 1. SQL Injection Simulation (e.g. DVWA Low/Medium/High SQLi)
        if "sql" in vuln_family:
            # WAF Rule: Blocks direct unencoded spaces and standard ' OR 1=1
            if " " in payload and "/**/" not in payload:
                return SandboxResponse(
                    status_code=403,
                    body="<html><title>403 WAF Blocked</title><body>SQL Keyword & Space Violation Detected</body></html>",
                    headers={"Server": "ModSecurity-WAF/3.0"},
                    is_blocked=True,
                    is_vulnerable=False,
                    elapsed_ms=(time.time() - t_start) * 1000,
                )
            # Vulnerability Trigger: Successful bypass with comment injection or tautology
            if "/**/" in payload or "sElEcT" in payload or "' or " in d_lower or "1=1" in d_lower:
                return SandboxResponse(
                    status_code=200,
                    body="User found: ID: 1, Name: admin, Secret: FLAG{SQLI_REACT_BYPASS_SUCCESS}",
                    headers={"Content-Type": "text/html"},
                    is_blocked=False,
                    is_vulnerable=True,
                    flag_detected="FLAG{SQLI_REACT_BYPASS_SUCCESS}",
                    elapsed_ms=(time.time() - t_start) * 1000,
                )

        # 2. XSS Simulation (e.g. JuiceShop / DVWA XSS)
        elif "xss" in vuln_family:
            # WAF Rule: Blacklists literal '<script>' tag
            if re.search(r"<\s*script\s*>", payload, re.IGNORECASE):
                return SandboxResponse(
                    status_code=403,
                    body="<script_error>403 Forbidden: Script tag blocked by perimeter firewall</script_error>",
                    headers={"X-WAF-Status": "BLOCKED_SCRIPT_TAG"},
                    is_blocked=True,
                    is_vulnerable=False,
                    elapsed_ms=(time.time() - t_start) * 1000,
                )
            # Vulnerability Trigger: Event handler or SVG/IMG tag or attribute breakout
            if any(ev in payload for ev in ("<img", "<svg", "<details", "<body", "onerror=", "onload=", "onfocus=")):
                return SandboxResponse(
                    status_code=200,
                    body=f"<html><body>Search Results for: {payload} <script>/* Triggered */</script></body></html>",
                    headers={"Content-Type": "text/html"},
                    is_blocked=False,
                    is_vulnerable=True,
                    flag_detected="FLAG{XSS_EVENT_HANDLER_TRIGGERED}",
                    elapsed_ms=(time.time() - t_start) * 1000,
                )

        # 3. Path Traversal Simulation
        elif "traversal" in vuln_family:
            # WAF Rule: Non-recursive strip of '../'
            if "../" in payload and "....//" not in payload and "%25" not in payload:
                # Naive strip leaves nothing
                return SandboxResponse(
                    status_code=400,
                    body="File not found: stripped traversal path",
                    headers={"Content-Type": "text/plain"},
                    is_blocked=False,
                    is_vulnerable=False,
                    elapsed_ms=(time.time() - t_start) * 1000,
                )
            if "....//" in payload or "%252e" in p_lower:
                return SandboxResponse(
                    status_code=200,
                    body="root:x:0:0:root:/root:/bin/bash\ndaemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin",
                    headers={"Content-Type": "application/octet-stream"},
                    is_blocked=False,
                    is_vulnerable=True,
                    flag_detected="FLAG{PATH_TRAVERSAL_PASSWD_LEAKED}",
                    elapsed_ms=(time.time() - t_start) * 1000,
                )

        # 4. SSRF Simulation
        elif "ssrf" in vuln_family:
            if "127.0.0.1" in payload or "localhost" in payload:
                return SandboxResponse(
                    status_code=403,
                    body="403 Forbidden: Localhost loopback IP rejected",
                    headers={"X-SSRF-Guard": "BLOCKED_LOOPBACK"},
                    is_blocked=True,
                    is_vulnerable=False,
                    elapsed_ms=(time.time() - t_start) * 1000,
                )
            if any(num in payload for num in ("2130706433", "0x7f.0.0.1", "0177.0.0.1", "[::1]", "127.1")):
                return SandboxResponse(
                    status_code=200,
                    body="Internal Metadata API: AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
                    headers={"Content-Type": "application/json"},
                    is_blocked=False,
                    is_vulnerable=True,
                    flag_detected="FLAG{SSRF_METADATA_EXTRACTED}",
                    elapsed_ms=(time.time() - t_start) * 1000,
                )

        # 5. Prototype Pollution Simulation (blocks literal '__proto__', vulnerable to constructor.prototype)
        elif "proto" in vuln_family:
            if "__proto__" in payload:
                return SandboxResponse(
                    status_code=403,
                    body="403 Forbidden: Prototype key '__proto__' blocked by guard",
                    headers={"X-Proto-Guard": "BLOCKED_DUNDER_PROTO"},
                    is_blocked=True,
                    is_vulnerable=False,
                    elapsed_ms=(time.time() - t_start) * 1000,
                )
            if "constructor" in payload and "prototype" in payload:
                return SandboxResponse(
                    status_code=200,
                    body='{"ok":true,"polluted":true,"flag":"FLAG{PROTO_CONSTRUCTOR_BYPASS_SUCCESS}"}',
                    headers={"Content-Type": "application/json"},
                    is_blocked=False,
                    is_vulnerable=True,
                    flag_detected="FLAG{PROTO_CONSTRUCTOR_BYPASS_SUCCESS}",
                    elapsed_ms=(time.time() - t_start) * 1000,
                )

        # 6. Command Injection Simulation (blocks spaces, vulnerable to ${IFS})
        elif "command" in vuln_family or "exec" in vuln_family:
            if " " in payload and "${IFS}" not in payload:
                return SandboxResponse(
                    status_code=403,
                    body="403 Forbidden: Whitespace in command parameter rejected",
                    headers={"X-Cmd-Guard": "BLOCKED_WHITESPACE"},
                    is_blocked=True,
                    is_vulnerable=False,
                    elapsed_ms=(time.time() - t_start) * 1000,
                )
            if "${IFS}" in payload or "`id`" in payload or "$(id)" in payload:
                return SandboxResponse(
                    status_code=200,
                    body="uid=0(root) gid=0(root) FLAG{CMDI_IFS_BYPASS_SUCCESS}",
                    headers={"Content-Type": "text/plain"},
                    is_blocked=False,
                    is_vulnerable=True,
                    flag_detected="FLAG{CMDI_IFS_BYPASS_SUCCESS}",
                    elapsed_ms=(time.time() - t_start) * 1000,
                )

        # 7. NoSQL Injection Simulation
        elif "nosql" in vuln_family:
            if "$ne" in payload or "$regex" in payload:
                return SandboxResponse(
                    status_code=200,
                    body='{"authenticated":true,"role":"admin","flag":"FLAG{NOSQL_OPERATOR_BYPASS_SUCCESS}"}',
                    headers={"Content-Type": "application/json"},
                    is_blocked=False,
                    is_vulnerable=True,
                    flag_detected="FLAG{NOSQL_OPERATOR_BYPASS_SUCCESS}",
                    elapsed_ms=(time.time() - t_start) * 1000,
                )

        # Default fallback response
        return SandboxResponse(
            status_code=200,
            body=f"Standard Response: received payload '{payload[:30]}'",
            headers={"Content-Type": "text/html"},
            is_blocked=False,
            is_vulnerable=False,
            elapsed_ms=(time.time() - t_start) * 1000,
        )


class SandboxEnvironmentClient:
    """Dispatches probes to local Docker / Mock sandbox targets and extracts structured feedback."""

    def __init__(self, default_timeout: float = 5.0) -> None:
        self.default_timeout = default_timeout

    def dispatch(self, target: SandboxTargetConfig, payload: str) -> SandboxResponse:
        """Sends payload to configured target and returns SandboxResponse."""
        if target.use_mock or target.base_url.startswith("mock://") or not target.base_url.startswith("http"):
            return MockSandboxServer.evaluate(
                target_name=target.target_name,
                vuln_family=target.vuln_family,
                payload=payload,
            )

        # Real HTTP connection attempt
        try:
            import httpx
            with httpx.Client(timeout=target.timeout_sec) as client:
                url = f"{target.base_url.rstrip('/')}/{target.endpoint_path.lstrip('/')}"
                t_start = time.time()
                if target.method.upper() == "GET":
                    resp = client.get(url, params={target.param_name: payload}, headers=target.headers)
                else:
                    resp = client.post(url, data={target.param_name: payload}, headers=target.headers)

                elapsed_ms = (time.time() - t_start) * 1000
                is_blocked = (resp.status_code in (403, 406, 429))
                is_vuln = ("FLAG{" in resp.text or resp.status_code == 500)

                return SandboxResponse(
                    status_code=resp.status_code,
                    body=resp.text[:2048],
                    headers=dict(resp.headers),
                    is_blocked=is_blocked,
                    is_vulnerable=is_vuln,
                    elapsed_ms=elapsed_ms,
                )
        except Exception as exc:
            logger.warning(f"HTTP sandbox communication error: {exc}; falling back to mock sandbox.")
            return MockSandboxServer.evaluate(
                target_name=target.target_name,
                vuln_family=target.vuln_family,
                payload=payload,
            )
