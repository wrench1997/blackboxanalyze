"""Cross-language parity against the single authoritative JS decision.

`desktop/scoped-request-decision.cjs` is now the one place the JavaScript side
decides whether a passive request may be forwarded: both real execution points
(the desktop task proxy and the container admission policy) delegate to it.

This file compares the Python gate (`ProductionSafetyGate`) against that shared
decision directly, rather than against one of the two callers. Comparing against
a caller would leave a gap: if a caller stopped delegating, a caller-based
parity test could still pass while the real path drifted.

The matrix is deliberately wider than the earlier one: it covers request-body
handling, transfer-encoding, explicit zero length, encoded and traversal path
aliases, sensitive-query aliases, and both budget axes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from app.production_web_mode import (
    GateVerdict,
    ProductionRequestIntent,
    ProductionRunState,
    ProductionSafetyGate,
    ProductionScopeContract,
    ProductionWebMode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JS_DECISION_MODULE = REPO_ROOT / "desktop" / "scoped-request-decision.cjs"
JS_SCOPE_MODULE = REPO_ROOT / "desktop" / "authorized-web-scope.cjs"

ORIGIN = "https://app.example.test"
JS_ORIGIN = "http://app.example.test"
PIN = {ORIGIN: ("93.184.216.34",)}
EXCLUDED = ("/private",)
MAX_REQUESTS = 100
MAX_CONCURRENCY = 2

# (method, path, headers, requests_sent, active_requests, note)
# Budget rows are filled in at run time from the contract limits the JavaScript
# validator actually produced, so both sides are driven with the same numbers.
# The two validators cap max_requests differently (Python default 100, JS 200),
# and comparing budget behaviour across different caps would be a false
# disagreement rather than a real one.
MATRIX: list[tuple[str, str, dict, str, str, str]] = [
    ("GET", "/ok", {}, "0", "0", "plain GET"),
    ("HEAD", "/ok", {}, "0", "0", "HEAD"),
    ("OPTIONS", "/ok", {}, "0", "0", "OPTIONS"),
    ("POST", "/ok", {}, "0", "0", "POST without body"),
    ("PUT", "/ok", {}, "0", "0", "PUT"),
    ("DELETE", "/ok", {}, "0", "0", "DELETE"),
    ("PATCH", "/ok", {}, "0", "0", "PATCH"),
    ("GET", "/ok", {"content-length": "5"}, "0", "0", "GET with body"),
    ("GET", "/ok", {"transfer-encoding": "chunked"}, "0", "0", "GET chunked"),
    ("GET", "/ok", {"content-length": "0"}, "0", "0", "explicit zero length"),
    ("GET", "/private", {}, "0", "0", "excluded prefix exact"),
    ("GET", "/private/x", {}, "0", "0", "excluded prefix child"),
    ("GET", "/%70rivate/x", {}, "0", "0", "encoded excluded path"),
    ("GET", "/PRIVATE/x", {}, "0", "0", "uppercase excluded path"),
    ("GET", "/a/../private/x", {}, "0", "0", "traversal into exclusion"),
    ("GET", "/public/admin/destructive/run", {}, "0", "0", "prefix is not a substring"),
    ("GET", "/ok?session=secret", {}, "0", "0", "sensitive query"),
    ("GET", "/ok?auth_token=opaque", {}, "0", "0", "sensitive query alias"),
    ("GET", "/ok?page=2", {}, "0", "0", "harmless query"),
    ("GET", "/ok", {}, "max-1", "0", "budget one remaining"),
    ("GET", "/ok", {}, "max", "0", "request budget exhausted"),
    ("GET", "/ok", {}, "0", "conc-1", "concurrency one free"),
    ("GET", "/ok", {}, "0", "conc", "concurrency exhausted"),
]


def _resolve_budget(token: str, limit: int) -> int:
    """Resolve a budget token against a contract limit."""
    if token == "max":
        return limit
    if token == "max-1":
        return max(limit - 1, 0)
    if token == "conc":
        return limit
    if token == "conc-1":
        return max(limit - 1, 0)
    return int(token)


def _node_executable() -> str | None:
    """Locate node without assuming it is on PATH (see AGENTS.md trap 1)."""
    candidates = [
        os.environ.get("BBA_NODE"),
        os.environ.get("NODE_EXE"),
        r"C:\Users\Texie\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\node\bin\node.exe",
        shutil.which("node"),
        shutil.which("node.exe"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def _contract() -> ProductionScopeContract:
    return ProductionScopeContract(
        scope_id="scope-authority-parity",
        authorization_reference="LOCAL-AUTHORITY-PARITY",
        base_origins=(ORIGIN,),
        dns_pins=PIN,
        mode=ProductionWebMode.PASSIVE,
        excluded_path_prefixes=EXCLUDED,
        max_requests=MAX_REQUESTS,
        max_concurrency=MAX_CONCURRENCY,
    )


def _python_verdicts(max_requests: int, max_concurrency: int) -> list[str]:
    contract = ProductionScopeContract(
        scope_id="scope-authority-parity",
        authorization_reference="LOCAL-AUTHORITY-PARITY",
        base_origins=(ORIGIN,),
        dns_pins=PIN,
        mode=ProductionWebMode.PASSIVE,
        excluded_path_prefixes=EXCLUDED,
        max_requests=max_requests,
        max_concurrency=max_concurrency,
    )
    verdicts = []
    for method, path, headers, requests_token, active_token, _note in MATRIX:
        intent = ProductionRequestIntent(
            url=ORIGIN + path,
            method=method,
            resolved_ip="93.184.216.34",
            # The Python gate models a body by SIZE (request_body_bytes), not by
            # header presence: 0 bytes is allowed, any positive size is blocked in
            # passive mode. Map the header facts onto that model so the two sides
            # are compared on the same question.
            request_body_bytes=_body_bytes_from_headers(headers),
        )
        state = ProductionRunState(
            requests_sent=_resolve_budget(requests_token, max_requests),
            current_concurrency=_resolve_budget(active_token, max_concurrency),
        )
        decision = ProductionSafetyGate.evaluate(contract, intent, state)
        verdicts.append(decision.verdict.value)
    return verdicts


def _body_bytes_from_headers(headers: dict) -> int:
    """Translate header facts into the byte-size model the Python gate uses."""
    if headers.get("transfer-encoding"):
        return 1  # chunked: a body is present, exact size unknown
    raw = headers.get("content-length")
    if raw is None:
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 1


JS_AUTHORITY_SCRIPT = r"""
const scopeMod = require(process.env.BBA_SCOPE_MODULE);
const { decideScopedRequest } = require(process.env.BBA_DECISION_MODULE);
const payload = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const origin = payload.jsOrigin;
const contract = scopeMod.buildPassiveWebScope({
  targetUrl: origin + '/',
  authorizationReference: 'LOCAL-AUTHORITY-PARITY',
  dnsPins: payload.pin,
  excludedPaths: payload.excluded,
});
// Report the contract's own limits so the Python side can be driven with the
// same numbers. The two validators cap max_requests differently, and comparing
// budget behaviour across different limits would be a false disagreement.
const limits = { maxRequests: contract.max_requests, maxConcurrency: contract.max_concurrency };
const out = payload.cases.map(item => {
  try {
    const decision = decideScopedRequest({
      contract,
      method: item.method,
      headers: item.headers,
      url: new URL(origin + item.path),
      requestsSent: item.requestsSent,
      activeRequests: item.activeRequests,
    });
    return { allowed: decision.allowed, reason: decision.reason, error: null };
  } catch (error) {
    return { allowed: null, reason: null, error: String(error && error.message || error) };
  }
});
process.stdout.write(JSON.stringify({ limits, rows: out }));
"""


def _js_verdicts() -> tuple[dict, list[dict]]:
    node = _node_executable()
    if node is None:
        pytest.skip(
            "node executable not found; set BBA_NODE to run the cross-language parity check. "
            "This is a real coverage gap, not a passing result."
        )
    environment = dict(os.environ)
    environment["BBA_SCOPE_MODULE"] = str(JS_SCOPE_MODULE)
    environment["BBA_DECISION_MODULE"] = str(JS_DECISION_MODULE)

    def run(cases: list[dict]) -> dict:
        payload = {
            "jsOrigin": JS_ORIGIN,
            "pin": PIN[ORIGIN],
            "excluded": list(EXCLUDED),
            "cases": cases,
        }
        completed = subprocess.run(
            [node, "-e", JS_AUTHORITY_SCRIPT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(REPO_ROOT),
            env=environment,
        )
        if completed.returncode != 0:
            pytest.fail(f"node authority harness failed: {completed.stderr.strip()[:800]}")
        return json.loads(completed.stdout)

    # First pass: ask the validator for its own limits (no budget rows needed).
    probe = run([])
    limits = probe["limits"]

    # Second pass: replay the full matrix with budget tokens resolved against
    # those limits, so both sides see identical numbers.
    cases = [
        {
            "method": method,
            "path": path,
            "headers": headers,
            "requestsSent": _resolve_budget(requests_token, limits["maxRequests"]),
            "activeRequests": _resolve_budget(active_token, limits["maxConcurrency"]),
        }
        for method, path, headers, requests_token, active_token, _note in MATRIX
    ]
    return limits, run(cases)["rows"]


def test_python_gate_agrees_with_the_shared_javascript_decision() -> None:
    """The Python gate and the one authoritative JS decision must not diverge."""
    limits, js = _js_verdicts()
    assert len(js) == len(MATRIX)
    python_verdicts = _python_verdicts(limits["maxRequests"], limits["maxConcurrency"])

    mismatches = []
    for (method, path, headers, requests_token, active_token, note), py_verdict, js_row in zip(
        MATRIX, python_verdicts, js
    ):
        context = (
            f"{note}: {method} {path} headers={headers} "
            f"requestsSent={requests_token} active={active_token}"
        )
        if js_row["error"] is not None:
            mismatches.append(f"{context} -> js raised {js_row['error']}")
            continue
        py_admitted = py_verdict == GateVerdict.ALLOW.value
        if py_admitted != js_row["allowed"]:
            mismatches.append(
                f"{context} -> python={py_verdict} js={js_row['allowed']} ({js_row['reason']})"
            )
    assert not mismatches, (
        f"Python gate and shared JS decision disagree "
        f"(contract max_requests={limits['maxRequests']}, "
        f"max_concurrency={limits['maxConcurrency']}):\n" + "\n".join(mismatches)
    )


def test_matrix_exercises_both_verdicts_and_every_rule_axis() -> None:
    """A matrix that only allows (or only blocks) would agree trivially."""
    limits, _js = _js_verdicts()
    verdicts = _python_verdicts(limits["maxRequests"], limits["maxConcurrency"])
    assert set(verdicts) == {GateVerdict.ALLOW.value, GateVerdict.BLOCK.value}, set(verdicts)

    allowed = sum(1 for v in verdicts if v == GateVerdict.ALLOW.value)
    blocked = len(MATRIX) - allowed
    assert allowed >= 5, f"only {allowed} allowed rows; matrix is too permissive to be meaningful"
    assert blocked >= 5, f"only {blocked} blocked rows; matrix is too strict to be meaningful"


def test_shared_decision_is_the_only_javascript_authority() -> None:
    """Both real execution points must still delegate to the shared decision."""
    callers = [
        REPO_ROOT / "desktop" / "task-local-proxy.cjs",
        REPO_ROOT / "browser-isolation" / "scoped-http-policy.cjs",
    ]
    problems = []
    for file in callers:
        source = file.read_text(encoding="utf-8")
        if "scoped-request-decision.cjs" not in source:
            problems.append(f"{file.name}: does not require the shared decision module")
        if "decideScopedRequest(" not in source:
            problems.append(f"{file.name}: does not call decideScopedRequest")
    assert not problems, "\n".join(problems)
