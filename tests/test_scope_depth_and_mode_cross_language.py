"""Cross-language parity for navigation depth and mode semantics.

Companion to `test_scope_rules_cross_language.py`, which covers excluded paths.
This file covers the two axes where the Python gate and the JavaScript gate
differ most, and pins down exactly where they agree and where they cannot.

Measured 2026-11-09:

* Depth: all three implementations use the same `max_depth + 1` allowance.
  Python allows `depth <= max_depth` (block at `max_depth + 1`); the CDP fixture
  guard allows `max_depth + 1` main-frame Documents; `desktop/main.cjs` blocks
  when `scopeMainFrameNavigations >= max_depth + 1`. One off-by-one convention,
  three copies.
* Mode: the JavaScript contract accepts only `production_passive`. It rejects
  `production_safe_verify` and `staging_typed_verify` at validation time, so the
  two lanes cannot diverge at request time -- they are unreachable on that side.
* Passive lane: on the shared 8-case request matrix the two gates agree 8/8.

The point of this file is to make a one-sided edit fail loudly, and to record
that the non-passive lanes have no JavaScript counterpart at all.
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
JS_SCOPE_MODULE = REPO_ROOT / "desktop" / "authorized-web-scope.cjs"
JS_POLICY_MODULE = REPO_ROOT / "browser-isolation" / "scoped-http-policy.cjs"

ORIGIN = "https://app.example.test"
JS_ORIGIN = "http://app.example.test"
PIN = {ORIGIN: ("93.184.216.34",)}
EXCLUDED = ("/private",)

# (method, path, note) -- the passive-lane request matrix both gates can answer.
PASSIVE_MATRIX: list[tuple[str, str, str]] = [
    ("GET", "/ok", "plain GET"),
    ("HEAD", "/ok", "HEAD"),
    ("OPTIONS", "/ok", "OPTIONS"),
    ("POST", "/ok", "POST without body"),
    ("PUT", "/ok", "PUT"),
    ("GET", "/private/x", "excluded path"),
    ("GET", "/ok?session=secret", "sensitive query"),
    ("GET", "/ok?page=2", "harmless query"),
]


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


def _run_node(script: str, payload: dict) -> object:
    node = _node_executable()
    if node is None:
        pytest.skip(
            "node executable not found; set BBA_NODE to run the cross-language parity check. "
            "This is a real coverage gap, not a passing result."
        )
    environment = dict(os.environ)
    environment["BBA_SCOPE_MODULE"] = str(JS_SCOPE_MODULE)
    environment["BBA_POLICY_MODULE"] = str(JS_POLICY_MODULE)
    completed = subprocess.run(
        [node, "-e", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(REPO_ROOT),
        env=environment,
    )
    if completed.returncode != 0:
        pytest.fail(f"node parity harness failed: {completed.stderr.strip()[:800]}")
    return json.loads(completed.stdout)


def _contract(mode: ProductionWebMode) -> ProductionScopeContract:
    return ProductionScopeContract(
        scope_id="scope-parity",
        authorization_reference="LOCAL-PARITY",
        base_origins=(ORIGIN,),
        dns_pins=PIN,
        mode=mode,
        excluded_path_prefixes=EXCLUDED,
        approved_idempotent_routes=("POST /ok",),
        approved_stateful_routes=("POST /ok",),
    )


def _python_passive_verdicts() -> list[str]:
    contract = _contract(ProductionWebMode.PASSIVE)
    verdicts = []
    for method, path, _note in PASSIVE_MATRIX:
        intent = ProductionRequestIntent(
            url=ORIGIN + path, method=method, resolved_ip="93.184.216.34"
        )
        decision = ProductionSafetyGate.evaluate(contract, intent, ProductionRunState())
        verdicts.append(decision.verdict.value)
    return verdicts


JS_PASSIVE_SCRIPT = r"""
const scopeMod = require(process.env.BBA_SCOPE_MODULE);
const { createScopedHttpPolicy } = require(process.env.BBA_POLICY_MODULE);
const payload = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
// scoped-http-policy.cjs is HTTP-only by design (it throws
// container_scope_origin_invalid for any other scheme), so the JS side of this
// matrix must run on http. The Python gate is scheme-agnostic for these rules.
const origin = payload.jsOrigin;
const scope = scopeMod.buildPassiveWebScope({
  targetUrl: origin + '/',
  authorizationReference: 'LOCAL-PARITY',
  dnsPins: payload.pin,
  excludedPaths: payload.excluded,
});
(async () => {
  const out = [];
  for (const item of payload.cases) {
    const policy = createScopedHttpPolicy(scope, origin + '/');
    const url = new URL(origin + item.path);
    let admitted;
    try {
      admitted = await policy.begin({ method: item.method, headers: {} }, url);
    } catch (error) {
      out.push({ admitted: null, error: String(error && error.message || error) });
      continue;
    }
    out.push({ admitted, error: null });
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def test_passive_lane_request_matrix_agrees_across_languages() -> None:
    """The one lane both gates implement must give the same answer per request."""
    js = _run_node(
        JS_PASSIVE_SCRIPT,
        {
            "jsOrigin": JS_ORIGIN,
            "pin": PIN[ORIGIN],
            "excluded": list(EXCLUDED),
            "cases": [{"method": m, "path": p} for m, p, _ in PASSIVE_MATRIX],
        },
    )
    assert isinstance(js, list) and len(js) == len(PASSIVE_MATRIX)

    python_verdicts = _python_passive_verdicts()
    mismatches = []
    for (method, path, note), py_verdict, js_row in zip(PASSIVE_MATRIX, python_verdicts, js):
        if js_row["error"] is not None:
            mismatches.append(f"{note}: js raised {js_row['error']}")
            continue
        py_admitted = py_verdict == GateVerdict.ALLOW.value
        if py_admitted != js_row["admitted"]:
            mismatches.append(
                f"{note}: {method} {path} python={py_verdict} js_admitted={js_row['admitted']}"
            )
    assert not mismatches, "passive-lane verdicts disagree:\n" + "\n".join(mismatches)


def test_passive_matrix_exercises_both_verdicts() -> None:
    """Guard against a matrix that trivially agrees because everything is allowed."""
    verdicts = set(_python_passive_verdicts())
    assert verdicts == {GateVerdict.ALLOW.value, GateVerdict.BLOCK.value}, verdicts


JS_MODE_SCRIPT = r"""
const scopeMod = require(process.env.BBA_SCOPE_MODULE);
const payload = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const base = scopeMod.buildPassiveWebScope({
  targetUrl: payload.origin + '/',
  authorizationReference: 'LOCAL-PARITY',
  dnsPins: payload.pin,
  excludedPaths: payload.excluded,
});
const out = payload.modes.map(mode => {
  try {
    const validated = scopeMod.validatePassiveWebScope({ ...base, mode });
    return { mode, accepted: true, error: null, echoed: validated.mode };
  } catch (error) {
    return { mode, accepted: false, error: String(error && error.message || error), echoed: null };
  }
});
process.stdout.write(JSON.stringify(out));
"""


def test_javascript_accepts_only_the_passive_mode() -> None:
    """Pin the structural gap: the JS contract has no non-passive lane."""
    modes = [mode.value for mode in ProductionWebMode]
    js = _run_node(
        JS_MODE_SCRIPT,
        {
            "origin": ORIGIN,
            "pin": PIN[ORIGIN],
            "excluded": list(EXCLUDED),
            "modes": modes,
        },
    )
    by_mode = {row["mode"]: row for row in js}
    assert by_mode[ProductionWebMode.PASSIVE.value]["accepted"] is True
    for non_passive in (ProductionWebMode.SAFE_VERIFY, ProductionWebMode.STAGING_TYPED_VERIFY):
        row = by_mode[non_passive.value]
        assert row["accepted"] is False, (
            f"{non_passive.value} is now accepted by the JavaScript contract; "
            "the non-passive lanes gained a JS counterpart and this test's "
            "premise (no JS lane to diverge) is no longer true"
        )
        assert "schema_invalid" in (row["error"] or ""), row["error"]


def test_python_supports_every_mode_the_javascript_side_rejects() -> None:
    """The Python gate must keep the lanes the JS side cannot express."""
    for mode in ProductionWebMode:
        contract = _contract(mode)
        assert contract.mode is mode
        intent = ProductionRequestIntent(
            url=ORIGIN + "/ok", method="GET", resolved_ip="93.184.216.34"
        )
        decision = ProductionSafetyGate.evaluate(contract, intent, ProductionRunState())
        assert decision.verdict == GateVerdict.ALLOW, f"{mode.value}: {decision.reason}"


# --- depth -----------------------------------------------------------------

DEPTH_CASES = [1, 2, 4]


def test_python_depth_boundary_is_max_depth_inclusive() -> None:
    """Python admits depth <= max_depth and blocks at max_depth + 1."""
    for max_depth in DEPTH_CASES:
        contract = ProductionScopeContract(
            scope_id="scope-depth",
            authorization_reference="LOCAL-DEPTH",
            base_origins=(ORIGIN,),
            dns_pins=PIN,
            max_depth=max_depth,
        )
        for depth in range(0, max_depth + 1):
            intent = ProductionRequestIntent(
                url=ORIGIN + "/p", depth=depth, resolved_ip="93.184.216.34"
            )
            decision = ProductionSafetyGate.evaluate(contract, intent, ProductionRunState())
            assert decision.verdict == GateVerdict.ALLOW, (
                f"max_depth={max_depth} depth={depth} should be allowed, got {decision.reason}"
            )
        over = ProductionRequestIntent(
            url=ORIGIN + "/p", depth=max_depth + 1, resolved_ip="93.184.216.34"
        )
        decision = ProductionSafetyGate.evaluate(contract, over, ProductionRunState())
        assert decision.verdict == GateVerdict.BLOCK
        assert decision.reason == "crawl_depth_exceeded"


JS_DEPTH_SCRIPT = r"""
const { createFixtureNavigationGuard } = require(process.env.BBA_DEPTH_GUARD);
const payload = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
(async () => {
  const out = [];
  for (const maxDepth of payload.depths) {
    const calls = [];
    let handler = null;
    const guard = await createFixtureNavigationGuard({
      frameId: 'main',
      maxDepth,
      // Only count per-request verdicts. Fetch.enable / Fetch.disable also go
      // through call() and must not be mistaken for an admitted navigation.
      call: async (method, params) => {
        if (method === 'Fetch.failRequest') calls.push('block');
        else if (method === 'Fetch.continueRequest') calls.push('allow');
      },
      subscribe: fn => { handler = fn; return () => {}; },
    });
    for (let index = 0; index < payload.attempts; index++) {
      await handler('Fetch.requestPaused', {
        resourceType: 'Document', frameId: 'main', requestId: 'r' + index,
      });
    }
    await new Promise(resolve => setTimeout(resolve, 30));
    const state = guard.state();
    out.push({ maxDepth, allowed: calls.filter(v => v === 'allow').length,
               blocked: calls.filter(v => v === 'block').length,
               count: state.count, failed: state.failed });
    await guard.close();
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def test_cdp_guard_allows_the_same_max_depth_plus_one_convention() -> None:
    """The CDP fixture guard must keep the same allowance as the Python gate.

    Python allows `depth <= max_depth`, i.e. `max_depth + 1` distinct levels
    counting the entry navigation. The guard allows `max_depth + 1` main-frame
    Documents. If either side changes its convention, this fails.
    """
    guard_path = REPO_ROOT / "browser-isolation" / "navigation-depth-fixture-guard.cjs"
    node = _node_executable()
    if node is None:
        pytest.skip("node executable not found; set BBA_NODE. This is a coverage gap, not a pass.")
    environment = dict(os.environ)
    environment["BBA_DEPTH_GUARD"] = str(guard_path)
    completed = subprocess.run(
        [node, "-e", JS_DEPTH_SCRIPT],
        input=json.dumps({"depths": DEPTH_CASES, "attempts": 8}),
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(REPO_ROOT),
        env=environment,
    )
    if completed.returncode != 0:
        pytest.fail(f"depth guard harness failed: {completed.stderr.strip()[:800]}")
    rows = json.loads(completed.stdout)
    assert len(rows) == len(DEPTH_CASES)

    for row in rows:
        max_depth = row["maxDepth"]
        # Python admits depths 0..max_depth inclusive => max_depth + 1 levels.
        expected_allowed = max_depth + 1
        assert row["allowed"] == expected_allowed, (
            f"max_depth={max_depth}: guard allowed {row['allowed']} navigations, "
            f"Python admits {expected_allowed} levels (depth 0..{max_depth})"
        )
        assert row["blocked"] == 8 - expected_allowed
        assert row["failed"] is False
