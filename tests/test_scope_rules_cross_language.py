"""Cross-language parity for the authorized web scope path rules.

The Python gate (`app/production_web_mode.py`) and the JavaScript gate
(`desktop/authorized-web-scope.cjs`) implement the same exclusion rules twice.
Until this file existed, no test referenced both layers: `tests/*.py` never
touched the JS gate and `desktop/*.test.cjs` never touched the Python gate. Each
side was self-consistent and nothing compared them.

This test feeds one corpus to both implementations and fails when they disagree,
so a one-sided edit cannot silently widen the scope on the other side.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.production_web_mode import scope_path_is_excluded

REPO_ROOT = Path(__file__).resolve().parents[1]
JS_SCOPE_MODULE = REPO_ROOT / "desktop" / "authorized-web-scope.cjs"

# (path, excluded_path_prefixes, note)
CORPUS: list[tuple[str, list[str], str]] = [
    ("/", ["/private"], "root is not excluded"),
    ("/ok", ["/private"], "unrelated path"),
    ("/private", ["/private"], "exact excluded prefix"),
    ("/private/x", ["/private"], "child of excluded prefix"),
    ("/private?q=1", ["/private"], "excluded prefix with query"),
    ("/private;session=opaque/x", ["/private"], "path parameter alias"),
    ("/%70rivate/x", ["/private"], "percent-encoded first character"),
    ("/%2570rivate/x", ["/private"], "double-encoded first character"),
    ("/PRIVATE/x", ["/private"], "uppercase alias"),
    ("/Private/x", ["/private"], "mixed-case alias"),
    ("/a/../private/x", ["/private"], "parent traversal into exclusion"),
    ("/./private/x", ["/private"], "current-directory segment"),
    ("/private%2fx", ["/private"], "encoded separator"),
    ("/%2Fprivate/x", ["/private"], "encoded leading separator"),
    ("/public/admin/destructive/run", ["/admin/destructive"], "prefix is not a substring match"),
    ("/adminish/destructive/run", ["/admin/destructive"], "prefix boundary respected"),
    ("/admin/destructive/run", ["/admin/destructive"], "nested excluded prefix"),
    ("/ADMIN/DESTRUCTIVE/run", ["/admin/destructive"], "nested uppercase alias"),
    ("/admin/destructive", ["/admin/destructive"], "nested exact"),
    ("/admin", ["/admin/destructive"], "parent of exclusion is allowed"),
    ("/anything", ["/"], "root exclusion denies everything"),
    ("/", ["/"], "root exclusion denies root"),
    ("/private/x", [], "no exclusions configured"),
    ("/a/../b", ["/private"], "traversal that does not enter the exclusion"),
    ("/private/x", ["/public", "/private"], "second prefix matches"),
    ("/public/x", ["/public", "/private"], "first prefix matches"),
    ("/private\\secret", ["/private"], "backslash separator"),
    ("/private\uff3csecret", ["/private"], "fullwidth backslash separator"),
]

NODE_SCRIPT = r"""
const { scopePathIsExcluded } = require(process.env.BBA_SCOPE_MODULE);
let raw = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { raw += chunk; });
process.stdin.on('end', () => {
  const cases = JSON.parse(raw);
  const out = cases.map(item => {
    try {
      return { value: scopePathIsExcluded(item.path, item.prefixes), error: null };
    } catch (error) {
      return { value: null, error: String(error && error.message || error) };
    }
  });
  process.stdout.write(JSON.stringify(out));
});
"""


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


def _js_results(node: str) -> list[dict]:
    payload = json.dumps([{"path": path, "prefixes": prefixes} for path, prefixes, _ in CORPUS])
    environment = dict(os.environ)
    environment["BBA_SCOPE_MODULE"] = str(JS_SCOPE_MODULE)
    completed = subprocess.run(
        [node, "-e", NODE_SCRIPT],
        input=payload,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(REPO_ROOT),
        env=environment,
    )
    if completed.returncode != 0:
        pytest.fail(f"node parity harness failed: {completed.stderr.strip()[:800]}")
    return json.loads(completed.stdout)


def test_python_and_javascript_agree_on_excluded_path_rules() -> None:
    node = _node_executable()
    if node is None:
        pytest.skip(
            "node executable not found; set BBA_NODE to run the cross-language parity check. "
            "This is a real coverage gap, not a passing result."
        )
    js = _js_results(node)
    assert len(js) == len(CORPUS)

    mismatches: list[str] = []
    for (path, prefixes, note), result in zip(CORPUS, js):
        py_value = scope_path_is_excluded(path, tuple(prefixes))
        js_value = result["value"]
        if result["error"] is not None:
            mismatches.append(
                f"{note}: path={path!r} prefixes={prefixes!r} python={py_value} js_raised={result['error']}"
            )
        elif py_value != js_value:
            mismatches.append(
                f"{note}: path={path!r} prefixes={prefixes!r} python={py_value} js={js_value}"
            )
    assert not mismatches, "Python and JavaScript scope rules disagree:\n" + "\n".join(mismatches)


def test_corpus_covers_both_verdicts() -> None:
    """Guard against a corpus that trivially agrees because everything is allowed."""
    verdicts = {scope_path_is_excluded(path, tuple(prefixes)) for path, prefixes, _ in CORPUS}
    assert verdicts == {True, False}, f"corpus must exercise both verdicts, got {verdicts}"
