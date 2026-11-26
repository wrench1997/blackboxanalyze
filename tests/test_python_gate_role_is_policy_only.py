"""Pin the role of the Python scope gate: policy oracle, not enforcement point.

This is a deliberate architectural decision, recorded as a test so it cannot
drift silently in either direction:

* If someone wires `ProductionSafetyGate` into a live request path, this fails
  and forces the change to be stated on purpose (and the docstrings updated).
* If someone deletes the JavaScript authority, this fails too.

The decision: `app/production_web_mode.py` answers "would this be allowed?".
`desktop/scoped-request-decision.cjs` answers "is this allowed, right now, on
this request" and is what the two real execution points call.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Modules that could plausibly sit on a live request path.
LIVE_PATH_DIRS = ("app", "desktop", "browser-isolation", "desktop-tauri", "scripts")

# Files allowed to reference the Python gate: its definition, the fixture
# harness, and tests.
ALLOWED_REFERENCERS = {
    "app/production_web_mode.py",
    "app/production_web_transport.py",
}


def _python_sources() -> list[Path]:
    files: list[Path] = []
    for directory in LIVE_PATH_DIRS:
        root = REPO_ROOT / directory
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            files.append(path)
    return files


def test_no_production_module_gates_traffic_with_the_python_gate() -> None:
    """Only the definition and the fixture harness may reference the gate."""
    offenders = []
    for path in _python_sources():
        relative = path.relative_to(REPO_ROOT).as_posix()
        if relative in ALLOWED_REFERENCERS:
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\bProductionSafetyGate\b", source):
            offenders.append(relative)
    assert not offenders, (
        "These production modules reference ProductionSafetyGate. The Python gate "
        "is a policy oracle, not an enforcement point; if it is now meant to gate "
        "live traffic, update this test and the module docstrings deliberately:\n"
        + "\n".join(offenders)
    )


def test_the_javascript_authority_still_exists_and_is_shared() -> None:
    """The real decision must live in the shared JS module, called by both points."""
    decision = REPO_ROOT / "desktop" / "scoped-request-decision.cjs"
    assert decision.is_file(), "the shared JavaScript decision module is missing"
    source = decision.read_text(encoding="utf-8")
    assert "function decideScopedRequest" in source

    for caller in (
        REPO_ROOT / "desktop" / "task-local-proxy.cjs",
        REPO_ROOT / "browser-isolation" / "scoped-http-policy.cjs",
    ):
        caller_source = caller.read_text(encoding="utf-8")
        assert "scoped-request-decision.cjs" in caller_source, f"{caller.name} lost the shared decision"
        assert "decideScopedRequest(" in caller_source, f"{caller.name} no longer calls the shared decision"


def test_the_python_gate_documents_that_it_is_not_an_enforcement_point() -> None:
    """The docstring must say so; a silent downgrade is as bad as a silent upgrade."""
    source = (REPO_ROOT / "app" / "production_web_mode.py").read_text(encoding="utf-8")
    module_doc = source.split('"""')[1] if '"""' in source else ""
    lowered = module_doc.lower()
    assert "not on the production request path" in lowered, (
        "the module docstring must state that the gate is not on the production request path"
    )
    assert "contract validator" in lowered or "policy oracle" in lowered, (
        "the module docstring must name the gate's actual role"
    )
    assert "scoped-request-decision.cjs" in module_doc, (
        "the module docstring must point at the module that actually decides"
    )


def test_the_fixture_harness_states_it_is_not_an_egress() -> None:
    source = (REPO_ROOT / "app" / "production_web_transport.py").read_text(encoding="utf-8")
    module_doc = source.split('"""')[1] if '"""' in source else ""
    lowered = module_doc.lower()
    assert "harness" in lowered or "not a network egress" in lowered, (
        "the fixture transport docstring must say it is a harness, not an egress"
    )
