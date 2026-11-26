"""Session-wide guard: a test run must not mutate recorded evidence under `research/`.

See `scripts/research_artifact_guard.py` for why this exists (round 124: a test's subprocess rewrote
`research/pg331_unproduced_fields_v1.json` while another test was reading it, producing a failure that
looked like a regression).  The snapshot is two `stat` passes, so it does not slow the suite.

If this guard fails, do **not** add an exception here: find the test that writes and point it at
`tmp_path`.  That is what round 125 did for the one known offender.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.research_artifact_guard import changed, describe, snapshot  # noqa: E402

RESEARCH = ROOT / "research"


def pytest_configure(config):
    """Register the `slow` marker.

    Tests marked slow load the PG-408 model (~170 MB, minutes). Everything else in the
    logic suite is a pure function over session state and runs in milliseconds, so the
    two are separated: `-m "not slow"` for the commit loop, `-m slow` before shipping.
    """
    config.addinivalue_line(
        "markers",
        "slow: loads a trained model; minutes, not milliseconds")


@pytest.fixture(scope="session", autouse=True)
def _evidence_stays_put():
    if not RESEARCH.is_dir():
        pytest.skip("research/ not present")
    before = snapshot(RESEARCH)
    yield
    after = snapshot(RESEARCH)
    moved = changed(before, after)
    assert not moved, describe(moved)


@pytest.fixture(scope="session", autouse=True)
def _probes_do_not_write_artifacts():
    """Stop subprocess probes from rewriting the committed artifacts they measure.

    Twelve tests run `scripts/probe_*` as a subprocess to check that the numbers still reproduce. Those
    probes used to write their artifact in place, so a test run mutated evidence (round 128 measured nine
    files changing in one full run). The probes now write through
    `scripts/research_artifact_guard.write_probe_report`, which is a no-op when this variable is set: they
    still compute and print, and the tests still compare against the committed artifact.
    """
    os.environ["BBA_PROBE_NO_WRITE"] = "1"
    yield
    os.environ.pop("BBA_PROBE_NO_WRITE", None)


# Where `node` lives on this machine when it is not on the default PATH.  Override with `BBA_NODE_BIN`.
NODE_BIN_CANDIDATES = (Path(os.environ.get("BBA_NODE_BIN") or ""),
                       Path(r"C:\Users\Texie\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\node\bin"))
_NODE_EXE = "node.exe" if os.name == "nt" else "node"


@pytest.fixture(scope="session", autouse=True)
def _node_is_resolvable():
    """Put `node` on PATH for tests whose *subject* spawns it.

    Measured cost of not doing this: 34 tests failed as `FileNotFoundError` once (round 148), and a
    sampled run outside the usual selection added 8 more (`test_pg446_observed_call_path` x6,
    `test_pg547_rco` x1, and one more) that all passed once `node` was resolvable.  The failure is
    invisible from the test source: the test file does not call `subprocess`, the *code under test* does.

    This only prepends a directory when `node` is genuinely absent, so a properly configured environment
    is untouched, and a machine without node keeps failing the way it did before.
    """
    if shutil.which("node"):
        yield
        return
    for candidate in NODE_BIN_CANDIDATES:
        if candidate and (candidate / _NODE_EXE).is_file():
            os.environ["PATH"] = str(candidate) + os.pathsep + os.environ.get("PATH", "")
            yield
            return
    yield

# Ambient variables that silently change what the code under test does.  Both were measured to turn a
# clean run red (2026-11-03):
#   * `BBA_DEEPSEEK_PROVIDER=public_gateway` with an empty key made every provider-dependent test return
#     503.  Control: with the variable present 25 tests failed; with it cleared the same files passed 83.
#   * `ELECTRON_RUN_AS_NODE=1` degrades Electron to plain Node, so `require('electron').app` is
#     undefined and Electron e2e exits 1 with no output at all.
# Neither belongs in a deterministic test environment, and neither is the subject of any test here, so
# the suite removes them for its whole lifetime and restores whatever it found afterwards.
_AMBIENT_POISON = ('BBA_DEEPSEEK_PROVIDER', 'BBA_DEEPSEEK_API_KEY', 'ELECTRON_RUN_AS_NODE',
                   'BBA_MCP_E2E_HIDDEN', 'BBA_PLAIN_PROMPT')


@pytest.fixture(autouse=True)
def _ambient_env_cannot_poison(monkeypatch):
    for name in _AMBIENT_POISON:
        monkeypatch.delenv(name, raising=False)

