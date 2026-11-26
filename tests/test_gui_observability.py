"""Lock the two rules that came out of the hung-modal-dialog failure.

The failure: an Electron main-process exception popped a modal dialog, the process hung, and
the shell saw no exit code. "Still working" and "crashed" looked identical, so two turns were
spent treating a dead process as a running one.

Two rules came out of it, and both are testable:

  1. A GUI script must have its own watchdog, so it cannot outlive its budget even if a step
     stalls. The watchdog writes a log line and exits 124.
  2. A wrapper must exist that kills the process on timeout and always reports a verdict, so
     the caller never waits on a dialog.

These tests read the scripts as text. They do not run Electron.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / 'scripts' / 'verify_statement_window_rows.cjs'
WRAPPER = ROOT / 'scripts' / 'run-gui-with-timeout.ps1'
RULES = ROOT / '.perch' / 'rules'
BASE = ROOT / 'research' / 'multifamily_training_v1'
VERIFY_ARTIFACT = ROOT / 'desktop' / 'evidence' / 'statement-window-browser-verify.json'


def test_gui_verifier_has_a_watchdog():
    """The verifier must be able to kill itself, or a stall hangs the caller forever."""
    source = VERIFIER.read_text(encoding='utf-8')
    assert 'BBA_GUI_BUDGET_MS' in source, 'the budget must be configurable'
    assert re.search(r'setTimeout\(', source), 'a watchdog timer must exist'
    assert 'process.exit(124)' in source, 'the watchdog must exit with the timeout code'
    assert 'clearTimeout(watchdog)' in source, 'the watchdog must be cleared before quit'


def test_gui_verifier_logs_uncaught_errors():
    """A crash must land in a file, not only in a dialog."""
    source = VERIFIER.read_text(encoding='utf-8')
    assert "process.on('uncaughtException'" in source
    assert "process.on('unhandledRejection'" in source
    assert 'logLine(' in source


def test_gui_verifier_rejects_missing_script():
    """`Buffer.from(undefined)` must be impossible: the failure has to be named."""
    source = VERIFIER.read_text(encoding='utf-8')
    assert 'serve_requires_script_string' in source, (
        'a missing script must raise a named error, not a TypeError from Buffer.from'
    )


def test_wrapper_kills_on_timeout_and_reports_a_verdict():
    """The wrapper's whole job is to never leave the caller waiting."""
    source = WRAPPER.read_text(encoding='utf-8')
    assert 'Wait-Process -Timeout' in source, 'it must wait with a timeout'
    assert 'Stop-Process -Id $proc.Id -Force' in source, 'it must kill a hung process'
    assert 'VERDICT=' in source, 'it must report a verdict'
    assert 'EXIT=' in source, 'it must report the exit code'
    assert 'hung_with_no_output' in source, 'it must name the silent-hang case'


def test_wrapper_supports_a_working_directory():
    """Relative script paths need a cwd, or Electron exits 1 with no output."""
    source = WRAPPER.read_text(encoding='utf-8')
    assert 'WorkingDirectory' in source
    assert "startArgs['WorkingDirectory']" in source


def test_rules_exist():
    """Both rules must be written down, not just remembered."""
    names = {p.name for p in RULES.glob('*.md')}
    assert 'command-output-must-be-observable.md' in names
    assert 'gui-process-must-not-hang.md' in names


def test_verification_artifact_covers_every_row():
    """The browser run must actually cover the dataset it claims to verify."""
    if not VERIFY_ARTIFACT.exists():
        pytest.skip('browser verification not run yet')
    rows = json.loads((BASE / 'statement_window_rows_v1.json').read_text(encoding='utf-8'))
    verify = json.loads(VERIFY_ARTIFACT.read_text(encoding='utf-8'))

    assert verify['rows'] == rows['row_count'], (
        f"verified {verify['rows']} rows but the dataset has {rows['row_count']}"
    )
    assert verify['failed'] == 0, f"{verify['failed']} rows failed verification"

    passed = {r['row_id'] for r in verify['results'] if r.get('ok')}
    dataset_ids = {r['row_id'] for r in rows['rows']}
    assert passed == dataset_ids, (
        'the verified set and the dataset must be the same set, not just the same size'
    )


def test_verified_rows_are_marked_in_the_dataset():
    """A row is verified only if the artifact has a passing result for it."""
    if not VERIFY_ARTIFACT.exists():
        pytest.skip('browser verification not run yet')
    rows = json.loads((BASE / 'statement_window_rows_v1.json').read_text(encoding='utf-8'))
    verify = json.loads(VERIFY_ARTIFACT.read_text(encoding='utf-8'))
    passed = {r['row_id'] for r in verify['results'] if r.get('ok')}

    for row in rows['rows']:
        expected = row['row_id'] in passed
        assert row['browser_verified'] is expected, (
            f"{row['row_id']}: browser_verified={row['browser_verified']} but the artifact "
            f"says {'passed' if expected else 'did not pass'}"
        )
