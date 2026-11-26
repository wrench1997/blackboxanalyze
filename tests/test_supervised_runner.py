"""Lock the supervised runner: the thing that makes unattended work possible.

The failure it answers
----------------------
Every stall this session had the same shape: a process was started, it stopped making
progress, and the only way to learn why was for a human to look at a dialog. That means the
operator has to be present for the work to finish, which is not a workflow.

The runner guarantees a verdict file exists before it returns, and it kills a process that
produces no output for `--stall` seconds. These tests check the guarantee, not the
implementation: they run real subprocesses and read the real result files.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts' / 'run_supervised.py'
OUT_DIR = ROOT / 'research' / 'supervised_runs'
RULE = ROOT / '.perch' / 'rules' / 'long-tasks-must-be-supervised.md'

VERDICT_EXIT = {'ok': 0, 'failed': 1, 'timeout': 124, 'hung': 125, 'crashed': 126}


def _run(name: str, code: str, budget: int = 30, stall: int = 5) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(RUNNER), '--name', name, '--budget', str(budget),
         '--stall', str(stall), '--', sys.executable, '-c', code],
        cwd=str(ROOT), capture_output=True, text=True, timeout=budget + 60,
    )
    result_path = OUT_DIR / f'latest-{name}.json'
    assert result_path.exists(), f'{name}: no verdict file was written'
    return proc.returncode, json.loads(result_path.read_text(encoding='utf-8'))


def test_success_is_reported_as_ok():
    code, result = _run('test-ok', "print('hello')")
    assert result['verdict'] == 'ok'
    assert result['exit_code'] == 0
    assert code == VERDICT_EXIT['ok']
    assert 'hello' in result['stdout_tail']


def test_nonzero_exit_is_reported_as_failed():
    code, result = _run('test-fail', "import sys; print('boom'); sys.exit(3)")
    assert result['verdict'] == 'failed'
    assert result['exit_code'] == 3
    assert code == VERDICT_EXIT['failed']


def test_silent_process_is_killed_and_called_hung():
    """The modal-dialog case: a process that produces nothing must not run forever.

    `sleep 300` with a 5-second stall window has to be killed and labelled `hung`. This is
    the check that would have caught the Electron dialog in seconds instead of turns.
    """
    code, result = _run('test-hang', 'import time; time.sleep(300)', budget=60, stall=5)
    assert result['verdict'] == 'hung', f"expected hung, got {result['verdict']}"
    assert code == VERDICT_EXIT['hung']
    assert result['elapsed_seconds'] < 30, (
        f"took {result['elapsed_seconds']}s; the stall window did not fire"
    )


def test_budget_kills_a_process_that_keeps_talking():
    """A process that prints steadily never trips the stall check, so the budget must catch it."""
    code, result = _run(
        'test-budget',
        'import time\nfor _ in range(600):\n    print("tick", flush=True)\n    time.sleep(0.2)',
        budget=6, stall=30,
    )
    assert result['verdict'] == 'timeout', f"expected timeout, got {result['verdict']}"
    assert code == VERDICT_EXIT['timeout']


def test_verdict_file_is_written_before_returning():
    """The caller must never have to guess: the file is there when the runner exits."""
    _run('test-file', "print('x')")
    latest = OUT_DIR / 'latest-test-file.json'
    assert latest.exists()
    payload = json.loads(latest.read_text(encoding='utf-8'))
    for key in ('verdict', 'exit_code', 'elapsed_seconds', 'stdout_path', 'stderr_path'):
        assert key in payload, f'missing {key} in the verdict file'
    assert payload['schema'] == 'bba-supervised-run-v1'


def test_stdin_is_not_inherited():
    """A child that reads stdin must not block waiting for a human."""
    code, result = _run('test-stdin', 'import sys; print(repr(sys.stdin.read()))')
    assert result['verdict'] == 'ok', 'a child reading stdin must get EOF, not block'
    assert result['elapsed_seconds'] < 20


def test_rule_is_written_down():
    assert RULE.exists(), 'the rule must exist, not just be remembered'
    text = RULE.read_text(encoding='utf-8')
    assert 'run_supervised.py' in text
    assert 'hung' in text
    for verdict in VERDICT_EXIT:
        assert verdict in text, f'{verdict} must be documented'
