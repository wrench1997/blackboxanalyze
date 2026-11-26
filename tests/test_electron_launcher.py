"""Lock the Electron launcher: the thing that stops orphaned windows.

The failure it answers
----------------------
`scratch/ui-shot.cjs` was started twice and both times kept running for hours with a window
on screen. `Get-CimInstance` found 8 orphan processes (two groups of four: main, GPU,
network, renderer). The cause was not a bug in that script -- it was that the script has no
exit guarantee at all: no watchdog, no `app.quit()` on every path, and Electron does not exit
on an unhandled promise rejection.

These tests run real Electron processes and check the real process table afterwards.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'scripts' / 'run_electron.py'
GUARD = ROOT / 'scripts' / '_electron_guard.cjs'
RULE = ROOT / '.perch' / 'rules' / 'never-launch-electron-directly.md'
OUT_DIR = ROOT / 'research' / 'supervised_runs'
SCRATCH = ROOT / 'scratch'


def _electron_cjs_processes() -> list[int]:
    """Electron processes running a .cjs from this repo. The user's app runs `.`, so it is
    never matched."""
    listing = subprocess.run(
        ['powershell', '-NoProfile', '-Command',
         "Get-CimInstance Win32_Process -Filter \"Name='electron.exe'\" | "
         "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
        capture_output=True, text=True, timeout=60,
    )
    if listing.returncode != 0 or not listing.stdout.strip():
        return []
    data = json.loads(listing.stdout)
    if isinstance(data, dict):
        data = [data]
    out = []
    for entry in data:
        cmd = entry.get('CommandLine') or ''
        if '.cjs' in cmd and 'blackboxanalyze' in cmd:
            out.append(int(entry['ProcessId']))
    return out


def test_launcher_exists_and_documents_its_verdicts():
    source = LAUNCHER.read_text(encoding='utf-8')
    for token in ('timeout', 'hung', 'crashed', 'leftover_electron_killed'):
        assert token in source, f'{token} must be part of the launcher contract'


def test_guard_exits_on_unhandled_rejection():
    """Electron does not exit on an unhandled rejection. The guard must force it."""
    source = GUARD.read_text(encoding='utf-8')
    assert "process.on('unhandledRejection'" in source
    assert "process.on('uncaughtException'" in source
    assert 'process.exit(70)' in source


def test_rule_is_written_down():
    assert RULE.exists()
    text = RULE.read_text(encoding='utf-8')
    assert 'run_electron.py' in text
    assert 'leftover' in text.lower() or '残留' in text


@pytest.mark.skipif(not (ROOT / 'desktop' / 'node_modules' / 'electron' / 'dist' / 'electron.exe').exists(),
                    reason='electron not installed')
def test_orphan_script_is_killed_and_leaves_no_window():
    """The whole point: a script that opens a window and never quits must not survive.

    This runs a deliberately non-exiting Electron script through the launcher and then
    checks the process table. A pass means no `.cjs` Electron process is left behind.
    """
    script = SCRATCH / '_orphan_test.cjs'
    if not script.exists():
        pytest.skip('orphan test fixture missing')

    before = set(_electron_cjs_processes())

    proc = subprocess.run(
        [sys.executable, str(LAUNCHER), '--name', 'test-orphan',
         '--budget', '20', '--stall', '6', '--', str(script)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180,
    )

    verdict_path = OUT_DIR / 'latest-test-orphan.json'
    assert verdict_path.exists(), 'the launcher must write a verdict file'
    result = json.loads(verdict_path.read_text(encoding='utf-8'))

    assert result['verdict'] == 'hung', f"expected hung, got {result['verdict']}"
    assert result['elapsed_seconds'] < 60, 'the stall window did not fire in time'

    after = set(_electron_cjs_processes())
    leaked = after - before
    assert not leaked, f'Electron processes survived the run: {sorted(leaked)}'
