"""Lock the token-leakage audit: the check that would have caught three bad datasets.

Three datasets in a row scored well and were wrong, and each time one token carried the
label:

  * `input_shape='derived_negative'` -- 48/48 negatives, 0/48 positives
  * `arg_is_guarded` -- 1.0 purity alone, 0.5 without it
  * `// guard runs after the sink: too late to help` -- 66/66 guarded_late, 0/66 elsewhere

The third was a comment the fixture author wrote to explain the fixture. That is the one that
stings: the explanation became the answer.

These tests run the audit and require it to be clean. A dataset that fails this must not be
trained on, whatever accuracy it produces.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'scripts' / 'audit_token_leakage.py'
BASE = ROOT / 'research' / 'multifamily_training_v1'
ABSTRACTED = BASE / 'abstracted_window_rows_v1.json'
REPORT = BASE / 'token_leakage_audit.json'
READER_REPORT = BASE / 'abstracted_window_reader_v1' / 'report.json'


def _run_audit() -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(AUDIT)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180,
    )
    assert REPORT.exists(), 'the audit must write its report'
    return proc.returncode, json.loads(REPORT.read_text(encoding='utf-8'))


def test_audit_runs_and_reports():
    code, report = _run_audit()
    assert report['schema'] == 'bba-token-leakage-audit-v1'
    assert report['rows'] > 0
    assert 'leaks' in report and 'clean' in report


def test_no_token_carries_the_label():
    """The whole point: no single token may separate one class from the other two."""
    code, report = _run_audit()
    assert report['clean'] is True, (
        'tokens that give the label away: '
        + ', '.join(f"{f['token']}->{f['label']}" for f in report['leaks'])
    )
    assert code == 0, 'the audit must exit 0 only when clean'


def test_the_comment_that_was_a_label_is_gone():
    """A fixture comment must never appear in the data it explains.

    `// guard runs after the sink: too late to help` was present in 66/66 guarded_late rows
    and 0/66 of the others. It is removed from the generator, so it must not appear here.
    """
    payload = json.loads(ABSTRACTED.read_text(encoding='utf-8'))
    offenders = [
        row['row_id'] for row in payload['rows']
        if 'too late to help' in ' '.join(row['model_input']['window'])
    ]
    assert not offenders, f'the explanatory comment is still in {len(offenders)} rows'


def test_the_late_guard_variable_name_is_neutral():
    """`__lateGuard` and then `TEMP` were both perfect labels. Neither may survive."""
    payload = json.loads(ABSTRACTED.read_text(encoding='utf-8'))
    for banned in ('__lateGuard', 'LATE_GUARD', 'TEMP'):
        offenders = [
            row['row_id'] for row in payload['rows']
            if banned in ' '.join(row['model_input']['window'])
        ]
        assert not offenders, f'{banned} still appears in {len(offenders)} rows'


def test_reader_report_is_not_a_perfect_score():
    """On clean data the score must not be 1.0.

    A perfect score on this dataset means a shortcut survived. The honest number after
    removing every leak was 0.944 with `guarded_late` recall 0.833 -- a real model result,
    not a lookup table.
    """
    if not READER_REPORT.exists():
        pytest.skip('reader report not generated yet')
    report = json.loads(READER_REPORT.read_text(encoding='utf-8'))
    holdout = report['summary']['mean_holdout_accuracy']
    assert holdout < 1.0, (
        f'holdout accuracy is exactly {holdout}; on this dataset that means a leak survived'
    )
    assert holdout > 0.8, f'holdout accuracy {holdout} is too low to call this learned'


def test_leakage_audit_runs_before_training():
    """The audit must be a gate, not an afterthought.

    This asserts the audit's report is newer than the dataset it audits, so a stale clean
    verdict cannot be reused after the data changed.
    """
    if not REPORT.exists() or not ABSTRACTED.exists():
        pytest.skip('audit or dataset missing')
    assert REPORT.stat().st_mtime >= ABSTRACTED.stat().st_mtime, (
        'the leakage audit is older than the dataset; re-run it before trusting the verdict'
    )
