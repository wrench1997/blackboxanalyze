"""Lock the abstraction that was supposed to fix cross-family generalisation.

The diagnosis it answers: the raw-text window model scored 1.0 on training families
(12/12 `guarded_late`) and 0.0 on held-out families for the same class. It read order
perfectly where it had memorised the nouns. Two `guarded_late` windows from different
families are structurally identical but lexically different:

    path_traversal:  var resolved = resolvePath(value);  ... var __lateGuard = ...
    sql_injection:   var rows = query(value);            ... var __lateGuard = ...

So the model keyed on `resolvePath` versus `query`. The abstraction replaces those nouns
with role tokens, leaving structure as the only signal.

These tests pin that the abstraction actually happened and that it did not erase the
difference between classes.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE = ROOT / 'research/multifamily_training_v1'
ABSTRACTED = BASE / 'abstracted_window_rows_v1.json'
RAW = BASE / 'statement_window_rows_v1.json'
REPORT = BASE / 'abstracted_window_reader_v1' / 'report.json'

LABELS = ('vulnerable', 'guarded', 'guarded_late')

# Family nouns that must not survive abstraction.
FAMILY_NOUNS = (
    'resolvePath', 'query(', 'parseXml', 'applyJson', 'redirectTarget',
    'transfer(', 'resolveHost', 'innerHTML', 'textContent',
    '__bbaLastPath', '__bbaLastRows', '__bbaLastEntities', '__bbaLastApplied',
    '__bbaXssCanary',
)


def _abstracted() -> dict:
    if not ABSTRACTED.exists():
        pytest.skip('abstracted rows not generated yet')
    return json.loads(ABSTRACTED.read_text(encoding='utf-8'))


def test_every_row_survived_abstraction():
    """Same count, same label balance as the source."""
    payload = _abstracted()
    raw = json.loads(RAW.read_text(encoding='utf-8'))
    assert payload['row_count'] == raw['row_count']
    assert payload['label_counts'] == raw['label_counts']
    assert set(payload['label_counts']) == set(LABELS)


def test_family_nouns_are_gone():
    """The whole point: no family-specific identifier may remain in the window."""
    payload = _abstracted()
    leaked = Counter()
    for row in payload['rows']:
        text = ' '.join(row['model_input']['window'])
        for noun in FAMILY_NOUNS:
            if noun in text:
                leaked[noun] += 1
    assert not leaked, f'family nouns survived abstraction: {dict(leaked)}'


def test_role_tokens_are_present():
    """Abstraction must replace, not delete. The roles have to be visible."""
    payload = _abstracted()
    text = ' '.join(
        line for row in payload['rows'] for line in row['model_input']['window']
    )
    for token in ('SINK', 'GUARD_EXPR', 'RESULT'):
        assert token in text, f'role token {token} is missing; abstraction deleted evidence'

    # There must be NO LATE_GUARD token. An earlier version had one, and it was a perfect
    # label: 66/66 guarded_late rows, 0/66 elsewhere. A late guard is now just a statement
    # that reassigns `value`, so the only way to identify it is its position.
    late = [r for r in payload['rows'] if r['label'] == 'guarded_late']
    assert late, 'no guarded_late rows'
    for row in late:
        window = ' '.join(row['model_input']['window'])
        assert 'LATE_GUARD' not in window, (
            f"{row['row_id']}: a LATE_GUARD token is back; that token is the label"
        )
        assert 'TEMP' not in window, (
            f"{row['row_id']}: a TEMP token is back; that token is the label"
        )


def test_classes_remain_distinguishable():
    """If abstraction made the three classes identical, it destroyed the task."""
    payload = _abstracted()
    samples = {}
    for label in LABELS:
        rows = [r for r in payload['rows'] if r['label'] == label]
        if rows:
            samples[label] = ' | '.join(rows[0]['model_input']['window'])
    assert len(samples) == 3
    assert len(set(samples.values())) == 3, (
        'two classes share an identical abstracted window; the task is unsolvable'
    )


def test_guarded_differs_from_vulnerable_only_in_the_argument():
    """The controlled comparison: same structure, different argument at the sink."""
    payload = _abstracted()
    same_family = 'sql_injection'
    vul = [r for r in payload['rows'] if r['label'] == 'vulnerable' and r['family'] == same_family]
    gua = [r for r in payload['rows'] if r['label'] == 'guarded' and r['family'] == same_family]
    assert vul and gua
    vul_text = ' '.join(vul[0]['model_input']['window'])
    gua_text = ' '.join(gua[0]['model_input']['window'])
    assert 'SINK(value)' in vul_text, 'the vulnerable row must pass the raw value'
    assert 'SINK(GUARD_EXPR)' in gua_text, 'the guarded row must pass the sanitised value'


def test_abstraction_is_marked_derived():
    """Twice-derived rows are teaching material, never evidence."""
    payload = _abstracted()
    assert payload['training_allowed'] is False
    assert payload['promotion_allowed'] is False
    assert payload['blocked_reason']
    for row in payload['rows']:
        assert row['browser_verified'] is False


def test_reader_report_compares_against_the_raw_baseline():
    """The abstraction only means something relative to the text it replaced."""
    if not REPORT.exists():
        pytest.skip('abstracted reader report not generated yet')
    report = json.loads(REPORT.read_text(encoding='utf-8'))
    assert report['raw_text_baseline']['mean_holdout_accuracy'] is not None
    assert report['summary']['mean_holdout_accuracy'] is not None
    assert 'generalises_across_families' in report['verdict']
    assert report['promotion_allowed'] is False


def test_abstraction_actually_fixed_generalisation():
    """The result this whole line of work was for.

    Raw text scored 0.632 on held-out families with `guarded_late` recall 0.0: the model
    memorised family nouns. After abstracting those nouns to role tokens AND fixing the 24
    mislabelled rows, held-out accuracy is 0.917 and `guarded_late` recall is 0.917.

    If this ever drops back toward the raw baseline, one of the two fixes regressed -- most
    likely the label bug, because a mislabelled `late` row shares a structural signature with
    a genuine `vulnerable` row and makes the task unsolvable.
    """
    if not REPORT.exists():
        pytest.skip('abstracted reader report not generated yet')
    report = json.loads(REPORT.read_text(encoding='utf-8'))
    holdout = report['summary']['mean_holdout_accuracy']
    late = report['summary']['guarded_late_recall']
    baseline = report['raw_text_baseline']['mean_holdout_accuracy']

    assert holdout > baseline + 0.2, (
        f'abstracted holdout {holdout} is not materially better than the raw baseline '
        f'{baseline}; the abstraction stopped paying off'
    )
    assert late is not None and late > 0.7, (
        f'guarded_late recall is {late}; the order-sensitive class is not being learned'
    )
    assert report['verdict']['generalises_across_families'] is True


def test_balanced_classes_after_the_label_fix():
    """The three classes must be balanced, whatever the family count is.

    Before the label fix, 24 of the 48 `late` rows were labelled `vulnerable`, so the classes
    were 72/48/24 and `guarded_late` shared a signature with `vulnerable`. The invariant is
    balance, not a specific number -- the number grows as families are added.
    """
    payload = _abstracted()
    counts = payload['label_counts']
    assert set(counts) == set(LABELS), f'unexpected labels: {sorted(counts)}'
    values = list(counts.values())
    assert len(set(values)) == 1, (
        f'class balance is {counts}; the three classes must have equal row counts'
    )
    assert values[0] > 0
