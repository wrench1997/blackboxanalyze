"""Lock the statement-window dataset's design, including the two failures that shaped it.

The project has now built three datasets and two of them were wrong in instructive ways:

  1. `rows.json` -- four categorical fields, none read from the script. A model trained on it
     learned "dom_xss is vulnerable" and nothing about code.
  2. `script_feature_rows_v1.json` -- features read from the bytes, but the ablation showed
     `arg_is_guarded` alone scored 1.0 and without it the model sat at 0.5. One boolean.
  3. `statement_window_rows_v1.json` -- three classes, one of them (`guarded_late`) only
     distinguishable by reading order.

These tests pin what makes the third one different, so a later edit cannot quietly turn it
back into the second.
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
WINDOW_ROWS = BASE / 'statement_window_rows_v1.json'
FEATURE_ROWS = BASE / 'script_feature_rows_v1.json'
ABLATION = BASE / 'script_feature_ablation.json'

LABELS = ('vulnerable', 'guarded', 'guarded_late')


def _window() -> dict:
    if not WINDOW_ROWS.exists():
        pytest.skip('statement window rows not generated yet')
    return json.loads(WINDOW_ROWS.read_text(encoding='utf-8'))


def test_three_classes_are_all_present():
    """A binary label is what made dataset 2 trivial. Three classes, all populated."""
    payload = _window()
    counts = Counter(r['label'] for r in payload['rows'])
    for label in LABELS:
        assert counts[label] > 0, f'{label} has no rows; the three-way task is not built'
    assert set(counts) == set(LABELS), f'unexpected labels: {sorted(counts)}'


def test_guarded_late_is_not_a_relabelled_vulnerable():
    """The class only earns its place if it differs from `vulnerable` in the evidence."""
    payload = _window()
    late = [r for r in payload['rows'] if r['label'] == 'guarded_late']
    vulnerable = [r for r in payload['rows'] if r['label'] == 'vulnerable']
    assert late, 'no guarded_late rows'
    # Every late row must have a guard that runs after the sink; no vulnerable row may.
    assert all(r['model_input']['guard_after_sink'] for r in late), (
        'a guarded_late row without a late guard is just a vulnerable row with a new name'
    )
    assert not any(r['model_input']['guard_after_sink'] for r in vulnerable), (
        'a vulnerable row with a late guard should have been labelled guarded_late'
    )


def test_family_name_is_not_in_model_input():
    """The thing to generalise across must not be a feature."""
    payload = _window()
    for row in payload['rows']:
        keys = set(row['model_input'])
        assert 'family' not in keys and 'family_class' not in keys
        assert 'wiring' not in keys and 'wiring_class' not in keys
        assert 'label' not in keys and 'variant' not in keys


def test_window_carries_the_sink_statement():
    """The window must contain the line that decides the label."""
    payload = _window()
    for row in payload['rows']:
        window = row['model_input']['window']
        assert window, f'{row["row_id"]} has an empty window'
        if row['sink_statement']:
            assert any(row['sink_statement'] in line for line in window), (
                f'{row["row_id"]}: the sink statement is not in the window'
            )


def test_window_length_does_not_leak_the_label():
    """All three classes must have the same window width.

    A variable-length window is a shortcut: measured, `guarded` rows came out 4-7 statements
    and `guarded_late` always 7, so the window-only model learned "long window = late" and
    scored 0.0 on the class it was supposed to read. Padding to a constant width leaves the
    statements as the only thing to read.
    """
    payload = _window()
    lengths = {}
    for label in LABELS:
        rows = [r for r in payload['rows'] if r['label'] == label]
        if rows:
            lengths[label] = sorted({len(r['model_input']['window']) for r in rows})
    assert len(lengths) == 3, 'all three classes must be present'
    for label, values in lengths.items():
        assert len(values) == 1, (
            f'{label} windows vary in length ({values}); length is a label shortcut'
        )
    widths = {label: values[0] for label, values in lengths.items()}
    assert len(set(widths.values())) == 1, (
        f'classes have different window widths {widths}; the model can read the label off '
        'the length'
    )


def test_window_carries_the_late_guard():
    """A `guarded_late` row must show the guard statement, and nothing that names it.

    Two failures shaped this test:

      1. The window used to stop one line past the sink, so the guard statement was cut off
         and only a comment survived. The evidence needed to tell `guarded_late` from
         `vulnerable` was not in the input.
      2. The guard was then named `__lateGuard`, and later `TEMP`. Both names appeared in
         66/66 `guarded_late` rows and 0/66 of the others, so the NAME was the label.

    So the assertion is now the opposite of what it once was: the guard statement must be
    present, and no identifier may announce that it is a late guard. The only thing that
    distinguishes the class is where the statement sits.
    """
    payload = _window()
    late = [r for r in payload['rows'] if r['label'] == 'guarded_late']
    assert late, 'no guarded_late rows'

    # The guard statement must be in the window: it reassigns `value`.
    missing = [
        row['row_id'] for row in late
        if not any('value =' in line for line in row['model_input']['window'])
    ]
    assert not missing, (
        f'{len(missing)} guarded_late rows do not contain the guard statement: {missing[:5]}'
    )

    # And nothing may name it. A self-describing identifier is a lookup table.
    for banned in ('__lateGuard', 'LATE_GUARD', 'TEMP', 'too late to help'):
        offenders = [
            row['row_id'] for row in late
            if banned in ' '.join(row['model_input']['window'])
        ]
        assert not offenders, (
            f'{banned!r} appears in {len(offenders)} guarded_late rows; that name is the label'
        )


def test_window_differs_between_classes():
    """If the windows were identical, no text model could ever separate the classes."""
    payload = _window()
    by_label = {}
    for label in LABELS:
        rows = [r for r in payload['rows'] if r['label'] == label]
        if rows:
            by_label[label] = ' '.join(rows[0]['model_input']['window'])
    assert len(by_label) == 3, 'all three classes must be present'
    assert len(set(by_label.values())) == 3, (
        'two classes share an identical window; the text carries no signal between them'
    )


def test_previous_dataset_was_one_boolean():
    """Dataset 2's ablation, kept as a fact so nobody re-derives it hopefully."""
    if not ABLATION.exists():
        pytest.skip('ablation not generated yet')
    report = json.loads(ABLATION.read_text(encoding='utf-8'))
    assert report['results']['guard_only']['mean_holdout_accuracy'] >= 0.99, (
        'the guard-only arm used to score 1.0; if it no longer does, the finding changed'
    )
    assert report['results']['no_guard']['mean_holdout_accuracy'] <= 0.6, (
        'the no-guard arm used to sit at chance; if it no longer does, the finding changed'
    )
    assert report['features_carry_information_beyond_the_guard'] is False


def test_window_rows_are_marked_verified_after_the_browser_run():
    """Every row must carry the verification state the browser artifact supports.

    This used to assert `browser_verified is False` for all rows, because none had been
    replayed. After the Electron run all 198 passed, so the assertion is now the opposite:
    a row is verified exactly when the artifact has a passing result for it. The invariant
    that matters is the match, not the value.
    """
    payload = _window()
    assert payload['training_allowed'] is False
    assert payload['promotion_allowed'] is False
    assert payload['blocked_reason']

    verify_path = ROOT / 'desktop' / 'evidence' / 'statement-window-browser-verify.json'
    if not verify_path.exists():
        pytest.skip('browser verification not run yet')
    verify = json.loads(verify_path.read_text(encoding='utf-8'))
    passed = {r['row_id'] for r in verify['results'] if r.get('ok')}

    for row in payload['rows']:
        expected = row['row_id'] in passed
        assert row['browser_verified'] is expected, (
            f"{row['row_id']}: browser_verified={row['browser_verified']} but the artifact "
            f"says {'passed' if expected else 'did not pass'}"
        )


def test_every_family_and_wiring_is_covered():
    """A dataset with holes cannot support a per-family claim."""
    payload = _window()
    families = {r['family'] for r in payload['rows']}
    wirings = {r['wiring'] for r in payload['rows']}
    # The counts grow as families are added; the invariant is that they are consistent.
    assert len(families) >= 8, f'expected at least 8 families, got {len(families)}'
    assert len(wirings) >= 6, f'expected at least 6 wirings, got {len(wirings)}'
    # Each family/wiring pair must appear in all three variants.
    pairs = Counter((r['family'], r['wiring']) for r in payload['rows'])
    assert all(count == 3 for count in pairs.values()), (
        'every family/wiring pair needs as_is, repaired and late'
    )
    assert len(pairs) == len(families) * len(wirings), (
        'a family/wiring combination is missing entirely'
    )
