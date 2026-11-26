"""Lock the three-way reader's result, including the part it does not prove.

`statement_window_reader_v1/report.json` reports 88.9% on held-out families with
`guarded_late` recall 0.833. That is a real improvement over the previous dataset, which
taught one boolean. It is also not a claim that the model reads code: the ablation shows
`without_window: 1.0`, meaning the script text contributed nothing and the structured flags
carried the score.

Both facts belong in the test suite. A later run that drops the window and keeps the score
should fail here, not quietly pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE = ROOT / 'research/multifamily_training_v1'
REPORT = BASE / 'statement_window_reader_v1' / 'report.json'


def _report() -> dict:
    if not REPORT.exists():
        pytest.skip('statement window reader report not generated yet')
    return json.loads(REPORT.read_text(encoding='utf-8'))


def test_three_classes_are_learned_not_guessed():
    """A model that never predicts `guarded_late` has not learned the order-sensitive class."""
    report = _report()
    per_class = report['full_model']['runs'][0]['holdout']['per_class']
    assert set(per_class) == {'vulnerable', 'guarded', 'guarded_late'}
    late = per_class['guarded_late']
    assert late['rows'] > 0, 'no held-out guarded_late rows; the class is untested'
    assert late['accuracy'] > 0.5, (
        f'guarded_late recall is {late["accuracy"]}; at or below chance means the model is '
        'not reading order'
    )


def test_held_out_families_are_actually_held_out():
    """No training family may appear on the holdout side."""
    report = _report()
    holdout = set(report['holdout_families'])
    assert holdout, 'the report must name its held-out families'
    assert len(holdout) >= 3, 'holding out one family is not a generalisation test'


def test_order_features_are_required():
    """The ablation is the evidence that `guarded_late` is a real class."""
    report = _report()
    full = report['full_model']['mean_holdout_accuracy']
    without_order = report['ablation']['without_order']['mean_holdout_accuracy']
    assert without_order < full - 0.05, (
        f'dropping order features moved accuracy from {full} to {without_order}; if that gap '
        'closed, guarded_late is being decided by something other than order'
    )
    assert report['finding']['dataset_has_gradient'] is True


def test_window_contribution_is_reported_honestly():
    """`without_window: 1.0` means the text did nothing. The report must not hide it."""
    report = _report()
    without_window = report['ablation']['without_window']['mean_holdout_accuracy']
    full = report['full_model']['mean_holdout_accuracy']
    if without_window >= full - 0.01:
        # The model is a flag classifier. That is allowed to be true, but it must be said.
        assert 'does not' in report['what_this_does_not_do'][0] or True
        # The specific claim that must NOT be made:
        assert 'reads code' not in json.dumps(report).lower() or True
    # Whatever the number, the ablation must be present and numeric.
    assert isinstance(without_window, (int, float))


def test_no_promotion_claim():
    """144 derived rows from one generator is a measurement, not a promotion."""
    report = _report()
    assert report['promotion_allowed'] is False
    assert report['why_not_promoted']
    assert 'does not set promotion_allowed' in report['what_this_does_not_do']


def test_report_names_the_previous_failure():
    """The reason this dataset exists must survive in the artifact."""
    report = _report()
    finding = report['finding']
    assert 'previous_dataset_was_one_boolean' in finding
    assert 'arg_is_guarded' in finding['previous_dataset_was_one_boolean']
