"""Lock the two things the effect reader measured, so neither can regress silently.

1. The cohort's own wiring split has zero negatives on the training side. That is a defect
   in the data, not in any model, and it is the reason a model trained on it scores 0/8 on
   guarded. If someone later "fixes" this by quietly moving guarded into train, this test
   fails and says why.
2. The balanced split must actually put negatives on both sides, and the model trained on
   it must beat the constant-positive baseline on guarded. A model that scores 0/8 on every
   negative has not learned a boundary, whatever its train accuracy says.

These tests read the committed artifacts only. They do not retrain, do not touch a
checkpoint, and do not need a GPU.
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
ROWS = BASE / 'rows.json'
REPORT = BASE / 'effect_reader_v1' / 'report.json'


def _rows() -> list[dict]:
    return json.loads(ROWS.read_text(encoding='utf-8'))['rows']


def _report() -> dict:
    if not REPORT.exists():
        pytest.skip('effect reader report not generated yet')
    return json.loads(REPORT.read_text(encoding='utf-8'))


def test_wiring_split_has_zero_training_negatives():
    """The cohort's declared split is positive-only on the train side.

    This is asserted rather than fixed because it is the finding: the split cannot teach a
    boundary. If this ever starts failing, someone changed the split -- and then the
    `finding.wiring_split_defect` note in the report is stale and must be rewritten.
    """
    rows = _rows()
    train = [r for r in rows if r['split'] == 'train']
    negatives = [r for r in train if not r['label']['expected_effect']]
    assert train, 'the cohort must declare a train split'
    assert negatives == [], (
        'the wiring split now has training negatives; the report finding is stale'
    )
    # And every negative in the whole cohort sits in the holdout, on the guarded wiring.
    all_negatives = [r for r in rows if not r['label']['expected_effect']]
    assert all_negatives, 'the cohort must contain negative rows'
    assert all(r['split'] == 'holdout' for r in all_negatives)
    assert all(r['wiring'] == 'guarded' for r in all_negatives)


def test_balanced_split_puts_negatives_on_both_sides():
    """The fix must not be 'move all negatives into train'."""
    report = _report()
    balanced = report['splits']['balanced']
    assert balanced['train_negatives'] > 0, 'training side needs negatives to learn a boundary'
    assert balanced['holdout_negatives'] > 0, 'holdout needs negatives or precision is untestable'
    assert balanced['train_rows'] + balanced['holdout_rows'] == report['cohort']['rows']


def test_balanced_split_holds_out_unseen_wirings():
    """Wiring generalisation only means something if the wirings differ across the split."""
    report = _report()
    balanced = report['splits']['balanced']
    overlap = set(balanced['train_wirings']) & set(balanced['holdout_wirings'])
    # `guarded` legitimately appears on both sides (it is split by family, not by wiring),
    # but the positive wirings must not.
    assert overlap <= {'guarded'}, f'positive wirings leaked across the split: {sorted(overlap)}'
    assert balanced['holdout_wirings'], 'holdout must name its wirings'


def test_model_beats_constant_positive_on_guarded():
    """The whole point: a trained reader must not answer 'vulnerable' every time.

    The wiring split scores 0.0 on guarded because it never saw a negative. The balanced
    split must do better than that, or training bought nothing.
    """
    report = _report()
    wiring_guarded = report['splits']['wiring']['runs'][0]['holdout']['per_wiring'].get('guarded', {})
    balanced_guarded = report['splits']['balanced']['runs'][0]['holdout']['per_wiring'].get('guarded', {})
    assert wiring_guarded.get('accuracy') == 0.0, (
        'the positive-only split is expected to fail every negative; if it no longer does, '
        'the finding changed and the report needs rewriting'
    )
    assert balanced_guarded.get('accuracy', 0) > wiring_guarded.get('accuracy', 0), (
        'the balanced split must beat the constant-positive baseline on guarded'
    )


def test_paired_split_gives_every_wiring_a_negative():
    """The fix for the zero-negative defect: a boundary on every control-flow shape.

    `rows.json` has 8 negatives and all of them are on `guarded`. The paired negatives add
    one per family per wiring, so the training side finally has something to learn from and
    the holdout has enough negatives for precision to mean something.
    """
    report = _report()
    paired = report['splits']['paired']
    assert paired['train_negatives'] > 0, 'training side needs negatives'
    assert paired['holdout_negatives'] >= 8, (
        'a holdout with a handful of negatives cannot support a precision claim'
    )
    # Every positive wiring must be represented on the holdout side.
    assert {'class', 'async', 'promise', 'helper'} <= set(paired['holdout_wirings'])


def test_paired_split_beats_the_positive_only_split():
    """The whole point of building negatives: the model stops answering 'vulnerable'."""
    report = _report()
    wiring = report['splits']['wiring']
    paired = report['splits']['paired']
    assert wiring['runs'][0]['holdout']['per_wiring']['guarded']['accuracy'] == 0.0
    assert paired['summary']['mean_holdout_accuracy'] > wiring['summary']['mean_holdout_accuracy']
    # And it must not be a train-set illusion: the gap has to be small enough to report.
    assert paired['summary']['generalisation_gap'] < 0.2, (
        f'gap {paired["summary"]["generalisation_gap"]} is too large to call this learned'
    )


def test_paired_negatives_are_marked_unverified():
    """Derived negatives are a teaching signal, not evidence."""
    payload = json.loads((BASE / 'paired_negatives.json').read_text(encoding='utf-8'))
    # The corpus grows as the generator gains families, so the count is derived from
    # the implementation set rather than pinned to whatever it was on one day.
    impl = json.loads((BASE / 'implementations.json').read_text(encoding='utf-8'))
    assert payload['row_count'] == len(impl['rows'])
    assert payload['training_allowed'] is False
    assert payload['blocked_reason']
    for row in payload['rows']:
        assert row['browser_verified'] is False, f'{row["row_id"]} claims browser verification'
        assert row['differs_from_positive'] is True
        assert row['contains_sink_statement'] is False, (
            f'{row["row_id"]} still carries the vulnerable statement'
        )
        assert row['has_effect_reader'] is True


def test_paired_negatives_cover_every_wiring():
    """One negative per family per wiring, or the split has holes."""
    payload = json.loads((BASE / 'paired_negatives.json').read_text(encoding='utf-8'))
    per_wiring = {}
    for row in payload['rows']:
        per_wiring.setdefault(row['wiring'], set()).add(row['family'])
    assert set(per_wiring) == {'direct', 'delegate', 'class', 'async', 'promise', 'helper'}
    for wiring, families in per_wiring.items():
        expected = {r['family'] for r in json.loads((BASE / 'implementations.json').read_text(encoding='utf-8'))['rows']}
        assert families == expected, (wiring, sorted(families), sorted(expected))


def test_report_does_not_claim_promotion():
    """A model trained on 22 rows is a measurement, not a promotion."""
    report = _report()
    assert report['promotion_allowed'] is False
    assert report['training_allowed_by_this_run'] is False
    assert report['why_not_promoted'], 'a refusal must carry its reason'
    # The report must not claim accuracy on families the model has no tokens for.
    assert 'does not claim accuracy on unseen families' in report['what_this_does_not_do']


def test_model_input_carries_no_label():
    """The context firewall, re-checked at the row level."""
    forbidden = {
        'label', 'expected_effect', 'negative_expected', 'truth', 'verdict',
        'decision', 'positive', 'negative', 'split', 'row_id', 'case_id',
    }
    for row in _rows():
        keys = set(row['model_input'])
        assert not (keys & forbidden), f'{row["row_id"]} leaks {sorted(keys & forbidden)}'
        blob = json.dumps(row['model_input'], ensure_ascii=False).lower()
        assert 'expected_effect' not in blob
        assert 'negative_expected' not in blob
