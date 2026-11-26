"""Lock the vocabulary-derivation finding, including its negative result.

The project's reader has a hand-written `SINK_PATTERNS` table, which is why adding a family
costs a code change and therefore never happens. The obvious fix is to derive the patterns
from the verified rows instead. This was tried, and it does not work for most families --
not because the rows are bad, but because the difference between the vulnerable and repaired
branch is usually *what is passed to the sink*, not *which sink is called*:

    query(value)                    <- vulnerable
    query(value.replace(/'/g, "''")) <- repaired

Identifier subtraction sees `query` on both sides and concludes there is no sink. Seven of
the eight families are shaped that way.

The one family where the branches call different functions (dom_xss: innerHTML vs
textContent) derives cleanly, but its sink identifier also appears in the guarded variant,
so it cannot separate positive from negative on its own.

These tests keep that result honest. They do not assert that derivation works; they assert
what it actually found, so nobody re-runs the experiment expecting a different answer
without new data.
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
DERIVED = BASE / 'derived_detection_vocabulary.json'


def _report() -> dict:
    if not DERIVED.exists():
        pytest.skip('vocabulary derivation not generated yet')
    return json.loads(DERIVED.read_text(encoding='utf-8'))


def test_derivation_ran_over_every_family():
    report = _report()
    assert report['families_total'] == 8
    states = {f: v['state'] for f, v in report['families'].items()}
    assert set(states.values()) <= {'derived', 'shape_only', 'underivable'}
    # Every family lands in exactly one bucket.
    counted = (
        report['families_derived']
        + report['families_shape_only']
        + report['families_underivable']
    )
    assert counted == report['families_total']


def test_most_families_are_shape_only():
    """The finding: identifier subtraction cannot see an argument-level difference."""
    report = _report()
    assert report['families_shape_only'] >= 7, (
        'if this drops, the rows or the branch splitter changed and the finding is stale'
    )
    for family in report['shape_only_families']:
        entry = report['families'][family]
        assert entry['sinks'] == [], f'{family} claims a sink it does not have'
        assert entry['shared_identifiers'], f'{family} must name what the branches share'
        assert entry['why_underivable'], 'a refusal must carry its reason'


def test_dom_xss_derives_but_cannot_separate_on_its_own():
    """The one function-level family, and why it is still not usable."""
    report = _report()
    entry = report['families']['dom_xss']
    assert entry['state'] == 'derived'
    assert 'innerHTML' in entry['sinks']
    assert 'textContent' in entry['guards']
    # And it leaks on the negative, which is why it is not in the usable set.
    assert entry['separation']['sink_fires_on_negative'] > 0
    assert 'dom_xss' in report['leaking_families']


def test_no_family_is_silently_promoted_to_usable():
    """Nothing derived here may be handed to the reader without a human decision."""
    report = _report()
    assert report['families_usable'] == 0
    assert report['usable_vocabulary'] == {}
    assert 'does not modify score_multifamily_detection.py' in report['what_this_does_not_do']
    assert 'does not re-score the frozen cohort' in report['what_this_does_not_do']


def test_derivation_did_not_touch_the_frozen_cohort():
    """The only independent measurement must stay frozen."""
    report = _report()
    assert 'does not re-score the frozen cohort' in report['what_this_does_not_do']
    frozen = BASE / 'frozen_eval_result.json'
    assert frozen.exists()
    frozen_report = json.loads(frozen.read_text(encoding='utf-8'))
    assert frozen_report['detector_unchanged_after_freeze'] is True


def test_finding_names_the_next_step():
    """A negative result is only useful if it says what would work instead."""
    report = _report()
    assert report['finding']
    assert 'argument' in report['finding'].lower()
