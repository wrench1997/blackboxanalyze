"""Lock the coverage finding: the frozen cohort's 0.0 recall is a coverage statement.

The project has been reading `recall: 0.0` as "the detector cannot generalise". It is not
that. The cohort asks about four families the reader has no vocabulary for, so every case
abstained before any detection was attempted. Coverage and recall are different numbers and
this test keeps them apart.

If someone later teaches the reader one of the cohort families and re-freezes a NEW cohort,
these assertions will fail -- which is correct, because then the old note is stale and the
coverage report must be regenerated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.score_multifamily_detection import SINK_PATTERNS  # noqa: E402

BASE = ROOT / 'research/multifamily_training_v1'
COVERAGE = BASE / 'independent_eval_coverage.json'
FROZEN = BASE / 'frozen_eval_result.json'


def _coverage() -> dict:
    if not COVERAGE.exists():
        pytest.skip('coverage audit not generated yet')
    return json.loads(COVERAGE.read_text(encoding='utf-8'))


def test_cohort_and_reader_vocabularies_do_not_intersect():
    """The finding, stated as a fact about two sets."""
    report = _coverage()
    cohort = set(report['vocabularies']['cohort_families'])
    reader = set(report['vocabularies']['reader_families'])
    assert cohort, 'the cohort must name its families'
    assert reader, 'the reader must name its families'
    assert cohort & reader == set(), (
        'the vocabularies now overlap; the coverage finding is stale and must be rewritten'
    )
    assert report['vocabularies']['intersection_size'] == 0


def test_every_case_abstained_for_the_same_reason():
    """Not a mix of misses and abstentions -- one reason, all eight."""
    report = _coverage()
    assert report['decisions'] == {'abstain': report['cases']}
    assert report['abstain_by_reason'] == {'family_not_in_reader_vocabulary': report['cases']}


def test_reported_recall_is_not_an_accuracy_claim():
    """The frozen result must still carry the numbers this audit explains."""
    frozen = json.loads(FROZEN.read_text(encoding='utf-8'))
    score = frozen['score']
    assert score['recall']['value'] == 0.0
    assert score['recall']['denominator'] == frozen['cases']
    # No true positives and no false positives: nothing was decided at all.
    assert score['counts']['tp'] == 0
    assert score['counts']['fp'] == 0
    assert score['counts']['positive_abstained'] == frozen['cases']
    assert score['confirmation_authority'] is False


def test_coverage_is_reported_as_undefined_not_zero():
    """0/0 is undefined, not 0.0. Reporting it as 0.0 is what caused the misreading."""
    report = _coverage()
    coverage = report['decomposition']['coverage']
    assert coverage['denominator'] == 0
    assert coverage['value'] is None, 'an empty denominator must not be reported as a rate'


def test_audit_did_not_rescore_the_frozen_cohort():
    """The only independent measurement must stay untouched."""
    report = _coverage()
    assert report['re_scored_frozen_cohort'] is False
    assert report['why_not_rescored']
    assert report['what_would_make_it_a_real_measurement'], (
        'a finding without a next step is just a complaint'
    )


def test_reader_vocabulary_matches_the_detector_source():
    """The audit reads SINK_PATTERNS; this pins that it is still the same object."""
    report = _coverage()
    assert report['vocabularies']['reader_families'] == sorted(SINK_PATTERNS)
