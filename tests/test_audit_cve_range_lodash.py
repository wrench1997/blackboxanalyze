"""Pin the CVE range's contract, so the exposure cannot drift away from what it claims.

The range exists to give the analyser a real, reachable defect: a pinned vulnerable library plus a
page that lets a probe drive it.  These tests fix the three things that would silently break that:

* the page still satisfies the visible executor's preconditions;
* the three lanes still map onto the oracle's candidate / reference / negative semantics;
* the reader the page exports still matches the effect vocabulary the oracle accepts.

Nothing here asserts a CVE identifier: the point is that the defect is found by behaviour, not by
recognising a version string.
"""
from __future__ import annotations

from app.audit_cve_range_lodash import LANES, PAGE, SCRIPT, VENDORED_LODASH
from app.audit_prototype_effect_oracle import _is_effect

GLOBAL_EFFECT = {
    'state': 'global_prototype_observed',
    'object_prototype_changed': False,
    'canary_inherited': True,
    'canary_own_property': False,
    'global_prototype_unchanged': False,
}
# The visible executor requires a negative-shaped baseline before it will run a probe, so a clean
# range must report `observed` with nothing changed -- not `not_observed`.
CLEAN_EFFECT = {
    'state': 'observed',
    'object_prototype_changed': False,
    'canary_inherited': False,
    'canary_own_property': False,
    'global_prototype_unchanged': True,
}


def test_page_satisfies_the_visible_executor_preconditions():
    for token in ('id="probe"', 'id="value"', 'id="sink-mode"', 'id="result"'):
        assert token in PAGE, token
    # the vulnerable library must load before the page script that calls it
    assert PAGE.index('/lodash.js') < PAGE.index('/app.js')


def test_script_defines_the_reader_and_calls_the_vulnerable_api():
    assert '__bbaReadPrototypeEffect' in SCRIPT
    assert '__bbaReadPrototypeEffect' in SCRIPT
    assert 'zipObjectDeep' in SCRIPT
    # the safe mode must not reach the vulnerable call
    assert "mode === 'safe'" in SCRIPT


def test_the_three_lanes_cover_candidate_reference_and_a_control():
    assert set(LANES) == {'candidate', 'reference', 'negative'}
    assert LANES['candidate']['expect'] == 'polluted'
    assert LANES['reference']['expect'] == 'polluted'
    # the control reuses the candidate payload but withholds the sink call, so a positive result
    # there could not be explained by "the payload always wins"
    assert LANES['negative']['expect'] == 'clean'
    assert LANES['negative']['path'] == LANES['candidate']['path']
    assert LANES['negative']['mode'] != LANES['candidate']['mode']


def test_reader_shapes_match_the_oracle_vocabulary():
    assert _is_effect(GLOBAL_EFFECT, positive=True) is True
    # a clean range must look like a valid *negative* lane, which is also what the executor's
    # baseline precondition demands before it will send a probe at all
    assert _is_effect(CLEAN_EFFECT, positive=False) is True
    # a polluted prototype can never satisfy a negative expectation
    assert _is_effect(GLOBAL_EFFECT, positive=False) is False
    assert _is_effect(CLEAN_EFFECT, positive=True) is False


def test_the_range_pins_a_local_vendored_library_and_never_downloads():
    assert VENDORED_LODASH.startswith('artifacts/')
    assert 'http' not in VENDORED_LODASH
