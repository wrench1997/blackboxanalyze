"""Pin the decoy pair's two properties: the sink exists, and the decoy has no sink.

These tests exist because the sanitiser dimension had no fixture able to exercise it (2026-11-03):
every older fixture routed its input through a closure call, which the reaching-definition walk
does not cross, so no `sanitization` value was ever emitted.  With this same-scope pair:

* the unguarded lane must produce exactly one `dom_markup_write` path and classify it as
  `absent_in_value_expression` -- that is the new observable value appearing on a real script;
* the guarded lane must produce **no** `dom_markup_write` path at all.  That is the false-positive
  property: the page and the input are identical, only the sink property changed, so any markup
  finding on the guarded lane would be a fabrication.
"""
from __future__ import annotations

from app.audit_same_scope_decoy import PAGE, SCRIPT_GUARDED, SCRIPT_UNGUARDED
from app.browser_source_flow import analyze_source_flow


def _paths(script: str) -> list[dict]:
    return analyze_source_flow(script.encode('utf-8'))['paths']


def test_unguarded_lane_has_one_markup_path_with_no_sanitiser():
    paths = _paths(SCRIPT_UNGUARDED)
    assert len(paths) == 1
    path = paths[0]
    assert path['sink_category'] == 'dom_markup_write'
    assert path['source_category'] == 'dom_input_value'
    assert path['sanitization'] == 'absent_in_value_expression'
    assert path['control_flow'] == 'not_evaluated'


def test_guarded_lane_has_no_markup_path():
    paths = _paths(SCRIPT_GUARDED)
    assert [p for p in paths if p['sink_category'] == 'dom_markup_write'] == []


def test_the_pair_differs_only_in_the_sink_property():
    """Same page, same input, same shape -- only `innerHTML` vs `textContent` differ."""
    assert SCRIPT_UNGUARDED.replace('.innerHTML', '.textContent') == SCRIPT_GUARDED
    assert '<input id="value"' in PAGE
    assert '<div id="result">' in PAGE


def test_the_sanitiser_dimension_is_not_silently_claimed_for_the_decoy():
    """The guarded lane must not invent an `observed_matching_sink` either.

    A decoy that produced `observed_matching_sink` would read as "we verified a sanitiser", which
    nobody did.
    """
    assert all(p['sanitization'] != 'observed_matching_sink' for p in _paths(SCRIPT_GUARDED))
    assert all(p['sanitization'] != 'observed_matching_sink' for p in _paths(SCRIPT_UNGUARDED))
