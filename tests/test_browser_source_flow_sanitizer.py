"""Sanitizer evidence must be judged per sink class, and must stay narrow.

Measured context (2026-11-03): `app/browser_source_flow.py` emitted a constant
`sanitization='not_evaluated'` for every path, and three separate guards rejected any other
value.  Before widening those guards we need a detector that (a) only credits a sanitizer that
actually addresses the sink, and (b) says "absent in the value expression" rather than
"unsanitised".  These tests pin both properties with real JavaScript parsed by the same
tree-sitter grammar the analyser uses.
"""
from __future__ import annotations

import pytest

tree_sitter = pytest.importorskip('tree_sitter')
tree_sitter_javascript = pytest.importorskip('tree_sitter_javascript')

from app.browser_source_flow import (  # noqa: E402
    SANITIZATION_VOCABULARY,
    _sanitizer_evidence,
)

_PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))


def evidence(code: str, sink: str) -> str:
    raw = code.encode('utf-8')
    return _sanitizer_evidence(_PARSER.parse(raw).root_node, raw, sink)


def test_vocabulary_is_closed():
    assert SANITIZATION_VOCABULARY == ('not_evaluated', 'observed_matching_sink',
                                       'absent_in_value_expression')


def test_markup_sanitizer_is_credited_for_markup_sink():
    assert evidence('el.innerHTML = DOMPurify.sanitize(v);', 'dom_markup_write') == \
        'observed_matching_sink'


def test_encoding_is_not_credit_for_markup_sink():
    """`encodeURIComponent` does nothing for HTML injection.

    Crediting it would be a new kind of fabrication: a "sanitized" path that is not.
    """
    assert evidence('el.innerHTML = encodeURIComponent(v);', 'dom_markup_write') == \
        'absent_in_value_expression'


def test_json_parse_is_not_credited_for_prototype_sink():
    """JSON.parse is not a prototype-pollution sanitiser -- and once I thought it was.

    It declines to create an own `__proto__` key, but that does not stop the parsed object from
    being installed as a prototype or written into a prototype chain.  Crediting it was
    over-crediting; the probe in this session caught it.  With no known sanitiser the honest
    answer is `not_evaluated`, never `absent`.
    """
    assert evidence('Object.setPrototypeOf(t, JSON.parse(s));',
                    'prototype_set_operation') == 'not_evaluated'


def test_markup_sanitizer_is_not_credit_for_prototype_sink():
    """No sanitiser exists for prototype sinks, so the answer is "not evaluated".

    `absent_in_value_expression` would claim we had a criterion and found nothing; for this sink
    class there is no criterion at all, so reporting "absent" would be uninformative dressed up as
    information.
    """
    assert evidence('Object.setPrototypeOf(t, DOMPurify.sanitize(s));',
                    'prototype_set_operation') == 'not_evaluated'


def test_unknown_sink_stays_not_evaluated():
    """No allowlist entry means "not checked", never "clean"."""
    assert evidence('el.innerHTML = DOMPurify.sanitize(v);', 'some_other_sink') == \
        'not_evaluated'


def test_bare_identifier_reports_absent_not_evaluated():
    """A bare identifier *is* a walked value expression with no sanitiser on it.

    Reporting `not_evaluated` here would be less informative than the truth: nothing in the
    expression sanitises the value.  `not_evaluated` is reserved for "no allowlist entry for
    this sink class", i.e. we did not look.
    """
    assert evidence('v;', 'dom_markup_write') == 'absent_in_value_expression'


def test_missing_sink_allowlist_never_reports_absent():
    """An unlisted sink must not be silently reported as "no sanitiser"."""
    assert evidence('v;', 'unlisted_sink') == 'not_evaluated'

def _flow_document(sanitization, control_flow='not_evaluated'):
    return {
        'schema': 'bba-browser-source-flow-v3',
        'status': 'candidate_paths_observed',
        'analysis_scope': ('same_script_cpg_reaching_definitions_with_resolved_call_parameters'
                           '_and_explicit_prototype_sinks'),
        'omitted_path_count': 0,
        'paths': [{
            'source_category': 'dom_input_value', 'sink_category': 'dom_markup_write',
            'source_line': 1, 'source_column': 1, 'sink_line': 1, 'sink_column': 1,
            'relation': 'reaching_definition', 'reaching_definition_hops': 0,
            'sanitization': sanitization, 'control_flow': control_flow,
        }],
    }


def test_collector_accepts_the_closed_vocabulary():
    """Widening the guard must keep accepting exactly the values we compute."""
    from app.browser_source_analysis import _valid_source_flow
    for value in ('not_evaluated', 'observed_matching_sink', 'absent_in_value_expression'):
        assert _valid_source_flow(_flow_document(value)) is True, value


def test_collector_still_rejects_uncomputed_values():
    """The anti-fabrication property: a value nobody computed is refused.

    This is the guard that stops a report from claiming `sanitized` on a path the analyser never
    classified -- the reason the constant existed in the first place.
    """
    from app.browser_source_analysis import _valid_source_flow
    for value in ('sanitized', 'safe', 'clean', '', None, 'ABSENT_IN_VALUE_EXPRESSION'):
        assert _valid_source_flow(_flow_document(value)) is False, value


def test_collector_still_rejects_any_control_flow_claim():
    """`control_flow` is NOT widened in this change; it must stay pinned."""
    from app.browser_source_analysis import _valid_source_flow
    assert _valid_source_flow(_flow_document('absent_in_value_expression',
                                            control_flow='walked_linear')) is False
