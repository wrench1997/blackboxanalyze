"""A crossing that exists must be named even when no oracle ran.

The report can only call a crossing *correlated* when an independent oracle backs the source hashes.
On a plain-language walk-through no oracle runs, so the status is honestly `not_correlated...`; the
lines themselves are still a fact the analyser observed, and hiding them is how a user ends up with
"not correlated" while the product knows exactly where the write is.
"""
from app.audit_structured_report import _library_crossing_refs

CROSSING = {
    'status': 'static_library_sink_candidate',
    'page_path': '/app.js',
    'candidates': [{
        'page_call_line': 44, 'source_category': 'dom_input_value', 'source_line': 27,
        'library_path': '/lodash.js', 'library_function': 'baseAssignValue',
        'library_line': 2559,
    }],
}


def test_the_location_rows_survive_without_an_oracle():
    rows = _library_crossing_refs(CROSSING)
    assert len(rows) == 1
    assert (rows[0]['page_call_line'], rows[0]['library_line']) == (44, 2559)


def test_the_rows_carry_no_verdict_language():
    """A location row must not smuggle in a conclusion."""
    row = _library_crossing_refs(CROSSING)[0]
    assert 'vulnerab' not in ' '.join(str(v) for v in row.values()).lower()
    assert 'confirmed' not in ' '.join(str(v) for v in row.values()).lower()
