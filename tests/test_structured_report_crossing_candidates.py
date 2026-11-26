"""A location claim must name the lines it points at.

The report can say `static_library_sink_correlated`; if it hands back an empty candidate list the
user gets a claim with nothing to look at.  That shipped once, because the crossing reaches this
module in two shapes and only one of them was read.
"""
from app.audit_structured_report import _library_crossing_refs

FLAT = {
    'status': 'static_library_sink_candidate',
    'page_path_shape': '/app.js', 'call_line': 44, 'source_category': 'dom_input_value',
    'source_line': 27, 'library_path_shape': '/lodash.js',
    'library_function': 'baseAssignValue', 'library_line': 2559,
}

RAW = {
    'status': 'static_library_sink_candidate',
    'page_path': '/app.js',
    'candidates': [{
        'page_call_line': 44, 'callee': '_.zipObjectDeep', 'source_category': 'dom_input_value',
        'source_line': 27, 'library_path': '/lodash.js',
        'library_function': 'baseAssignValue', 'library_line': 2559,
        'write': 'object[key] = value',
    }],
}


def test_the_flattened_projection_names_the_lines():
    rows = _library_crossing_refs(FLAT)
    assert len(rows) == 1
    row = rows[0]
    assert (row['page_path'], row['page_call_line']) == ('/app.js', 44)
    assert (row['library_path'], row['library_function'], row['library_line']) == (
        '/lodash.js', 'baseAssignValue', 2559)


def test_the_raw_analyser_shape_names_the_same_lines():
    assert _library_crossing_refs(RAW) == _library_crossing_refs(FLAT)


def test_missing_or_malformed_input_yields_nothing():
    assert _library_crossing_refs(None) == []
    assert _library_crossing_refs({}) == []
    broken = dict(FLAT, library_line=0)
    assert _library_crossing_refs(broken) == []
    unsafe = dict(FLAT, library_path_shape='/lodash.js?x=1')
    assert _library_crossing_refs(unsafe) == []
