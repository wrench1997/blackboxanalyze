"""Pin the cross-script locator: it must find the write for the range, and stay quiet elsewhere.

The range is the positive case: a page value flows into `_.zipObjectDeep`, and following that
library function's own graph reaches `object[key] = value` in `baseAssignValue`.  The two negative
cases matter just as much:

* a page whose tainted value never crosses into a library at all;
* a page that *does* cross a boundary (`JSON.parse`) where no computed write is reachable.

Without those, "found a sink" would just mean "found a call".
"""
from __future__ import annotations

from pathlib import Path

from app.audit_cve_range_lodash import SCRIPT as RANGE_SCRIPT, VENDORED_LODASH
from app.browser_source_library_crossing import locate, page_library_calls

ROOT = Path(__file__).resolve().parents[1]


def _library() -> bytes:
    return (ROOT / VENDORED_LODASH).read_bytes()


def test_range_locates_the_computed_write_in_the_visible_library():
    result = locate(RANGE_SCRIPT.encode('utf-8'), {VENDORED_LODASH: _library()})
    assert result['status'] == 'static_library_sink_candidate'
    row = result['candidates'][0]
    assert row['callee'] == '_.zipObjectDeep'
    assert row['source_category'] == 'dom_input_value'
    assert row['library_function'] == 'baseAssignValue'
    assert row['write'].startswith('object[key]')
    # the write is reached through function references, not raw source order
    assert row['resolution_depth'] >= 4


def test_the_locator_reports_what_it_does_not_prove():
    result = locate(RANGE_SCRIPT.encode('utf-8'), {VENDORED_LODASH: _library()})
    assert 'Object.prototype' in result['does_not_prove']
    assert 'runtime value' in result['does_not_prove']


def test_benign_boundary_is_tried_and_rejected():
    result = locate(RANGE_SCRIPT.encode('utf-8'), {VENDORED_LODASH: _library()})
    tried = {row['callee']: row['resolved_write'] for row in result['calls_tried']}
    assert tried.get('parse') is False
    assert tried.get('zipObjectDeep') is True


def test_a_page_with_no_library_crossing_has_no_candidate():
    page = ("var el = document.getElementById('v').value;\n"
            "document.getElementById('out').innerHTML = el;\n")
    result = locate(page.encode('utf-8'), {VENDORED_LODASH: _library()})
    assert result['status'] == 'no_tainted_library_call'
    assert result['candidates'] == []


def test_a_local_helper_is_not_treated_as_a_library():
    """A method on an object the page itself defines is not a library boundary."""
    page = ("var util = { write: function (x) { return x; } };\n"
            "util.write(document.getElementById('v').value);\n")
    assert page_library_calls(page.encode('utf-8')) == []
