"""The sink fact a human reads off the source: is the dangerous key checked?

A computed write alone says very little.  `baseAssignValue` *does* guard `key == '__proto__'`, and the
range still pollutes because the second write uses a normal key -- that distinction decides whether a
candidate is worth pursuing, so the product should state it instead of leaving it to a guess.
"""
from pathlib import Path

from app.audit_cve_range_lodash import SCRIPT, VENDORED_LODASH
from app.browser_source_library_crossing import locate

ROOT = Path(__file__).resolve().parents[1]

UNGUARDED_LIBRARY = b"""
function setDeep(object, key, value) {
  object[key] = value;
  return object;
}
"""

GUARDED_LIBRARY = b"""
function setDeep(object, key, value) {
  if (key === '__proto__') { return; }
  object[key] = value;
  return object;
}
"""

PAGE = b"var path = document.getElementById('x').value; lib.setDeep({}, path, 1);"


def _row(library: bytes) -> dict:
    result = locate(PAGE, {'/lib.js': library})
    assert result['status'] == 'static_library_sink_candidate', result
    return result['candidates'][0]


def test_the_real_library_reports_its_guard_and_its_write():
    library = (ROOT / VENDORED_LODASH).read_bytes()
    result = locate(SCRIPT.encode(), {'/lodash.js': library})
    row = result['candidates'][0]
    assert row['library_function'] == 'baseAssignValue'
    assert row['write'].startswith('object[key]')
    assert row['sink_guard']['state'] == 'present'
    checks = row['sink_guard']['checks']
    assert any(check['literal'] == '__proto__' and check['line'] > 0 for check in checks)
    # The guard sits above the write; that ordering is the fact, not a verdict.
    assert min(check['line'] for check in checks) < row['library_line']


def test_a_library_without_the_check_reports_absent():
    row = _row(UNGUARDED_LIBRARY)
    assert row['sink_guard']['state'] == 'absent'
    assert row['sink_guard']['checks'] == []


def test_a_guarded_library_reports_the_literal_and_line():
    row = _row(GUARDED_LIBRARY)
    assert row['sink_guard']['state'] == 'present'
    assert row['sink_guard']['checks'][0]['literal'] == '__proto__'


# --- one hop: a guard moved into a helper or a table is still a guard on this path -------------

HELPER_TABLE_LIBRARY = b"""
var DENY = ['__proto__', 'constructor'];
function denied(key) { return DENY.indexOf(String(key)) >= 0; }
function setDeep(object, key, value) {
  if (denied(key)) { return; }
  object[key] = value;
}
"""

HELPER_WITHOUT_TABLE = b"""
function denied(key) { return key.length > 100; }
function setDeep(object, key, value) {
  if (denied(key)) { return; }
  object[key] = value;
}
"""

TABLE_BUT_HELPER_NEVER_CALLED = b"""
var DENY = ['__proto__'];
function denied(key) { return DENY.indexOf(String(key)) >= 0; }
function setDeep(object, key, value) {
  object[key] = value;
}
"""


def test_a_guard_in_a_local_helper_and_its_table_is_found():
    guard = _row(HELPER_TABLE_LIBRARY)['sink_guard']
    assert guard['state'] == 'present'
    # The scope says how far the reading looked, so nobody mistakes it for a direct check.
    assert guard['scope'] == 'local_helper'
    # The chain names every hop the reading took: the helper, then the table it consults.
    assert any(check['literal'] == '__proto__' and check.get('via') == 'denied->DENY'
               for check in guard['checks'])


def test_a_helper_that_checks_nothing_is_not_a_guard():
    guard = _row(HELPER_WITHOUT_TABLE)['sink_guard']
    assert guard['state'] == 'absent'
    assert guard['scope'] == 'none'


def test_a_table_in_a_helper_that_is_never_called_is_not_a_guard():
    guard = _row(TABLE_BUT_HELPER_NEVER_CALLED)['sink_guard']
    assert guard['state'] == 'absent'


def test_a_direct_check_is_labelled_as_the_function_body():
    guard = _row(GUARDED_LIBRARY)['sink_guard']
    assert guard['state'] == 'present'
    assert guard['scope'] == 'function_body'
    assert all('via' not in check for check in guard['checks'])


def test_the_report_projection_keeps_the_scope_and_the_helper_name():
    from app.audit_structured_report import _guard_refs

    projected = _guard_refs({'state': 'present', 'scope': 'local_helper',
                             'checks': [{'literal': '__proto__', 'line': 2551, 'via': 'BBA_DENY'}]})
    assert projected['scope'] == 'local_helper'
    assert projected['checks'][0]['via'] == 'BBA_DENY'
    # A fact recorded before this field existed must not be dressed up as a direct reading.
    legacy = _guard_refs({'state': 'present', 'checks': [{'literal': '__proto__', 'line': 9}]})
    assert legacy['scope'] == 'unknown'


# --- how far the reading goes, and where it stops ---------------------------------------------

TWO_LAYERS = b"""
var DENY = ['__proto__'];
function isDenied(key) { return DENY.indexOf(String(key)) >= 0; }
function denied(key) { return isDenied(key); }
function setDeep(object, key, value) {
  if (denied(key)) { return; }
  object[key] = value;
}
"""

THREE_LAYERS = b"""
var DENY = ['__proto__'];
function deep(key) { return DENY.indexOf(String(key)) >= 0; }
function isDenied(key) { return deep(key); }
function denied(key) { return isDenied(key); }
function setDeep(object, key, value) {
  if (denied(key)) { return; }
  object[key] = value;
}
"""

OTHER_SCRIPT = b"""
var DENY = ['__proto__'];
function pageDenied(key) { return DENY.indexOf(String(key)) >= 0; }
"""

CROSS_FILE_LIBRARY = b"""
function setDeep(object, key, value) {
  if (pageDenied(key)) { return; }
  object[key] = value;
}
"""


def test_two_call_layers_are_still_read():
    guard = _row(TWO_LAYERS)['sink_guard']
    assert guard['state'] == 'present'
    assert guard['hops'] == 2
    assert guard['checks'][0]['via'] == 'denied->isDenied->DENY'


def test_the_walk_stops_at_its_budget_and_says_absent():
    # Three layers is past the budget. Saying "absent" here is the honest answer: the fact is about
    # what this reading covered, not a claim that no guard exists anywhere.
    guard = _row(THREE_LAYERS)['sink_guard']
    assert guard['state'] == 'absent'
    assert guard['scope'] == 'none'
    assert guard['hops'] is None


def test_a_helper_in_another_visible_script_is_found_and_labelled():
    result = locate(PAGE, {'/lib.js': CROSS_FILE_LIBRARY, '/app.js': OTHER_SCRIPT})
    guard = result['candidates'][0]['sink_guard']
    assert guard['state'] == 'present'
    # Where the helper lives decides the label: another script is not this library.
    assert guard['scope'] == 'external_script'
    assert guard['checks'][0]['via'] == 'pageDenied->DENY'


# --- the code window a model can check the claim against ----------------------------------------

def test_the_analysis_cuts_an_excerpt_from_the_same_bytes():
    from app.browser_source_analysis import _excerpt_ref

    raw = b"\n".join([b"line one", b"var DENY = ['__proto__'];", b"line three"])
    excerpt = _excerpt_ref(raw, 2)
    assert excerpt['line'] == 2
    assert [row[1] for row in excerpt['lines']][1] == "var DENY = ['__proto__'];"
    # Tied to the bytes that were analysed: a later re-fetch is not this evidence.
    import hashlib
    assert excerpt['source_sha256'] == hashlib.sha256(raw).hexdigest()


def test_the_excerpt_is_bounded_and_refuses_what_it_cannot_cut():
    from app.browser_source_analysis import (_excerpt_ref, EXCERPT_MAX_LINE_CHARS,
                                             EXCERPT_WINDOW)
    # The over-long line must fall inside the window, otherwise nothing needs truncating.
    raw = b"\n".join([b"x" * 400] + [b"y"] * 40)
    excerpt = _excerpt_ref(raw, 3)
    assert len(excerpt['lines']) <= 2 * EXCERPT_WINDOW + 1
    assert max(len(row[1]) for row in excerpt['lines']) <= EXCERPT_MAX_LINE_CHARS
    assert excerpt['truncated'] is True
    # No invention: nothing to cut means no excerpt.
    assert _excerpt_ref(raw, 999) is None
    assert _excerpt_ref(None, 1) is None
    assert _excerpt_ref(raw, 0) is None


def test_the_report_keeps_a_valid_window_and_drops_a_bogus_one():
    from app.audit_structured_report import _library_crossing_refs

    window = {'line': 2560, 'first_line': 2554, 'last_line': 2566, 'truncated': False,
              'source_sha256': 'a' * 64,
              'lines': [[2559, 'object[key] = value;'], [2560, 'if (deniedKey(key)) { return; }']]}
    row = {'page_call_line': 44, 'source_line': 27, 'source_category': 'dom_input_value',
           'library_path': '/lodash.js', 'library_function': 'baseAssignValue',
           'library_line': 2560, 'excerpt': window}
    kept = _library_crossing_refs({'page_path': '/app.js', 'candidates': [row]})[0]
    assert kept['excerpt']['lines'][1][0] == 2560
    # A malformed window is dropped rather than trusted.
    broken = dict(row, excerpt={'line': 'x'})
    assert 'excerpt' not in _library_crossing_refs({'page_path': '/app.js',
                                                    'candidates': [broken]})[0]
