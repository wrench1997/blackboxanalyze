"""Regression tests for the page scanner, taint tracker and template reachability.

Every test here corresponds to a defect that was measured on real input during this work.
The scanner had no tests at all, which is how it shipped with jQuery's `.html()` missing
from its sink table and with a 0/23 score on BWAPP before anyone noticed.

Run: python -m pytest tests/test_page_scanner.py -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, str(SCRIPTS / filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ps = _load('bba_page_scanner', 'page_scanner.py')
tt = _load('bba_taint_tracker', 'taint_tracker.py')
tr = _load('bba_template_reachability', 'template_reachability.py')


# ---------------------------------------------------------------- units()

def test_bare_script_is_one_unit():
    """A corpus row is a bare IIFE with no <script> wrapper.

    The first version only split <script> blocks, so a bare script produced zero units and
    every known-vulnerable corpus row came back clean.
    """
    script = '(function(){ var value = "x"; output.innerHTML = value; })();'
    us = ps.units(script)
    assert len(us) >= 1
    assert any('innerHTML' in u['text'] for u in us)


def test_template_blocks_are_not_scanned_as_javascript():
    """21 of kongfz_index.html's 27 <script> blocks are doT templates, not code.

    Scanning them produced 24 bogus units and hid the real ones.
    """
    page = (
        '<script id="tpl" type="text/x-dot-template"><div>{{= it.name }}</div></script>'
        '<script>var value = "x"; output.innerHTML = value;</script>'
    )
    us = ps.units(page)
    assert all('{{= it.name }}' not in u['text'] for u in us)
    assert any('innerHTML' in u['text'] for u in us)


def test_code_outside_functions_is_its_own_unit():
    """The call lives outside the function that defines the sink.

    Emitting only function bodies dropped `else { var rows = query(value); }`, so every
    call-shaped family came back clean while only its own definition was scanned.
    """
    script = (
        'function query(v) { return v; }\n'
        'var value = "x";\n'
        'var rows = query(value);\n'
    )
    us = ps.units(script)
    texts = [u['text'] for u in us]
    assert any('var rows = query(value)' in t for t in texts), texts


# ---------------------------------------------------------------- sinks

def test_jquery_html_is_a_sink():
    """`.html()` was missing from the sink table entirely.

    It is the most common DOM XSS sink on real pages, and the kongfz search-history XSS
    renders through it.
    """
    hit = ps.write_sink_in('box.html(rendered);')
    assert hit is not None
    assert hit[0] == 'markup_write'


def test_jquery_html_without_argument_is_a_getter():
    """`.html()` with no argument reads markup; it does not write it."""
    assert ps.write_sink_in('var t = el.html();') is None


def test_method_definition_is_not_a_call():
    """`html:function(){...}` declares the method; it does not call it."""
    assert ps.write_sink_in('b.fn.extend({html:function(){ return this; }});') is None


def test_function_definition_is_not_a_call():
    """`function query(value) {` declares the sink; the finding is at its call site."""
    assert ps.write_sink_in('function query(value) { return value; }') is None


def test_literal_argument_is_not_a_tainted_sink():
    """`localStorage.setItem("bba", "")` writes a constant, not a value."""
    assert ps.write_sink_in('localStorage.setItem("bba", "");') is None


def test_guarded_call_is_not_a_finding():
    """`f(value, true)` asks for the check; only `f(value, false)` is unguarded."""
    assert ps.write_sink_in('var doc = loadObject(value, true);') is None
    assert ps.write_sink_in('var doc = loadObject(value, false);') is not None


def test_transformed_value_is_not_a_finding():
    """`query(value.replace(...))` rewrites the value before the sink sees it."""
    assert ps.write_sink_in('var rows = query(value.replace(/\'/g, "\'\'"));') is None


def test_exclusions_look_at_the_call_not_the_line():
    """Minified code puts a whole function on one line.

    A first version checked the whole line, so one unrelated literal anywhere in a
    44908-character function suppressed the real finding.
    """
    line = (
        'var a = localStorage.setItem("k", "v");'
        'var b = box.html(rendered);'
    )
    hit = ps.write_sink_in(line)
    assert hit is not None, 'the .html(rendered) call must survive a literal elsewhere on the line'


# ---------------------------------------------------------------- taint

def test_taint_follows_a_form_value_to_a_sink():
    unit = 'var value = document.getElementById("v").value;\noutput.innerHTML = value;'
    t = tt.taint_at_sink(unit, 'output.innerHTML = value;')
    assert t is not None
    assert t['var'] == 'value'


def test_taint_propagates_through_an_alias():
    unit = 'var raw = location.search;\nvar v = raw;\nbox.innerHTML = v;'
    t = tt.taint_at_sink(unit, 'box.innerHTML = v;')
    assert t is not None
    assert t['var'] == 'v'


def test_sanitised_value_is_not_tainted():
    unit = 'var v = encodeURIComponent(location.search);\nbox.innerHTML = v;'
    assert tt.taint_at_sink(unit, 'box.innerHTML = v;') is None


def test_clean_value_is_not_tainted():
    unit = 'var v = "constant";\nbox.innerHTML = v;'
    assert tt.taint_at_sink(unit, 'box.innerHTML = v;') is None


def test_e_data_alone_is_not_a_postmessage_source():
    """`e.data` is the conventional name for an AJAX response as often as for an event.

    Treating it as a message source made the kongfz search-history render look like a
    postMessage sink when it is an AJAX one.
    """
    unit = 'var v = e.data;\nbox.innerHTML = v;'
    t = tt.taint_at_sink(unit, 'box.innerHTML = v;')
    assert t is None, 'e.data must not be classified as postMessage'


# ---------------------------------------------------------------- templates

def test_unescaped_template_tags_are_found():
    """`{{= }}` is the raw tag in this doT build; `{{! }}` escapes.

    Measured on the live page: `{{= it.w }}` with `'" onmouseover="X=1'` renders
    `<li data-word="" onmouseover="X=1">` (quote survives), while `{{! it.w }}` renders
    `&#34;` (quote escaped). The doT README says the opposite, and following it missed the
    real sink on kongfz.
    """
    tpl = '<li data-word="{{= item.word }}"></li><span>{{! item.safe }}</span>'
    assert ps.unescaped_template_tags(tpl) == ['item.word']
    assert ps.escaped_template_tags(tpl) == ['item.safe']


def test_template_route_needs_compile_write_and_raw_tag():
    page = (
        '<script id="t" type="text/x-dot-template">{{= item.word }}</script>'
        '<script>var fn = doT.template($("#t").html()); box.html(fn({data: d}));</script>'
    )
    templates = {'#t': '{{= item.word }}'}
    r = ps.scan_page(page, templates=templates)
    tpl_findings = [f for f in r['findings'] if f['sink_category'] == 'template_render']
    assert len(tpl_findings) == 1
    assert tpl_findings[0]['unescaped_tags'] == ['item.word']


def test_template_without_raw_tag_is_not_a_finding():
    """An escaped tag is not a finding.

    kongfz's #cart-list-tpl renders `{{! item.itemName }}` and driving it produced
    `present_not_executed` with the payload visible as text -- the tag escaped it.
    """
    page = (
        '<script id="t" type="text/x-dot-template">{{! item.word }}</script>'
        '<script>var fn = doT.template($("#t").html()); box.html(fn({data: d}));</script>'
    )
    r = ps.scan_page(page, templates={'#t': '{{! item.word }}'})
    assert not [f for f in r['findings'] if f['sink_category'] == 'template_render']


# ---------------------------------------------------------------- reachability

def test_client_store_in_the_render_expression_is_reachable():
    r = tr.classify_render('{data: localStorage.getItem("k")}')
    assert r['reachable'] is True
    assert r['source'] == 'localStorage'


def test_server_shaped_expression_is_a_hint_not_a_verdict():
    """`{data: e.data}` looks like an AJAX response and may be refilled from a store.

    Reporting it as `False` would have called the kongfz search-history XSS safe.
    """
    r = tr.classify_render('{data: e.data}')
    assert r['reachable'] is None
    assert r['needs_dynamic_check'] is True


def test_unknown_expression_is_reported_as_unknown():
    r = tr.classify_render('{base: this.base}')
    assert r['reachable'] is None
    assert r['needs_dynamic_check'] is True


def test_no_fallback_to_scanning_the_whole_unit():
    """A minified widget is one 44908-character unit holding every store access it makes.

    Falling back to it called a server-sourced cart template attacker-controlled.
    """
    unit = 'var c = document.cookie; var x = 1;' * 100
    r = tr.classify_render('{base: this.base}', unit)
    assert r['reachable'] is None, 'the unit must not decide reachability on its own'


# ---------------------------------------------------------------- end to end

def test_scan_page_reports_what_it_looked_at():
    """A zero-finding result must be distinguishable from 'nothing was scanned'."""
    r = ps.scan_page('<script>var x = 1;</script>')
    assert 'unit_count' in r
    assert 'units_scanned' in r
    assert r['taint_tracking'] is True


def test_untainted_writes_are_kept_visible():
    """A write with no source is not silently dropped; it is reported separately."""
    page = '<script>var v = "x"; box.html(v);</script>'
    r = ps.scan_page(page)
    assert r['finding_count'] == 0
    assert r['untainted_write_count'] >= 1

# ---------------------------------------------------------------- evidence adapter

se = _load('bba_scanner_evidence', 'scanner_evidence.py')


def _finding(**kw):
    base = {'template_ref': '#t', 'unescaped_tags': ['item.word'],
            'sink_category': 'template_render', 'reachable': None,
            'data_source': None, 'reachability_confidence': 'none', 'line': 'x'}
    base.update(kw)
    return base


def test_undriven_finding_is_unproven_not_safe():
    """A chain that was found but never driven is unproven, not clean.

    The adapter first passed the string 'observed' for each half; `_half_state` reads a
    half as observed only when it is a dict, so every finding came out `not_exploitable`.
    """
    v = se.verdict_for(_finding())
    assert v['verdict'] == 'exploit_unproven'
    assert v['missing'] == ['black_box']
    assert v['is_vulnerability_claim'] is False


def test_driven_self_proving_finding_is_likely():
    v = se.verdict_for(_finding(), driven=True, effect_observed=True,
                       effect_self_proving=True)
    assert v['verdict'] == 'exploit_likely'
    assert v['is_likely_vulnerability'] is True
    assert v['is_vulnerability_claim'] is False


def test_driven_with_clean_control_is_confirmed():
    v = se.verdict_for(_finding(), driven=True, effect_observed=True,
                       matched_negative_clean=True)
    assert v['verdict'] == 'exploit_confirmed'
    assert v['is_vulnerability_claim'] is True


def test_summarize_separates_the_three_buckets():
    findings = [
        _finding(template_ref='#a'),
        _finding(template_ref='#b', reachable=False, data_source='ajax'),
    ]
    s = se.summarize(findings)
    assert len(s['needs_drive']) == 1
    assert len(s['server_sourced']) == 1
    assert len(s['confirmed_or_likely']) == 0
