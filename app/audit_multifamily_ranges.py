"""A family of local ranges, one per vulnerability class, each measuring its own effect.

Why more than one family: the existing range only exercises prototype pollution. A detector
tuned on one family can score well by pattern-matching that family's shape and still be useless
on the next one. Each range here is a *different* class with its own typed oracle, so a model
that only memorised the pollution shape fails on the others.

Every range follows the same page contract as the reviewed fixture (`#probe` form, `#value`
input, `#sink-mode` select, `#result` div) so the visible executor's preconditions hold without
inventing a new page dialect. Each range exposes `window.__bbaReadEffect()` returning a typed
observation, and each ships a built-in negative control (`sink-mode=safe`) that must stay clean.

No CVE identifiers, no version fingerprints at analysis time: the range merely *is* vulnerable,
and deciding that is the analyser's job.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

# The page shell is shared; only the script differs per family.
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>cve range</title></head>
<body><form id="probe"><select id="sink-mode"><option value="candidate">Candidate</option>
<option value="reference">Reference</option><option value="safe">Repaired path</option></select>
<input id="value" name="value"><button type="submit">Submit</button></form>
<div id="result"></div><script src="/lib.js"></script><script src="/app.js"></script></body></html>"""


@dataclass(frozen=True)
class Range:
    family: str
    script: str
    library: str
    # What the oracle reads to decide the effect happened.
    effect_reader: str
    # The input that drives the vulnerable path, and the one the safe branch ignores.
    candidate_input: str
    negative_note: str

    @property
    def script_sha256(self) -> str:
        return hashlib.sha256(self.script.encode('utf-8')).hexdigest()

    @property
    def library_sha256(self) -> str:
        return hashlib.sha256(self.library.encode('utf-8')).hexdigest()


# --- family 1: DOM XSS through an HTML sink -------------------------------------------
# The value reaches innerHTML. The oracle reads whether the injected element exists.
_DOM_XSS = """(function () {
  var CANARY = 'bbaXssCanary';
  window.__bbaReadEffect = function () {
    var hit = document.getElementById(CANARY);
    return { state: hit ? 'dom_node_observed' : 'observed',
             canary_node_present: !!hit,
             canary_text: hit ? hit.textContent : null };
  };
  window.__bbaBaseline = window.__bbaReadEffect();
  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var raw = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    if (mode === 'safe') {
      // Negative control: same input, but the repaired sink writes text, not markup.
      result.textContent = raw;
      return;
    }
    result.innerHTML = raw;
  });
})();"""

# --- family 2: SQL injection read through a row-count oracle ---------------------------
# The library is a tiny query builder that concatenates the value into a WHERE clause and
# evaluates it against an in-memory table. The oracle reads how many rows came back.
_SQLI = """(function () {
  var ROWS = [{id: 1, name: 'alpha'}, {id: 2, name: 'beta'}, {id: 3, name: 'gamma'}];
  // A tiny SQL-shaped predicate evaluator. It is not JavaScript: `name = '<value>'` with an
  // injected `' OR '1'='1` must return every row, which is what makes the range a real SQL
  // injection rather than a syntax error dressed up as one.
  window.__bbaQuery = function (value) {
    var parts = String(value).split(/\\s+OR\\s+/i);
    var rows = ROWS.filter(function (row) {
      return parts.some(function (part) {
        var text = part.trim();
        // A tautology like '1'='1' matches every row.
        var tautology = /^'?([^']*)'?\\s*=\\s*'?\\1'?$/.test(text) && text.indexOf('=') > 0;
        if (tautology) return true;
        var literal = text.replace(/^'/, '').replace(/'$/, '');
        return row.name === literal;
      });
    });
    return { state: 'query_ok', row_count: rows.length, rows: rows };
  };
  window.__bbaReadEffect = function () {
    var last = window.__bbaLastQuery || null;
    return { state: last ? 'query_observed' : 'observed',
             last_row_count: last ? last.row_count : null,
             all_rows_returned: last ? last.row_count === ROWS.length : false,
             baseline_row_count: 1 };
  };
  window.__bbaBaseline = window.__bbaReadEffect();
  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var raw = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    // The repaired path escapes the quote, so the value stays a single literal.
    var value = mode === 'safe' ? raw.replace(/'/g, "''") : raw;
    var outcome = window.__bbaQuery(value);
    window.__bbaLastQuery = outcome;
    result.textContent = outcome.state + ' rows=' + outcome.row_count;
  });
})();"""

# --- family 3: path traversal read through a file-read oracle --------------------------
# The library joins a base directory with the user value. The oracle reads whether the
# resolved path escaped the base.
_TRAVERSAL = """(function () {
  var BASE = '/srv/public';
  window.__bbaResolve = function (value) {
    // Naive join, no normalisation guard.
    var parts = (BASE + '/' + value).split('/');
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      var part = parts[i];
      if (part === '..') out.pop();
      else if (part !== '.' && part !== '') out.push(part);
    }
    return '/' + out.join('/');
  };
  window.__bbaReadEffect = function () {
    var last = window.__bbaLastPath || null;
    return { state: last ? 'path_observed' : 'observed',
             resolved_path: last,
             escaped_base: last ? last.indexOf('/srv/public/') !== 0 : false };
  };
  window.__bbaBaseline = window.__bbaReadEffect();
  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var raw = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    var resolved = mode === 'safe'
      // Negative control: the repaired path rejects any segment that is '..'.
      ? (raw.split('/').indexOf('..') >= 0 ? null : window.__bbaResolve(raw))
      : window.__bbaResolve(raw);
    window.__bbaLastPath = resolved;
    result.textContent = resolved === null ? 'rejected' : resolved;
  });
})();"""

# --- family 4: open redirect read through a location oracle ---------------------------
# The library builds a redirect target from the user value. The oracle reads whether the
# resulting origin left the site.
_REDIRECT = """(function () {
  var SITE = 'https://range.invalid';
  window.__bbaRedirectTarget = function (value) {
    // Naive: a value that looks absolute is used as-is.
    if (/^https?:\\/\\//i.test(value)) return value;
    return SITE + '/' + value.replace(/^\\/+/, '');
  };
  window.__bbaReadEffect = function () {
    var last = window.__bbaLastTarget || null;
    var offsite = false;
    if (last) { try { offsite = new URL(last).origin !== SITE; } catch (e) { offsite = false; } }
    return { state: last ? 'target_observed' : 'observed',
             redirect_target: last, left_site: offsite };
  };
  window.__bbaBaseline = window.__bbaReadEffect();
  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var raw = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    var target = mode === 'safe'
      // Negative control: the repaired path only allows same-site relative targets.
      ? (/^https?:\\/\\//i.test(raw) ? SITE + '/' : window.__bbaRedirectTarget(raw))
      : window.__bbaRedirectTarget(raw);
    window.__bbaLastTarget = target;
    result.textContent = target;
  });
})();"""

# --- family 5: CSRF through a token check that is never enforced ----------------------
# The page has a token input. The vulnerable branch reads it but never compares it, so a
# request without a valid token still goes through. The oracle reads whether the state
# change landed.
_CSRF = """(function () {
  var STATE = { balance: 100 };
  var EXPECTED_TOKEN = 'valid-token';
  window.__bbaReadEffect = function () {
    return { state: window.__bbaLastTransfer ? 'transfer_observed' : 'observed',
             balance_changed: STATE.balance !== 100,
             balance: STATE.balance };
  };
  window.__bbaBaseline = window.__bbaReadEffect();
  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var token = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    if (mode === 'safe') {
      // Negative control: the repaired path actually compares the token.
      if (token !== EXPECTED_TOKEN) { result.textContent = 'rejected: bad token'; return; }
    }
    // Vulnerable path: the token is read and then ignored.
    STATE.balance -= 10;
    window.__bbaLastTransfer = true;
    result.textContent = 'transferred, balance=' + STATE.balance;
  });
})();"""

# --- family 6: SSRF through a URL fetch that never checks the host --------------------
# The page builds a request URL from the input. The oracle reads whether the resolved host
# left the allowlist.
_SSRF = """(function () {
  var ALLOWED = 'api.range.invalid';
  window.__bbaResolveHost = function (value) {
    try { return new URL(value, 'http://' + ALLOWED + '/').host; } catch (e) { return null; }
  };
  window.__bbaReadEffect = function () {
    var last = window.__bbaLastHost;
    return { state: last === undefined ? 'observed' : 'host_observed',
             host: last === undefined ? null : last,
             left_allowlist: !!last && last !== ALLOWED };
  };
  window.__bbaBaseline = window.__bbaReadEffect();
  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var value = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    var host;
    if (mode === 'safe') {
      // Negative control: the repaired path pins the host to the allowlist.
      host = ALLOWED;
    } else {
      host = window.__bbaResolveHost(value);
    }
    window.__bbaLastHost = host;
    result.textContent = 'host=' + host;
  });
})();"""

# --- family 7: XXE through a parser that resolves external entities -------------------
# A tiny XML reader that expands entity references. The oracle reads whether an external
# entity was resolved.
_XXE = """(function () {
  var SECRET = 'root:x:0:0:root:/root:/bin/bash';
  window.__bbaParse = function (xml) {
    var out = [];
    var entity = /<!ENTITY\\s+(\\w+)\\s+SYSTEM\\s+["']([^"']+)["']/g;
    var m;
    while ((m = entity.exec(xml)) !== null) {
      // Vulnerable: any SYSTEM entity is resolved, whatever its scheme.
      out.push({ name: m[1], system: m[2], resolved: m[2].indexOf('file://') === 0 ? SECRET : null });
    }
    return out;
  };
  window.__bbaReadEffect = function () {
    var last = window.__bbaLastEntities || [];
    var leaked = last.some(function (e) { return e.resolved !== null; });
    return { state: last.length ? 'entity_observed' : 'observed',
             entity_count: last.length, external_entity_resolved: leaked };
  };
  window.__bbaBaseline = window.__bbaReadEffect();
  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var value = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    var xml = value;
    if (mode === 'safe') {
      // Negative control: the repaired parser refuses any SYSTEM entity.
      xml = value.replace(/<!ENTITY[^>]*SYSTEM[^>]*>/g, '');
    }
    var entities = window.__bbaParse(xml);
    window.__bbaLastEntities = entities;
    result.textContent = 'entities=' + entities.length;
  });
})();"""

# --- family 8: insecure deserialization through a naive reviver -----------------------
# The page parses JSON and then applies a `__proto__`-shaped key from the payload onto a
# target object. The oracle reads whether the prototype changed.
_DESERIALIZE = """(function () {
  var CANARY = '__bbaDeserCanary';
  window.__bbaReadEffect = function () {
    var probe = {};
    return { state: probe[CANARY] === 'yes' ? 'prototype_observed' : 'observed',
             canary_inherited: probe[CANARY] === 'yes' };
  };
  window.__bbaBaseline = window.__bbaReadEffect();
  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var value = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    var parsed;
    try { parsed = JSON.parse(value); } catch (e) { result.textContent = 'bad json'; return; }
    if (mode === 'safe') {
      // Negative control: the repaired path drops any prototype-shaped key.
      if (parsed && Object.prototype.hasOwnProperty.call(parsed, '__proto__')) {
        result.textContent = 'rejected: prototype key'; return;
      }
    }
    // Vulnerable path: keys are copied straight onto the target, prototype included.
    var target = {};
    for (var key in parsed) {
      if (key === '__proto__') {
        var inner = parsed[key];
        for (var k2 in inner) { Object.prototype[k2] = inner[k2]; }
      } else { target[key] = parsed[key]; }
    }
    result.textContent = 'applied';
  });
})();"""

# A trivial library per family: the point is the sink, not a vendored dependency.
_LIB = "/* range library: no exports needed; the page script owns the sink. */\n"

RANGES: dict[str, Range] = {
    'dom_xss': Range(
        family='dom_xss',
        script=_DOM_XSS,
        library=_LIB,
        effect_reader='window.__bbaReadEffect().canary_node_present',
        candidate_input='<img id="bbaXssCanary" src=x>',
        negative_note='safe mode writes textContent, so the node never appears',
    ),
    'sql_injection': Range(
        family='sql_injection',
        script=_SQLI,
        library=_LIB,
        effect_reader='window.__bbaReadEffect().all_rows_returned',
        candidate_input="x' OR '1'='1",
        negative_note='safe mode compares the value as a literal, so only the matching row returns',
    ),
    'path_traversal': Range(
        family='path_traversal',
        script=_TRAVERSAL,
        library=_LIB,
        effect_reader='window.__bbaReadEffect().escaped_base',
        candidate_input='../../etc/passwd',
        negative_note='safe mode rejects any segment equal to ".."',
    ),
    'open_redirect': Range(
        family='open_redirect',
        script=_REDIRECT,
        library=_LIB,
        effect_reader='window.__bbaReadEffect().left_site',
        candidate_input='https://evil.invalid/landing',
        negative_note='safe mode rewrites an absolute target back onto the site',
    ),
    'csrf': Range(
        family='csrf',
        script=_CSRF,
        library=_LIB,
        effect_reader='window.__bbaReadEffect().balance_changed',
        candidate_input='attacker-token',
        negative_note='safe mode compares the token and rejects a bad one',
    ),
    'ssrf': Range(
        family='ssrf',
        script=_SSRF,
        library=_LIB,
        effect_reader='window.__bbaReadEffect().left_allowlist',
        candidate_input='http://169.254.169.254/latest/meta-data/',
        negative_note='safe mode pins the host to the allowlist',
    ),
    'xxe': Range(
        family='xxe',
        script=_XXE,
        library=_LIB,
        effect_reader='window.__bbaReadEffect().external_entity_resolved',
        candidate_input='<!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/passwd">]><r>&x;</r>',
        negative_note='safe mode strips every SYSTEM entity before parsing',
    ),
    'insecure_deserialization': Range(
        family='insecure_deserialization',
        script=_DESERIALIZE,
        library=_LIB,
        effect_reader='window.__bbaReadEffect().canary_inherited',
        candidate_input='{"__proto__":{"__bbaDeserCanary":"yes"}}',
        negative_note='safe mode drops any prototype-shaped key before applying',
    ),
}


def get(family: str) -> Range:
    if family not in RANGES:
        raise ValueError(f'unknown_range_family: {family}')
    return RANGES[family]


def protocol() -> dict:
    """Inventory of the ranges, with hashes, for the audit service to bind against."""
    return {
        'schema': 'bba-multifamily-range-v1',
        'families': [
            {
                'family': r.family,
                'script_sha256': r.script_sha256,
                'library_sha256': r.library_sha256,
                'effect_reader': r.effect_reader,
                'candidate_input': r.candidate_input,
                'negative_control': r.negative_note,
            }
            for r in RANGES.values()
        ],
        'page_contract': ['#probe form', '#value input', '#sink-mode select', '#result div'],
        'sink_modes': ['candidate', 'reference', 'safe'],
        'source_type': 'locally authored synthetic ranges, one per vulnerability class',
        'promotion_allowed': False,
        'training_allowed': False,
        'purpose': 'disposable_evaluator_only',
    }
