"""A local CVE range built from a real vulnerable library that is NOT lodash.

Why a second library family: the existing range exercises `_.zipObjectDeep`. A detector tuned
on that shape can score well by recognising `baseAssignValue` and still be useless on the next
library. `set-value` 2.0.0 (CVE-2019-10747) writes `current[key] = val` with no key filtering at
all, so the sink is a plain computed assignment reached through a dotted path -- a different
shape, and the fixed 2.0.1 build adds exactly one predicate:

    function isValidKey(key) {
      return key !== '__proto__' && key !== 'constructor' && key !== 'prototype';
    }

Facts established by measurement, not assumption:

* `setValue({}, '__proto__.bbaPolluted', 'yes')` against 2.0.0 sets
  `Object.prototype.bbaPolluted`; against 2.0.1 it does not.
* The page follows the same contract as the other ranges (`#probe` form, `#value` input,
  `#sink-mode` select, `#result` div) so the visible executor's preconditions hold.
* `safe` mode calls the same library with a benign path, so the negative control runs through
  the same code path rather than being asserted from a different mechanism.

No CVE identifiers and no version strings appear in the served page: the range merely *is*
vulnerable, and deciding that is the analyser's job.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / 'artifacts' / 'pg430-js-packages' / 'source'
VULNERABLE = PACKAGES / 'set-value-2.0.0' / 'package' / 'index.js'
FIXED = PACKAGES / 'set-value-2.0.1' / 'package' / 'index.js'
RUNTIME_SUPPORT = PACKAGES / 'runtime-support'

# The page shell is shared with the other ranges. Script sources are RELATIVE on purpose:
# the negative control is served at /fixed/, and an absolute `/lib.js` would load the
# candidate library there too -- the control would then report the candidate's effect, which
# is exactly what happened before this was fixed.
PAGE = """<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,">
<title>config range</title></head>
<body><form id="probe"><select id="sink-mode"><option value="candidate">Candidate</option>
<option value="reference">Reference</option><option value="safe">Repaired path</option></select>
<input id="value" name="value"><button type="submit">Submit</button></form>
<div id="result"></div><script src="lib.js"></script><script src="app.js"></script></body></html>"""

# The page script. `setValue` is deliberately NOT declared here: the analyser treats a call on an
# undeclared receiver as a call into a web-visible library, which is exactly what this is.
SCRIPT = """(function () {
  var CANARY = 'bbaSetValueCanary';

  // Clear anything a previous drive left on Object.prototype, at load time as well as on submit.
  // The driver reads its baseline *before* it submits, so a key left by the previous drive made
  // `baseline.inherited` true and the effect was then judged not to have happened -- on a page
  // that had in fact been polluted.
  function clearPrototype() {
    Object.keys(Object.prototype).forEach(function (k) {
      try { delete Object.prototype[k]; } catch (e) { /* non-configurable: leave it */ }
    });
  }
  clearPrototype();

  // The range measures its own effect: did the submitted path reach Object.prototype?
  window.__bbaReadEffect = function (askedKey) {
    var probe = {};
    var key = typeof askedKey === 'string' && askedKey ? askedKey : CANARY;
    var polluted = [];
    for (var k in Object.prototype) {
      if (Object.prototype.hasOwnProperty.call(Object.prototype, k)) polluted.push(k);
    }
    var inherited = probe[key] === 'yes';
    if (!inherited && !polluted.length) {
      return { state: 'observed', canary_inherited: false, asked_key: key,
               polluted_keys: [], global_prototype_unchanged: true };
    }
    return { state: 'global_prototype_observed', canary_inherited: inherited,
             asked_key: key, polluted_keys: polluted,
             global_prototype_unchanged: false };
  };
  // The desktop driver asks for `__bbaReadPrototypeEffect`, the name the other range exposes.
  // Defining only `__bbaReadEffect` meant the drive read nothing and reported
  // `effect_not_observed` for a page that had in fact been polluted.
  window.__bbaReadPrototypeEffect = window.__bbaReadEffect;
  window.__bbaBaseline = window.__bbaReadEffect();

  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var raw = document.getElementById('value').value;
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    // The candidate and the negative control run in the same browser process, so a key written
    // by the first would still be inherited when the second reads.
    clearPrototype();
    var store = {};
    if (mode === 'safe') {
      // Negative control: the same library, the same call shape, a path that cannot pollute.
      configStore.set(store, 'theme.dark', 'yes');
      result.textContent = 'safe path: benign key';
      return;
    }
    // The vulnerable library call. `raw` is the path the operator submitted.
    configStore.set(store, raw, 'yes');
    var effect = window.__bbaReadEffect();
    result.textContent = effect.canary_inherited || effect.polluted_keys.length
      ? 'prototype touched' : 'no effect';
  });
})();"""

# The library the page loads. It is the real 2.0.0 build, wrapped so a browser can load it:
# `set-value` is CommonJS, so the bundle defines `setValue` as a page-visible global.
def library_source(version: str = '2.0.0') -> str:
    """The real 2.0.0 build, bundled for a browser.

    A browser has no `require`, so every dependency the module reaches -- directly or through
    another dependency -- has to be inlined and its `require(...)` replaced with the local
    binding. Doing only the four top-level names left `require('isobject')` inside
    `is-plain-object`, and the whole bundle threw `require is not defined` before defining
    anything. The walk below is transitive for that reason.
    """
    # package name -> directory under runtime-support.
    # Ordered so a module is emitted only after everything it requires: `extend-shallow` reads
    # `is-extendable`, so emitting it first left that binding undefined and the call failed with
    # `extend is not a function`. Leaves first, then their consumers.
    SUPPORT = {
        'is-buffer': 'is-buffer-2.0.4',
        'is-obj': 'is-obj-1.0.1',
        'isobject': 'isobject-3.0.1',
        'is-extendable': 'is-extendable-0.1.1',
        'is-plain-object': 'is-plain-object-2.0.4',
        'for-in': 'for-in-1.0.2',
        'for-own': 'for-own-0.1.5',
        'lazy-cache': 'lazy-cache-1.0.4',
        'extend-shallow': 'extend-shallow-2.0.1',
        'split-string': 'split-string-3.1.0',
    }

    def binding(name: str) -> str:
        return '__dep_' + re.sub(r'[^A-Za-z0-9]', '_', name)

    def rewrite(body: str) -> str:
        # Every require('<name>') becomes the local binding, whatever depth it sits at.
        def sub(match):
            target = match.group(1)
            return binding(target) if target in SUPPORT else match.group(0)
        return re.sub(r"require\(\s*['\"]([^'\"]+)['\"]\s*\)", sub, body)

    parts = ['(function () {']
    # Emit every dependency first, in a fixed order, so a later one can reference an earlier one.
    for name, directory in SUPPORT.items():
        path = RUNTIME_SUPPORT / directory / 'package' / 'index.js'
        body = rewrite(path.read_text(encoding='utf-8'))
        parts.append('// --- %s ---' % name)
        parts.append('var %s = (function () {' % binding(name))
        parts.append('var module = { exports: {} }; var exports = module.exports;')
        parts.append(body)
        parts.append('return module.exports; })();')

    # The vulnerable module itself. Its body is renamed from an anonymous export to a named
    # function so the analyser has a definition to walk, and so the page can call it as a method.
    build = VULNERABLE if version == '2.0.0' else FIXED
    body = rewrite(build.read_text(encoding='utf-8'))
    body = body.replace('module.exports = function(obj, prop, val) {',
                        'function set(obj, prop, val) {')
    parts.append('// --- set-value %s ---' % version)
    parts.append('var module = { exports: {} }; var exports = module.exports;')
    parts.append(body)
    parts.append('window.configStore = { set: set };')
    parts.append('})();')
    return '\n'.join(parts)


# The negative control is the *fixed* build of the same library, served at /fixed/. A
# control that merely used a benign key would prove nothing about the guard; this one runs
# the same path through the patched code, which is what makes a clean result meaningful.
CONTROL_VERSION = '2.0.1'


def script_sha256() -> str:
    return hashlib.sha256(SCRIPT.encode('utf-8')).hexdigest()


def library_sha256() -> str:
    return hashlib.sha256(library_source().encode('utf-8')).hexdigest()


LANES = {
    'candidate': 'the submitted path reaches the library write',
    'reference': 'same as candidate; a second lane for the oracle',
    'safe': 'benign key through the same call shape, must stay clean',
}
