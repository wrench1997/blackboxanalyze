"""A local CVE range built from a real vulnerable library, exposed for black-box probing.

The library is real and pinned: `lodash 4.17.15`, whose `_.zipObjectDeep` honours a `__proto__`
path segment (CVE-2020-8203, fixed in 4.17.19).  Nothing here looks up CVE identifiers or
fingerprints a version at analysis time -- the range merely *is* vulnerable, and deciding that is
the analyser's job.

Facts established by measurement (AGENTS r127-r132):

* `_.merge` no longer pollutes (hardened since 4.17.12); `_.zipObjectDeep(['__proto__.x'], ['v'])`
  does, and a form-controlled path reproduces it exactly.
* The page follows the same contract as the existing prototype fixture (`#probe` form,
  `#value` input, `#sink-mode` select, `#result` div) so the visible executor's preconditions can
  be satisfied without inventing a new page dialect.
* The three sink modes map onto the oracle's lane semantics: `candidate` and `reference` reach the
  vulnerable call, `safe` does not -- a built-in negative control that must stay clean.
"""
from __future__ import annotations

SCRIPT = """(function () {
  var CANARY = '__bbaCanaryV1';

  // The range measures its own effect.  No CVE id, no version string: the classification is
  // "did the canary arrive through the prototype chain", which is what pollution means.
  // Which keys the page itself has polluted, so a caller can ask about the key it actually
  // wrote instead of only the canary. The range used to answer solely for CANARY, while the
  // vulnerable call writes whatever path the probe submits -- so a genuinely polluted page
  // reported canary_inherited:false and the driver called it effect_not_observed.
  window.__bbaPollutedKeys = function () {
    var keys = [];
    for (var k in Object.prototype) {
      if (Object.prototype.hasOwnProperty.call(Object.prototype, k)) keys.push(k);
    }
    return keys;
  };

  window.__bbaReadPrototypeEffect = function (askedKey) {
    var probe = {};
    var polluted = window.__bbaPollutedKeys();
    var key = typeof askedKey === 'string' && askedKey ? askedKey : CANARY;
    var inherited = probe[key] === 'yes';
    if (!inherited && !polluted.length) {
      // Clean page.  The visible executor requires a *negative-shaped* baseline: state
      // 'observed', no inheritance, and an untouched global prototype.  Reporting
      // 'not_observed' here would fail its precondition gate before the probe ever runs.
      return { state: 'observed', object_prototype_changed: false, canary_inherited: false,
               canary_own_property: false, global_prototype_unchanged: true,
               asked_key: key, polluted_keys: [] };
    }
    return { state: 'global_prototype_observed', object_prototype_changed: false,
             canary_inherited: inherited,
             canary_own_property: Object.prototype.hasOwnProperty.call(probe, key),
             global_prototype_unchanged: false,
             asked_key: key, polluted_keys: polluted };
  };
  window.__bbaPrototypeBaseline = window.__bbaReadPrototypeEffect();

  var target = {};
  var targetBaseline = Object.getPrototypeOf(target);

  document.getElementById('probe').addEventListener('submit', function (event) {
    event.preventDefault();
    var raw = document.getElementById('value').value;
    // The parameter is a path.  An envelope may carry it explicitly ({"__bba_path": "..."}),
    // otherwise the raw string is used as-is.
    var value = raw;
    try {
      var parsed = JSON.parse(raw);
      if (parsed && typeof parsed.__bba_path === 'string') value = parsed.__bba_path;
    } catch (error) { /* not an envelope: treat the input as the path itself */ }
    var mode = document.getElementById('sink-mode').value;
    var result = document.getElementById('result');
    if (mode === 'safe') {
      // Negative control: same page, same input, but the vulnerable call never happens.
      result.textContent = 'safe path: no sink call';
      return;
    }
    try {
      // The vulnerable library API.  `value` is whatever the probe sent as the path.
      _.zipObjectDeep([value], ['yes']);
    } catch (error) {
      result.textContent = 'error';
      return;
    }
    var changed = Object.getPrototypeOf(target) !== targetBaseline;
    result.textContent = changed ? 'object prototype changed' : 'global prototype touched';
  });
})();"""

PAGE = """<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,">
<title>cve range</title></head>
<body><form id="probe"><select id="sink-mode"><option value="candidate">Candidate</option>
<option value="reference">Reference</option><option value="safe">Repaired path</option></select>
<input id="value" name="value"><button type="submit">Submit</button></form>
<div id="result"></div><script src="/lodash.js"></script><script src="/app.js"></script></body></html>"""

# Serves the page, the pinned library, and the app script from a single loopback listener.
# `BBA_LODASH_PATH` points at the vendored copy so the range never downloads anything at runtime.
TARGET = """const http=require('http'),fs=require('fs');
const page=Buffer.from(process.env.BBA_RANGE_PAGE,'base64').toString();
const script=Buffer.from(process.env.BBA_RANGE_SCRIPT,'base64').toString();
const lodash=fs.readFileSync(process.env.BBA_LODASH_PATH);
const server=http.createServer((q,r)=>{
  if(q.method!=='GET'){r.writeHead(405);r.end();return;}
  if(q.url==='/health'){r.writeHead(200);r.end('ready');return;}
  if(q.url==='/'){r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});r.end(page);return;}
  if(q.url==='/app.js'){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(script);return;}
  if(q.url==='/lodash.js'){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(lodash);return;}
  r.writeHead(404);r.end('not found');
});server.listen(Number(process.env.BBA_RANGE_PORT||19791),'127.0.0.1');"""

# policy.cjs authorises only 18761/18762/19791/19793 on loopback, so the range must listen on one of
# them; 19791 is used by the other local fixtures and is chosen here when it is free.
DEFAULT_PORT = 19791

VENDORED_LODASH = 'artifacts/pg430-js-packages/source/lodash-4.17.15/package/lodash.js'

# Payloads a black-box probe types into `#value`, paired with the sink mode that should reach the
# vulnerable call.  `negative` is the control: same input, `safe` mode, must stay clean.
LANES = {
    'candidate': {'mode': 'candidate', 'path': '__proto__.__bbaCanaryV1', 'expect': 'polluted'},
    'reference': {'mode': 'reference', 'path': 'constructor.prototype.__bbaCanaryV1',
                  'expect': 'polluted'},
    'negative': {'mode': 'safe', 'path': '__proto__.__bbaCanaryV1', 'expect': 'clean'},
}
