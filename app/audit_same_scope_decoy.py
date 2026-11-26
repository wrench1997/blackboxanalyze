"""A same-scope markup decoy pair, used to give the sanitiser dimension real data.

Why this pair exists (measured 2026-11-03):

* `app/browser_source_flow.py` now emits `sanitization='absent_in_value_expression'` when a
  `dom_markup_write` sink has no matching sanitiser on its value expression.  That value was
  never produced by a real run, because every existing fixture routes its input through a
  function called from an event listener:

      function render(value){ result.innerHTML = value; }
      form.addEventListener('submit', e => { render(input.value); });

  The analyser stays inside one scope for reaching definitions and only crosses a boundary
  through a CPG-resolved call parameter; that closure call yields `no_local_path_observed`
  (0 paths), so no `sanitization` value is emitted at all.

* The same shape is what a decoy needs: identical page, identical input, but the guarded variant
  assigns `textContent` instead of `innerHTML`, so the markup sink never exists.  A system that
  reports a markup finding there is producing a false positive.

These two scripts keep source and sink **in one expression**, so both properties can be observed:

===================  ==================  =============================
script               sink                expected `sanitization`
===================  ==================  =============================
`SCRIPT_UNGUARDED`   `dom_markup_write`  `absent_in_value_expression`
`SCRIPT_GUARDED`     none (textContent)  no markup path
===================  ==================  =============================

This module is additive on purpose: it does not modify `SCRIPT_UNGUARDED`/`SCRIPT_GUARDED` in
`app/audit_local_fixture.py` or any sibling fixture module, because those constants feed frozen
datasets and are pinned by tests.
"""
from __future__ import annotations

_DECOY_PAGE = ('<!doctype html><html><head><meta charset="utf-8">'
               '<link rel="icon" href="data:,"></head><body>'
               '<form id="probe"><input id="value" name="value">'
               '<button type="submit">Submit</button></form>'
               '<div id="result"></div><script src="/app.js"></script></body></html>')

# One expression carries the value from the DOM input to the markup sink: no closure, no local
# variable, so the reaching-definition walk stays inside a single scope.
SCRIPT_UNGUARDED = ("document.getElementById('result').innerHTML = "
                    "document.getElementById('value').value;")

# The decoy: same page, same input, same shape -- but `textContent` is not a markup sink, so the
# analyser must produce no `dom_markup_write` path at all.
SCRIPT_GUARDED = ("document.getElementById('result').textContent = "
                  "document.getElementById('value').value;")

PAGE = _DECOY_PAGE

DECOY_PAIR = {
    'unguarded': SCRIPT_UNGUARDED,
    'guarded': SCRIPT_GUARDED,
}


def script(guarded: bool) -> str:
    """Return the decoy script for the requested lane."""
    return SCRIPT_GUARDED if guarded else SCRIPT_UNGUARDED
