"""Separate "the bytes survived", "the bytes were removed", and "the bytes were encoded".

Why this exists
---------------
The encoder-ladder probe measured a text-node sink on DVWA's four security levels
and got one number per cell: the character length of the rendered value.  A single
number was recorded as either `landed` or `inert`, which collapses three genuinely
different outcomes into two words:

    landed      the payload reached the rendered text verbatim
    stripped    a sanitizer deleted part of it (length shrinks by an exact amount)
    encoded     an encoder escaped it (length grows, by exactly the entity cost)

Those are different facts about the target's filter, and `inert` was being used for
two of them.  `low/attribute_boundary` (18) and `medium/script_tag` (10) are both
"did not execute", but one is untouched bytes and the other is `<script>` deleted
by `str_replace`.

What this module does NOT do
----------------------------
It is a pure arithmetic classifier over lengths; it never touches a target, a
browser, a model, or the frozen 13/14-slot target semantics.  It deliberately does
not mint model tokens: whether a `filter_outcome` axis should enter the tokenizer
is a separate, reviewed decision.  `observation_record()` therefore carries
`model_input_contract="not_connected"` so no caller can mistake this for model
input.

The classification is exact, not heuristic: PHP's default `htmlspecialchars`
encoding is recomputed here and compared byte-count to byte-count.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional

SCHEMA = "bba-pg590-render-outcome-v1"

#: The only four things a length comparison can establish.  `altered_other` is the
#: honest catch-all: the length changed in a way that matches neither deletion nor
#: full entity expansion, so the caller must not guess which one happened.
OUTCOMES = (
    "landed_verbatim",
    "stripped_partially",
    "entity_encoded",
    "absent",
    "altered_other",
    "not_observed",
)

#: Encoders we can predict exactly.  PHP's `htmlspecialchars` default is ENT_QUOTES
#: only from 8.1 onward; below that it is ENT_COMPAT, which leaves a single quote
#: alone.  Both are offered because a length match alone cannot tell them apart when
#: the payload contains no single quote.
#:
#: The measured targets run PHP 7.0.30 (DVWA) and 7.3.6 (Pikachu), so their unflagged
#: `htmlspecialchars` calls are ENT_COMPAT.  `DEFAULT_QUOTE_STYLE` therefore defaults to
#: ENT_COMPAT: an earlier version of this module defaulted to ENT_QUOTES and labelled
#: every DVWA `impossible` cell `php_htmlspecialchars_ent_quotes`.  The lengths were
#: identical because no measured payload carried a quote, so the wrong label was
#: invisible in that table -- it took a quote-bearing payload on a second
#: implementation to expose it.
ENCODERS = ("php_htmlspecialchars_ent_compat", "php_htmlspecialchars_ent_quotes")

DEFAULT_QUOTE_STYLE = "ENT_COMPAT"

# ---------------------------------------------------------------------------------------
# Collection-layer sidecar for the two representation gaps.
#
# `docs/PG590_REPRESENTATION_GAP_HANDOFF_V1.md` §7 proposes two additive fields plus the
# invariants they must satisfy.  This block makes that proposal *executable*: the fields are
# attached where the record is minted, and the checks are pure functions over a mapping.
#
# Scope, deliberately narrow: **no** target slot is added, `TARGET_SLOT_PROVENANCE` is
# untouched, no token is minted, and `model_input_contract` stays `not_connected`.  These
# records are evidence-sidecar only until the code thread rules on §7.6.
# ---------------------------------------------------------------------------------------

#: Which region the measured length describes.  Always the rendered *value*, never the page,
#: so a reader cannot mistake a value-level length for a whole-document one.
FILTER_OUTCOME_SCOPE = "rendered_value_region"

#: `outcome_class -> filter_outcome_ref`.  A projection, not a second fact: `not_observed` is
#: the only class with no reference, because absence is not an outcome value.
FILTER_OUTCOME_REFS = {
    "landed_verbatim": "source_landed_verbatim",
    "entity_encoded": "source_transformed_no_effect",
    "stripped_partially": "source_transformed_partially_removed",
    "absent": "source_removed_entirely",
    "altered_other": "source_altered_unknown",
    "not_observed": None,
}

#: Diagnostic labels (not values).  A sink where every shape agrees carries no shape signal;
#: a (delimiter, filter) combo with one outcome says nothing about the shape.
NOT_OBSERVABLE_ON_THIS_SINK = "not_observable_on_this_sink"
NOT_OBSERVABLE_ACROSS_SHAPES = "not_observable_across_shapes"

#: Closed domain for the attribute delimiter.  No `mixed`, no `maybe`: a sink has one.
ATTRIBUTE_DELIMITERS = ("double", "single", "unquoted", "unknown")

#: Where a delimiter value is allowed to come from.  `payload_inferred` is deliberately absent:
#: reading the delimiter off the payload is the failure mode this field exists to stop.
DELIMITER_EVIDENCE_REFS = ("template_source_review", "dom_parse", "not_observed")

#: Sinks that actually carry an HTML attribute, so a concrete delimiter is *required* there.
HTML_ATTRIBUTE_SINKS = frozenset({
    "dom_anchor_href", "dom_input_value", "dom_form_action", "dom_iframe_src",
})

#: Sinks with no HTML attribute at all: `unknown` is the correct value, not a gap.
NON_ATTRIBUTE_SINKS = frozenset({
    "dom_text_node", "dom_script_string", "dom_event_handler_js",
})

#: Declared cells for X1.  Anything inside this grid that was not measured must render as
#: `not_observed` -- never filled in from a neighbouring cell.
#:
#: `unknown` is **not** a declarable table row.  It is the absence of a delimiter value, so
#: "what happens when the delimiter is unknown" is not a question the table can ask; counting
#: `unknown x filter` cells as "unmeasured" was a category error that inflated the gap by six
#: cells.  It stays a valid *observation* value in :data:`ATTRIBUTE_DELIMITERS`.
DECLARED_DELIMITERS = ("double", "single", "unquoted")
DECLARED_FILTERS = ("none", "ENT_COMPAT", "ENT_QUOTES")
DECLARED_SHAPES = ("dq_breakout", "sq_breakout")

#: What a measured cell can be.  `element_not_created` was added after a measurement
#: (`synth_unquoted_none::dq_breakout`) showed a payload that opens an unclosed quote inside an
#: unquoted value swallows the tag terminator, so the element is never built.  That is neither
#: "the attribute held" nor "the attribute broke", and filing it as either would invert the
#: finding; discrimination therefore counts it as a distinct outcome.
MEASURED_CONSEQUENCES = ("breakout", "inert", "element_not_created")

# ---------------------------------------------------------------------------------------
# Route B (§8.3): the *next consumer* of the same bytes.
#
# Three combinations collapse on the HTML-attribute axis no matter which payload shape is used,
# because the encoder escapes the delimiter's quote and also `<`/`>`.  But the bytes are not the
# only consumer: `&#039;` is inert to the HTML parser and then decoded back to `'` in the DOM
# attribute value, where a JS parser may see it.  So the same (delimiter, filter) pair can have
# two different outcomes depending on *which parser consumes the value*.
#
# This is a sidecar field, not a new sink: `sink_context_ref` and the 13/14 slots are untouched.
# ---------------------------------------------------------------------------------------

#: Delimiter of the **inner JS string**, for sinks where the value is consumed by a JS parser.
#: Distinct from `attribute_delimiter_class`, which describes the surrounding HTML attribute.
JS_STRING_DELIMITERS = ("double", "single", "none", "unknown")

#: Sinks whose value reaches a JS parser at all.
JS_STRING_SINKS = frozenset({"dom_event_handler_js", "dom_script_string"})

CONSUMER_HTML_ATTRIBUTE = "html_attribute_value"
CONSUMER_JS_STRING = "js_string"

#: Which consequences are meaningful for each consumer.  Comparing an outcome across consumers
#: only makes sense if both sides use that consumer's own vocabulary.
CONSEQUENCES_BY_CONSUMER = {
    CONSUMER_HTML_ATTRIBUTE: MEASURED_CONSEQUENCES,
    CONSUMER_JS_STRING: ("parsed", "broken"),
}


def php_htmlspecialchars(text: str, *, quote_style: str = "ENT_QUOTES") -> str:
    """Reproduce PHP's `htmlspecialchars` byte-for-byte for the ASCII cases we use.

    Order matters: `&` must be escaped first, otherwise the ampersands introduced
    by the later replacements would be escaped again and the length would be wrong.
    """
    if quote_style not in {"ENT_QUOTES", "ENT_COMPAT"}:
        raise ValueError(f"unsupported_quote_style:{quote_style}")
    out = text.replace("&", "&amp;")
    out = out.replace("<", "&lt;").replace(">", "&gt;")
    out = out.replace('"', "&quot;")
    if quote_style == "ENT_QUOTES":
        out = out.replace("'", "&#039;")
    return out


def expected_encode_lengths(payload: str,
                            *, quote_style: str = DEFAULT_QUOTE_STYLE) -> dict[str, int]:
    """What the rendered length would be if each known encoder handled it.

    `quote_style` selects which one the measured target actually uses; the other is
    still reported so a caller can see both candidates.
    """
    return {name: len(php_htmlspecialchars(
        payload, quote_style="ENT_COMPAT" if name.endswith("ent_compat") else "ENT_QUOTES"))
        for name in ENCODERS}


def classify(payload: str, rendered_length: Optional[int], *,
             rendered_text: Optional[str] = None,
             quote_style: str = DEFAULT_QUOTE_STYLE) -> dict[str, Any]:
    """Classify one measured cell.

    `payload` is the literal we injected.  `rendered_length` is the measured length
    of the rendered value region; `rendered_text`, when the caller has it, lets us
    confirm the verbatim case by substring instead of by length alone.  `quote_style`
    names the encoder the *target* uses (see `DEFAULT_QUOTE_STYLE`); get it wrong and a
    quote-bearing payload will be labelled with the other encoder.
    """
    if not isinstance(payload, str) or not payload:
        raise ValueError("payload_must_be_non_empty_string")
    if rendered_length is None:
        return _record(payload, None, "not_observed", confidence="none")
    if not isinstance(rendered_length, int) or isinstance(rendered_length, bool):
        raise ValueError("rendered_length_must_be_int_or_none")
    if rendered_length < 0:
        raise ValueError("rendered_length_must_not_be_negative")

    payload_length = len(payload)
    delta = rendered_length - payload_length
    encoded = expected_encode_lengths(payload, quote_style=quote_style)
    # Prefer the encoder the target actually uses; the other remains a candidate only
    # when nothing distinguishes them (a quote-free payload).
    preferred = ([n for n in ENCODERS if n.endswith(quote_style.lower().replace("ent_", ""))]
                 or list(ENCODERS))
    ordered_encoders = preferred + [n for n in ENCODERS if n not in preferred]

    if rendered_length == 0:
        return _record(payload, rendered_length, "absent",
                       confidence="measured", delta=delta, encoded=encoded)

    if delta == 0:
        if rendered_text is None:
            # Same length, bytes unverified: say so instead of pretending.
            return _record(payload, rendered_length, "landed_verbatim",
                           confidence="length_only", delta=delta, encoded=encoded,
                           note="verbatim_not_confirmed_by_substring")
        if payload in rendered_text:
            return _record(payload, rendered_length, "landed_verbatim",
                           confidence="substring_confirmed", delta=delta,
                           encoded=encoded)
        return _record(payload, rendered_length, "altered_other",
                       confidence="substring_confirmed", delta=delta, encoded=encoded,
                       note="same_length_but_payload_absent")

    if delta < 0:
        return _record(payload, rendered_length, "stripped_partially",
                       confidence="measured", delta=delta, encoded=encoded,
                       remaining_length=rendered_length,
                       removed_char_count=-delta)

    for name in ordered_encoders:
        length = encoded[name]
        if rendered_length != length:
            continue
        if rendered_text is not None and php_htmlspecialchars(
                payload, quote_style="ENT_COMPAT" if name.endswith("ent_compat")
                else "ENT_QUOTES") not in rendered_text:
            continue
        return _record(payload, rendered_length, "entity_encoded",
                       confidence="length_exact" if rendered_text is None
                       else "substring_confirmed",
                       delta=delta, encoded=encoded, encoder=name,
                       quote_style=quote_style)

    return _record(payload, rendered_length, "altered_other",
                   confidence="measured", delta=delta, encoded=encoded,
                   note="delta_matches_neither_deletion_nor_full_encoders")


def _record(payload: str, rendered_length: Optional[int], outcome: str, *,
            confidence: str, delta: Optional[int] = None,
            encoded: Optional[Mapping[str, int]] = None,
            **extra: Any) -> dict[str, Any]:
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown_outcome:{outcome}")
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "outcome_class": outcome,
        "confidence": confidence,
        "payload_length": len(payload),
        "rendered_length": rendered_length,
        "length_delta": delta,
        "expected_encoded_lengths": dict(encoded or {}),
        # Explicitly not model input: minting an axis token is a separate decision.
        "model_input_contract": "not_connected",
        "finding_authority": False,
        "execution_authority": False,
        # Sidecar projection (§7.1).  Derived from `outcome_class` on purpose: it is a
        # *view* of the same fact, so the two can never disagree unless something tampers.
        "filter_outcome_ref": FILTER_OUTCOME_REFS[outcome],
        "filter_outcome_scope": FILTER_OUTCOME_SCOPE,
    }
    record.update(extra)
    return record


def classify_pair(*, inert_payload: str, inert_rendered_length: int,
                  probe_payload: str, probe_rendered_length: Optional[int],
                  probe_rendered_text: Optional[str] = None) -> dict[str, Any]:
    """Compare a probe against an inert baseline measured on the same sink.

    The baseline matters because a sink may add a constant prefix/suffix that would
    otherwise look like a payload delta.  Here both arms carry a payload of known
    length, so the constant cancels out and the only thing left is what happened to
    the probe specifically.
    """
    baseline = classify(inert_payload, inert_rendered_length, rendered_text=None)
    baseline_constant = inert_rendered_length - len(inert_payload)

    # A negative constant means the inert baseline did not survive either, so no
    # sink constant can be derived from it.  Saying `not_observed` is correct here;
    # subtracting a negative "constant" would manufacture a false verdict.
    if baseline_constant < 0:
        return {
            "schema": SCHEMA + ".pair",
            "baseline": baseline,
            "probe": None,
            "sink_constant": baseline_constant,
            "baseline_reliable": False,
            "pair_outcome_class": "not_observed",
            "note": "baseline_was_itself_filtered_so_no_constant_can_be_derived",
            "model_input_contract": "not_connected",
            "finding_authority": False,
            "execution_authority": False,
        }

    # Remove the sink's constant before comparing, otherwise a prefix of length N
    # would read as N extra payload characters.
    adjusted = (None if probe_rendered_length is None
                else probe_rendered_length - baseline_constant)
    probe = classify(probe_payload, adjusted, rendered_text=probe_rendered_text)
    probe["rendered_length_raw"] = probe_rendered_length
    probe["sink_constant_removed"] = baseline_constant
    return {
        "schema": SCHEMA + ".pair",
        "baseline": baseline,
        "probe": probe,
        "sink_constant": baseline_constant,
        "baseline_reliable": True,
        "pair_outcome_class": probe["outcome_class"],
        # If the sink adds a constant, the probe's expected verbatim length is
        # payload + constant.  This is the raw length a verbatim render would show.
        "probe_expected_verbatim_length": len(probe_payload) + baseline_constant,
        "filter_observed": probe["outcome_class"] in {
            "stripped_partially", "entity_encoded"},
        "model_input_contract": "not_connected",
        "finding_authority": False,
        "execution_authority": False,
    }


# ---------------------------------------------------------------------------------------
# Pure validators (§7.1 F1–F7, §7.2 D1–D5, §7.3 X1–X3).
#
# Every one of these returns a *list of violation codes* rather than raising, so a backfill
# over frozen evidence can count violations per cell instead of dying on the first bad one.
# An empty list means "no violation"; it never means "safe" or "confirmed".
# ---------------------------------------------------------------------------------------

_REQUIRED_RENDER_FIELDS = (
    "schema", "outcome_class", "confidence", "payload_length", "rendered_length",
    "length_delta", "expected_encoded_lengths", "model_input_contract",
    "finding_authority", "execution_authority",
    "filter_outcome_ref", "filter_outcome_scope",
)

#: Fields that would turn an observation into a verdict.  D5 keeps them out of the record.
_VERDICT_FIELDS = ("verdict", "is_vulnerable", "exploitable", "finding", "severity")


def filter_outcome_ref(outcome_class: str) -> Optional[str]:
    """The bounded reference for an outcome class; `None` for `not_observed`."""
    if outcome_class not in FILTER_OUTCOME_REFS:
        raise ValueError(f"unknown_outcome_class:{outcome_class}")
    return FILTER_OUTCOME_REFS[outcome_class]


def check_render_outcome(record: Mapping) -> list[str]:
    """F1–F6 for one render-outcome record.  F7 is a per-sink group rule; see
    :func:`sink_is_constant`."""
    if not isinstance(record, Mapping):
        return ["F0_not_a_mapping"]

    codes: list[str] = []
    missing = [key for key in _REQUIRED_RENDER_FIELDS if key not in record]
    if missing:
        codes.append("F0_missing_fields:" + ",".join(sorted(missing)))

    outcome = record.get("outcome_class")
    if outcome not in FILTER_OUTCOME_REFS:
        # Everything below is defined in terms of the class, so stop here.
        return codes + [f"F1_unknown_outcome_class:{outcome}"]

    # F2: the sidecar is a projection, so it must agree with the class row for row.
    expected = FILTER_OUTCOME_REFS[outcome]
    if record.get("filter_outcome_ref") != expected:
        codes.append(
            f"F2_projection_mismatch:{record.get('filter_outcome_ref')}!={expected}")
    if record.get("filter_outcome_scope") != FILTER_OUTCOME_SCOPE:
        codes.append(f"F2_scope_mismatch:{record.get('filter_outcome_scope')}")

    # F3: conditional fields, enforced in both directions.
    has_removed = "removed_char_count" in record
    if has_removed != (outcome == "stripped_partially"):
        codes.append(f"F3_removed_char_count_presence:{has_removed}")
    if has_removed:
        delta = record.get("length_delta")
        if not isinstance(delta, int) or record["removed_char_count"] != -delta:
            codes.append(
                f"F3_removed_char_count_mismatch:{record.get('removed_char_count')}")
    has_encoder = "encoder" in record
    if has_encoder != (outcome == "entity_encoded"):
        codes.append(f"F3_encoder_presence:{has_encoder}")
    if "quote_style" in record and outcome != "entity_encoded":
        codes.append("F3_quote_style_on_non_encoded")

    # F4: the arithmetic has to close; `confidence=none` is exactly "no measurement".
    confidence = record.get("confidence")
    if (confidence == "none") != (record.get("rendered_length") is None):
        codes.append(f"F4_confidence_vs_rendered_length:{confidence}")
    if record.get("rendered_length") is not None:
        delta = record.get("length_delta")
        expected_delta = record["rendered_length"] - record.get("payload_length", 0)
        if delta != expected_delta:
            codes.append(f"F4_delta_mismatch:{delta}!={expected_delta}")

    # F5: an observation never carries authority and is never model input.
    if record.get("finding_authority") is not False:
        codes.append("F5_finding_authority")
    if record.get("execution_authority") is not False:
        codes.append("F5_execution_authority")
    if record.get("model_input_contract") != "not_connected":
        codes.append(f"F5_model_input_contract:{record.get('model_input_contract')}")

    # F6: an equal length with no substring check stays `length_only` and says so.
    expected_note = "verbatim_not_confirmed_by_substring"
    if confidence == "length_only":
        if record.get("note") != expected_note:
            codes.append(f"F6_length_only_note:{record.get('note')}")
        if outcome != "landed_verbatim":
            codes.append(f"F6_length_only_outcome:{outcome}")
    elif record.get("note") == expected_note:
        codes.append(f"F6_upgraded_beyond_length_only:{confidence}")

    return codes


def sink_is_constant(outcome_classes) -> bool:
    """F7: one class for every shape on a sink means the sink, not the shape, decided.

    A single value (including a single `not_observed`) carries no shape signal, so it must be
    reported as ``not_observable_on_this_sink`` rather than counted as evidence.
    """
    distinct = {value for value in outcome_classes}
    return len(distinct) <= 1


def check_attribute_delimiter(record: Mapping) -> list[str]:
    """D1–D3 and D5 for one sink-service record.  D4 is per-sink; see the table builder."""
    if not isinstance(record, Mapping):
        return ["D0_not_a_mapping"]

    codes: list[str] = []
    sink = record.get("sink_context_ref")
    value = record.get("attribute_delimiter_class")
    evidence = record.get("attribute_delimiter_evidence_ref")

    # D1: closed domain.
    if value not in ATTRIBUTE_DELIMITERS:
        codes.append(f"D1_delimiter_not_in_domain:{value}")
    if evidence not in DELIMITER_EVIDENCE_REFS:
        codes.append(f"D2_evidence_ref_not_in_domain:{evidence}")

    if sink not in HTML_ATTRIBUTE_SINKS and sink not in NON_ATTRIBUTE_SINKS:
        codes.append(f"D2_unknown_sink_context_ref:{sink}")

    # D2: value and evidence are coupled in both directions.
    if value == "unknown" and evidence != "not_observed":
        codes.append(f"D2_unknown_with_evidence:{evidence}")
    if value not in (None, "unknown") and evidence == "not_observed":
        codes.append(f"D2_value_without_evidence:{value}")

    # D2: an attribute sink with a recorded template line must not stay `unknown`; the value
    # is derivable, so `unknown` there is a failure to derive rather than an honest absence.
    if (sink in HTML_ATTRIBUTE_SINKS and value == "unknown"
            and record.get("attribute_delimiter_source_present") is True):
        codes.append("D2_attribute_sink_unknown_despite_source")

    # D2: a text node or a script string has no HTML attribute delimiter at all.
    if sink in NON_ATTRIBUTE_SINKS and value != "unknown":
        codes.append(f"D2_non_attribute_sink_must_be_unknown:{value}")

    # D5: never a verdict.  The delimiter is a table input, not a judgement.
    for forbidden in _VERDICT_FIELDS:
        if forbidden in record:
            codes.append(f"D5_verdict_field_present:{forbidden}")

    return codes


_ATTR_RE = re.compile(r"([A-Za-z_:][-\w:.]*)\s*=\s*([\"'])(.*?)\2", re.S)
_UNQUOTED_ATTR_RE = re.compile(r"([A-Za-z_:][-\w:.]*)\s*=\s*(?:\{\{|<\?php|<\?=)")
_PLACEHOLDERS = ("{v}", "{{", "<?php", "<?=")


def attribute_delimiter_from_template(line, sink_context_ref):
    """Derive the delimiter from a recorded template/HTML line.  **Never** from the payload.

    Returns ``(value, basis)``.  The basis doubles as the evidence pointer: when it is
    ``no_html_attribute_at_this_sink`` the correct value is ``unknown``, and when it names an
    attribute, D2 requires the value to be concrete.

    A quoted form is tried first, then an unquoted one.  Without the second pass the
    ``unquoted`` member of :data:`ATTRIBUTE_DELIMITERS` would be unreachable -- an enum value
    that no derivation can produce is a hole, not a domain.
    """
    if sink_context_ref not in HTML_ATTRIBUTE_SINKS:
        return "unknown", "no_html_attribute_at_this_sink"
    if not isinstance(line, str):
        return "unknown", "no_recorded_template_line"
    for match in _ATTR_RE.finditer(line):
        if any(marker in match.group(3) for marker in _PLACEHOLDERS):
            return ("single" if match.group(2) == "'" else "double"), match.group(1)
    unquoted = _UNQUOTED_ATTR_RE.search(line)
    if unquoted:
        return "unquoted", unquoted.group(1)
    return "unknown", "no_attribute_carrying_the_payload"


def shape_consequence_table(rows, shapes=DECLARED_SHAPES) -> dict:
    """Build the §7.3 table from observed rows and apply X1–X3 plus the D4 group rule.

    Each row is a mapping with ``sink_context_ref``, ``attribute_delimiter_class``,
    ``filter``, ``shape_ref`` and ``consequence`` (``breakout`` / ``inert`` /
    ``element_not_created``).  An optional ``sink_instance_ref`` identifies one template
    location; see the D4 note below.  ``shapes`` is the declared shape axis: the default is the
    two boundary shapes, and Route A (§8.2) passes a wider axis that includes benign shapes.

    The return value separates three things a reader must not conflate:

    * ``cells`` — what was measured;
    * ``unmeasured`` — every declared cell that was *not* measured, forced to
      ``not_observed`` (X1);
    * ``discriminating`` / ``not_discriminating`` — whether the combo separates shapes at
      all (X2/X3).

    **``not_discriminating`` means "no difference among the shapes that were measured", not
    "no shape can differ".**  Two probes agreeing is weaker evidence than four, which is why
    X2's label is ``not_observable_across_shapes`` rather than "safe".  A combo with fewer than
    two measured shapes is classified neither way.

    **D4 is scoped to a sink instance, not to a sink class.**  ``sink_context_ref`` is a class
    (``dom_anchor_href``), and two applications may legitimately quote the same class
    differently -- merging them and demanding one delimiter reports a violation for correct
    data.  So grouping uses ``sink_instance_ref`` when a row carries one, and falls back to
    ``sink_context_ref`` otherwise.
    """
    measured: dict[tuple[str, str], dict[str, str]] = {}
    delimiters_by_instance: dict[str, set[str]] = {}

    for row in rows:
        sink = row.get("sink_instance_ref") or row.get("sink_context_ref")
        delimiter = row.get("attribute_delimiter_class")
        filter_name = row.get("filter")
        shape = row.get("shape_ref")
        consequence = row.get("consequence")
        if shape is None or consequence not in MEASURED_CONSEQUENCES:
            continue
        measured.setdefault((delimiter, filter_name), {})[shape] = consequence
        if isinstance(sink, str):
            delimiters_by_instance.setdefault(sink, set()).add(delimiter)

    codes: list[str] = []
    # D4: within one sink instance the delimiter is fixed, so two of them is a collection bug.
    for sink, values in delimiters_by_instance.items():
        if len(values) > 1:
            codes.append(f"D4_one_sink_two_delimiters:{sink}:{sorted(values)}")

    unmeasured = []
    for delimiter in DECLARED_DELIMITERS:
        for filter_name in DECLARED_FILTERS:
            seen = measured.get((delimiter, filter_name), {})
            for shape in shapes:
                if shape not in seen:
                    unmeasured.append({
                        "attribute_delimiter_class": delimiter, "filter": filter_name,
                        "shape_ref": shape, "consequence": "not_observed",
                        "basis": "unmeasured"})

    discriminating, not_discriminating = [], []
    for (delimiter, filter_name), seen in measured.items():
        measured_shapes = [shape for shape in shapes if shape in seen]
        if len(measured_shapes) < 2:
            # One shape (or none) cannot say anything about shape sensitivity.
            continue
        outcomes = {seen[shape] for shape in measured_shapes}
        if len(outcomes) > 1:
            discriminating.append((delimiter, filter_name))
        else:
            not_discriminating.append((delimiter, filter_name))

    return {
        "cells": {f"{delimiter}|{filter_name}": dict(seen)
                  for (delimiter, filter_name), seen in measured.items()},
        "unmeasured": unmeasured,
        "discriminating": sorted(discriminating),
        "not_discriminating": sorted(not_discriminating),
        "violations": codes,
        "not_observable_on_this_sink": sorted(
            sink for sink, values in delimiters_by_instance.items() if len(values) == 1),
    }


def check_js_string_delimiter(record: Mapping) -> list[str]:
    """J1–J5 for the Route B sidecar field.  Pure; returns violation codes.

    ``record`` carries ``sink_context_ref``, ``js_string_delimiter_class``,
    ``js_string_delimiter_evidence_ref`` and optionally
    ``js_string_delimiter_source_present``.
    """
    if not isinstance(record, Mapping):
        return ["J0_not_a_mapping"]

    codes: list[str] = []
    sink = record.get("sink_context_ref")
    value = record.get("js_string_delimiter_class")
    evidence = record.get("js_string_delimiter_evidence_ref")

    # J1: closed domain.
    if value not in JS_STRING_DELIMITERS:
        codes.append(f"J1_delimiter_not_in_domain:{value}")
    # J2: evidence coupling, both directions.
    if evidence not in DELIMITER_EVIDENCE_REFS:
        codes.append(f"J2_evidence_ref_not_in_domain:{evidence}")
    if value == "unknown" and evidence != "not_observed":
        codes.append(f"J2_unknown_with_evidence:{evidence}")
    if value not in (None, "unknown") and evidence == "not_observed":
        codes.append(f"J2_value_without_evidence:{value}")

    # J3: only a JS-parsed sink has an inner JS string.  Recording one elsewhere is a guess.
    if sink in JS_STRING_SINKS:
        if value is None:
            codes.append("J3_missing_on_js_string_sink")
        elif (value == "unknown"
              and record.get("js_string_delimiter_source_present") is True):
            codes.append("J3_unknown_despite_source")
    elif sink is not None and value not in (None,):
        codes.append(f"J3_not_applicable_on_sink:{sink}")

    # J4: a JS string delimiter may never be inferred from the payload.
    if record.get("js_string_delimiter_evidence_ref") == "payload_inferred":
        codes.append("J4_evidence_from_payload")

    # J5: never a verdict.
    for forbidden in _VERDICT_FIELDS:
        if forbidden in record:
            codes.append(f"J5_verdict_field_present:{forbidden}")

    return codes


def cross_consumer_outcomes(rows) -> dict:
    """Compare the two consumers of the same bytes: HTML attribute value vs inner JS string.

    Each row carries ``attribute_delimiter_class``, ``filter``, ``shape_ref``,
    ``consumer_ref`` and ``consequence``.  The question Route B answers is narrow:

        does a combination that is single-outcome on the HTML-attribute axis carry a
        *different* outcome on the JS-string axis?

    ``disagreeing_combos`` lists the ``(delimiter, filter)`` pairs where at least one shape
    changes outcome between the two consumers.  Those pairs stop being "no signal about the
    payload" and become "signal lives in the consumer, not the delimiter" -- which is a
    different statement and is reported as such.
    """
    if not isinstance(rows, (list, tuple)):
        return {"by_cell": {}, "disagreeing_combos": [], "violations": ["R0_not_a_sequence"]}

    codes: list[str] = []
    by_cell: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            codes.append("R0_row_not_a_mapping")
            continue
        consumer = row.get("consumer_ref")
        allowed = CONSEQUENCES_BY_CONSUMER.get(consumer)
        if allowed is None:
            codes.append(f"R1_unknown_consumer_ref:{consumer}")
            continue
        consequence = row.get("consequence")
        if consequence not in allowed:
            codes.append(f"R2_consequence_not_in_consumer_domain:{consumer}:{consequence}")
            continue
        shape = row.get("shape_ref")
        if shape is None:
            codes.append("R3_missing_shape_ref")
            continue
        key = (row.get("attribute_delimiter_class"), row.get("filter"), shape)
        by_cell.setdefault(key, {})[consumer] = consequence

    disagreeing: set[tuple[str, str]] = set()
    for (delimiter, filter_name, _shape), seen in by_cell.items():
        if len(seen) < 2:
            continue
        outcomes = set(seen.values())
        if len(outcomes) > 1:
            disagreeing.add((delimiter, filter_name))

    return {
        "by_cell": {f"{d}|{f}|{s}": dict(seen) for (d, f, s), seen in by_cell.items()},
        "disagreeing_combos": sorted(disagreeing),
        "violations": codes,
    }


#: Schema id for a persisted sink observation (both delimiter sidecars, no verdict).
SINK_OBSERVATION_SCHEMA = "bba-pg590-sink-observation-v1"


def sink_observation_record(*, sink_context_ref, template_line=None,
                            js_string_delimiter_class=None):
    """The canonical collection-layer record for one sink observation.

    This is the *emitter*: until now the two delimiter fields existed only as constants plus
    validators, so nothing ever produced a record.  Everything here is derived (never asserted)
    and the caller is expected to run :func:`check_sink_observation` before persisting.

    ``attribute_delimiter_class`` comes from ``template_line`` -- the recorded template or HTML
    snippet, never the payload (invariant D3).  ``js_string_delimiter_class`` is only meaningful
    for a sink whose value reaches a JS parser; it is accepted as an explicit declaration because
    the inner quoting is a property of the same template, and it is omitted (not ``unknown``) for
    a sink that has no inner string, so "not applicable" and "unknown" stay distinct.
    """
    record = {
        "schema": SINK_OBSERVATION_SCHEMA,
        "sink_context_ref": sink_context_ref,
        "finding_authority": False,
        "execution_authority": False,
    }
    delimiter, basis = attribute_delimiter_from_template(template_line, sink_context_ref)
    record["attribute_delimiter_class"] = delimiter
    # `basis == "no_html_attribute_at_this_sink"` is the honest "unknown": there is no attribute
    # delimiter to observe, so the evidence pointer must say `not_observed`.
    record["attribute_delimiter_evidence_ref"] = (
        "not_observed" if delimiter == "unknown" else "template_source_review")
    record["attribute_delimiter_source_present"] = (
        delimiter != "unknown" and basis not in (
            "no_recorded_template_line", "no_attribute_carrying_the_payload"))
    if js_string_delimiter_class is not None:
        record["js_string_delimiter_class"] = js_string_delimiter_class
        record["js_string_delimiter_evidence_ref"] = (
            "not_observed" if js_string_delimiter_class == "unknown" else "template_source_review")
    return record


def check_sink_observation(record: Mapping) -> list[str]:
    """Compose the D/J checks for one sink observation.  Empty list means "no violation"."""
    codes = list(check_attribute_delimiter(record))
    if isinstance(record, Mapping) and "js_string_delimiter_class" in record:
        codes.extend(check_js_string_delimiter(record))
    return codes
