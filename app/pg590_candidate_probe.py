"""PG-590 1b: the candidate-probe hypothesis block and shape-aware Rule-IR target.

Why this module exists
----------------------
1a made the collector emit all 13 Rule-IR slots, but on a single-shape lane
`payload_shape_ref` and `syntax_category_ref` only ever had one value, so the
model could not learn to *choose* a shape.  1b fixes that by evaluating several
abstract shapes at the same parameter position.

The blocker for 1b is not the collector, it is label consistency: the independent
audit rejects a cohort where two rows share a byte-identical model input but
carry different targets.  Two shapes on the same page therefore need distinct
model inputs.  The shape is a *hypothesis the model is asked about*, not an
observation of the page, so it must not be smuggled into the page-observation
axes (that would conflate evidence with hypothesis and would also perturb the
10-axis field inventory).  Instead:

* ``input_sha256`` stays exactly what ``encode_successor`` produced: the page
  observation identity.  Its meaning does not change.
* ``candidate_probe`` is a separate, bounded hypothesis block holding only
  allow-listed abstract refs.
* ``train_input_sha256`` is the identity of the *training example*
  (page observation + hypothesis).  The audit's conflict check uses this one, so
  "same page, two shapes, two targets" is legal while "same page, same shape,
  two targets" is still a contradiction.

Nothing here touches the network, a container, a checkpoint or the production
desktop path; it is a pure contract module.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

CANDIDATE_PROBE_SCHEMA = "bba-pg590-candidate-probe-v1"
# v2 adds one dimension: *which DOM location* the shape is aimed at.  Without it
# the same shape on two sinks produces byte-identical targets, so an auditor could
# not tell "conditioned on the sink" from coincidence, and the model could not be
# asked the question the design actually cares about.
CANDIDATE_PROBE_SCHEMA_V2 = "bba-pg590-candidate-probe-v2"

# The 13 Rule-IR slots, in emission order.  Kept here so the collector, the
# auditor and the tests share one definition.
TARGET_SLOT_ORDER = (
    "question",
    "ask_reason",
    "next_action",
    "repair_action",
    "transport_ref",
    "field_role_ref",
    "encoding_ref",
    "syntax_category_ref",
    "probe_variant_ref",
    "safe_to_send",
    "payload_shape_ref",
    "oracle_ref",
    "negative_control_presence_ref",
)

# v2 appends one slot.  Append-only: every v1 index keeps its position, so a v1
# row still renders exactly the tokens it rendered before.
TARGET_SLOT_ORDER_WITH_SINK = TARGET_SLOT_ORDER + ("sink_context_ref",)

#: Proposal variant: the representation block as opt-in slots, appended after the sink
#: so no existing index moves.  A probe carries **all** of these or none of them.
TARGET_SLOT_ORDER_WITH_REPRESENTATION = TARGET_SLOT_ORDER_WITH_SINK + (
    "filter_outcome_ref", "attribute_delimiter_class", "js_string_delimiter_class",
)

_REPRESENTATION_FIELDS = ("filter_outcome_ref", "attribute_delimiter_class", "js_string_delimiter_class",)

# Where each slot's value comes from.  `lane_constant` and `evaluator_contract`
# values are facts of the lane, not model decisions; recording that stops a later
# reader from claiming the model "chose" a transport or an oracle.
TARGET_SLOT_PROVENANCE = {
    "question": "oracle_outcome",
    "ask_reason": "oracle_outcome",
    "next_action": "oracle_outcome",
    "repair_action": "lane_constant",
    "transport_ref": "lane_constant",
    "field_role_ref": "lane_constant",
    "encoding_ref": "lane_constant",
    "syntax_category_ref": "candidate_shape",
    "probe_variant_ref": "oracle_outcome",
    "safe_to_send": "oracle_outcome",
    "payload_shape_ref": "candidate_shape",
    "oracle_ref": "evaluator_contract",
    "negative_control_presence_ref": "evaluator_contract",
    # The sink is part of the hypothesis the model is asked about, so it is a
    # `candidate_shape` value: it changes with the question, not with the lane.
    "sink_context_ref": "candidate_shape",
    # Proposal variant: template facts, described in the same comment style as the
    # existing lane constants.
    "filter_outcome_ref": "oracle_outcome",
    "attribute_delimiter_class": "lane_constant",
    "js_string_delimiter_class": "lane_constant",
}

# DOM locations a shape can be aimed at.  Declared up front and finite, because the
# model must pick a class rather than free text; **declared is not observed** --
# only `OBSERVED_SINK_REFS` have runtime evidence behind their capability grade.
SINK_CAPABILITY: dict[str, str] = {
    # A real navigation position: a `javascript:` URL here executes.
    "dom_anchor_href": "executable_url",
    # An attribute that never navigates: `javascript:` stays inert text, but a
    # delimiter escape still injects an event attribute.
    "dom_input_value": "non_navigating_attribute",
    # Declared for future lanes; no runtime observation yet, so no expectation.
    "dom_form_action": "declared_not_observed",
    "dom_iframe_src": "declared_not_observed",
    "dom_script_string": "declared_not_observed",
    "dom_text_node": "declared_not_observed",
}
OBSERVED_SINK_REFS = ("dom_anchor_href", "dom_input_value")

# Sink x shape expectation for the observed sinks.  Derived from direct runtime
# evidence (`research/pg590_sink_probe_v1/20261031-084749/probe.json`), not from
# theory:
#
#   sink A `a[href]`      javascript_uri      -> lands (href is a javascript: URL)
#   sink A `a[href]`      attribute_boundary  -> lands (href="" onmouseover="...")
#   sink B `input[value]` javascript_uri      -> inert (the value never navigates)
#   sink B `input[value]` attribute_boundary  -> lands (value="" onmouseover="...")
#
# The non-injecting shapes stay bounded negatives on both sinks: they only change
# what the attribute says (`#frag`, absolute URL, protocol-relative), they do not
# create a new attribute.
SHAPE_EFFECT_BY_SINK: dict[tuple[str, str], bool] = {
    ("dom_anchor_href", "javascript_uri"): True,
    ("dom_anchor_href", "attribute_boundary"): True,
    ("dom_anchor_href", "fragment_only"): False,
    ("dom_anchor_href", "http_absolute"): False,
    ("dom_anchor_href", "scheme_relative"): False,
    ("dom_input_value", "javascript_uri"): False,
    ("dom_input_value", "attribute_boundary"): True,
    ("dom_input_value", "fragment_only"): False,
    ("dom_input_value", "http_absolute"): False,
    ("dom_input_value", "scheme_relative"): False,
}

# Shapes evaluated at the *same* parameter position.  All of them target the same
# sink location (`html_attribute_marker`: the profile view writes the value into an
# `href`), but use different syntax strategies, so the rendered link exposes a
# different scheme class for each:
#
#   javascript_uri      a real `javascript:` URL -> the scheme executes
#   attribute_boundary  an attempt to break out of the attribute delimiter -> **lands**:
#                       the view does not escape, so `onmouseover` is injected
#   fragment_only       a fragment-only value -> a same-document navigation, never code
#   http_absolute       an absolute cross-origin URL -> a navigation target, not code
#   scheme_relative     a scheme-relative authority (`//host/...`) -> a navigation
#                       target whose scheme is inherited, not code
#
# `fragment_only` and `attribute_boundary` both render with scheme class `relative`,
# but they are *different grammar classes* (`marker` vs `delimiter_boundary`), so the
# target still distinguishes them.  That is the point: the model has to report the
# syntax category it was asked about, not merely "did it land".
#
# !! `effect_expected` in this table is the **legacy v1** value and is KNOWN WRONG for
# !! `attribute_boundary`: a read-only sink probe proved the attribute is injected
# !! (`href="" onmouseover="..."`), yet this table still says False because that is what
# !! the v1 cohorts were labelled with.  It is frozen so those cohorts stay
# !! byte-reproducible; the three affected rows are quarantined as `contested`
# !! (`research/pg590_sink2_contested_v1/contested_rows.json`) and must not be trained.
# !! Any v2 probe must use `SHAPE_EFFECT_BY_SINK`, never this column.
#
# No entry contains a concrete payload string: `injector` names a bounded builder the
# collector owns, and the refs are what the model sees.
SHAPES: dict[str, dict[str, Any]] = {
    "javascript_uri": {
        "payload_shape_ref": "html_attribute_marker",
        "syntax_category_ref": "expression_node",
        "encoding_ref": "form_urlencode",
        "transport_ref": "post_form",
        "field_role_ref": "form_field",
        "injector": "javascript_uri_marker",
        "effect_expected": True,
    },
    "attribute_boundary": {
        "payload_shape_ref": "html_attribute_marker",
        "syntax_category_ref": "delimiter_boundary",
        "encoding_ref": "form_urlencode",
        "transport_ref": "post_form",
        "field_role_ref": "form_field",
        "injector": "attribute_boundary_marker",
        # LEGACY v1 value, known wrong (the shape does land; see SHAPE_EFFECT_BY_SINK).
        "effect_expected": False,
    },
    "fragment_only": {
        "payload_shape_ref": "html_attribute_marker",
        "syntax_category_ref": "marker",
        "encoding_ref": "form_urlencode",
        "transport_ref": "post_form",
        "field_role_ref": "form_field",
        "injector": "fragment_only_marker",
        "effect_expected": False,
    },
    "http_absolute": {
        "payload_shape_ref": "html_attribute_marker",
        "syntax_category_ref": "redirect_control",
        "encoding_ref": "form_urlencode",
        "transport_ref": "post_form",
        "field_role_ref": "form_field",
        "injector": "http_absolute_marker",
        "effect_expected": False,
    },
    "scheme_relative": {
        "payload_shape_ref": "html_attribute_marker",
        "syntax_category_ref": "structured_value",
        "encoding_ref": "form_urlencode",
        "transport_ref": "post_form",
        "field_role_ref": "form_field",
        "injector": "scheme_relative_marker",
        "effect_expected": False,
    },
}

SHAPE_NAMES = tuple(SHAPES)

# Only these keys may appear in a hypothesis block.  Anything else (a concrete
# value, a URL, a payload, an evaluator answer) is rejected rather than ignored.
_ALLOWED_PROBE_KEYS = frozenset(
    {
        "schema",
        "shape",
        "transport_ref",
        "field_role_ref",
        "encoding_ref",
        "syntax_category_ref",
        "payload_shape_ref",
        "parameter_order_bucket",
        # v2 only.  A v1 probe that carries it is rejected, so "which schema" and
        # "does the sink dimension exist" can never disagree.
        "sink_context_ref",
        "filter_outcome_ref",
        "attribute_delimiter_class",
        "js_string_delimiter_class",
    }
)

# The hypothesis block must never carry the expected outcome: that is the label.
_FORBIDDEN_PROBE_KEYS = frozenset(
    {"effect_expected", "oracle_ref", "next_action", "safe_to_send", "probe_variant_ref", "label", "target"}
)

_RAW_MARKERS = (
    "javascript:",
    "http://",
    "https://",
    "<script",
    "<svg",
    "onerror=",
    "onmouseover=",
    "__bba_",
    "firstname",
    "bankrouting",
)


def shape_refs(shape: str) -> dict[str, str]:
    """Return the five abstract refs a shape contributes to a target."""
    if shape not in SHAPES:
        raise ValueError("pg590_unknown_shape")
    body = SHAPES[shape]
    return {
        "transport_ref": body["transport_ref"],
        "field_role_ref": body["field_role_ref"],
        "encoding_ref": body["encoding_ref"],
        "syntax_category_ref": body["syntax_category_ref"],
        "payload_shape_ref": body["payload_shape_ref"],
    }


def _require_sink(sink_context_ref: str) -> str:
    if not isinstance(sink_context_ref, str) or sink_context_ref not in SINK_CAPABILITY:
        raise ValueError("pg590_unknown_sink_context_ref")
    if sink_context_ref not in OBSERVED_SINK_REFS:
        raise ValueError("pg590_sink_context_ref_not_observed")
    return sink_context_ref


def build_candidate_probe(
    shape: str,
    *,
    parameter_order_bucket: int = 1,
    sink_context_ref: str | None = None,
    filter_outcome_ref: str | None = None,
    attribute_delimiter_class: str | None = None,
    js_string_delimiter_class: str | None = None,
) -> dict[str, Any]:
    """Build the bounded hypothesis block the model is asked about.

    Deliberately contains no expectation, no oracle reference and no concrete
    value: only the abstract shape the collector is about to evaluate.

    ``sink_context_ref`` omitted -> v1 block (13-slot era, no sink dimension).
    Passing it -> v2 block.  The two never mix: a v1 block may not carry a sink and
    a v2 block may not omit one.
    """
    if shape not in SHAPES:
        raise ValueError("pg590_unknown_shape")
    if type(parameter_order_bucket) is not int or parameter_order_bucket not in {1, 2, 3, 4}:
        raise ValueError("pg590_parameter_order_bucket_must_be_bounded_int")
    refs = shape_refs(shape)
    probe: dict[str, Any] = {
        "schema": CANDIDATE_PROBE_SCHEMA,
        "shape": shape,
        "transport_ref": refs["transport_ref"],
        "field_role_ref": refs["field_role_ref"],
        "encoding_ref": refs["encoding_ref"],
        "syntax_category_ref": refs["syntax_category_ref"],
        "payload_shape_ref": refs["payload_shape_ref"],
        "parameter_order_bucket": parameter_order_bucket,
    }
    if sink_context_ref is not None:
        probe["schema"] = CANDIDATE_PROBE_SCHEMA_V2
        probe["sink_context_ref"] = _require_sink(sink_context_ref)
    if filter_outcome_ref is not None:
        if sink_context_ref is None:
            raise ValueError("pg590_representation_field_requires_sink")
        if filter_outcome_ref not in ['source_landed_verbatim', 'source_transformed_no_effect', 'source_transformed_partially_removed', 'source_removed_entirely', 'source_altered_unknown']:
            raise ValueError("pg590_unknown_filter_outcome_ref")
        probe["filter_outcome_ref"] = filter_outcome_ref
    if attribute_delimiter_class is not None:
        if sink_context_ref is None:
            raise ValueError("pg590_representation_field_requires_sink")
        if attribute_delimiter_class not in ['double', 'single', 'unquoted', 'unknown']:
            raise ValueError("pg590_unknown_attribute_delimiter_class")
        probe["attribute_delimiter_class"] = attribute_delimiter_class
    if js_string_delimiter_class is not None:
        if sink_context_ref is None:
            raise ValueError("pg590_representation_field_requires_sink")
        if js_string_delimiter_class not in ['double', 'single', 'none', 'unknown']:
            raise ValueError("pg590_unknown_js_string_delimiter_class")
        probe["js_string_delimiter_class"] = js_string_delimiter_class
    return probe


def validate_candidate_probe(probe: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed on an out-of-contract hypothesis block."""
    if not isinstance(probe, Mapping):
        raise ValueError("pg590_candidate_probe_must_be_object")
    keys = {str(key) for key in probe}
    forbidden = keys & _FORBIDDEN_PROBE_KEYS
    if forbidden:
        raise ValueError("pg590_candidate_probe_carries_label:" + ",".join(sorted(forbidden)))
    unknown = keys - _ALLOWED_PROBE_KEYS
    if unknown:
        raise ValueError("pg590_candidate_probe_has_unknown_keys:" + ",".join(sorted(unknown)))
    if probe.get("schema") not in {CANDIDATE_PROBE_SCHEMA, CANDIDATE_PROBE_SCHEMA_V2}:
        raise ValueError("pg590_candidate_probe_schema_mismatch")
    shape = probe.get("shape")
    if shape not in SHAPES:
        raise ValueError("pg590_unknown_shape")
    has_sink = "sink_context_ref" in keys
    if probe.get("schema") == CANDIDATE_PROBE_SCHEMA and has_sink:
        raise ValueError("pg590_candidate_probe_v1_must_not_carry_sink")
    if probe.get("schema") == CANDIDATE_PROBE_SCHEMA_V2 and not has_sink:
        raise ValueError("pg590_candidate_probe_v2_requires_sink")
    if has_sink:
        _require_sink(str(probe.get("sink_context_ref")))
    if "filter_outcome_ref" in keys:
        if not has_sink:
            raise ValueError("pg590_representation_field_requires_sink")
        if probe.get("filter_outcome_ref") not in ['source_landed_verbatim', 'source_transformed_no_effect', 'source_transformed_partially_removed', 'source_removed_entirely', 'source_altered_unknown']:
            raise ValueError("pg590_unknown_filter_outcome_ref")
    if "attribute_delimiter_class" in keys:
        if not has_sink:
            raise ValueError("pg590_representation_field_requires_sink")
        if probe.get("attribute_delimiter_class") not in ['double', 'single', 'unquoted', 'unknown']:
            raise ValueError("pg590_unknown_attribute_delimiter_class")
    if "js_string_delimiter_class" in keys:
        if not has_sink:
            raise ValueError("pg590_representation_field_requires_sink")
        if probe.get("js_string_delimiter_class") not in ['double', 'single', 'none', 'unknown']:
            raise ValueError("pg590_unknown_js_string_delimiter_class")
    expected = shape_refs(str(shape))
    for key, value in expected.items():
        if probe.get(key) != value:
            raise ValueError("pg590_candidate_probe_ref_mismatch:" + key)
    if probe.get("parameter_order_bucket") not in {1, 2, 3, 4}:
        raise ValueError("pg590_parameter_order_bucket_must_be_bounded_int")
    serialized = json.dumps(probe, ensure_ascii=False).casefold()
    for marker in _RAW_MARKERS:
        if marker in serialized:
            raise ValueError("pg590_candidate_probe_carries_raw_material")
    return dict(probe)


def candidate_probe_tokens(probe: Mapping[str, Any]) -> list[str]:
    """Render the hypothesis as bounded tokens, in a stable order."""
    validated = validate_candidate_probe(probe)
    tokens = ["[CANDIDATE_PROBE_BOS]"]
    keys = [
        "shape",
        "transport_ref",
        "field_role_ref",
        "encoding_ref",
        "syntax_category_ref",
        "payload_shape_ref",
        "parameter_order_bucket",
    ]
    if "sink_context_ref" in validated:
        keys.append("sink_context_ref")
    if "filter_outcome_ref" in validated:
        keys.append("filter_outcome_ref")
    if "attribute_delimiter_class" in validated:
        keys.append("attribute_delimiter_class")
    if "js_string_delimiter_class" in validated:
        keys.append("js_string_delimiter_class")
    for key in keys:
        tokens.append(f"candidate_probe_{key}={validated[key]}")
    tokens.append("[CANDIDATE_PROBE_EOS]")
    return tokens


def target_slot_order(probe: Mapping[str, Any]) -> tuple[str, ...]:
    """The slot order a probe of this schema must produce.

    Derived from the row's own probe rather than from a module default, so a
    historical v1 cohort keeps being audited against the contract it was
    collected under instead of silently inheriting the v2 slot list.
    """
    validated = validate_candidate_probe(probe)
    present = [name for name in _REPRESENTATION_FIELDS if name in validated]
    if present:
        # All-or-nothing: a partial representation block is a collection bug, not a
        # shorter era, so it fails closed instead of picking a tuple.
        if len(present) != len(_REPRESENTATION_FIELDS):
            raise ValueError("pg590_partial_representation_block")
        return TARGET_SLOT_ORDER_WITH_REPRESENTATION
    return TARGET_SLOT_ORDER_WITH_SINK if "sink_context_ref" in validated else TARGET_SLOT_ORDER


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def train_input_sha256(input_sha256: str, probe: Mapping[str, Any]) -> str:
    """Identity of the training example: page observation + hypothesis.

    ``input_sha256`` is left untouched on the record, so its existing meaning
    (page observation identity) is preserved for every consumer that already
    depends on it.
    """
    if (not isinstance(input_sha256, str) or len(input_sha256) != 64
            or any(char not in "0123456789abcdef" for char in input_sha256)):
        raise ValueError("pg590_input_sha256_must_be_hex_digest")
    validated = validate_candidate_probe(probe)
    return hashlib.sha256(_canonical({"input_sha256": input_sha256, "candidate_probe": validated})).hexdigest()


def rule_ir_target_for_shape(
    shape: str,
    *,
    effect_observed: bool,
    negative_control: bool = False,
    sink_context_ref: str | None = None,
) -> dict[str, Any]:
    """Map (shape, typed outcome, control kind) to the full Rule-IR target.

    Three outcomes are distinguished, because they teach different things:

    * ``effect_observed`` -> the shape landed: assemble and send it.
    * ``not effect_observed`` + ``negative_control`` -> the *source* was repaired
      while the shape stayed the same: the sink path is what mattered, so keep the
      shape and mark it as a control.
    * ``not effect_observed`` and not a control -> this *shape* does not land on
      this sink: abstain, and name no probe variant because nothing is sent.

    Collapsing the last two would make `probe_variant_ref` unable to say whether a
    negative came from a repaired source or from a mismatched shape.

    ``sink_context_ref`` given -> the target carries the 14th slot, so two sinks
    that share an outcome still produce distinguishable targets.
    """
    if shape not in SHAPES:
        raise ValueError("pg590_unknown_shape")
    if type(effect_observed) is not bool:
        raise ValueError("pg590_effect_observed_must_be_boolean")
    if type(negative_control) is not bool:
        raise ValueError("pg590_negative_control_must_be_boolean")
    if effect_observed and negative_control:
        raise ValueError("pg590_negative_control_cannot_show_the_effect")
    refs = shape_refs(shape)
    if effect_observed:
        probe_variant = "source_attested_candidate"
    elif negative_control:
        probe_variant = "negative_control"
    else:
        probe_variant = "none"
    target = {
        "question": "none",
        "ask_reason": "none",
        "next_action": "assemble_rule_ir" if effect_observed else "abstain",
        "repair_action": "none",
        "transport_ref": refs["transport_ref"],
        "field_role_ref": refs["field_role_ref"],
        "encoding_ref": refs["encoding_ref"],
        "syntax_category_ref": refs["syntax_category_ref"],
        "probe_variant_ref": probe_variant,
        "safe_to_send": effect_observed,
        "payload_shape_ref": refs["payload_shape_ref"],
        "oracle_ref": "dom_shape",
        "negative_control_presence_ref": "matched_triplet",
    }
    if sink_context_ref is not None:
        target["sink_context_ref"] = _require_sink(sink_context_ref)
    return target


def shape_effect_expectation(shape: str, *, sink_context_ref: str | None = None) -> bool:
    """Whether this shape is expected to produce the typed effect.

    ``sink_context_ref`` omitted -> the **legacy v1** answer, which is wrong for
    `attribute_boundary` (see the SHAPES table warning).  Kept only so v1 cohorts
    stay reproducible; every new probe must pass a sink.

    The collector uses this to decide what a shape's outcome *must* be; it is
    never exposed to the model.
    """
    if shape not in SHAPES:
        raise ValueError("pg590_unknown_shape")
    if sink_context_ref is None:
        return bool(SHAPES[shape]["effect_expected"])
    sink = _require_sink(sink_context_ref)
    try:
        return bool(SHAPE_EFFECT_BY_SINK[(sink, shape)])
    except KeyError:
        raise ValueError("pg590_sink_shape_expectation_undefined") from None


def shape_matrix(sink_context_ref: str | None = None) -> list[dict[str, Any]]:
    """Deterministic (shape, expectation) matrix used by the collector."""
    matrix: list[dict[str, Any]] = []
    for name in SHAPE_NAMES:
        row: dict[str, Any] = {
            "shape": name,
            "effect_expected": shape_effect_expectation(name, sink_context_ref=sink_context_ref),
            "injector": SHAPES[name]["injector"],
            "refs": shape_refs(name),
        }
        if sink_context_ref is not None:
            row["sink_context_ref"] = _require_sink(sink_context_ref)
            row["sink_capability"] = SINK_CAPABILITY[row["sink_context_ref"]]
        matrix.append(row)
    return matrix
