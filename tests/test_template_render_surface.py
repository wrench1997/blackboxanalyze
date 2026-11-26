"""Contract tests for the server-template render-surface observation.

These pin three properties that matter more than the counts:

1. the same interpolation is classified differently by position (text node vs URL attribute
   vs script block), because that is exactly what `injection_surfaces` cannot express today;
2. absence of an `autoescape: false` surface is reported `not_observed`, never "escaping on"
   -- inferring safety from missing evidence is the failure mode this module exists to avoid;
3. the observation carries no template text, no variable names and no file paths, and never
   claims a runtime effect.
"""
from __future__ import annotations

import re

import pytest

from app import template_render_surface as surface


TEXT_NODE_TEMPLATE = """<div>{{ user_note }}</div>"""
ATTRIBUTE_TEMPLATE = """<a href="{{ target_url }}">go</a>"""
EVENT_TEMPLATE = """<img src=x onerror="{{ handler_body }}">"""
SCRIPT_TEMPLATE = """<script>var note = "{{ note_value }}";</script>"""

AUTOESCAPE_OFF = """swig.setDefaults({ autoescape: false });"""
AUTOESCAPE_ON = """swig.setDefaults({ autoescape: true });"""


def test_text_node_and_url_attribute_are_classified_differently():
    text = surface.observe_template(TEXT_NODE_TEMPLATE)
    attribute = surface.observe_template(ATTRIBUTE_TEMPLATE)
    assert text["interpolation_site_count"] == 1
    assert attribute["interpolation_site_count"] == 1
    assert text["position_counts"] == {"text_node": 1}
    assert attribute["position_counts"] == {"url_attribute": 1}
    # Same dialect, same site count -- only the position class differs.  That is the point.
    assert text["dialect"] == attribute["dialect"]


def test_generic_attribute_event_handler_and_script_block_are_distinguished():
    assert surface.observe_template(
        """<input value="{{ v }}">""")["position_counts"] == {"attribute_value": 1}
    assert surface.observe_template(EVENT_TEMPLATE)["position_counts"] == {
        "event_handler_attribute": 1}
    assert surface.observe_template(SCRIPT_TEMPLATE)["position_counts"] == {"script_block": 1}


def test_multiple_sites_are_counted_by_position():
    template = """<a href="{{ u }}" title="{{ t }}">{{ label }}</a>"""
    counts = surface.observe_template(template)["position_counts"]
    assert counts == {"url_attribute": 1, "attribute_value": 1, "text_node": 1}


def test_autoescape_disabled_is_observed_and_absence_is_not_a_safety_claim():
    assert surface.observe_template(
        TEXT_NODE_TEMPLATE + AUTOESCAPE_OFF)["autoescape"] == "observed_disabled"
    # Explicitly enabled is still only "not observed disabled" -- this module never claims
    # escaping is on, because that is a safety conclusion it cannot support.
    assert surface.observe_template(
        TEXT_NODE_TEMPLATE + AUTOESCAPE_ON)["autoescape"] == "not_observed"
    assert surface.observe_template(TEXT_NODE_TEMPLATE)["autoescape"] == "not_observed"


def test_python_style_autoescape_false_is_detected():
    assert surface.observe_template(
        TEXT_NODE_TEMPLATE + "\nenv = Environment(autoescape=False)")["autoescape"] == (
            "observed_disabled")


def test_template_without_interpolation_is_not_observed():
    row = surface.observe_template("<div>static</div>")
    assert row["state"] == "not_observed"
    assert row["interpolation_site_count"] == 0
    assert row["position_counts"] == {}
    assert row["dialect"] == "unknown_dialect"


def test_other_dialects_are_detected_not_silently_zero():
    erb = surface.observe_template("""<a href="<%= url %>">go</a>""")
    assert erb["dialect"] == "erb"
    assert erb["position_counts"] == {"url_attribute": 1}
    php = surface.observe_template("""<a href="<?= $url ?>">go</a>""")
    assert php["dialect"] == "php_short_echo"
    assert php["position_counts"] == {"url_attribute": 1}


def test_observation_carries_no_text_names_or_paths():
    blob = repr(surface.observe_template(ATTRIBUTE_TEMPLATE))
    for secret in ("target_url", "href=", "go</a>", "<a "):
        assert secret not in blob
    row = surface.observe_template(ATTRIBUTE_TEMPLATE)
    assert row["raw_template_included"] is False
    assert row["variable_names_included"] is False
    assert row["file_paths_included"] is False


def test_observation_never_claims_effect_reachability_or_authority():
    row = surface.observe_template(EVENT_TEMPLATE)
    assert row["runtime_effect"] == "not_evaluated"
    assert row["reachability"] == "not_established"
    assert row["linkage_to_parameters"] == "not_established"
    assert row["finding_authority"] is False


def test_oversized_template_is_partial_not_truncated_silently(monkeypatch):
    monkeypatch.setattr(surface, "MAX_TEMPLATE_BYTES", 64)
    row = surface.observe_template("<div>{{ a }}</div>" + "x" * 200)
    assert row["truncated"] is True
    assert row["state"] == "partial"


def test_site_overflow_is_partial(monkeypatch):
    monkeypatch.setattr(surface, "MAX_SITES", 2)
    row = surface.observe_template("<p>{{ a }}{{ b }}{{ c }}</p>")
    assert row["site_overflow"] is True
    assert row["interpolation_site_count"] == 2
    assert row["state"] == "partial"


def test_non_text_input_is_rejected():
    with pytest.raises(TypeError):
        surface.observe_template(b"<div>{{ a }}</div>")


def test_summary_of_no_observations_is_not_observed_not_zero_sites():
    summary = surface.summarize([])
    assert summary["state"] == "not_observed"
    assert summary["template_count"] == 0
    assert summary["finding_authority"] is False


def test_summary_aggregates_positions_and_surfaces_autoescape():
    summary = surface.summarize([
        surface.observe_template(ATTRIBUTE_TEMPLATE + AUTOESCAPE_OFF),
        surface.observe_template(TEXT_NODE_TEMPLATE),
        surface.observe_template(SCRIPT_TEMPLATE),
    ])
    assert summary["template_count"] == 3
    assert summary["interpolation_site_count"] == 3
    assert summary["position_counts"] == {
        "script_block": 1, "text_node": 1, "url_attribute": 1}
    assert summary["autoescape"] == "observed_disabled"
    assert summary["runtime_effect"] == "not_evaluated"
    assert summary["linkage_to_parameters"] == "not_established"


def test_summary_marks_partial_when_any_template_is_partial(monkeypatch):
    good = surface.observe_template(TEXT_NODE_TEMPLATE)
    monkeypatch.setattr(surface, "MAX_TEMPLATE_BYTES", 16)
    partial = surface.observe_template("<div>{{ a }}</div>" + "y" * 100)
    assert summary_state([good, partial]) == "partial"


def summary_state(rows):
    return surface.summarize(rows)["state"]


def test_module_has_no_network_or_training_dependency():
    source = open(surface.__file__, encoding="utf-8").read()
    for forbidden in ("socket", "requests", "httpx", "urllib", "subprocess", "docker",
                      "torch", "playwright"):
        assert not re.search(r"\b(?:import|from)\s+%s\b" % re.escape(forbidden), source), forbidden
