"""Ontology-driven whole-web abstract tokenizer for PG-331.

The tokenizer is intentionally structural.  It emits an ordered token stream
for document/DOM, navigation, request, response, JavaScript, failure and
belief/replay observations.  It never emits literal URLs, parameter values,
HTML/JS source, response bodies, credentials, payloads or evaluator answers.
Missing observations are explicit ``<axis>_presence=not_observed`` tokens so
the next-token model can ask instead of silently treating absence as false.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY_PATH = ROOT / "research" / "pg331_web_token_ontology_v1.json"
SCHEMA_VERSION = "pg331-web-tokenizer-v2"
CHUNK_SIZE = 256
MAX_STRUCTURAL_ITEMS = 4096

STATIC_AXIS_ORDER = (
    "document_structure",
    "navigation",
    "request_transport",
    "response_transport",
    "javascript_surface",
    "failure_feedback",
    "belief_and_replay",
    "browser_http_history",
    "browser_action_history",
    "auth_state",
)
RAW_KEYS = frozenset(
    {
        "raw_url",
        "url",
        "href",
        "action",
        "raw_payload",
        "payload",
        "raw_response",
        "response_body",
        "body_text",
        "html_source",
        "javascript_source",
        "source_code",
        "cookie_value",
        "authorization_value",
        "secret",
        "oracle_answer",
        "evaluator_answer",
        # Side-channel labels and literal route metadata are evaluator/source
        # fields, never model-visible webpage structure.
        "family",
        "family_label",
        "vulnerability_family",
        "route_literal",
        "route_name",
        "surface_id",
        "oracle",
        "evaluator",
        "typed_effect",
        "expected_answer",
        "target_answer",
    }
)
FORBIDDEN_LITERAL_MARKERS = ("<script", "javascript:", "select ", "union ", " or 1=1", "<img", "onerror")
SAFE_TAGS = frozenset(
    {
        "a",
        "article",
        "aside",
        "button",
        "body",
        "div",
        "fieldset",
        "footer",
        "form",
        "header",
        "legend",
        "other",
        "span",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "html",
        "img",
        "input",
        "label",
        "li",
        "link",
        "main",
        "meta",
        "nav",
        "option",
        "p",
        "script",
        "select",
        "section",
        "style",
        "table",
        "textarea",
        "title",
        "ul",
    }
)
SAFE_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "UNKNOWN"})
SHAPE_SENTINELS = frozenset({"unknown", "not_observed", "empty", "absent", "blocked", "present", "observed"})
HTTP_REQUEST_MEDIA_TYPES = frozenset({"urlencoded", "multipart", "json", "text", "binary", "other", "unknown"})
HTTP_REQUEST_BODY_SHAPES = frozenset({
    "empty", "urlencoded_pairs", "json_object", "json_array", "json_scalar",
    "multipart_parts", "opaque", "not_observed", "invalid", "unknown",
})
HTTP_REQUEST_COUNT_BUCKETS = frozenset({"0", "1", "2_3", "4_7", "8_15", "16_plus", "unknown", "not_observed"})
HTTP_REQUEST_LENGTH_BUCKETS = frozenset({
    "0_255", "256_1023", "1024_4095", "4096_16383", "16384_plus", "unknown", "not_observed",
})
HTTP_TRANSPORT_ERROR_CLASSES = frozenset({
    "name_resolution", "connection", "timeout", "tls", "blocked", "aborted", "other",
    "unknown", "not_observed", "invalid",
})

COUNT_BUCKET_VALUES = frozenset({"zero", "one", "two", "few", "many", "unknown", "not_observed", "mixed"})
LENGTH_BUCKET_VALUES = frozenset({"empty", "short", "medium", "long", "unknown", "not_observed", "mixed"})
SHAPE_VALUES = frozenset({
    *SHAPE_SENTINELS, "numeric", "alpha", "word_mixed", "path_like", "origin_like", "structured_like", "mixed",
})
SURFACE_ROLE_VALUES = frozenset({
    "static_label", "display_text", "display_preference", "query_text", "query_term", "filter_choice",
    "attribute_value", "path_segment", "fragment_identifier", "json_value", "dom_text", "form_field",
    "profile_key", "view_mode", "tab_name", "sort_direction", "record_cursor", "step_index", "metric_group",
    "note_text", "notice_state", "status_label", "list_item",
})
SURFACE_ENCODING_VALUES = frozenset({
    "identity", "url_percent", "form_urlencode", "form_urlencoded", "json_string", "json_object",
    "fragment", "query_parameter", "utf8",
})

_METHOD_VALUES = frozenset(method.casefold() for method in SAFE_METHODS)
_ROLE_VALUES = frozenset({
    "identifier", "query_term", "submit_control", "anti_csrf", "destination", "account_identifier",
    "hidden_field", "named_field", "security_token_hint", "credential_hint", "account_identifier_hint",
    "contact_hint", "query_text_hint", "filter_choice_hint", "sort_direction_hint", "pagination_hint",
    "record_identifier_hint", "form_field", "json_field", "json_value", "query_parameter", "mixed",
    *SURFACE_ROLE_VALUES, "dom_input", "input", "other", "unknown", "not_observed",
})
_COMMON_STATE_VALUES = frozenset({
    "unknown", "not_observed", "other", "none", "empty", "absent", "present", "observed", "partial",
    "blocked", "mixed", "yes", "no", "true", "false",
})
_STATUS_VALUES = frozenset({"1xx", "2xx", "3xx", "4xx", "5xx", "transport", "unknown", "not_observed"})
_CONTENT_CLASS_VALUES = frozenset({
    "html", "json", "javascript", "css", "xml", "image", "font", "media", "document", "text", "urlencoded",
    "form_urlencoded", "multipart", "binary", "other", "unknown", "not_observed", "none", "absent",
})
_ENCODING_VALUES = frozenset({
    "none", "url_percent", "form_urlencoded", "json_utf8", "multipart", "mixed", "unknown", "not_observed",
    "urlencoded_utf8", "urlencoded_legacy", "no_frontend_encoding_call", "form_urlencode", "json_string",
    "json_object", "fragment", "query_parameter", "utf8", "identity", "other",
})
_CHARSET_VALUES = frozenset({"utf8", "legacy", "other", "unknown", "not_observed", "absent"})
_PARAM_VALUE_TYPES = frozenset({
    "empty", "numeric", "alpha", "word_mixed", "mixed", "boolean", "null", "object", "array", "not_observed",
    "text", "number", "integer", "float", "string", "str", "int", "bool", "nonetype", "dict", "list",
    "surface_hint", "email", "password", "hidden", "submit", "button", "reset", "image", "other", "unknown",
})
_ATTRIBUTE_VALUES = frozenset({
    "id", "class", "type", "name", "role", "aria_label", "aria_role", "href", "src", "method", "action",
    "value", "integrity", "lang", "event_handler", "data_attribute", "other", "unknown", "not_observed",
})
_ROLE_HINT_VALUES = frozenset({
    "button", "checkbox", "combobox", "form", "link", "listbox", "menuitem", "option", "radio", "searchbox",
    "switch", "textbox", "navigation", "main", "heading", "region", "alert", "tab", "tabpanel", "list",
    "listitem", "article", "img", "presentation", "none", "other", "unknown", "not_observed", "absent",
})


def _ontology() -> dict[str, Any]:
    value = json.loads(ONTOLOGY_PATH.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or value.get("schema_version") != "pg331-web-token-ontology-v1":
        raise ValueError("PG-331 ontology schema mismatch")
    return value


def ontology_sha256() -> str:
    # Use the same canonical JSON digest as the audit/manifest so formatting
    # changes do not create a false tokenizer/ontology mismatch.
    canonical = json.dumps(_ontology(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _bucket_count(value: Any) -> str:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return "unknown"
    return "zero" if number <= 0 else "one" if number == 1 else "two" if number == 2 else "few" if number <= 5 else "many"


def _bucket_length(value: Any) -> str:
    if value is None or value == "":
        return "unknown"
    try:
        number = int(value)
    except (TypeError, ValueError):
        text = str(value)
        number = len(text)
    return "empty" if number <= 0 else "short" if number <= 64 else "medium" if number <= 1024 else "long"


def _shape(value: Any) -> str:
    if value is None or value == "":
        return "empty"
    text = str(value)
    folded = text.casefold()
    # These values are abstract observation states, not ordinary alpha
    # literals.  Preserve them so an unavailable document field cannot look
    # like a confidently observed word-shaped value.
    if folded in SHAPE_SENTINELS:
        return folded
    if any(marker in folded for marker in FORBIDDEN_LITERAL_MARKERS):
        raise ValueError("raw executable or query-like literal supplied to abstract tokenizer")
    if re.fullmatch(r"[0-9]+", text):
        return "numeric"
    if re.fullmatch(r"[A-Za-z]+", text):
        return "alpha"
    if re.fullmatch(r"[A-Za-z0-9_-]+", text):
        return "word_mixed"
    if "/" in text or "\\" in text:
        return "path_like"
    if "://" in text:
        return "origin_like"
    if "{" in text or "[" in text:
        return "structured_like"
    return "mixed"


def _digest_bucket(value: Any) -> str:
    digest = hashlib.sha256(str(value).encode("utf-8", "replace")).hexdigest()
    return f"b{digest[:2]}"


def _enum(value: Any, *, allowed: Iterable[str]) -> str:
    """Return a value from an explicitly declared finite domain.

    The old empty-allowlist behavior passed arbitrary strings into model
    context.  Requiring a domain makes adding a semantic category an explicit
    ontology change instead of an accidental vocabulary expansion.
    """
    choices = {str(item).casefold().replace("-", "_").replace(" ", "_") for item in allowed}
    if not choices:
        raise ValueError("enum_domain_required")
    text = str(value if value is not None else "unknown").strip().casefold().replace("-", "_").replace(" ", "_")
    return text if text in choices else ("unknown" if "unknown" in choices else "other")


def _enum_token(
    key: str, value: Any, losses: list[dict[str, Any]], *, axis: str | None = None, output_key: str | None = None
) -> str:
    allowed = TOKEN_ENUM_DOMAINS.get(key)
    if not allowed:
        raise ValueError(f"enum_token_domain_missing:{key}")
    normalized = str(value if value is not None else "unknown").strip().casefold().replace("-", "_").replace(" ", "_")
    if key == "link_same_origin" and normalized in {"true", "false"}:
        normalized = "yes" if normalized == "true" else "no"
    elif key in {"link_query_present", "link_fragment_present"} and normalized in {"true", "false"}:
        normalized = "present" if normalized == "true" else "absent"
    if key == "attribute_presence":
        if normalized.startswith("on") and len(normalized) > 2:
            normalized = "event_handler"
        elif normalized.startswith("data_"):
            normalized = "data_attribute"
    if key == "request_encoding_chain" and "_then_" in normalized:
        # A chain of declared symbols is not a new symbol: `query_parameter_then_url_percent` is how
        # `app/pg348_surface_projection.py` writes a two-segment chain, and the frozen pg348 cohorts
        # already contain such tokens.  Accept the composition when **every** part is declared, and
        # keep folding anything else (an out-of-domain part still reports a loss).  `allowed` is a
        # local name here, so the declared domain itself is untouched.
        parts = [part for part in normalized.split("_then_") if part]
        if len(parts) > 1 and all(part in allowed for part in parts):
            allowed = frozenset(set(allowed) | {"_then_".join(parts)})
    projected = _enum(normalized, allowed=allowed)
    if normalized not in allowed:
        losses.append({"axis": axis or "unknown", "kind": "unsupported_enum_category", "field": key})
    return _token(output_key or key, projected)


def _token(key: str, value: Any) -> str:
    text = str(value)
    if not text or "=" in text or any(char in text for char in "\r\n"):
        raise ValueError(f"invalid abstract token value for {key}")
    return f"{key}={text}"


def _section(
    tokens: list[str],
    losses: list[dict[str, Any]],
    axis: str,
    presence_key: str,
    value: Any,
    emit: Any,
    fields: Sequence[str] = (),
) -> None:
    """Emit a section or an explicit not-observed marker."""
    if not isinstance(value, Mapping):
        tokens.append(_token(presence_key, "not_observed"))
        losses.append({"axis": axis, "kind": "not_observed"})
        return
    tokens.append(_token(presence_key, "observed"))
    tokens.append(_token("axis_begin", axis))
    emit(value, tokens, losses)
    _emit_declared_fields(axis, value, fields, tokens, losses)
    tokens.append(_token("axis_end", axis))


_NESTED_FIELD_SOURCES: dict[str, dict[str, tuple[str, str | None]]] = {
    "document_structure": {
        "body_section_order": ("section_order", None),
        "dom_tag": ("elements", "tag"),
        "dom_depth_bucket": ("elements", "depth"),
        "dom_sibling_count_bucket": ("elements", "sibling_count"),
        "element_role": ("elements", "role"),
        "element_id_shape": ("elements", "id_shape"),
        "element_class_shape": ("elements", "class_shape"),
        "aria_role": ("elements", "aria_role"),
        "attribute_presence": ("elements", "attribute_presence"),
        "visible_text_shape": ("elements", "text_shape"),
        "text_length_bucket": ("elements", "text_length"),
    },
    "navigation": {
        "link_count": ("links", None),
        "link_method": ("links", "method"),
        "link_scheme_class": ("links", "scheme_class"),
        "link_target_shape": ("links", "target_shape"),
        "same_origin_bucket": ("links", "same_origin"),
        "query_present": ("links", "query_present"),
        "fragment_present": ("links", "fragment_present"),
        "path_segment_shape": ("links", "path_segment_shape"),
        "query_key_shape": ("links", "query_key_shape"),
        "navigation_event": ("navigation_event", None),
    },
    "request_transport": {
        "content_length_bucket": ("content_length", None),
        "parameter_role": ("parameters", "role"),
        "parameter_name_shape": ("parameters", "name_shape"),
        "parameter_value_type": ("parameters", "value_type"),
        "parameter_presence": ("parameters", "presence"),
        "parameter_order": ("parameters", "order"),
        "parameter_placement": ("parameters", "placement"),
        "parameter_projection_state": ("parameter_projection_state", None),
        "parameters_truncated": ("parameters_truncated", None),
    },
    "response_transport": {
        "body_length_bucket": ("body_length", None),
    },
    "javascript_surface": {
        "event_handler_kind": ("event_handler_kinds", None),
    },
    "failure_feedback": {
        "timeout_bucket": ("timeout_ms", None),
    },
    "belief_and_replay": {
        "history_length_bucket": ("history_length", None),
        "probe_count_bucket": ("probe_count", None),
    },
    "browser_action_history": {
        "event_type": ("events", "event_type"),
        "target_tag": ("events", "target_tag"),
        "semantic_role": ("events", "semantic_role"),
        "control_type": ("events", "control_type"),
        "control_state": ("events", "control_state"),
        "form_method": ("events", "form_method"),
        "form_control_count": ("events", "form_control_count"),
        "form_required_count": ("events", "form_required_count"),
        "same_origin_form": ("events", "same_origin_form"),
        "input_kind": ("events", "input_kind"),
        "page_binding": ("events", "page_binding"),
    },
}

_SHAPE_FIELD_HINTS = (
    "shape",
    "path",
    "target",
    "action",
    "name",
    "id",
    "class",
    "text",
    "lang",
    "location",
    "body",
    "value",
    "hash",
    "origin",
    "route",
    "url",
)


def _nested_field_value(value: Mapping[str, Any], axis: str, field: str) -> tuple[bool, Any]:
    """Return a declared field or a bounded aggregate from its nested rows."""

    if field in value:
        return True, value[field]
    http_request_fields = {
        "request_shape_state": "state",
        "request_media_type_class": "media_type_class",
        "request_body_shape": "body_shape",
        "request_item_count_bucket": "item_count_bucket",
        "request_body_length_bucket": "body_length_bucket",
        "request_encoding_chain": "encoding_chain",
        "request_parameter_projection_state": "parameter_projection_state",
    }
    if axis == "browser_http_history" and field in http_request_fields:
        events = value.get("events")
        if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
            return False, None
        key = http_request_fields[field]
        observed = False
        unknown = False
        not_observed = False
        for event in events:
            if not isinstance(event, Mapping):
                continue
            request = event.get("request_shape")
            if not isinstance(request, Mapping):
                continue
            if request.get("state") == "invalid":
                unknown = True
                continue
            if key not in request:
                continue
            raw = request[key]
            if raw == "unknown":
                unknown = True
            elif raw == "not_observed" or request.get("state") == "not_observed":
                not_observed = True
            else:
                observed = True
        if observed:
            return True, "observed"
        if unknown:
            return True, "unknown"
        if not_observed:
            return True, "not_observed"
        return False, None
    source = _NESTED_FIELD_SOURCES.get(axis, {}).get(field)
    if source is None:
        return False, None
    parent, child = source
    if parent not in value:
        return False, None
    raw = value[parent]
    if child is None:
        return True, raw
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if axis == "navigation" and field == "link_scheme_class":
            classes = [item.get(child) for item in raw if isinstance(item, Mapping)]
            if classes and all(item is None for item in classes):
                return False, None
            return True, classes
        return True, [item.get(child) for item in raw if isinstance(item, Mapping) and child in item]
    return False, None


def _abstract_declared_field(axis: str, field: str, raw: Any, losses: list[dict[str, Any]]) -> str:
    """Project a declared field through its source-owned finite grammar."""
    mode, enum_key = _declared_field_mode(axis, field)
    if raw is None:
        return "unknown"
    if isinstance(raw, Mapping):
        losses.append({"axis": axis, "kind": "unsupported_declared_object", "field": field})
        return "unknown"
    if isinstance(raw, bool):
        if mode == "enum":
            return _enum_value_for_domain(enum_key, raw, losses, axis=axis, field=field)
        return "present" if raw else "absent"
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if mode == "count":
            return _bucket_count(len(raw))
        if not raw:
            return "empty"
        if mode == "enum":
            # A field aggregated from DOM elements can be a sequence of
            # per-element sequences (for example each element's safe
            # attribute-presence classes). Flatten only that structural
            # level before applying the declared categorical grammar.
            items = [value for item in raw for value in item] if any(
                isinstance(item, Sequence) and not isinstance(item, (str, bytes)) for item in raw
            ) else list(raw)
            if not items:
                return "empty"
            values = {
                _enum_value_for_domain(enum_key, item, losses, axis=axis, field=field)
                for item in items
            }
            return next(iter(values)) if len(values) == 1 else "mixed"
        if mode == "shape":
            values = {_shape(item) for item in raw}
        elif mode == "length":
            values = {_bucket_length(item) for item in raw}
        else:
            values = {_enum_value_for_domain(enum_key, item, losses, axis=axis, field=field) for item in raw}
        return next(iter(values)) if len(values) == 1 else "mixed"
    if mode == "count":
        return _bucket_count(raw)
    if mode == "length":
        return _bucket_length(raw)
    if mode == "shape":
        return _shape(raw)
    return _enum_value_for_domain(enum_key, raw, losses, axis=axis, field=field)

def _emit_declared_fields(
    axis: str, value: Mapping[str, Any], fields: Sequence[str], tokens: list[str], losses: list[dict[str, Any]]
) -> None:
    """Emit one axis-prefixed token for every ontology-declared field.

    The detailed emitters above provide ordered/nested structure.  These
    inventory tokens make the contract explicit: a newly added field cannot
    disappear silently just because an emitter forgot a projection.  Missing
    fields are represented as ``not_observed`` and remain visible to the ASK
    head and the evaluator-side loss report.
    """

    for field in fields:
        name = str(field)
        present, raw = _nested_field_value(value, axis, name)
        projected = _abstract_declared_field(axis, name, raw, losses) if present else "not_observed"
        tokens.append(_token(f"{axis}_field_{name}", projected))


def _raw_field_paths(value: Any, prefix: str = "") -> list[str]:
    """Find raw/evaluator keys recursively so nested metadata cannot leak."""

    paths: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = str(key)
            lowered = name.casefold()
            path = f"{prefix}.{name}" if prefix else name
            if lowered in RAW_KEYS or lowered.startswith("raw_"):
                paths.append(path)
            else:
                paths.extend(_raw_field_paths(child, path))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        # Scan every nested item.  A bounded raw-key scan would permit a
        # forbidden field after item 64 to escape the context firewall.
        for index, child in enumerate(value):
            paths.extend(_raw_field_paths(child, f"{prefix}[{index}]"))
    return paths


def _emit_document(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    for field in ("doctype", "html_lang", "title_shape"):
        tokens.append(_token(f"doc_{field}", _shape(value.get(field))))
    for field in ("head_count", "meta_count", "style_count", "script_count", "section_count", "repeated_element_count"):
        tokens.append(_token(f"doc_{field}", _bucket_count(value.get(field))))
    section_order = value.get("section_order")
    if isinstance(section_order, Sequence) and not isinstance(section_order, (str, bytes)):
        for index, tag in enumerate(section_order[:MAX_STRUCTURAL_ITEMS]):
            tokens.extend([_token("body_section_index", _bucket_count(index + 1)),
                           _enum_token("body_section_tag", tag, losses, axis="document_structure")])
        if len(section_order) > MAX_STRUCTURAL_ITEMS:
            losses.append({"axis": "document_structure", "kind": "section_order_overflow", "count": len(section_order) - MAX_STRUCTURAL_ITEMS})
    elements = value.get("elements")
    if isinstance(elements, Sequence) and not isinstance(elements, (str, bytes)):
        tokens.append(_token("dom_element_count", _bucket_count(len(elements))))
        for index, element in enumerate(elements[:MAX_STRUCTURAL_ITEMS]):
            if not isinstance(element, Mapping):
                losses.append({"axis": "document_structure", "kind": "element_not_mapping", "index": index})
                continue
            tokens.extend(
                [
                    _token("dom_element_index", _bucket_count(index + 1)),
                    _enum_token("dom_tag", element.get("tag"), losses, axis="document_structure"),
                    _token("dom_depth", _bucket_count(element.get("depth"))),
                    _token("dom_sibling_count", _bucket_count(element.get("sibling_count"))),
                    _enum_token("element_role", element.get("role"), losses, axis="document_structure"),
                    _enum_token("aria_role", element.get("aria_role"), losses, axis="document_structure"),
                    _token("element_id_shape", _shape(element.get("id_shape"))),
                    _token("element_class_shape", _shape(element.get("class_shape"))),
                    _token("text_shape", _shape(element.get("text_shape"))),
                    _token("text_length", _bucket_length(element.get("text_length"))),
                ]
            )
            attributes = list(element.get("attribute_presence") or [])
            for attr in attributes[:MAX_STRUCTURAL_ITEMS]:
                tokens.append(_enum_token("attribute_presence", attr, losses, axis="document_structure"))
            if len(attributes) > MAX_STRUCTURAL_ITEMS:
                losses.append({"axis": "document_structure", "kind": "bounded_attribute_overflow", "count": len(attributes) - MAX_STRUCTURAL_ITEMS})
        if len(elements) > MAX_STRUCTURAL_ITEMS:
            tokens.append(_token("dom_overflow_count", _bucket_count(len(elements) - MAX_STRUCTURAL_ITEMS)))
            losses.append({"axis": "document_structure", "kind": "bounded_overflow", "count": len(elements) - MAX_STRUCTURAL_ITEMS})
    elif type(value.get("element_count")) is int and value["element_count"] >= 0:
        # Some trusted collectors can measure total DOM size before they have
        # implemented a privacy-safe per-element projection. Preserve that
        # count without fabricating an empty element list.
        tokens.append(_token("dom_element_count", _bucket_count(value["element_count"])))
        losses.append({"axis": "document_structure", "kind": "element_details_not_observed",
            "count": value["element_count"]})
    else:
        tokens.append(_token("dom_element_count", "not_observed"))


def _emit_navigation(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    links = value.get("links")
    tokens.append(_token("nav_link_count", _bucket_count(len(links) if isinstance(links, Sequence) and not isinstance(links, (str, bytes)) else value.get("link_count"))))
    if isinstance(links, Sequence) and not isinstance(links, (str, bytes)):
        for index, link in enumerate(links[:MAX_STRUCTURAL_ITEMS]):
            if not isinstance(link, Mapping):
                losses.append({"axis": "navigation", "kind": "link_not_mapping", "index": index})
                continue
            tokens.extend(
                [
                    _token("link_index", _bucket_count(index + 1)),
                    _enum_token("link_method", link.get("method", "GET"), losses, axis="navigation"),
                    _enum_token("link_scheme_class", link.get("scheme_class", "not_observed"), losses, axis="navigation"),
                    _token("link_target_shape", _shape(link.get("target_shape"))),
                    _enum_token("link_same_origin", link.get("same_origin", "unknown"), losses, axis="navigation"),
                    _enum_token("link_query_present", link.get("query_present", "unknown"), losses, axis="navigation"),
                    _enum_token("link_fragment_present", link.get("fragment_present", "unknown"), losses, axis="navigation"),
                ]
            )
            for field, index_token, shape_token in (
                ("path_segment_shape", "link_path_segment_index", "link_path_segment_shape"),
                ("query_key_shape", "link_query_key_index", "link_query_key_shape"),
            ):
                shapes = link.get(field)
                if isinstance(shapes, Sequence) and not isinstance(shapes, (str, bytes)):
                    tokens.append(_token("link_path_segment_count" if field == "path_segment_shape" else "link_query_key_count",
                                         _bucket_count(len(shapes))))
                    for shape_index, shape in enumerate(shapes[:128]):
                        tokens.extend([_token(index_token, _bucket_count(shape_index + 1)),
                                       _token(shape_token, _shape(shape))])
                    if len(shapes) > 128:
                        losses.append({"axis": "navigation", "kind": f"{field}_overflow", "count": len(shapes) - 128})
                else:
                    losses.append({"axis": "navigation", "kind": f"{field}_not_observed"})
        if len(links) > MAX_STRUCTURAL_ITEMS:
            losses.append({"axis": "navigation", "kind": "bounded_overflow", "count": len(links) - MAX_STRUCTURAL_ITEMS})
    for field in ("path_segment_count", "query_key_count", "form_action_shape"):
        tokens.append(_token(f"nav_{field}", _bucket_count(value.get(field)) if field.endswith("count") else _shape(value.get(field))))
    for field, index_token, shape_token in (
        ("path_segment_shape", "page_path_segment_index", "page_path_segment_shape"),
        ("query_key_shape", "page_query_key_index", "page_query_key_shape"),
    ):
        shapes = value.get(field)
        if isinstance(shapes, Sequence) and not isinstance(shapes, (str, bytes)):
            for shape_index, shape in enumerate(shapes[:128]):
                tokens.extend([_token(index_token, _bucket_count(shape_index + 1)),
                               _token(shape_token, _shape(shape))])
            if len(shapes) > 128:
                losses.append({"axis": "navigation", "kind": f"{field}_overflow", "count": len(shapes) - 128})


def _emit_request(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    tokens.extend(
        [
            _enum_token("request_method", value.get("method"), losses, axis="request_transport"),
            _enum_token("request_placement", value.get("placement"), losses, axis="request_transport"),
            _enum_token("request_content_type", value.get("content_type_class"), losses, axis="request_transport"),
            _enum_token("request_encoding_chain", value.get("encoding_chain"), losses, axis="request_transport"),
            _enum_token("request_charset", value.get("charset_class"), losses, axis="request_transport"),
            _enum_token("request_parameter_projection_state", value.get("parameter_projection_state", "not_observed"), losses, axis="request_transport"),
            _enum_token("request_parameters_truncated", value.get("parameters_truncated", False), losses, axis="request_transport"),
            _token("request_body_shape", _shape(value.get("body_shape"))),
            _token("request_query_count", _bucket_count(value.get("query_count"))),
            _token("request_form_count", _bucket_count(value.get("form_count"))),
            _token("request_json_count", _bucket_count(value.get("json_field_count"))),
            _token("request_multipart_count", _bucket_count(value.get("multipart_part_count"))),
            _enum_token("request_header_presence", value.get("header_presence_class"), losses, axis="request_transport"),
            _enum_token("request_cookie_presence", value.get("cookie_presence_class"), losses, axis="request_transport"),
            _enum_token("request_csrf_presence", value.get("csrf_presence_class"), losses, axis="request_transport"),
            _token("request_content_length", _bucket_length(value.get("content_length"))),
        ]
    )
    parameters = value.get("parameters")
    if isinstance(parameters, Sequence) and not isinstance(parameters, (str, bytes)):
        for index, parameter in enumerate(parameters[:MAX_STRUCTURAL_ITEMS]):
            if not isinstance(parameter, Mapping):
                losses.append({"axis": "request_transport", "kind": "parameter_not_mapping", "index": index})
                continue
            tokens.extend(
                [
                    _token("param_index", _bucket_count(index + 1)),
                    _enum_token("param_role", parameter.get("role"), losses, axis="request_transport"),
                    _enum_token("param_placement", parameter.get("placement"), losses, axis="request_transport"),
                    _token("param_name_shape", _shape(parameter.get("name_shape"))),
                    _enum_token("param_value_type", parameter.get("value_type"), losses, axis="request_transport"),
                    _enum_token("param_presence", parameter.get("presence"), losses, axis="request_transport"),
                    _token("param_order", _bucket_count(parameter.get("order", index + 1))),
                ]
            )
        if len(parameters) > MAX_STRUCTURAL_ITEMS:
            losses.append({"axis": "request_transport", "kind": "bounded_overflow", "count": len(parameters) - MAX_STRUCTURAL_ITEMS})


def _emit_response(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    for field, key in (("status_class", "response_status_class"),
                       ("content_type_class", "response_content_type_class"),
                       ("connection_outcome", "response_connection_outcome")):
        tokens.append(_enum_token(key, value.get(field), losses, axis="response_transport"))
    for field in ("body_length", "redirect_hop_count"):
        tokens.append(_token(f"response_{field}", _bucket_length(value.get(field)) if field == "body_length" else _bucket_count(value.get(field))))
    for field in ("body_shape", "charset_class", "header_presence_class", "cache_shape", "redirect_location_class", "redirect_chain_shape"):
        if field in {"body_shape", "redirect_chain_shape"}:
            tokens.append(_token(f"response_{field}", _shape(value.get(field))))
        else:
            key = {
                "charset_class": "response_charset_class",
                "header_presence_class": "response_header_presence_class",
                "cache_shape": "response_cache_shape",
                "redirect_location_class": "response_redirect_location_class",
            }[field]
            tokens.append(_enum_token(key, value.get(field), losses, axis="response_transport"))


def _emit_javascript(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    for field in ("script_count", "event_handler_count", "fetch_count", "xhr_count", "ast_node_count"):
        tokens.append(_token(f"js_{field}", _bucket_count(value.get(field))))
    for field in ("script_kind", "module_presence", "inline_external_class", "source_category", "sink_category", "syntax_shape", "dynamic_code_presence", "storage_api_presence"):
        tokens.append(_enum_token(f"js_{field}", value.get(field), losses, axis="javascript_surface"))
    for field in ("fetch_method", "xhr_method"):
        tokens.append(_enum_token(f"js_{field}", value.get(field), losses, axis="javascript_surface"))
    for field in ("fetch_target_shape", "xhr_target_shape"):
        tokens.append(_token(f"js_{field}", _shape(value.get(field))))
    events = list(value.get("event_handler_kinds") or [])
    for event in events[:MAX_STRUCTURAL_ITEMS]:
        tokens.append(_enum_token("js_event", event, losses, axis="javascript_surface"))
    if len(events) > MAX_STRUCTURAL_ITEMS:
        losses.append({"axis": "javascript_surface", "kind": "bounded_event_overflow", "count": len(events) - MAX_STRUCTURAL_ITEMS})


def _emit_failure(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    for field in ("failure_class", "failure_stage", "error_shape", "parse_error_class", "encoding_error_class", "redirect_error_class", "blocked_reason_class", "environment_failure_class", "previous_action", "next_action", "repair_delta_axis", "repair_outcome"):
        tokens.append(_enum_token(f"failure_{field}", value.get(field), losses, axis="failure_feedback"))
    tokens.append(_token("failure_timeout", _bucket_length(value.get("timeout_ms"))))


def _emit_belief(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    for field in ("observation_presence", "observation_delta_axis", "belief_prior_bucket", "belief_posterior_bucket", "belief_delta_axis", "history_action", "typed_available", "evidence_present", "negative_control", "fresh_reset", "replay_ready", "reference_present", "candidate_present", "step_budget", "evidence_hash_present"):
        tokens.append(_enum_token(f"belief_{field}", value.get(field), losses, axis="belief_and_replay"))
    # PG-343 role/step binding is optional for legacy observations but
    # mandatory for new target-conditioned collection.  These are bounded
    # process symbols, not evaluator answers or probe literals.
    if "probe_role" in value:
        tokens.append(_enum_token("belief_probe_role", value.get("probe_role"), losses, axis="belief_and_replay"))
    if "process_step" in value:
        tokens.append(_enum_token("belief_process_step", value.get("process_step"), losses, axis="belief_and_replay"))
    for field in ("history_length", "probe_count"):
        tokens.append(_token(f"belief_{field}", _bucket_count(value.get(field))))


def _emit_browser_http_history(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    """Emit bounded, paired request/response facts from same-task passive history.

    This is deliberately separate from the current-page source axes: task
    membership does not establish that a request was initiated by a particular
    script or source capture. The scope token makes that limit model-visible.
    """
    events = value.get("events")
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        losses.append({"axis": "browser_http_history", "kind": "events_not_observed"})
        return
    if len(events) > 20:
        losses.append({"axis": "browser_http_history", "kind": "event_overflow", "count": len(events) - 20})
    for index, event in enumerate(events[:20]):
        if not isinstance(event, Mapping):
            losses.append({"axis": "browser_http_history", "kind": "event_not_mapping", "index": index})
            continue
        tokens.extend([
            _token("http_event_boundary", "begin"),
            _token("http_event_index", f"i{index + 1:02d}"),
            _enum_token("browser_http_history_field_method", event.get("method"), losses, axis="browser_http_history"),
            _enum_token("browser_http_history_field_resource_type", event.get("resource_type"), losses, axis="browser_http_history"),
            _enum_token("browser_http_history_field_status_class", event.get("status_class"), losses, axis="browser_http_history"),
            _enum_token("browser_http_history_field_page_binding", event.get("page_binding"), losses, axis="browser_http_history"),
            _enum_token("browser_http_history_field_response_page_binding", event.get("response_page_binding"), losses, axis="browser_http_history"),
            _enum_token("browser_http_history_field_form_submission_binding", event.get("form_submission_binding"), losses, axis="browser_http_history"),
            _token("browser_http_history_field_query_key_count", _bucket_count(event.get("query_key_count"))),
            _token("browser_http_history_field_omitted_query_key_count", _bucket_count(event.get("omitted_query_key_count"))),
            _enum_token("browser_http_history_field_response_state", event.get("response_state"), losses, axis="browser_http_history"),
            _enum_token("browser_http_history_field_content_type_class", event.get("content_type_class"), losses, axis="browser_http_history"),
            _enum_token("browser_http_history_field_declared_length_bucket", event.get("declared_length_bucket"), losses, axis="browser_http_history"),
            _token("browser_http_history_field_redirect_count", _bucket_count(event.get("redirect_count"))),
        ])
        request_shape = event.get("request_shape")
        if not isinstance(request_shape, Mapping):
            request_state = "not_observed"
            request_media_type = "not_observed"
            request_body_shape = "not_observed"
            request_item_count = "not_observed"
            request_body_length = "not_observed"
            request_encoding = "not_observed"
            request_parameter_state = "not_observed"
        elif request_shape.get("state") == "invalid":
            request_state = "invalid"
            request_media_type = "unknown"
            request_body_shape = "invalid"
            request_item_count = "unknown"
            request_body_length = "unknown"
            request_encoding = "unknown"
            request_parameter_state = "not_observed"
        else:
            request_state = request_shape.get("state")
            request_media_type = request_shape.get("media_type_class")
            request_body_shape = request_shape.get("body_shape")
            request_item_count = request_shape.get("item_count_bucket")
            request_body_length = request_shape.get("body_length_bucket")
            request_encoding = request_shape.get("encoding_chain")
            request_parameter_state = request_shape.get("parameter_projection_state")
        error_class = event.get("transport_error_class")
        if error_class is None:
            error_class = "unknown" if event.get("status_class") == "transport" else "not_observed"
        tokens.extend([
            _enum_token("browser_http_history_field_request_shape_state", request_state, losses, axis="browser_http_history", output_key="http_event_request_shape_state"),
            _enum_token("browser_http_history_field_request_media_type_class", request_media_type, losses, axis="browser_http_history", output_key="http_event_request_media_type_class"),
            _enum_token("browser_http_history_field_request_body_shape", request_body_shape, losses, axis="browser_http_history", output_key="http_event_request_body_shape"),
            _enum_token("browser_http_history_field_request_item_count_bucket", request_item_count, losses, axis="browser_http_history", output_key="http_event_request_item_count_bucket"),
            _enum_token("browser_http_history_field_request_body_length_bucket", request_body_length, losses, axis="browser_http_history", output_key="http_event_request_body_length_bucket"),
            _enum_token("browser_http_history_field_request_encoding_chain", request_encoding, losses, axis="browser_http_history", output_key="http_event_request_encoding_chain"),
            _enum_token("browser_http_history_field_request_parameter_projection_state", request_parameter_state, losses, axis="browser_http_history", output_key="http_event_request_parameter_projection_state"),
            _enum_token("browser_http_history_field_transport_error_class", error_class, losses, axis="browser_http_history", output_key="http_event_transport_error_class"),
        ])
        query_shapes = event.get("query_key_shapes")
        if isinstance(query_shapes, Sequence) and not isinstance(query_shapes, (str, bytes)):
            for shape in query_shapes[:8]:
                tokens.append(_token("browser_http_history_field_query_key_shape", _shape(shape)))
            if len(query_shapes) > 8:
                losses.append({"axis": "browser_http_history", "kind": "query_key_shape_overflow",
                    "index": index, "count": len(query_shapes) - 8})
        redirect_statuses = event.get("redirect_statuses")
        if isinstance(redirect_statuses, Sequence) and not isinstance(redirect_statuses, (str, bytes)):
            for status in redirect_statuses[:10]:
                if type(status) is int and 300 <= status <= 399:
                    tokens.append(_enum_token("browser_http_history_field_redirect_status_code", status, losses, axis="browser_http_history"))
                else:
                    losses.append({"axis": "browser_http_history", "kind": "invalid_redirect_status",
                        "index": index})
            if len(redirect_statuses) > 10:
                losses.append({"axis": "browser_http_history", "kind": "redirect_status_overflow",
                    "index": index, "count": len(redirect_statuses) - 10})
        tokens.append(_token("http_event_boundary", "end"))


_BROWSER_ACTION_VALUES = {
    "event_type": {"click", "input", "change", "submit"},
    "target_tag": {"a", "button", "form", "input", "select", "summary", "textarea", "other"},
    "semantic_role": {"button", "checkbox", "combobox", "form", "link", "listbox", "menuitem",
        "option", "radio", "searchbox", "switch", "textbox", "other"},
    "control_type": {"button", "checkbox", "color", "date", "datetime_local", "email", "file",
        "hidden", "image", "month", "number", "password", "radio", "range", "reset", "search",
        "select_multiple", "select_one", "submit", "tel", "text", "textarea", "time", "url",
        "week", "not_applicable", "other"},
    "control_state": {"checked", "empty", "nonempty", "not_applicable", "not_observed", "unchecked"},
    "form_method": {"dialog", "get", "not_applicable", "other", "post"},
    "same_origin_form": {"no", "not_applicable", "unknown", "yes"},
    "input_kind": {"delete", "format", "history", "insert", "not_applicable", "other", "replace"},
    "page_binding": {"same_task_unbound", "current_source_capture", "other_source_capture", "unknown"},
}

_AXIS_NAMES = frozenset(STATIC_AXIS_ORDER)
_ACTION_VALUES = frozenset({
    "none", "observe", "baseline_observe", "candidate_request", "reference_request", "negative_request",
    "baseline_request", "candidate_probe", "submit_form", "prior_action_recorded", "ask", "probe", "failure", "repair", "replay", "preflight",
    "request", "navigate", "click", "input", "change", "submit", "unknown", "not_observed", "other",
})
_DELTA_AXIS_VALUES = frozenset({
    *_AXIS_NAMES, "response_shape", "redirect_shape", "request_shape", "dom_shape", "source_surface",
    "parameter_role", "encoding_chain", "belief_state", "none", "unknown", "not_observed", "other", "mixed",
})
_PRESENCE_VALUES = frozenset({"present", "absent", "unknown", "not_observed", "partial", "mixed", "other"})
_ROLE_VALUES = _ROLE_VALUES | frozenset({"other"})

TOKEN_ENUM_DOMAINS: dict[str, frozenset[str]] = {
    "body_section_tag": SAFE_TAGS | frozenset({"unknown", "not_observed"}),
    "dom_tag": SAFE_TAGS | frozenset({"unknown", "not_observed"}),
    "element_role": _ROLE_HINT_VALUES | _ROLE_VALUES | SAFE_TAGS | frozenset({"static", "generic", "unknown"}),
    "aria_role": _ROLE_HINT_VALUES | frozenset({"unknown"}),
    "attribute_presence": _ATTRIBUTE_VALUES,
    "link_method": _METHOD_VALUES,
    "link_scheme_class": frozenset({"http", "https", "javascript", "data", "mailto", "tel", "protocol_relative", "relative", "other_scheme", "other", "unknown", "not_observed", "mixed", "empty"}),
    "link_same_origin": frozenset({"yes", "no", "unknown", "not_observed", "other", "true", "false"}),
    "link_query_present": frozenset({"present", "absent", "unknown", "not_observed"}),
    "link_fragment_present": frozenset({"present", "absent", "unknown", "not_observed"}),
    "request_method": _METHOD_VALUES,
    "request_placement": frozenset({"query", "body", "form", "surface", "path", "none", "unknown", "not_observed", "other"}),
    "request_content_type": _CONTENT_CLASS_VALUES,
    "request_encoding_chain": _ENCODING_VALUES,
    "request_charset": _CHARSET_VALUES,
    "request_parameter_projection_state": frozenset({"observed", "partial", "not_observed", "unknown"}),
    "request_parameters_truncated": frozenset({"true", "false", "unknown", "not_observed"}),
    "request_header_presence": frozenset({"basic", "present", "absent", "unknown", "not_observed", "partial", "other"}),
    "request_cookie_presence": _PRESENCE_VALUES,
    "request_csrf_presence": _PRESENCE_VALUES,
    "param_role": _ROLE_VALUES,
    "param_placement": frozenset({"query", "body", "surface", "unknown", "not_observed", "other"}),
    "param_value_type": _PARAM_VALUE_TYPES,
    "param_presence": frozenset({"present", "absent", "unknown", "not_observed", "surface_observed"}),
    "response_status_class": _STATUS_VALUES,
    "response_content_type_class": _CONTENT_CLASS_VALUES,
    "response_connection_outcome": frozenset({"complete", "received", "transport_error", "unknown", "not_observed", "other"}),
    "response_charset_class": _CHARSET_VALUES,
    "response_header_presence_class": frozenset({"basic", "present", "absent", "unknown", "not_observed", "partial", "other"}),
    "response_cache_shape": frozenset({"private", "public", "no_store", "no_cache", "present", "absent", "none", "unknown", "not_observed", "other"}),
    "response_redirect_location_class": frozenset({"same_origin", "cross_origin", "present", "absent", "none", "unknown", "not_observed", "other"}),
    "js_script_kind": frozenset({"classic", "module", "none", "other", "unknown", "not_observed"}),
    "js_module_presence": _PRESENCE_VALUES,
    "js_inline_external_class": frozenset({"inline", "external", "mixed", "none", "unknown", "not_observed", "other"}),
    "js_source_category": frozenset({"none", "unknown", "dom_or_location_input", "dom_input", "input", "other", "not_observed"}),
    "js_sink_category": frozenset({
        "none", "unknown", "mixed", "other", "not_observed", "dom_markup_write", "dom_text_write",
        "prototype_member_write", "dom_markup_call", "document_markup_call", "dynamic_code_call",
        "dynamic_function_constructor", "dom_markup_member", "dom_text_member", "dom_update_or_dynamic_code",
    }),
    "js_syntax_shape": frozenset({"parsed_ast", "structured", "empty", "partial_parsed_ast", "statement_or_call", "unknown", "not_observed", "other"}),
    "js_parser_error_class": frozenset({"none", "parse_error", "analysis_unavailable", "unknown", "not_observed", "other"}),
    "js_ast_node_shape": frozenset({"zero_nodes", "small_ast", "medium_ast", "large_ast", *SHAPE_VALUES}),
    "js_dynamic_code_presence": _PRESENCE_VALUES,
    "js_storage_api_presence": _PRESENCE_VALUES,
    "js_fetch_method": _METHOD_VALUES | frozenset({"absent", "unknown", "not_observed"}),
    "js_xhr_method": _METHOD_VALUES | frozenset({"absent", "unknown", "not_observed"}),
    "js_event": frozenset({
        "click", "change", "input", "submit", "load", "error", "keydown", "keyup", "keypress", "mousedown",
        "mouseup", "mousemove", "mouseover", "mouseout", "focus", "blur", "focusin", "focusout", "scroll",
        "touchstart", "touchend", "pointerdown", "pointerup", "listener_registration", "other", "unknown", "not_observed",
    }),
    "failure_failure_class": frozenset({"none", "transport", "parse", "parse_error", "response_shape_mismatch", "blocked", "timeout", "rejected", "environment", "worker", "unknown", "not_observed", "other"}),
    "failure_failure_stage": frozenset({"none", "preflight", "baseline", "request", "response", "parse", "probe", "failure", "repair", "replay", "teardown", "dom_form_submit", "unknown", "not_observed", "other"}),
    "failure_error_shape": SHAPE_VALUES | frozenset({"timeout", "connection", "tls", "parse", "encoding", "invalid_response", "unknown", "other"}),
    "failure_parse_error_class": frozenset({"none", "parse_error", "analysis_unavailable", "unknown", "not_observed", "other"}),
    "failure_encoding_error_class": frozenset({"none", "invalid_encoding", "unsupported_encoding", "unknown", "not_observed", "other"}),
    "failure_redirect_error_class": frozenset({"none", "blocked", "loop", "cross_origin", "invalid", "unknown", "not_observed", "other"}),
    "failure_blocked_reason_class": frozenset({"none", "not_allowlisted", "scope_mismatch", "network_blocked", "permission_denied", "capacity_limit", "unsupported_origin", "unknown", "not_observed", "other"}),
    "failure_environment_failure_class": frozenset({"none", "timeout", "connection_error", "docker_unavailable", "browser_unavailable", "worker_failed", "unknown", "not_observed", "other"}),
    "failure_previous_action": _ACTION_VALUES,
    "failure_next_action": _ACTION_VALUES,
    "failure_repair_delta_axis": _DELTA_AXIS_VALUES,
    "failure_repair_outcome": frozenset({"not_applicable", "improved", "unchanged", "worse", "resolved", "unresolved", "abstain", "unknown", "not_observed", "other"}),
    "belief_observation_presence": _PRESENCE_VALUES,
    "belief_observation_delta_axis": _DELTA_AXIS_VALUES,
    "belief_prior_bucket": frozenset({"low", "mid", "high", "unknown", "not_observed"}),
    "belief_posterior_bucket": frozenset({"low", "mid", "high", "unknown", "not_observed"}),
    "belief_delta_axis": _DELTA_AXIS_VALUES,
    "belief_history_action": _ACTION_VALUES,
    "belief_typed_available": _PRESENCE_VALUES,
    "belief_evidence_present": _PRESENCE_VALUES,
    "belief_negative_control": _PRESENCE_VALUES,
    "belief_fresh_reset": _PRESENCE_VALUES,
    "belief_replay_ready": _PRESENCE_VALUES,
    "belief_reference_present": _PRESENCE_VALUES,
    "belief_candidate_present": _PRESENCE_VALUES,
    "belief_step_budget": frozenset({*(str(value) for value in range(501)), "unknown", "not_observed"}),
    "belief_evidence_hash_present": _PRESENCE_VALUES,
    "belief_probe_role": frozenset({"candidate", "reference", "negative", "replay", "unknown", "not_observed"}),
    "belief_process_step": frozenset({"preflight", "baseline", "probe", "failure", "repair", "replay", "unknown", "not_observed"}),
    "browser_http_history_field_method": _METHOD_VALUES,
    "browser_http_history_field_resource_type": frozenset({"document", "stylesheet", "image", "media", "font", "script", "texttrack", "xhr", "fetch", "eventsource", "websocket", "manifest", "other", "unknown", "not_observed"}),
    "browser_http_history_field_status_class": _STATUS_VALUES,
    "browser_http_history_field_page_binding": frozenset({"same_task_unbound", "current_source_capture", "other_source_capture", "unknown", "not_observed"}),
    "browser_http_history_field_response_page_binding": frozenset({"same_task_unbound", "current_source_capture", "other_source_capture", "unknown", "not_observed"}),
    "browser_http_history_field_form_submission_binding": frozenset({"matched_unique", "ambiguous", "not_observed", "invalid", "unknown"}),
    "browser_http_history_field_response_state": frozenset({"observed", "partial", "not_observed", "unknown"}),
    "browser_http_history_field_content_type_class": _CONTENT_CLASS_VALUES,
    "browser_http_history_field_declared_length_bucket": frozenset({"0_255", "256_1023", "1024_4095", "4096_16383", "16384_plus", "unknown", "not_observed"}),
    "browser_http_history_field_request_shape_state": frozenset({"observed", "not_observed", "invalid", "unknown"}),
    "browser_http_history_field_request_media_type_class": HTTP_REQUEST_MEDIA_TYPES,
    "browser_http_history_field_request_body_shape": HTTP_REQUEST_BODY_SHAPES,
    "browser_http_history_field_request_item_count_bucket": HTTP_REQUEST_COUNT_BUCKETS,
    "browser_http_history_field_request_body_length_bucket": HTTP_REQUEST_LENGTH_BUCKETS,
    "browser_http_history_field_request_encoding_chain": frozenset({"none", "url_percent", "form_urlencoded", "json_utf8", "multipart", "mixed", "unknown", "not_observed"}),
    "browser_http_history_field_request_parameter_projection_state": frozenset({"observed", "partial", "not_observed", "unknown"}),
    "browser_http_history_field_transport_error_class": HTTP_TRANSPORT_ERROR_CLASSES,
    "browser_http_history_field_query_key_shape": SHAPE_VALUES,
    "browser_http_history_field_redirect_status_code": frozenset({*(str(value) for value in range(300, 400)), "unknown", "not_observed"}),
    "browser_http_history_field_truncated": frozenset({"true", "false", "unknown", "not_observed"}),
    "browser_http_history_field_window_truncated": frozenset({"true", "false", "unknown", "not_observed"}),
    "browser_action_history_field_truncated": frozenset({"true", "false", "unknown", "not_observed"}),
    "browser_action_history_field_window_truncated": frozenset({"true", "false", "unknown", "not_observed"}),
    "http_event_request_shape_state": frozenset({"observed", "not_observed", "invalid", "unknown"}),
    "http_event_request_media_type_class": HTTP_REQUEST_MEDIA_TYPES,
    "http_event_request_body_shape": HTTP_REQUEST_BODY_SHAPES,
    "http_event_request_item_count_bucket": HTTP_REQUEST_COUNT_BUCKETS,
    "http_event_request_body_length_bucket": HTTP_REQUEST_LENGTH_BUCKETS,
    "http_event_request_encoding_chain": frozenset({"none", "url_percent", "form_urlencoded", "json_utf8", "multipart", "mixed", "unknown", "not_observed"}),
    "http_event_request_parameter_projection_state": frozenset({"observed", "partial", "not_observed", "unknown"}),
    "http_event_transport_error_class": HTTP_TRANSPORT_ERROR_CLASSES,
    "browser_action_history_field_state": frozenset({"observed", "not_observed", "unknown"}),
    **{
        f"browser_action_history_field_{field}": frozenset({str(value).casefold().replace("-", "_") for value in values}) |
            frozenset({"unknown", "not_observed"})
        for field, values in _BROWSER_ACTION_VALUES.items()
    },
}

_FIELD_ENUM_TOKEN_KEYS: dict[tuple[str, str], str] = {
    ("document_structure", "doctype"): "declared_doctype",
    ("document_structure", "dom_tag"): "dom_tag",
    ("document_structure", "element_role"): "element_role",
    ("document_structure", "aria_role"): "aria_role",
    ("document_structure", "attribute_presence"): "attribute_presence",
    ("navigation", "link_method"): "link_method",
    ("navigation", "link_scheme_class"): "link_scheme_class",
    ("navigation", "same_origin_bucket"): "link_same_origin",
    ("navigation", "query_present"): "link_query_present",
    ("navigation", "fragment_present"): "link_fragment_present",
    ("navigation", "navigation_event"): "navigation_event",
    ("request_transport", "method"): "request_method",
    ("request_transport", "placement"): "request_placement",
    ("request_transport", "content_type_class"): "request_content_type",
    ("request_transport", "parameter_role"): "param_role",
    ("request_transport", "parameter_value_type"): "param_value_type",
    ("request_transport", "parameter_presence"): "param_presence",
    ("request_transport", "parameter_placement"): "param_placement",
    ("request_transport", "parameter_projection_state"): "request_parameter_projection_state",
    ("request_transport", "parameters_truncated"): "request_parameters_truncated",
    ("request_transport", "header_presence_class"): "request_header_presence",
    ("request_transport", "cookie_presence_class"): "request_cookie_presence",
    ("request_transport", "csrf_presence_class"): "request_csrf_presence",
    ("request_transport", "encoding_chain"): "request_encoding_chain",
    ("request_transport", "charset_class"): "request_charset",
    ("response_transport", "status_class"): "response_status_class",
    ("response_transport", "content_type_class"): "response_content_type_class",
    ("response_transport", "charset_class"): "response_charset_class",
    ("response_transport", "header_presence_class"): "response_header_presence_class",
    ("response_transport", "cache_shape"): "response_cache_shape",
    ("response_transport", "redirect_location_class"): "response_redirect_location_class",
    ("response_transport", "connection_outcome"): "response_connection_outcome",
    ("response_transport", "csp_script_policy_class"): "response_csp_script_policy_class",
    ("javascript_surface", "script_kind"): "js_script_kind",
    ("javascript_surface", "module_presence"): "js_module_presence",
    ("javascript_surface", "inline_external_class"): "js_inline_external_class",
    ("javascript_surface", "event_handler_kind"): "js_event",
    ("javascript_surface", "fetch_method"): "js_fetch_method",
    ("javascript_surface", "xhr_method"): "js_xhr_method",
    ("javascript_surface", "source_category"): "js_source_category",
    ("javascript_surface", "sink_category"): "js_sink_category",
    ("javascript_surface", "parser_error_class"): "js_parser_error_class",
    ("javascript_surface", "syntax_shape"): "js_syntax_shape",
    ("javascript_surface", "ast_node_shape"): "js_ast_node_shape",
    ("javascript_surface", "dynamic_code_presence"): "js_dynamic_code_presence",
    ("javascript_surface", "storage_api_presence"): "js_storage_api_presence",
    ("javascript_surface", "source_coverage_class"): "js_source_coverage_class",
    ("javascript_surface", "cpg_coverage_class"): "js_cpg_coverage_class",
    ("failure_feedback", "failure_class"): "failure_failure_class",
    ("failure_feedback", "failure_stage"): "failure_failure_stage",
    ("failure_feedback", "error_shape"): "failure_error_shape",
    ("failure_feedback", "parse_error_class"): "failure_parse_error_class",
    ("failure_feedback", "encoding_error_class"): "failure_encoding_error_class",
    ("failure_feedback", "redirect_error_class"): "failure_redirect_error_class",
    ("failure_feedback", "blocked_reason_class"): "failure_blocked_reason_class",
    ("failure_feedback", "environment_failure_class"): "failure_environment_failure_class",
    ("failure_feedback", "previous_action"): "failure_previous_action",
    ("failure_feedback", "next_action"): "failure_next_action",
    ("failure_feedback", "repair_delta_axis"): "failure_repair_delta_axis",
    ("failure_feedback", "repair_outcome"): "failure_repair_outcome",
    ("belief_and_replay", "observation_presence"): "belief_observation_presence",
    ("belief_and_replay", "observation_delta_axis"): "belief_observation_delta_axis",
    ("belief_and_replay", "belief_prior_bucket"): "belief_prior_bucket",
    ("belief_and_replay", "belief_posterior_bucket"): "belief_posterior_bucket",
    ("belief_and_replay", "belief_delta_axis"): "belief_delta_axis",
    ("belief_and_replay", "history_action"): "belief_history_action",
    ("belief_and_replay", "typed_available"): "belief_typed_available",
    ("belief_and_replay", "evidence_present"): "belief_evidence_present",
    ("belief_and_replay", "negative_control"): "belief_negative_control",
    ("belief_and_replay", "fresh_reset"): "belief_fresh_reset",
    ("belief_and_replay", "replay_ready"): "belief_replay_ready",
    ("belief_and_replay", "reference_present"): "belief_reference_present",
    ("belief_and_replay", "candidate_present"): "belief_candidate_present",
    ("belief_and_replay", "step_budget"): "belief_step_budget",
    ("belief_and_replay", "evidence_hash_present"): "belief_evidence_hash_present",
    ("browser_http_history", "observation_scope"): "browser_http_history_field_observation_scope",
    ("browser_http_history", "page_binding"): "browser_http_history_field_page_binding",
    ("browser_http_history", "response_page_binding"): "browser_http_history_field_response_page_binding",
    ("browser_http_history", "method"): "browser_http_history_field_method",
    ("browser_http_history", "resource_type"): "browser_http_history_field_resource_type",
    ("browser_http_history", "status_class"): "browser_http_history_field_status_class",
    ("browser_http_history", "response_state"): "browser_http_history_field_response_state",
    ("browser_http_history", "content_type_class"): "browser_http_history_field_content_type_class",
    ("browser_http_history", "declared_length_bucket"): "browser_http_history_field_declared_length_bucket",
    ("browser_http_history", "request_shape_state"): "browser_http_summary_request_shape_state",
    ("browser_http_history", "request_media_type_class"): "browser_http_summary_request_media_type_class",
    ("browser_http_history", "request_body_shape"): "browser_http_summary_request_body_shape",
    ("browser_http_history", "request_item_count_bucket"): "browser_http_summary_request_item_count_bucket",
    ("browser_http_history", "request_body_length_bucket"): "browser_http_summary_request_body_length_bucket",
    ("browser_http_history", "request_encoding_chain"): "browser_http_summary_request_encoding_chain",
    ("browser_http_history", "request_parameter_projection_state"): "browser_http_summary_request_parameter_projection_state",
    ("browser_http_history", "transport_error_class"): "browser_http_history_field_transport_error_class",
    ("browser_http_history", "query_key_shape"): "browser_http_history_field_query_key_shape",
    ("browser_http_history", "redirect_status_code"): "browser_http_history_field_redirect_status_code",
    ("browser_http_history", "truncated"): "browser_http_history_field_truncated",
    ("browser_http_history", "window_truncated"): "browser_http_history_field_window_truncated",
    ("browser_http_history", "form_submission_binding"): "browser_http_history_field_form_submission_binding",
    ("browser_action_history", "state"): "browser_action_history_field_state",
    ("browser_action_history", "truncated"): "browser_action_history_field_truncated",
    ("browser_action_history", "window_truncated"): "browser_action_history_field_window_truncated",
    **{("browser_action_history", field): f"browser_action_history_field_{field}" for field in _BROWSER_ACTION_VALUES},
}
TOKEN_ENUM_DOMAINS["declared_doctype"] = frozenset({"html", "other", "unknown", "not_observed"})
TOKEN_ENUM_DOMAINS["navigation_event"] = frozenset({"initial_load", "page_load", "same_document", "form_submit_result", "user_navigation", "form_submit", "script_navigation", "back_forward", "other", "unknown", "not_observed"})
TOKEN_ENUM_DOMAINS["response_csp_script_policy_class"] = frozenset({"absent", "no_script_directive", "unsafe_inline_present", "script_src_restricted", "unknown", "not_observed", "other"})
TOKEN_ENUM_DOMAINS["js_source_coverage_class"] = frozenset({"complete", "partial", "no_script_elements", "unknown", "not_observed", "other"})
TOKEN_ENUM_DOMAINS["js_cpg_coverage_class"] = frozenset({"complete", "partial", "unavailable", "not_applicable", "unknown", "not_observed", "other"})
TOKEN_ENUM_DOMAINS["browser_http_history_field_observation_scope"] = frozenset({"same_task_passive_http_history_unbound_from_source_capture", "same_task_unbound", "same_task_with_page_bindings", "current_source_capture", "unknown", "not_observed", "other"})
TOKEN_ENUM_DOMAINS["browser_http_history_field_observation_scope"] |= frozenset({"no_task_http_events"})
TOKEN_ENUM_DOMAINS["browser_http_history_field_redirect_status_code"] = frozenset({*(str(value) for value in range(300, 400)), "unknown", "not_observed"})
TOKEN_ENUM_DOMAINS["belief_belief_prior_bucket"] = TOKEN_ENUM_DOMAINS["belief_prior_bucket"]
TOKEN_ENUM_DOMAINS["belief_belief_posterior_bucket"] = TOKEN_ENUM_DOMAINS["belief_posterior_bucket"]
TOKEN_ENUM_DOMAINS["belief_belief_delta_axis"] = TOKEN_ENUM_DOMAINS["belief_delta_axis"]
for _field in (
    "request_shape_state", "request_media_type_class", "request_body_shape", "request_item_count_bucket",
    "request_body_length_bucket", "request_encoding_chain", "request_parameter_projection_state",
):
    TOKEN_ENUM_DOMAINS[f"browser_http_summary_{_field}"] = frozenset({"observed", "unknown", "not_observed", "invalid"})
TOKEN_ENUM_DOMAINS["browser_http_summary_request_item_count_bucket"] |= HTTP_REQUEST_COUNT_BUCKETS
TOKEN_ENUM_DOMAINS["browser_http_summary_request_body_length_bucket"] |= HTTP_REQUEST_LENGTH_BUCKETS | frozenset({"0"})
TOKEN_ENUM_DOMAINS["belief_step_budget"] |= frozenset({"present", "absent"})
TOKEN_ENUM_DOMAINS["belief_belief_step_budget"] = TOKEN_ENUM_DOMAINS["belief_step_budget"]
# Missing fields are explicit states in several older-but-still-valid collector
# contracts. Keep those tokens finite without preserving any new literal value.
for _domain_key, _domain_values in tuple(TOKEN_ENUM_DOMAINS.items()):
    TOKEN_ENUM_DOMAINS[_domain_key] = frozenset(_domain_values) | frozenset({"unknown", "not_observed", "absent"})


def _enum_value_for_domain(
    key: str | None, value: Any, losses: list[dict[str, Any]], *, axis: str, field: str
) -> str:
    if key is None or key not in TOKEN_ENUM_DOMAINS:
        losses.append({"axis": axis, "kind": "undeclared_enum_field", "field": field})
        return "unknown"
    allowed = TOKEN_ENUM_DOMAINS[key]
    normalized = str(value if value is not None else "unknown").strip().casefold().replace("-", "_").replace(" ", "_")
    if field == "same_origin_bucket" and normalized in {"0", "false"}:
        normalized = "no"
    elif field == "same_origin_bucket" and normalized in {"1", "true"}:
        normalized = "yes"
    elif key == "link_same_origin" and normalized in {"true", "false"}:
        normalized = "yes" if normalized == "true" else "no"
    elif key in {"link_query_present", "link_fragment_present"} and normalized in {"true", "false"}:
        normalized = "present" if normalized == "true" else "absent"
    if key == "attribute_presence":
        if normalized.startswith("on") and len(normalized) > 2:
            normalized = "event_handler"
        elif normalized.startswith("data_"):
            normalized = "data_attribute"
    if normalized not in allowed:
        losses.append({"axis": axis, "kind": "unsupported_enum_category", "field": field})
        return "unknown" if "unknown" in allowed else "other"
    return normalized


def _declared_field_mode(axis: str, field: str) -> tuple[str, str | None]:
    key = _FIELD_ENUM_TOKEN_KEYS.get((axis, field))
    if key is not None:
        return "enum", key
    name = field.casefold()
    if "length" in name or name.endswith("_bytes") or name == "timeout_bucket":
        return "length", None
    if ("count" in name or name.endswith(("_order", "_index", "_hop_count", "_budget"))
            or name in {"body_section_order", "dom_depth_bucket", "dom_sibling_count_bucket"}):
        return "count", None
    if any(hint in name for hint in _SHAPE_FIELD_HINTS):
        return "shape", None
    raise ValueError(f"ontology_field_projection_unclassified:{axis}:{field}")


def declared_field_output_values(axis: str, field: str) -> frozenset[str]:
    mode, key = _declared_field_mode(axis, field)
    if mode == "enum":
        return TOKEN_ENUM_DOMAINS[key] | frozenset({"empty", "mixed"})
    if mode == "shape":
        return SHAPE_VALUES
    if mode == "length":
        return LENGTH_BUCKET_VALUES
    return COUNT_BUCKET_VALUES


def _emit_browser_action_history(value: Mapping[str, Any], tokens: list[str], losses: list[dict[str, Any]]) -> None:
    """Emit safe, ordered browser interaction shapes, never field values."""
    events = value.get("events")
    count = value.get("action_count")
    included = value.get("included_count")
    truncated = value.get("truncated")
    window_truncated = value.get("window_truncated")
    state = value.get("state")
    if (state not in {"observed", "not_observed"} or not isinstance(events, Sequence) or
            isinstance(events, (str, bytes)) or len(events) > 20 or type(count) is not int or count < 0 or
            type(included) is not int or included != len(events) or count < included or
            type(truncated) is not bool or truncated != (count > included) or
            type(window_truncated) is not bool or
            (state == "observed") != (count > 0)):
        raise ValueError("invalid_browser_action_history")
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            losses.append({"axis": "browser_action_history", "kind": "event_not_mapping", "index": index})
            continue
        tokens.extend([
            _token("browser_action_event_boundary", "begin"),
            _token("browser_action_event_index", f"i{index + 1:02d}"),
        ])
        for field, values in _BROWSER_ACTION_VALUES.items():
            tokens.append(_enum_token(f"browser_action_history_field_{field}", event.get(field), losses, axis="browser_action_history"))
        for field in ("form_control_count", "form_required_count"):
            raw = event.get(field)
            if type(raw) is not int or not 0 <= raw <= 256:
                losses.append({"axis": "browser_action_history", "kind": "invalid_count", "index": index})
                abstract = "unknown"
            else:
                abstract = _bucket_count(raw)
            tokens.append(_token(f"browser_action_history_field_{field}", abstract))
        tokens.append(_token("browser_action_event_boundary", "end"))


_AUTH_STATE_FIELD_VALUES: dict[str, frozenset[str]] = {
    "state": frozenset({"observed", "not_observed", "unknown"}),
    "import_mode": frozenset({"in_app_login", "cookie_jar", "browser_profile", "not_observed", "unknown"}),
    "session_role_class": frozenset({"anonymous", "authenticated", "privileged", "unknown"}),
    "auth_scope_class": frozenset({"single_origin", "multi_origin", "unknown"}),
    "cookie_count_bucket": frozenset({"zero", "one", "few", "many", "unknown"}),
    "credential_class_present": frozenset({"present", "absent", "unknown"}),
    "secure_cookie_present": frozenset({"present", "absent", "unknown"}),
    "http_only_cookie_present": frozenset({"present", "absent", "unknown"}),
    "classification_basis": frozenset({"cookie_name_shape_heuristic_v1", "not_observed", "unknown"}),
}

# Append-only registration: these are new token prefixes, nothing is renamed.
# Placed here because both registries above are fully populated at this point.
TOKEN_ENUM_DOMAINS.update({
    f"auth_state_field_{field}": values
    for field, values in _AUTH_STATE_FIELD_VALUES.items()
})
_FIELD_ENUM_TOKEN_KEYS.update({
    ("auth_state", field): f"auth_state_field_{field}"
    for field in _AUTH_STATE_FIELD_VALUES
})


def _emit_auth_state(value: Mapping[str, Any], tokens: list[str],
                     losses: list[dict[str, Any]]) -> None:
    """Validate the auth axis; declared fields are emitted generically.

    This axis deliberately carries no ordered structure, so there is nothing to
    emit here beyond the contract check. Refusing an invalid state keeps a
    malformed observation from silently reading as anonymous.
    """
    state = value.get("state")
    if state not in {"observed", "not_observed"}:
        raise ValueError("invalid_auth_state")
    if state == "not_observed" and value.get("credential_class_present") == "present":
        raise ValueError("auth_state_not_observed_but_credential_present")


EMITTERS = {
    "document_structure": _emit_document,
    "navigation": _emit_navigation,
    "request_transport": _emit_request,
    "response_transport": _emit_response,
    "javascript_surface": _emit_javascript,
    "failure_feedback": _emit_failure,
    "belief_and_replay": _emit_belief,
    "browser_http_history": _emit_browser_http_history,
    "browser_action_history": _emit_browser_action_history,
    "auth_state": _emit_auth_state,
}


def tokenize_web_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Return model tokens plus evaluator-side loss metadata.

    ``loss_report`` is not part of the model context.  It lets the collector
    see which axes were missing/overflowed and prevents silent information
    loss from becoming a training example.
    """

    if not isinstance(observation, Mapping):
        raise TypeError("PG-331 observation must be a mapping")
    tokens: list[str] = []
    losses: list[dict[str, Any]] = []
    omitted_raw = _raw_field_paths(observation)
    if omitted_raw:
        losses.append({"kind": "raw_field_omitted", "fields": sorted(omitted_raw)})
    ontology = _ontology()
    axes = dict(ontology.get("axes") or {})
    axis_order = tuple(axis for axis in STATIC_AXIS_ORDER if axis in axes) + tuple(axis for axis in axes if axis not in STATIC_AXIS_ORDER)
    for axis in axis_order:
        emitter = EMITTERS.get(axis)
        if emitter is None:
            losses.append({"axis": axis, "kind": "no_emitter"})
            tokens.append(_token(f"{axis}_presence", "not_observed"))
            continue
        spec = dict(axes.get(axis) or {})
        presence_key = str(spec.get("presence_token") or f"{axis}_presence")
        fields = tuple(str(field) for field in list(spec.get("fields") or []))
        _section(tokens, losses, axis, presence_key, observation.get(axis), emitter, fields)
    # The model-visible stream is ordered and canonical.  Long pages are
    # framed into explicit chunks rather than silently truncated; each chunk
    # repeats only bounded boundary metadata and preserves the original order.
    full_tokens = list(tokens)
    chunk_count = max(1, (len(full_tokens) + CHUNK_SIZE - 1) // CHUNK_SIZE)
    chunks: list[list[str]] = []
    chunked_tokens: list[str] = []
    for index in range(chunk_count):
        chunk = full_tokens[index * CHUNK_SIZE : (index + 1) * CHUNK_SIZE]
        framed = [
            _token("chunk_boundary", "begin"),
            _token("chunk_index", _bucket_count(index + 1)),
            _token("chunk_count", _bucket_count(chunk_count)),
            _token("chunk_shape", _bucket_count(len(chunk))),
            _token("chunk_digest", _digest_bucket("|".join(chunk))),
            *chunk,
            _token("chunk_boundary", "end"),
        ]
        chunks.append(framed)
        chunked_tokens.extend(framed)
    # The loss report is explicitly separate so no oracle/raw field can leak
    # through metadata.  ``token_count`` is the unframed canonical count;
    # ``model_token_count`` is what the decoder actually receives.
    return {
        "schema_version": SCHEMA_VERSION,
        "ontology_sha256": ontology_sha256(),
        "context_tokens": chunked_tokens,
        "chunks": chunks,
        "loss_report": {
            "missing_axes": [item["axis"] for item in losses if item.get("kind") == "not_observed"],
            "losses": losses,
            "raw_fields_omitted": sorted(omitted_raw),
            "token_count": len(full_tokens),
            "model_token_count": len(chunked_tokens),
            "chunk_count": chunk_count,
            "chunk_size": CHUNK_SIZE,
            "lossy": bool(losses),
            "training_eligible": not bool(losses),
        },
    }


def build_vocabulary(token_records: Sequence[Mapping[str, Any]], *,
                     base_vocabulary: Mapping[str, int] | None = None) -> dict[str, int]:
    """Deterministic initial IDs; subsequent versions append without renumbering."""

    ontology = _ontology()
    values: set[str] = set(str(token) for token in (ontology.get("reserved_tokens") or {}).get("universal", []))
    values.update(str(token) for token in (ontology.get("reserved_tokens") or {}).get("bucket_policy", []))
    for record in token_records:
        values.update(str(token) for token in record.get("context_tokens") or [])
    if base_vocabulary is None:
        ordered = ["[PAD]", "[UNK]"] + sorted(values - {"[PAD]", "[UNK]"})
        return {token: index for index, token in enumerate(dict.fromkeys(ordered))}
    result = dict(base_vocabulary)
    validate_vocabulary(result)
    for token in sorted(values - set(result)):
        result[token] = len(result)
    return result


def validate_vocabulary(vocabulary: Mapping[str, int]) -> None:
    if (not vocabulary or any(not isinstance(t, str) or not t for t in vocabulary)
        or any(type(i) is not int for i in vocabulary.values())
        or set(vocabulary.values()) != set(range(len(vocabulary)))):
        raise ValueError("invalid_contiguous_vocabulary")


def encode_strict(tokens: Sequence[str], vocabulary: Mapping[str, int], *,
                  max_length: int, reserved_output_tokens: int = 64) -> list[int]:
    """Never silently UNK-map or truncate a whole-web model context."""
    validate_vocabulary(vocabulary)
    if (type(max_length) is not int or type(reserved_output_tokens) is not int
        or max_length < 1 or reserved_output_tokens < 0):
        raise ValueError("invalid_capacity_contract")
    if not tokens or any(not isinstance(t, str) for t in tokens):
        raise ValueError("invalid_context_tokens")
    if len(tokens) + reserved_output_tokens > max_length:
        raise ValueError("context_capacity_exceeded")
    if any(t not in vocabulary for t in tokens):
        raise ValueError("context_vocabulary_mismatch")
    return [vocabulary[t] for t in tokens]


__all__ = ["CHUNK_SIZE", "MAX_STRUCTURAL_ITEMS", "SCHEMA_VERSION", "build_vocabulary", "validate_vocabulary", "encode_strict", "ontology_sha256", "tokenize_web_observation"]

# --- decision 1 (2026-11-02): `belief_delta_direction` projection -------------------------------
# The belief axis keeps its three-level `low/mid/high` domain; the step direction lives in this separate
# field so a one-item step stays representable.  Registered here (rather than inside the two big tables
# above) to keep the change reviewable: one enum key, one declared domain.
_FIELD_ENUM_TOKEN_KEYS[("belief_and_replay", "belief_delta_direction")] = (
    "belief_and_replay_field_belief_delta_direction")
TOKEN_ENUM_DOMAINS.setdefault(
    "belief_and_replay_field_belief_delta_direction",
    frozenset({"absent", "increased", "not_observed", "unchanged", "unknown", "decreased"}),
)
