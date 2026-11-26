"""Project a bound Chromium JavaScript source receipt into PG-331 JS fields.

The input contains raw script text only while this function runs in memory.
The returned projection contains bounded counts and syntax categories; it is
not a source-to-sink proof or a vulnerability verdict.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Mapping
from typing import Any

from .browser_source_analysis import (
    DOM_INLINE_SOURCE_KIND,
    RUNTIME_URL_MISSING_SOURCE_KIND,
    is_browser_source_kind_path,
)


SCHEMA = "bba-browser-source-analysis-v1"
_PARSE_STATUSES = frozenset({
    "parsed", "parse_error", "ast_depth_limit", "surface_capacity_exceeded",
    "analysis_worker_failed", "analysis_worker_native_failure",
    "analysis_worker_process_signal", "analysis_worker_timeout",
    "analysis_worker_unavailable", "analysis_worker_invalid_receipt",
})
_SURFACE_CATEGORIES = frozenset({
    "dom_markup_write", "dom_text_write", "prototype_member_write",
    "dom_markup_call", "document_markup_call", "dynamic_code_call",
    "dynamic_function_constructor",
})
_API_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "unknown"})
_API_TARGET_SHAPES = frozenset({
    "empty", "alpha", "word_mixed", "mixed", "numeric", "path_like",
    "origin_like", "structured_like", "unknown",
})
_API_OBSERVATION_FIELDS = frozenset({
    "dynamic_code_count", "fetch_calls", "source_categories", "storage_api_count", "xhr_calls",
})
_SCRIPT_BINDING_FIELDS = frozenset({
    'schema', 'state', 'dom_script_element_count', 'inspected_script_count',
    'executable_script_count', 'inert_script_count', 'inventory_truncated_count',
    'source_unavailable_count', 'runtime_script_count', 'matched_inline_count',
    'matched_external_count', 'unmatched_dom_count', 'unmatched_runtime_count',
})
_UNMATCHED_RUNTIME_REASON_FIELDS = frozenset({
    'source_url_marker_excluded', 'script_url_missing', 'script_url_out_of_scope_or_unsupported', 'source_count_limit',
    'source_capacity_limit', 'source_fetch_failed', 'captured_without_unique_dom_match',
})
_UNMATCHED_DOM_REASON_FIELDS = frozenset({
    'source_unavailable', 'external_source_out_of_scope_or_unsupported',
    'external_source_not_runtime_matched', 'inline_source_not_runtime_matched',
    'dom_source_unavailable', 'inventory_truncated',
})
_SCRIPT_URL_MISSING_METADATA_FIELDS = {
    'script_language': frozenset({'javascript', 'other', 'unknown'}),
    'module_class': frozenset({'module', 'non_module', 'unknown'}),
    'live_edit': frozenset({'yes', 'no', 'unknown'}),
    'embedder_name': frozenset({'present', 'absent', 'unknown'}),
    'source_map': frozenset({'present', 'absent', 'unknown'}),
    'parse_trigger_stack': frozenset({'present', 'absent', 'unknown'}),
    'script_length': frozenset({'zero', 'short', 'medium', 'long', 'unknown'}),
    'trigger_parent_context': frozenset({'same_frame_default', 'same_frame_non_default', 'other_frame',
        'frame_unknown', 'not_in_capture', 'no_stack', 'unknown'}),
    'trigger_parent_url_state': frozenset({'in_scope', 'url_missing', 'out_of_scope_or_unsupported',
        'not_applicable', 'unknown'}),
}
_LEGACY_SCRIPT_URL_MISSING_METADATA_FIELDS = {
    **{key: value for key, value in _SCRIPT_URL_MISSING_METADATA_FIELDS.items()
       if key not in {'trigger_parent_context', 'trigger_parent_url_state'}},
    'trigger_parent': frozenset({'same_frame_in_scope', 'same_frame_url_missing',
        'same_frame_out_of_scope_or_unsupported', 'other_frame_or_context', 'not_in_capture',
        'no_stack', 'unknown'}),
}


def _canonical_capture_id(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("invalid_browser_js_capture_id")
    try:
        canonical = str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("invalid_browser_js_capture_id") from None
    if value != canonical:
        raise ValueError("noncanonical_browser_js_capture_id")
    return canonical


def _count(value: Any, name: str, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"invalid_browser_js_{name}")
    return value


def _validated_api_observations(script: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the source analyzer's de-identified direct-syntax inventory.

    ``None`` means a legacy or failed parse receipt, not an empty API inventory.
    """

    if "api_observations" not in script:
        return None
    value = script.get("api_observations")
    if not isinstance(value, Mapping) or set(value) != _API_OBSERVATION_FIELDS:
        raise ValueError("invalid_browser_js_api_observations")
    _count(value.get("dynamic_code_count"), "dynamic_code_count", 1_000_000)
    _count(value.get("storage_api_count"), "storage_api_count", 1_000_000)
    categories = value.get("source_categories")
    if (not isinstance(categories, list) or len(categories) > 2
            or len(categories) != len(set(str(item) for item in categories))
            or not set(str(item) for item in categories).issubset({"input", "dom_input"})):
        raise ValueError("invalid_browser_js_api_source_categories")
    normalized_calls: dict[str, list[dict[str, str]]] = {}
    for key in ("fetch_calls", "xhr_calls"):
        calls = value.get(key)
        if not isinstance(calls, list) or len(calls) > 1000:
            raise ValueError("invalid_browser_js_api_calls")
        normalized = []
        for call in calls:
            if not isinstance(call, Mapping) or set(call) != {"method", "target_shape"}:
                raise ValueError("invalid_browser_js_api_call")
            method = str(call.get("method"))
            target_shape = str(call.get("target_shape"))
            if method not in _API_METHODS or target_shape not in _API_TARGET_SHAPES:
                raise ValueError("invalid_browser_js_api_call_class")
            normalized.append({"method": method, "target_shape": target_shape})
        normalized_calls[key] = normalized
    return {
        "dynamic_code_count": int(value["dynamic_code_count"]),
        "fetch_calls": normalized_calls["fetch_calls"],
        "source_categories": [str(item) for item in categories],
        "storage_api_count": int(value["storage_api_count"]),
        "xhr_calls": normalized_calls["xhr_calls"],
    }


def _summarize_api_observations(
    inventories: list[dict[str, Any]], *, no_javascript: bool,
    full_script_coverage: bool, inventory_complete: bool,
    dynamic_surface_observed: bool,
) -> dict[str, Any]:
    """Return page-level JS fields without treating a partial parse as absence."""

    if no_javascript:
        return {
            "source_category": "none", "dynamic_code_presence": "absent",
            "storage_api_presence": "absent", "fetch_count": 0, "fetch_method": "absent",
            "fetch_target_shape": "empty", "xhr_count": 0, "xhr_method": "absent",
            "xhr_target_shape": "empty",
        }
    complete_inventory = bool(full_script_coverage and inventory_complete)
    source_categories = {category for inventory in inventories
                         for category in inventory["source_categories"]}
    if "input" in source_categories and "dom_input" in source_categories:
        source_category = "dom_or_location_input"
    elif "dom_input" in source_categories:
        source_category = "dom_input"
    elif "input" in source_categories:
        source_category = "input"
    else:
        source_category = "none" if complete_inventory else "unknown"

    dynamic_count = sum(int(inventory["dynamic_code_count"]) for inventory in inventories)
    dynamic_presence = ("present" if dynamic_surface_observed or dynamic_count > 0 else
                        "absent" if complete_inventory else "unknown")
    storage_count = sum(int(inventory["storage_api_count"]) for inventory in inventories)
    storage_presence = "present" if storage_count > 0 else "absent" if complete_inventory else "unknown"

    def summarize_calls(key: str) -> tuple[int | None, str, str]:
        if not complete_inventory:
            return None, "unknown", "unknown"
        calls = [call for inventory in inventories for call in inventory[key]]
        if not calls:
            return 0, "absent", "empty"
        methods = {call["method"] for call in calls}
        targets = {call["target_shape"] for call in calls}
        method = next(iter(methods)) if len(methods) == 1 and "unknown" not in methods else "unknown"
        target = next(iter(targets)) if len(targets) == 1 and "unknown" not in targets else "unknown"
        return len(calls), method, target

    fetch_count, fetch_method, fetch_target_shape = summarize_calls("fetch_calls")
    xhr_count, xhr_method, xhr_target_shape = summarize_calls("xhr_calls")
    return {
        "source_category": source_category,
        "dynamic_code_presence": dynamic_presence,
        "storage_api_presence": storage_presence,
        "fetch_count": fetch_count,
        "fetch_method": fetch_method,
        "fetch_target_shape": fetch_target_shape,
        "xhr_count": xhr_count,
        "xhr_method": xhr_method,
        "xhr_target_shape": xhr_target_shape,
    }


def _bucket_shape(count: int) -> str:
    return "zero_nodes" if count == 0 else "small_ast" if count <= 16 else "medium_ast" if count <= 256 else "large_ast"


def _script_dom_binding_complete(capture: Mapping[str, Any], analysis: Mapping[str, Any], dom_script_count: int,
                                captured_script_count: int) -> bool:
    raw = capture.get('script_dom_binding')
    receipt = analysis.get('script_dom_binding')
    if raw is None and receipt is None:
        return False
    if not isinstance(raw, Mapping) or not isinstance(receipt, Mapping) or dict(raw) != dict(receipt):
        raise ValueError('browser_js_script_binding_mismatch')
    optional_binding_fields = {'unmatched_runtime_reason_counts', 'script_url_missing_metadata_counts',
        'unmatched_dom_reason_counts', 'zero_effect_noop_excluded_count', 'zero_effect_noop_hash_bound_count'}
    if (set(raw) - optional_binding_fields != _SCRIPT_BINDING_FIELDS or
            raw.get('schema') != 'bba-script-dom-binding-v1'):
        raise ValueError('invalid_browser_js_script_binding')
    counts = {field: _count(raw.get(field), field, 1_000_000)
        for field in _SCRIPT_BINDING_FIELDS - {'schema', 'state'}}
    if raw.get('state') not in {'matched_by_url_and_source_fingerprint', 'partial'}:
        raise ValueError('invalid_browser_js_script_binding_state')
    if (counts['dom_script_element_count'] != dom_script_count or
            counts['inspected_script_count'] + counts['inventory_truncated_count'] != dom_script_count or
            counts['executable_script_count'] + counts['inert_script_count'] != counts['inspected_script_count'] or
            counts['source_unavailable_count'] > counts['executable_script_count']):
        raise ValueError('inconsistent_browser_js_script_inventory')
    matched = counts['matched_inline_count'] + counts['matched_external_count']
    excluded_noops = _count(raw.get('zero_effect_noop_excluded_count', 0),
        'zero_effect_noop_excluded_count', 1_000_000)
    hash_bound_noops = _count(raw.get('zero_effect_noop_hash_bound_count', 0),
        'zero_effect_noop_hash_bound_count', 1_000_000)
    if hash_bound_noops > excluded_noops:
        raise ValueError('inconsistent_browser_js_noop_counts')
    if (matched > counts['executable_script_count'] or matched > counts['runtime_script_count'] or
            matched > captured_script_count or
            counts['unmatched_dom_count'] != counts['executable_script_count'] - matched + counts['inventory_truncated_count'] or
            counts['unmatched_runtime_count'] != counts['runtime_script_count'] - matched - excluded_noops):
        raise ValueError('inconsistent_browser_js_script_matches')
    if 'unmatched_runtime_reason_counts' in raw:
        reasons = raw['unmatched_runtime_reason_counts']
        if not isinstance(reasons, Mapping) or set(reasons) != _UNMATCHED_RUNTIME_REASON_FIELDS:
            raise ValueError('invalid_browser_js_unmatched_runtime_reason_counts')
        normalized = {field: _count(reasons[field], f'unmatched_runtime_reason_{field}', 1_000_000)
            for field in _UNMATCHED_RUNTIME_REASON_FIELDS}
        if sum(normalized.values()) != counts['unmatched_runtime_count']:
            raise ValueError('inconsistent_browser_js_unmatched_runtime_reasons')
    if 'unmatched_dom_reason_counts' in raw:
        reasons = raw['unmatched_dom_reason_counts']
        if not isinstance(reasons, Mapping) or set(reasons) != _UNMATCHED_DOM_REASON_FIELDS:
            raise ValueError('invalid_browser_js_unmatched_dom_reason_counts')
        normalized = {field: _count(reasons[field], f'unmatched_dom_reason_{field}', 1_000_000)
            for field in _UNMATCHED_DOM_REASON_FIELDS}
        if sum(normalized.values()) != counts['unmatched_dom_count']:
            raise ValueError('inconsistent_browser_js_unmatched_dom_reasons')
    if 'script_url_missing_metadata_counts' in raw:
        metadata = raw['script_url_missing_metadata_counts']
        reasons = raw.get('unmatched_runtime_reason_counts')
        if (not isinstance(metadata, Mapping) or set(metadata) not in
                (set(_SCRIPT_URL_MISSING_METADATA_FIELDS), set(_LEGACY_SCRIPT_URL_MISSING_METADATA_FIELDS)) or
                not isinstance(reasons, Mapping)):
            raise ValueError('invalid_browser_js_script_url_missing_metadata_counts')
        missing_url_count = _count(reasons.get('script_url_missing'), 'script_url_missing_reason_count', 1_000_000)
        fields_to_validate = (_SCRIPT_URL_MISSING_METADATA_FIELDS if
            set(metadata) == set(_SCRIPT_URL_MISSING_METADATA_FIELDS) else _LEGACY_SCRIPT_URL_MISSING_METADATA_FIELDS)
        for field, categories in fields_to_validate.items():
            field_counts = metadata[field]
            if not isinstance(field_counts, Mapping) or set(field_counts) != categories:
                raise ValueError('invalid_browser_js_script_url_missing_metadata_counts')
            normalized = {category: _count(field_counts[category],
                f'script_url_missing_metadata_{field}_{category}', 1_000_000) for category in categories}
            if sum(normalized.values()) != missing_url_count:
                raise ValueError('inconsistent_browser_js_script_url_missing_metadata_counts')
    complete = counts['unmatched_dom_count'] == 0 and counts['unmatched_runtime_count'] == 0
    if (raw.get('state') == 'matched_by_url_and_source_fingerprint') != complete:
        raise ValueError('inconsistent_browser_js_script_binding_state')
    return complete


def project_browser_javascript_capture(
    capture: Mapping[str, Any], analysis: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate capture/analysis identity and return only ontology JS fields.

    Matching the canonical capture UUID and every script's SHA-256/byte length
    prevents a stale analysis receipt from being paired with different source.
    These checks establish artifact identity, not authenticity of the browser.
    """

    if not isinstance(capture, Mapping) or not isinstance(analysis, Mapping):
        raise ValueError("browser_js_capture_and_analysis_required")
    capture_id = _canonical_capture_id(capture.get("capture_id"))
    if _canonical_capture_id(analysis.get("capture_id")) != capture_id:
        raise ValueError("browser_js_capture_analysis_mismatch")
    if analysis.get("schema") != SCHEMA or analysis.get("classification") != "static_surfaces_not_vulnerability_evidence":
        raise ValueError("invalid_browser_js_analysis_contract")
    if capture.get("origin") != analysis.get("origin"):
        raise ValueError("browser_js_origin_mismatch")

    raw_scripts = capture.get("scripts")
    safe_scripts = analysis.get("scripts")
    if not isinstance(raw_scripts, list) or len(raw_scripts) > 32:
        raise ValueError("invalid_browser_js_capture_scripts")
    if not isinstance(safe_scripts, list) or len(safe_scripts) != len(raw_scripts):
        raise ValueError("browser_js_script_count_mismatch")
    dom = capture.get("dom")
    analyzed_dom = analysis.get("dom")
    if not isinstance(dom, Mapping) or not isinstance(analyzed_dom, Mapping):
        raise ValueError("invalid_browser_js_dom")
    dom_script_count = _count(dom.get("script_element_count"), "dom_script_count", 1_000_000)
    inline_handler_count = _count(dom.get("inline_event_handler_count"), "event_handler_count", 1_000_000)
    if _count(analyzed_dom.get("script_element_count"), "analysis_dom_script_count", 1_000_000) != dom_script_count:
        raise ValueError("browser_js_dom_mismatch")
    omitted = _count(capture.get("omitted_script_count"), "omitted_script_count", 100_000)
    if _count(analysis.get("omitted_script_count"), "analysis_omitted_script_count", 100_000) != omitted:
        raise ValueError("browser_js_omitted_script_mismatch")

    total_bytes = 0
    syntax_nodes = 0
    parse_failures = 0
    cpg_unavailable = 0
    parsed_count = 0
    surface_categories: set[str] = set()
    api_inventories: list[dict[str, Any]] = []
    api_inventory_complete = True
    for raw_script, safe_script in zip(raw_scripts, safe_scripts, strict=True):
        if (not isinstance(raw_script, Mapping) or set(raw_script) not in
                ({"path", "source"}, {"path", "source", "source_kind"})):
            raise ValueError("invalid_browser_js_raw_script")
        source = raw_script.get("source")
        if not isinstance(source, str):
            raise ValueError("invalid_browser_js_source")
        encoded = source.encode("utf-8")
        total_bytes += len(encoded)
        if len(encoded) > 1_048_576 or total_bytes > 8_388_608:
            raise ValueError("browser_js_source_capacity_exceeded")
        if not isinstance(safe_script, Mapping):
            raise ValueError("invalid_browser_js_script_receipt")
        if safe_script.get("path") != raw_script.get("path"):
            raise ValueError("browser_js_script_path_mismatch")
        if "source_kind" in raw_script:
            source_kind = raw_script.get("source_kind")
            # Both known synthetic provenances are legitimate: an inline DOM script and an
            # unattributed main-frame runtime script.  The receipt must echo the *same* kind
            # the source came in with -- hardcoding one of them rejected the other.
            if (not is_browser_source_kind_path(raw_script.get("path"), source_kind) or
                    safe_script.get("source_kind") != source_kind):
                raise ValueError("browser_js_script_provenance_mismatch")
        elif "source_kind" in safe_script:
            raise ValueError("browser_js_script_provenance_mismatch")
        digest = hashlib.sha256(encoded).hexdigest()
        if safe_script.get("source_sha256") != digest or safe_script.get("byte_length") != len(encoded):
            raise ValueError("browser_js_source_receipt_mismatch")
        parse_status = safe_script.get("parse_status")
        if parse_status not in _PARSE_STATUSES:
            raise ValueError("invalid_browser_js_parse_status")
        api_inventory = _validated_api_observations(safe_script)
        cpg = safe_script.get("cpg")
        if not isinstance(cpg, Mapping) or cpg.get("status") not in {"projected", "unavailable"} or cpg.get("model_binding") != "not_registered":
            raise ValueError("invalid_browser_js_cpg_receipt")
        if cpg["status"] != "projected":
            cpg_unavailable += 1
        if parse_status != "parsed":
            parse_failures += 1
            api_inventory_complete = False
        else:
            parsed_count += 1
            if api_inventory is None:
                api_inventory_complete = False
            else:
                api_inventories.append(api_inventory)
            node_count = _count(safe_script.get("ast_node_count"), "ast_node_count", 1_000_000)
            syntax_nodes += node_count
            surfaces = safe_script.get("surfaces")
            if not isinstance(surfaces, list) or len(surfaces) > 1000:
                raise ValueError("invalid_browser_js_surfaces")
            for surface in surfaces:
                if not isinstance(surface, Mapping) or set(surface) != {"category", "line", "column"}:
                    raise ValueError("invalid_browser_js_surface")
                if surface.get("category") not in _SURFACE_CATEGORIES:
                    raise ValueError("invalid_browser_js_surface_category")
                _count(surface.get("line"), "surface_line", 10_000_000)
                _count(surface.get("column"), "surface_column", 10_000_000)
                surface_categories.add(str(surface["category"]))

    captured = len(raw_scripts)
    script_binding_complete = _script_dom_binding_complete(
        capture, analysis, dom_script_count, captured)
    navigation = capture.get("navigation")
    links = navigation.get("links") if isinstance(navigation, Mapping) else None
    javascript_uri_present = isinstance(links, list) and any(
        isinstance(link, Mapping) and link.get("scheme_class") == "javascript"
        for link in links
    )
    no_unobserved_javascript_surface = inline_handler_count == 0 and not javascript_uri_present
    no_javascript = (dom_script_count == 0 and captured == 0 and omitted == 0
        and no_unobserved_javascript_surface and script_binding_complete)
    full_script_coverage = (
        omitted == 0 and captured == dom_script_count and parse_failures == 0
        and no_unobserved_javascript_surface and script_binding_complete
    )
    if no_javascript:
        source_coverage = "no_script_elements"
        cpg_coverage = "not_applicable"
    else:
        source_coverage = "complete" if full_script_coverage else "partial"
        if (cpg_unavailable == 0 and parse_failures == 0 and omitted == 0
                and captured == dom_script_count and no_unobserved_javascript_surface
                and script_binding_complete):
            cpg_coverage = "complete"
        elif cpg_unavailable >= captured and captured > 0:
            cpg_coverage = "unavailable"
        else:
            cpg_coverage = "partial"

    # A complete parse plus no match in this intentionally small surface
    # inventory is not proof that the program has no risky sink. Only an
    # observed-empty JavaScript surface supports the stronger "none" value.
    sink_category = "none" if no_javascript else "unknown"
    if surface_categories:
        sink_category = next(iter(surface_categories)) if len(surface_categories) == 1 else "mixed"
    if parse_failures:
        parser_error_class = "parse_error" if all(
            script.get("parse_status") in {"parsed", "parse_error"} for script in safe_scripts
        ) else "analysis_unavailable"
    elif (omitted == 0 and captured == dom_script_count and no_unobserved_javascript_surface
            and script_binding_complete):
        parser_error_class = "none"
    else:
        parser_error_class = "unknown"
    api_projection = _summarize_api_observations(
        api_inventories,
        no_javascript=no_javascript,
        full_script_coverage=full_script_coverage,
        inventory_complete=api_inventory_complete,
        dynamic_surface_observed=bool(surface_categories & {
            "dynamic_code_call", "dynamic_function_constructor"
        }),
    )
    ast_shape = _bucket_shape(syntax_nodes) if parsed_count else "unknown"
    syntax_shape = "structured" if parsed_count else "unknown"

    return {
        "ast_node_count": syntax_nodes if parsed_count else None,
        "ast_node_shape": ast_shape,
        "captured_script_count": captured,
        "cpg_coverage_class": cpg_coverage,
        "cpg_unavailable_count": cpg_unavailable,
        "dynamic_code_presence": api_projection["dynamic_code_presence"],
        "event_handler_count": inline_handler_count,
        "fetch_count": api_projection["fetch_count"],
        "fetch_method": api_projection["fetch_method"],
        "fetch_target_shape": api_projection["fetch_target_shape"],
        "omitted_script_count": omitted,
        "parser_error_class": parser_error_class,
        "parse_failure_count": parse_failures,
        "script_count": dom_script_count,
        "sink_category": sink_category,
        "source_category": api_projection["source_category"],
        "source_coverage_class": source_coverage,
        "storage_api_presence": api_projection["storage_api_presence"],
        "syntax_shape": syntax_shape,
        "xhr_count": api_projection["xhr_count"],
        "xhr_method": api_projection["xhr_method"],
        "xhr_target_shape": api_projection["xhr_target_shape"],
    }


def project_persisted_browser_javascript_analysis(
    analysis: Mapping[str, Any], *, expected_origin: str
) -> dict[str, Any]:
    """Re-project a server-stored analysis when the original source is gone.

    ``AuditTaskStore.record_browser_source`` creates this record from the raw
    browser capture, then persists only the abstract analysis. This path
    validates that persisted contract and never reconstructs or invents source
    text. Callers still label the result as client observation, not proof.
    """
    if not isinstance(analysis, Mapping):
        raise ValueError("browser_js_analysis_required")
    _canonical_capture_id(analysis.get("capture_id"))
    if (analysis.get("schema") != SCHEMA or
            analysis.get("classification") != "static_surfaces_not_vulnerability_evidence" or
            analysis.get("attestation_status") != "client_observation_only"):
        raise ValueError("invalid_persisted_browser_js_analysis_contract")
    if analysis.get("origin") != expected_origin:
        raise ValueError("browser_js_origin_mismatch")

    dom = analysis.get("dom")
    dom_fields = {"element_count", "form_count", "control_count", "link_count",
        "script_element_count", "inline_event_handler_count"}
    if not isinstance(dom, Mapping) or set(dom) != dom_fields:
        raise ValueError("invalid_persisted_browser_js_dom")
    dom_script_count = _count(dom.get("script_element_count"), "dom_script_count", 1_000_000)
    inline_handler_count = _count(dom.get("inline_event_handler_count"), "event_handler_count", 1_000_000)
    for field in dom_fields - {"script_element_count", "inline_event_handler_count"}:
        _count(dom.get(field), f"dom_{field}", 1_000_000)
    omitted = _count(analysis.get("omitted_script_count"), "omitted_script_count", 100_000)
    scripts = analysis.get("scripts")
    if not isinstance(scripts, list) or len(scripts) > 32:
        raise ValueError("invalid_persisted_browser_js_scripts")

    total_bytes = syntax_nodes = parse_failures = cpg_unavailable = parsed_count = 0
    surface_categories: set[str] = set()
    api_inventories: list[dict[str, Any]] = []
    api_inventory_complete = True
    for script in scripts:
        if not isinstance(script, Mapping):
            raise ValueError("invalid_persisted_browser_js_script")
        if (not isinstance(script.get("path"), str) or
                not re.fullmatch(r"[0-9a-f]{64}", str(script.get("source_sha256", "")))):
            raise ValueError("invalid_persisted_browser_js_script_identity")
        if ("source_kind" in script and not is_browser_source_kind_path(
                script.get("path"), script.get("source_kind"))):
            raise ValueError("invalid_persisted_browser_js_script_provenance")
        byte_length = _count(script.get("byte_length"), "script_byte_length", 1_048_576)
        total_bytes += byte_length
        if total_bytes > 8_388_608:
            raise ValueError("persisted_browser_js_source_capacity_exceeded")
        parse_status = script.get("parse_status")
        if parse_status not in _PARSE_STATUSES:
            raise ValueError("invalid_browser_js_parse_status")
        api_inventory = _validated_api_observations(script)
        cpg = script.get("cpg")
        if (not isinstance(cpg, Mapping) or cpg.get("status") not in {"projected", "unavailable"} or
                cpg.get("model_binding") != "not_registered"):
            raise ValueError("invalid_browser_js_cpg_receipt")
        cpg_unavailable += cpg.get("status") != "projected"
        if parse_status != "parsed":
            parse_failures += 1
            api_inventory_complete = False
            continue
        parsed_count += 1
        if api_inventory is None:
            api_inventory_complete = False
        else:
            api_inventories.append(api_inventory)
        syntax_nodes += _count(script.get("ast_node_count"), "ast_node_count", 1_000_000)
        surfaces = script.get("surfaces")
        if not isinstance(surfaces, list) or len(surfaces) > 1000:
            raise ValueError("invalid_browser_js_surfaces")
        for surface in surfaces:
            if not isinstance(surface, Mapping) or set(surface) != {"category", "line", "column"}:
                raise ValueError("invalid_browser_js_surface")
            if surface.get("category") not in _SURFACE_CATEGORIES:
                raise ValueError("invalid_browser_js_surface_category")
            _count(surface.get("line"), "surface_line", 10_000_000)
            _count(surface.get("column"), "surface_column", 10_000_000)
            surface_categories.add(str(surface["category"]))

    script_binding_complete = _script_dom_binding_complete(
        analysis, analysis, dom_script_count, len(scripts))
    navigation = analysis.get("navigation")
    links = navigation.get("links") if isinstance(navigation, Mapping) else None
    javascript_uri_present = isinstance(links, list) and any(
        isinstance(link, Mapping) and link.get("scheme_class") == "javascript"
        for link in links
    )
    no_unobserved_javascript_surface = inline_handler_count == 0 and not javascript_uri_present
    no_javascript = (dom_script_count == 0 and not scripts and omitted == 0 and
        no_unobserved_javascript_surface and script_binding_complete)
    full_script_coverage = (omitted == 0 and len(scripts) == dom_script_count and
        parse_failures == 0 and no_unobserved_javascript_surface and script_binding_complete)
    if no_javascript:
        source_coverage, cpg_coverage = "no_script_elements", "not_applicable"
    else:
        source_coverage = "complete" if full_script_coverage else "partial"
        if (cpg_unavailable == 0 and parse_failures == 0 and omitted == 0 and
                len(scripts) == dom_script_count and no_unobserved_javascript_surface and
                script_binding_complete):
            cpg_coverage = "complete"
        elif cpg_unavailable >= len(scripts) and scripts:
            cpg_coverage = "unavailable"
        else:
            cpg_coverage = "partial"

    sink_category = "none" if no_javascript else "unknown"
    if surface_categories:
        sink_category = next(iter(surface_categories)) if len(surface_categories) == 1 else "mixed"
    if parse_failures:
        parser_error_class = "parse_error" if all(
            script.get("parse_status") in {"parsed", "parse_error"} for script in scripts
        ) else "analysis_unavailable"
    elif (omitted == 0 and len(scripts) == dom_script_count and no_unobserved_javascript_surface
            and script_binding_complete):
        parser_error_class = "none"
    else:
        parser_error_class = "unknown"
    api_projection = _summarize_api_observations(
        api_inventories,
        no_javascript=no_javascript,
        full_script_coverage=full_script_coverage,
        inventory_complete=api_inventory_complete,
        dynamic_surface_observed=bool(surface_categories & {
            "dynamic_code_call", "dynamic_function_constructor"
        }),
    )

    return {
        "ast_node_count": syntax_nodes if parsed_count else None,
        "ast_node_shape": _bucket_shape(syntax_nodes) if parsed_count else "unknown",
        "captured_script_count": len(scripts),
        "cpg_coverage_class": cpg_coverage,
        "cpg_unavailable_count": cpg_unavailable,
        "dynamic_code_presence": api_projection["dynamic_code_presence"],
        "event_handler_count": inline_handler_count,
        "fetch_count": api_projection["fetch_count"],
        "fetch_method": api_projection["fetch_method"],
        "fetch_target_shape": api_projection["fetch_target_shape"],
        "omitted_script_count": omitted,
        "parser_error_class": parser_error_class,
        "parse_failure_count": parse_failures,
        "script_count": dom_script_count,
        "sink_category": sink_category,
        "source_category": api_projection["source_category"],
        "source_coverage_class": source_coverage,
        "storage_api_presence": api_projection["storage_api_presence"],
        "syntax_shape": "structured" if parsed_count else "unknown",
        "xhr_count": api_projection["xhr_count"],
        "xhr_method": api_projection["xhr_method"],
        "xhr_target_shape": api_projection["xhr_target_shape"],
    }


__all__ = ["SCHEMA", "project_browser_javascript_capture", "project_persisted_browser_javascript_analysis"]
