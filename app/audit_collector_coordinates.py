"""Exact finite PG-331 context coordinates declared by source contracts.

No webpage, training row, evaluator label, or held-out example is used to fit
this inventory. Unknown semantic categories are represented by finite unknown
states plus evaluator-side loss records in the tokenizer.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path

from .audit_ast_topology import declared_topology_inventory
from .pg331_web_tokenizer import (
    COUNT_BUCKET_VALUES, LENGTH_BUCKET_VALUES, SHAPE_VALUES, STATIC_AXIS_ORDER,
    TOKEN_ENUM_DOMAINS, _declared_field_mode, _ontology, declared_field_output_values,
)

COUNT_KEYS = (
    "doc_head_count doc_meta_count doc_style_count doc_script_count doc_section_count doc_repeated_element_count "
    "body_section_index dom_element_index dom_depth dom_sibling_count dom_overflow_count dom_element_count "
    "nav_link_count link_index link_path_segment_count link_path_segment_index link_query_key_count link_query_key_index "
    "nav_path_segment_count nav_query_key_count page_path_segment_index page_query_key_index "
    "request_query_count request_form_count request_json_count request_multipart_count param_index param_order "
    "response_redirect_hop_count js_script_count js_event_handler_count js_fetch_count js_xhr_count js_ast_node_count "
    "belief_history_length belief_probe_count browser_http_history_field_query_key_count "
    "browser_http_history_field_omitted_query_key_count browser_http_history_field_redirect_count "
    "browser_action_history_field_form_control_count browser_action_history_field_form_required_count "
    "chunk_index chunk_count chunk_shape"
).split()
COUNT_VALUES = tuple(sorted(COUNT_BUCKET_VALUES))
LENGTH_KEYS = ("text_length request_content_length response_body_length failure_timeout").split()
SHAPE_KEYS = (
    "doc_doctype doc_html_lang doc_title_shape element_id_shape element_class_shape text_shape "
    "link_target_shape link_path_segment_shape link_query_key_shape page_path_segment_shape page_query_key_shape "
    "nav_path_segment_shape nav_form_action_shape nav_target_shape param_name_shape request_body_shape "
    "response_body_shape response_redirect_chain_shape js_fetch_target_shape js_xhr_target_shape "
    "browser_http_history_field_query_key_shape"
).split()

SOURCE_EMITTED_ENUM_CONTRACT_KEYS = frozenset({
    "navigation_event",
    "response_connection_outcome",
    "browser_http_history_field_observation_scope",
})


def task_budget_bounds() -> tuple[int, int]:
    """Bind the task range to the actual create() implementation."""
    from .audit_task_store import AuditTaskStore

    tree = ast.parse(textwrap.dedent(inspect.getsource(AuditTaskStore.create)))
    ranges = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Compare) and len(node.ops) == 2 and
                all(isinstance(op, ast.LtE) for op in node.ops) and
                isinstance(node.left, ast.Constant) and type(node.left.value) is int and
                isinstance(node.comparators[0], ast.Name) and node.comparators[0].id == "max_actions" and
                isinstance(node.comparators[1], ast.Constant) and type(node.comparators[1].value) is int):
            ranges.append((node.left.value, node.comparators[1].value))
    if len(ranges) != 1 or ranges[0][0] != 1 or not 1 <= ranges[0][1] <= 10000:
        raise ValueError("task_budget_declaration_changed")
    return ranges[0]


def _safe_token(prefix: str, value: object) -> str:
    text = str(value)
    if not prefix or "=" in prefix or not text or "=" in text or any(char in text for char in "\r\n"):
        raise ValueError("invalid_declared_coordinate")
    return f"{prefix}={text}"


def _validate_closed_source_contract(ontology: dict) -> list[str]:
    errors: list[str] = []
    axes = dict(ontology.get("axes") or {})
    if set(axes) != set(STATIC_AXIS_ORDER):
        errors.append("ontology_axis_inventory_mismatch")
    tokenizer_path = Path(__file__).resolve().parents[1] / "app" / "pg331_web_tokenizer.py"
    source = ast.parse(tokenizer_path.read_text(encoding="utf-8"))
    for node in ast.walk(source):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == "_enum":
            allowed = next((keyword.value for keyword in node.keywords if keyword.arg == "allowed"), None)
            if allowed is None or (isinstance(allowed, (ast.List, ast.Tuple, ast.Set)) and not allowed.elts):
                errors.append("open_enum_callsite")
        if node.func.id == "_enum_token" and node.args and isinstance(node.args[0], ast.Constant):
            if not isinstance(node.args[0].value, str) or node.args[0].value not in TOKEN_ENUM_DOMAINS:
                errors.append(f"undeclared_enum_token_callsite:{getattr(node, 'lineno', 0)}")
        if node.func.id == "_token" and len(node.args) >= 2:
            key, value = node.args[0], node.args[1]
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                    expected = {
                        "_bucket_count": COUNT_KEYS,
                        "_bucket_length": LENGTH_KEYS,
                        "_shape": SHAPE_KEYS,
                    }.get(value.func.id)
                    if expected is not None and key.value not in expected:
                        errors.append(f"undeclared_{value.func.id[1:]}_token_prefix:{key.value}")
    for axis, spec in axes.items():
        for field in list(spec.get("fields") or []):
            try:
                _declared_field_mode(str(axis), str(field))
            except (TypeError, ValueError):
                errors.append(f"field_projection_unclassified:{axis}:{field}")
    for key, values in TOKEN_ENUM_DOMAINS.items():
        if (not isinstance(key, str) or not key or not values or
                any(not isinstance(value, str) or not value or "=" in value or
                    any(char in value for char in "\r\n") for value in values)):
            errors.append(f"invalid_enum_domain:{key}")
    runtime_fields = _runtime_adapter_fields()
    if runtime_fields is None:
        errors.append("runtime_adapter_source_contract_unreadable")
    else:
        adapter = ontology.get("adapter_token_inventory")
        ranges = ontology.get("bounded_token_ranges")
        if not isinstance(adapter, dict) or not isinstance(ranges, dict):
            errors.append("runtime_adapter_inventory_missing")
        else:
            for field in sorted(runtime_fields):
                state_key = f"runtime_{field}_state"
                if set((adapter.get(state_key) or [])) != {"observed", "not_observed", "unknown"}:
                    errors.append(f"runtime_adapter_state_domain_incomplete:{field}")
                value_key = f"runtime_{field}_value"
                if field == "step_budget":
                    limits = ranges.get(value_key)
                    if (not isinstance(limits, dict) or type(limits.get("minimum")) is not int or
                            type(limits.get("maximum")) is not int or
                            limits["minimum"] < 0 or limits["maximum"] < limits["minimum"]):
                        errors.append("runtime_adapter_value_range_incomplete:step_budget")
                elif not isinstance(adapter.get(value_key), list) or not adapter[value_key]:
                    errors.append(f"runtime_adapter_value_domain_incomplete:{field}")
    source_emitted = ontology.get("source_emitted_enum_values")
    if not isinstance(source_emitted, dict) or set(source_emitted) != SOURCE_EMITTED_ENUM_CONTRACT_KEYS:
        errors.append("source_emitted_enum_contract_incomplete")
    else:
        for key, values in source_emitted.items():
            if (not isinstance(values, list) or not values or
                    any(not isinstance(value, str) or not value or "=" in value or
                        any(char in value for char in "\r\n") for value in values)):
                errors.append(f"invalid_source_emitted_enum_values:{key}")
                continue
            missing = sorted(set(values) - TOKEN_ENUM_DOMAINS.get(key, frozenset()))
            if missing:
                errors.append(f"source_emitted_enum_domain_mismatch:{key}:{','.join(missing)}")
    return errors


def _runtime_adapter_fields() -> set[str] | None:
    """Read the exact core-field contract from the production encoder."""
    path = Path(__file__).resolve().with_name("audit_web_observation.py")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    matches: list[set[str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "encode_successor":
            continue
        for child in ast.walk(node):
            if not isinstance(child, ast.Assign) or not any(
                    isinstance(target, ast.Name) and target.id == "required" for target in child.targets):
                continue
            if not isinstance(child.value, ast.Set):
                return None
            values = [item.value for item in child.value.elts if isinstance(item, ast.Constant) and isinstance(item.value, str)]
            if len(values) != len(child.value.elts) or not values or len(values) != len(set(values)):
                return None
            matches.append(set(values))
    return matches[0] if len(matches) == 1 else None


def declared_collector_inventory() -> tuple[list[str], dict]:
    """Return every finite token coordinate produced by the current sources."""
    root = Path(__file__).resolve().parents[1]
    ontology = _ontology()
    tokens: set[str] = set()
    errors = _validate_closed_source_contract(ontology)

    # Emitter-owned enum domains. A few source-only aliases are intentionally
    # reserved as append-only compatibility coordinates; no input path can
    # serialize an unlisted category.
    for prefix, values in TOKEN_ENUM_DOMAINS.items():
        tokens.update(_safe_token(prefix, value) for value in values)
    for key in COUNT_KEYS:
        tokens.update(_safe_token(key, value) for value in COUNT_BUCKET_VALUES)
    for key in LENGTH_KEYS:
        tokens.update(_safe_token(key, value) for value in LENGTH_BUCKET_VALUES)
    for key in SHAPE_KEYS:
        tokens.update(_safe_token(key, value) for value in SHAPE_VALUES)

    axes = dict(ontology.get("axes") or {})
    for axis, spec in axes.items():
        axis = str(axis)
        presence = str(spec.get("presence_token") or f"{axis}_presence")
        tokens.update({_safe_token(presence, "observed"), _safe_token(presence, "not_observed")})
        tokens.update({_safe_token("axis_begin", axis), _safe_token("axis_end", axis)})
        for field in list(spec.get("fields") or []):
            field = str(field)
            key = f"{axis}_field_{field}"
            # The builder reserves presence states independently of each
            # projected value domain; capacity mirrors both contracts.
            tokens.update(_safe_token(key, state) for state in ("observed", "absent", "not_observed", "unknown"))
            try:
                declared = declared_field_output_values(axis, field)
                tokens.update(_safe_token(key, value) for value in declared)
            except (TypeError, ValueError):
                errors.append(f"field_projection_unclassified:{axis}:{field}")
        for prefix, values in dict(spec.get("token_inventory") or {}).items():
            tokens.update(_safe_token(str(prefix), value) for value in values)

    # Task/runtime extension is declared by ontology and the live task-budget
    # source, not inferred from any page or target row.
    for prefix, values in dict(ontology.get("adapter_token_inventory") or {}).items():
        tokens.update(_safe_token(str(prefix), value) for value in values)
    for prefix, bounds in dict(ontology.get("bounded_token_ranges") or {}).items():
        minimum, maximum = bounds.get("minimum"), bounds.get("maximum")
        if type(minimum) is not int or type(maximum) is not int or minimum > maximum or maximum - minimum > 10000:
            errors.append(f"invalid_bounded_range:{prefix}")
            continue
        tokens.update(_safe_token(str(prefix), value) for value in range(minimum, maximum + 1))

    minimum, maximum = task_budget_bounds()
    tokens.update(_safe_token(key, value) for key in (
        "belief_step_budget", "belief_and_replay_field_step_budget", "runtime_step_budget_value"
    ) for value in range(maximum + 1))
    tokens.update(_safe_token("http_event_index", f"i{index:02d}") for index in range(1, 21))
    tokens.update(_safe_token("browser_action_event_index", f"i{index:02d}") for index in range(1, 21))
    tokens.update({_safe_token("http_event_boundary", "begin"), _safe_token("http_event_boundary", "end")})
    tokens.update({_safe_token("browser_action_event_boundary", "begin"), _safe_token("browser_action_event_boundary", "end")})
    tokens.update({_safe_token("runtime_extension", "begin"), _safe_token("runtime_extension", "end")})
    tokens.update({_safe_token("chunk_boundary", "begin"), _safe_token("chunk_boundary", "end")})
    tokens.update(_safe_token("chunk_digest", f"b{index:02x}") for index in range(256))

    ast_tokens, ast_contract = declared_topology_inventory()
    tokens.update(ast_tokens)

    rules_path = root / "research" / "improvement_rules.json"
    rules = json.loads(rules_path.read_text(encoding="utf-8")) if rules_path.exists() else {}
    role_taxonomy = dict((rules.get("pg331_vocabulary_contract_current") or {}).get("parameter_role_taxonomy") or {})
    tokens.update(_safe_token("param_role", role) for role in role_taxonomy.get("roles") or [])

    source_paths = (
        "app/pg331_web_tokenizer.py", "app/audit_collector_coordinates.py", "app/audit_ast_topology.py",
        "app/audit_web_observation.py", "app/http_history_projection.py", "app/browser_action_projection.py",
        "app/audit_task_store.py", "app/browser_source_successor.py", "app/browser_source_analysis.py",
        "research/pg331_web_token_ontology_v1.json", "research/improvement_rules.json",
    )
    source_hashes = {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in source_paths}
    errors = sorted(set(errors))
    contract = {
        "schema": "bba-declared-collector-coordinate-inventory-v4",
        "complete": not errors,
        "scope": "finite tokenizer enums, buckets, ontology fields, task/runtime extension, and installed JavaScript grammar",
        "sample_programs_used": 0,
        "heldout_rows_used": 0,
        "oracle_labels_used": False,
        "observations_default_filled": False,
        "unknown_enum_policy": "unknown_plus_evaluator_loss",
        "open_enum_callsites": 0 if "open_enum_callsite" not in errors else 1,
        "new_task_budget_range": [minimum, maximum],
        "remaining_budget_range": [0, maximum],
        "tokenizer_enum_domain_count": len(TOKEN_ENUM_DOMAINS),
        "source_emitted_enum_contract": {
            key: list(values) for key, values in sorted(dict(_ontology().get("source_emitted_enum_values") or {}).items())
        },
        "ontology_axis_count": len(axes),
        "ontology_field_count": sum(len(spec.get("fields") or []) for spec in axes.values()),
        "ast_grammar": ast_contract,
        "errors": errors,
        "source_sha256": source_hashes,
    }
    return sorted(tokens), contract
