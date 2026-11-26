"""Privacy-bounded projection of observed Chromium request metadata."""
from __future__ import annotations

import hashlib
import json
import re
import uuid


MAX_HTTP_HISTORY_ROWS = 20
MAX_TASK_EVENT_WINDOW = 500
RESPONSE_SHAPE_SCHEMA = "bba-http-response-shape-v1"
REQUEST_SHAPE_SCHEMA_V1 = "bba-http-request-shape-v1"
REQUEST_SHAPE_SCHEMA = "bba-http-request-shape-v2"
MANUAL_REPLAY_COMPARISON_SCHEMA = "bba-manual-http-replay-comparison-v1"
MANUAL_REPLAY_COMPARISON_SCHEMA_V2 = "bba-manual-http-replay-comparison-v2"
MANUAL_REPLAY_CLASSIFICATION = "client_observation_not_vulnerability_evidence"
_RESPONSE_STATES = {"observed", "partial", "not_observed"}
_CONTENT_TYPE_CLASSES = {
    "html", "json", "javascript", "css", "xml", "image", "font", "media",
    "document", "other", "unknown", "not_observed",
}
_DECLARED_LENGTH_BUCKETS = {
    "0-255", "256-1023", "1024-4095", "4096-16383", "16384+", "unknown", "not_observed",
}
_REQUEST_MEDIA_TYPE_CLASSES = {"urlencoded", "multipart", "json", "text", "binary", "other", "unknown"}
_REQUEST_BODY_SHAPES = {
    "empty", "urlencoded_pairs", "json_object", "json_array", "json_scalar",
    "multipart_parts", "opaque", "not_observed",
}
_REQUEST_COUNT_BUCKETS = {"0", "1", "2-3", "4-7", "8-15", "16+", "unknown", "not_observed"}
_REQUEST_SHAPE_FIELDS = {
    "schema", "state", "media_type_class", "body_shape", "item_count_bucket", "body_length_bucket",
}
_REQUEST_SHAPE_FIELDS_V2 = _REQUEST_SHAPE_FIELDS | {
    "encoding_chain", "charset_class", "parameter_projection_state", "parameters_truncated", "parameters",
}
_REQUEST_ENCODINGS = {
    "none", "url_percent", "form_urlencoded", "json_utf8", "multipart", "mixed", "unknown", "not_observed",
}
_REQUEST_CHARSETS = {"utf8", "legacy", "other", "unknown", "not_observed"}
_PARAMETER_PROJECTION_STATES = {"observed", "partial", "not_observed"}
_PARAMETER_PLACEMENTS = {"query", "body"}
_PARAMETER_ROLES = {
    "security_token_hint", "credential_hint", "account_identifier_hint", "contact_hint",
    "query_text_hint", "filter_choice_hint", "sort_direction_hint", "pagination_hint",
    "record_identifier_hint", "form_field", "json_field", "json_value", "query_parameter", "unknown",
}
_PARAMETER_NAME_SHAPES = {"empty", "alpha", "word_mixed", "mixed", "not_observed"}
_PARAMETER_VALUE_TYPES = {
    "empty", "numeric", "alpha", "word_mixed", "mixed", "boolean", "null", "object", "array", "not_observed",
}
_MAX_REQUEST_PARAMETERS = 32
_MANUAL_REPLAY_BODY_STATES = {"complete", "truncated", "partial", "unavailable", "not_observed"}
_MANUAL_REPLAY_DELTA_STATES = {"unchanged", "changed", "inconclusive"}
_TRANSPORT_ERROR_CLASSES = {"name_resolution", "connection", "timeout", "tls", "blocked", "aborted", "other"}
_SAFE_QUERY_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,31}\Z")
_SENSITIVE_QUERY_KEY = re.compile(
    r"(?:auth|cookie|csrf|credential|jwt|key|password|passwd|secret|session|signature|token)",
    re.IGNORECASE,
)
_UUID_SEGMENT = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\Z",
    re.IGNORECASE,
)
_HEX_SECRET = re.compile(r"[0-9a-f]{20,}\Z", re.IGNORECASE)
_SAFE_PATH_SEGMENT = re.compile(r"[A-Za-z0-9._~-]{1,48}\Z")


def validate_response_shape(value: dict) -> dict:
    """Validate the compact response facts accepted from the desktop observer.

    Bodies, header values, redirect URLs, and raw media types are deliberately
    outside this contract. The schema remains optional for older clients.
    """
    required = {
        "schema", "state", "content_type_class", "declared_length_bucket",
        "redirect_count", "redirect_statuses",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("invalid_browser_response_shape")
    state = value["state"]
    content_type = value["content_type_class"]
    length_bucket = value["declared_length_bucket"]
    redirect_count = value["redirect_count"]
    redirect_statuses = value["redirect_statuses"]
    if (value["schema"] != RESPONSE_SHAPE_SCHEMA or not isinstance(state, str) or
            state not in _RESPONSE_STATES):
        raise ValueError("invalid_browser_response_shape")
    if (not isinstance(content_type, str) or content_type not in _CONTENT_TYPE_CLASSES or
            not isinstance(length_bucket, str) or length_bucket not in _DECLARED_LENGTH_BUCKETS):
        raise ValueError("invalid_browser_response_shape")
    if (type(redirect_count) is not int or not 0 <= redirect_count <= 10000 or
            not isinstance(redirect_statuses, list) or len(redirect_statuses) > 10 or
            any(type(status) is not int or not 300 <= status <= 399 for status in redirect_statuses) or
            redirect_count < len(redirect_statuses)):
        raise ValueError("invalid_browser_response_shape")
    if state == "observed":
        if content_type == "not_observed":
            raise ValueError("invalid_browser_response_shape")
    elif state == "partial":
        if (redirect_count < 1 or content_type != "not_observed" or
                length_bucket != "not_observed"):
            raise ValueError("invalid_browser_response_shape")
    elif (content_type != "not_observed" or length_bucket != "not_observed" or
          redirect_count != 0 or redirect_statuses):
        raise ValueError("invalid_browser_response_shape")
    return {
        "schema": RESPONSE_SHAPE_SCHEMA,
        "state": state,
        "content_type_class": content_type,
        "declared_length_bucket": length_bucket,
        "redirect_count": redirect_count,
        "redirect_statuses": list(redirect_statuses),
    }


def validate_manual_replay_comparison(value: dict, observation_id: str, method: str | None = None) -> dict:
    """Validate a body-free manual GET or explicitly acknowledged POST comparison receipt."""
    common_fields = {"schema", "mode", "baseline_observation_id", "body_capture_state",
                     "comparison", "classification"}
    if not isinstance(value, dict):
        raise ValueError("invalid_manual_http_replay_comparison")
    schema = value.get("schema")
    if schema == MANUAL_REPLAY_COMPARISON_SCHEMA:
        fields = common_fields
        modes = {"baseline", "query_variant"}
        bound_method = "GET"
    elif schema == MANUAL_REPLAY_COMPARISON_SCHEMA_V2:
        fields = common_fields | {"method", "read_only_confirmed"}
        modes = {"baseline", "form_variant"}
        bound_method = "POST"
    else:
        raise ValueError("invalid_manual_http_replay_comparison")
    if set(value) != fields:
        raise ValueError("invalid_manual_http_replay_comparison")
    try:
        normalized_observation_id = str(uuid.UUID(observation_id))
        baseline_observation_id = str(uuid.UUID(value["baseline_observation_id"]))
    except (TypeError, ValueError, AttributeError):
        raise ValueError("invalid_manual_http_replay_comparison") from None
    mode = value["mode"]
    body_capture_state = value["body_capture_state"]
    if (normalized_observation_id != observation_id or
            baseline_observation_id != value["baseline_observation_id"] or
            value["schema"] != schema or
            value["classification"] != MANUAL_REPLAY_CLASSIFICATION or
            not isinstance(mode, str) or mode not in modes or
            (method is not None and method != bound_method) or
            (schema == MANUAL_REPLAY_COMPARISON_SCHEMA_V2 and
             (value.get("method") != "POST" or value.get("read_only_confirmed") is not True)) or
            not isinstance(body_capture_state, str) or body_capture_state not in _MANUAL_REPLAY_BODY_STATES):
        raise ValueError("invalid_manual_http_replay_comparison")
    comparison = value["comparison"]
    if mode == "baseline":
        if baseline_observation_id != observation_id or comparison is not None:
            raise ValueError("invalid_manual_http_replay_comparison")
    else:
        if (baseline_observation_id == observation_id or not isinstance(comparison, dict) or
                set(comparison) != {"status", "content_type", "body_length", "body"} or
                any(not isinstance(comparison[field], str) or
                    comparison[field] not in _MANUAL_REPLAY_DELTA_STATES for field in comparison)):
            raise ValueError("invalid_manual_http_replay_comparison")
        comparison = {field: comparison[field] for field in (
            "status", "content_type", "body_length", "body")}
    return {
        "schema": schema,
        "mode": mode,
        "baseline_observation_id": baseline_observation_id,
        "body_capture_state": body_capture_state,
        "comparison": comparison,
        "classification": MANUAL_REPLAY_CLASSIFICATION,
        **({"method": "POST", "read_only_confirmed": True}
           if schema == MANUAL_REPLAY_COMPARISON_SCHEMA_V2 else {}),
    }


def manual_replay_route_identity(item: dict):
    """Return a matched-comparison identity without retaining submitted values."""
    if not isinstance(item, dict):
        return None
    keys = item.get("query_keys")
    method = item.get("method")
    path = item.get("path")
    resource_type = item.get("resource_type")
    if (not isinstance(keys, list) or not isinstance(path, str) or
            resource_type != "http_replay"):
        return None
    base = (method, path, tuple(keys), resource_type)
    if method == "GET":
        return base
    if method != "POST":
        return None
    try:
        shape = validate_request_shape(item.get("request_shape"))
    except (TypeError, ValueError):
        return None
    if (shape.get("schema") != REQUEST_SHAPE_SCHEMA or shape.get("state") != "observed" or
            shape.get("media_type_class") != "urlencoded" or shape.get("body_shape") != "urlencoded_pairs" or
            shape.get("charset_class") != "utf8" or
            shape.get("encoding_chain") not in {"form_urlencoded", "mixed"} or
            shape.get("parameter_projection_state") != "observed" or
            shape.get("parameters_truncated") is not False or
            shape.get("item_count_bucket") in {"unknown", "not_observed"}):
        return None
    body_parameters = [row for row in shape["parameters"] if row["placement"] == "body"]
    if (not body_parameters or len(body_parameters) != len(set(row["order"] for row in body_parameters)) or
            any(row["role"] in {"security_token_hint", "credential_hint"} for row in body_parameters)):
        return None
    structure = tuple((row["role"], row["name_shape"], row["presence"], row["order"])
                      for row in body_parameters)
    return base + (("urlencoded_form_v2", shape["item_count_bucket"], structure),)


def _project_response_shape(value):
    if value is None:
        return None
    try:
        return validate_response_shape(value)
    except (TypeError, ValueError):
        # A corrupt legacy event must not smuggle arbitrary fields into the
        # model context or be mistaken for an empty/negative response.
        return {"schema": RESPONSE_SHAPE_SCHEMA, "state": "invalid"}


def validate_request_shape(value: dict) -> dict:
    """Validate a bounded request shape; names, values, bytes and paths are excluded."""
    if not isinstance(value, dict):
        raise ValueError("invalid_browser_request_shape")
    schema = value.get("schema")
    is_v1 = schema == REQUEST_SHAPE_SCHEMA_V1
    required = _REQUEST_SHAPE_FIELDS if is_v1 else _REQUEST_SHAPE_FIELDS_V2
    if set(value) != required or schema != (REQUEST_SHAPE_SCHEMA_V1 if is_v1 else REQUEST_SHAPE_SCHEMA):
        raise ValueError("invalid_browser_request_shape")
    state = value.get("state")
    media_type = value.get("media_type_class")
    body_shape = value.get("body_shape")
    item_count = value.get("item_count_bucket")
    length_bucket = value.get("body_length_bucket")
    if (state not in {"observed", "not_observed"} or
            media_type not in _REQUEST_MEDIA_TYPE_CLASSES or body_shape not in _REQUEST_BODY_SHAPES or
            item_count not in _REQUEST_COUNT_BUCKETS or length_bucket not in _DECLARED_LENGTH_BUCKETS):
        raise ValueError("invalid_browser_request_shape")
    if state == "not_observed":
        if (body_shape != "not_observed" or item_count != "not_observed" or
                length_bucket != "not_observed"):
            raise ValueError("invalid_browser_request_shape")
    elif body_shape == "not_observed":
        raise ValueError("invalid_browser_request_shape")
    if ((body_shape == "urlencoded_pairs" and media_type != "urlencoded") or
            (body_shape in {"json_object", "json_array", "json_scalar"} and media_type != "json") or
            (body_shape == "multipart_parts" and media_type != "multipart")):
        raise ValueError("invalid_browser_request_shape")
    if body_shape == "empty" and (item_count != "0" or length_bucket != "0-255"):
        raise ValueError("invalid_browser_request_shape")
    if body_shape in {"urlencoded_pairs", "json_object", "json_array"} and item_count in {"unknown", "not_observed"}:
        raise ValueError("invalid_browser_request_shape")
    base = {
        "schema": REQUEST_SHAPE_SCHEMA,
        "state": state,
        "media_type_class": media_type,
        "body_shape": body_shape,
        "item_count_bucket": item_count,
        "body_length_bucket": length_bucket,
    }
    if is_v1:
        base["schema"] = REQUEST_SHAPE_SCHEMA_V1
        return base

    encoding = value.get("encoding_chain")
    charset = value.get("charset_class")
    parameter_state = value.get("parameter_projection_state")
    parameters_truncated = value.get("parameters_truncated")
    parameters = value.get("parameters")
    if (encoding not in _REQUEST_ENCODINGS or charset not in _REQUEST_CHARSETS or
            parameter_state not in _PARAMETER_PROJECTION_STATES or type(parameters_truncated) is not bool or
            not isinstance(parameters, list) or len(parameters) > _MAX_REQUEST_PARAMETERS):
        raise ValueError("invalid_browser_request_shape")
    if ((parameter_state == "not_observed" and (parameters or parameters_truncated)) or
            (parameters_truncated and parameter_state != "partial")):
        raise ValueError("invalid_browser_request_shape")
    order_by_placement = {"query": 0, "body": 0}
    normalized_parameters = []
    parameter_fields = {"placement", "role", "name_shape", "value_type", "presence", "order"}
    for item in parameters:
        if (not isinstance(item, dict) or set(item) != parameter_fields or
                item.get("placement") not in _PARAMETER_PLACEMENTS or item.get("role") not in _PARAMETER_ROLES or
                item.get("name_shape") not in _PARAMETER_NAME_SHAPES or
                item.get("value_type") not in _PARAMETER_VALUE_TYPES or item.get("presence") != "present" or
                type(item.get("order")) is not int or item["order"] != order_by_placement[item["placement"]] + 1):
            raise ValueError("invalid_browser_request_shape")
        order_by_placement[item["placement"]] = item["order"]
        normalized_parameters.append({field: item[field] for field in (
            "placement", "role", "name_shape", "value_type", "presence", "order")})
    if ((encoding == "form_urlencoded" and (media_type != "urlencoded" or body_shape not in {
                "urlencoded_pairs", "opaque"})) or
            (encoding == "json_utf8" and (media_type != "json" or body_shape not in {
                "json_object", "json_array", "json_scalar"})) or
            (encoding == "multipart" and (media_type != "multipart" or body_shape not in {
                "multipart_parts", "opaque"})) or
            (encoding == "url_percent" and not any(p["placement"] == "query" for p in normalized_parameters))):
        raise ValueError("invalid_browser_request_shape")
    return {**base, "encoding_chain": encoding, "charset_class": charset,
        "parameter_projection_state": parameter_state, "parameters_truncated": parameters_truncated,
        "parameters": normalized_parameters}


def _project_request_shape(value):
    if value is None:
        return None
    try:
        return validate_request_shape(value)
    except (TypeError, ValueError):
        # Never let raw or malformed body metadata enter model context.
        schema = value.get("schema") if isinstance(value, dict) else None
        return {"schema": schema if schema in {REQUEST_SHAPE_SCHEMA_V1, REQUEST_SHAPE_SCHEMA}
            else REQUEST_SHAPE_SCHEMA, "state": "invalid"}


def transport_error_class(value):
    if not isinstance(value, str) or not re.fullmatch(r"net::ERR_[A-Z0-9_]{1,56}", value):
        return None
    error = value.removeprefix("net::ERR_")
    if error in {"NAME_NOT_RESOLVED", "NAME_RESOLUTION_FAILED", "DNS_SERVER_FAILED"}:
        return "name_resolution"
    if error.startswith("CERT_") or error.startswith("SSL_"):
        return "tls"
    if error.startswith("CONNECTION_"):
        return "connection"
    if error == "TIMED_OUT":
        return "timeout"
    if error in {"BLOCKED_BY_CLIENT", "BLOCKED_BY_RESPONSE"}:
        return "blocked"
    if error == "ABORTED":
        return "aborted"
    return "other"


def safe_route_path(path: str) -> str:
    """Keep useful route names while replacing common ID/token-shaped segments."""
    parts = path.split("/")
    safe = []
    for part in parts:
        if not part:
            safe.append("")
        elif (len(part) > 48 or "@" in part or "=" in part or
              not _SAFE_PATH_SEGMENT.fullmatch(part) or
              part.isdigit() or _UUID_SEGMENT.fullmatch(part) or _HEX_SECRET.fullmatch(part)):
            safe.append("{segment}")
        else:
            safe.append(part)
    return "/".join(safe)[:160] or "/"


# Keep the private name for existing internal callers; report projections use
# the public helper so source paths receive the same privacy treatment.
_safe_path = safe_route_path


def project_http_history(event_rows):
    """Return only recent method/route-shape/status metadata; never URL values or bodies."""
    event_rows = list(event_rows)
    known_capture_ids = set()
    observations = []
    observations_by_id = {}
    duplicate_observation_ids = set()
    seen_binding_ids = set()
    actions_by_id = {}
    duplicate_action_ids = set()
    seen_submission_action_ids = set()
    manual_baselines = {}
    invalid_manual_baseline_ids = set()
    manual_link_rows = []
    for row in event_rows:
        if isinstance(row, dict):
            kind, payload = row.get("type"), row.get("payload", {})
        else:
            kind, payload = row[0], row[1]
        if kind != "browser_action_batch" or not isinstance(payload, dict):
            continue
        for action in payload.get("records", []):
            if not isinstance(action, dict) or not isinstance(action.get("action_id"), str):
                continue
            action_id = action["action_id"]
            if action_id in actions_by_id:
                duplicate_action_ids.add(action_id)
                actions_by_id.pop(action_id, None)
            elif action_id not in duplicate_action_ids:
                actions_by_id[action_id] = action
    for row in event_rows:
        if isinstance(row, dict):
            kind, payload = row.get("type"), row.get("payload", {})
        else:
            kind, payload = row[0], row[1]
        if kind == "browser_source_analysis" and isinstance(payload, dict):
            value = payload.get("capture_id")
            try:
                normalized = str(uuid.UUID(value))
            except (TypeError, ValueError, AttributeError):
                continue
            if normalized == value:
                known_capture_ids.add(normalized)
            continue
        if kind == "browser_response_page_binding_batch" and isinstance(payload, dict):
            for binding in payload.get("bindings", []):
                if not isinstance(binding, dict):
                    continue
                observation_id = binding.get("observation_id")
                capture_value = binding.get("response_page_capture_id")
                target = observations_by_id.get(observation_id) if isinstance(observation_id, str) else None
                if target is None:
                    continue
                try:
                    normalized_observation_id = str(uuid.UUID(observation_id))
                    capture_id = str(uuid.UUID(capture_value))
                except (TypeError, ValueError, AttributeError):
                    target.pop("response_page_capture_id", None)
                    target["response_page_capture_binding_state"] = "invalid"
                    continue
                if (normalized_observation_id != observation_id or capture_id != capture_value or
                        observation_id in duplicate_observation_ids or observation_id in seen_binding_ids or
                        capture_id not in known_capture_ids or
                        ("response_page_capture_id" in target and target["response_page_capture_id"] != capture_id)):
                    target.pop("response_page_capture_id", None)
                    target["response_page_capture_binding_state"] = "invalid"
                    continue
                target["response_page_capture_id"] = capture_id
                target.pop("response_page_capture_binding_state", None)
                seen_binding_ids.add(observation_id)
                submission_state = binding.get("form_submission_state")
                if submission_state in {"matched_unique", "ambiguous", "not_observed"}:
                    target["form_submission_binding"] = submission_state
                elif submission_state is not None:
                    target["form_submission_binding"] = "invalid"
                if submission_state == "matched_unique":
                    action_id = binding.get("form_submission_action_id")
                    request_capture_id = binding.get("request_page_capture_id")
                    action = actions_by_id.get(action_id) if isinstance(action_id, str) else None
                    valid = (
                        action_id not in seen_submission_action_ids and
                        action_id not in duplicate_action_ids and
                        isinstance(action, dict) and action.get("event_type") == "submit" and
                        action.get("same_origin_form") == "yes" and
                        action.get("form_method") in {"get", "post"} and
                        action.get("form_method") == str(target.get("method", "")).casefold() and
                        target.get("resource_type") == "mainFrame" and
                        target.get("page_capture_id") == request_capture_id and
                        action.get("page_capture_id") == request_capture_id and
                        request_capture_id in known_capture_ids
                    )
                    if valid:
                        target["form_submission_binding"] = "matched_unique"
                        seen_submission_action_ids.add(action_id)
                    else:
                        target["form_submission_binding"] = "invalid"
            continue
        if kind != "browser_observation_batch" or not isinstance(payload, dict):
            continue
        for item in payload.get("observations", []):
            if not isinstance(item, dict):
                continue
            query_keys = item.get("query_keys", [])
            safe_keys = []
            dropped = 0
            for key in query_keys if isinstance(query_keys, list) else []:
                if (not isinstance(key, str) or not _SAFE_QUERY_KEY.fullmatch(key) or
                        _SENSITIVE_QUERY_KEY.search(key)):
                    dropped += 1
                elif key not in safe_keys:
                    safe_keys.append(key)
            projected = {
                "method": item.get("method"),
                "path_shape": safe_route_path(item.get("path", "/")) if isinstance(item.get("path"), str) else "/",
                "query_keys": safe_keys[:8],
                "query_key_count": len(query_keys) if isinstance(query_keys, list) else 0,
                "sensitive_or_omitted_query_key_count": dropped,
                "resource_type": item.get("resource_type"),
                "status": item.get("status"),
            }
            if "transport_error_class" in item:
                expected_error_class = transport_error_class(item.get("status"))
                supplied_error_class = item.get("transport_error_class")
                if (expected_error_class is not None and supplied_error_class == expected_error_class and
                        supplied_error_class in _TRANSPORT_ERROR_CLASSES):
                    projected["transport_error_class"] = supplied_error_class
                else:
                    projected["transport_error_class"] = "invalid"
            if "page_capture_id" in item:
                try:
                    capture_id = str(uuid.UUID(item["page_capture_id"]))
                except (TypeError, ValueError, AttributeError):
                    projected["page_capture_binding_state"] = "invalid"
                else:
                    if capture_id == item["page_capture_id"] and capture_id in known_capture_ids:
                        projected["page_capture_id"] = capture_id
                    else:
                        projected["page_capture_binding_state"] = "invalid"
            if "response_page_capture_id" in item:
                try:
                    response_capture_id = str(uuid.UUID(item["response_page_capture_id"]))
                except (TypeError, ValueError, AttributeError):
                    projected["response_page_capture_binding_state"] = "invalid"
                else:
                    if response_capture_id == item["response_page_capture_id"] and response_capture_id in known_capture_ids:
                        projected["response_page_capture_id"] = response_capture_id
                    else:
                        projected["response_page_capture_binding_state"] = "invalid"
            # Keep the hash and meaning of older task receipts stable. Newer
            # clients contribute this versioned abstract response envelope;
            # absence in an older event remains absence, never "no redirect".
            if "response_shape" in item:
                response_shape = _project_response_shape(item.get("response_shape"))
                projected["response_shape"] = response_shape or {
                    "schema": RESPONSE_SHAPE_SCHEMA, "state": "invalid",
                }
            if "request_shape" in item:
                request_shape = _project_request_shape(item.get("request_shape"))
                projected["request_shape"] = request_shape or {
                    "schema": REQUEST_SHAPE_SCHEMA, "state": "invalid",
                }
            if "manual_replay_comparison" in item:
                supplied_manual = item.get("manual_replay_comparison")
                supplied_schema = (supplied_manual.get("schema")
                    if isinstance(supplied_manual, dict) and supplied_manual.get("schema") in {
                        MANUAL_REPLAY_COMPARISON_SCHEMA, MANUAL_REPLAY_COMPARISON_SCHEMA_V2}
                    else MANUAL_REPLAY_COMPARISON_SCHEMA)
                try:
                    manual = validate_manual_replay_comparison(
                        supplied_manual, item.get("observation_id"), item.get("method"))
                except (TypeError, ValueError):
                    projected["manual_replay_comparison"] = {
                        "schema": supplied_schema,
                        "state": "invalid",
                        "classification": MANUAL_REPLAY_CLASSIFICATION,
                    }
                else:
                    query_key_tuple = tuple(query_keys) if isinstance(query_keys, list) else None
                    identity = manual_replay_route_identity(item)
                    valid_observation = (
                        item.get("method") in {"GET", "POST"} and
                        item.get("resource_type") == "http_replay" and
                        type(item.get("status")) is int and
                        isinstance(item.get("path"), str) and query_key_tuple is not None and
                        identity is not None
                    )
                    if not valid_observation:
                        projected["manual_replay_comparison"] = {
                            "schema": manual["schema"],
                            "state": "invalid",
                            "classification": MANUAL_REPLAY_CLASSIFICATION,
                        }
                    elif manual["mode"] == "baseline":
                        baseline_id = manual["baseline_observation_id"]
                        if baseline_id in manual_baselines:
                            manual_baselines.pop(baseline_id, None)
                            invalid_manual_baseline_ids.add(baseline_id)
                        elif baseline_id not in invalid_manual_baseline_ids:
                            manual_baselines[baseline_id] = identity
                        projected["manual_replay_comparison"] = {
                            "schema": manual["schema"],
                            "state": "baseline",
                            "mode": "baseline",
                            "baseline_link_state": "self",
                            "body_capture_state": manual["body_capture_state"],
                            "classification": MANUAL_REPLAY_CLASSIFICATION,
                            **({"method": "POST", "read_only_confirmed": True}
                               if manual["schema"] == MANUAL_REPLAY_COMPARISON_SCHEMA_V2 else {}),
                        }
                        manual_link_rows.append((projected, baseline_id, "baseline"))
                    else:
                        baseline_id = manual["baseline_observation_id"]
                        baseline_identity = manual_baselines.get(baseline_id)
                        if baseline_id in invalid_manual_baseline_ids:
                            link_state = "invalid"
                        elif baseline_identity is None:
                            link_state = "missing_prior_baseline"
                        elif baseline_identity != identity:
                            link_state = "invalid"
                        else:
                            link_state = "matched_prior_baseline"
                        comparison = manual["comparison"] if link_state == "matched_prior_baseline" else {
                            "status": "inconclusive", "content_type": "inconclusive",
                            "body_length": "inconclusive", "body": "inconclusive",
                        }
                        projected["manual_replay_comparison"] = {
                            "schema": manual["schema"],
                            "state": "observed" if link_state == "matched_prior_baseline" else link_state,
                            "mode": manual["mode"],
                            "baseline_link_state": link_state,
                            "body_capture_state": manual["body_capture_state"],
                            "comparison": comparison,
                            "classification": MANUAL_REPLAY_CLASSIFICATION,
                            **({"method": "POST", "read_only_confirmed": True}
                               if manual["schema"] == MANUAL_REPLAY_COMPARISON_SCHEMA_V2 else {}),
                        }
                        manual_link_rows.append((projected, baseline_id, manual["mode"]))
            observations.append(projected)
            observation_id = item.get("observation_id")
            if isinstance(observation_id, str):
                try:
                    normalized_observation_id = str(uuid.UUID(observation_id))
                except (TypeError, ValueError, AttributeError):
                    normalized_observation_id = None
                if normalized_observation_id != observation_id:
                    continue
                if observation_id in observations_by_id:
                    duplicate_observation_ids.add(observation_id)
                    observations_by_id.pop(observation_id, None)
                elif observation_id not in duplicate_observation_ids:
                    observations_by_id[observation_id] = projected
    for projected, baseline_id, mode in manual_link_rows:
        if baseline_id not in duplicate_observation_ids and baseline_id not in invalid_manual_baseline_ids:
            continue
        manual_projection = projected.get("manual_replay_comparison")
        if not isinstance(manual_projection, dict):
            continue
        if mode == "baseline":
            manual_projection.update(state="invalid", baseline_link_state="invalid")
        else:
            manual_projection.update(
                state="invalid", baseline_link_state="invalid",
                comparison={"status": "inconclusive", "content_type": "inconclusive",
                    "body_length": "inconclusive", "body": "inconclusive"})
    recent = observations[-MAX_HTTP_HISTORY_ROWS:]
    return {
        "state": "observed" if observations else "not_observed",
        "observation_count": len(observations),
        "included_count": len(recent),
        "truncated": len(observations) > len(recent),
        "recent_observations": recent,
    }


def project_task_http_history(store, task, *, event_rows=None):
    """Project the bounded, revision-consistent history window for one task.

    The task ledger is capped at 500 events per model context. The explicit
    ``window_truncated`` bit distinguishes an empty recent window from proof
    that no HTTP observations ever existed. ``event_rows`` lets callers reuse
    the exact same snapshot for other task-context fields.
    """
    task_id = task.get("id") if isinstance(task, dict) else None
    revision = task.get("revision") if isinstance(task, dict) else None
    if not isinstance(task_id, str) or type(revision) is not int or revision < 0:
        raise ValueError("invalid_task_http_history_scope")
    after = max(0, revision - MAX_TASK_EVENT_WINDOW)
    if event_rows is None:
        event_rows = store.event_list(task_id, after, MAX_TASK_EVENT_WINDOW)
    if not isinstance(event_rows, (list, tuple)):
        raise ValueError("invalid_task_http_history_window")

    window = []
    for row in event_rows:
        if not isinstance(row, dict) or row.get("task_id") != task_id:
            raise ValueError("invalid_task_http_history_window")
        sequence = row.get("sequence")
        if type(sequence) is not int or sequence < 1:
            raise ValueError("invalid_task_http_history_window")
        if after < sequence <= revision:
            window.append(row)
    window.sort(key=lambda row: row["sequence"])
    expected = list(range(after + 1, revision + 1))
    if [row["sequence"] for row in window] != expected:
        raise ValueError("incomplete_task_http_history_window")

    projection = project_http_history(window)
    projection["window_truncated"] = revision > MAX_TASK_EVENT_WINDOW
    return projection


def http_history_projection_sha256(projection) -> str:
    encoded = json.dumps(projection, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def http_history_projection_receipt_sha256(projection) -> str:
    """Hash the exact row projection used for inspection receipts.

    ``window_truncated`` describes how the bounded task event window was
    obtained, not an HTTP row. Inspection receipts and planner disclosure must
    therefore hash the same HTTP projection with that task-window bit removed.
    """
    if not isinstance(projection, dict):
        raise ValueError("invalid_http_history_projection")
    receipt_projection = dict(projection)
    receipt_projection.pop("window_truncated", None)
    return http_history_projection_sha256(receipt_projection)
