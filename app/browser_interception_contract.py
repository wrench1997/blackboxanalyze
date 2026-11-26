"""Validation and privacy-bounded projection for Chromium Fetch interception events."""
from __future__ import annotations

import re
import uuid
from collections.abc import Mapping

from .http_history_projection import safe_route_path

_METHOD_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'*+-.^_`|~"
_RESOURCE_TYPE = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_PATH_CONTROL = re.compile(r"[\x00-\x20\x7f]")
_MAX_BODY_BYTES = 64 * 1024 * 1024
_START_STATES = {"paused", "rejected_over_capacity"}
_NEXT_STATES = {
    "paused": {"continuing", "dropping", "blocked_by_pause", "result_unknown"},
    "continuing": {"continued", "result_unknown"},
    "dropping": {"dropped", "result_unknown"},
    "blocked_by_pause": {"result_unknown"},
    "rejected_over_capacity": {"result_unknown"},
}


def _uuid(value: object) -> bool:
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except (TypeError, ValueError, AttributeError):
        return False


def validate_browser_interception_records(origin: object, expected_origin: str,
                                           records: object) -> list[dict]:
    """Accept only redacted request metadata and explicit user/Chromium outcomes."""
    if origin != expected_origin:
        raise ValueError("interception_origin_mismatch")
    if not isinstance(records, list) or not 1 <= len(records) <= 100:
        raise ValueError("invalid_browser_interception_batch")
    required = {"record_id", "revision", "method", "path", "resource_type",
                "body_present", "body_bytes", "state"}
    allowed = required | {"modified", "modified_component"}
    result = []
    for item in records:
        if not isinstance(item, dict) or not required <= set(item) or not set(item) <= allowed:
            raise ValueError("invalid_browser_interception_record")
        if not _uuid(item["record_id"]):
            raise ValueError("invalid_browser_interception_id")
        revision = item["revision"]
        if type(revision) is not int or not 1 <= revision <= 8:
            raise ValueError("invalid_browser_interception_revision")
        method = item["method"]
        if (not isinstance(method, str) or not 1 <= len(method) <= 32 or
                not method.isascii() or not method.isupper() or
                any(char not in _METHOD_CHARS for char in method)):
            raise ValueError("invalid_browser_interception_method")
        path = item["path"]
        if (not isinstance(path, str) or not path.startswith("/") or path.startswith("//") or
                len(path) > 1024 or any(char in path for char in ("?", "#", "\\")) or
                _PATH_CONTROL.search(path)):
            raise ValueError("invalid_browser_interception_path")
        resource_type = item["resource_type"]
        if not isinstance(resource_type, str) or not _RESOURCE_TYPE.fullmatch(resource_type):
            raise ValueError("invalid_browser_interception_resource_type")
        body_present = item["body_present"]
        body_bytes = item["body_bytes"]
        if type(body_present) is not bool:
            raise ValueError("invalid_browser_interception_body_flag")
        if type(body_bytes) is not int or not 0 <= body_bytes <= _MAX_BODY_BYTES:
            raise ValueError("invalid_browser_interception_body_size")
        if not body_present and body_bytes != 0:
            raise ValueError("invalid_browser_interception_body_size")
        modified = item.get("modified", False)
        if type(modified) is not bool:
            raise ValueError("invalid_browser_interception_modified_flag")
        state = item["state"]
        if not isinstance(state, str) or state not in {
                "paused", "continuing", "dropping", "continued", "dropped",
                "blocked_by_pause", "result_unknown", "rejected_over_capacity"}:
            raise ValueError("invalid_browser_interception_state")
        modified_component = item.get("modified_component")
        if modified_component is not None:
            if (not isinstance(modified_component, str) or
                    modified_component not in {"path", "query_value", "post_form_value"} or
                    not modified or state not in {"continuing", "continued", "result_unknown"}):
                raise ValueError("invalid_browser_interception_modified_component")
            if modified_component in {"path", "query_value"} and (method != "GET" or body_present):
                raise ValueError("invalid_browser_interception_modified_component")
            if modified_component == "post_form_value" and (method != "POST" or not body_present):
                raise ValueError("invalid_browser_interception_modified_component")
        normalized = {
            "record_id": item["record_id"], "revision": revision, "method": method,
            "path": path, "resource_type": resource_type,
            "body_present": body_present, "body_bytes": body_bytes,
            "modified": modified, "state": state,
        }
        if modified_component is not None:
            normalized["modified_component"] = modified_component
        result.append(normalized)
    return result


def validate_interception_transitions(records: list[dict], previous: dict[str, dict]) -> dict[str, dict]:
    """Require a single ordered, monotone history for each intercepted request."""
    latest = {key: dict(value) for key, value in previous.items()}
    for source_record in records:
        record = dict(source_record)
        record.setdefault("modified", False)
        old = latest.get(record["record_id"])
        if old is None:
            if (record["revision"] != 1 or record["state"] not in _START_STATES or
                    record["modified"]):
                raise ValueError("invalid_browser_interception_transition")
        else:
            allowed = _NEXT_STATES.get(old["state"], set())
            if record["revision"] != old["revision"] + 1 or record["state"] not in allowed:
                raise ValueError("invalid_browser_interception_transition")
            if any(old[key] != record[key] for key in (
                    "method", "resource_type", "body_present", "body_bytes")):
                raise ValueError("browser_interception_identity_changed")
            changed_path = old["path"] != record["path"]
            changed_flag = old.get("modified", False) != record["modified"]
            changed_component = old.get("modified_component") != record.get("modified_component")
            if changed_path or changed_flag or changed_component:
                component = record.get("modified_component")
                valid_edit = (
                    (component == "path" and changed_path) or
                    (component in {"query_value", "post_form_value"} and not changed_path) or
                    (component is None and changed_path)  # pre-component path-edit clients
                )
                component_contract = (
                    (component in {"path", "query_value"} and record["method"] == "GET" and
                     record["body_present"] is False) or
                    (component == "post_form_value" and record["method"] == "POST" and
                     record["body_present"] is True) or
                    (component is None and record["method"] == "GET" and
                     record["body_present"] is False)
                )
                if (old["state"] != "paused" or record["state"] != "continuing" or
                        old.get("modified", False) is not False or record["modified"] is not True or
                        not valid_edit or not component_contract):
                    raise ValueError("browser_interception_identity_changed")
        latest[record["record_id"]] = record
    return latest


def project_browser_interceptions(event_rows, *, max_records: int = 50) -> dict:
    """Fold persisted transitions into a redacted task-report summary."""
    transitions: dict[str, list[dict]] = {}
    details: dict[str, dict] = {}
    for row in event_rows:
        if isinstance(row, Mapping):
            kind, payload = row.get("type"), row.get("payload", {})
            sequence, created_at = row.get("sequence"), row.get("created_at")
        else:
            mapping = getattr(row, "_mapping", None)
            if mapping is not None:
                kind, payload = mapping.get("type"), mapping.get("payload", {})
                sequence, created_at = mapping.get("sequence"), mapping.get("created_at")
            else:
                kind, payload = row[0], row[1]
                sequence, created_at = None, None
        if kind != "browser_interception_batch" or not isinstance(payload, dict):
            continue
        for record in payload.get("records", []):
            if not isinstance(record, dict) or not _uuid(record.get("record_id")):
                continue
            record_id = record["record_id"]
            transitions.setdefault(record_id, []).append({
                "revision": record.get("revision"), "state": record.get("state"),
                "event_sequence": sequence, "created_at": created_at,
            })
            details[record_id] = record

    entries = []
    state_counts: dict[str, int] = {}
    for record_id, record in details.items():
        history = transitions.get(record_id, [])
        latest = history[-1] if history else {}
        state = latest.get("state", "unknown")
        state_counts[state] = state_counts.get(state, 0) + 1
        entries.append({
            "record_id": record_id,
            "method": record.get("method"),
            "path_shape": safe_route_path(record.get("path", "/"))
                if isinstance(record.get("path"), str) else "/",
            "resource_type": record.get("resource_type"),
            "body_present": record.get("body_present") is True,
            "body_bytes": record.get("body_bytes") if type(record.get("body_bytes")) is int else 0,
            "modified": record.get("modified") is True,
            **({"modified_component": record["modified_component"]}
               if isinstance(record.get("modified_component"), str) and
                  record["modified_component"] in {"path", "query_value", "post_form_value"} else {}),
            "final_state": state,
            "transitions": history,
        })
    recent = entries[-max_records:]
    return {
        "state": "observed" if entries else "not_observed",
        "request_count": len(entries),
        "transition_count": sum(len(history) for history in transitions.values()),
        "state_counts": state_counts,
        "modified_request_count": sum(entry["modified"] for entry in entries),
        "included_count": len(recent),
        "truncated": len(entries) > len(recent),
        "recent_requests": recent,
        "classification": "client_interception_not_vulnerability_evidence",
    }
