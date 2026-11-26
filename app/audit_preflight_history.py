"""Bind bounded passive HTTP history to a visible-page preflight.

This projection goes to the DeepSeek planner only. It does not alter the
Model A/B successor-token input contract and contains no wire values/bodies.
"""
import time

from .audit_runtime_contract import digest, _signature, verify_signed
from .http_history_projection import project_task_http_history


def collect_preflight_http_history(store, capture):
    """Create a signed, revision-bound history sidecar for a visible capture."""
    if (not isinstance(capture, dict) or
            not verify_signed(capture.get("receipt"), "web_baseline_observation")):
        raise ValueError("preflight_http_history_baseline_invalid")
    baseline = capture["receipt"]["body"]
    if baseline.get("capture_surface") != "electron_visible_browserview":
        return None
    task_id, capture_id = baseline.get("task_id"), baseline.get("visible_capture_id")
    if not isinstance(task_id, str) or not isinstance(capture_id, str):
        raise ValueError("preflight_http_history_capture_binding_missing")
    task = store.get(task_id)
    if (task.get("status") != "preflight" or task.get("revision") != baseline.get("revision") or
            task.get("target_origin") != baseline.get("origin")):
        raise ValueError("preflight_http_history_revision_changed")

    projection = project_task_http_history(store, task)
    from .browser_source_successor import normalize_task_http_history_for_model
    model_projection = normalize_task_http_history_for_model(
        projection, current_capture_id=capture_id)
    issued_at = time.time()
    expires_at = min(float(baseline["expires_at"]), issued_at + 300)
    if expires_at <= issued_at:
        raise ValueError("preflight_http_history_expired")
    body = {
        "kind": "preflight_http_history_observation",
        "schema": "bba-preflight-http-history-v1",
        "task_id": task_id,
        "task_revision": baseline["revision"],
        "session_id": baseline["session_id"],
        "source_sha256": baseline["source_sha256"],
        "capture_id": capture_id,
        "baseline_receipt_sha256": digest(baseline),
        "projection_sha256": digest(projection),
        "model_projection_sha256": digest(model_projection),
        "observation_count": projection["observation_count"],
        "included_count": projection["included_count"],
        "truncated": projection["truncated"],
        "window_truncated": projection.get("window_truncated", False),
        "issued_at": issued_at,
        "expires_at": expires_at,
    }
    return {"projection": projection,
        "receipt": {"body": body, "signature": _signature(body)}}


def verify_preflight_http_history(evidence, capture):
    """Validate task/revision/page binding and return only the safe model view."""
    from .browser_source_successor import normalize_task_http_history_for_model

    if not isinstance(evidence, dict) or set(evidence) != {"projection", "receipt"}:
        raise ValueError("preflight_http_history_envelope_invalid")
    receipt = evidence["receipt"]
    if not verify_signed(receipt, "preflight_http_history_observation"):
        raise ValueError("preflight_http_history_receipt_invalid")
    baseline_receipt = capture.get("receipt") if isinstance(capture, dict) else None
    if not verify_signed(baseline_receipt, "web_baseline_observation"):
        raise ValueError("preflight_http_history_baseline_invalid")
    baseline = baseline_receipt["body"]
    body = receipt["body"]
    expected = {
        "kind", "schema", "task_id", "task_revision", "session_id", "source_sha256",
        "capture_id", "baseline_receipt_sha256", "projection_sha256",
        "model_projection_sha256", "observation_count", "included_count",
        "truncated", "window_truncated", "issued_at", "expires_at",
    }
    if (set(body) != expected or body.get("schema") != "bba-preflight-http-history-v1" or
            body.get("task_id") != baseline.get("task_id") or
            body.get("task_revision") != baseline.get("revision") or
            body.get("session_id") != baseline.get("session_id") or
            body.get("source_sha256") != baseline.get("source_sha256") or
            body.get("capture_id") != baseline.get("visible_capture_id") or
            body.get("baseline_receipt_sha256") != digest(baseline) or
            baseline.get("capture_surface") != "electron_visible_browserview" or
            type(body.get("task_revision")) is not int or
            type(body.get("observation_count")) is not int or
            type(body.get("included_count")) is not int or
            type(body.get("truncated")) is not bool or
            type(body.get("window_truncated")) is not bool):
        raise ValueError("preflight_http_history_scope_mismatch")
    now = time.time()
    issued_at, expires_at = body.get("issued_at"), body.get("expires_at")
    if (not isinstance(issued_at, (int, float)) or not isinstance(expires_at, (int, float)) or
            not now - 300 <= issued_at <= now < expires_at <= min(
                baseline.get("expires_at", 0), issued_at + 300)):
        raise ValueError("preflight_http_history_expired")
    projection = evidence["projection"]
    if (not isinstance(projection, dict) or digest(projection) != body["projection_sha256"] or
            any(projection.get(key) != body[key] for key in (
                "observation_count", "included_count", "truncated")) or
            projection.get("window_truncated", False) != body["window_truncated"]):
        raise ValueError("preflight_http_history_projection_mismatch")
    model_projection = normalize_task_http_history_for_model(
        projection, current_capture_id=body["capture_id"])
    if digest(model_projection) != body["model_projection_sha256"]:
        raise ValueError("preflight_http_history_model_projection_mismatch")
    return model_projection, body
