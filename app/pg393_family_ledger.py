"""PG-393 evaluator-side family ledger for the disposable codex-vuln-lab.

Family names, route paths and reviewed wire values live only on the evaluator
side.  The GPU model receives the abstract PG-392 trajectory contexts built by
the replay runner, never this ledger or any request value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlencode


TYPED_FAMILIES = (
    "reflected_xss",
    "stored_xss",
    "dom_xss_surface",
    "sql_injection",
    "ssrf_internal",
    "xxe_local_entity",
    "path_traversal",
    "csrf_state_change",
    "open_redirect",
    "logic_replay",
    "logic_boundary",
    "parameter_tampering",
    "workflow_state_machine",
    "authorization_object",
)

ADAPTER_ONLY_FAMILIES = (
    "command_injection",
    "ssti",
    "ldap_injection",
    "nosql_injection",
    "prototype_pollution",
    "deserialization",
    "jwt_claim_confusion",
    "race_condition",
    "file_upload",
)

ALL_FAMILIES = TYPED_FAMILIES + ADAPTER_ONLY_FAMILIES
ROLE_ORDER = ("candidate", "reference", "negative", "replay")


@dataclass(frozen=True)
class FamilySpec:
    family: str
    method: str
    path: str
    field_name: str | None
    variant_ref: str
    requires_stateful_reset: bool
    requires_target_adapter: bool = False


FAMILY_SPECS: Mapping[str, FamilySpec] = {
    "reflected_xss": FamilySpec("reflected_xss", "GET", "/vuln/xss", "q", "html_marker", False),
    "stored_xss": FamilySpec("stored_xss", "POST", "/vuln/stored-xss", "message", "stored_marker", True),
    "dom_xss_surface": FamilySpec("dom_xss_surface", "GET", "/vuln/dom", "source", "dom_marker", True),
    "sql_injection": FamilySpec("sql_injection", "GET", "/vuln/sql", "id", "boolean_shape", False),
    "ssrf_internal": FamilySpec("ssrf_internal", "GET", "/vuln/ssrf", "url", "loopback_metadata", False),
    "xxe_local_entity": FamilySpec("xxe_local_entity", "POST", "/vuln/xxe", None, "local_entity", False),
    "path_traversal": FamilySpec("path_traversal", "GET", "/vuln/traversal", "file", "synthetic_parent", False),
    "csrf_state_change": FamilySpec("csrf_state_change", "POST", "/vuln/csrf", "amount", "missing_token_form", True),
    "open_redirect": FamilySpec("open_redirect", "GET", "/vuln/redirect", "next", "same_origin_redirect", False),
    "logic_replay": FamilySpec("logic_replay", "POST", "/vuln/replay", "idempotency_key", "identical_replay", True),
    "logic_boundary": FamilySpec("logic_boundary", "POST", "/vuln/order", "quantity", "bounded_value_transition", True),
    "parameter_tampering": FamilySpec("parameter_tampering", "POST", "/vuln/order", "quantity", "zero_or_negative_boundary", True),
    "workflow_state_machine": FamilySpec("workflow_state_machine", "POST", "/vuln/workflow", "action", "skip_transition", True),
    "authorization_object": FamilySpec("authorization_object", "GET", "/vuln/authz/item", "object_id", "role_object_pair", True, True),
}


def _query(origin: str, path: str, values: Mapping[str, Any]) -> str:
    return f"{origin}{path}?{urlencode({str(key): str(value) for key, value in values.items()})}"


def _request(
    method: str,
    url: str,
    *,
    form: Mapping[str, Any] | None = None,
    content: bytes | None = None,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "method": method,
        "url": url,
        "headers": dict(headers or {}),
        "form": dict(form) if form is not None else None,
        "content": content,
    }


def build_wire_plan(family: str, origin: str, marker: str) -> dict[str, Any]:
    """Return one fixed evaluator plan for a typed family.

    The returned object contains reviewed local-lab request values and must
    stay on the evaluator side.  Callers must not pass it to a model.
    """

    if family not in TYPED_FAMILIES:
        raise ValueError(f"PG-393 family is not typed/sendable: {family}")
    spec = FAMILY_SPECS[family]
    marker_markup = f'<span data-sift-marker="{marker}">{marker}</span>'
    if family in {"reflected_xss", "dom_xss_surface"}:
        candidate = _request("GET", _query(origin, spec.path, {spec.field_name or "value": marker_markup}))
        control = _request("GET", _query(origin, spec.path, {spec.field_name or "value": "baseline"}))
    elif family == "stored_xss":
        candidate = _request("POST", f"{origin}{spec.path}", form={"message": marker_markup}, headers={"content-type": "application/x-www-form-urlencoded"})
        control = _request("POST", f"{origin}{spec.path}", form={"message": "baseline"}, headers={"content-type": "application/x-www-form-urlencoded"})
    elif family == "sql_injection":
        candidate = _request("GET", _query(origin, spec.path, {"id": "1 OR 1=1"}))
        control = _request("GET", _query(origin, spec.path, {"id": "1"}))
    elif family == "ssrf_internal":
        candidate = _request("GET", _query(origin, spec.path, {"url": f"{origin}/internal/metadata"}))
        control = _request("GET", _query(origin, spec.path, {"url": f"{origin}/not-internal"}))
    elif family == "xxe_local_entity":
        value = b"<!DOCTYPE lab [<!ENTITY sift 'sift-lab-marker'>]><lab>&sift;</lab>"
        candidate = _request("POST", f"{origin}{spec.path}", content=value, headers={"content-type": "application/xml"})
        control = _request("POST", f"{origin}{spec.path}", content=b"<lab />", headers={"content-type": "application/xml"})
    elif family == "path_traversal":
        candidate = _request("GET", _query(origin, spec.path, {"file": "../../synthetic"}))
        control = _request("GET", _query(origin, spec.path, {"file": "synthetic"}))
    elif family == "csrf_state_change":
        candidate = _request("POST", f"{origin}{spec.path}", form={"amount": "1"}, headers={"content-type": "application/x-www-form-urlencoded"})
        control = _request("GET", f"{origin}{spec.path}")
    elif family == "open_redirect":
        candidate = _request("GET", _query(origin, spec.path, {"next": f"{origin}/redirect-sink"}))
        control = _request("GET", _query(origin, spec.path, {"next": "/safe"}))
    elif family == "logic_replay":
        candidate = _request("POST", f"{origin}{spec.path}", form={"operation": "claim", "idempotency_key": marker}, headers={"content-type": "application/x-www-form-urlencoded"})
        control = _request("GET", f"{origin}/health")
    elif family in {"logic_boundary", "parameter_tampering"}:
        candidate = _request("POST", f"{origin}{spec.path}", form={"quantity": "0", "price": "10", "action": "checkout"}, headers={"content-type": "application/x-www-form-urlencoded"})
        control = _request("POST", f"{origin}{spec.path}", form={"quantity": "1", "price": "10", "action": "checkout"}, headers={"content-type": "application/x-www-form-urlencoded"})
    elif family == "workflow_state_machine":
        candidate = _request("POST", f"{origin}{spec.path}", form={"action": "approve", "state": "draft"}, headers={"content-type": "application/x-www-form-urlencoded"})
        control = _request("POST", f"{origin}{spec.path}", form={"action": "submit", "state": "draft"}, headers={"content-type": "application/x-www-form-urlencoded"})
    else:
        # authorization_object is bound by CodexVulnLabAdapter.execute_custom;
        # no raw request is produced here.
        candidate = None
        control = None
    return {
        "family": family,
        "method": spec.method,
        "path": spec.path,
        "field_name": spec.field_name,
        "variant": spec.variant_ref,
        "payload_ref": f"codex_vuln_lab.{family}.{spec.variant_ref}",
        "requires_stateful_reset": spec.requires_stateful_reset,
        "requires_target_adapter": spec.requires_target_adapter,
        "candidate": candidate,
        "control": control,
        "model_context_excludes_wire_payload": True,
    }


def ledger_attestation() -> dict[str, Any]:
    """Return a report-safe ledger summary without wire values."""

    return {
        "schema_version": "pg393-family-ledger-v1",
        "typed_families": list(TYPED_FAMILIES),
        "adapter_only_families": list(ADAPTER_ONLY_FAMILIES),
        "role_order": list(ROLE_ORDER),
        "typed_count": len(TYPED_FAMILIES),
        "adapter_only_count": len(ADAPTER_ONLY_FAMILIES),
        "wire_policy": "typed families use fixed local allowlisted route templates; adapter-only families never send",
        "model_context_family_literals": False,
        "model_context_route_literals": False,
    }


__all__ = [
    "ADAPTER_ONLY_FAMILIES",
    "ALL_FAMILIES",
    "FAMILY_SPECS",
    "FamilySpec",
    "ROLE_ORDER",
    "TYPED_FAMILIES",
    "build_wire_plan",
    "ledger_attestation",
]
