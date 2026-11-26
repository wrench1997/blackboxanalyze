"""Production Web scope contract and passive request policy.

Scope of this module, stated plainly so it is not mistaken for an enforcement
point:

* It is a CONTRACT VALIDATOR AND POLICY ORACLE. It decides whether a proposed
  request would be permitted under a saved scope contract. It does not resolve
  DNS, open sockets, or send traffic.
* It is NOT on the production request path. The desktop execution point is
  `desktop/task-local-proxy.cjs`, which delegates its decision to
  `desktop/scoped-request-decision.cjs`; the container admission point is
  `browser-isolation/scoped-http-policy.cjs`, which delegates to the same module.
  Nothing in `app/` calls `ProductionSafetyGate` to gate live traffic.
* `app/production_web_transport.py` drives this policy against an in-memory
  fixture transport. That is a deterministic harness, not a network egress.

So `ProductionSafetyGate` answers "would this be allowed?" and the JavaScript
decision answers "is this allowed, right now, on this request". The two are kept
in agreement by `tests/test_scope_authority_parity.py`; the agreement is a
property to maintain, not a claim that Python enforces anything.

PG-427-A is deliberately transport-free: collectors must supply the observed
destination address and consume a granted budget token before issuing a request,
and that consumption happens on the JavaScript side.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import posixpath
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, unquote, urlsplit, urlunsplit

from app.sensitive_query import is_sensitive_query_name


AUTHORIZED_PASSIVE_SCOPE_API_VERSION = "authorized-passive-scope-v1"


class ProductionWebMode(str, Enum):
    PASSIVE = "production_passive"
    SAFE_VERIFY = "production_safe_verify"
    STAGING_TYPED_VERIFY = "staging_typed_verify"


class GateVerdict(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    BLOCK = "block"


SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
FORBIDDEN_METHODS = frozenset({"CONNECT", "TRACE"})
_BAD_PERCENT_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")
_MAX_SCOPE_PATH_DECODE_PASSES = 8


def _scope_path_decode_variants(path: str) -> tuple[list[str], bool]:
    """Return plausible URL-decoding forms and flag excessive nesting."""
    if (not isinstance(path, str) or not path.startswith("/") or path.startswith("//") or
            any(char in path for char in "?#") or
            any(ord(char) < 32 or ord(char) == 127 for char in path)):
        raise ValueError("excluded_path_prefix_invalid")
    variants: list[str] = []
    current = path
    for _ in range(_MAX_SCOPE_PATH_DECODE_PASSES + 1):
        if any(ord(char) < 32 or ord(char) == 127 for char in current):
            raise ValueError("excluded_path_prefix_invalid")
        if current in variants:
            return variants, False
        variants.append(current)
        if _BAD_PERCENT_ESCAPE.search(current):
            raise ValueError("excluded_path_prefix_invalid")
        try:
            decoded = unquote(current, errors="strict")
        except (UnicodeDecodeError, ValueError):
            raise ValueError("excluded_path_prefix_invalid") from None
        if decoded == current:
            return variants, False
        current = decoded
    return variants, True


def _scope_path_forms(path: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", path).replace("\\", "/")
    parameterless = "/".join(segment.split(";", 1)[0] for segment in normalized.split("/"))
    normalize = lambda value: posixpath.normpath("/" + value.lstrip("/"))
    return {normalized, parameterless, normalize(normalized), normalize(parameterless)}


def _has_parent_path_segment(path: str) -> bool:
    normalized = unicodedata.normalize("NFKC", path).replace("\\", "/")
    return any(segment.split(";", 1)[0] == ".." for segment in normalized.split("/"))


def _canonical_excluded_path_prefix(path: str) -> str:
    variants, too_deep = _scope_path_decode_variants(path)
    if too_deep or any("?" in item or "#" in item or _has_parent_path_segment(item)
                       for item in variants):
        raise ValueError("excluded_path_prefix_invalid")
    normalized = unicodedata.normalize("NFKC", variants[-1]).replace("\\", "/")
    parameterless = "/".join(segment.split(";", 1)[0] for segment in normalized.split("/"))
    canonical = posixpath.normpath("/" + parameterless.lstrip("/"))
    if not canonical.startswith("/"):
        canonical = "/" + canonical
    return canonical if canonical == "/" else canonical.rstrip("/")


def scope_path_is_excluded(path: str, excluded_path_prefixes: Sequence[str]) -> bool:
    """Fail closed when a plausible path interpretation enters an exclusion."""
    if not excluded_path_prefixes:
        return False
    try:
        variants, too_deep = _scope_path_decode_variants(path)
    except (TypeError, ValueError):
        return True
    if too_deep or any(_has_parent_path_segment(item) for item in variants):
        return True
    prefixes = tuple(_canonical_excluded_path_prefix(item) for item in excluded_path_prefixes)
    for variant in variants:
        for candidate in _scope_path_forms(variant):
            candidate_key = candidate.lower()
            for prefix in prefixes:
                prefix_key = prefix.lower()
                if (prefix_key == "/" or candidate_key == prefix_key or
                        candidate_key.startswith(prefix_key + "/") or
                        candidate_key.startswith(prefix_key + ";") or
                        candidate_key.startswith(prefix_key + "?") or
                        candidate_key.startswith(prefix_key + "#")):
                    return True
    return False


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    raw = value if isinstance(value, bytes) else _canonical_json(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _canonical_host(hostname: str) -> str:
    host = hostname.rstrip(".").casefold()
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return host.encode("idna").decode("ascii")


def canonical_origin(raw: str) -> str:
    parsed = urlsplit(raw)
    if parsed.scheme.casefold() not in {"http", "https"}:
        raise ValueError("production Web scope only supports http/https")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("scope origin must not contain credentials or fragments")
    if not parsed.hostname:
        raise ValueError("scope origin is missing a hostname")
    try:
        port = parsed.port or (443 if parsed.scheme.casefold() == "https" else 80)
    except ValueError as error:
        raise ValueError("scope origin contains an invalid port") from error
    host = _canonical_host(parsed.hostname)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"{parsed.scheme.casefold()}://{host}:{port}"


def canonical_url(raw: str) -> str:
    parsed = urlsplit(raw)
    origin = canonical_origin(raw)
    if any(is_sensitive_query_name(key) for key, _ in parse_qsl(parsed.query, keep_blank_values=True)):
        raise ValueError("URL query contains a credential or session field")
    raw_segments = [segment for segment in parsed.path.split("/") if segment]
    if any(segment == ".." for segment in raw_segments):
        raise ValueError("URL path contains parent traversal")
    normalized_path = posixpath.normpath(parsed.path or "/")
    if not normalized_path.startswith("/"):
        normalized_path = f"/{normalized_path}"
    origin_parts = urlsplit(origin)
    return urlunsplit((origin_parts.scheme, origin_parts.netloc, normalized_path, parsed.query, ""))


@dataclass(frozen=True)
class ProductionScopeContract:
    scope_id: str
    authorization_reference: str
    base_origins: Tuple[str, ...]
    dns_pins: Mapping[str, Tuple[str, ...]]
    mode: ProductionWebMode = ProductionWebMode.PASSIVE
    allow_private_network: bool = False
    redirect_origins: Tuple[str, ...] = ()
    excluded_path_prefixes: Tuple[str, ...] = ()
    approved_idempotent_routes: Tuple[str, ...] = ()
    approved_stateful_routes: Tuple[str, ...] = ()
    max_requests: int = 100
    max_depth: int = 4
    max_redirects: int = 3
    max_concurrency: int = 2
    max_request_body_bytes: int = 16 * 1024
    max_response_body_bytes: int = 256 * 1024

    def __post_init__(self) -> None:
        if not self.scope_id.strip() or not self.authorization_reference.strip():
            raise ValueError("scope_id and authorization_reference are required")
        if type(self.allow_private_network) is not bool:
            raise ValueError("allow_private_network must be a boolean")
        origins = tuple(dict.fromkeys(canonical_origin(value) for value in self.base_origins))
        if not origins:
            raise ValueError("at least one authorized origin is required")
        redirects = tuple(dict.fromkeys(canonical_origin(value) for value in (self.redirect_origins or origins)))
        if not set(redirects).issubset(set(origins)):
            raise ValueError("redirect origins must be a subset of authorized origins")
        normalized_pins: dict[str, Tuple[str, ...]] = {}
        for origin, addresses in self.dns_pins.items():
            canonical = canonical_origin(origin)
            if canonical not in origins:
                raise ValueError("DNS pin supplied for an origin outside the scope")
            normalized = tuple(dict.fromkeys(str(ipaddress.ip_address(value)) for value in addresses))
            if not normalized:
                raise ValueError("every scoped DNS name requires at least one pinned address")
            normalized_pins[canonical] = normalized
        for origin in origins:
            hostname = urlsplit(origin).hostname or ""
            try:
                ipaddress.ip_address(hostname)
            except ValueError:
                if origin not in normalized_pins:
                    raise ValueError("hostname origins require explicit DNS pins")
        for name, value in (
            ("max_requests", self.max_requests),
            ("max_depth", self.max_depth),
            ("max_redirects", self.max_redirects),
            ("max_concurrency", self.max_concurrency),
            ("max_request_body_bytes", self.max_request_body_bytes),
            ("max_response_body_bytes", self.max_response_body_bytes),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        exclusions = tuple(dict.fromkeys(
            _canonical_excluded_path_prefix(value) for value in self.excluded_path_prefixes))
        object.__setattr__(self, "base_origins", origins)
        object.__setattr__(self, "redirect_origins", redirects)
        object.__setattr__(self, "dns_pins", normalized_pins)
        object.__setattr__(self, "excluded_path_prefixes", exclusions)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ProductionScopeContract":
        """Parse the persisted/API form of a scope without accepting extensions.

        The desktop task API stores this object in ``audit_tasks.config``.  Keep
        its wire form explicit so a caller cannot silently add a permission bit
        that an older gate would ignore.
        """
        expected = {
            "scope_id", "authorization_reference", "base_origins", "dns_pins",
            "mode", "redirect_origins", "excluded_path_prefixes",
            "approved_idempotent_routes", "approved_stateful_routes",
            "allow_private_network",
            "max_requests", "max_depth", "max_redirects", "max_concurrency",
            "max_request_body_bytes", "max_response_body_bytes",
        }
        if not isinstance(value, Mapping):
            raise ValueError("scope contract must be an object")
        if set(value) != expected:
            # Name the difference. "fields do not match the supported schema" is true and
            # useless: a caller with 15 of 16 fields cannot tell which one is missing, and
            # a caller with a typo cannot tell it is a typo rather than a version mismatch.
            missing = sorted(expected - set(value))
            unknown = sorted(set(value) - expected)
            parts = []
            if missing:
                parts.append("missing=" + ",".join(missing))
            if unknown:
                parts.append("unknown=" + ",".join(unknown))
            raise ValueError("scope contract fields do not match the supported schema (%s)"
                             % "; ".join(parts))
        for name in ("scope_id", "authorization_reference", "mode"):
            if not isinstance(value[name], str) or not value[name].strip() or len(value[name]) > 160:
                raise ValueError(f"{name} is invalid")
        if any(ord(char) < 32 or ord(char) == 127 for char in value["authorization_reference"]):
            raise ValueError("authorization_reference is invalid")
        sequence_fields = (
            "base_origins", "redirect_origins", "excluded_path_prefixes",
            "approved_idempotent_routes", "approved_stateful_routes",
        )
        for name in sequence_fields:
            if not isinstance(value[name], list) or any(not isinstance(item, str) for item in value[name]):
                raise ValueError(f"{name} must be a list of strings")
        pins = value["dns_pins"]
        if not isinstance(pins, Mapping) or any(
            not isinstance(origin, str) or not isinstance(addresses, list) or
            any(not isinstance(address, str) for address in addresses)
            for origin, addresses in pins.items()
        ):
            raise ValueError("dns_pins must map origins to lists of IP addresses")
        integer_fields = (
            "max_requests", "max_depth", "max_redirects", "max_concurrency",
            "max_request_body_bytes", "max_response_body_bytes",
        )
        for name in integer_fields:
            if type(value[name]) is not int:
                raise ValueError(f"{name} must be an integer")
        if type(value["allow_private_network"]) is not bool:
            raise ValueError("allow_private_network must be a boolean")
        return cls(
            scope_id=value["scope_id"],
            authorization_reference=value["authorization_reference"],
            base_origins=tuple(value["base_origins"]),
            dns_pins={origin: tuple(addresses) for origin, addresses in pins.items()},
            mode=ProductionWebMode(value["mode"]),
            allow_private_network=value["allow_private_network"],
            redirect_origins=tuple(value["redirect_origins"]),
            excluded_path_prefixes=tuple(value["excluded_path_prefixes"]),
            approved_idempotent_routes=tuple(value["approved_idempotent_routes"]),
            approved_stateful_routes=tuple(value["approved_stateful_routes"]),
            **{name: value[name] for name in integer_fields},
        )

    def to_mapping(self) -> dict[str, Any]:
        """Return the stable, JSON-safe task/API representation."""
        return {
            "scope_id": self.scope_id,
            "authorization_reference": self.authorization_reference,
            "base_origins": list(self.base_origins),
            "dns_pins": {origin: list(addresses) for origin, addresses in self.dns_pins.items()},
            "mode": self.mode.value,
            "allow_private_network": self.allow_private_network,
            "redirect_origins": list(self.redirect_origins),
            "excluded_path_prefixes": list(self.excluded_path_prefixes),
            "approved_idempotent_routes": list(self.approved_idempotent_routes),
            "approved_stateful_routes": list(self.approved_stateful_routes),
            "max_requests": self.max_requests,
            "max_depth": self.max_depth,
            "max_redirects": self.max_redirects,
            "max_concurrency": self.max_concurrency,
            "max_request_body_bytes": self.max_request_body_bytes,
            "max_response_body_bytes": self.max_response_body_bytes,
        }


@dataclass(frozen=True)
class ProductionRequestIntent:
    url: str
    method: str = "GET"
    purpose: str = "observe"
    depth: int = 0
    redirect_count: int = 0
    request_body_bytes: int = 0
    resolved_ip: Optional[str] = None
    uses_inert_marker: bool = False
    may_change_state: bool = False
    file_upload: bool = False
    external_callback: bool = False
    executes_script: bool = False
    reset_available: bool = False
    typed_oracle_available: bool = False


@dataclass(frozen=True)
class ProductionRunState:
    requests_sent: int = 0
    current_concurrency: int = 0
    response_bytes_observed: int = 0
    emergency_stop: bool = False


@dataclass(frozen=True)
class ProductionGateDecision:
    verdict: GateVerdict
    reason: str
    canonical_url: Optional[str] = None
    route_key: Optional[str] = None
    budget_remaining: int = 0

    @property
    def allowed(self) -> bool:
        return self.verdict == GateVerdict.ALLOW


class ProductionSafetyGate:
    """Policy oracle for a saved scope contract. Not an enforcement point.

    Calling `evaluate` answers a hypothetical: given this contract, this intent
    and this run state, what verdict applies? It performs no I/O and no
    accounting. The budget numbers it reads are supplied by the caller, and the
    caller on the production path is the JavaScript decision module, not this
    class.

    Keep it in agreement with `desktop/scoped-request-decision.cjs`
    (`tests/test_scope_authority_parity.py`). Do not describe it as the gate that
    stops traffic.
    """

    @classmethod
    def evaluate(
        cls,
        contract: ProductionScopeContract,
        intent: ProductionRequestIntent,
        state: ProductionRunState,
    ) -> ProductionGateDecision:
        remaining = max(contract.max_requests - state.requests_sent, 0)
        if state.emergency_stop:
            return ProductionGateDecision(GateVerdict.BLOCK, "emergency_stop_active", budget_remaining=remaining)
        if state.requests_sent >= contract.max_requests:
            return ProductionGateDecision(GateVerdict.BLOCK, "request_budget_exhausted", budget_remaining=0)
        if state.current_concurrency >= contract.max_concurrency:
            return ProductionGateDecision(GateVerdict.BLOCK, "concurrency_budget_exhausted", budget_remaining=remaining)
        if intent.depth > contract.max_depth:
            return ProductionGateDecision(GateVerdict.BLOCK, "crawl_depth_exceeded", budget_remaining=remaining)
        if intent.redirect_count > contract.max_redirects:
            return ProductionGateDecision(GateVerdict.BLOCK, "redirect_budget_exceeded", budget_remaining=remaining)
        if intent.request_body_bytes < 0 or intent.request_body_bytes > contract.max_request_body_bytes:
            return ProductionGateDecision(GateVerdict.BLOCK, "request_body_budget_exceeded", budget_remaining=remaining)

        try:
            normalized_url = canonical_url(intent.url)
            origin = canonical_origin(normalized_url)
        except ValueError as error:
            return ProductionGateDecision(GateVerdict.BLOCK, f"invalid_or_sensitive_url:{error}", budget_remaining=remaining)
        method = intent.method.upper().strip()
        path = urlsplit(normalized_url).path or "/"
        route_key = f"{method} {path}"
        if origin not in contract.base_origins:
            return ProductionGateDecision(GateVerdict.BLOCK, "origin_out_of_scope", normalized_url, route_key, remaining)
        if intent.redirect_count and origin not in contract.redirect_origins:
            return ProductionGateDecision(GateVerdict.BLOCK, "redirect_origin_out_of_scope", normalized_url, route_key, remaining)
        if scope_path_is_excluded(path, contract.excluded_path_prefixes):
            return ProductionGateDecision(GateVerdict.BLOCK, "path_excluded_by_scope", normalized_url, route_key, remaining)

        hostname = urlsplit(origin).hostname or ""
        try:
            expected_ip = str(ipaddress.ip_address(hostname))
            if intent.resolved_ip and str(ipaddress.ip_address(intent.resolved_ip)) != expected_ip:
                return ProductionGateDecision(GateVerdict.BLOCK, "ip_literal_destination_mismatch", normalized_url, route_key, remaining)
        except ValueError:
            if not intent.resolved_ip:
                return ProductionGateDecision(GateVerdict.ASK, "dns_observation_required", normalized_url, route_key, remaining)
            try:
                observed_ip = str(ipaddress.ip_address(intent.resolved_ip))
            except ValueError:
                return ProductionGateDecision(GateVerdict.BLOCK, "invalid_resolved_ip", normalized_url, route_key, remaining)
            if observed_ip not in contract.dns_pins.get(origin, ()):
                return ProductionGateDecision(GateVerdict.BLOCK, "dns_pin_mismatch", normalized_url, route_key, remaining)

        if method in FORBIDDEN_METHODS:
            return ProductionGateDecision(GateVerdict.BLOCK, "method_forbidden", normalized_url, route_key, remaining)
        if intent.file_upload:
            return ProductionGateDecision(GateVerdict.BLOCK, "file_upload_forbidden", normalized_url, route_key, remaining)
        if intent.external_callback:
            return ProductionGateDecision(GateVerdict.BLOCK, "external_callback_forbidden", normalized_url, route_key, remaining)
        if intent.executes_script:
            return ProductionGateDecision(GateVerdict.BLOCK, "probe_script_execution_forbidden", normalized_url, route_key, remaining)

        if contract.mode == ProductionWebMode.PASSIVE:
            if method not in SAFE_METHODS or intent.request_body_bytes or intent.uses_inert_marker or intent.may_change_state:
                return ProductionGateDecision(GateVerdict.BLOCK, "passive_mode_observation_only", normalized_url, route_key, remaining)
        elif contract.mode == ProductionWebMode.SAFE_VERIFY:
            if intent.may_change_state:
                return ProductionGateDecision(GateVerdict.BLOCK, "production_state_change_forbidden", normalized_url, route_key, remaining)
            if method not in SAFE_METHODS and route_key not in contract.approved_idempotent_routes:
                return ProductionGateDecision(GateVerdict.BLOCK, "route_not_approved_idempotent", normalized_url, route_key, remaining)
            if intent.purpose == "verify" and not intent.uses_inert_marker:
                return ProductionGateDecision(GateVerdict.ASK, "inert_marker_required", normalized_url, route_key, remaining)
        else:
            if intent.may_change_state or method not in SAFE_METHODS:
                if route_key not in contract.approved_stateful_routes:
                    return ProductionGateDecision(GateVerdict.BLOCK, "stateful_route_not_approved", normalized_url, route_key, remaining)
                if not intent.reset_available or not intent.typed_oracle_available:
                    return ProductionGateDecision(GateVerdict.ASK, "reset_and_typed_oracle_required", normalized_url, route_key, remaining)

        return ProductionGateDecision(
            GateVerdict.ALLOW,
            "scope_and_production_safety_contract_passed",
            normalized_url,
            route_key,
            max(remaining - 1, 0),
        )


@dataclass(frozen=True)
class WebObservationIR:
    origin: str
    path: str
    method: str
    status_class: str
    content_type: str
    body_sha256: str
    dom_shape_sha256: Optional[str] = None
    script_graph_sha256: Optional[str] = None
    auth_state_bucket: str = "not_observed"
    workflow_state_bucket: str = "not_observed"
    marker_reflected: bool = False
    redirect_origin: Optional[str] = None
    evidence_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        canonical = canonical_origin(self.origin)
        object.__setattr__(self, "origin", canonical)
        if not self.path.startswith("/"):
            raise ValueError("observation path must be origin-relative")
        if len(self.body_sha256) != 64:
            raise ValueError("body_sha256 must be a SHA-256 hex digest")
        projection = {
            "origin": canonical,
            "path": self.path,
            "method": self.method.upper(),
            "status_class": self.status_class,
            "content_type": self.content_type,
            "body_sha256": self.body_sha256,
            "dom_shape_sha256": self.dom_shape_sha256,
            "script_graph_sha256": self.script_graph_sha256,
            "auth_state_bucket": self.auth_state_bucket,
            "workflow_state_bucket": self.workflow_state_bucket,
            "marker_reflected": self.marker_reflected,
            "redirect_origin": self.redirect_origin,
        }
        object.__setattr__(self, "evidence_sha256", _sha256(projection))

    def model_projection(self) -> dict[str, Any]:
        return {
            "origin_bucket": "authorized_origin",
            "path_shape": self.path,
            "method": self.method.upper(),
            "status_class": self.status_class,
            "content_type": self.content_type,
            "dom_shape_present": bool(self.dom_shape_sha256),
            "script_graph_present": bool(self.script_graph_sha256),
            "auth_state_bucket": self.auth_state_bucket,
            "workflow_state_bucket": self.workflow_state_bucket,
            "marker_reflected": self.marker_reflected,
            "redirect_present": bool(self.redirect_origin),
            "evidence_sha256": self.evidence_sha256,
        }
