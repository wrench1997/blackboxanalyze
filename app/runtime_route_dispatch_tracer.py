"""Trusted, loopback-only ASGI route-dispatch receipts for disposable fixtures.

The adapter signs only when a task-bound Chromium correlation token and the
actual ASGI-selected handler both match the frozen source route inventory.
It never reads or stores request/response bodies and never exposes receipts to
the target page. A production deployment still needs separately protected key
custody and a runtime adapter installed by the operator.
"""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .joined_evidence_binding import canonical_json
from .joined_route_dispatch import (
    ROUTE_DISPATCH_SCHEMA,
    _loopback_origin,
    _valid_uuid,
)
from .repository_route_analysis import (
    matched_runtime_handler,
    validate_route_inventory_receipt,
)

CORRELATION_HEADER = b"x-bba-runtime-trace-correlation"
CORRELATION_SCHEMA = "bba-browser-runtime-correlation-v1"
CORRELATION_FIELDS = frozenset({
    "schema", "task_id", "observation_id", "origin", "method", "path",
    "issued_at", "signer_key_id",
})
MAX_CORRELATION_TOKEN_BYTES = 4096
MAX_TRACE_RECEIPTS = 512
CORRELATION_MAX_AGE_SECONDS = 60
TRACE_TTL_SECONDS = 120
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_KEY_ID = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
_TOKEN_PART = re.compile(r"[A-Za-z0-9_-]{1,4096}\Z")


def _canonical_base64url_decode(value: str) -> bytes | None:
    if not isinstance(value, str) or not _TOKEN_PART.fullmatch(value):
        return None
    try:
        decoded = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    except (ValueError, TypeError):
        return None
    if base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii") != value:
        return None
    return decoded


def _json_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result


def _loopback_client(scope) -> bool:
    client = scope.get("client")
    if not isinstance(client, (tuple, list)) or not client:
        return False
    try:
        return ipaddress.ip_address(str(client[0]).split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _scope_matches_origin(scope, origin: str) -> bool:
    try:
        expected = urlsplit(origin)
        host_header = next((value.decode("latin1") for key, value in scope.get("headers", [])
            if key.lower() == b"host"), "")
        server = scope.get("server")
        if not isinstance(server, (tuple, list)) or len(server) < 2:
            return False
        server_host, server_port = str(server[0]).lower(), server[1]
        expected_host = (expected.hostname or "").lower()
        expected_port = expected.port or 80
        return (
            scope.get("scheme") == "http" and
            host_header.lower() == expected.netloc.lower() and
            server_host == expected_host and
            type(server_port) is int and server_port == expected_port and
            _loopback_client(scope)
        )
    except (ValueError, TypeError, UnicodeError):
        return False


class RuntimeRouteDispatchTracer:
    """ASGI wrapper that emits signed, source-bound route dispatch receipts.

    ``runtime_source_paths`` maps real runtime source-file paths to the exact
    relative paths selected for the task. The mapping is configuration owned by
    the trusted fixture launcher; it is never derived from a request.
    ``receipt_sink`` is an evaluator-side callback, not an HTTP response hook.
    """

    def __init__(self, app, *, task_id: str, selection_sha256: str,
            route_inventory: Mapping, deployment_attestation_sha256: str,
            deployment_instance_sha256: str, target_origin: str,
            runtime_source_paths: Mapping[str, str],
            runtime_private_key: Ed25519PrivateKey, runtime_signer_key_id: str,
            browser_correlation_public_key: Ed25519PublicKey | bytes,
            browser_correlation_signer_key_id: str,
            receipt_sink: Callable[[dict], None], clock=time.time):
        if not _valid_uuid(task_id):
            raise ValueError("runtime_trace_task_id_invalid")
        if any(not isinstance(value, str) or not _HASH.fullmatch(value) for value in (
                selection_sha256, deployment_attestation_sha256, deployment_instance_sha256)):
            raise ValueError("runtime_trace_binding_hash_invalid")
        if not _loopback_origin(target_origin):
            raise ValueError("runtime_trace_loopback_origin_required")
        if not validate_route_inventory_receipt(route_inventory, task_id=task_id,
                selection_sha256=selection_sha256):
            raise ValueError("runtime_trace_route_inventory_invalid")
        if not isinstance(runtime_private_key, Ed25519PrivateKey):
            raise ValueError("runtime_trace_ed25519_private_key_required")
        if not _KEY_ID.fullmatch(runtime_signer_key_id or ""):
            raise ValueError("runtime_trace_signer_key_id_invalid")
        if not _KEY_ID.fullmatch(browser_correlation_signer_key_id or ""):
            raise ValueError("runtime_trace_browser_signer_key_id_invalid")
        if isinstance(browser_correlation_public_key, bytes):
            try:
                browser_correlation_public_key = Ed25519PublicKey.from_public_bytes(
                    browser_correlation_public_key)
            except ValueError:
                raise ValueError("runtime_trace_browser_public_key_invalid") from None
        if not isinstance(browser_correlation_public_key, Ed25519PublicKey):
            raise ValueError("runtime_trace_browser_public_key_invalid")
        if not isinstance(runtime_source_paths, Mapping) or not runtime_source_paths:
            raise ValueError("runtime_trace_source_map_required")
        if not callable(receipt_sink) or not callable(clock):
            raise ValueError("runtime_trace_sink_or_clock_invalid")

        inventory_paths = {row["source_file_path"] for row in route_inventory.get("routes", [])}
        normalized_paths = {}
        for runtime_path, selected_path in runtime_source_paths.items():
            if not isinstance(runtime_path, str) or not isinstance(selected_path, str):
                raise ValueError("runtime_trace_source_map_invalid")
            path = Path(runtime_path)
            if path.is_symlink():
                raise ValueError("runtime_trace_source_symlink_rejected")
            try:
                resolved = str(path.resolve(strict=True))
            except (OSError, RuntimeError):
                raise ValueError("runtime_trace_source_file_missing") from None
            if selected_path not in inventory_paths:
                raise ValueError("runtime_trace_source_not_in_selection")
            normalized_paths[os.path.normcase(resolved)] = selected_path
        if len(normalized_paths) != len(runtime_source_paths):
            raise ValueError("runtime_trace_source_map_ambiguous")

        self.app = app
        self.task_id = task_id
        self.selection_sha256 = selection_sha256
        self.route_inventory = route_inventory
        self.deployment_attestation_sha256 = deployment_attestation_sha256
        self.deployment_instance_sha256 = deployment_instance_sha256
        self.target_origin = target_origin
        self.runtime_source_paths = normalized_paths
        self.runtime_private_key = runtime_private_key
        self.runtime_signer_key_id = runtime_signer_key_id
        self.browser_correlation_public_key = browser_correlation_public_key
        self.browser_correlation_signer_key_id = browser_correlation_signer_key_id
        self.receipt_sink = receipt_sink
        self.clock = clock
        self._seen_observation_ids: set[str] = set()
        self._diagnostics = Counter()

    @property
    def diagnostics(self) -> dict:
        """Return bounded aggregate counters with no paths, IDs, or wire data."""
        return dict(self._diagnostics)

    def _correlation_body(self, scope) -> dict | None:
        token_values = [value for key, value in scope.get("headers", [])
            if key.lower() == CORRELATION_HEADER]
        if len(token_values) != 1 or len(token_values[0]) > MAX_CORRELATION_TOKEN_BYTES:
            self._diagnostics["correlation_missing_or_ambiguous"] += 1
            return None
        try:
            token = token_values[0].decode("ascii")
        except UnicodeError:
            self._diagnostics["correlation_invalid"] += 1
            return None
        parts = token.split(".")
        if len(parts) != 2:
            self._diagnostics["correlation_invalid"] += 1
            return None
        body_bytes = _canonical_base64url_decode(parts[0])
        signature = _canonical_base64url_decode(parts[1])
        if body_bytes is None or signature is None or len(signature) != 64:
            self._diagnostics["correlation_invalid"] += 1
            return None
        try:
            body = json.loads(body_bytes.decode("utf-8"), object_pairs_hook=_json_without_duplicate_keys)
            if not isinstance(body, dict) or set(body) != CORRELATION_FIELDS or canonical_json(body) != body_bytes:
                raise ValueError("invalid_correlation_body")
            self.browser_correlation_public_key.verify(signature, body_bytes)
        except (InvalidSignature, ValueError, TypeError, UnicodeError, json.JSONDecodeError):
            self._diagnostics["correlation_invalid"] += 1
            return None

        now = self.clock()
        method = scope.get("method")
        request_path = scope.get("path")
        if (body.get("schema") != CORRELATION_SCHEMA or body.get("task_id") != self.task_id or
                not _valid_uuid(body.get("observation_id")) or
                body.get("origin") != self.target_origin or
                body.get("signer_key_id") != self.browser_correlation_signer_key_id or
                not isinstance(method, str) or body.get("method") != method.upper() or
                not isinstance(request_path, str) or body.get("path") != request_path or
                type(body.get("issued_at")) is not int or
                abs(now - body["issued_at"]) > CORRELATION_MAX_AGE_SECONDS or
                not _scope_matches_origin(scope, self.target_origin)):
            self._diagnostics["correlation_binding_mismatch"] += 1
            return None
        observation_id = body["observation_id"]
        if observation_id in self._seen_observation_ids:
            self._diagnostics["correlation_replay"] += 1
            return None
        if len(self._seen_observation_ids) >= MAX_TRACE_RECEIPTS:
            self._diagnostics["trace_budget_exhausted"] += 1
            return None
        self._seen_observation_ids.add(observation_id)
        return body

    def _route_for_scope(self, scope, correlation):
        route_object = scope.get("route")
        endpoint = getattr(route_object, "endpoint", None)
        code = getattr(endpoint, "__code__", None)
        filename = getattr(code, "co_filename", None)
        first_line = getattr(code, "co_firstlineno", None)
        if not isinstance(filename, str) or type(first_line) is not int:
            self._diagnostics["runtime_handler_location_missing"] += 1
            return None
        try:
            resolved = str(Path(filename).resolve(strict=True))
        except (OSError, RuntimeError):
            self._diagnostics["runtime_handler_source_missing"] += 1
            return None
        selected_path = self.runtime_source_paths.get(os.path.normcase(resolved))
        if selected_path is None:
            self._diagnostics["runtime_handler_outside_source_map"] += 1
            return None
        try:
            source_hash = hashlib.sha256(Path(resolved).read_bytes()).hexdigest()
        except OSError:
            self._diagnostics["runtime_handler_source_unreadable"] += 1
            return None
        expected_hashes = {row["file_sha256"] for row in self.route_inventory.get("routes", [])
            if row.get("source_file_path") == selected_path}
        if len(expected_hashes) != 1 or source_hash not in expected_hashes:
            self._diagnostics["runtime_handler_source_hash_mismatch"] += 1
            return None
        route, error = matched_runtime_handler(self.route_inventory,
            correlation["method"], correlation["path"], selected_path, first_line)
        if error:
            self._diagnostics["runtime_route_unmatched"] += 1
            return None
        return route

    def _issue(self, correlation: dict, route: Mapping, status: int) -> None:
        issued_at = int(self.clock())
        body = {
            "schema": ROUTE_DISPATCH_SCHEMA,
            "attestation_id": str(uuid.uuid4()),
            "task_id": self.task_id,
            "source_selection_sha256": self.selection_sha256,
            "route_manifest_sha256": self.route_inventory["route_manifest_sha256"],
            "deployment_attestation_sha256": self.deployment_attestation_sha256,
            "deployment_instance_sha256": self.deployment_instance_sha256,
            "target_origin": self.target_origin,
            "observation_id": correlation["observation_id"],
            "route_ref": route["route_ref"],
            "handler_ref": route["handler_ref"],
            "method": correlation["method"],
            "status": status,
            "dispatch_state": "handler_returned_response",
            "issued_at": issued_at,
            "expires_at": issued_at + TRACE_TTL_SECONDS,
            "signer_key_id": self.runtime_signer_key_id,
        }
        receipt = {**body, "signature": base64.b64encode(
            self.runtime_private_key.sign(canonical_json(body))).decode("ascii")}
        try:
            self.receipt_sink(receipt)
            self._diagnostics["receipts_signed"] += 1
        except Exception:
            self._diagnostics["receipt_sink_failed"] += 1

    async def __call__(self, scope, receive, send):
        if not isinstance(scope, Mapping) or scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        correlation = self._correlation_body(scope)
        response_status = None

        async def capture_response_start(message):
            nonlocal response_status
            if message.get("type") == "http.response.start":
                status = message.get("status")
                if type(status) is int and 100 <= status <= 599:
                    response_status = status
            await send(message)

        try:
            await self.app(scope, receive, capture_response_start)
        except BaseException:
            self._diagnostics["application_exception"] += 1
            raise

        if correlation is None:
            return
        if response_status is None:
            self._diagnostics["response_status_missing"] += 1
            return
        route = self._route_for_scope(scope, correlation)
        if route is None:
            return
        self._issue(correlation, route, response_status)
