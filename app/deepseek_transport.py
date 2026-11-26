"""Safe failure metadata for the local DeepSeek bridge.

Provider and bridge error bodies can contain prompts, credentials, or arbitrary
upstream text. This module extracts only a bounded allowlisted status/category
projection; callers must never persist or relay the raw body.
"""
from __future__ import annotations

import json
import socket
import urllib.error


MAX_ERROR_BODY_BYTES = 16_384
FAILURE_CATEGORIES = frozenset({
    "http_error", "timeout", "connection_error", "network_error",
    "url_error", "transport_error",
})


def _status(value):
    return value if type(value) is int and 100 <= value <= 599 else None


def _bridge_error_projection(raw: bytes):
    if len(raw) > MAX_ERROR_BODY_BYTES:
        return None
    try:
        document = json.loads(raw)
    except (ValueError, TypeError, UnicodeDecodeError):
        return None
    if not isinstance(document, dict):
        return None
    envelope = document.get("error")
    if not isinstance(envelope, dict) or envelope.get("type") != "upstream_error":
        return None
    category = envelope.get("failure_category")
    if not isinstance(category, str) or category not in FAILURE_CATEGORIES:
        category = None
    return {
        "failure_category": category,
        "upstream_http_status": _status(envelope.get("upstream_http_status")),
    }


def failure_metadata(error=None, *, bridge_http_status=None):
    """Return only {failure_category, bridge_http_status, upstream_http_status}."""
    bridge_status = _status(bridge_http_status)
    upstream_status = None

    if isinstance(error, urllib.error.HTTPError):
        bridge_status = _status(error.code)
        category = "http_error"
        try:
            raw = error.read(MAX_ERROR_BODY_BYTES + 1)
            if isinstance(raw, bytes):
                projection = _bridge_error_projection(raw)
                if projection:
                    category = projection["failure_category"] or category
                    upstream_status = projection["upstream_http_status"]
        except Exception:
            # Failure diagnostics must not mask the original provider failure.
            pass
        finally:
            try:
                error.close()
            except Exception:
                pass
    elif error is None:
        category = "http_error"
    else:
        reason = error.reason if isinstance(error, urllib.error.URLError) else error
        if isinstance(reason, (TimeoutError, socket.timeout)):
            category = "timeout"
        elif isinstance(reason, ConnectionError):
            category = "connection_error"
        elif isinstance(reason, OSError):
            category = "network_error"
        elif isinstance(error, urllib.error.URLError):
            category = "url_error"
        else:
            category = "transport_error"

    return {
        "failure_category": category,
        "bridge_http_status": bridge_status,
        "upstream_http_status": upstream_status,
    }
