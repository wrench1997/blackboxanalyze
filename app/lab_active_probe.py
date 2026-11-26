"""Active, crawl-grounded probing for disposable authorized lab targets.

This module is the operator-facing execution layer that sits beside the
oracle-blind Rule-IR components.  It may send bounded probes, but only after
the target has passed the existing Docker/loopback scope validator and the
operator explicitly confirms an active lab run.

The crawler records route and field *projections*.  Probe manifests retain the
operator-visible payload reference, while response bodies never leave the
request-local evaluator.  Generic observations are candidates; a typed
positive requires a target-specific oracle contract.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import secrets
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from .authorized_target_session import _validate_target
from .layered_ir_tokenizer import tokenize_javascript_snapshot
from .pg387_ctf_frontend_projection import project_js_source
from .pg389_js_chain_projection import project_js_chain_source


SCAN_SCHEMA = "sift-lab-active-scan-v1"
CRAWL_SCHEMA = "sift-lab-crawl-manifest-v1"
MAX_URL_LENGTH = 2048
MAX_BODY_BYTES = 64 * 1024
MAX_ROUTES = 128
MAX_PROBES = 256
MAX_FIELDS = 32
MAX_VALUE_LENGTH = 2048

SENDABLE_FAMILIES = frozenset(
    {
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
        # These families can be probed with bounded, non-destructive templates
        # against disposable lab targets.  They were previously adapter-only,
        # which blocked legitimate research on codex-vuln-lab and similar labs.
        "command_injection",
        "ssti",
    }
)

# These families remain adapter-only because a generic probe template would
# be too destructive or require target-specific state to be meaningful.
ADAPTER_ONLY_FAMILIES = frozenset(
    {
        "ldap_injection",
        "nosql_injection",
        "prototype_pollution",
        "deserialization",
        "jwt_claim_confusion",
        "race_condition",
        "file_upload",
    }
)
ALL_FAMILIES = tuple(sorted(SENDABLE_FAMILIES | ADAPTER_ONLY_FAMILIES))

SENSITIVE_FIELDS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "csrf",
        "csrf_token",
        "cookie",
        "session",
        "authorization",
        "auth",
        "bearer",
        "jwt",
        "api_key",
        "apikey",
        # "upload" was removed: file-upload is a legitimate lab probe family
        # and the field name alone does not imply credential access.
    }
)
XSS_FIELD_HINTS = frozenset({"q", "query", "search", "name", "title", "comment", "message", "body", "content", "input", "value"})
SQL_FIELD_HINTS = frozenset({"id", "q", "query", "search", "filter", "sort", "order", "name", "value", "page"})
URL_FIELD_HINTS = frozenset({"url", "uri", "link", "href", "next", "return", "return_url", "redirect", "dest", "destination", "callback"})
PATH_FIELD_HINTS = frozenset({"file", "filename", "path", "name", "template", "download", "resource"})
REDIRECT_FIELD_HINTS = frozenset({"next", "return", "return_url", "redirect", "dest", "destination", "continue"})

_FIELD_RE = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")
_SAFE_MARKER_RE = re.compile(r"^[A-Za-z0-9._-]{4,64}$")
_TOKEN_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,48}$")
_CUSTOM_MARKER_RE = re.compile(r"data-sift-marker\s*=\s*['\"]([A-Za-z0-9._-]{4,64})['\"]", re.I)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    if isinstance(value, bytes):
        body = value
    else:
        body = _canonical(value).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _origin(raw: str) -> str:
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("靶场 URL 必须使用 http/https 并包含主机名")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("靶场 URL 不得包含凭据或 fragment")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as error:
        raise ValueError("靶场 URL 端口无效") from error
    return f"{parsed.scheme.lower()}://{parsed.hostname.casefold()}:{port}"


def validate_active_lab_target(raw: str) -> str:
    """Validate an origin-relative starting URL using the shared scope gate."""

    if not isinstance(raw, str) or not raw or len(raw) > MAX_URL_LENGTH:
        raise ValueError("靶场 URL 为空或超出长度限制")
    parsed = urlsplit(raw)
    origin = _origin(raw)
    # Reuse the existing loopback/private Docker allowlist.  Calling it with
    # the origin avoids its single-query-name observer restriction while
    # retaining the actual network boundary.
    _validate_target(origin + "/")
    if ".." in parsed.path.split("/"):
        raise ValueError("靶场路径不得穿越父目录")
    for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
        if key.casefold() in SENSITIVE_FIELDS:
            raise ValueError("靶场起始 URL 不得包含凭据或会话参数")
    path = parsed.path or "/"
    return urlunsplit((parsed.scheme.lower(), parsed.netloc, path, parsed.query, ""))


def _same_origin(left: str, right: str) -> bool:
    return _origin(left) == _origin(right)


def _safe_field(value: str) -> str | None:
    value = str(value).strip()
    if not _FIELD_RE.fullmatch(value) or value.casefold() in SENSITIVE_FIELDS:
        return None
    return value


def _safe_value(value: Any, default: str = "") -> str:
    value = str(value if value is not None else default)
    return value[:MAX_VALUE_LENGTH]


def _path_query(url: str) -> tuple[str, dict[str, str]]:
    parsed = urlsplit(url)
    query: dict[str, str] = {}
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        field = _safe_field(key)
        if field is not None:
            query[field] = _safe_value(value)
    return parsed.path or "/", query


def _set_query(url: str, values: Mapping[str, Any]) -> str:
    parsed = urlsplit(url)
    query = [(key, str(value)) for key, value in values.items() if _safe_field(key) is not None]
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path or "/", urlencode(query), ""))


def _marker(prefix: str = "sift-lab") -> str:
    value = f"{prefix}-{secrets.token_hex(5)}"
    if not _SAFE_MARKER_RE.fullmatch(value):
        raise AssertionError("internal marker construction failed")
    return value


class _SurfaceParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.links: list[str] = []
        self.forms: list[dict[str, Any]] = []
        self._form: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        data = {str(key).casefold(): value or "" for key, value in attrs}
        if tag.casefold() == "a" and data.get("href"):
            self.links.append(urljoin(self.base_url, data["href"]))
        if tag.casefold() == "form":
            method = str(data.get("method") or "GET").upper()
            self._form = {
                "action": urljoin(self.base_url, data.get("action") or self.base_url),
                "method": method if method in {"GET", "POST"} else "GET",
                "fields": {},
            }
            self.forms.append(self._form)
        elif self._form is not None and tag.casefold() in {"input", "textarea", "select", "button"}:
            if tag.casefold() == "input" and str(data.get("type", "")).casefold() == "file":
                return
            name = _safe_field(data.get("name", ""))
            if name is not None:
                self._form["fields"].setdefault(name, _safe_value(data.get("value", "")))

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "form":
            self._form = None


class _ScriptSurfaceParser(HTMLParser):
    """Collect inline script text only long enough to make a raw-free projection."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.script_count = 0
        self.inline_script_count = 0
        self.external_script_count = 0
        self.module_script_count = 0
        self._in_script = False
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() == "script":
            self.script_count += 1
            attributes = {str(key).casefold(): str(value or "") for key, value in attrs}
            if attributes.get("src"):
                self.external_script_count += 1
                self._in_script = False
            else:
                self.inline_script_count += 1
                self._in_script = True
            if attributes.get("type", "").casefold() == "module":
                self.module_script_count += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script and len("".join(self._chunks)) < MAX_BODY_BYTES:
            self._chunks.append(str(data)[:MAX_BODY_BYTES])

    @property
    def source(self) -> str:
        return "\n".join(self._chunks)[:MAX_BODY_BYTES]


def _javascript_surface(body: bytes, content_type: str) -> dict[str, Any]:
    def empty(status: str) -> dict[str, Any]:
        return {
            "status": status,
            "script_count": 0,
            "inline_script_count": 0,
            "external_script_count": 0,
            "module_script_count": 0,
            "api_kinds": [],
            "keyword_kinds": [],
            "raw_retained": False,
            "execution_performed": False,
            "semantic_overlay_only": True,
        }

    if "html" not in str(content_type).casefold():
        return empty("not_observed")
    parser = _ScriptSurfaceParser()
    try:
        parser.feed(body.decode("utf-8", "replace"))
        parser.close()
    except (TypeError, ValueError):
        return empty("parse_error")
    projected = tokenize_javascript_snapshot(parser.source)
    api_kinds = sorted({str(token.get("value")) for token in projected.get("tokens", []) if token.get("kind") == "api"})[:24]
    keyword_kinds = sorted({str(token.get("value")) for token in projected.get("tokens", []) if token.get("kind") == "keyword"})[:24]
    semantic = project_js_source(parser.source, local_fixture=True)
    chain = project_js_chain_source(parser.source, local_fixture=True)
    semantic_context = semantic.get("javascript_context") if isinstance(semantic.get("javascript_context"), Mapping) else {}
    semantic_surface = semantic.get("javascript_surface") if isinstance(semantic.get("javascript_surface"), Mapping) else {}
    chain_context = chain.get("decode_filter_context") if isinstance(chain.get("decode_filter_context"), Mapping) else {}
    sink_context = str(semantic_context.get("sink_context") or "sink_not_observed")
    # ``dataset`` is a DOM property sink even though the older PG-387 lexical
    # catalog does not classify it as innerHTML/textContent/attribute syntax.
    if sink_context == "sink_not_observed" and {"dataset", "setattribute"}.intersection(api_kinds):
        sink_context = "dom_property_sink"
    dynamic_code = bool(semantic_surface.get("dynamic_code") == "present_blocked" or chain.get("javascript_surface", {}).get("dynamic_code"))
    persistent_state = bool(semantic_surface.get("persistent_write") or chain.get("javascript_surface", {}).get("persistent_write"))
    external_or_dynamic = bool(
        semantic_surface.get("external_network")
        or semantic_context.get("external_or_dynamic_loader")
        or chain.get("javascript_surface", {}).get("external_network")
    )
    status = "partial_external_script" if parser.external_script_count else ("observed" if parser.script_count else "not_observed")
    return {
        "status": status,
        "script_count": min(parser.script_count, 8),
        "inline_script_count": min(parser.inline_script_count, 8),
        "external_script_count": min(parser.external_script_count, 8),
        "module_script_count": min(parser.module_script_count, 8),
        "api_kinds": api_kinds,
        "keyword_kinds": keyword_kinds,
        "source_sha256": projected.get("source_sha256"),
        "source_kind": str(semantic_context.get("source_kind") or "unknown_source"),
        "parser_kind": str(semantic_context.get("parser_kind") or "none_observed"),
        "normalization_chain": [str(item) for item in semantic_context.get("normalization_chain", [])][:12],
        "filter_shape": str(semantic_context.get("filter_shape") or "none_observed"),
        "guard_shape": str(semantic_context.get("guard_shape") or "none_observed"),
        "control_flow_shape": str(semantic_context.get("control_flow_shape") or "straight_line"),
        "event_shape": str(semantic_context.get("event_shape") or "none_observed"),
        "ast_shape": str(semantic_context.get("ast_shape") or "expression_only"),
        "source_to_sink_shape": f"{semantic_context.get('source_kind', 'unknown_source')}_to_{sink_context}",
        "sink_context": sink_context,
        "decoder_chain": [str(item) for item in chain_context.get("decoder_chain", [])][:12],
        "filter_stage": str(chain_context.get("filter_stage") or "none_observed"),
        "guard_precedence": str(chain_context.get("guard_precedence") or "not_observed"),
        "external_or_dynamic_loader": external_or_dynamic,
        "persistent_state": persistent_state,
        "dynamic_code": dynamic_code,
        "raw_retained": False,
        "execution_performed": False,
        "semantic_overlay_only": True,
    }


def _normalise_url(url: str, *, base_origin: str) -> str | None:
    try:
        joined = urljoin(base_origin + "/", url)
        parsed = urlsplit(joined)
        if parsed.scheme not in {"http", "https"} or not _same_origin(joined, base_origin + "/"):
            return None
        if parsed.username or parsed.password or parsed.fragment or ".." in parsed.path.split("/"):
            return None
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
            if _safe_field(key) is None:
                return None
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path or "/", parsed.query, ""))
    except (ValueError, TypeError):
        return None


def _json_signals(body: bytes, content_type: str) -> dict[str, Any]:
    if "json" not in content_type:
        return {"keys": [], "tokens": [], "booleans": {}, "numbers": {}}
    try:
        parsed = json.loads(body.decode("utf-8", "replace"))
    except (TypeError, ValueError, UnicodeDecodeError):
        return {"keys": [], "tokens": [], "booleans": {}, "numbers": {}}
    if not isinstance(parsed, dict):
        return {"keys": [], "tokens": [], "booleans": {}, "numbers": {}}
    keys = sorted(str(key)[:64] for key in parsed.keys())[:32]
    tokens: list[str] = []
    booleans: dict[str, bool] = {}
    numbers: dict[str, int | float] = {}
    for key, value in parsed.items():
        key_text = str(key)[:64]
        if isinstance(value, bool):
            booleans[key_text] = value
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            numbers[key_text] = value
        if isinstance(value, str) and _TOKEN_RE.fullmatch(value):
            tokens.append(value)
    return {"keys": keys, "tokens": sorted(set(tokens))[:32], "booleans": booleans, "numbers": numbers}


async def _fetch(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    form: Mapping[str, Any] | None = None,
    content: bytes | None = None,
    headers: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Fetch one bounded response; body is returned only to the evaluator."""

    total = 0
    chunks: list[bytes] = []
    request_headers = {"accept": "text/html,application/json;q=0.9,*/*;q=0.1", "x-sift-probe": "sift-lab"}
    request_headers.update({str(key).lower(): str(value) for key, value in (headers or {}).items()})
    try:
        async with client.stream(method, url, headers=request_headers, data=form if content is None else None, content=content) as response:
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if len(b"".join(chunks)) < MAX_BODY_BYTES:
                    remaining = MAX_BODY_BYTES - len(b"".join(chunks))
                    chunks.append(chunk[:remaining])
                if total >= MAX_BODY_BYTES:
                    break
            body = b"".join(chunks)[:MAX_BODY_BYTES]
            content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().casefold()
            location = response.headers.get("location", "")
            projection = {
                "ok": True,
                "status_code": response.status_code,
                "status_class": f"{response.status_code // 100}xx",
                "content_type": content_type,
                "location_present": bool(location),
                "location_origin": _origin(urljoin(url, location)) if location else None,
                "body_bytes_bucket": min(total // 256, MAX_BODY_BYTES // 256),
                "body_truncated": total > len(body),
                "body_sha256": _sha256(body),
                "marker_reflected": False,
                "script_surface": {
                    "script_tag_present": b"<script" in body.lower(),
                    "event_attribute_present": bool(re.search(rb"\bon[a-z]+\s*=", body, re.I)),
                },
                "javascript_surface": _javascript_surface(body, content_type),
                "json": _json_signals(body, content_type),
            }
            receipt_ref = response.extensions.get("bba_execution_receipt_ref")
            if isinstance(receipt_ref, Mapping):
                projection["task_browser_execution"] = {
                    key: receipt_ref[key] for key in (
                        "task_id", "action_id", "preflight_sha256", "session_id",
                        "request_sha256", "receipt_sha256", "execution_surface",
                    ) if key in receipt_ref
                }
            return projection, body
    except (httpx.HTTPError, OSError, ValueError) as error:
        return {"ok": False, "error_class": type(error).__name__, "error": str(error)[:240]}, b""


def _mark_projection(projection: dict[str, Any], body: bytes, marker: str) -> dict[str, Any]:
    checked = dict(projection)
    checked["marker_reflected"] = marker.encode("utf-8") in body
    checked["marker_html_context"] = f'data-sift-marker="{html.escape(marker)}"'.encode("utf-8") in body
    return checked


def _route_record(url: str, *, method: str = "GET", fields: Mapping[str, Any] | None = None, action_source: str = "crawl") -> dict[str, Any]:
    path, query = _path_query(url)
    clean_fields = {field: _safe_value(value) for field, value in (fields or {}).items() if _safe_field(field) is not None}
    clean_fields.update({field: value for field, value in query.items() if field not in clean_fields})
    return {
        "method": method.upper(),
        "path": path,
        "url": url,
        "field_names": sorted(clean_fields)[:MAX_FIELDS],
        "field_values": {field: clean_fields[field] for field in sorted(clean_fields)[:MAX_FIELDS]},
        "action_source": action_source,
    }


async def crawl_target(
    client: httpx.AsyncClient,
    target_url: str,
    *,
    max_routes: int = MAX_ROUTES,
) -> dict[str, Any]:
    """Crawl same-origin GET links and forms into a bounded manifest."""

    target = validate_active_lab_target(target_url)
    origin = _origin(target)
    queue = [target]
    seen: set[str] = set()
    routes: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    while queue and len(routes) < max(1, min(int(max_routes), MAX_ROUTES)):
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        projection, body = await _fetch(client, "GET", current)
        route = _route_record(current, action_source="document")
        route["response_projection"] = projection
        routes.append(route)
        content_type = str(projection.get("content_type", ""))
        if not projection.get("ok") or "html" not in content_type:
            continue
        parser = _SurfaceParser(current)
        parser.feed(body.decode("utf-8", "replace"))
        for link in parser.links:
            normal = _normalise_url(link, base_origin=origin)
            if normal and normal not in seen and len(queue) + len(routes) < max_routes:
                queue.append(normal)
        for form in parser.forms:
            action = _normalise_url(str(form.get("action", "")), base_origin=origin)
            if not action:
                skipped.append({"reason": "cross_origin_or_invalid_form", "source": current})
                continue
            form_route = _route_record(action, method=str(form.get("method", "GET")), fields=form.get("fields"), action_source="form")
            form_route["source_url"] = current
            if not any(item["method"] == form_route["method"] and item["path"] == form_route["path"] and item.get("field_names") == form_route.get("field_names") for item in routes):
                routes.append(form_route)
                if len(routes) >= max_routes:
                    break
    manifest = {
        "schema_version": CRAWL_SCHEMA,
        "target_origin": origin,
        "start_url": target,
        "routes": routes[:MAX_ROUTES],
        "skipped": skipped[:MAX_ROUTES],
        "stats": {
            "route_count": len(routes[:MAX_ROUTES]),
            "get_count": sum(int(item["method"] == "GET") for item in routes[:MAX_ROUTES]),
            "post_count": sum(int(item["method"] == "POST") for item in routes[:MAX_ROUTES]),
        },
    }
    manifest["manifest_sha256"] = _sha256(manifest)
    return manifest


@dataclass(frozen=True)
class _ProbeTemplate:
    family: str
    variant: str
    payload_ref: str
    requires_stateful: bool = False
    requires_adapter: bool = False


def _templates_for_family(family: str) -> tuple[_ProbeTemplate, ...]:
    if family == "reflected_xss":
        return (_ProbeTemplate(family, "html_marker", "xss.inert_html_marker"), _ProbeTemplate(family, "encoded_marker", "xss.double_encoded_marker"))
    if family == "stored_xss":
        return (_ProbeTemplate(family, "stored_marker", "xss.inert_html_marker", requires_stateful=True),)
    if family == "dom_xss_surface":
        return (_ProbeTemplate(family, "dom_marker", "xss.dom_source_marker"),)
    if family == "sql_injection":
        return (_ProbeTemplate(family, "boolean_shape", "sql.boolean_shape"), _ProbeTemplate(family, "quote_boundary", "sql.quote_boundary"))
    if family == "ssrf_internal":
        return (_ProbeTemplate(family, "loopback_metadata", "ssrf.loopback_metadata"),)
    if family == "xxe_local_entity":
        return (_ProbeTemplate(family, "local_entity", "xxe.local_entity"),)
    if family == "path_traversal":
        return (_ProbeTemplate(family, "synthetic_parent", "path.synthetic_parent"),)
    if family == "csrf_state_change":
        return (_ProbeTemplate(family, "missing_token_form", "csrf.missing_token", requires_stateful=True),)
    if family == "open_redirect":
        return (_ProbeTemplate(family, "same_origin_redirect", "redirect.same_origin_sink"),)
    if family == "logic_replay":
        return (_ProbeTemplate(family, "identical_replay", "logic.identical_replay", requires_stateful=True),)
    if family == "logic_boundary":
        return (_ProbeTemplate(family, "bounded_value_transition", "logic.boundary_value", requires_stateful=True),)
    if family == "parameter_tampering":
        return (_ProbeTemplate(family, "zero_or_negative_boundary", "logic.parameter_boundary", requires_stateful=True),)
    if family == "workflow_state_machine":
        return (_ProbeTemplate(family, "skip_transition", "logic.workflow_skip", requires_stateful=True),)
    if family == "authorization_object":
        return (_ProbeTemplate(family, "role_object_pair", "authorization.role_object_pair", requires_adapter=True),)
    if family == "command_injection":
        return (_ProbeTemplate(family, "synthetic_command", "command.synthetic_probe"),)
    if family == "ssti":
        return (_ProbeTemplate(family, "synthetic_template", "ssti.synthetic_probe"),)
    if family in ADAPTER_ONLY_FAMILIES:
        return (_ProbeTemplate(family, "adapter_required", f"adapter.{family}", requires_adapter=True),)
    raise ValueError(f"unknown lab probe family: {family}")


def _family_matches_route(family: str, route: Mapping[str, Any]) -> bool:
    path = str(route.get("path", "")).casefold()
    fields = {str(item).casefold() for item in route.get("field_names", [])}
    if family in {"reflected_xss", "dom_xss_surface"}:
        return bool(fields & XSS_FIELD_HINTS) or any(token in path for token in ("search", "query", "comment", "message", "dom", "xss"))
    if family == "stored_xss":
        return str(route.get("method")) == "POST" and bool(fields & XSS_FIELD_HINTS)
    if family == "sql_injection":
        return bool(fields & SQL_FIELD_HINTS) or any(token in path for token in ("sql", "search", "query", "product", "item"))
    if family == "ssrf_internal":
        return bool(fields & URL_FIELD_HINTS) or any(token in path for token in ("ssrf", "proxy", "fetch", "webhook"))
    if family == "path_traversal":
        return bool(fields & PATH_FIELD_HINTS) or any(token in path for token in ("file", "download", "path", "template", "travers"))
    if family == "open_redirect":
        return bool(fields & REDIRECT_FIELD_HINTS) or any(token in path for token in ("redirect", "return", "next"))
    if family == "xxe_local_entity":
        return str(route.get("method")) == "POST" and any(token in path for token in ("xml", "xxe", "import", "upload"))
    if family in {"csrf_state_change", "logic_replay", "logic_boundary"}:
        return str(route.get("method")) == "POST" and bool(route.get("field_names"))
    if family == "parameter_tampering":
        return str(route.get("method")) == "POST" and (bool(fields & {"quantity", "price", "amount", "discount", "total"}) or any(token in path for token in ("order", "checkout", "payment", "tamper")))
    if family == "workflow_state_machine":
        return str(route.get("method")) == "POST" and (bool(fields & {"action", "state", "status", "step"}) or any(token in path for token in ("workflow", "approve", "checkout", "state")))
    if family == "authorization_object":
        return bool(fields & {"id", "user_id", "account_id", "object_id", "resource_id"})
    if family == "command_injection":
        return bool(fields & {"cmd", "command", "exec", "ping", "host", "ip", "target"}) or any(token in path for token in ("cmd", "exec", "ping", "command", "shell"))
    if family == "ssti":
        return bool(fields & {"template", "name", "content", "message", "body", "input", "value"}) or any(token in path for token in ("template", "render", "ssti", "jinja", "tpl"))
    return False


def _raw_probe(template: _ProbeTemplate, *, marker: str, field: str | None, target_origin: str, route: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return the lab-only wire value and a user-facing payload manifest."""

    family = template.family
    if family in {"reflected_xss", "stored_xss", "dom_xss_surface"}:
        if template.variant == "encoded_marker":
            value = html.escape(html.escape(f'<span data-sift-marker="{marker}">{marker}</span>'))
        else:
            value = f'<span data-sift-marker="{marker}">{marker}</span>'
        return value, {"kind": "marker_markup", "field": field, "value": value}
    if family == "sql_injection":
        value = "1 OR 1=1" if template.variant == "boolean_shape" else "'"
        return value, {"kind": "bounded_sql_probe", "field": field, "value": value}
    if family == "ssrf_internal":
        value = f"{target_origin}/internal/metadata"
        return value, {"kind": "loopback_only_url", "field": field, "value": value}
    if family == "xxe_local_entity":
        value = "<!DOCTYPE lab [<!ENTITY sift 'sift-lab-marker'>]><lab>&sift;</lab>"
        return value, {"kind": "local_xml_entity", "field": None, "value": value}
    if family == "path_traversal":
        value = "../../synthetic"
        return value, {"kind": "synthetic_parent_reference", "field": field, "value": value}
    if family == "open_redirect":
        value = f"{target_origin}/redirect-sink"
        return value, {"kind": "same_origin_redirect_target", "field": field, "value": value}
    if family == "csrf_state_change":
        value = "1"
        return value, {"kind": "missing_token_form", "field": field, "value": value}
    if family == "logic_replay":
        value = marker
        return value, {"kind": "identical_replay_canary", "field": field, "value": value}
    if family == "logic_boundary":
        value = "0"
        return value, {"kind": "bounded_boundary_value", "field": field, "value": value}
    if family == "parameter_tampering":
        value = "0"
        return value, {"kind": "bounded_parameter_boundary", "field": field, "value": value}
    if family == "workflow_state_machine":
        value = "approve"
        return value, {"kind": "workflow_transition_skip", "field": field, "value": value}
    if family == "authorization_object":
        value = "2"
        return value, {"kind": "object_id_pair", "field": field, "value": value}
    if family == "command_injection":
        # Bounded, non-destructive synthetic command probe.  Only a marker
        # echo is attempted; no destructive shell commands are emitted.
        value = f"echo sift-lab-{marker}"
        return value, {"kind": "synthetic_command_echo", "field": field, "value": value}
    if family == "ssti":
        # Bounded template-expression probe.  Uses a harmless arithmetic
        # expression that renders a marker when evaluated by a template engine.
        value = f"{{{{7*7}}}}-sift-{marker}"
        return value, {"kind": "synthetic_template_expression", "field": field, "value": value}
    if family == "prototype_pollution":
        if template.variant == "constructor_bypass":
            value = json.dumps({"constructor": {"prototype": {"sift_canary": marker}}})
        else:
            value = json.dumps({"__proto__": {"sift_canary": marker}})
        return value, {"kind": "bounded_prototype_canary", "field": field, "value": value}
    if family == "nosql_injection":
        value = json.dumps({"$ne": marker})
        return value, {"kind": "bounded_nosql_operator", "field": field, "value": value}
    raise ValueError(f"family {family} has no sendable template")


def _request_shape(route: Mapping[str, Any], *, field: str | None, value: str, marker: str, target_origin: str) -> dict[str, Any]:
    method = str(route.get("method", "GET")).upper()
    base_url = str(route.get("url") or (target_origin + str(route.get("path") or "/")))
    fields = {str(key): _safe_value(item) for key, item in dict(route.get("field_values") or {}).items() if _safe_field(str(key)) is not None}
    if field:
        fields[field] = value
    if method == "GET":
        return {"method": "GET", "url": _set_query(base_url, fields), "headers": {}, "form": None, "content": None}
    return {"method": "POST", "url": base_url, "headers": {"content-type": "application/x-www-form-urlencoded"}, "form": fields, "content": None}


_WHITEBOX_UNLOCKABLE_FAMILIES = frozenset({"prototype_pollution", "nosql_injection"})


def build_probe_plan(
    manifest: Mapping[str, Any],
    *,
    families: Iterable[str] | None = None,
    marker: str = "sift-lab-plan",
    static_hints: Any | None = None,
    probe_variant: str | None = None,
) -> list[dict[str, Any]]:
    """Build a crawl-grounded plan without making network requests.

    Args:
        manifest:      Crawl manifest from crawl_target().
        families:      Restrict to these probe families (default: all).
        marker:        Canary marker string embedded in probe payloads.
        static_hints:  Optional SinkHintResult from static_sink_hint.extract_sink_hints().
                       When provided, statically identified sink families are force-matched
                       on all routes (overriding the keyword heuristic), white-box attested
                       families (prototype_pollution, nosql_injection) are unlocked with
                       bounded canary probes, and all guided probes are elevated to the
                       front of the probe queue with ``static_guided=True`` and
                       ``recommended_strategy``.
    """
    chosen_source = ALL_FAMILIES if families is None else families
    chosen = tuple(dict.fromkeys(str(item) for item in chosen_source))
    if probe_variant is not None and (probe_variant not in {"boolean_shape", "quote_boundary"} or
            chosen != ("sql_injection",)):
        raise ValueError("invalid_sql_probe_variant")
    unknown = set(chosen) - (SENDABLE_FAMILIES | ADAPTER_ONLY_FAMILIES)
    if unknown:
        raise ValueError(f"unknown lab probe families: {sorted(unknown)}")
    target_origin = str(manifest.get("target_origin", ""))
    _validate_target(target_origin + "/")

    # ── Build static-hint lookup tables ──────────────────────────────────────
    _path_families: dict[str, list[str]] = {}
    _path_fields: dict[str, list[str]] = {}
    _family_strategies: dict[str, str] = {}
    _wildcard_families: list[str] = []

    if static_hints is not None:
        _path_families = {k: list(v) for k, v in (getattr(static_hints, "path_families", {}) or {}).items()}
        _path_fields = {k: list(v) for k, v in (getattr(static_hints, "path_fields", {}) or {}).items()}
        _family_strategies = dict(getattr(static_hints, "family_strategies", {}) or {})
        _wildcard_families = list(_path_families.get("*", []))

    def _static_families_for_route(route: Mapping[str, Any]) -> list[str]:
        path_key = str(route.get("path", "")).lower()
        hint_fams = list(_path_families.get(path_key, []) or _wildcard_families)
        return [f for f in hint_fams if f in (SENDABLE_FAMILIES | _WHITEBOX_UNLOCKABLE_FAMILIES)]

    def _extra_fields_for_route(route: Mapping[str, Any]) -> list[str]:
        path_key = str(route.get("path", "")).lower()
        return list(_path_fields.get(path_key, []) or _path_fields.get("*", []))

    # Probes split into two buckets: guided (front of queue) vs normal (back)
    guided_plans: list[dict[str, Any]] = []
    normal_plans: list[dict[str, Any]] = []

    for route in list(manifest.get("routes") or [])[:MAX_ROUTES]:
        base_fields = [str(item) for item in route.get("field_names", []) if _safe_field(str(item)) is not None]
        extra_fields = [f for f in _extra_fields_for_route(route) if _safe_field(f) and f not in base_fields]
        fields = base_fields + extra_fields

        static_fams = _static_families_for_route(route)
        guided_families_done: set[str] = set()

        for family in chosen:
            is_static_guided = family in static_fams
            rec_strat = _family_strategies.get(family)

            if family in ADAPTER_ONLY_FAMILIES and not (is_static_guided and family in _WHITEBOX_UNLOCKABLE_FAMILIES):
                normal_plans.append({
                    "probe_id": f"{family}:{route.get('method')}:{route.get('path')}",
                    "family": family,
                    "variant": "adapter_required",
                    "status": "requires_target_adapter",
                    "method": route.get("method", "GET"),
                    "path": route.get("path", "/"),
                    "route_response_projection": route.get("response_projection") if isinstance(route.get("response_projection"), Mapping) else {},
                    "field_names": fields,
                    "payload_ref": f"adapter.{family}",
                    "wire_send_allowed": False,
                    "static_guided": is_static_guided,
                    "recommended_strategy": rec_strat,
                })
                continue

            keyword_match = _family_matches_route(family, route)
            if not keyword_match and not is_static_guided:
                continue

            if is_static_guided and family == "prototype_pollution":
                variant_name = "constructor_bypass" if rec_strat == "constructor_prototype_bypass" else "canary_property"
                templates: tuple[_ProbeTemplate, ...] = (
                    _ProbeTemplate(family, variant_name, f"prototype.{variant_name}", requires_stateful=True),
                )
            elif is_static_guided and family == "nosql_injection":
                templates = (
                    _ProbeTemplate(family, "operator_ne", "nosql.operator_ne"),
                )
            elif family == "sql_injection" and probe_variant is not None:
                templates = tuple(template for template in _templates_for_family(family)
                    if template.variant == probe_variant)
            else:
                templates = _templates_for_family(family)

            candidate_fields = fields or [None]
            if family == "xxe_local_entity":
                candidate_fields = [None]
            for field in candidate_fields[:MAX_FIELDS]:
                for template in templates:
                    current_marker = marker if _SAFE_MARKER_RE.fullmatch(marker) else _marker()
                    value, payload_manifest = _raw_probe(template, marker=current_marker, field=field, target_origin=target_origin, route=route)
                    candidate = _request_shape(route, field=field, value=value, marker=current_marker, target_origin=target_origin)
                    if family == "sql_injection":
                        # Compare the candidate with the page's real baseline
                        # value; a generated marker is not a valid SQL control
                        # and can create a syntax-error-only false signal.
                        control_value = _safe_value((route.get("field_values") or {}).get(field or "", "1"), "1")
                    elif family not in {"xxe_local_entity", "csrf_state_change", "logic_boundary", "parameter_tampering", "workflow_state_machine"}:
                        control_value = current_marker
                    else:
                        control_value = _safe_value((route.get("field_values") or {}).get(field or "", "1"), "1")
                    control = _request_shape(route, field=field, value=control_value, marker=current_marker, target_origin=target_origin)
                    if family == "xxe_local_entity":
                        candidate["content"] = value.encode("utf-8")
                        candidate["form"] = None
                        candidate["headers"] = {"content-type": "application/xml"}
                        control["content"] = b"<lab />"
                        control["form"] = None
                        control["headers"] = {"content-type": "application/xml"}
                    plan_entry = {
                        "probe_id": f"{family}:{template.variant}:{route.get('method')}:{route.get('path')}:{field or '-'}",
                        "family": family,
                        "variant": template.variant,
                        "status": "requires_target_adapter" if template.requires_adapter else "planned",
                        "method": candidate["method"],
                        "path": route.get("path", "/"),
                        "route_response_projection": route.get("response_projection") if isinstance(route.get("response_projection"), Mapping) else {},
                        "field_name": field,
                        "payload_ref": template.payload_ref,
                        "payload_manifest": payload_manifest,
                        "candidate": candidate,
                        "control": control,
                        "requires_stateful_reset": template.requires_stateful,
                        "requires_target_adapter": template.requires_adapter,
                        "wire_send_allowed": not template.requires_adapter,
                        "model_context_excludes_wire_payload": True,
                        "static_guided": is_static_guided,
                        "recommended_strategy": rec_strat,
                    }
                    if is_static_guided and family not in guided_families_done:
                        guided_plans.append(plan_entry)
                        guided_families_done.add(family)
                    else:
                        normal_plans.append(plan_entry)
                    if len(guided_plans) + len(normal_plans) >= MAX_PROBES:
                        return (guided_plans + normal_plans)[:MAX_PROBES]

    # Static-guided probes go first — highest-confidence signals
    return (guided_plans + normal_plans)[:MAX_PROBES]


def build_custom_probe_plans(
    manifest: Mapping[str, Any],
    custom_payloads: Iterable[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Bind operator-reviewed custom strings to exact crawled lab routes.

    Custom values remain evaluator/operator data.  They are never passed to
    the model policy; the policy only sees the abstract route projection and
    the adapter binds the reviewed value after the normal scope/reset gates.
    """

    if not custom_payloads:
        return []
    target_origin = str(manifest.get("target_origin", ""))
    _validate_target(target_origin + "/")
    routes = list(manifest.get("routes") or [])[:MAX_ROUTES]
    plans: list[dict[str, Any]] = []
    for index, supplied in enumerate(custom_payloads):
        if not isinstance(supplied, Mapping):
            raise ValueError("custom payload entry must be an object")
        if supplied.get("operator_reviewed") is not True:
            raise ValueError("custom payload requires operator_reviewed=true")
        family = str(supplied.get("family") or "")
        if family not in SENDABLE_FAMILIES:
            raise ValueError(f"custom payload family is not sendable: {family}")
        method = str(supplied.get("method") or "GET").upper()
        if method not in {"GET", "POST"}:
            raise ValueError("custom payload method must be GET or POST")
        path = str(supplied.get("path") or "")
        field = _safe_field(str(supplied.get("field") or ""))
        value = supplied.get("value")
        if field is None:
            raise ValueError("custom payload field is invalid or sensitive")
        if not isinstance(value, str) or not value or len(value) > MAX_VALUE_LENGTH:
            raise ValueError("custom payload value must be a non-empty bounded string")
        supplied_marker = supplied.get("marker")
        if supplied_marker is not None and not _SAFE_MARKER_RE.fullmatch(str(supplied_marker)):
            raise ValueError("custom payload marker is invalid")
        marker_match = _CUSTOM_MARKER_RE.search(value)
        custom_marker = str(supplied_marker) if supplied_marker is not None else (marker_match.group(1) if marker_match else None)
        matched = next(
            (
                route
                for route in routes
                if str(route.get("method", "GET")).upper() == method
                and str(route.get("path", "")) == path
                and field in {str(item) for item in route.get("field_names", [])}
            ),
            None,
        )
        if matched is None:
            raise ValueError("custom payload must bind to an exact crawled method/path/field")
        template = _templates_for_family(family)[0]
        marker = _marker("sift-custom")
        candidate = _request_shape(matched, field=field, value=value, marker=marker, target_origin=target_origin)
        control_value = _safe_value((matched.get("field_values") or {}).get(field, "base"), "base")
        control = _request_shape(matched, field=field, value=control_value, marker=marker, target_origin=target_origin)
        payload_id = str(supplied.get("payload_id") or f"custom-{index + 1}")[:96]
        plans.append(
            {
                "probe_id": f"custom:{payload_id}:{family}:{method}:{path}:{field}",
                "family": family,
                "variant": "custom_reviewed",
                "status": "planned",
                "method": method,
                "path": path,
                "route_response_projection": matched.get("response_projection") if isinstance(matched.get("response_projection"), Mapping) else {},
                "field_name": field,
                "payload_ref": f"custom.reviewed.{payload_id}",
                "custom_marker": custom_marker,
                "payload_manifest": {
                    "kind": "reviewed_custom_payload",
                    "payload_id": payload_id,
                    "field": field,
                    "value": value,
                    "operator_reviewed": True,
                    "raw_payload_stored_for_model": False,
                },
                "candidate": candidate,
                "control": control,
                "requires_stateful_reset": template.requires_stateful,
                "requires_target_adapter": False,
                "wire_send_allowed": True,
                "custom_payload": True,
                "model_context_excludes_wire_payload": True,
            }
        )
    return plans


def _shape_delta(control: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    fields = ("status_class", "content_type", "location_present", "location_origin", "marker_reflected", "marker_html_context")
    return {
        "changed_fields": [field for field in fields if control.get(field) != candidate.get(field)],
        "shape_changed": any(control.get(field) != candidate.get(field) for field in fields),
    }


def _default_observation(family: str, control: Mapping[str, Any], candidate: Mapping[str, Any], replay: Mapping[str, Any] | None) -> dict[str, Any]:
    delta = _shape_delta(control, candidate)
    tokens = set((candidate.get("json") or {}).get("tokens") or [])
    booleans = (candidate.get("json") or {}).get("booleans") or {}
    signal = False
    if family in {"reflected_xss", "stored_xss", "dom_xss_surface"}:
        signal = bool(candidate.get("marker_html_context") or candidate.get("marker_reflected"))
    elif family == "sql_injection":
        signal = "DIFFERENTIAL" in tokens or delta["shape_changed"]
    elif family == "ssrf_internal":
        signal = "SSRF_DIFFERENTIAL" in tokens
    elif family == "xxe_local_entity":
        signal = "XXE_DIFFERENTIAL" in tokens
    elif family == "path_traversal":
        signal = "TRAVERSAL_DIFFERENTIAL" in tokens
    elif family == "csrf_state_change":
        signal = booleans.get("state_changed") is True
    elif family in {"logic_replay", "logic_boundary"}:
        signal = booleans.get("state_changed") is True or delta["shape_changed"]
    elif family in {"parameter_tampering", "workflow_state_machine"}:
        signal = booleans.get("state_changed") is True or "DIFFERENTIAL" in tokens or "BYPASS" in tokens or delta["shape_changed"]
    elif family == "open_redirect":
        signal = bool(candidate.get("location_present")) and candidate.get("location_origin") != control.get("location_origin")
    elif family == "authorization_object":
        signal = delta["shape_changed"]
    elif family == "command_injection":
        signal = "CMD_DIFFERENTIAL" in tokens or "CMD_EXECUTED" in tokens or delta["shape_changed"]
    elif family == "ssti":
        signal = "SSTI_DIFFERENTIAL" in tokens or "SSTI_RENDERED" in tokens or "49" in str(candidate.get("json", {}).get("numbers", {})) or delta["shape_changed"]
    replay_stable = replay is not None and _shape_delta(candidate, replay)["shape_changed"] is False
    return {
        "candidate_signal": signal,
        "shape_delta": delta,
        "replay_stable": replay_stable,
        "typed_oracle": {"status": "unavailable", "positive": False, "positive_authority": False},
        "decision": "candidate" if signal else "clean_observation",
    }


def _report_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Return a serialized plan without evaluator wire objects."""

    return {key: value for key, value in plan.items() if key not in {"candidate", "control"}}


async def run_active_lab_scan(
    target_url: str,
    *,
    operator_confirmed: bool,
    allow_stateful: bool = False,
    fresh_reset_attested: bool = False,
    adapter_name: str = "generic",
    model_mode: str = "off",
    custom_payloads: Iterable[Mapping[str, Any]] | None = None,
    families: Iterable[str] | None = None,
    max_routes: int = MAX_ROUTES,
    max_probes: int = MAX_PROBES,
    http_transport: httpx.AsyncBaseTransport | None = None,
    require_task_browser_execution_receipts: bool = False,
    static_hints: Any | None = None,
    probe_variant: str | None = None,
) -> dict[str, Any]:
    """Crawl and execute a bounded active probe plan against one lab origin.

    Args:
        static_hints:  Optional SinkHintResult from static_sink_hint.extract_sink_hints().
                       Enables white-box guided probe prioritization.
    """

    if not operator_confirmed:
        raise ValueError("主动靶场扫描需要 operator_confirmed=true")
    if families is not None:
        families=tuple(dict.fromkeys(str(item) for item in families))
    if type(require_task_browser_execution_receipts) is not bool:
        raise ValueError("task browser receipt requirement must be boolean")
    if probe_variant is not None and probe_variant not in {"boolean_shape", "quote_boundary"}:
        raise ValueError("invalid_sql_probe_variant")
    if probe_variant is not None and families != ("sql_injection",):
        raise ValueError("invalid_sql_probe_variant")
    if probe_variant is not None and custom_payloads:
        raise ValueError("sql_probe_variant_conflicts_with_custom_payloads")
    target = validate_active_lab_target(target_url)
    target_origin = _origin(target)
    from .codex_vuln_lab_adapter import get_lab_adapter
    from .lab_model_policy import ModelGuidedProbePolicy

    adapter = get_lab_adapter(adapter_name, target_origin=target_origin)
    model_policy = ModelGuidedProbePolicy(model_mode)
    marker = _marker()
    timeout = httpx.Timeout(8.0, connect=3.0, read=8.0, write=3.0, pool=3.0)
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=2)
    client_kwargs: dict[str, Any] = {"timeout": timeout, "limits": limits, "follow_redirects": False, "cookies": {}}
    if http_transport is not None:
        client_kwargs["transport"] = http_transport
    async with httpx.AsyncClient(**client_kwargs) as client:
        adapter_start_reset: dict[str, Any] | None = None
        if adapter is not None:
            adapter_start_reset = await adapter.reset(client, target_origin)
            if adapter_start_reset.get("clean") is not True:
                projection = adapter_start_reset.get("projection")
                if (isinstance(projection, Mapping) and
                        type(projection.get("status_code")) is int and
                        100 <= projection["status_code"] <= 599):
                    failure = f"status_{projection['status_code']}"
                else:
                    error_class = (projection.get("error_class")
                        if isinstance(projection, Mapping) else None)
                    error_detail = (projection.get("error")
                        if isinstance(projection, Mapping) else None)
                    transport_prefix = "visible_browser_request_failed_"
                    if (isinstance(error_detail, str) and
                            error_detail.startswith(transport_prefix)):
                        code = error_detail[len(transport_prefix):]
                        if re.fullmatch(r"(?:active_probe_|browser_http_|preflight_|sql_feedback_|task_|execution_|invalid_)[A-Za-z0-9_]{0,39}", code):
                            failure = "request_" + code
                        else:
                            failure = "unknown"
                    else:
                        safe_transport_classes = {
                            "ConnectError", "ReadTimeout", "NetworkError",
                            "RemoteProtocolError", "UnsupportedProtocol",
                            "TimeoutException",
                        }
                        failure = ("transport_" + error_class
                            if error_class in safe_transport_classes else "unknown")
                raise RuntimeError(f"active_probe_reset_failed_{failure}")
        manifest = await crawl_target(client, target, max_routes=max_routes)
        probe_limit = max(1, min(int(max_probes), MAX_PROBES))
        plans = build_probe_plan(manifest, families=families, marker=marker,
            static_hints=static_hints,probe_variant=probe_variant)[:probe_limit]
        if custom_payloads:
            if adapter is None:
                raise ValueError("custom payloads require a target-specific adapter")
            custom_plans = build_custom_probe_plans(manifest, custom_payloads)
            # Operator-reviewed plans must not disappear merely because the
            # normal family queue consumed the probe budget.  Reserve slots
            # for them while retaining the bounded global plan count.
            plans = plans[: max(0, probe_limit - len(custom_plans))] + custom_plans[:probe_limit]
        results: list[dict[str, Any]] = []
        pending = list(plans)
        while pending:
            plan = pending.pop(0)
            model_decision = model_policy.decide(plan)
            if model_decision is not None and model_decision.get("selected_by_model") is not True:
                blocked = {_key: value for _key, value in _report_plan(plan).items()}
                blocked.update({"status": "blocked", "decision": "abstain", "reason": "model_ask_missing_abstract_observation"})
                model_next = model_policy.observe(plan, blocked)
                model_policy.attach(blocked, model_decision, model_next)
                results.append(blocked)
                pending = model_policy.prioritize_after_feedback(pending, plan, model_next)
                continue
            if plan.get("status") == "requires_target_adapter" or plan.get("requires_target_adapter"):
                if adapter is not None:
                    custom = await adapter.execute_custom(client, plan, origin=target_origin, marker=marker)
                    if custom is not None:
                        model_next = model_policy.observe(plan, custom)
                        model_policy.attach(custom, model_decision, model_next)
                        results.append(custom)
                        pending = model_policy.prioritize_after_feedback(pending, plan, model_next)
                        continue
                abstain = {_key: value for _key, value in _report_plan(plan).items()}
                abstain.update({"decision": "abstain", "reason": "target_adapter_required"})
                model_next = model_policy.observe(plan, abstain)
                model_policy.attach(abstain, model_decision, model_next)
                results.append(abstain)
                pending = model_policy.prioritize_after_feedback(pending, plan, model_next)
                continue
            if plan.get("requires_stateful_reset") and not allow_stateful:
                blocked = {_key: value for _key, value in _report_plan(plan).items()}
                blocked.update({"status": "blocked", "decision": "abstain", "reason": "stateful_probe_requires_explicit_reset_lane"})
                model_next = model_policy.observe(plan, blocked)
                model_policy.attach(blocked, model_decision, model_next)
                results.append(blocked)
                pending = model_policy.prioritize_after_feedback(pending, plan, model_next)
                continue
            if plan.get("requires_stateful_reset") and adapter is None and not fresh_reset_attested:
                blocked = {_key: value for _key, value in _report_plan(plan).items()}
                blocked.update({"status": "blocked", "decision": "abstain", "reason": "stateful_probe_requires_fresh_reset_attestation"})
                model_next = model_policy.observe(plan, blocked)
                model_policy.attach(blocked, model_decision, model_next)
                results.append(blocked)
                pending = model_policy.prioritize_after_feedback(pending, plan, model_next)
                continue
            probe_reset_before: dict[str, Any] | None = None
            if adapter is not None:
                probe_reset_before = await adapter.reset(client, target_origin)
                if probe_reset_before.get("clean") is not True:
                    blocked = {_key: value for _key, value in _report_plan(plan).items()}
                    blocked.update({"status": "blocked", "decision": "abstain", "reason": "adapter_fresh_reset_failed", "reset": probe_reset_before})
                    model_next = model_policy.observe(plan, blocked)
                    model_policy.attach(blocked, model_decision, model_next)
                    results.append(blocked)
                    pending = model_policy.prioritize_after_feedback(pending, plan, model_next)
                    continue
            control = plan["control"]
            candidate = plan["candidate"]
            probe_marker = str(plan.get("custom_marker") or marker)
            control_projection, control_body = await _fetch(client, control["method"], control["url"], form=control.get("form"), content=control.get("content"), headers=control.get("headers"))
            if adapter is not None and plan.get("requires_stateful_reset"):
                probe_reset_before = await adapter.reset(client, target_origin)
            candidate_projection, candidate_body = await _fetch(client, candidate["method"], candidate["url"], form=candidate.get("form"), content=candidate.get("content"), headers=candidate.get("headers"))
            candidate_projection = _mark_projection(candidate_projection, candidate_body, probe_marker)
            replay_projection: dict[str, Any] | None = None
            if not plan.get("requires_stateful_reset") or (adapter is not None and plan.get("family") == "logic_replay"):
                replay_projection, replay_body = await _fetch(client, candidate["method"], candidate["url"], form=candidate.get("form"), content=candidate.get("content"), headers=candidate.get("headers"))
                replay_projection = _mark_projection(replay_projection, replay_body, probe_marker)
            verification_projections: dict[str, dict[str, Any]] = {}
            if adapter is not None:
                for verification in adapter.verification_requests(plan, target_origin, probe_marker):
                    request = verification["request"]
                    verification_projection, verification_body = await _fetch(client, request["method"], request["url"], form=request.get("form"), content=request.get("content"), headers=request.get("headers"))
                    verification_projections[str(verification["label"])] = _mark_projection(verification_projection, verification_body, probe_marker)
            negative_projection: dict[str, Any] | None = None
            if adapter is not None:
                negative_request = adapter.negative_request(plan, target_origin)
                if negative_request is not None:
                    if plan.get("requires_stateful_reset"):
                        negative_reset = await adapter.reset(client, target_origin)
                    else:
                        negative_reset = None
                    negative_projection, negative_body = await _fetch(client, negative_request["method"], negative_request["url"], form=negative_request.get("form"), content=negative_request.get("content"), headers=negative_request.get("headers"))
                    negative_projection = _mark_projection(negative_projection, negative_body, probe_marker)
            observation = _default_observation(plan["family"], control_projection, candidate_projection, replay_projection)
            oracle_result = {"decision": observation["decision"], "typed_oracle": {"status": "unavailable", "positive": False, "positive_authority": False}}
            if adapter is not None:
                oracle_result = adapter.evaluate_standard(
                    plan,
                    observation=observation,
                    candidate=candidate_projection,
                    reference=control_projection,
                    replay=replay_projection,
                    negative=negative_projection,
                    verifications=verification_projections,
                    reset=probe_reset_before or {},
                    marker=probe_marker,
                )
            task_browser_receipts: dict[str, Any] | None = None
            if require_task_browser_execution_receipts:
                reset_projection = (probe_reset_before or {}).get("projection", {})
                receipt_roles = {
                    "reset": reset_projection.get("task_browser_execution"),
                    "reference": control_projection.get("task_browser_execution"),
                    "candidate": candidate_projection.get("task_browser_execution"),
                    "replay": (replay_projection or {}).get("task_browser_execution"),
                    "negative": (negative_projection or {}).get("task_browser_execution"),
                }
                required_roles = tuple(receipt_roles)
                refs = [receipt_roles[role] for role in required_roles]
                complete = all(
                    isinstance(ref, Mapping) and
                    set(ref) == {"task_id", "action_id", "preflight_sha256",
                        "session_id", "request_sha256", "receipt_sha256",
                        "execution_surface"} and
                    all(isinstance(ref.get(key), str) and ref.get(key)
                        for key in ref) and
                    ref.get("execution_surface") == "electron_visible_browserview_session_fetch"
                    for ref in refs
                )
                same_binding = complete and len({
                    (ref["task_id"], ref["preflight_sha256"], ref["session_id"])
                    for ref in refs
                }) == 1
                distinct_actions = complete and len({
                    ref["action_id"] for ref in refs
                }) == len(required_roles)
                task_browser_receipts = {
                    "schema_version": "bba-active-probe-browser-receipt-join-v1",
                    "required_roles": list(required_roles),
                    "roles": receipt_roles,
                    "complete": bool(complete and same_binding and distinct_actions),
                    "same_task_preflight_session": bool(same_binding),
                    "distinct_task_actions": bool(distinct_actions),
                }
                oracle = oracle_result.get("typed_oracle")
                if isinstance(oracle, dict):
                    oracle["task_browser_receipts_complete"] = task_browser_receipts["complete"]
                    if not task_browser_receipts["complete"]:
                        oracle.update({
                            "status": "incomplete_task_browser_receipts",
                            "positive": False,
                            "positive_authority": False,
                        })
                        oracle_result["decision"] = (
                            "candidate" if oracle.get("candidate_signal") else "clean_observation"
                        )
            sent_result = {
                **_report_plan(plan),
                "status": "sent",
                "decision": oracle_result["decision"],
                "observation": observation,
                "typed_oracle": oracle_result["typed_oracle"],
                **({"task_browser_receipts": task_browser_receipts}
                   if task_browser_receipts is not None else {}),
                "responses": {
                    "control": control_projection,
                    "candidate": candidate_projection,
                    "replay": replay_projection,
                    "negative": negative_projection,
                    "verification": verification_projections,
                },
                "request_count": 2 + int(replay_projection is not None) + int(negative_projection is not None) + len(verification_projections),
                "reset": {"before": probe_reset_before, "fresh_reset_attested": bool(fresh_reset_attested or adapter is not None)},
                "evidence_sha256": _sha256({"plan": _report_plan(plan), "responses": {"control": control_projection, "candidate": candidate_projection, "replay": replay_projection, "negative": negative_projection, "verification": verification_projections}, "oracle": oracle_result["typed_oracle"]}),
                "raw_response_body_stored": False,
            }
            model_next = model_policy.observe(plan, sent_result)
            model_policy.attach(sent_result, model_decision, model_next)
            results.append(sent_result)
            pending = model_policy.prioritize_after_feedback(pending, plan, model_next)
    counts = {
        "routes": int(manifest["stats"]["route_count"]),
        "planned": len(plans),
        "sent": sum(int(item.get("status") == "sent") for item in results),
        "blocked": sum(int(item.get("status") == "blocked") for item in results),
        "adapter_required": sum(int(item.get("status") == "requires_target_adapter") for item in results),
        "candidate": sum(int(item.get("decision") == "candidate") for item in results),
        "clean": sum(int(item.get("decision") == "clean_observation") for item in results),
        "abstain": sum(int(item.get("decision") == "abstain") for item in results),
        "confirmed_positive": sum(int(item.get("decision") == "confirmed_positive") for item in results),
    }
    report = {
        "schema_version": SCAN_SCHEMA,
        "target": {"origin": _origin(target), "start_url": target, "authorized_scope": "docker_local_allowlist"},
        "crawl": manifest,
        "probe_families": list(dict.fromkeys(str(item) for item in (families or ALL_FAMILIES))),
        "counts": counts,
        "probes": results,
        "model": model_policy.summary(),
        "typed_oracle": {
            "available": adapter is not None,
            "adapter": getattr(adapter, "name", None),
            "confirmed_positive": counts["confirmed_positive"] > 0,
            "reason": "target-specific adapter" if adapter is not None else "generic active runner requires target-specific evaluator",
        },
        "task_browser_execution": {
            "required_for_confirmation": require_task_browser_execution_receipts,
            "confirmed_role_receipt_joins": sum(
                int(bool(item.get("task_browser_receipts", {}).get("complete")))
                for item in results
            ),
            "task_browser_receipt_join_failures": sum(
                int(item.get("decision") == "candidate" and
                    item.get("typed_oracle", {}).get("status") == "incomplete_task_browser_receipts")
                for item in results
            ),
        },
        "reset": {
            "stateful_probe_required": any(bool(item.get("requires_stateful_reset")) for item in plans),
            "fresh_reset_attested": bool(fresh_reset_attested or adapter is not None),
            "fresh_reset_proof_available": adapter is not None and bool(adapter_start_reset and adapter_start_reset.get("clean")),
            "adapter_start": adapter_start_reset,
        },
        "safety": {
            "operator_confirmed": True,
            "loopback_or_explicit_docker_allowlist": True,
            "same_origin_crawl": True,
            "follow_redirects": False,
            "external_network": False,
            "credentials_accessed": False,
            "raw_response_body_stored": False,
            "model_context_includes_wire_payload": False,
            "stateful_lane_explicit": bool(allow_stateful),
            "fresh_reset_attested": bool(fresh_reset_attested or adapter is not None),
            "adapter": getattr(adapter, "name", None),
            "destructive_probe_families": False,
        },
        "promotion": {"training": False, "memory": False, "payload_catalog": False, "vulnerability_claim": False},
    }
    report["evidence_sha256"] = _sha256(report)
    return report


__all__ = [
    "ADAPTER_ONLY_FAMILIES",
    "ALL_FAMILIES",
    "CRAWL_SCHEMA",
    "SCAN_SCHEMA",
    "SENDABLE_FAMILIES",
    "build_probe_plan",
    "build_custom_probe_plans",
    "crawl_target",
    "run_active_lab_scan",
    "validate_active_lab_target",
]
