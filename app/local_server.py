"""Local Domain AI HTTP Bridge Server.

Exposes the local specialized AI formal verification engines (Tree-sitter UCPG, MCTS, AAR, Experience Bank)
as a high-performance HTTP service on http://127.0.0.1:8861 for Chrome Extensions and local tools.
"""

from __future__ import annotations

import json
import hashlib
import ipaddress
import logging
import math
import os
import re
import socket
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import sys
import urllib.error
from urllib.parse import urlsplit

from app.agent_bridge import DomainAIToolDispatcher, OPENAI_TOOL_DEFINITIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LocalAIServer")

PORT = 8861

_PROVIDER_RECEIPT_MARKER = b": bba-provider-receipt-v1 "
_PROVIDER_FAILURE_RECEIPT_MARKER = b": bba-provider-failure-receipt-v1 "


def _observe_provider_sse_line(line: bytes, identities: dict[str, set[str]]) -> None:
    """Collect only response identity metadata; never retain streamed content."""
    if not line.startswith(b"data:"):
        return
    data = line[5:].strip()
    if not data or data == b"[DONE]":
        return
    try:
        chunk = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, TypeError, ValueError):
        return
    if not isinstance(chunk, dict):
        return
    for source_key, identity_key in (("id", "response_ids"), ("model", "models")):
        value = chunk.get(source_key)
        if isinstance(value, str) and value:
            identities[identity_key].add(value)
    choices = chunk.get("choices", [])
    for choice in choices if isinstance(choices, list) else []:
        if isinstance(choice, dict) and isinstance(choice.get("finish_reason"), str):
            identities["finish_reasons"].add(choice["finish_reason"])


def _build_provider_stream_receipt(raw_request: bytes, endpoint: str, upstream_status: int,
                                   response_sha256: str, response_byte_count: int,
                                   identities: dict[str, set[str]]) -> dict[str, object]:
    """Create metadata-only evidence for the exact upstream request and SSE bytes."""
    def unique(key: str) -> str | None:
        values = identities[key]
        return next(iter(values)) if len(values) == 1 else None

    return {
        "schema_version": "bba-provider-stream-receipt-v1",
        "upstream_http_status": upstream_status,
        "upstream_endpoint_sha256": hashlib.sha256(endpoint.encode("utf-8")).hexdigest(),
        "request_body_sha256": hashlib.sha256(raw_request).hexdigest(),
        "response_body_sha256": response_sha256,
        "response_byte_count": response_byte_count,
        "provider_response_id": unique("response_ids"),
        "provider_response_id_count": len(identities["response_ids"]),
        "provider_model": unique("models"),
        "provider_model_count": len(identities["models"]),
        "finish_reason": unique("finish_reasons"),
        "finish_reason_count": len(identities["finish_reasons"]),
        "raw_request_saved": False,
        "raw_response_saved": False,
    }


def _build_provider_stream_failure_receipt(raw_request: bytes,
                                           attempts: list[dict[str, object]]) -> dict[str, object]:
    """Record only bounded failure metadata; upstream error bodies are never read or relayed."""
    last = attempts[-1] if attempts else {}
    return {
        "schema_version": "bba-provider-stream-failure-receipt-v1",
        "upstream_http_status": last.get("upstream_http_status"),
        "upstream_endpoint_sha256": last.get("upstream_endpoint_sha256"),
        "request_body_sha256": hashlib.sha256(raw_request).hexdigest(),
        "failure_category": last.get("failure_category", "transport_error"),
        "attempt_count": len(attempts),
        "attempts": attempts[:3],
        "raw_request_saved": False,
        "raw_response_saved": False,
    }


def _provider_failure_attempt(endpoint: str, error: Exception) -> dict[str, object]:
    """Reduce provider failures to safe status/category metadata without retaining error text."""
    if isinstance(error, urllib.error.HTTPError):
        status = error.code if type(error.code) is int and 100 <= error.code <= 599 else None
        category = "http_error"
        error.close()
    else:
        reason = error.reason if isinstance(error, urllib.error.URLError) else error
        status = None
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
        "upstream_endpoint_sha256": hashlib.sha256(endpoint.encode("utf-8")).hexdigest(),
        "upstream_http_status": status,
        "failure_category": category,
    }


# The upstream server is authoritative for context length; this bridge only
# relays what it reports. MAX_PAYLOAD_BYTES is a runaway-payload guard sized
# far above any real server window (1M tokens is ~4 MB of JSON), not a
# second context limit.
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
UPSTREAM_TIMEOUT_SECONDS = 1800
MODELS_TIMEOUT_SECONDS = 10
FALLBACK_MAX_MODEL_LEN = 65_536
MAX_BROWSER_SOURCE_FILES = 32
MAX_BROWSER_SOURCE_BYTES = 1_048_576
_CHROME_EXTENSION_ID_RE = re.compile(r"[a-p]{32}\Z")


def _browser_inspection_request_context(origin: str,
                                        local_context: object = None) -> dict[str, object]:
    """Derive non-user-controlled MV3 caller context from the HTTP Origin.

    An absent/invalid allowlist intentionally produces an unverified context.
    The raw extension ID and Origin are not returned or logged.
    """
    extension_id = None
    try:
        parsed = urlsplit(origin or "")
        candidate = parsed.netloc
        if (parsed.scheme == "chrome-extension" and candidate == parsed.hostname and
                parsed.path == "" and not parsed.query and not parsed.fragment and
                _CHROME_EXTENSION_ID_RE.fullmatch(candidate or "")):
            extension_id = candidate
    except (TypeError, ValueError):
        extension_id = None

    allowed_ids = {
        item.strip().lower()
        for item in os.environ.get("V601_ALLOWED_EXTENSION_IDS", "").split(",")
        if _CHROME_EXTENSION_ID_RE.fullmatch(item.strip().lower())
    }
    allowed = bool(extension_id and extension_id in allowed_ids)
    context: dict[str, object] = {
        "browser_extension_origin_allowlisted": allowed,
        "extension_id_sha256": hashlib.sha256(extension_id.encode("ascii")).hexdigest()
            if allowed and extension_id else None,
        "attestation_channel": "chrome_extension_origin_allowlist" if allowed else "not_verified",
        "source_candidate_status": "not_requested",
    }
    if not isinstance(local_context, dict) or local_context.get("source_candidate_opt_in") is not True:
        return context
    if not allowed:
        context["source_candidate_status"] = "blocked_extension_origin"
        return context

    candidate_version = local_context.get("source_candidate_version", "v32")
    if not isinstance(candidate_version, str) or candidate_version not in {"v32", "v33"}:
        context["source_candidate_status"] = "unsupported_candidate_version"
        return context

    target_origin = local_context.get("target_origin")
    try:
        parsed_target = urlsplit(target_origin if isinstance(target_origin, str) else "")
        host = (parsed_target.hostname or "").lower()
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
        _ = parsed_target.port  # reject malformed ports
        target_is_origin = parsed_target.path in ("", "/") and not parsed_target.query and not parsed_target.fragment
        target_is_http = parsed_target.scheme in {"http", "https"} and not parsed_target.username and not parsed_target.password
    except (TypeError, ValueError):
        loopback = target_is_origin = target_is_http = False
    if not (loopback and target_is_origin and target_is_http):
        context["source_candidate_status"] = "blocked_target_scope"
        return context

    supplied_files = local_context.get("source_files")
    if not isinstance(supplied_files, list) or not supplied_files or len(supplied_files) > MAX_BROWSER_SOURCE_FILES:
        context["source_candidate_status"] = "invalid_source_bundle"
        return context

    from app.cpg_diagnostic import DiagnosticError, normalize_source_files, normalize_source_path

    raw_files: dict[str, str] = {}
    source_bytes = 0
    try:
        for item in supplied_files:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not isinstance(item.get("content"), str):
                raise DiagnosticError("invalid_source_bundle")
            source_path = normalize_source_path(item["path"])
            source_content = item["content"]
            source_bytes += len(source_content.encode("utf-8"))
            if source_bytes > MAX_BROWSER_SOURCE_BYTES or source_path in raw_files:
                raise DiagnosticError("invalid_source_bundle")
            raw_files[source_path] = source_content
        normalized = normalize_source_files(raw_files)
    except (DiagnosticError, UnicodeError, TypeError, ValueError):
        context["source_candidate_status"] = "invalid_source_bundle"
        return context

    javascript = {path: source for path, source in normalized.items()
                  if path.lower().endswith((".js", ".mjs", ".cjs"))}
    if not javascript:
        context["source_candidate_status"] = "unsupported_source_bundle"
        return context

    file_hashes = [
        {"path": path, "bytes": len(source.encode("utf-8")),
         "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
        for path, source in sorted(javascript.items())
    ]
    bundle_material = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    context.update({
        "source_candidate_status": "ready_unattested",
        "source_candidate_version": candidate_version,
        "source_candidate_files": javascript,
        "source_candidate_file_hashes": file_hashes,
        "source_candidate_bundle_sha256": hashlib.sha256(bundle_material).hexdigest(),
        "source_candidate_file_count": len(javascript),
        "source_candidate_bytes": source_bytes,
        "source_candidate_target_scope": "loopback",
        # The upload is caller-provided and is not proven to match the loaded page.
        "source_candidate_binding_state": "caller_supplied_unattested",
    })
    return context

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP Server for handling concurrent tool executions."""
    daemon_threads = True


_DEMO_TARGET_STATE: dict[str, object] = {}


def start_or_get_demo_target() -> dict[str, object]:
    """Starts or resets the built-in 9-vulnerability WAF + Multi-Step Stateful Target Server."""
    import threading
    from http.server import ThreadingHTTPServer
    from experiments.run_live_agent_pentest import TARGET_APP_JS_SOURCE, _LiveVulnAppHandler

    _LiveVulnAppHandler.comments_store = []
    if not _DEMO_TARGET_STATE.get("url"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _LiveVulnAppHandler)
        port = server.server_address[1]
        url = f"http://127.0.0.1:{port}/"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        _DEMO_TARGET_STATE["server"] = server
        _DEMO_TARGET_STATE["url"] = url

    return {
        "status": "running",
        "target_url": _DEMO_TARGET_STATE["url"],
        "source_code": TARGET_APP_JS_SOURCE,
        "session_a_user": "alice",
        "session_b_user": "bob",
        "owner_object_id": "1001",
        "attacker_object_id": "1002",
        "description": "内置 9 漏洞实战靶场（6 类单步 WAF 绕过 + Stored XSS / CSRF / 双 Session IDOR 跨步利用链）",
    }


def _upstream_base_url() -> str:
    """Resolve the configured provider base URL (the /v1 root)."""
    import os
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    return os.getenv("LLM_BASE_URL", "http://127.0.0.1:18001/v1").rstrip("/")


def _upstream_model_entry() -> dict[str, object]:
    """Relay the provider's own model entry so its window is never re-invented here.

    The server owns max_model_len: an SM80 box reports 64K, a Hopper box 1M.
    If the provider is unreachable the bridge still answers, but says the
    window is unknown instead of asserting a number it did not observe.
    """
    import urllib.request

    entry: dict[str, object] = {
        "id": "DeepSeek-V4-Flash-0731", "object": "model", "owned_by": "deepseek-gpu4-7",
    }
    try:
        request = urllib.request.Request(f"{_upstream_base_url()}/models", method="GET")
        with urllib.request.urlopen(request, timeout=MODELS_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read(1_048_576).decode("utf-8"))
        rows = payload.get("data") if isinstance(payload, dict) else None
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and row.get("id") == "DeepSeek-V4-Flash-0731":
                value = row.get("max_model_len")
                if type(value) is int and value > 0:
                    entry["max_model_len"] = value
                return entry
    except Exception:
        pass
    entry["max_model_len_state"] = "unavailable_from_provider"
    return entry


def _proxy_llm_chat_completions(raw_body: bytes, auth_header: str = "") -> tuple[int, dict[str, object]]:
    """Forwards Chrome Extension /v1/chat/completions to DeepSeek-V4-Flash via SSH tunnel (GPU 4-7) or configured gateway."""
    import os
    import urllib.request
    import urllib.error

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass

    env_base = os.getenv("LLM_BASE_URL", "http://127.0.0.1:18001/v1").rstrip("/")
    env_key = os.getenv("LLM_API_KEY", "none")

    endpoint = f"{env_base.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    token = auth_header.replace("Bearer ", "").strip() if auth_header else ""
    if not token and env_key and env_key.lower() != "none":
        token = env_key
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(endpoint, data=raw_body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT_SECONDS) as resp:
            resp_bytes = resp.read()
            return resp.status, json.loads(resp_bytes.decode("utf-8"))
    except Exception as error:
        failure = _provider_failure_attempt(endpoint, error)
        return 502, {
            "error": {
                "message": "Configured LLM upstream unavailable; inspect safe failure metadata.",
                "type": "upstream_error",
                **failure,
            }
        }


class LocalAIToolHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler for Domain AI Tool calls with scoped origin validation."""

    def _is_origin_allowed(self) -> bool:
        origin = self.headers.get("Origin", "")
        if not origin:
            return True  # Local CLI / curl / direct internal tool access
        return (
            origin.startswith("chrome-extension://")
            or "127.0.0.1" in origin
            or "localhost" in origin
        )

    def _set_cors_headers(self) -> None:
        origin = self.headers.get("Origin", "")
        allowed_origin = origin if (origin and self._is_origin_allowed()) else "*"
        self.send_header("Access-Control-Allow-Origin", allowed_origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self) -> None:
        """Handle CORS pre-flight requests from Chrome extension."""
        if not self._is_origin_allowed():
            self.send_response(403)
            self.end_headers()
            return
        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        """Health check & status inspection."""
        if self.path in ("/", "/health", "/status"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._set_cors_headers()
            self.end_headers()
            status_data = {
                "status": "online",
                "service": "BlackBoxAnalyze Local AI Formal Verification & Multi-Step Exploit Chain Engine",
                "version": "1.3.0",
                "loaded_engines": [
                    "Tree-sitter Universal CPG Builder & Guard Weakness Auditor",
                    "Multi-Step Exploit Chain Engine (Stored XSS / CSRF Forge / Dual-Session IDOR)",
                    "Four-Agent ReAct WAF-Bypass Engine + DeepSeek-V4-Flash-0731 (GPU 4-7 Tunnel)",
                    "Neural-Guided MCTS AST Auto-Remediator",
                    "Adaptive Probe Mutator & Experience Vector Bank",
                ],
                "available_tools": [t["function"]["name"] for t in OPENAI_TOOL_DEFINITIONS],
                "demo_target_url": _DEMO_TARGET_STATE.get("url"),
            }
            self.wfile.write(json.dumps(status_data, ensure_ascii=False, indent=2).encode("utf-8"))
        elif self.path in ("/v1/models", "/models"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._set_cors_headers()
            self.end_headers()
            models_data = {
                "object": "list",
                "data": [_upstream_model_entry()],
            }
            self.wfile.write(json.dumps(models_data, ensure_ascii=False).encode("utf-8"))
        elif self.path in ("/experience/stats", "/v1/experience/stats"):
            try:
                from app.experience_bank import get_experience_bank
                bank = get_experience_bank()
                records = bank._memory_trajectories
                eligible = bank.learning_eligible_records
                total = len(records)
                success = sum(1 for t in eligible if t.is_success)
                families: dict[str, int] = {}
                for t in records:
                    families[t.vuln_family] = families.get(t.vuln_family, 0) + 1
                stats = {
                    "total_records": total,
                    "success_records": success,
                    "unreviewed_records": sum(1 for t in records if t.admission_status == "unreviewed"),
                    "legacy_advisory_records": len(bank.legacy_advisory_records),
                    "candidate_success_claims": sum(
                        1 for t in records if t.admission_status == "unreviewed" and t.is_success
                    ),
                    "learning_eligible_records": len(eligible),
                    "learning_status": "disabled_until_provenance_review_contract",
                    "family_distribution": families,
                    "top_families": sorted(families.items(), key=lambda x: -x[1])[:5],
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(stats, ensure_ascii=False, indent=2).encode("utf-8"))
            except Exception as exc:
                self.send_response(500)
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
        else:
            self.send_response(404)
            self._set_cors_headers()
            self.end_headers()

    def _handle_stream_chat(self, raw_body: bytes, auth_header: str) -> None:
        """Forward chat/completions with stream=true and relay SSE chunks back to client."""
        import os
        import socket
        import urllib.request
        import urllib.error

        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass

        env_base = os.getenv("LLM_BASE_URL", "http://127.0.0.1:18001/v1").rstrip("/")
        env_key = os.getenv("LLM_API_KEY", "none")
        candidate_endpoints = [f"{env_base.rstrip('/')}/chat/completions"]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self._set_cors_headers()
        self.end_headers()

        headers = {"Content-Type": "application/json"}
        token = auth_header.replace("Bearer ", "").strip() if auth_header else ""
        if not token and env_key and env_key.lower() != "none":
            token = env_key
        if token:
            headers["Authorization"] = f"Bearer {token}"

        failed_attempts: list[dict[str, object]] = []
        for endpoint in candidate_endpoints:
            req = urllib.request.Request(endpoint, data=raw_body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT_SECONDS) as resp:
                    upstream_status = getattr(resp, "status", None)
                    if upstream_status is None:
                        upstream_status = resp.getcode()
                    upstream_status = int(upstream_status)
                    response_digest = hashlib.sha256()
                    response_byte_count = 0
                    response_tail = b""
                    identities = {"response_ids": set(), "models": set(), "finish_reasons": set()}
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        response_digest.update(line)
                        response_byte_count += len(line)
                        response_tail = (response_tail + line)[-4:]
                        _observe_provider_sse_line(line, identities)
                        try:
                            self.wfile.write(line)
                            self.wfile.flush()
                        except Exception:
                            return
                receipt = _build_provider_stream_receipt(
                    raw_body, endpoint, upstream_status, response_digest.hexdigest(),
                    response_byte_count, identities)
                separator = b"" if response_tail.endswith((b"\n\n", b"\r\n\r\n")) else b"\n\n"
                receipt_comment = (_PROVIDER_RECEIPT_MARKER +
                                   json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8") +
                                   b"\n\n")
                try:
                    self.wfile.write(separator + receipt_comment)
                    self.wfile.flush()
                except Exception:
                    return
                return
            except Exception as error:
                failed_attempts.append(_provider_failure_attempt(endpoint, error))
                continue

        # If all upstreams fail, expose only a generic SSE error plus safe metadata.
        failure_receipt = _build_provider_stream_failure_receipt(raw_body, failed_attempts)
        err_payload = json.dumps({
            "error": {
                "message": "Provider request failed; see metadata-only failure receipt.",
                "type": "upstream_unavailable",
            }
        })
        try:
            self.wfile.write(f"data: {err_payload}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.write(
                _PROVIDER_FAILURE_RECEIPT_MARKER +
                json.dumps(failure_receipt, sort_keys=True, separators=(",", ":")).encode("utf-8") +
                b"\n\n")
            self.wfile.flush()
        except Exception:
            pass



    def do_POST(self) -> None:
        """Tool execution, demo target launcher, and DeepSeek LLM proxy endpoint."""
        if not self._is_origin_allowed():
            self.send_response(403)
            self.end_headers()
            return

        content_len = int(self.headers.get("Content-Length", 0))
        if content_len > MAX_PAYLOAD_BYTES:
            self.send_response(413)
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"status": "error", "error": "Payload exceeds 64MB limit"}).encode("utf-8"))
            return

        post_body = self.rfile.read(content_len) if content_len > 0 else b"{}"

        if self.path in ("/start_demo_target", "/v1/start_demo_target"):
            try:
                info = start_or_get_demo_target()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(info, ensure_ascii=False).encode("utf-8"))
            except Exception as exc:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False).encode("utf-8"))
            return

        if self.path in ("/v1/chat/completions", "/chat/completions"):
            auth_hdr = self.headers.get("Authorization", "")
            # Support streaming: if client asked for stream=true, forward via SSE
            try:
                body_dict = json.loads(post_body.decode("utf-8")) if post_body else {}
                is_stream = body_dict.get("stream", False)
            except Exception:
                is_stream = False

            if is_stream:
                self._handle_stream_chat(post_body, auth_hdr)
            else:
                status_code, resp_obj = _proxy_llm_chat_completions(post_body, auth_hdr)
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(resp_obj, ensure_ascii=False).encode("utf-8"))
            return

        if self.path in ("/record_experience", "/v1/record_experience"):
            try:
                from app.experience_bank import get_experience_bank, TrajectoryRecord
                payload = json.loads(post_body.decode("utf-8"))
                bank = get_experience_bank()
                rec = TrajectoryRecord(
                    target_name=str(payload.get("target_name", "manual")),
                    vuln_family=str(payload.get("vuln_family", "unknown")),
                    attempt_round=int(payload.get("attempt_round", 1)),
                    strategy_applied=str(payload.get("strategy_applied", "manual")),
                    payload_sample="",  # never store raw payload
                    thought_reasoning=str(payload.get("thought_reasoning", ""))[:400],
                    observation_summary=str(payload.get("observation_summary", ""))[:400],
                    reflexion_content=str(payload.get("reflexion_content", ""))[:400],
                    is_success=bool(payload.get("is_success", False)),
                    reward_score=float(payload.get("reward_score", 0.0)),
                    response_status=int(payload.get("response_status", 200)),
                )
                bank.record_episode(rec)
                resp_data = {
                    "status": "recorded",
                    "admission_status": rec.admission_status,
                    "candidate_success_claim": rec.is_success,
                    "reward_status": "unverified_claim",
                    "learning_eligible": False,
                    "storage_scope": "process_memory_only",
                    "total_records": len(bank._memory_trajectories),
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(resp_data, ensure_ascii=False).encode("utf-8"))
            except Exception as exc:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False).encode("utf-8"))
            return

        if self.path in ("/export_experience", "/v1/export_experience"):
            try:
                import io
                from app.experience_bank import get_experience_bank
                bank = get_experience_bank()
                buf = io.StringIO()
                import json as _json
                eligible = bank.learning_eligible_records
                advisory = bank.legacy_advisory_records
                for t in advisory:
                    # Keep the legacy export route useful for review without
                    # exporting payloads or caller-controlled prose as evidence.
                    family = str(t.vuln_family).strip().lower()
                    strategy = str(t.strategy_applied).strip().lower()
                    if not re.fullmatch(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", family) or len(family) > 64:
                        family = "unknown"
                    if not re.fullmatch(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", strategy) or len(strategy) > 64:
                        strategy = "unknown"
                    try:
                        reward_claim = float(t.reward_score)
                    except (TypeError, ValueError):
                        reward_claim = None
                    if reward_claim is not None and not math.isfinite(reward_claim):
                        reward_claim = None
                    buf.write(_json.dumps({
                        "family": family,
                        "strategy": strategy,
                        "thought": "Legacy advisory record; the claim has not been independently reviewed.",
                        "reflexion": "Use only to suggest a hypothesis; verify with fresh matched controls.",
                        "reward_claim": reward_claim,
                        "reward_status": "unverified_claim",
                        "rounds": t.attempt_round,
                        "admission_status": t.admission_status,
                        "evidence_status": "legacy_unverified_advisory",
                        "learning_eligible": False,
                        "finding_authority": False,
                    }, ensure_ascii=False) + "\n")
                data_bytes = buf.getvalue().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Disposition", "attachment; filename=\"experience_bank.jsonl\"")
                self.send_header("Content-Length", str(len(data_bytes)))
                self.send_header("X-Experience-Learning-Eligible", str(len(eligible)))
                self.send_header("X-Experience-Learning-Status", "disabled-until-provenance-review-contract")
                self.send_header("X-Experience-Advisory-Count", str(len(advisory)))
                self.send_header("X-Experience-Export-Scope", "legacy-advisory-only")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(data_bytes)
            except Exception as exc:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False).encode("utf-8"))
            return



        if self.path in ("/v1/custom_model/inspect", "/custom_model/inspect"):
            try:
                payload = json.loads(post_body.decode("utf-8"))
                local_context = payload.pop("local_context", None) if isinstance(payload, dict) else None
                request_context = _browser_inspection_request_context(self.headers.get("Origin", ""), local_context)
                result = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", payload,
                                                              request_context=request_context)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            except Exception as exc:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False).encode("utf-8"))
            return

        if self.path in ("/execute_tool", "/v1/execute_tool"):

            try:
                payload = json.loads(post_body.decode("utf-8"))
                tool_name = payload.get("tool_name") or payload.get("name", "")
                arguments = payload.get("arguments") or payload.get("args", {})

                logger.info(f"Executing tool: {tool_name}")
                request_context = (
                    _browser_inspection_request_context(self.headers.get("Origin", ""), payload.get("local_context"))
                    if tool_name == "autonomous_custom_model_inspect" else None
                )
                result = DomainAIToolDispatcher.execute_tool(tool_name, arguments,
                                                             request_context=request_context)

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            except Exception as exc:
                logger.exception(f"Error handling tool execution: {exc}")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                err_resp = {"status": "error", "error": str(exc)}
                self.wfile.write(json.dumps(err_resp, ensure_ascii=False).encode("utf-8"))
        else:
            self.send_response(404)
            self._set_cors_headers()
            self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        """Silence default console spam, use standard logger."""
        logger.info(f"{self.address_string()} - {format % args}")


def run_server(port: int = PORT) -> None:
    """Starts the Local AI Bridge Server."""
    server_address = ("127.0.0.1", port)
    httpd = ThreadedHTTPServer(server_address, LocalAIToolHandler)
    logger.info(f"🚀 Local Domain AI Engine Server is RUNNING at http://127.0.0.1:{port}")
    logger.info(f"   Health check: http://127.0.0.1:{port}/health")
    logger.info(f"   Tool dispatch endpoint: http://127.0.0.1:{port}/execute_tool")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Local AI Engine Server...")
    except Exception as exc:
        logger.exception(f"Unexpected error in Local AI Engine Server: {exc}")
    finally:
        try:
            httpd.server_close()
        except Exception:
            pass



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="BlackBoxAnalyze Local AI Domain Engine HTTP Server")
    parser.add_argument("pos_port", nargs="?", type=int, default=None, help="Port number (positional)")
    parser.add_argument("-p", "--port", type=int, default=PORT, help=f"Port number (default: {PORT})")
    args = parser.parse_args()
    port_to_use = args.pos_port if args.pos_port is not None else args.port
    run_server(port_to_use)
