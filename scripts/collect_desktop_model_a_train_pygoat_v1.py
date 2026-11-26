"""Collect de-identified Model A TRAIN inputs from a pinned PyGoat container.

This is a read-only browser/source-observation collector, not a scanner. It
visits only the start page and a small set of same-origin, query-free GET links.
It never submits forms, sends a probe, queries a challenge oracle, or persists
HTML, JavaScript source, response bodies, cookies, credentials, or route names.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audit_candidate_registry import COLLECTOR_V2_PROFILE, PROFILES
from app.audit_model_worker import file_sha
from app.audit_policy_supervision import policy_targets
from app.audit_runtime_contract import digest
from app.audit_web_observation import encode_successor
from app.browser_source_analysis import analyze_capture
from app.browser_source_successor import build_successor
from app.audit_candidate_compatibility import compatibility
from app.chunked_page_input import build_chunked_page_plan


SCHEMA = "bba-desktop-model-a-pygoat-train-collection-v3"
IMAGE = "docker.io/pygoat/pygoat@sha256:d3d9fd5c11e9cede607116165996580cc203c73ee18c639f7d49cea6ff1e1fb4"
IMAGE_DIGEST = IMAGE.rsplit("@sha256:", 1)[1]
CONTAINER_PREFIX = "bba-model-a-train-pygoat-"
APP_PORT = 8000
MAX_PAGES = 8
MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_SCRIPT_BYTES = 131072
MAX_TOTAL_SCRIPT_BYTES = 524288
DENIED_PATH_SEGMENTS = frozenset({
    "logout", "delete", "remove", "reset", "clear", "destroy", "submit",
    "save", "update", "create", "upload", "download", "checkout", "transfer",
})
ASSET_SUFFIXES = frozenset({".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".woff", ".woff2", ".ttf", ".webp"})
CHROME_CANDIDATES = (
    Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
    Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe",
    Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Google/Chrome/Application/chrome.exe",
)
OUTPUT_ROOT = ROOT / "research" / "desktop_model_a_train_pygoat_v1"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _docker(*args: str, timeout: float = 45.0, check: bool = True) -> str:
    result = subprocess.run(["docker", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError("docker_operation_failed")
    return result.stdout.strip()


def _container_exists(name: str) -> bool:
    return bool(_docker("ps", "-a", "--filter", f"name=^/{name}$", "--format", "{{.Names}}"))


def _safe_relative_path(path: str) -> str | None:
    """Accept only a canonical origin-relative path with no query or traversal."""
    if not isinstance(path, str) or not path or len(path) > 2048 or not path.startswith("/"):
        return None
    if path.startswith("//") or any(ord(char) < 32 or ord(char) == 127 for char in path):
        return None
    parsed = urlsplit(path)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or parsed.path != path:
        return None
    decoded = unquote(parsed.path)
    if decoded.startswith("//") or "\\" in decoded or "://" in decoded:
        return None
    segments = decoded.split("/")
    if any(segment in {".", ".."} for segment in segments):
        return None
    if any(segment.casefold() in DENIED_PATH_SEGMENTS for segment in segments):
        return None
    return parsed.path


def _is_safe_asset_path(path: str) -> bool:
    safe = _safe_relative_path(path)
    return bool(safe and Path(safe.split("/", 1)[-1]).suffix.casefold() in ASSET_SUFFIXES)


_PYTHON_BRIDGE = r'''import base64,json,sys,urllib.error,urllib.request
from urllib.parse import urlsplit,unquote
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,req,fp,code,msg,headers,newurl): return None
opener=urllib.request.build_opener(NoRedirect)
def safe(p):
 if not isinstance(p,str) or not p.startswith('/') or p.startswith('//') or len(p)>2048: return False
 u=urlsplit(p); d=unquote(u.path)
 return not (u.scheme or u.netloc or u.query or u.fragment or u.path!=p or d.startswith('//') or '\\' in d or '://' in d or any(x in {'.','..','logout','delete','remove','reset','clear','destroy','submit','save','update','create','upload','download','checkout','transfer'} for x in d.casefold().split('/')) or any(ord(c)<32 or ord(c)==127 for c in p))
for line in sys.stdin:
 try:
  x=json.loads(line)
  if set(x)!={'method','path','host'} or x['method']!='GET' or not safe(x['path']): raise ValueError()
  req=urllib.request.Request('http://127.0.0.1:8000'+x['path'],headers={'Host':x['host'],'User-Agent':'BBA-local-training-observer/1','Accept':'text/html,application/xhtml+xml,application/javascript,text/css,*/*'},method='GET')
  try:
   r=opener.open(req,timeout=8); code=r.status; headers=dict(r.headers.items()); body=r.read(2097153)
  except urllib.error.HTTPError as e:
   code=e.code; headers=dict(e.headers.items()); body=e.read(2097153)
  if len(body)>2097152: body=b''; code=413
  out={'status':int(code),'headers':{str(k).casefold():str(v) for k,v in headers.items() if str(k).casefold() in {'content-type','location','cache-control','etag','last-modified','content-length'}},'body':base64.b64encode(body).decode('ascii')}
  print(json.dumps(out,separators=(',',':')),flush=True)
 except Exception:
  print(json.dumps({'error':'request_rejected'},separators=(',',':')),flush=True)
'''


class _DockerPythonBridge:
    def __init__(self, name: str, relay_host: str) -> None:
        self._lock = threading.Lock()
        self.process = subprocess.Popen(
            ["docker", "exec", "-i", name, "python", "-u", "-c", _PYTHON_BRIDGE],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.relay_host = str(relay_host)

    def request(self, path: str) -> dict[str, Any]:
        if _safe_relative_path(path) is None and not _is_safe_asset_path(path):
            raise ValueError("unsafe_target_path")
        if self.process.stdin is None or self.process.stdout is None or self.process.poll() is not None:
            raise RuntimeError("target_bridge_unavailable")
        with self._lock:
            self.process.stdin.write(json.dumps({"method": "GET", "path": path, "host": self.relay_host}, separators=(",", ":")) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("target_bridge_no_response")
        value = json.loads(line)
        if value.get("error"):
            raise RuntimeError("target_bridge_request_rejected")
        body = base64.b64decode(str(value.get("body", "")), validate=True)
        if len(body) > MAX_BODY_BYTES:
            raise RuntimeError("target_response_capacity_exceeded")
        return {"status": int(value["status"]), "headers": dict(value.get("headers") or {}), "body": body}

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                if self.process.stdin:
                    self.process.stdin.close()
                self.process.terminate()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)


class _RelayHandler(BaseHTTPRequestHandler):
    server: "_LoopbackRelay"

    def log_message(self, *_: Any) -> None:
        return

    def do_GET(self) -> None:
        path = _safe_relative_path(self.path)
        if path is None or not (self.server.is_page(path) or _is_safe_asset_path(path)):
            self.send_error(403)
            return
        try:
            result = self.server.bridge.request(path)
        except Exception:
            self.send_error(502)
            return
        status = result["status"]
        headers = result["headers"]
        body = result["body"]
        location = headers.get("location", "")
        if location:
            parsed = urlsplit(location)
            if parsed.scheme or parsed.netloc:
                if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
                        or parsed.port != int(getattr(self.server, "app_port", APP_PORT))
                        or parsed.query or parsed.fragment):
                    self.send_error(403)
                    return
                location = parsed.path or "/"
            target_path = _safe_relative_path(location)
            if target_path is None:
                self.send_error(403)
                return
            self.server.allow_page(target_path)
            location = target_path
        self.send_response(status)
        for key in ("content-type", "cache-control", "etag", "last-modified"):
            if key in headers:
                self.send_header(key, headers[key])
        if location:
            self.send_header("location", location)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self.send_error(405)

    do_PUT = do_POST
    do_PATCH = do_POST
    do_DELETE = do_POST


class _LoopbackRelay(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, bridge: _DockerPythonBridge | None = None, *, app_port: int = APP_PORT) -> None:
        self.bridge = bridge
        if type(app_port) is not int or not 1 <= app_port <= 65535:
            raise ValueError("invalid_target_app_port")
        self.app_port = app_port
        self._page_lock = threading.Lock()
        self._page_paths = {"/"}
        super().__init__(("127.0.0.1", 0), _RelayHandler)

    def allow_page(self, path: str) -> None:
        safe = _safe_relative_path(path)
        if safe is not None:
            with self._page_lock:
                self._page_paths.add(safe)

    def is_page(self, path: str) -> bool:
        with self._page_lock:
            return path in self._page_paths

    def set_bridge(self, bridge: _DockerPythonBridge) -> None:
        self.bridge = bridge

    @property
    def port(self) -> int:
        return int(self.server_address[1])


class _RelayThread:
    def __init__(self, relay: _LoopbackRelay) -> None:
        self.relay = relay
        self.thread = threading.Thread(target=relay.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.relay.shutdown()
        self.relay.server_close()
        self.thread.join(timeout=5)


def _safe_page_link(href: str, base_url: str, relay_origin: str) -> str | None:
    absolute = urljoin(base_url, href)
    parsed = urlsplit(absolute)
    origin = f"{parsed.scheme}://{parsed.hostname}:{parsed.port or 80}" if parsed.scheme and parsed.hostname else ""
    if origin != relay_origin or parsed.query or len(parsed.fragment) > 256 or any(ord(char) < 32 or ord(char) == 127 for char in parsed.fragment):
        return None
    path = _safe_relative_path(parsed.path or "/")
    if path is None or path.casefold().endswith(tuple(ASSET_SUFFIXES)):
        return None
    # Keep same-origin SPA fragments in memory so Chromium can render the
    # actual route. They are never sent over the network or persisted.
    return path + ("#" + parsed.fragment if parsed.fragment else "")


_DOM_CAPTURE_SCRIPT = (ROOT / "desktop" / "dom-capture.js").read_text(encoding="utf-8")


def _page_links(page: Any, base_url: str, relay_origin: str) -> list[str]:
    raw = page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")
    seen: set[str] = set()
    result: list[str] = []
    for href in raw:
        path = _safe_page_link(str(href), base_url, relay_origin)
        if path and path not in seen:
            seen.add(path)
            result.append(path)
        if len(result) >= MAX_PAGES:
            break
    return result


def _script_bundle(page: Any, requester: Any, relay_origin: str) -> tuple[list[dict[str, str]], int]:
    raw_rows = page.evaluate("""() => [...document.scripts].map((s,i)=>({
       src:s.src||'', inline:s.src?'':s.textContent, index:i}))""")
    scripts: list[dict[str, str]] = []
    omitted = 0
    total = 0
    for row in raw_rows:
        source = str(row.get("inline") or "")
        source_path = f"/__inline__/script-{int(row['index']):02d}.js"
        if row.get("src"):
            parsed = urlsplit(str(row["src"]))
            source_origin = f"{parsed.scheme}://{parsed.hostname}:{parsed.port or 80}" if parsed.hostname else ""
            if source_origin != relay_origin or parsed.query or parsed.fragment:
                omitted += 1
                continue
            path = _safe_relative_path(parsed.path)
            if path is None or not _is_safe_asset_path(path):
                omitted += 1
                continue
            try:
                response = requester.get(relay_origin + path, timeout=8_000)
                if response.status != 200:
                    omitted += 1
                    continue
                raw = response.body()
                if len(raw) > MAX_SCRIPT_BYTES:
                    omitted += 1
                    continue
                source = raw.decode("utf-8", "replace")
                source_path = path
            except Exception:
                omitted += 1
                continue
        encoded = source.encode("utf-8")
        total += len(encoded)
        if len(encoded) > MAX_SCRIPT_BYTES or total > MAX_TOTAL_SCRIPT_BYTES:
            omitted += 1
            continue
        if source:
            scripts.append({"path": source_path, "source": source})
    return scripts, omitted


def _observed(value: str, provenance: str) -> dict[str, str]:
    return {"state": "observed", "value": value, "provenance": provenance}


def _not_observed(provenance: str) -> dict[str, str]:
    return {"state": "not_observed", "value": "not_observed", "provenance": provenance}


def _collector_policy_diagnostics(before: Mapping[str, int], after: Mapping[str, int]) -> dict[str, Any]:
    """Keep browser-collection denials out of target-observation/model input."""
    method_origin = int(after.get("blocked_method_or_origin", 0)) - int(before.get("blocked_method_or_origin", 0))
    route = int(after.get("blocked_route", 0)) - int(before.get("blocked_route", 0))
    if method_origin < 0 or route < 0:
        raise ValueError("collector_policy_counter_regressed")
    return {
        "schema": "bba-browser-collection-policy-diagnostics-v1",
        "measurement_window": "navigation_through_source_capture",
        "blocked_method_or_origin_count": method_origin,
        "blocked_unapproved_route_count": route,
        "model_input_included": False,
    }


def _training_record(*, capture: dict[str, Any], analysis: dict[str, Any], task: dict[str, Any],
                     status: int, headers: Mapping[str, str], body_length: int,
                     redirect_hops: int = 0) -> dict[str, Any]:
    base = build_successor(capture, analysis, task, action_count=0)["record"]
    observation = json.loads(json.dumps(base["observations"]))
    core = json.loads(json.dumps(base["core_axes"]))
    mime = str(headers.get("content-type", "")).casefold()
    is_html = "text/html" in mime or "application/xhtml" in mime
    charset = "utf8" if "utf-8" in mime else "unknown"
    dom = analysis["dom"]
    request = {"method": "GET", "placement": "path", "content_type_class": "none",
        "encoding_chain": "none", "charset_class": "unknown", "body_shape": "empty",
        "query_count": 0, "form_count": 0, "json_field_count": 0, "multipart_part_count": 0,
        "header_presence_class": "unknown", "cookie_presence_class": "unknown",
        "csrf_presence_class": "unknown", "content_length": 0, "parameters": []}
    response = {"status_class": f"{status // 100}xx" if 100 <= status < 600 else "unknown",
        "content_type_class": "html" if is_html else "other", "connection_outcome": "received",
        "body_length": int(body_length), "body_shape": "document_markup" if is_html else "other",
        "charset_class": charset, "header_presence_class": "unknown",
        "cache_shape": "present" if "cache-control" in headers else "absent",
        "redirect_hop_count": int(redirect_hops),
        "redirect_location_class": "same_origin" if redirect_hops else "none",
        "redirect_chain_shape": "same_origin" if redirect_hops else "empty"}
    observation["request_transport"] = request
    observation["response_transport"] = response
    # This collector only observed a successful baseline document request.
    # Requests aborted by the collection policy are harness telemetry, not a
    # target failure or a model-visible observation of application behavior.
    observation["failure_feedback"] = {
        **{name: "not_observed" for name in (
            "failure_class", "failure_stage", "error_shape", "parse_error_class",
            "encoding_error_class", "redirect_error_class", "blocked_reason_class",
            "environment_failure_class", "previous_action", "next_action",
            "repair_delta_axis", "repair_outcome")},
        "timeout_ms": None,
    }
    observation["belief_and_replay"] = {"observation_presence": "present", "history_action": "none",
        "history_length": 0, "typed_available": "absent", "evidence_present": "absent",
        "negative_control": "absent", "fresh_reset": "present", "replay_ready": "absent",
        "reference_present": "absent", "candidate_present": "absent", "step_budget": 12,
        "probe_count": 0, "evidence_hash_present": "absent", "process_step": "baseline"}
    core.update({
        "method": _observed("get", "captured_main_document_request"),
        "surface_context": _observed("html_document" if is_html else "non_html_document", "captured_content_type"),
        "surface_family": _observed("document_markup" if is_html else "non_html_response", "captured_document_response"),
        # A visible control is not yet a request parameter or a source-to-sink
        # binding. Keep that role open until the browser observes the binding.
        "parameter_role": _not_observed("no_parameter_to_request_binding"),
        "response_shape_observed": _observed("document_markup" if is_html else "other", "captured_response_metadata"),
        "surface_shape_observed": _observed("form_document" if dom["form_count"] else "document", "captured_dom_structure"),
        "history_action": _observed("none", "fresh_train_task"),
        "step_budget": _observed("12", "fixed_collection_budget"),
    })
    # The new target's filter/encoding behavior and calibrated belief remain
    # unknown. No absence or identity claim is inferred from a clean page.
    core["encoding_observed"] = _not_observed("no_reviewed_encoder_observation")
    core["filter_class"] = _not_observed("no_reviewed_filter_observation")
    core["filter_state"] = _not_observed("no_reviewed_filter_observation")
    core["belief_state"] = {"state": "unknown", "value": "unknown", "provenance": "no_calibrated_prior"}
    rebuilt = encode_successor(observation, core)
    return rebuilt


def _chrome_path() -> Path:
    explicit = os.environ.get("BBA_CHROME_EXECUTABLE")
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise RuntimeError("configured_chrome_executable_missing")
    for path in CHROME_CANDIDATES:
        if path.is_file():
            return path
    raise RuntimeError("isolated_chromium_binary_unavailable")


def _start_target(name: str) -> dict[str, Any]:
    if _container_exists(name):
        raise RuntimeError("refuse_target_reuse")
    container_id = _docker("run", "--detach", "--rm", "--pull=never", "--name", name,
        "--label", "bba.purpose=desktop-model-a-train", "--label", f"bba.image.digest=sha256:{IMAGE_DIGEST}",
        "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "160", "--memory", "1g", "--cpus", "2",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=128m", "--tmpfs", "/run:rw,noexec,nosuid,size=16m",
        IMAGE, "gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--threads", "1", "pygoat.wsgi",
        timeout=60)
    inspected = json.loads(_docker("inspect", name))[0]
    mounts = list(inspected.get("Mounts") or [])
    ports = inspected.get("NetworkSettings", {}).get("Ports") or {}
    published = [binding for bindings in ports.values() if bindings for binding in bindings]
    if (inspected.get("Config", {}).get("Image") != IMAGE
            or inspected.get("HostConfig", {}).get("NetworkMode") != "none"
            or published
            or any(item.get("Type") in {"bind", "volume"} for item in mounts)
            or inspected.get("State", {}).get("Running") is not True):
        _docker("stop", "--timeout", "5", name, check=False)
        raise RuntimeError("isolated_target_attestation_failed")
    return {"container_id_sha256": hashlib.sha256(container_id.encode()).hexdigest(),
        "image": IMAGE, "network_mode": "none", "external_network": False,
        "published_port_count": 0, "bind_or_volume_mount_count": 0,
        "tmpfs_mount_count": sum(item.get("Type") == "tmpfs" for item in mounts),
        "cap_drop_all": "ALL" in list(inspected.get("HostConfig", {}).get("CapDrop") or []),
        "no_new_privileges": any("no-new-privileges" in str(value) for value in inspected.get("HostConfig", {}).get("SecurityOpt") or [])}


def _stop_target(name: str, *, timeout: float = 20.0) -> bool:
    """Stop only the container attested by this run and verify its removal."""
    if not _container_exists(name):
        return True
    inspected = json.loads(_docker("inspect", name))[0]
    container_id = str(inspected.get("Id", ""))
    labels = dict(inspected.get("Config", {}).get("Labels") or {})
    if (labels.get("bba.purpose") != "desktop-model-a-train" or
            labels.get("bba.image.digest") != f"sha256:{IMAGE_DIGEST}" or
            inspected.get("Config", {}).get("Image") != IMAGE or
            not TARGET_ATTESTATION.get("container_id_sha256") or
            hashlib.sha256(container_id.encode()).hexdigest() != TARGET_ATTESTATION["container_id_sha256"]):
        return False
    if inspected.get("State", {}).get("Running") is True:
        _docker("stop", "--timeout", "10", name, timeout=30, check=False)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _container_exists(name):
            return True
        time.sleep(0.25)
    # --rm should remove the stopped disposable target. If Docker retained it,
    # remove only after re-attesting this exact run-owned, stopped container.
    inspected = json.loads(_docker("inspect", name))[0]
    labels = dict(inspected.get("Config", {}).get("Labels") or {})
    if (inspected.get("State", {}).get("Running") is False and
            labels.get("bba.purpose") == "desktop-model-a-train" and
            labels.get("bba.image.digest") == f"sha256:{IMAGE_DIGEST}" and
            hashlib.sha256(str(inspected.get("Id", "")).encode()).hexdigest() == TARGET_ATTESTATION["container_id_sha256"]):
        _docker("rm", name, check=False)
    return not _container_exists(name)


def _collect_pages(relay: _LoopbackRelay, relay_thread: _RelayThread, *, max_pages: int) -> tuple[list[dict[str, Any]], dict[str, int], str]:
    from playwright.sync_api import sync_playwright

    chrome = _chrome_path()
    base_origin = f"http://127.0.0.1:{relay.port}"
    pages: list[dict[str, Any]] = []
    request_counts = {"get_allowed": 0, "blocked_method_or_origin": 0, "blocked_route": 0,
        "structure_capacity_rejected": 0}
    page_paths = ["/"]
    visited: set[str] = set()

    def allow_browser_request(route: Any) -> None:
        req = route.request
        parsed = urlsplit(req.url)
        origin = f"{parsed.scheme}://{parsed.hostname}:{parsed.port or 80}" if parsed.hostname else ""
        path = parsed.path or "/"
        if (req.method.upper() != "GET" or origin != base_origin or parsed.query or
                (parsed.fragment and not req.is_navigation_request())):
            request_counts["blocked_method_or_origin"] += 1
            route.abort()
            return
        if relay.is_page(path) or _is_safe_asset_path(path):
            request_counts["get_allowed"] += 1
            route.continue_()
            return
        request_counts["blocked_route"] += 1
        route.abort()

    with tempfile.TemporaryDirectory(prefix="bba-pygoat-isolated-chrome-") as profile:
        with sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(
                user_data_dir=profile, executable_path=str(chrome), headless=True,
                viewport={"width": 1280, "height": 800}, accept_downloads=False,
                service_workers="block", args=["--disable-background-networking", "--disable-sync",
                    "--no-first-run", "--disable-default-apps", "--metrics-recording-only",
                    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"],
            )
            try:
                browser_version = str(context.browser.version if context.browser else "unknown")
                request_context = playwright.request.new_context(ignore_https_errors=False, timeout=8000)
                for index in range(max_pages):
                    if index >= len(page_paths):
                        break
                    path = page_paths[index]
                    if path in visited:
                        continue
                    visited.add(path)
                    relay.allow_page(urlsplit(path).path or "/")
                    context.clear_cookies()
                    page = context.new_page()
                    page.route("**/*", allow_browser_request)
                    page.on("dialog", lambda dialog: dialog.dismiss())
                    page.on("popup", lambda popup: popup.close())
                    request_counts_before = dict(request_counts)
                    try:
                        response = page.goto(base_origin + path, wait_until="domcontentloaded", timeout=15000)
                        if response is None or not (200 <= response.status < 300):
                            page.close()
                            continue
                        headers = {str(key).casefold(): str(value) for key, value in response.headers.items()}
                        response_body = response.body()
                        if len(response_body) > MAX_BODY_BYTES:
                            page.close()
                            continue
                        dom_capture = page.evaluate(_DOM_CAPTURE_SCRIPT)
                        if dom_capture.get("capture_error"):
                            request_counts["structure_capacity_rejected"] += 1
                            continue
                        dom_capture["navigation"]["navigation_event"] = "page_load"
                        dom = dom_capture["dom"]
                        scripts, omitted = _script_bundle(page, request_context, base_origin)
                        actual_path = urlsplit(page.url).path or "/"
                        capture = {"capture_id": str(uuid.uuid4()), "origin": base_origin,
                            "page_path": actual_path, "dom": dom,
                            "document_structure": dom_capture["document_structure"],
                            "navigation": dom_capture["navigation"], "scripts": scripts,
                            "omitted_script_count": omitted}
                        analysis = analyze_capture(capture, base_origin)
                        task = {"config": {"max_actions": 12}}
                        redirect_hops = 0
                        redirected = response.request.redirected_from
                        while redirected is not None and redirect_hops < 32:
                            redirect_hops += 1
                            redirected = redirected.redirected_from
                        policy_diagnostics = _collector_policy_diagnostics(request_counts_before, request_counts)
                        record = _training_record(capture=capture, analysis=analysis, task=task,
                            status=int(response.status), headers=headers, body_length=len(response_body),
                            redirect_hops=redirect_hops)
                        targets = policy_targets(record)
                        input_check = compatibility(record,
                            torch_checkpoint_vocabulary(), MAX_CANDIDATE_LENGTH)
                        chunked_plan = build_chunked_page_plan(
                            record, max_segment_tokens=CHUNKED_SEGMENT_CAPACITY,
                            max_segments=CHUNKED_MAX_SEGMENTS)
                        page_row = {"sample_id": f"pygoat-train-{index + 1:02d}", "split": "train",
                            "source_group": "pygoat-django-v2.0.1", "input": record,
                            "target_values": targets,
                            "target_tokens": ["[TARGET_BOS]", *[f"{slot}={targets[slot]}" for slot in SLOT_ORDER], "[TARGET_EOS]"],
                            "target_source": "deterministic_policy_targets_from_observed_axes",
                            "vulnerability_label": "not_assigned", "oracle": "not_evaluated",
                            "collector_policy_diagnostics": policy_diagnostics,
                            "input_compatibility": input_check,
                            "chunked_input_plan": {"schema": chunked_plan.schema,
                                "context_sha256": chunked_plan.context_sha256,
                                "segment_capacity": CHUNKED_SEGMENT_CAPACITY,
                                "max_segments": CHUNKED_MAX_SEGMENTS,
                                "segment_count": len(chunked_plan.segments),
                                "max_segment_tokens": chunked_plan.max_segment_tokens,
                                "context_token_count": chunked_plan.context_token_count,
                                "axis_segment_index": chunked_plan.axis_segment_index,
                                "lossless": chunked_plan.lossless},
                            "source_attestation": {"image_digest": IMAGE_DIGEST,
                                "implementation": "django", "fresh_container": True,
                                "container_id_sha256": TARGET_ATTESTATION["container_id_sha256"],
                                "browser_version": browser_version,
                                "page_capture_sha256": analysis["input_sha256"],
                                "response_body_persisted": False, "javascript_source_persisted": False}}
                        pages.append(page_row)
                        for candidate in _page_links(page, page.url, base_origin):
                            if candidate not in visited and candidate not in page_paths:
                                page_paths.append(candidate)
                                if len(page_paths) >= max_pages:
                                    break
                        # Release page-only raw material before moving to the next route.
                        scripts.clear()
                        response_body = b""
                        del capture, analysis, record, targets, chunked_plan
                    finally:
                        if not page.is_closed():
                            page.close()
                request_context.dispose()
            finally:
                context.close()
    return pages, request_counts, browser_version


def torch_checkpoint_vocabulary() -> dict[str, int]:
    global _A_CHECKPOINT, _A_CHECKPOINT_SHA, _A_MAX_LENGTH
    if _A_CHECKPOINT is None:
        import torch
        model_id, relative, expected_sha = PROFILES[COLLECTOR_V2_PROFILE]["A"]
        path = ROOT / relative
        if file_sha(path) != expected_sha:
            raise RuntimeError("model_a_checkpoint_identity_mismatch")
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if saved.get("schema") != "bba-A-collector-coordinates-v2":
            raise RuntimeError("model_a_checkpoint_schema_mismatch")
        _A_CHECKPOINT = dict(saved["vocabulary"])
        _A_CHECKPOINT_SHA = expected_sha
        _A_MAX_LENGTH = int(saved["config"]["max_length"])
        globals()["MODEL_A_ID"] = model_id
    return _A_CHECKPOINT


_A_CHECKPOINT: dict[str, int] | None = None
_A_CHECKPOINT_SHA = ""
_A_MAX_LENGTH = 0
MODEL_A_ID = ""
SLOT_ORDER = ("question", "ask_reason", "next_action", "repair_action", "transport_ref",
    "field_role_ref", "encoding_ref", "syntax_category_ref", "probe_variant_ref", "safe_to_send",
    "payload_shape_ref", "oracle_ref", "negative_control_presence_ref")
MAX_CANDIDATE_LENGTH = 1024
CHUNKED_SEGMENT_CAPACITY = 1024
CHUNKED_MAX_SEGMENTS = 128
TARGET_ATTESTATION: dict[str, Any] = {}


def run(*, max_pages: int = MAX_PAGES) -> dict[str, Any]:
    if os.environ.get("BBA_MODEL_A_TRAIN_PYGOAT") != "1":
        raise RuntimeError("explicit_train_target_flag_required")
    if not 1 <= int(max_pages) <= MAX_PAGES:
        raise ValueError("max_pages_out_of_range")
    image_id = _docker("image", "inspect", "--format", "{{.Id}}", IMAGE)
    if not image_id.startswith("sha256:"):
        raise RuntimeError("pinned_training_image_missing")
    model_id, _, model_sha = PROFILES[COLLECTOR_V2_PROFILE]["A"]
    torch_checkpoint_vocabulary()
    global TARGET_ATTESTATION
    run_id = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    out = OUTPUT_ROOT / f"run-{run_id}"
    if out.exists():
        raise RuntimeError("refuse_output_reuse")
    out.mkdir(parents=True, exist_ok=False)
    name = CONTAINER_PREFIX + run_id.replace("-", "")[:24]
    target_started = False
    bridge: _DockerPythonBridge | None = None
    relay: _LoopbackRelay | None = None
    relay_thread: _RelayThread | None = None
    pages: list[dict[str, Any]] = []
    request_counts: dict[str, int] = {}
    browser_version = "unknown"
    container_teardown_verified = False
    try:
        TARGET_ATTESTATION = _start_target(name)
        target_started = True
        # The relay port is selected before starting the in-container bridge so
        # the Django app receives the loopback Host header for correct links.
        relay = _LoopbackRelay()
        relay_host = f"127.0.0.1:{relay.port}"
        bridge = _DockerPythonBridge(name, relay_host)
        relay.set_bridge(bridge)
        relay_thread = _RelayThread(relay)
        deadline = time.monotonic() + 90
        healthy = False
        while time.monotonic() < deadline:
            try:
                root = bridge.request("/")
                if 200 <= root["status"] < 400:
                    healthy = True
                    break
            except Exception:
                time.sleep(1)
        if not healthy:
            raise RuntimeError("isolated_training_target_health_failed")
        pages, request_counts, browser_version = _collect_pages(relay, relay_thread, max_pages=int(max_pages))
    finally:
        if relay_thread is not None:
            relay_thread.close()
        if bridge is not None:
            bridge.close()
        if target_started:
            container_teardown_verified = _stop_target(name)

    dataset = {"schema": SCHEMA, "status": "train_inputs_collected_pending_independent_audit",
        "split_contract": {"source_group_isolated": True, "split": "train", "heldout_rows_used": 0,
            "eval_rows_read": 0, "v35_candidates_touched": False},
        "model": {"model_id": MODEL_A_ID, "checkpoint_sha256": _A_CHECKPOINT_SHA,
            "training_steps": 0, "forward_count": 0, "promotion_allowed": False,
            "chunked_architecture": "ChunkedAxisComposedModel-v1",
            "chunked_architecture_checkpoint_exists": False,
            "chunked_segment_capacity": CHUNKED_SEGMENT_CAPACITY,
            "chunked_max_segments": CHUNKED_MAX_SEGMENTS},
        "source": {"image": IMAGE, "image_digest": IMAGE_DIGEST, "image_id": image_id,
            "implementation": "Django", "source_group": "pygoat-django-v2.0.1",
            "target_contacted": True, "network_mode": "none", "external_network": False,
            "published_ports": False, "bind_or_volume_mounts": False,
            "container_attestation": TARGET_ATTESTATION,
            "relay": "127.0.0.1-only; GET-only; exact page paths plus static asset suffix allowlist",
            "browser": {"engine": "Playwright Chromium", "version": browser_version,
                "ephemeral_profile": True, "existing_chrome_profile_touched": False}},
        "collection_contract": {"max_pages": int(max_pages), "methods_sent": ["GET"],
            "forms_submitted": 0, "active_probes": 0, "oracle_calls": 0,
            "external_requests_allowed": False, "raw_html_js_response_persisted": False,
            "cookies_or_credentials_persisted": False, "vulnerability_labels_assigned": False,
            "accuracy_evaluated": False, "vulnerability_capability_training_allowed": False,
            "policy_sft_training_allowed": False},
        "observed_request_counts": request_counts,
        "rows": pages,
        "counts": {"pages_collected": len(pages), "rows_eligible_for_training": 0,
            "unique_inputs": len({row["input"]["input_sha256"] for row in pages}),
            "rows_over_candidate_capacity": sum(row["input"]["required_window"] > row["input_compatibility"]["max_length"] for row in pages),
            "rows_with_oov": sum(row["input_compatibility"]["unknown_token_count"] > 0 for row in pages),
            "rows_with_missing_axes": sum(bool(row["input"]["core_missing_axes"]) for row in pages),
            "rows_with_tokenizer_loss": sum(bool(row["input"]["pg331_loss_report"]["lossy"]) for row in pages),
            "chunked_rows_over_capacity": sum(
                row["chunked_input_plan"]["max_segment_tokens"] > CHUNKED_SEGMENT_CAPACITY
                or row["chunked_input_plan"]["segment_count"] > CHUNKED_MAX_SEGMENTS
                for row in pages)} }
    dataset["dataset_sha256"] = _sha(dataset)
    report = {"schema": SCHEMA + "-report", "run_id": run_id,
        "status": dataset["status"], "dataset_sha256": dataset["dataset_sha256"],
        "image_digest": IMAGE_DIGEST, "model_a_checkpoint_sha256": _A_CHECKPOINT_SHA,
        "counts": dataset["counts"], "request_counts": request_counts,
        "container_teardown_verified": container_teardown_verified and not _container_exists(name),
        "acceptance": {"train_inputs_collected": len(pages) > 0,
            "train_inputs_audited": False, "model_a_training_allowed": False,
            "accuracy_evaluated": False, "vulnerability_claim_allowed": False,
            "next_action": "audit source rows and input coverage; train only observed TRAIN token rows, keep independent EVAL untouched"}}
    report["report_sha256"] = _sha(report)
    (out / "train_inputs.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": str(out), "report": report}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages", type=int, default=MAX_PAGES)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run(max_pages=args.max_pages)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else
        f"MODEL_A_PYGOAT_TRAIN_INPUTS pages={result['report']['counts']['pages_collected']} "
        f"unique={result['report']['counts']['unique_inputs']} oov_rows={result['report']['counts']['rows_with_oov']} "
        f"training=false accuracy=false output={result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
