"""Narrow loopback bridge for the authorized disposable NodeGoat TRAIN lane.

Unlike the baseline collector's GET-only bridge, this adapter admits exactly
one form POST per fresh target after a synthetic account is established. It
never stores request values or response bodies in its evidence records.
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit
from typing import Any

from scripts import collect_desktop_model_a_train_pygoat_v1 as common


PAGE_PATHS = frozenset({"/", "/login", "/signup", "/dashboard", "/memos", "/profile"})
POST_PATHS = frozenset({"/signup", "/login", "/memos", "/profile"})
MAX_REQUEST_BYTES = 4096
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_COOKIE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_FONT_ASSET_PATH = re.compile(r"^/vendor/theme/font-awesome/fonts/fontawesome-webfont\.(?:woff|ttf)$")
_FONT_VERSION_QUERY = re.compile(r"^v=\d+(?:\.\d+){1,3}$")
_BROWSER_POLICY_HEADERS = {
    "content-security-policy": "Content-Security-Policy",
    "content-security-policy-report-only": "Content-Security-Policy-Report-Only",
    "x-content-type-options": "X-Content-Type-Options",
    "x-frame-options": "X-Frame-Options",
    "referrer-policy": "Referrer-Policy",
    "permissions-policy": "Permissions-Policy",
    "cross-origin-opener-policy": "Cross-Origin-Opener-Policy",
    "cross-origin-embedder-policy": "Cross-Origin-Embedder-Policy",
    "cross-origin-resource-policy": "Cross-Origin-Resource-Policy",
}


def safe_page_path(path: str, *, allow_asset: bool = True) -> str | None:
    if not isinstance(path, str) or not path or len(path) > 2048:
        return None
    parsed = urlsplit(path)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or parsed.path != path:
        return None
    if path in PAGE_PATHS:
        return path
    if allow_asset and path.startswith("/") and common._is_safe_asset_path(path):
        return path
    return None


def safe_target_get_path(value: str) -> str | None:
    """Allow ordinary pages/assets and one cache-version query on fixed fonts."""
    if not isinstance(value, str) or not value or len(value) > 2048:
        return None
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or parsed.fragment or parsed.path + ("?" + parsed.query if parsed.query else "") != value:
        return None
    if safe_page_path(parsed.path) is None:
        return None
    if parsed.query and not (_FONT_ASSET_PATH.fullmatch(parsed.path) and _FONT_VERSION_QUERY.fullmatch(parsed.query)):
        return None
    return value


def _parse_form(path: str, content_type: str, body: bytes) -> dict[str, str] | None:
    if len(body) > MAX_REQUEST_BYTES or not isinstance(content_type, str):
        return None
    if content_type.split(";", 1)[0].strip().casefold() != "application/x-www-form-urlencoded":
        return None
    try:
        pairs = parse_qsl(body.decode("utf-8", "strict"), keep_blank_values=True,
            strict_parsing=True, max_num_fields=10 if path == "/profile" else 8,
            encoding="utf-8", errors="strict")
    except (UnicodeDecodeError, ValueError):
        return None
    fields: dict[str, str] = {}
    for key, value in pairs:
        if key in fields or len(key) > 64 or len(value) > 2048:
            return None
        fields[key] = value
    if path == "/signup":
        allowed = {"userName", "firstName", "lastName", "password", "verify", "email", "_csrf"}
        required = {"userName", "firstName", "lastName", "password", "verify", "email"}
        if set(fields) - allowed or not required.issubset(fields):
            return None
    elif path == "/login":
        allowed = {"userName", "password", "_csrf"}
        if set(fields) - allowed or not {"userName", "password"}.issubset(fields):
            return None
    elif path == "/memos":
        if set(fields) - {"memo", "_csrf"} or "memo" not in fields:
            return None
    elif path == "/profile":
        allowed = {"firstName", "lastName", "ssn", "dob", "address", "bankAcc",
            "bankRouting", "website", "_csrf", "submit"}
        required = {"firstName", "lastName", "ssn", "dob", "address", "bankAcc",
            "bankRouting", "website", "_csrf"}
        if set(fields) - allowed or not required.issubset(fields):
            return None
    else:
        return None
    return fields


def _response_content_type_class(value: Any) -> str:
    media_type = str(value or "").split(";", 1)[0].strip().casefold()
    if media_type in {"text/html", "application/xhtml+xml"}:
        return "html"
    if media_type == "application/json" or media_type.endswith("+json"):
        return "json"
    if media_type.startswith("text/"):
        return "text"
    return "other" if media_type else "unknown"


def _response_charset_class(value: Any) -> str:
    media_type = str(value or "").casefold()
    match = re.search(r"\bcharset\s*=\s*['\"]?([a-z0-9._-]+)", media_type)
    charset = match.group(1).strip("'\"") if match else ""
    if charset in {"utf-8", "utf8"}:
        return "utf8"
    if charset in {"iso-8859-1", "latin1", "windows-1252"}:
        return "legacy"
    return "unknown"


def _csp_script_policy_class(value: Any) -> str:
    """Keep browser CSP semantics without persisting directive text or origins."""
    text = str(value or "")
    if not text:
        return "absent"
    directives = [part.strip().casefold() for part in text.split(";") if part.strip()]
    script = next((part for part in directives if part.startswith("script-src ")), "")
    if not script:
        return "default_src_only" if any(part.startswith("default-src ") for part in directives) else "no_script_directive"
    return "unsafe_inline_present" if "'unsafe-inline'" in script else "script_src_restricted"


def _profile_parameter_projection(fields: dict[str, str]) -> list[dict[str, Any]]:
    """Expose ordered form shape and control roles, never names or values."""
    result = []
    for order, (name, _value) in enumerate(fields.items(), 1):
        role = "anti_csrf" if name == "_csrf" else "submit_control" if name == "submit" else "named_field"
        value_type = "token" if role == "anti_csrf" else "control" if role == "submit_control" else "text"
        result.append({"order": order, "role": role, "name_shape": "alpha" if name.isalpha() else "mixed",
            "value_type": value_type, "presence": "present"})
    return result


NODE_BRIDGE = r'''var http=require('http'),readline=require('readline');
var rl=readline.createInterface({input:process.stdin,crlfDelay:Infinity});
function okPath(p,m){if(typeof p!=='string'||p.length>2048||p.charAt(0)!=='/'||p.indexOf('//')===0||/[\x00-\x1f\x7f]/.test(p))return false;if(m==='POST')return !/[?#]/.test(p)&&(p==='/signup'||p==='/login'||p==='/memos'||p==='/profile');var q=p.indexOf('?'),path=q<0?p:p.slice(0,q),query=q<0?'':p.slice(q+1);if(path.indexOf('#')>=0)return false;if(query&&(!/^\/vendor\/theme\/font-awesome\/fonts\/fontawesome-webfont\.(woff|ttf)$/.test(path)||!/^v=\d+(?:\.\d+){1,3}$/.test(query)))return false;return path==='/'||path==='/login'||path==='/signup'||path==='/dashboard'||path==='/memos'||path==='/profile'||(/^\/[A-Za-z0-9_./-]+\.(css|js|png|jpg|jpeg|gif|svg|ico|woff|woff2|ttf|map)$/.test(path)&&path.indexOf('/../')<0);}
rl.on('line',function(line){try{var x=JSON.parse(line);if(!x||Object.keys(x).sort().join(',')!=='body_b64,headers,host,method,path'||(x.method!=='GET'&&x.method!=='POST')||!okPath(x.path,x.method)||typeof x.host!=='string'||!/^127\.0\.0\.1:[0-9]{1,5}$/.test(x.host)||!x.headers||typeof x.headers!=='object')throw Error();var b=Buffer.from(x.body_b64||'','base64');if(b.length>4096)throw Error();var hs={'Host':x.host,'User-Agent':'BBA-disposable-TRAIN/1','Accept':typeof x.headers.accept==='string'?x.headers.accept:'text/html,application/xhtml+xml,application/javascript,text/css,*/*'};if(x.headers.cookie)hs.Cookie=x.headers.cookie;if(x.method==='POST'){if(typeof x.headers.content_type!=='string'||x.headers.content_type.toLowerCase().indexOf('application/x-www-form-urlencoded')!==0)throw Error();hs['Content-Type']=x.headers.content_type;hs['Content-Length']=String(b.length);}var req=http.request({hostname:'127.0.0.1',port:4000,path:x.path,method:x.method,headers:hs},function(res){var keep={'content-type':1,'location':1,'cache-control':1,'set-cookie':1,'content-security-policy':1,'content-security-policy-report-only':1,'x-content-type-options':1,'x-frame-options':1,'referrer-policy':1,'permissions-policy':1,'cross-origin-opener-policy':1,'cross-origin-embedder-policy':1,'cross-origin-resource-policy':1};var h={};Object.keys(res.headers).forEach(function(k){if(keep[k.toLowerCase()])h[k.toLowerCase()]=res.headers[k];});var chunks=[],size=0,large=false;res.on('data',function(c){size+=c.length;if(size>2097152){large=true;chunks=[];}else if(!large)chunks.push(c);});res.on('end',function(){var out=large?Buffer.alloc(0):Buffer.concat(chunks);process.stdout.write(JSON.stringify({status:large?413:res.statusCode,headers:h,body:out.toString('base64')})+'\n');});});req.setTimeout(8000,function(){req.destroy();});req.on('error',function(e){var c=e&&typeof e.code==='string'&&/^(ECONNREFUSED|ETIMEDOUT|EHOSTUNREACH|ECONNRESET|EPIPE)$/.test(e.code)?e.code:'UNKNOWN';process.stdout.write(JSON.stringify({error:'request_failed',error_class:c})+'\n');});if(x.method==='POST')req.write(b);req.end();}catch(e){process.stdout.write(JSON.stringify({error:'request_rejected'})+'\n');}});
'''


class NodeGoatTrainBridge:
    """Small JSON-line adapter into one fixed network-none NodeGoat target."""

    def __init__(self, container: str, relay_host: str) -> None:
        if not container.startswith("bba-nodegoat-typed-train-"):
            raise ValueError("nodegoat_typed_container_identity_invalid")
        parts = relay_host.rsplit(":", 1) if isinstance(relay_host, str) else []
        if len(parts) != 2 or parts[0] != "127.0.0.1" or not parts[1].isdigit() or not 1 <= int(parts[1]) <= 65535:
            raise ValueError("nodegoat_typed_relay_host_invalid")
        self.relay_host = relay_host
        self._lock = threading.Lock()
        self.process = subprocess.Popen(
            ["docker", "exec", "-i", container, "node", "-e", NODE_BRIDGE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )

    def request(self, method: str, path: str, *, headers: dict[str, str] | None = None,
                body: bytes = b"") -> dict[str, Any]:
        method = str(method).upper()
        if method not in {"GET", "POST"} or (method == "POST" and path not in POST_PATHS):
            raise ValueError("target_request_not_allowlisted")
        if (safe_target_get_path(path) is None if method == "GET"
                else safe_page_path(path) is None and not (method == "POST" and path in POST_PATHS)):
            raise ValueError("target_path_not_allowlisted")
        if len(body) > MAX_REQUEST_BYTES:
            raise ValueError("target_request_capacity_exceeded")
        headers = dict(headers or {})
        safe_headers: dict[str, str] = {}
        for key, value in headers.items():
            name = str(key).casefold()
            if name not in {"accept", "content_type", "cookie"} or not isinstance(value, str) or len(value) > 4096:
                raise ValueError("target_header_not_allowlisted")
            safe_headers[name] = value
        if method == "POST":
            if _parse_form(path, safe_headers.get("content_type", ""), body) is None:
                raise ValueError("target_form_contract_rejected")
        if self.process.poll() is not None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("nodegoat_typed_bridge_unavailable")
        message = {"method": method, "path": path, "host": self.relay_host,
            "headers": safe_headers, "body_b64": base64.b64encode(body).decode("ascii")}
        with self._lock:
            self.process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("nodegoat_typed_bridge_no_response")
        value = json.loads(line)
        if value.get("error"):
            error_class = value.get("error_class")
            if error_class in {"ECONNREFUSED", "ETIMEDOUT", "EHOSTUNREACH", "ECONNRESET", "EPIPE"}:
                raise RuntimeError("nodegoat_typed_bridge_request_failed:" + error_class)
            raise RuntimeError("nodegoat_typed_bridge_request_failed")
        response_body = base64.b64decode(str(value.get("body", "")), validate=True)
        if len(response_body) > MAX_RESPONSE_BYTES:
            raise RuntimeError("nodegoat_typed_response_capacity_exceeded")
        return {"status": int(value["status"]), "headers": dict(value.get("headers") or {}),
            "body": response_body}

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


class NodeGoatTrainRelay(ThreadingHTTPServer):
    """Loopback HTTP server enforcing the exact browser-side TRAIN contract."""
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, *, expected_memo: str | None = None,
            expected_profile: dict[str, str] | None = None) -> None:
        if (expected_memo is None) == (expected_profile is None):
            raise ValueError("exactly_one_typed_post_expectation_required")
        if expected_profile is not None and (set(expected_profile) != {"firstName", "bankRouting"}
                or any(not isinstance(value, str) or len(value) > 1024
                    for value in expected_profile.values())):
            raise ValueError("profile_expectation_contract_invalid")
        self.bridge: NodeGoatTrainBridge | None = None
        self.expected_memo = expected_memo
        self.expected_profile = dict(expected_profile) if expected_profile is not None else None
        self.request_counts = {"GET": 0, "POST_signup": 0, "POST_login": 0, "POST_memos": 0,
            "POST_profile": 0,
            "blocked_route": 0, "external_request_blocked": 0, "policy_rejected": 0}
        self.allowed_cookies: set[str] = set()
        self.memo_post_receipt: dict[str, Any] | None = None
        self.profile_post_receipt: dict[str, Any] | None = None
        self.last_bridge_failure_class: str | None = None
        super().__init__(("127.0.0.1", 0), _NodeGoatTrainHandler)

    @property
    def port(self) -> int:
        return int(self.server_address[1])


class _NodeGoatTrainHandler(BaseHTTPRequestHandler):
    server: NodeGoatTrainRelay

    def log_message(self, *_: Any) -> None:
        return

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._send_error(405)

    do_PATCH = do_DELETE = do_OPTIONS = do_TRACE = do_PUT

    def _send_error(self, code: int) -> None:
        self.server.request_counts["policy_rejected"] += 1
        self.send_error(code)

    def _dispatch(self, method: str) -> None:
        if self.server.bridge is None:
            self._send_error(502)
            return
        raw_path = self.path
        path = safe_target_get_path(raw_path)
        if method == "POST":
            parsed = urlsplit(raw_path)
            path = parsed.path if not parsed.query and not parsed.fragment and parsed.path == raw_path else None
            if path not in POST_PATHS:
                self.server.request_counts["blocked_route"] += 1
                self._send_error(403)
                return
            raw_length = self.headers.get("Content-Length", "")
            if not raw_length.isdigit() or int(raw_length) > MAX_REQUEST_BYTES or self.headers.get("Transfer-Encoding"):
                self._send_error(413)
                return
            body = self.rfile.read(int(raw_length))
            content_type = self.headers.get("Content-Type", "")
            fields = _parse_form(path, content_type, body)
            if fields is None:
                self._send_error(400)
                return
            if path == "/memos":
                if self.server.request_counts["POST_memos"] != 0 or fields.get("memo") != self.server.expected_memo:
                    self._send_error(403)
                    return
            elif path == "/profile":
                expected = self.server.expected_profile
                if (expected is None or self.server.request_counts["POST_profile"] != 0
                        or fields.get("firstName") != expected["firstName"]
                        or fields.get("bankRouting") != expected["bankRouting"]):
                    self._send_error(403)
                    return
            elif path == "/signup" and self.server.request_counts["POST_signup"] != 0:
                self._send_error(403)
                return
            elif path == "/login" and self.server.request_counts["POST_login"] != 0:
                self._send_error(403)
                return
        else:
            if path is None:
                self.server.request_counts["blocked_route"] += 1
                self._send_error(403)
                return
            body = b""
            fields = None
            content_type = ""

        cookie = self.headers.get("Cookie", "")
        if cookie:
            for part in cookie.split(";"):
                name, sep, _value = part.strip().partition("=")
                if not sep or name not in self.server.allowed_cookies:
                    self._send_error(403)
                    return
        headers = {"accept": self.headers.get("Accept", "text/html,*/*")}
        if content_type:
            headers["content_type"] = content_type
        if cookie:
            headers["cookie"] = cookie
        try:
            response = self.server.bridge.request(method, str(path), headers=headers, body=body)
        except Exception as exc:
            value = str(exc)
            self.server.last_bridge_failure_class = (
                value if re.fullmatch(r"[A-Za-z0-9_:-]{1,120}", value)
                else type(exc).__name__.casefold())
            self._send_error(502)
            return

        location = response["headers"].get("location", "")
        if location:
            parsed = urlsplit(location)
            if parsed.scheme or parsed.netloc:
                if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.port != 4000:
                    self._send_error(403)
                    return
            destination = parsed.path or "/"
            if parsed.query or parsed.fragment or safe_page_path(destination) is None:
                self._send_error(403)
                return
            location = destination

        response_headers = response["headers"]
        if method == "GET":
            self.server.request_counts["GET"] += 1
        else:
            self.server.request_counts["POST_" + str(path).lstrip("/")] += 1
            if path == "/memos":
                response_content_type = str(response_headers.get("content-type", "")).casefold()
                request_header_names = {str(name).casefold() for name in self.headers.keys()}
                response_header_names = {str(name).casefold() for name in response_headers}
                response_status = int(response["status"])
                has_redirect = 300 <= response_status < 400 and bool(location)
                self.server.memo_post_receipt = {"method": "POST", "route_class": "same_origin_form_action",
                    "content_type_class": "form_urlencoded", "field_count": len(fields or {}),
                    "request_body_length": len(body), "status": response["status"],
                    "body_length": len(response["body"]), "body_persisted": False,
                    "csrf_field_present": "_csrf" in (fields or {}),
                    "request_cookie_presence_class": "present" if "cookie" in request_header_names else "absent",
                    "request_header_presence_class": "observed_subset",
                    "response_content_type_class": _response_content_type_class(response_content_type),
                    "response_charset_class": _response_charset_class(response_content_type),
                    "response_header_presence_class": "observed_subset" if response_header_names else "unknown",
                    "response_cache_shape": "present" if "cache-control" in response_header_names else "absent",
                    "redirect_hop_count": 1 if has_redirect else 0,
                    "redirect_location_class": "same_origin" if has_redirect else "none",
                    "redirect_chain_shape": "same_origin" if has_redirect else "empty"}
            elif path == "/profile":
                response_content_type = str(response_headers.get("content-type", "")).casefold()
                request_header_names = {str(name).casefold() for name in self.headers.keys()}
                response_header_names = {str(name).casefold() for name in response_headers}
                response_status = int(response["status"])
                has_redirect = 300 <= response_status < 400 and bool(location)
                csp_value = response_headers.get("content-security-policy", "")
                self.server.profile_post_receipt = {"method": "POST", "route_class": "same_origin_profile_form",
                    "content_type_class": "form_urlencoded", "field_count": len(fields or {}),
                    "parameter_projection": _profile_parameter_projection(fields or {}),
                    "request_body_length": len(body), "status": response["status"],
                    "body_length": len(response["body"]), "body_persisted": False,
                    "csrf_field_present": "_csrf" in (fields or {}),
                    "request_cookie_presence_class": "present" if "cookie" in request_header_names else "absent",
                    "request_header_presence_class": "observed_subset",
                    "response_content_type_class": _response_content_type_class(response_content_type),
                    "response_charset_class": _response_charset_class(response_content_type),
                    "response_csp_present": bool(csp_value),
                    "csp_script_policy_class": _csp_script_policy_class(csp_value),
                    "response_header_presence_class": "observed_subset" if response_header_names else "unknown",
                    "response_cache_shape": "present" if "cache-control" in response_header_names else "absent",
                    "redirect_hop_count": 1 if has_redirect else 0,
                    "redirect_location_class": "same_origin" if has_redirect else "none",
                    "redirect_chain_shape": "same_origin" if has_redirect else "empty"}

        cookies = response_headers.get("set-cookie", [])
        if isinstance(cookies, str):
            cookies = [cookies]
        for set_cookie in cookies:
            name, sep, _rest = str(set_cookie).partition(";")
            name = name.partition("=")[0].strip()
            if sep and _COOKIE_NAME.fullmatch(name):
                self.server.allowed_cookies.add(name)

        self.send_response(response["status"])
        if response_headers.get("content-type"):
            self.send_header("Content-Type", response_headers["content-type"])
        if location:
            self.send_header("Location", location)
        for name, header in _BROWSER_POLICY_HEADERS.items():
            value = response_headers.get(name)
            if isinstance(value, str) and len(value) <= 8192 and "\r" not in value and "\n" not in value:
                self.send_header(header, value)
        for set_cookie in cookies:
            self.send_header("Set-Cookie", str(set_cookie))
        self.send_header("Content-Length", str(len(response["body"])))
        self.end_headers()
        if method != "HEAD" and response["body"]:
            self.wfile.write(response["body"])
