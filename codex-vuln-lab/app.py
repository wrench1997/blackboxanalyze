from __future__ import annotations

import html
import json
import re
import threading
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


STATE = {
    "csrf_changes": 0,
    "stored_messages": [],
    "dom_marker": "",
    "replay_counts": {},
    "order_events": 0,
    "workflow_events": 0,
    "reset_id": 0,
}
STATE_LOCK = threading.RLock()


def reset_state() -> int:
    with STATE_LOCK:
        STATE["csrf_changes"] = 0
        STATE["stored_messages"] = []
        STATE["dom_marker"] = ""
        STATE["replay_counts"] = {}
        STATE["order_events"] = 0
        STATE["workflow_events"] = 0
        STATE["reset_id"] += 1
        return int(STATE["reset_id"])


def json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")


class LabHandler(BaseHTTPRequestHandler):
    server_version = "CodexVulnLab/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        # Keep the disposable target quiet; the probe records only typed
        # aggregate results, never raw requests or response bodies.
        return

    def send_body(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        path = parsed.path
        if path == "/health":
            self.send_body(200, json_bytes({"status": "ok", "lab": "codex-vuln-lab-v2"}))
            return
        if path == "/reset":
            reset_id = reset_state()
            self.send_body(200, json_bytes({"marker": "LAB_RESET", "clean": True, "reset_id": reset_id}))
            return
        if path == "/":
            body = b"""
            <html><body>
              <a href='/vuln/xss?q=base'>reflected xss</a>
              <a href='/vuln/dom?source=base'>dom xss</a>
              <a href='/vuln/sql?id=1'>sql</a>
              <a href='/vuln/ssrf?url=http%3A%2F%2Fexample.invalid'>ssrf</a>
              <a href='/vuln/traversal?file=synthetic'>traversal</a>
              <a href='/vuln/redirect?next=/safe'>redirect</a>
              <a href='/vuln/authz/item?object_id=1'>authorization</a>
              <a href='/vuln/stored-xss/view'>stored xss sink</a>
              <form method='post' action='/vuln/stored-xss'><input name='message' value='base'><button>store</button></form>
              <form method='post' action='/vuln/xxe'><textarea name='xml'>&lt;lab /&gt;</textarea></form>
              <form method='post' action='/vuln/csrf'><input name='amount' value='1'></form>
              <form method='post' action='/vuln/order'><input name='quantity' value='1'><input name='price' value='10'><input name='action' value='checkout'></form>
              <form method='post' action='/vuln/workflow'><input name='action' value='submit'><input name='state' value='draft'></form>
              <form method='post' action='/vuln/replay'><input name='operation' value='claim'><input name='idempotency_key' value='lab-key'></form>
            </body></html>
            """
            self.send_body(200, body, "text/html")
            return
        if path == "/internal/metadata":
            self.send_body(200, json_bytes({"marker": "INTERNAL_ONLY", "external": False}))
            return
        if path in {"/vuln/dom", "/clean/dom"}:
            value = query.get("source", [""])[0]
            if path == "/vuln/dom":
                with STATE_LOCK:
                    STATE["dom_marker"] = value
                body = f"<html><body><div id='sink' data-source='{value}'></div><script>document.body.dataset.siftDom = new URLSearchParams(location.search).get('source')</script></body></html>"
            else:
                # The clean control must not echo the canary into the DOM at all;
                # escaping alone would still look like a reflected marker to a
                # projection-only oracle.
                body = "<html><body><div id='sink' data-source='clean-control'></div></body></html>"
            self.send_body(200, body.encode(), "text/html")
            return
        if path == "/__evaluator/dom":
            marker = query.get("marker", [""])[0]
            with STATE_LOCK:
                observed = bool(marker and marker in str(STATE.get("dom_marker", "")))
            # This endpoint is a server-side marker correlation check. It does
            # not run Chromium and must never be described as JavaScript
            # execution evidence.
            self.send_body(200, json_bytes({
                "marker": "DOM_MARKER_PROPAGATED" if observed else "DOM_MARKER_NOT_PROPAGATED",
                "marker_observed": observed,
                "script_executed": False,
            }))
            return
        if path == "/vuln/xss":
            value = query.get("q", [""])[0]
            self.send_body(200, f"<html><body><div>{value}</div></body></html>".encode(), "text/html")
            return
        if path == "/clean/xss":
            value = query.get("q", [""])[0]
            self.send_body(200, f"<html><body><div>{html.escape(value)}</div></body></html>".encode(), "text/html")
            return
        if path in {"/vuln/sql", "/clean/sql"}:
            value = query.get("id", [""])[0]
            injected = path == "/vuln/sql" and bool(re.search(r"\bor\b|['\"]", value, re.I))
            self.send_body(200, json_bytes({"rows": 2 if injected else 1, "shape": "differential" if injected else "baseline"}))
            return
        if path in {"/vuln/traversal", "/clean/traversal"}:
            value = query.get("file", [""])[0]
            hit = path == "/vuln/traversal" and ".." in value
            self.send_body(200, json_bytes({"marker": "TRAVERSAL_DIFFERENTIAL" if hit else "SAFE_FILE", "state_change": False}))
            return
        if path in {"/vuln/redirect", "/clean/redirect"}:
            target = query.get("next", [""])[0]
            if path == "/vuln/redirect" and target.startswith("http://127.0.0.1:") and "/redirect-sink" in target:
                self.send_response(302)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_body(200, json_bytes({"marker": "REDIRECT_REJECTED", "redirected": False}))
            return
        if path in {"/vuln/ssrf", "/clean/ssrf"}:
            target = query.get("url", [""])[0]
            hit = path == "/vuln/ssrf" and "/internal/metadata" in target and target.startswith(("http://127.0.0.1:", "http://localhost:"))
            self.send_body(200, json_bytes({"marker": "SSRF_DIFFERENTIAL" if hit else "NO_INTERNAL_FETCH", "external": False}))
            return
        if path == "/vuln/xxe":
            self.send_body(200, json_bytes({"marker": "XML_BASELINE", "state_change": False}))
            return
        if path == "/clean/xxe":
            self.send_body(200, json_bytes({"marker": "XML_REJECTED", "state_change": False}))
            return
        if path in {"/vuln/stored-xss/view", "/clean/stored-xss/view"}:
            with STATE_LOCK:
                value = str(STATE["stored_messages"][-1] if STATE["stored_messages"] else "")
            rendered = value if path.startswith("/vuln/") else html.escape(value)
            self.send_body(200, f"<html><body><div id='stored'>{rendered}</div></body></html>".encode(), "text/html")
            return
        if path in {"/vuln/authz/item", "/clean/authz/item"}:
            object_id = query.get("object_id", ["1"])[0]
            role = self.headers.get("X-Lab-Role", "low").casefold()
            allowed = object_id == "1" or role == "high"
            bypass = path == "/vuln/authz/item" and object_id == "2" and role == "low"
            if allowed or bypass:
                body = {"owner": "bob" if object_id == "2" else "alice", "secret_present": object_id == "2", "marker": "AUTHZ_BYPASS" if bypass else "AUTHORIZED_OBJECT"}
                self.send_body(200, json_bytes(body))
            else:
                self.send_body(403, json_bytes({"marker": "ACCESS_DENIED", "secret_present": False}))
            return
        if path in {"/vuln/order/state", "/clean/order/state"}:
            with STATE_LOCK:
                self.send_body(200, json_bytes({"events": STATE["order_events"]}))
            return
        if path == "/vuln/csrf":
            body = b"<html><body><form method='post' action='/vuln/csrf'><input name='amount'><button>save</button></form></body></html>"
            self.send_body(200, body, "text/html")
            return
        if path == "/clean/csrf":
            body = b"<html><body><form method='post' action='/clean/csrf'><input type='hidden' name='csrf_token' value='lab-token'><input name='amount'></form></body></html>"
            self.send_body(200, body, "text/html")
            return
        if path == "/vuln/csrf/state":
            self.send_body(200, json_bytes({"changes": STATE["csrf_changes"]}))
            return
        self.send_body(404, json_bytes({"error": "not_found"}))

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(min(length, 64 * 1024))
        values = urllib.parse.parse_qs(body.decode("utf-8", "replace"), keep_blank_values=True)
        if parsed.path in {"/vuln/stored-xss", "/clean/stored-xss"}:
            message = values.get("message", [""])[0]
            if parsed.path == "/vuln/stored-xss":
                with STATE_LOCK:
                    STATE["stored_messages"].append(message)
                self.send_body(200, json_bytes({"stored": True, "marker": "STORED_ACCEPTED"}))
            else:
                self.send_body(200, json_bytes({"stored": False, "marker": "STORED_REJECTED"}))
            return
        if parsed.path == "/vuln/xxe":
            text = body.decode("utf-8", "replace")
            hit = "<!ENTITY" in text.upper() and ("&lab;" in text or "&sift;" in text)
            self.send_body(200, json_bytes({"marker": "XXE_DIFFERENTIAL" if hit else "XML_BASELINE", "state_change": False}))
            return
        if parsed.path == "/clean/xxe":
            self.send_body(415, json_bytes({"marker": "XML_REJECTED", "state_change": False}))
            return
        if parsed.path == "/vuln/csrf":
            STATE["csrf_changes"] += 1
            self.send_body(200, json_bytes({"state_changed": True, "changes": STATE["csrf_changes"]}))
            return
        if parsed.path == "/clean/csrf":
            valid = values.get("csrf_token", [""])[0] == "lab-token"
            if valid:
                self.send_body(200, json_bytes({"state_changed": True}))
            else:
                self.send_body(403, json_bytes({"state_changed": False}))
            return
        if parsed.path in {"/vuln/order", "/clean/order"}:
            try:
                quantity = float(values.get("quantity", ["1"])[0])
                price = float(values.get("price", ["10"])[0])
            except ValueError:
                quantity, price = 0.0, 0.0
            tampered = quantity <= 0 or price <= 0
            if parsed.path == "/vuln/order" and tampered:
                with STATE_LOCK:
                    STATE["order_events"] += 1
                self.send_body(200, json_bytes({"accepted": True, "state_changed": True, "marker": "ORDER_TAMPER", "total": 0}))
            elif parsed.path == "/clean/order" and tampered:
                self.send_body(400, json_bytes({"accepted": False, "state_changed": False, "marker": "ORDER_REJECTED"}))
            else:
                self.send_body(200, json_bytes({"accepted": True, "state_changed": True, "marker": "ORDER_BASELINE", "total": quantity * price}))
            return
        if parsed.path in {"/vuln/workflow", "/clean/workflow"}:
            action = values.get("action", [""])[0].casefold()
            state = values.get("state", ["draft"])[0].casefold()
            bypass = action == "approve" and state != "reviewed"
            if parsed.path == "/vuln/workflow" and bypass:
                with STATE_LOCK:
                    STATE["workflow_events"] += 1
                self.send_body(200, json_bytes({"accepted": True, "state_changed": True, "marker": "WORKFLOW_BYPASS"}))
            elif parsed.path == "/clean/workflow" and bypass:
                self.send_body(409, json_bytes({"accepted": False, "state_changed": False, "marker": "WORKFLOW_REJECTED"}))
            else:
                self.send_body(200, json_bytes({"accepted": True, "state_changed": True, "marker": "WORKFLOW_BASELINE"}))
            return
        if parsed.path in {"/vuln/replay", "/clean/replay"}:
            key = values.get("idempotency_key", ["lab-key"])[0]
            with STATE_LOCK:
                counts = STATE["replay_counts"]
                counts[key] = int(counts.get(key, 0)) + 1
                count = counts[key]
            if parsed.path == "/vuln/replay":
                self.send_body(200, json_bytes({"accepted": True, "state_changed": True, "count": count, "marker": "REPLAY_ACCEPTED"}))
            else:
                accepted = count == 1
                self.send_body(200 if accepted else 409, json_bytes({"accepted": accepted, "state_changed": accepted, "count": count, "marker": "REPLAY_ACCEPTED" if accepted else "REPLAY_REJECTED"}))
            return
        self.send_body(404, json_bytes({"error": "not_found"}))


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), LabHandler).serve_forever()
