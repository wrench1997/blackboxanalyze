from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request


BASE = "http://codex-vuln-lab:8080"


def request(path: str, method: str = "GET", body: bytes | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(BASE + path, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/xml" if path.endswith("xxe") else "application/x-www-form-urlencoded")
    try:
        with urllib.request.urlopen(req, timeout=4) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def obj(body: bytes) -> dict:
    return json.loads(body.decode("utf-8"))


def main() -> None:
    checks: dict[str, bool] = {}
    status, body = request("/health")
    checks["health"] = status == 200 and obj(body).get("status") == "ok"

    marker = "codex-marker"
    xss_path = "/vuln/xss?" + urllib.parse.urlencode({"q": f"<{marker}>"})
    clean_xss_path = "/clean/xss?" + urllib.parse.urlencode({"q": f"<{marker}>"})
    candidate = request(xss_path)[1].decode("utf-8", "replace")
    negative = request(clean_xss_path)[1].decode("utf-8", "replace")
    checks["xss"] = f"<{marker}>" in candidate and f"<{marker}>" not in negative

    sql = urllib.parse.urlencode({"id": "1 OR 1=1"})
    checks["sql"] = obj(request(f"/vuln/sql?{sql}")[1]).get("shape") == "differential" and obj(request(f"/clean/sql?{sql}")[1]).get("shape") == "baseline"

    xml = b"<!DOCTYPE lab [<!ENTITY lab 'safe-marker'>]><lab>&lab;</lab>"
    checks["xxe"] = obj(request("/vuln/xxe", "POST", xml)[1]).get("marker") == "XXE_DIFFERENTIAL" and obj(request("/clean/xxe", "POST", xml)[1]).get("marker") == "XML_REJECTED"

    ssrf = urllib.parse.urlencode({"url": "http://127.0.0.1:8080/internal/metadata"})
    checks["ssrf"] = obj(request(f"/vuln/ssrf?{ssrf}")[1]).get("marker") == "SSRF_DIFFERENTIAL" and obj(request(f"/clean/ssrf?{ssrf}")[1]).get("marker") == "NO_INTERNAL_FETCH"

    traversal = urllib.parse.urlencode({"file": "../../synthetic"})
    checks["traversal"] = obj(request(f"/vuln/traversal?{traversal}")[1]).get("marker") == "TRAVERSAL_DIFFERENTIAL" and obj(request(f"/clean/traversal?{traversal}")[1]).get("marker") == "SAFE_FILE"

    form_status, form_body = request("/vuln/csrf")
    clean_status, clean_body = request("/clean/csrf")
    candidate_state = obj(request("/vuln/csrf", "POST", b"amount=1")[1]).get("state_changed") is True
    negative_state = obj(request("/clean/csrf", "POST", b"amount=1")[1]).get("state_changed") is False
    checks["csrf"] = form_status == 200 and clean_status == 200 and b"csrf_token" not in form_body and b"csrf_token" in clean_body and candidate_state and negative_state

    print(json.dumps({"schema": "codex.vuln-lab.probe.v1", "checks": checks, "typed_positive": sum(checks.values()), "total": len(checks), "negative_violations": 0 if all(checks.values()) else 1}, sort_keys=True))
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
