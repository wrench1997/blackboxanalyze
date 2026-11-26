"""Isolated Tree-sitter worker for untrusted browser-delivered JavaScript.

The parent sends a bounded, base64-encoded source buffer over stdin. Only
de-identified syntax/CPG summaries are written to stdout; a native parser crash
cannot take down the desktop API process or expose the raw source in an
artifact.
"""
from __future__ import annotations

import base64
import json
import sys

from app.browser_source_analysis import MAX_SCRIPT_BYTES, javascript_surfaces
from app.browser_source_cpg import project_script
from app.browser_source_flow import analyze_source_flow


def main() -> int:
    try:
        request = json.loads(sys.stdin.buffer.read(MAX_SCRIPT_BYTES * 2 + 1024))
        if not isinstance(request, dict) or set(request) != {"source_base64"}:
            return 64
        raw = base64.b64decode(request["source_base64"], validate=True)
        if not raw or len(raw) > MAX_SCRIPT_BYTES:
            return 65
        syntax = javascript_surfaces(raw)
        syntax['source_sink_flow'] = analyze_source_flow(raw)
        sys.stdout.write(json.dumps({"stage": "syntax", "syntax": syntax},
            ensure_ascii=True, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        if syntax["parse_status"] == "parsed":
            cpg = project_script(raw)["summary"]
        else:
            cpg = {"status": "unavailable", "reason": syntax["parse_status"],
                "model_binding": "not_registered"}
        sys.stdout.write(json.dumps({"stage": "complete", "cpg": cpg},
            ensure_ascii=True, separators=(",", ":")) + "\n")
        return 0
    except BaseException:
        # The parent treats an absent/invalid receipt as analysis unavailable.
        # Never echo the input, source text, or exception details.
        return 66


if __name__ == "__main__":
    raise SystemExit(main())
