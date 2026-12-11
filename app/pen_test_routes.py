"""Shared FastAPI router for `/api/pen-test/*` and `/api/logic-lab/*`.

Mounted by both `app/main.py` (standalone uvicorn server) and `app/audit_stdio.py`
(desktop app's stdio pipe backend) so Electron never falls back to a stale external
port 8862 server when calling `bba_pen_test` or `logic-request`.
"""

from __future__ import annotations

import tempfile
import time as _time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .logic_flaw_lab import LogicLabSession, run_ai_audit_on_session

router = APIRouter()


class PenTestScanRequest(BaseModel):
    target_url: str
    source_code: Optional[str] = None


class PenTestRunRequest(BaseModel):
    target_url: str
    manifest: dict[str, Any] = Field(default_factory=dict)
    analysis: dict[str, Any] = Field(default_factory=dict)
    source_code: Optional[str] = None
    max_react_turns: int = Field(default=3, ge=1, le=5)
    enable_exploit_chains: bool = False
    compare_blackbox: bool = False
    session_a_user: str = "alice"
    session_b_user: str = "bob"
    owner_object_id: str = "1001"
    attacker_object_id: str = "1002"


_demo_target_server_info: dict[str, Any] = {}
_LOGIC_LAB_SESSIONS: dict[str, LogicLabSession] = {}


def _extract_hints_from_source_text(source_code: Optional[str]) -> Any | None:
    if not source_code or not source_code.strip():
        return None
    from .static_sink_hint import extract_sink_hints

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "uploaded_target.js"
        src_path.write_text(source_code, encoding="utf-8")
        return extract_sink_hints([src_path])


def _get_logic_session(session_id: str) -> LogicLabSession:
    if session_id not in _LOGIC_LAB_SESSIONS:
        _LOGIC_LAB_SESSIONS[session_id] = LogicLabSession(session_id)
    return _LOGIC_LAB_SESSIONS[session_id]


@router.post("/api/pen-test/start-demo-target")
def pen_test_start_demo_target() -> dict[str, Any]:
    """一键启动内置的 9 漏洞 (6 单步 WAF + 3 跨步链) Live HTTP 实战靶场，供前端直接交互测试。"""
    import threading
    from http.server import ThreadingHTTPServer
    from experiments.run_live_agent_pentest import TARGET_APP_JS_SOURCE, _LiveVulnAppHandler

    _LiveVulnAppHandler.comments_store = []
    if not _demo_target_server_info.get("url"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _LiveVulnAppHandler)
        port = server.server_address[1]
        url = f"http://127.0.0.1:{port}/"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        _demo_target_server_info["server"] = server
        _demo_target_server_info["url"] = url

    return {
        "status": "running",
        "target_url": _demo_target_server_info["url"],
        "source_code": TARGET_APP_JS_SOURCE,
        "session_a_user": "alice",
        "session_b_user": "bob",
        "owner_object_id": "1001",
        "attacker_object_id": "1002",
        "description": "已启动内置 9 漏洞 WAF 防护靶场（含反射/存储/DOM XSS、SQLi、路径穿越、SSRF、命令注入、原型链污染、CSRF 跨步链、双 Session IDOR 链）",
    }


@router.post("/api/pen-test/scan")
async def pen_test_scan(request: PenTestScanRequest) -> dict[str, Any]:
    """扫描目标 URL，提取带参数请求，并可选执行白盒 CPG + Guard 缺陷降噪分析。"""
    try:
        from .pen_test_server import crawl_target, analyze_target
        from .exploit_chain_engine import discover_exploit_chains

        static_hints = _extract_hints_from_source_text(request.source_code)
        manifest = await crawl_target(request.target_url)
        analysis = await analyze_target(manifest)
        discovered_chains = discover_exploit_chains(manifest, static_hints=static_hints)

        whitebox_summary: dict[str, Any] | None = None
        if static_hints is not None:
            whitebox_summary = {
                "enabled": True,
                "sink_count": len(getattr(static_hints, "sink_hints", []) or []),
                "route_hint_count": len(getattr(static_hints, "route_hints", []) or []),
                "family_strategies": dict(getattr(static_hints, "family_strategies", {}) or {}),
                "path_families": dict(getattr(static_hints, "path_families", {}) or {}),
                "guard_weaknesses": [
                    {
                        "family": gw.family,
                        "weakness_id": gw.weakness_id,
                        "recommended_strategy": gw.recommended_strategy,
                        "rationale": gw.rationale,
                    }
                    for gw in (getattr(static_hints, "guard_weaknesses", []) or [])
                ],
            }

        return {
            "status": "scanned",
            "target_url": request.target_url,
            "scan": manifest,
            "analysis": analysis,
            "whitebox_hints": whitebox_summary,
            "discovered_chains": [
                {
                    "chain_id": c["chain_id"],
                    "chain_type": c["chain_type"],
                    "family": c["family"],
                    "target_param": c.get("target_param", ""),
                    "static_guided": c.get("static_guided", False),
                    "recommended_strategy": c.get("recommended_strategy"),
                }
                for c in discovered_chains
            ],
        }
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@router.post("/api/pen-test/run")
async def pen_test_run(request: PenTestRunRequest) -> dict[str, Any]:
    """执行多智能体协同渗透测试（支持白盒 CPG 直通、多轮 ReAct、多步利用链与黑盒基准对比）。"""
    try:
        from .pen_test_server import run_pen_test
        from .exploit_chain_engine import DualSessionConfig, run_exploit_chains

        t0 = _time.perf_counter()
        static_hints = _extract_hints_from_source_text(request.source_code)

        blackbox_baseline: dict[str, Any] | None = None
        if request.compare_blackbox:
            bb_res = await run_pen_test(
                request.manifest,
                request.analysis,
                static_hints=None,
                max_react_turns=1,
            )
            blackbox_baseline = {
                "vulnerable_count": len(bb_res.get("findings", [])),
                "families_found": bb_res.get("summary", {}).get("families_found", []),
                "total_probes": bb_res.get("summary", {}).get("total_probes", 0),
                "http_request_count": bb_res.get("summary", {}).get("http_request_count", 0),
            }

        pen_test = await run_pen_test(
            request.manifest,
            request.analysis,
            static_hints=static_hints,
            max_react_turns=request.max_react_turns,
        )

        chain_report: dict[str, Any] = {
            "summary": {"planned_chains": 0, "vulnerable_chains": 0},
            "chains": [],
            "findings": [],
        }
        if request.enable_exploit_chains:
            dual_cfg = DualSessionConfig(
                session_a_headers={
                    "X-Session-User": request.session_a_user,
                    "Cookie": f"session_user={request.session_a_user}",
                },
                session_b_headers={
                    "X-Session-User": request.session_b_user,
                    "Cookie": f"session_user={request.session_b_user}",
                },
                owner_object_id=request.owner_object_id,
                attacker_object_id=request.attacker_object_id,
            )
            chain_report = await run_exploit_chains(
                request.manifest,
                static_hints=static_hints,
                dual_sessions=dual_cfg,
                max_react_turns=request.max_react_turns,
            )
            for cf in chain_report.get("findings", []):
                pen_test["findings"].append(cf)
            if chain_report.get("findings"):
                pen_test["summary"]["vulnerable_count"] = len(pen_test["findings"])
                pen_test["summary"]["families_found"] = sorted(
                    set(pen_test["summary"].get("families_found", []))
                    | {f["family"] for f in chain_report["findings"]}
                )
                pen_test["summary"]["http_request_count"] += int(
                    chain_report.get("summary", {}).get("http_request_count", 0)
                )

        elapsed_sec = round(_time.perf_counter() - t0, 3)
        total_samples = max(1, int(pen_test["summary"].get("total_probes", 1)))
        pen_test["summary"]["elapsed_seconds"] = elapsed_sec
        pen_test["summary"]["avg_seconds_per_sample"] = round(elapsed_sec / total_samples, 3)

        return {
            "status": "completed",
            "target_url": request.target_url,
            "whitebox_guided": static_hints is not None,
            "pen_test": pen_test,
            "exploit_chains": chain_report,
            "blackbox_baseline": blackbox_baseline,
            "report_sha256": pen_test.get("report_sha256", ""),
        }
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


class LogicLabAddItemRequest(BaseModel):
    item_name: str
    price: int
    qty: int = 1


class LogicLabTamperQtyRequest(BaseModel):
    item_index: int
    new_qty: int


class LogicLabApplyCouponRequest(BaseModel):
    coupon_code: str


@router.post("/api/logic-lab/sessions/{session_id}/reset")
def logic_lab_reset(session_id: str) -> dict[str, Any]:
    _LOGIC_LAB_SESSIONS[session_id] = LogicLabSession(session_id)
    return {"status": "reset", "session_id": session_id, "budget": 5}


@router.post("/api/logic-lab/sessions/{session_id}/add-item")
def logic_lab_add_item(session_id: str, req: LogicLabAddItemRequest) -> dict[str, Any]:
    sess = _get_logic_session(session_id)
    res = sess.add_item(req.item_name, req.price, req.qty)
    res["event"] = sess.history_events[-1]
    return res


@router.post("/api/logic-lab/sessions/{session_id}/tamper-qty")
def logic_lab_tamper_qty(session_id: str, req: LogicLabTamperQtyRequest) -> dict[str, Any]:
    sess = _get_logic_session(session_id)
    return sess.tamper_quantity(req.item_index, req.new_qty)


@router.post("/api/logic-lab/sessions/{session_id}/apply-coupon")
def logic_lab_apply_coupon(session_id: str, req: LogicLabApplyCouponRequest) -> dict[str, Any]:
    sess = _get_logic_session(session_id)
    return sess.apply_coupon(req.coupon_code)


@router.post("/api/logic-lab/sessions/{session_id}/checkout")
def logic_lab_checkout(session_id: str) -> dict[str, Any]:
    sess = _get_logic_session(session_id)
    return sess.checkout()


@router.post("/api/logic-lab/sessions/{session_id}/ai-audit")
def logic_lab_ai_audit(session_id: str) -> dict[str, Any]:
    sess = _get_logic_session(session_id)
    return run_ai_audit_on_session(sess)
