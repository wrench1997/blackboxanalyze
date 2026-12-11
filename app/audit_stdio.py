"""Serve the audit API over stdin/stdout instead of a TCP port.

The desktop app and this service are always on the same machine, so a listening socket is a
layer that only adds failure modes: a port that can be taken, a process that can outlive its
parent, a service that can die without the app noticing. A pipe has none of those.

Protocol: one JSON object per line, in both directions.

  request   {"id": 7, "method": "GET", "path": "/api/audit/tasks?limit=5", "body": null}
  response  {"id": 7, "status": 200, "body": {...}}
  failure   {"id": 7, "status": 500, "body": {"detail": "internal_error"}}

stdout carries protocol frames and nothing else. Anything the app prints -- startup banners,
warnings, library noise -- is redirected to stderr, because one stray print on stdout would
corrupt the stream for every request after it.

The routes are the same FastAPI app the HTTP server mounts, driven through the ASGI
interface directly: no socket, no serialization over a network stack, no second copy of the
routing table to keep in sync.
"""

from __future__ import annotations

import asyncio
import json
import sys
import traceback

import httpx

# The app is imported after stdout is protected, so an import that prints cannot corrupt the
# protocol stream.
_PROTOCOL_OUT = sys.stdout


def _protect_stdout() -> None:
    """Point sys.stdout at stderr so nothing but protocol frames reach the real stdout."""
    sys.stdout = sys.stderr


def _emit(payload: dict) -> None:
    _PROTOCOL_OUT.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    _PROTOCOL_OUT.flush()


async def _serve() -> None:
    _protect_stdout()
    import os
    from pathlib import Path
    os.environ.setdefault("BBA_ALLOW_ANY_LOOPBACK_PORT", "1")
    if not os.environ.get("DATABASE_URL"):
        appdata = os.environ.get("APPDATA") or str(Path.home())
        db_dir = Path(appdata) / "Blackbox Analyze"
        db_dir.mkdir(parents=True, exist_ok=True)
        db_path = db_dir / "audit_tasks.db"
        os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"

    from fastapi import FastAPI  # noqa: PLC0415
    from app.audit_task_store import metadata as audit_metadata  # noqa: PLC0415
    from app.db.session import engine as audit_engine  # noqa: PLC0415
    from app.audit_tasks_api import router as audit_tasks_router  # noqa: PLC0415
    from app.pen_test_routes import router as pen_test_router  # noqa: PLC0415

    audit_metadata.create_all(audit_engine)
    app = FastAPI(title="Blackbox Analyze Audit Pipe")
    app.include_router(audit_tasks_router)
    app.include_router(pen_test_router)

    @app.get("/api/audit/capabilities")
    async def _audit_capabilities() -> dict:
        return {
            "status": "ready",
            "phase": "interactive_testing",
            "transport": "stdio_pipe",
            "storage": "sqlite",
            "allow_any_loopback_port": True,
            "browser_automation": True,
            "multimodal_vision": "qwen3.8",
        }

    @app.get("/api/audit/health")
    async def _audit_health() -> dict:
        return {"status": "ready", "transport": "stdio_pipe"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://audit.local") as client:
        _emit({"ready": True})
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            request_id = None
            try:
                frame = json.loads(line)
                request_id = frame.get("id")
                method = str(frame.get("method") or "GET").upper()
                path = str(frame.get("path") or "/")
                body = frame.get("body")
                response = await client.request(
                    method,
                    path,
                    json=body if body is not None else None,
                    headers={"content-type": "application/json"} if body is not None else None,
                )
                try:
                    payload = response.json()
                except ValueError:
                    payload = {"detail": "non_json_response", "text": response.text[:2000]}
                _emit({"id": request_id, "status": response.status_code, "body": payload})
            except json.JSONDecodeError:
                _emit({"id": request_id, "status": 400, "body": {"detail": "invalid_frame"}})
            except Exception as error:  # noqa: BLE001 - a bad request must not end the process
                traceback.print_exc(file=sys.stderr)
                _emit({"id": request_id, "status": 500,
                       "body": {"detail": f"internal_error: {type(error).__name__}"}})


def main() -> int:
    # On Windows, a `multiprocessing` spawn re-imports the `__main__` module in the child.
    # When this file *is* `__main__`, that means the child re-runs this function and starts a
    # second server on the same stdin. freeze_support() is the documented guard: it makes the
    # child return immediately instead of re-entering the program.
    import multiprocessing
    multiprocessing.freeze_support()
    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
