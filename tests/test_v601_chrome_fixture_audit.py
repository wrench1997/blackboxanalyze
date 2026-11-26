from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.request import urlopen

import pytest


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "research/v601_closure/chrome_e2e_fixture/server.js"
AUDIT = ROOT / "scripts/audit_v601_chrome_fixture.js"


def _loopback_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for fixture source audit")
def test_source_audit_attests_external_scripts_and_pinned_source_sink_semantics():
    port = _loopback_port()
    env = os.environ.copy()
    env["PORT"] = str(port)
    env["V601_CHROME_FIXTURE_BASE"] = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        ["node", str(SERVER)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if server.poll() is not None:
                stderr = server.stderr.read() if server.stderr else ""
                pytest.fail(f"loopback fixture server exited early: {stderr}")
            try:
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=0.25) as response:
                    if response.status == 200:
                        break
            except Exception:
                time.sleep(0.05)
        else:
            pytest.fail("loopback fixture server did not become healthy")

        result = subprocess.run(
            ["node", str(AUDIT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        receipt = json.loads(result.stdout)
        assert receipt["schema_version"] == "v601-chrome-fixture-source-audit-v3"
        assert receipt["loopback_only"] is True
        assert receipt["all_checks_passed"] is True
        cases = {row["case"]: row for row in receipt["cases"]}
        assert set(cases) == {"candidate", "reference", "negative"}
        assert cases["candidate"]["source_sink_flows"][0]["sink"] == "jquery_html"
        assert cases["reference"]["source_sink_flows"][0]["sink"] == "jquery_text"
        assert cases["negative"]["source_sink_flows"] == []
        for row in cases.values():
            assert row["dependency"]["sri_match"] is True
            assert row["application_script"]["sri_match"] is True
            assert row["application_script"]["pinned_digest_match"] is True
            assert row["csp"]["script_src_same_origin_only"] is True
            assert row["runtime_effect"] == "not_observed"
        assert receipt["raw_source_recorded"] is False
        assert receipt["raw_dependency_recorded"] is False
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
