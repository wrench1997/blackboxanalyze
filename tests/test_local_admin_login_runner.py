"""Pin the two local admin/admin login runners so they cannot rot unnoticed.

`scripts/run_local_admin_login_e2e.py` (http) and `scripts/run_local_admin_login_https_e2e.py` (TLS) were
added as ad-hoc runners: nothing exercised them, so a future refactor could break the local credential
target without any test going red.  These tests run both in-process against an ephemeral loopback port and
write their evidence into a temp directory, so the recorded artefacts under `research/` are never touched.

Both runners bind 127.0.0.1 only and shut the server down before returning.
"""
from __future__ import annotations

import json

from scripts import run_local_admin_login_e2e as http_runner
from scripts import run_local_admin_login_https_e2e as https_runner

EXPECTED_HTTP_CHECKS = {
    "home_without_session_redirects",
    "wrong_password_rejected",
    "correct_password_accepted",
    "session_cookie_is_httponly",
    "session_opens_protected_page",
    "logout_invalidates_session",
}
EXPECTED_TLS_CHECKS = {
    "https_gate_redirects_without_session",
    "https_wrong_password_rejected",
    "https_login_accepted",
    "cookie_is_httponly",
    "cookie_is_secure",
    "secure_cookie_round_trips_over_tls",
}


def _run(monkeypatch, tmp_path, module, filename):
    monkeypatch.setenv("BBA_LOCAL_ADMIN_EVIDENCE_DIR", str(tmp_path))
    assert module.main() == 0
    evidence = json.loads((tmp_path / filename).read_text(encoding="utf-8"))
    return evidence


def test_the_http_admin_runner_passes_every_check(monkeypatch, tmp_path) -> None:
    evidence = _run(monkeypatch, tmp_path, http_runner, "evidence.json")
    assert evidence["status"] == "passed_local_admin_login"
    assert set(evidence["checks"]) == EXPECTED_HTTP_CHECKS
    assert evidence["checks_passed"] == len(EXPECTED_HTTP_CHECKS)
    assert all(evidence["checks"].values())
    assert evidence["target_scope"] == "authorized_127.0.0.1_local_site"
    assert evidence["external_target_contacted"] is False
    assert evidence["server_shut_down"] is True
    assert evidence["credential_literal_recorded"] is False
    assert evidence["not_a_vulnerability_claim"] is True


def test_the_tls_admin_runner_passes_every_check(monkeypatch, tmp_path) -> None:
    evidence = _run(monkeypatch, tmp_path, https_runner, "evidence-tls.json")
    assert evidence["status"] == "passed_local_admin_login_tls"
    assert set(evidence["checks"]) == EXPECTED_TLS_CHECKS
    assert evidence["checks_passed"] == len(EXPECTED_TLS_CHECKS)
    assert all(evidence["checks"].values())
    assert evidence["scheme"] == "https"
    assert evidence["port_is_in_policy_allowlist"] is True
    assert evidence["external_target_contacted"] is False
    assert evidence["server_shut_down"] is True
    assert evidence["certificate_files_removed_with_tempdir"] is True
    # The browser's downgrade behaviour is explicitly out of scope; keep that honest.
    assert evidence["downgrade_drop_not_measured"] is True


def test_neither_runner_writes_a_credential_literal(monkeypatch, tmp_path) -> None:
    """`admin`/`admin` is a user-specified test credential; it must not land in the evidence."""
    for module, filename in ((http_runner, "evidence.json"), (https_runner, "evidence-tls.json")):
        evidence = _run(monkeypatch, tmp_path, module, filename)
        serialized = json.dumps(evidence, ensure_ascii=False)
        assert '"password"' not in serialized
        assert "admin/admin" not in serialized
        assert "credential_source" in evidence or "credential_literal_recorded" in evidence
