"""Tests for Experience Bank auto-recording and local_server new endpoints (v5.99 A+B)."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
import urllib.error
from http.server import HTTPServer
from unittest.mock import MagicMock, patch

import pytest

from app.experience_bank import FewShotExperienceBank, TrajectoryRecord, get_experience_bank


# ── B-1: Legacy Experience Bank advisory-only tests ───────────────────────────

class TestExperienceBankAutoRecord:
    """Unreviewed records remain available as structured hints, never learning data."""

    def test_record_successful_chain_increases_count(self):
        bank = FewShotExperienceBank()
        initial = len(bank._memory_trajectories)
        bank.record_episode(TrajectoryRecord(
            target_name="http://127.0.0.1:9999/",
            vuln_family="stored_xss",
            attempt_round=3,
            strategy_applied="svg_onload_bypass",
            payload_sample="",
            thought_reasoning="Multi-step chain stored_xss_write_read succeeded via svg_onload_bypass",
            observation_summary="chain oracle confirmed positive; DOM sink reflected stored content",
            reflexion_content="Chain type stored_xss_write_read is vulnerable; strategy svg_onload_bypass effective",
            is_success=True,
            reward_score=1.0,
        ))
        assert len(bank._memory_trajectories) == initial + 1
        assert bank._memory_trajectories[-1].admission_status == "unreviewed"
        assert bank._memory_trajectories[-1].payload_sample == ""
        assert bank.learning_eligible_records == ()

    def test_retrieve_exact_family_match_top_k(self):
        bank = FewShotExperienceBank()
        bank.record_episode(TrajectoryRecord(
            target_name="target", vuln_family="sql_injection",
            attempt_round=2, strategy_applied="comment_inject",
            payload_sample="", thought_reasoning="SQL bypass via comment",
            observation_summary="row returned", reflexion_content="spaces replaced by /**/ evades WAF",
            is_success=True, reward_score=1.0,
        ))
        results = bank.retrieve_similar_reflexions("sql_injection", top_k=1)
        assert len(results) == 1
        assert results[0]["strategy"] == "comment_inject"
        assert results[0]["evidence_status"] == "legacy_unverified_advisory"
        assert results[0]["finding_authority"] is False
        assert results[0]["learning_eligible"] is False
        assert "spaces replaced" not in json.dumps(results)
        assert "thought" not in results[0] and "reflexion" not in results[0]

    def test_failed_episode_not_in_retrieval(self):
        bank = FewShotExperienceBank()
        bank.record_episode(TrajectoryRecord(
            target_name="t", vuln_family="idor",
            attempt_round=1, strategy_applied="leading_zero",
            payload_sample="", thought_reasoning="", observation_summary="",
            reflexion_content="", is_success=False, reward_score=0.0,
        ))
        # Caller-supplied success flags do not qualify an unreviewed record.
        results = bank.retrieve_similar_reflexions("idor", top_k=5)
        assert results == []

    def test_singleton_get_experience_bank(self):
        bank1 = get_experience_bank()
        bank2 = get_experience_bank()
        assert bank1 is bank2, "get_experience_bank() must return singleton"

    def test_bank_starts_without_synthetic_success_claims(self):
        bank = FewShotExperienceBank()
        assert bank.legacy_advisory_records == ()
        assert bank.learning_eligible_records == ()

    def test_record_episode_is_threadsafe(self):
        bank = FewShotExperienceBank()
        errors = []
        def worker(i):
            try:
                bank.record_episode(TrajectoryRecord(
                    target_name=f"t{i}", vuln_family="xss", attempt_round=1,
                    strategy_applied="tag_alternate", payload_sample="",
                    thought_reasoning="", observation_summary="", reflexion_content="",
                    is_success=True, reward_score=1.0,
                ))
            except Exception as e:
                errors.append(e)
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert not errors, f"Thread-safety errors: {errors}"
        assert len(bank._memory_trajectories) == 20
        assert all(record.admission_status == "unreviewed" for record in bank._memory_trajectories)
        assert bank.learning_eligible_records == ()


# ── B-2: Scan findings do not auto-enter the Experience Bank ──────────────────

class TestAgentBridgeExperienceBankIntegration:
    """Scan-time findings stay out of few-shot/training memory until admitted separately."""

    def test_scan_result_does_not_auto_record_unadmitted_finding(self):
        from app.agent_bridge import DomainAIToolDispatcher
        findings = [{
            "family": "stored_xss",
            "path": "/comment",
            "method": "POST",
            "finding_status": "candidate_typed_evidence",
        }]
        chain_report = {
            "chains": [{
                "chain_type": "stored_xss_write_read",
                "family": "stored_xss",
                "vulnerable": True,
                "strategy_used": "primary_variant",
                "steps_trace": [{"notes": "typed signal observed"}],
                "typed_evidence": {
                    "oracle": {"matched": True, "evidence_sha256": "evidence-ref"},
                },
            }],
            "findings": findings,
            "summary": {"vulnerable_chains": 1, "planned_chains": 1},
        }

        async def fake_crawl(target_url):
            return {"target_url": target_url, "routes": []}

        async def fake_analyze(_manifest):
            return {}

        async def fake_run_chains(*_args, **_kwargs):
            return chain_report

        with (
            patch("app.pen_test_server.crawl_target", side_effect=fake_crawl),
            patch("app.pen_test_server.analyze_target", side_effect=fake_analyze),
            patch("app.exploit_chain_engine.discover_exploit_chains", return_value=[]),
            patch("app.exploit_chain_engine.run_exploit_chains", side_effect=fake_run_chains),
            patch("app.experience_bank.get_experience_bank", wraps=get_experience_bank) as bank_factory,
        ):
            result = DomainAIToolDispatcher._handle_execute_multi_step_exploit_chain({
                "target_url": "http://127.0.0.1:9999/",
                "enable_single_step_react": False,
                "compare_blackbox": False,
            })

        assert result["experience_bank_updated"] is False
        assert result["all_findings"] == findings
        assert result["vulnerable_chains"] == 1
        assert result["candidate_typed_chains_count"] == 1
        assert result["candidate_typed_findings_count"] == 1
        assert result["total_confirmed_findings"] == 0
        assert result["finding_status"] == "not_evaluated"
        bank_factory.assert_not_called()


# ── A-1: Local Server new endpoints unit tests ────────────────────────────────

class TestLocalServerNewEndpoints:
    """Start the local server in a thread and verify new endpoints work."""

    @pytest.fixture(scope="class", autouse=True)
    def start_test_server(self):
        from app.local_server import ThreadedHTTPServer, LocalAIToolHandler
        server = ThreadedHTTPServer(("127.0.0.1", 0), LocalAIToolHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.__class__._base = f"http://127.0.0.1:{port}"
        yield
        server.shutdown()

    def _get(self, path):
        url = f"{self._base}{path}"
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, json.loads(r.read().decode())

    def _post(self, path, data):
        url = f"{self._base}{path}"
        body = json.dumps(data).encode()
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_health_returns_version_1_3(self):
        status, data = self._get("/health")
        assert status == 200
        assert data["version"] == "1.3.0"
        assert data["status"] == "online"

    def test_experience_stats_separates_unreviewed_claims_from_eligible_records(self):
        status, data = self._get("/experience/stats")
        assert status == 200
        assert "total_records" in data
        assert "success_records" in data
        assert "family_distribution" in data
        assert data["learning_status"] == "disabled_until_provenance_review_contract"
        assert data["learning_eligible_records"] == 0
        assert "legacy_advisory_records" in data

    def test_record_experience_endpoint(self):
        status, data = self._post("/record_experience", {
            "target_name": "http://test.local/",
            "vuln_family": "csrf",
            "attempt_round": 2,
            "strategy_applied": "token_length_flip",
            "thought_reasoning": "Equal-length flipped CSRF token accepted",
            "observation_summary": "POST succeeded with forged token",
            "reflexion_content": "Length-only check bypassed by same-length random flip",
            "is_success": True,
            "reward_score": 1.0,
            "response_status": 200,
        })
        assert status == 200
        assert data["status"] == "recorded"
        assert data["admission_status"] == "unreviewed"
        assert data["candidate_success_claim"] is True
        assert data["reward_status"] == "unverified_claim"
        assert data["learning_eligible"] is False
        assert data["storage_scope"] == "process_memory_only"

    def test_record_experience_missing_verdict_defaults_to_non_success(self):
        status, data = self._post("/record_experience", {
            "vuln_family": "reflected_xss",
            "strategy_applied": "tag_alternate",
        })
        assert status == 200
        assert data["candidate_success_claim"] is False
        assert data["reward_status"] == "unverified_claim"
        assert data["learning_eligible"] is False

    def test_export_experience_returns_jsonl(self):
        get_experience_bank().record_episode(TrajectoryRecord(
            target_name="local_test", vuln_family="sql_injection", attempt_round=1,
            strategy_applied="comment_inject", payload_sample="raw-test-payload",
            thought_reasoning="UNTRUSTED test prose", observation_summary="UNTRUSTED response",
            reflexion_content="UNTRUSTED reflexion", is_success=True, reward_score=1.0,
        ))
        url = f"{self._base}/export_experience"
        req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            ct = r.headers.get("Content-Type", "")
            body = r.read().decode()
            eligible_count = r.headers.get("X-Experience-Learning-Eligible")
            learning_status = r.headers.get("X-Experience-Learning-Status")
            advisory_count = r.headers.get("X-Experience-Advisory-Count")
            export_scope = r.headers.get("X-Experience-Export-Scope")
        assert "ndjson" in ct or "jsonl" in ct or "json" in ct
        lines = [l for l in body.strip().splitlines() if l]
        assert eligible_count == "0"
        assert learning_status == "disabled-until-provenance-review-contract"
        assert int(advisory_count or "0") >= 1
        assert export_scope == "legacy-advisory-only"
        exported = [json.loads(line) for line in lines]
        assert exported
        assert all(row["learning_eligible"] is False for row in exported)
        assert all(row["finding_authority"] is False for row in exported)
        assert all(row["evidence_status"] == "legacy_unverified_advisory" for row in exported)
        assert all("payload_sample" not in row and "is_success" not in row for row in exported)
        assert all(row["reward_status"] == "unverified_claim" for row in exported)
        assert "raw-test-payload" not in body
        assert "UNTRUSTED" not in body

    def test_record_experience_rejects_missing_family(self):
        # Sending empty body should not crash server (400 is acceptable)
        status, data = self._post("/record_experience", {})
        # vuln_family defaults to "unknown" — should succeed with 200
        assert status in (200, 400)


# ── A-2: Streaming chat endpoint smoke test ───────────────────────────────────

class TestStreamingChatEndpoint:
    """Verify that stream=true in /v1/chat/completions returns SSE content-type from server."""

    @pytest.fixture(scope="class", autouse=True)
    def start_test_server(self):
        from app.local_server import ThreadedHTTPServer, LocalAIToolHandler
        server = ThreadedHTTPServer(("127.0.0.1", 0), LocalAIToolHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.__class__._base = f"http://127.0.0.1:{port}"
        yield
        server.shutdown()

    def test_stream_false_returns_json(self):
        """Non-stream request returns JSON (502 from missing upstream is still valid JSON)."""
        url = f"{self._base}/v1/chat/completions"
        body = json.dumps({
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [{"role": "user", "content": "test"}],
            "stream": False,
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                ct = r.headers.get("Content-Type", "")
                body_bytes = r.read()
        except urllib.error.HTTPError as e:
            ct = e.headers.get("Content-Type", "")
            body_bytes = e.read()
        # Must be application/json, not SSE
        assert "application/json" in ct
        parsed = json.loads(body_bytes.decode())
        assert isinstance(parsed, dict)

    def test_stream_true_returns_event_stream_or_json_error(self):
        """Stream=true should trigger SSE path; content-type should be event-stream or json error."""
        url = f"{self._base}/v1/chat/completions"
        body = json.dumps({
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [{"role": "user", "content": "test"}],
            "stream": True,
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                ct = r.headers.get("Content-Type", "")
                # If upstream is available: SSE; if not: may still return SSE with error event
                assert "event-stream" in ct or "json" in ct
        except urllib.error.HTTPError as e:
            # Upstream failure returns JSON error — still acceptable
            assert e.code in (200, 502)
