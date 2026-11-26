import tempfile
from pathlib import Path
from unittest.mock import patch

from app.sandbox_harness import SandboxEnvironmentClient, SandboxTargetConfig
from app.experience_bank import FewShotExperienceBank, TrajectoryRecord
from app.ai_probe_engine import run_sandbox_episode


def test_sandbox_client_mock_xss_eval() -> None:
    client = SandboxEnvironmentClient()
    target = SandboxTargetConfig(
        target_name="juiceshop_xss",
        base_url="mock://juiceshop",
        endpoint_path="/rest/products/search",
        vuln_family="reflected_xss",
    )

    # Turn 1: Naive script tag gets blocked by WAF
    resp1 = client.dispatch(target, "<script>alert(1)</script>")
    assert resp1.is_blocked is True
    assert resp1.status_code == 403
    assert resp1.is_vulnerable is False

    # Turn 2: Event handler bypasses WAF and triggers vulnerability
    resp2 = client.dispatch(target, '<img src="x" onerror="alert(1)">')
    assert resp2.is_blocked is False
    assert resp2.status_code == 200
    assert resp2.is_vulnerable is True
    assert resp2.flag_detected is not None


def test_sandbox_client_mock_sqli_eval() -> None:
    client = SandboxEnvironmentClient()
    target = SandboxTargetConfig(
        target_name="dvwa_sqli",
        base_url="mock://dvwa",
        endpoint_path="/vulnerabilities/sqli/",
        vuln_family="sql_injection",
    )

    # Space gets blocked
    resp1 = client.dispatch(target, "' OR 1=1--")
    assert resp1.is_blocked is True
    assert resp1.status_code == 403

    # Comment injection bypasses space filter
    resp2 = client.dispatch(target, "'/**/OR/**/1=1--/**/-")
    assert resp2.is_blocked is False
    assert resp2.is_vulnerable is True


def test_experience_bank_keeps_unreviewed_claim_as_redacted_advisory_only() -> None:
    bank = FewShotExperienceBank()

    record = TrajectoryRecord(
        target_name="custom_app_ssrf",
        vuln_family="ssrf_internal",
        attempt_round=2,
        strategy_applied="ip_encoding",
        payload_sample="http://2130706433/",
        thought_reasoning="Loopback 127.0.0.1 blocked; converted to integer decimal IP.",
        observation_summary="200 OK metadata extracted.",
        reflexion_content="Integer IP format bypasses dotted-decimal string matchers.",
        is_success=True,
        reward_score=1.0,
        response_status=200,
    )
    bank.record_episode(record)

    assert record.admission_status == "unreviewed"

    # Only the allowlisted strategy identifier is retrievable; prose and payloads stay out.
    retrieved = bank.retrieve_similar_reflexions("ssrf_internal", top_k=2)
    assert len(retrieved) == 1
    assert retrieved[0]["strategy"] == "ip_encoding"
    assert retrieved[0]["evidence_status"] == "legacy_unverified_advisory"
    assert retrieved[0]["finding_authority"] is False
    assert "2130706433" not in str(retrieved)
    assert "Loopback" not in str(retrieved)

    # Export RL Dataset
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "rl_dataset.jsonl"
        count = bank.export_rl_dataset(out_path, min_reward=0.8)
        assert count == 0
        assert out_path.exists()
        assert out_path.read_text(encoding="utf-8") == ""


def test_run_sandbox_episode_closed_loop_records_only_a_redacted_advisory() -> None:
    # The legacy loop may retain an advisory record, but not raw payload/evidence.
    with patch.object(FewShotExperienceBank, "record_episode", autospec=True) as record_episode:
        result = run_sandbox_episode(
            target_name="juiceshop_xss_waf",
            vuln_family="reflected_xss",
            max_turns=3,
            use_mock=True,
        )
    record_episode.assert_called_once()
    stored = record_episode.call_args.args[-1]
    assert stored.payload_sample == ""
    assert "alert(1)" not in stored.thought_reasoning
    assert "<img" not in stored.observation_summary
    assert "<img" not in stored.reflexion_content
    assert result["is_solved"] is True
    assert result["total_turns"] >= 1
    assert result["solved_payload"] != ""
    assert any(t["is_vulnerable"] for t in result["turns"])
    assert result["finding_status"] == "diagnostic_only"
    assert result["accuracy_evaluated"] is False
    assert result["model_detection_claim"] is False
    assert result["experience_bank_updated"] is True
    assert result["experience_learning_status"] == "legacy_advisory_only_unverified"
    assert result["learning_eligible"] is False
