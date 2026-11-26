import json
import hashlib
from pathlib import Path

from app.main import CpgDiagnosticFileRequest, CpgDiagnosticRequest, cpg_analyze
from app import v32_source_candidate_runtime


SOURCE = (
    "function submit(userValue){const holder={selected:userValue};"
    "return holder.selected;}"
)


def _request(**extra):
    return CpgDiagnosticRequest(
        files=[CpgDiagnosticFileRequest(path="src/app.js", content=SOURCE)],
        **extra,
    )


def test_cpg_default_stays_static_only_and_does_not_call_candidate():
    report = cpg_analyze(_request())

    assert report["model_invoked"] is False
    assert report["code_executed"] is False
    assert report["network_access"] is False
    assert "candidate_model" not in report


def test_candidate_is_opt_in_and_missing_receipt_stays_not_evaluated(monkeypatch):
    monkeypatch.setattr(
        v32_source_candidate_runtime,
        "validated_binding",
        lambda: (None, "candidate_checkpoint_or_training_receipt_missing"),
    )

    def forbid_worker(*_args, **_kwargs):
        raise AssertionError("worker_must_not_start_without_training_receipt")

    monkeypatch.setattr(v32_source_candidate_runtime.subprocess, "run", forbid_worker)
    report = cpg_analyze(_request(candidate_model="v32_return_read_candidate"))
    candidate = report["candidate_model"]

    assert report["model_invoked"] is False
    assert candidate["schema"] == "bba-v32-source-candidate-adapter-v1"
    assert candidate["status"] == "not_evaluated"
    assert candidate["model_invoked"] is False
    assert candidate["forward_count"] == 0
    assert candidate["actionable"] is False
    assert candidate["execution_granted"] is False
    assert candidate["network_access"] is False
    assert candidate["target_code_executed"] is False
    assert candidate["source_raw_returned"] is False
    assert SOURCE not in json.dumps(candidate)


def test_training_plan_binding_distinguishes_semantic_and_file_hash(tmp_path):
    plan_path = tmp_path / "training_plan.json"
    plan = {"schema": "fixture-v1", "steps": 140, "TEST_training": False}
    plan["plan_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in plan.items()}, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    file_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    receipt = {"training_plan_sha256": plan["plan_sha256"], "training_plan_file_sha256": file_sha}

    assert v32_source_candidate_runtime._training_plan_receipt_matches(receipt, plan_path)
    assert not v32_source_candidate_runtime._training_plan_receipt_matches(
        {**receipt, "training_plan_sha256": file_sha}, plan_path
    )
    assert not v32_source_candidate_runtime._training_plan_receipt_matches(
        {**receipt, "training_plan_file_sha256": plan["plan_sha256"]}, plan_path
    )


def test_candidate_worker_keeps_user_site_path_but_drops_secrets():
    env = v32_source_candidate_runtime._worker_environment({
        "PATH": "C:\\Windows\\System32",
        "APPDATA": "C:\\Users\\test\\AppData\\Roaming",
        "DEEPSEEK_API_KEY": "must-not-forward",
        "OPENAI_API_KEY": "must-not-forward",
        "HTTPS_PROXY": "must-not-forward",
        "PYTHONPATH": "untrusted-parent-path",
    })

    assert env["APPDATA"] == "C:\\Users\\test\\AppData\\Roaming"
    assert env["PYTHONPATH"] == str(v32_source_candidate_runtime.ROOT)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert "DEEPSEEK_API_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert "HTTPS_PROXY" not in env
