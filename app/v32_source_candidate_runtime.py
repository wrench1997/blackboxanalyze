"""Opt-in, local-only adapter for the frozen v32 source-graph candidate.

The adapter requires the independently exported TRAIN-only receipt before it
starts a fresh worker. It never executes the submitted source, uses a network,
or promotes a model score to a confirmed finding.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from typing import Any

from .cpg_diagnostic import normalize_source_files

ROOT = Path(__file__).resolve().parents[1]
GOAL = ROOT / "research/website_hybrid_plan_execution_v1/overall_goal"
BINDING_PLAN = GOAL / "independent_eval_v4/model_binding_plan_v4.json"
WORKER = ROOT / "scripts/v32_source_candidate_forward_worker.py"
ADAPTER_SCHEMA = "bba-v32-source-candidate-adapter-v1"
RECEIPT_SCHEMA = "bba-v32-source-candidate-forward-receipt-v1"
ARCHITECTURE = "entry_binding_value_conditioned_readout_v32"
MAX_WORKER_SECONDS = 90
WORKER_ENV_KEYS = frozenset({"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "APPDATA",
                             "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)"})


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("runtime_artifact_not_object")
    return value


def _training_plan_receipt_matches(receipt: dict[str, Any], plan_path: Path) -> bool:
    """Bind the semantic plan id and exact plan-file digest as distinct fields."""
    if not plan_path.is_file():
        return False
    try:
        plan = _json(plan_path)
        internal = plan.get("plan_sha256")
        body = {key: value for key, value in plan.items() if key != "plan_sha256"}
        canonical = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return (internal == canonical and
                receipt.get("training_plan_sha256") == internal and
                receipt.get("training_plan_file_sha256") == _sha(plan_path))
    except (OSError, ValueError, TypeError):
        return False


def _worker_environment(parent: dict[str, str] | None = None) -> dict[str, str]:
    """Keep platform/user-site paths for installed parser dependencies, not credentials."""
    source = os.environ if parent is None else parent
    env = {key: value for key, value in source.items() if key.upper() in WORKER_ENV_KEYS}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    return env


def _inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def validated_binding() -> tuple[dict[str, Any] | None, str | None]:
    """Return the pinned candidate only after the real post-exit receipt exists."""
    if not BINDING_PLAN.is_file():
        return None, "binding_plan_missing"
    try:
        plan = _json(BINDING_PLAN)
        model = plan["models"]["v32_train_candidate"]
        code = Path(model["code_path"])
        checkpoint = Path(model["checkpoint_path"])
        receipt_path = Path(model["training_receipt_path"])
        manifest = Path(plan["training_input_manifest_path"])
        if not all(_inside_repo(p) for p in (code, checkpoint, receipt_path, manifest)):
            return None, "binding_path_outside_repository"
        if not code.is_file() or _sha(code) != model["code_sha256"]:
            return None, "candidate_code_hash_mismatch"
        if not manifest.is_file() or _sha(manifest) != plan["training_input_manifest_sha256"]:
            return None, "training_manifest_hash_mismatch"
        if not receipt_path.is_file() or not checkpoint.is_file():
            return None, "candidate_checkpoint_or_training_receipt_missing"

        receipt = _json(receipt_path)
        checkpoint_sha = _sha(checkpoint)
        required = {
            "schema": "v33-train-only-candidate-receipt-v1",
            "status": "candidate_training_receipt_verified",
            "candidate_code_sha256": model["code_sha256"],
            "checkpoint_sha256": checkpoint_sha,
            "training_input_manifest_sha256": plan["training_input_manifest_sha256"],
            "test_rows_read": 0,
            "eval_rows_read": 0,
            "optimizer_steps": 140,
            "train_rows": 56,
            "promotion_allowed": False,
            "accuracy_evaluated": False,
        }
        if any(receipt.get(key) != expected for key, expected in required.items()):
            return None, "candidate_training_receipt_contract_mismatch"
        if Path(receipt.get("candidate_checkpoint_path", "")).resolve() != checkpoint.resolve():
            return None, "candidate_checkpoint_path_mismatch"

        native_path = Path(receipt.get("native_receipt_path", ""))
        training_report = checkpoint.parent / "training_report.json"
        training_plan = checkpoint.parent / "training_plan.json"
        training_protocol = checkpoint.parent / "protocol.json"
        training_script = checkpoint.parent / "train.py"
        full_checkpoint = checkpoint.parent / "full.pt"
        full_training = checkpoint.parent / "full_training.json"
        observed_manifest = checkpoint.parent / "training_input_manifest_observed.json"
        if not all(_inside_repo(p) for p in (native_path, training_report, training_plan,
                                              training_protocol, training_script, full_checkpoint, full_training,
                                              observed_manifest)):
            return None, "training_evidence_path_outside_repository"
        if (not native_path.is_file() or _sha(native_path) != receipt.get("native_receipt_sha256") or
                not training_report.is_file() or _sha(training_report) != receipt.get("native_training_report_sha256") or
                not _training_plan_receipt_matches(receipt, training_plan) or
                not training_protocol.is_file() or not training_script.is_file() or not full_checkpoint.is_file() or
                not full_training.is_file() or not observed_manifest.is_file()):
            return None, "post_exit_training_evidence_hash_mismatch"

        native = _json(native_path)
        report = _json(training_report)
        train_row = _json(full_training)
        train_plan = _json(training_plan)
        protocol = _json(training_protocol)
        observed = _json(observed_manifest)
        child = native.get("child") or {}
        summary = native.get("training_summary") or {}
        full_sha = _sha(full_checkpoint)
        output_record = (native.get("outputs") or {}).get("full.pt") or {}
        observed_record = (native.get("outputs") or {}).get("training_input_manifest_observed.json") or {}
        stdout_path = Path(child.get("stdout_path", ""))
        stderr_path = Path(child.get("stderr_path", ""))
        if not all(_inside_repo(p) for p in (stdout_path, stderr_path)):
            return None, "post_exit_log_path_outside_repository"
        arms = report.get("arms") or []
        if (native.get("schema") != "bba-v33-post-exit-training-receipt-v1" or
                native.get("status") != "candidate_training_receipt_verified" or
                native.get("promotion_allowed") is not False or
                native.get("TEST_used_for_training") is not False or
                native.get("accuracy_evaluated") is not False or
                native.get("source_manifest_restored_exactly") is not True or
                native.get("source_manifest_sha256_before") != plan["training_input_manifest_sha256"] or
                native.get("source_manifest_sha256_after") != plan["training_input_manifest_sha256"] or
                child.get("exit_code") != 0 or
                not stdout_path.is_file() or _sha(stdout_path) != child.get("stdout_sha256") or
                not stderr_path.is_file() or _sha(stderr_path) != child.get("stderr_sha256") or
                native.get("observed_manifest_sha256") != _sha(observed_manifest) or
                observed_record.get("exists") is not True or observed_record.get("sha256") != _sha(observed_manifest) or
                observed.get("training_examples") != 32 or observed.get("teacher_anchors") != 24 or
                len(observed.get("new_TRAIN", [])) != 32 or len(observed.get("retention_TRAIN", [])) != 24 or
                observed.get("TEST_rows") != 0 or observed.get("source_only_model_inputs") is not True or
                output_record.get("exists") is not True or output_record.get("sha256") != full_sha or
                full_sha != checkpoint_sha or
                len(arms) != 1 or arms[0].get("steps") != 140 or
                arms[0].get("new_TRAIN") != 32 or arms[0].get("retention_TRAIN") != 24 or
                arms[0].get("TEST_rows") != 0 or arms[0].get("candidate_sha256") != full_sha or
                report.get("all_TEST_unscored_during_training") is not True or
                report.get("source_input_overlap_with_consumed_TEST") != 0 or
                report.get("promotion_allowed") is not False or
                train_row.get("candidate_sha256") != full_sha or train_row.get("steps") != 140 or
                train_row.get("new_TRAIN") != 32 or train_row.get("retention_TRAIN") != 24 or
                train_row.get("TEST_rows") != 0 or
                summary.get("optimizer_steps") != 140 or summary.get("new_TRAIN_rows") != 32 or
                summary.get("retention_TRAIN_rows") != 24 or summary.get("TEST_rows") != 0 or
                summary.get("inherited_tensors_exact") is not True or
                summary.get("promotion_allowed") is not False or
                int(summary.get("changed_trainable_tensors", 0)) < 1 or
                train_plan.get("plan_sha256") != receipt.get("training_plan_sha256") or
                train_plan.get("steps") != 140 or train_plan.get("seed") != 31952 or
                train_plan.get("training_code_sha256") != _sha(training_script) or
                protocol.get("protocol_sha256") != train_plan.get("protocol_sha256")):
            return None, "native_post_exit_training_contract_mismatch"
        for relative, expected_sha in (protocol.get("code_sha256") or {}).items():
            source_path = (ROOT / relative).resolve()
            if not _inside_repo(source_path) or not source_path.is_file() or _sha(source_path) != expected_sha:
                return None, "training_protocol_code_hash_mismatch"

        import torch

        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved.get("architecture") != ARCHITECTURE or saved.get("trained") is not True or
                saved.get("optimizer_steps") != 140 or saved.get("TRAIN_rows") != 32 or
                saved.get("retention_TRAIN_rows") != 24 or saved.get("TEST_rows_in_training") != 0 or
                saved.get("promotion_allowed") is not False or saved.get("mode") != "full" or
                saved.get("seed") != 31952 or
                saved.get("plan_sha256") != train_plan.get("plan_sha256") or
                saved.get("protocol_sha256") != protocol.get("protocol_sha256") or
                saved.get("parent_sha256") != protocol.get("checkpoints", {}).get("parent", {}).get("sha256") or
                saved.get("initial_checkpoint_sha256") != protocol.get("checkpoints", {}).get("initial_v26", {}).get("sha256")):
            return None, "candidate_checkpoint_contract_mismatch"
        del saved
        return {
            "plan": plan,
            "model": model,
            "code_path": code,
            "checkpoint_path": checkpoint,
            "training_receipt_path": receipt_path,
            "checkpoint_sha256": checkpoint_sha,
            "training_receipt_sha256": _sha(receipt_path),
            "binding_plan_sha256": _sha(BINDING_PLAN),
        }, None
    except Exception:
        return None, "candidate_runtime_preflight_failed"


def _not_evaluated(reason: str, *, file_count: int = 0) -> dict[str, Any]:
    return {
        "schema": ADAPTER_SCHEMA,
        "status": "not_evaluated",
        "reason": reason,
        "model_invoked": False,
        "forward_count": 0,
        "finding_status": "not_evaluated",
        "actionable": False,
        "execution_granted": False,
        "network_access": False,
        "target_code_executed": False,
        "source_raw_returned": False,
        "source_file_count": file_count,
    }


def infer_candidate(files: dict[str, str]) -> dict[str, Any]:
    """Run one explicit candidate-only forward on normalized local JS source."""
    normalized = normalize_source_files(files)
    javascript = {path: source for path, source in normalized.items()
                  if path.lower().endswith((".js", ".mjs", ".cjs"))}
    if not javascript:
        return _not_evaluated("no_supported_javascript_source", file_count=len(normalized))

    binding, reason = validated_binding()
    if binding is None:
        return _not_evaluated(reason or "candidate_binding_unavailable", file_count=len(javascript))
    if not WORKER.is_file():
        return _not_evaluated("forward_worker_missing", file_count=len(javascript))

    nonce = uuid.uuid4().hex
    request = {
        "schema": "bba-v32-source-candidate-forward-request-v1",
        "request_nonce": nonce,
        "files": javascript,
        "expected_checkpoint_sha256": binding["checkpoint_sha256"],
        "expected_training_receipt_sha256": binding["training_receipt_sha256"],
        "expected_binding_plan_sha256": binding["binding_plan_sha256"],
    }
    # Do not forward .env/provider credentials or proxy settings to the local
    # inference worker. Only runtime essentials and an explicit repo import path.
    env = _worker_environment()
    try:
        completed = subprocess.run(
            [sys.executable, str(WORKER)],
            cwd=str(ROOT),
            input=json.dumps(request, ensure_ascii=True, separators=(",", ":")),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=MAX_WORKER_SECONDS,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return _not_evaluated("candidate_forward_timeout", file_count=len(javascript))
    except OSError:
        return _not_evaluated("candidate_forward_worker_launch_failed", file_count=len(javascript))

    stdout_sha = hashlib.sha256(completed.stdout.encode("utf-8")).hexdigest()
    stderr_sha = hashlib.sha256(completed.stderr.encode("utf-8")).hexdigest()
    if completed.returncode != 0:
        result = _not_evaluated("candidate_forward_worker_nonzero_exit", file_count=len(javascript))
        result.update(worker_exit_status=completed.returncode, worker_stdout_sha256=stdout_sha,
                      worker_stderr_sha256=stderr_sha)
        return result
    try:
        worker = json.loads(completed.stdout)
    except json.JSONDecodeError:
        result = _not_evaluated("candidate_forward_receipt_invalid_json", file_count=len(javascript))
        result.update(worker_exit_status=completed.returncode, worker_stdout_sha256=stdout_sha,
                      worker_stderr_sha256=stderr_sha)
        return result
    if (worker.get("schema") != RECEIPT_SCHEMA or worker.get("status") != "passed_candidate_forward" or
            worker.get("request_nonce") != nonce or worker.get("model_invoked") is not True or
            worker.get("forward_count") != 1 or worker.get("actionable") is not False or
            worker.get("execution_granted") is not False or
            worker.get("checkpoint_sha256") != binding["checkpoint_sha256"]):
        result = _not_evaluated("candidate_forward_receipt_contract_mismatch", file_count=len(javascript))
        result.update(worker_exit_status=completed.returncode, worker_stdout_sha256=stdout_sha,
                      worker_stderr_sha256=stderr_sha)
        return result
    worker.update(parent_observed_worker_exit_status=completed.returncode,
                  parent_observed_stdout_sha256=stdout_sha,
                  parent_observed_stderr_sha256=stderr_sha,
                  parent_observed_training_receipt_sha256=binding["training_receipt_sha256"],
                  parent_observed_binding_plan_sha256=binding["binding_plan_sha256"])
    return worker
