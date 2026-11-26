"""Opt-in local adapter for the frozen v33 active-value source candidate.

This adapter issues only a candidate score. It never treats source input as
proof that those bytes were served by the current page, never executes them,
and grants no probe or network permission.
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
P = ROOT / "research" / "website_hybrid_plan_execution_v1"
GOAL = P / "overall_goal"
STAGE = GOAL / "v33_active_value_candidate_v2"
BINDING_PLAN = STAGE / "v33_runtime_binding.json"
WORKER = ROOT / "scripts" / "v33_source_candidate_forward_worker.py"
ADAPTER_SCHEMA = "bba-v33-source-candidate-adapter-v1"
RECEIPT_SCHEMA = "bba-v33-source-candidate-forward-receipt-v1"
ARCHITECTURE = "entry_binding_call_aligned_value_readout_v33"
MODEL_ID = "v33-active-value-selection-candidate"
MAX_WORKER_SECONDS = 180
MAX_SOURCE_FILES = 32
MAX_SOURCE_BYTES = 1_048_576
WORKER_ENV_KEYS = frozenset({"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "APPDATA",
                             "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)"})


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_path(path: Path) -> str:
    return _sha(Path(path).read_bytes())


def _canonical_sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return _sha(raw)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("runtime_artifact_not_object")
    return value


def _inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def validated_binding() -> tuple[dict[str, Any] | None, str | None]:
    """Require the genuine post-exit TRAIN receipt and every frozen dependency."""
    if not BINDING_PLAN.is_file():
        return None, "candidate_runtime_binding_missing"
    try:
        binding = _json(BINDING_PLAN)
        body = dict(binding)
        binding_sha = body.pop("binding_sha256", None)
        if binding_sha != _canonical_sha(body):
            return None, "candidate_runtime_binding_hash_mismatch"
        if (binding.get("schema") != "bba-v33-runtime-candidate-binding-v1"
                or binding.get("status") != "bound_candidate_only"
                or binding.get("model_id") != MODEL_ID
                or binding.get("architecture") != ARCHITECTURE
                or binding.get("promotion_allowed") is not False
                or binding.get("accuracy_evaluated") is not False
                or binding.get("test_rows_used") != 0 or binding.get("eval_rows_used") != 0):
            return None, "candidate_runtime_binding_contract_mismatch"
        paths: dict[str, Path] = {}
        for name, row in binding.get("candidate_paths_and_sha256", {}).items():
            path = Path(row.get("path", ""))
            if not _inside_repo(path) or not path.is_file() or _sha_path(path) != row.get("sha256"):
                return None, "candidate_runtime_dependency_mismatch:" + name
            paths[name] = path
        required = {"model_code", "value_selection_helper", "checkpoint", "training_receipt",
                    "training_run_receipt", "training_report", "training_plan", "training_protocol",
                    "training_freeze_receipt", "training_input_manifest"}
        if set(paths) != required:
            return None, "candidate_runtime_dependency_inventory_mismatch"

        concise = _json(paths["training_receipt"])
        native = _json(paths["training_run_receipt"])
        report = _json(paths["training_report"])
        plan = _json(paths["training_plan"])
        protocol = _json(paths["training_protocol"])
        frozen = _json(paths["training_freeze_receipt"])
        manifest_bytes = paths["training_input_manifest"].read_bytes()
        manifest = json.loads(manifest_bytes)
        plan_body = dict(plan)
        plan_sha = plan_body.pop("plan_sha256", None)
        protocol_body = dict(protocol)
        protocol_sha = protocol_body.pop("protocol_sha256", None)
        if (plan_sha != _canonical_sha(plan_body) or protocol_sha != _canonical_sha(protocol_body)
                or plan_sha != binding.get("training_plan_sha256")
                or protocol_sha != binding.get("training_protocol_sha256")):
            return None, "candidate_training_plan_or_protocol_hash_mismatch"
        manifest_sha = _sha(manifest_bytes)
        checkpoint_sha = _sha_path(paths["checkpoint"])
        if (manifest_sha != protocol.get("training_input_manifest_sha256")
                or checkpoint_sha != binding.get("checkpoint_sha256")
                or checkpoint_sha != concise.get("candidate_checkpoint_sha256")
                or native.get("status") != "candidate_training_receipt_verified"
                or concise.get("status") != "candidate_training_receipt_verified"
                or native.get("candidate_checkpoint_sha256") != checkpoint_sha
                or native.get("training_input_manifest_restored_exactly") is not True
                or native.get("training_input_manifest_sha256") != manifest_sha
                or native.get("training_input_manifest_observed_sha256") != manifest_sha
                or native.get("TEST_used_for_training") is not False
                or native.get("EVAL_rows_read") != 0
                or native.get("accuracy_evaluated") is not False
                or native.get("promotion_allowed") is not False):
            return None, "candidate_post_exit_training_receipt_mismatch"
        summary = native.get("training_summary") or {}
        child = native.get("child") or {}
        if (child.get("exit_code") != 0
                or summary.get("optimizer_steps") != 140
                or summary.get("new_TRAIN_rows") != 32
                or summary.get("retention_TRAIN_rows") != 24
                or summary.get("TEST_rows") != 0 or summary.get("EVAL_rows_read") != 0
                or summary.get("inherited_non_chain_tensors_exact") is not True
                or summary.get("changed_chain_tensors", 0) < 1
                or report.get("status") != "candidate_training_completed_not_evaluated"
                or report.get("candidate_sha256") != checkpoint_sha
                or report.get("optimizer_steps") != 140
                or report.get("new_TRAIN_rows") != 32
                or report.get("retention_TRAIN_rows") != 24
                or report.get("TEST_rows") != 0 or report.get("EVAL_rows_read") != 0
                or report.get("accuracy_evaluated") is not False
                or report.get("promotion_allowed") is not False
                or manifest.get("TEST_rows") != 0
                or len(manifest.get("new_TRAIN", [])) != 32
                or len(manifest.get("retention_TRAIN", [])) != 24
                or frozen.get("training_performed") is not False
                or frozen.get("TEST_rows") != 0 or frozen.get("EVAL_rows_read") != 0):
            return None, "candidate_training_contract_mismatch"

        # Verify source logs are the ones actually observed by the parent runner.
        for stream in ("stdout", "stderr"):
            log_path = Path(child.get(stream + "_path", ""))
            if (not _inside_repo(log_path) or not log_path.is_file()
                    or _sha_path(log_path) != child.get(stream + "_sha256")):
                return None, "candidate_training_log_hash_mismatch:" + stream
        # The full protocol binds the collector, graph projection, teacher,
        # candidate code and all training-only source files.
        for name, row in protocol.get("source_paths_and_sha256", {}).items():
            path = Path(row.get("path", ""))
            if not _inside_repo(path) or not path.is_file() or _sha_path(path) != row.get("sha256"):
                return None, "candidate_training_source_hash_mismatch:" + name

        import torch
        saved = torch.load(paths["checkpoint"], map_location="cpu", weights_only=True)
        if (saved.get("architecture") != ARCHITECTURE or saved.get("trained") is not True
                or saved.get("optimizer_steps") != 140
                or saved.get("new_TRAIN_rows") != 32 or saved.get("retention_TRAIN_rows") != 24
                or saved.get("TEST_rows_in_training") != 0 or saved.get("EVAL_rows_read") != 0
                or saved.get("promotion_allowed") is not False or saved.get("accuracy_evaluated") is not False
                or saved.get("starting_checkpoint_sha256") != protocol.get("starting_checkpoint_sha256")
                or saved.get("protocol_sha256") != protocol_sha
                or saved.get("plan_sha256") != plan_sha):
            return None, "candidate_checkpoint_metadata_mismatch"
        del saved
        return {
            "binding": binding,
            "binding_sha256": binding_sha,
            "binding_file_sha256": _sha_path(BINDING_PLAN),
            "model_code_path": paths["model_code"],
            "checkpoint_path": paths["checkpoint"],
            "checkpoint_sha256": checkpoint_sha,
            "training_receipt_sha256": _sha_path(paths["training_receipt"]),
            "training_run_receipt_sha256": _sha_path(paths["training_run_receipt"]),
        }, None
    except Exception:
        return None, "candidate_runtime_preflight_failed"


def _worker_environment(parent: dict[str, str] | None = None) -> dict[str, str]:
    source = os.environ if parent is None else parent
    env = {key: value for key, value in source.items() if key.upper() in WORKER_ENV_KEYS}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    return env


def _not_evaluated(reason: str, *, file_count: int = 0) -> dict[str, Any]:
    return {
        "schema": ADAPTER_SCHEMA,
        "status": "not_evaluated",
        "reason": reason,
        "model_id": MODEL_ID,
        "architecture": ARCHITECTURE,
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


def infer_candidate(files: dict[str, str], *, observation_envelope_sha256: str | None = None,
                    source_binding_state: str = "caller_supplied_unattested") -> dict[str, Any]:
    """Run one explicitly diagnostic forward over bounded local JS source."""
    try:
        normalized = normalize_source_files(files)
    except Exception:
        return _not_evaluated("source_bundle_invalid")
    javascript = {path: source for path, source in normalized.items()
                  if path.lower().endswith((".js", ".mjs", ".cjs"))}
    if not javascript:
        return _not_evaluated("no_supported_javascript_source", file_count=len(normalized))
    total_bytes = sum(len(source.encode("utf-8")) for source in javascript.values())
    if len(javascript) > MAX_SOURCE_FILES or total_bytes > MAX_SOURCE_BYTES:
        return _not_evaluated("source_bundle_size_limit", file_count=len(javascript))
    if source_binding_state not in {"source_attested", "caller_supplied_unattested", "not_verified"}:
        return _not_evaluated("source_binding_state_invalid", file_count=len(javascript))
    if observation_envelope_sha256 is not None and (
        len(observation_envelope_sha256) != 64 or
        any(ch not in "0123456789abcdef" for ch in observation_envelope_sha256.lower())
    ):
        return _not_evaluated("observation_envelope_hash_invalid", file_count=len(javascript))
    binding, reason = validated_binding()
    if binding is None:
        return _not_evaluated(reason or "candidate_binding_unavailable", file_count=len(javascript))
    if not WORKER.is_file():
        return _not_evaluated("forward_worker_missing", file_count=len(javascript))
    nonce = uuid.uuid4().hex
    request = {
        "schema": "bba-v33-source-candidate-forward-request-v1",
        "request_nonce": nonce,
        "files": javascript,
        "expected_checkpoint_sha256": binding["checkpoint_sha256"],
        "expected_training_receipt_sha256": binding["training_receipt_sha256"],
        "expected_training_run_receipt_sha256": binding["training_run_receipt_sha256"],
        "expected_binding_plan_sha256": binding["binding_sha256"],
        "expected_binding_file_sha256": binding["binding_file_sha256"],
        "observation_envelope_sha256": observation_envelope_sha256,
        "source_binding_state": source_binding_state,
    }
    env = _worker_environment()
    try:
        completed = subprocess.run(
            [sys.executable, str(WORKER)], cwd=str(ROOT),
            input=json.dumps(request, ensure_ascii=True, separators=(",", ":")),
            text=True, encoding="utf-8", capture_output=True,
            timeout=MAX_WORKER_SECONDS, check=False, env=env,
        )
    except subprocess.TimeoutExpired:
        return _not_evaluated("candidate_forward_timeout", file_count=len(javascript))
    except OSError:
        return _not_evaluated("candidate_forward_worker_launch_failed", file_count=len(javascript))

    stdout_sha = _sha(completed.stdout.encode("utf-8"))
    stderr_sha = _sha(completed.stderr.encode("utf-8"))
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
    if (worker.get("schema") != RECEIPT_SCHEMA
            or worker.get("status") != "passed_candidate_forward"
            or worker.get("request_nonce") != nonce
            or worker.get("model_invoked") is not True or worker.get("forward_count") != 1
            or worker.get("model_id") != MODEL_ID or worker.get("architecture") != ARCHITECTURE
            or worker.get("actionable") is not False or worker.get("execution_granted") is not False
            or worker.get("checkpoint_sha256") != binding["checkpoint_sha256"]
            or worker.get("binding_sha256") != binding["binding_sha256"]
            or worker.get("training_receipt_sha256") != binding["training_receipt_sha256"]
            or worker.get("observation_envelope_sha256") != observation_envelope_sha256
            or worker.get("source_binding_state") != source_binding_state):
        result = _not_evaluated("candidate_forward_receipt_contract_mismatch", file_count=len(javascript))
        result.update(worker_exit_status=completed.returncode, worker_stdout_sha256=stdout_sha,
                      worker_stderr_sha256=stderr_sha)
        return result
    worker.update(parent_observed_worker_exit_status=completed.returncode,
                  parent_observed_stdout_sha256=stdout_sha,
                  parent_observed_stderr_sha256=stderr_sha,
                  parent_observed_training_receipt_sha256=binding["training_receipt_sha256"],
                  parent_observed_training_run_receipt_sha256=binding["training_run_receipt_sha256"],
                  parent_observed_binding_plan_file_sha256=binding["binding_file_sha256"])
    return worker
