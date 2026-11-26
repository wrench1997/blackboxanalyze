"""Run one real, read-only quarantined model readout for the /ops trace.

This is deliberately a compatibility smoke, not a capability evaluation.  The
latest PG-569 artifact is a 29-field representation preflight and has no
matching trained checkpoint.  The only compatible candidate checkpoint is the
PG-566 B3 ranker, so this helper uses its frozen 25-dimensional input contract
from an evaluator-produced anonymous tensor envelope and reports anonymous
scores.  It never resolves a case, reads a package/CVE catalog, or emits a
CVE, vulnerability, source path, line, response, or payload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "artifacts/pg566-hybrid/seeds/B3_HYBRID_MEMORY_56601.pt"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.hybrid_candidate_memory import FixedSlotCandidateMemoryRanker  # noqa: E402
from experiments.pg566_hybrid_candidate_memory import (  # noqa: E402
    D_MODEL,
    MEMORY_SLOTS,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="read one anonymous PG-566 tensor envelope")
    parser.add_argument("--input-path", required=True, type=Path, help="workspace-local tensor envelope")
    return parser.parse_args()


def main() -> int:
    arguments = _arguments()
    if not CHECKPOINT.is_file():
        raise RuntimeError("compatible quarantined checkpoint is missing")
    input_path = arguments.input_path.resolve()
    try:
        input_path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError("model envelope must stay inside the workspace") from exc
    if not input_path.is_file():
        raise RuntimeError("anonymous model envelope is missing")
    if not torch.cuda.is_available():
        raise RuntimeError("model readout requires CUDA; CPU fallback is forbidden")
    device_name = torch.cuda.get_device_name(0)
    if device_name != "NVIDIA GeForce GTX 980":
        raise RuntimeError("model readout requires the configured GTX 980 GPU0")

    checkpoint = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=True)
    metadata = checkpoint.get("metadata") or {}
    model = FixedSlotCandidateMemoryRanker(
        feature_dim=25,
        d_model=D_MODEL,
        memory_slots=MEMORY_SLOTS,
        use_memory=True,
    ).to(device="cuda:0")
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    envelope = torch.load(str(input_path), map_location="cpu", weights_only=True)
    if not isinstance(envelope, dict):
        raise RuntimeError("anonymous model envelope must be a dictionary")
    if set(envelope) != {"candidate_features", "fixed_slot_features"}:
        raise RuntimeError("anonymous model envelope contains forbidden or missing keys")
    features = envelope["candidate_features"]
    slot_features = envelope["fixed_slot_features"]
    if not isinstance(features, torch.Tensor) or not isinstance(slot_features, torch.Tensor):
        raise RuntimeError("anonymous model envelope values must be tensors")
    if features.dtype != torch.float32 or slot_features.dtype != torch.float32:
        raise RuntimeError("model input contract requires float32 tensors")
    if features.ndim != 2 or int(features.shape[1]) != 25:
        raise RuntimeError("candidate tensor shape is incompatible with PG-566")
    if slot_features.shape != (MEMORY_SLOTS, 25):
        raise RuntimeError("fixed slot tensor shape is incompatible with PG-566")
    if not bool(torch.isfinite(features).all()) or not bool(torch.isfinite(slot_features).all()):
        raise RuntimeError("model input contract requires finite tensors")
    with torch.inference_mode():
        scores = model.forward_compressed(
            slot_features.to(torch.device("cuda:0")),
            features.to(torch.device("cuda:0")),
        )["logits"].detach().cpu()
    finite = scores[torch.isfinite(scores)]
    if finite.numel() <= 0:
        raise RuntimeError("model produced no finite readout")
    top_k = min(8, int(finite.numel()))
    top_values, top_positions = torch.topk(scores, k=top_k)

    result = {
        "status": "model_inference_completed",
        "model": {
            "experiment_id": str(metadata.get("experiment_id", "PG-566-HYB-R1")),
            "arm": str(metadata.get("arm", "B3_HYBRID_MEMORY")),
            "seed": int(metadata.get("seed", 56601)),
            "checkpoint_sha256": _sha256(CHECKPOINT),
            "dtype": "float32",
            "cpu_fallback": False,
        },
        "runtime_audit": {
            "device": device_name,
            "device_index": 0,
            "cuda_visible_device": "0",
            "cpu_fallback": False,
        },
        "input_contract": {
            "source": "evaluator-produced anonymous tensor envelope",
            "feature_dim": 25,
            "memory_slots": MEMORY_SLOTS,
            "candidate_count": int(features.shape[0]),
            "scored_candidate_count": int(scores.numel()),
            "latest_representation_compatible": False,
            "package_metadata_in_context": False,
            "cve_metadata_in_context": False,
        },
        "model_context": {
            "representation": "anonymous_numeric_tensors_only",
            "memory_source": "current_package_anonymous_snapshot",
            "memory_kind": "ephemeral_fixed_slot_compression",
            "persistent_memory_read": False,
            "cross_case_memory_read": False,
            "tensor_inputs": [
                "float32 candidate_features",
                "float32 fixed_slot_features",
            ],
            "text_field_count": 0,
            "metadata_fields": [],
            "router_only_fields": [],
            "envelope_keys": ["candidate_features", "fixed_slot_features"],
            "excluded_from_model_context": [
                "package_name",
                "cve_id",
                "version",
                "url",
                "device_name",
                "raw_source",
                "raw_response",
                "evaluator_answer",
            ],
        },
        "readout": {
            "top_candidate_indices": [int(value) for value in top_positions.tolist()],
            "top_logits": [round(float(value), 6) for value in top_values.tolist()],
            "finite_count": int(finite.numel()),
            "score_min": round(float(finite.min()), 6),
            "score_max": round(float(finite.max()), 6),
        },
        "interpretation": {
            "model_stage_executed": True,
            "result_kind": "quarantined anonymous tensor ranking readout",
            "selected_witness_bound": False,
            "vulnerability_claim_allowed": False,
            "cve_claim_allowed": False,
            "production_claim_allowed": False,
            "promotion_allowed": False,
            "compatibility_note": "The selected source pair is bound to one immutable anonymous PG-566 record; this is not a PG-569 high-granularity capability result and cannot confirm a CVE or production vulnerability.",
        },
        "runtime_policy": {
            "network_calls": 0,
            "package_code_executions": 0,
            "docker_started": False,
            "wire_created": 0,
            "payloads_generated": 0,
            "postgresql_written": False,
        },
    }
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
