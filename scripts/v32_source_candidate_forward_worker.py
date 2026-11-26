"""Fresh-process CPU forward for the opt-in v32 source candidate.

Input is normalized local source in stdin only. This worker neither executes
target code nor contacts a network, and its output is always candidate-only.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_SCHEMA = "bba-v32-source-candidate-forward-receipt-v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _emit(value: dict, status: int = 0) -> int:
    sys.stdout.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return status


def main() -> int:
    started = time.perf_counter()
    try:
        request = json.loads(sys.stdin.read())
        if request.get("schema") != "bba-v32-source-candidate-forward-request-v1":
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "request_schema_mismatch"})
        nonce = request.get("request_nonce")
        if not isinstance(nonce, str) or len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce):
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "request_nonce_invalid"})

        from app.cpg_diagnostic import normalize_source_files
        files = normalize_source_files(request.get("files", {}))
        files = {path: source for path, source in files.items()
                 if path.lower().endswith((".js", ".mjs", ".cjs"))}
        if not files:
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "no_supported_javascript_source"})

        from app.v32_source_candidate_runtime import BINDING_PLAN, validated_binding
        binding, reason = validated_binding()
        if binding is None:
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": reason or "candidate_binding_unavailable"})
        if (request.get("expected_checkpoint_sha256") != binding["checkpoint_sha256"] or
                request.get("expected_training_receipt_sha256") != binding["training_receipt_sha256"] or
                request.get("expected_binding_plan_sha256") != binding["binding_plan_sha256"]):
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "parent_binding_changed"})

        code_path = binding["code_path"]
        project = ROOT / "research/website_hybrid_plan_execution_v1"
        relation_base = project / "relation_consumer_v21"
        sys.path[:0] = [str(code_path.parent), str(relation_base), str(ROOT)]

        import torch
        torch.set_num_threads(2)
        from app.audit_entry_occurrence_model import model_projection
        from app.audit_runtime_contract import digest
        from model import ARCHITECTURE, ReturnReadModel
        from new_relations import build

        if ARCHITECTURE != "entry_binding_value_conditioned_readout_v32":
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "architecture_identity_mismatch"})
        graph = model_projection(build(files))
        input_digest = digest({
            "texts": [token.decode("utf-8") for token in graph.texts],
            "stats": graph.projection_stats,
            "edges": graph.edges,
            "scopes": graph.scopes,
            "pointers": graph.pointers,
        })
        source_hashes = [
            {"path": path, "bytes": len(source.encode("utf-8")),
             "sha256": _sha(source.encode("utf-8"))}
            for path, source in files.items()
        ]

        checkpoint = torch.load(binding["checkpoint_path"], map_location="cpu", weights_only=True)
        config = dict(checkpoint["config"])
        config.pop("version", None)
        model = ReturnReadModel(**config)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        calls = [0]
        handle = model.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
        try:
            with torch.inference_mode():
                output = model(graph)
        finally:
            handle.remove()
        logit = output.get("logic_logit")
        if not torch.is_tensor(logit) or logit.numel() != 1 or not torch.isfinite(logit).all() or calls[0] != 1:
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "forward_contract_invalid",
                          "model_invoked": calls[0] > 0, "forward_count": calls[0]})

        candidate_score = float(torch.sigmoid(logit).item())
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "status": "passed_candidate_forward",
            "request_nonce": nonce,
            "model_id": "v32-return-read-source-candidate",
            "architecture": ARCHITECTURE,
            "model_invoked": True,
            "forward_count": calls[0],
            "device": "cpu",
            "checkpoint_sha256": binding["checkpoint_sha256"],
            "training_receipt_sha256": binding["training_receipt_sha256"],
            "binding_plan_sha256": binding["binding_plan_sha256"],
            "input_contract": "source_scope_entry_v9_return_read",
            "input_sha256": input_digest,
            "input_shape": {
                "source_files": len(files),
                "original_ast_nodes": len(graph.texts),
                "bound_occurrences": len(graph.projection_stats["source_binding_overlay"]["nodes"]),
                "return_read_edges": len(graph.projection_stats["return_read_overlay"]["edges"]),
            },
            "source_files": source_hashes,
            "source_raw_returned": False,
            "target_code_executed": False,
            "network_access": False,
            "candidate_score": candidate_score,
            "score_interpretation": "unvalidated_candidate_score_not_a_finding",
            "finding_status": "candidate_only",
            "oracle_confirmation_required": True,
            "actionable": False,
            "execution_granted": False,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
        }
        receipt["output_sha256"] = _sha(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return _emit(receipt)
    except Exception as exc:  # no source, exception text, or candidate data is echoed
        return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "worker_exception",
                      "error_type": type(exc).__name__})


if __name__ == "__main__":
    raise SystemExit(main())
