"""One fresh-process CPU forward for the frozen v33 source candidate."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "research" / "website_hybrid_plan_execution_v1"
V21 = P / "relation_consumer_v21"
V32 = P / "whole_goal_value_conditioned_v32"
RECEIPT_SCHEMA = "bba-v33-source-candidate-forward-receipt-v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _emit(value: dict, status: int = 0) -> int:
    sys.stdout.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return status


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("pinned_module_unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    started = time.perf_counter()
    try:
        request = json.loads(sys.stdin.read())
        if request.get("schema") != "bba-v33-source-candidate-forward-request-v1":
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "request_schema_mismatch"})
        nonce = request.get("request_nonce")
        if not isinstance(nonce, str) or len(nonce) != 32 or any(ch not in "0123456789abcdef" for ch in nonce):
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "request_nonce_invalid"})
        from app.cpg_diagnostic import normalize_source_files
        files = normalize_source_files(request.get("files", {}))
        files = {path: source for path, source in files.items()
                 if path.lower().endswith((".js", ".mjs", ".cjs"))}
        if not files or len(files) > 32 or sum(len(src.encode("utf-8")) for src in files.values()) > 1_048_576:
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "source_bundle_out_of_bounds"})

        from app.v33_source_candidate_runtime import BINDING_PLAN, validated_binding
        binding, reason = validated_binding()
        if binding is None:
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": reason or "candidate_binding_unavailable"})
        expected = {
            "expected_checkpoint_sha256": binding["checkpoint_sha256"],
            "expected_training_receipt_sha256": binding["training_receipt_sha256"],
            "expected_training_run_receipt_sha256": binding["training_run_receipt_sha256"],
            "expected_binding_plan_sha256": binding["binding_sha256"],
            "expected_binding_file_sha256": binding["binding_file_sha256"],
        }
        if any(request.get(key) != value for key, value in expected.items()):
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "parent_binding_changed"})
        envelope = request.get("observation_envelope_sha256")
        if envelope is not None and (not isinstance(envelope, str) or len(envelope) != 64
                                     or any(ch not in "0123456789abcdef" for ch in envelope.lower())):
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "observation_envelope_hash_invalid"})
        source_binding_state = request.get("source_binding_state")
        if source_binding_state not in {"source_attested", "caller_supplied_unattested", "not_verified"}:
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "source_binding_state_invalid"})

        code_path = binding["model_code_path"]
        sys.path[:0] = [str(V21), str(code_path.parent), str(V32), str(ROOT)]
        # The new_relations module uses the v21 legacy builder plus the v32
        # return/member overlay. Load it explicitly before the model module so
        # both graph construction and the model's legacy projection are pinned.
        sys.modules.pop("relations", None)
        sys.modules.pop("new_relations", None)
        _load_module("new_relations", V32 / "new_relations.py")
        model_module = _load_module("bba_v33_candidate_model", code_path)
        from app.audit_entry_occurrence_model import model_projection
        from app.audit_runtime_contract import digest
        from new_relations import build
        ARCHITECTURE = model_module.ARCHITECTURE
        ReturnReadModel = model_module.ReturnReadModel

        if ARCHITECTURE != "entry_binding_call_aligned_value_readout_v33":
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "architecture_identity_mismatch"})
        graph = model_projection(build(files))
        input_digest = digest({
            "texts": [token.decode("utf-8") for token in graph.texts],
            "stats": graph.projection_stats,
            "edges": graph.edges,
            "scopes": graph.scopes,
            "pointers": graph.pointers,
        })
        source_rows = [
            {"path": path, "bytes": len(source.encode("utf-8")), "sha256": _sha(source.encode("utf-8"))}
            for path, source in files.items()
        ]
        checkpoint = __import__("torch").load(binding["checkpoint_path"], map_location="cpu", weights_only=True)
        config = dict(checkpoint["config"])
        config.pop("version", None)
        model = ReturnReadModel(**config)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        calls = [0]
        hook = model.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
        try:
            import torch
            torch.set_num_threads(2)
            with torch.inference_mode():
                output = model(graph)
        finally:
            hook.remove()
        logit = output.get("logic_logit")
        if not torch.is_tensor(logit) or logit.numel() != 1 or not torch.isfinite(logit).all() or calls[0] != 1:
            return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "forward_contract_invalid",
                          "model_invoked": calls[0] > 0, "forward_count": calls[0]})
        contexts = output.get("value_selection_contexts")
        pairs = output.get("value_selection_pairs")
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "status": "passed_candidate_forward",
            "request_nonce": nonce,
            "model_id": "v33-active-value-selection-candidate",
            "architecture": ARCHITECTURE,
            "model_invoked": True,
            "forward_count": calls[0],
            "device": "cpu",
            "checkpoint_sha256": binding["checkpoint_sha256"],
            "training_receipt_sha256": binding["training_receipt_sha256"],
            "training_run_receipt_sha256": binding["training_run_receipt_sha256"],
            "binding_sha256": binding["binding_sha256"],
            "binding_file_sha256": binding["binding_file_sha256"],
            "observation_envelope_sha256": envelope,
            "source_binding_state": source_binding_state,
            "input_contract": "source_scope_entry_v9_return_read",
            "input_sha256": input_digest,
            "input_shape": {
                "source_files": len(files),
                "original_ast_nodes": len(graph.texts),
                "bound_occurrences": len(graph.projection_stats["source_binding_overlay"]["nodes"]),
                "return_read_edges": len(graph.projection_stats["return_read_overlay"]["edges"]),
                "value_selection_contexts": contexts,
                "value_selection_pairs": pairs,
            },
            "source_files": source_rows,
            "source_raw_returned": False,
            "target_code_executed": False,
            "network_access": False,
            "candidate_score": float(torch.sigmoid(logit).item()),
            "score_interpretation": "unvalidated_candidate_score_not_a_finding",
            "finding_status": "candidate_only",
            "oracle_confirmation_required": True,
            "actionable": False,
            "execution_granted": False,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
        }
        receipt["output_sha256"] = _sha(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode())
        return _emit(receipt)
    except Exception as exc:
        # Source text and exception messages are never returned or persisted.
        return _emit({"schema": RECEIPT_SCHEMA, "status": "blocked", "reason": "worker_exception",
                      "error_type": type(exc).__name__})


if __name__ == "__main__":
    raise SystemExit(main())
