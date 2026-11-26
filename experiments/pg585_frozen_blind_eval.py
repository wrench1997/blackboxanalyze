"""Pre-registered, frozen, local-only package-pair discrimination audit.

The model receives anonymous graphs and family_id=0.  Identity and behavioral
receipts are used only to select and score evaluator-side cases.  No training,
package execution, network request, or cached graph fallback is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.behavior_witness_schema import canonical_sha256
from app.behavior_label_oracle import build_source_slice
from app.anonymous_logic_projection import build_logic_graph

PROTOCOL = ROOT / "research/pg585_frozen_blind_protocol_v1.json"
REPORT = ROOT / "research/pg585_frozen_blind_report_v1.json"
INPUTS = {
    "checkpoint": ROOT / "research/pg584_checkpoint_v12_5of5_clean_sweep.pt",
    "behavior_report": ROOT / "research/pg584_independent_behavior_v3.json",
    "source_pair_manifest": ROOT / "research/pg580_g1b_pairs_v1.json",
    "v12_dataset_manifest": ROOT / "research/pg584_quad_ir_training_dataset_v12.json",
    "model_code": ROOT / "app/logic_pair_model.py",
    "projection_code": ROOT / "app/anonymous_logic_projection.py",
    "source_slice_code": ROOT / "app/behavior_label_oracle.py",
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_tree_hash(base: Path) -> str:
    root = base.resolve(strict=True)
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            if not path.resolve().is_relative_to(root):
                raise ValueError("source_symlink_escape")
            rows.append((path.relative_to(root).as_posix(), file_hash(path)))
    return canonical_sha256(rows)


def frozen_case_index(protocol: dict, behavior: dict, manifest: dict, v12: dict) -> list[tuple[str, dict, dict]]:
    """Validate selection without reading a single model score."""
    train_or_selected = {row["oversample_key"] for row in v12["pairs"]}
    verified = {row["pair_id"]: row for row in behavior["rows"] if row["status"] == "behavior_verified"}
    expected = sorted(set(verified) - train_or_selected)
    locked = sorted(protocol["pair_ids"])
    if locked != expected or len(locked) != protocol["locked_denominator"]:
        raise ValueError("preregistered_case_set_drift")
    source_pairs = {}
    for row in manifest["pairs"]:
        key = f'{row["cve_id"]}::{row["package"]}'
        if key in source_pairs:
            raise ValueError("duplicate_source_pair_identity")
        source_pairs[key] = row
    if any(key not in source_pairs for key in locked):
        raise ValueError("preregistered_source_pair_missing")
    return [(key, verified[key], source_pairs[key]) for key in protocol["pair_ids"]]


def _source_root(relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("source_path_missing")
    path = (ROOT / relative).resolve(strict=True)
    if not path.is_relative_to(ROOT) or not path.is_dir():
        raise ValueError("source_outside_workspace_or_not_directory")
    return path


def _build_side(source_root: Path) -> tuple[object, dict]:
    sliced = build_source_slice(source_root)
    graph = build_logic_graph(
        sliced.files, contract="task:logic_pair_v1", max_nodes=4096,
        max_source_bytes=500000,
    )
    return graph, {
        "slice_sha256": sliced.source_hash,
        "slice_method": sliced.method,
        "slice_files": sliced.file_count,
        "slice_bytes": sliced.total_bytes,
        "graph_nodes": len(graph.texts),
        "graph_edges": len(graph.edges),
    }


def _score(model, vulnerable, fixed) -> dict:
    import torch

    with torch.inference_mode():
        pair_v, pair_f = model.forward_pair(vulnerable, fixed, family_id=0)
        single_v = model.forward(vulnerable, family_id=0)
        single_f = model.forward(fixed, family_id=0)

    def probability(output: dict) -> float:
        return float(torch.sigmoid(output["logic_logit"]).item())

    pv, pf = probability(pair_v), probability(pair_f)
    sv, sf = probability(single_v), probability(single_f)
    return {
        "pair_vulnerable_score": pv,
        "pair_fixed_score": pf,
        "single_vulnerable_score": sv,
        "single_fixed_score": sf,
        "pair_direction": pv > pf,
        "pair_strict": pv >= 0.70 and pf <= 0.30,
        "single_two_side_strict": sv >= 0.70 and sf <= 0.30,
        "single_vulnerable_detected": sv >= 0.50,
        "single_fixed_clean": sf < 0.50,
    }


def run(*, device_name: str = "cpu", preflight_only: bool = False) -> dict:
    started = time.monotonic()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    for name, path in INPUTS.items():
        if file_hash(path) != protocol["frozen_inputs_sha256"][name]:
            raise ValueError(f"frozen_input_hash_drift:{name}")
    behavior = json.loads(INPUTS["behavior_report"].read_text(encoding="utf-8"))
    manifest = json.loads(INPUTS["source_pair_manifest"].read_text(encoding="utf-8"))
    v12 = json.loads(INPUTS["v12_dataset_manifest"].read_text(encoding="utf-8"))
    cases = frozen_case_index(protocol, behavior, manifest, v12)

    model = None
    torch = None
    if not preflight_only:
        import torch as torch_module
        from app.logic_pair_model import LogicPairModelV4

        torch = torch_module
        if device_name == "cuda:0" and not torch.cuda.is_available():
            raise ValueError("cuda_requested_but_unavailable")
        checkpoint = torch.load(INPUTS["checkpoint"], map_location="cpu", weights_only=True)
        config = {k: v for k, v in checkpoint["config"].items() if k != "version"}
        model = LogicPairModelV4(**config).to(device_name)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()

    rows = []
    for index, (pair_id, receipt, source) in enumerate(cases, 1):
        print(f"[PG-585] {index}/{len(cases)} source preflight", flush=True)
        row = {"pair_id": pair_id, "behavior_status": receipt["status"],
               "behavior_evidence_sha256": receipt["evidence_sha256"],
               "source_status": "unverified", "evaluation_status": "not_evaluated"}
        try:
            receipt_body = {k: v for k, v in receipt.items() if k != "evidence_sha256"}
            if canonical_sha256(receipt_body) != receipt["evidence_sha256"]:
                raise ValueError("behavior_evidence_hash_mismatch")
            roots = {}
            problems = []
            for side, path_key in (("vulnerable", "vuln_path"), ("fixed", "fixed_path")):
                try:
                    root = _source_root(source[path_key])
                    actual = source_tree_hash(root)
                    if actual != receipt["sides"][side]["source_tree_sha256"]:
                        raise ValueError("behavior_receipt_source_hash_mismatch")
                    roots[side] = root
                    row[side + "_source"] = {"source_tree_sha256": actual, "source_integrity": "verified"}
                except Exception as error:
                    problems.append(f"{side}:source:{type(error).__name__}:{str(error)[:100]}")
            if problems:
                raise ValueError(";".join(problems))
            graphs = {}
            for side in ("vulnerable", "fixed"):
                try:
                    graphs[side], details = _build_side(roots[side])
                    row[side + "_source"].update(details)
                    row[side + "_source"]["projection"] = "verified"
                except Exception as error:
                    row[side + "_source"]["projection"] = "failed"
                    problems.append(f"{side}:projection:{type(error).__name__}:{str(error)[:100]}")
            if problems:
                raise ValueError(";".join(problems))
            gv, gf = graphs["vulnerable"], graphs["fixed"]
            forbidden = (pair_id.split("::")[0].lower(), source["package"].lower())
            if any(any(term.encode() in raw.lower() for term in forbidden) for raw in gv.texts + gf.texts):
                raise ValueError("model_context_identity_leak")
            row["source_status"] = "verified_and_projected"
            if preflight_only:
                row["evaluation_status"] = "preflight_only"
            else:
                row["scores"] = _score(model, gv, gf)
                row["evaluation_status"] = "scored"
        except Exception as error:
            row["evaluation_status"] = "blocked"
            row["failure"] = f"{type(error).__name__}:{str(error)[:350]}"
        rows.append(row)
        del row
        if torch is not None and device_name == "cuda:0":
            torch.cuda.empty_cache()

    denominator = len(cases)
    scored = [row for row in rows if row["evaluation_status"] == "scored"]
    totals = {key: sum(bool(row["scores"][key]) for row in scored)
              for key in ("pair_direction", "pair_strict", "single_two_side_strict",
                          "single_vulnerable_detected", "single_fixed_clean")}
    coverage = sum(row["source_status"] == "verified_and_projected" for row in rows)
    verified_sides = sum(
        row.get(side, {}).get("source_integrity") == "verified"
        for row in rows for side in ("vulnerable_source", "fixed_source")
    )
    passed_larger_study_gate = (
        not preflight_only and coverage == denominator
        and totals["pair_direction"] >= 8 and totals["single_two_side_strict"] >= 7
    )
    report = {
        "experiment_id": protocol["experiment_id"],
        "schema": "pg585-frozen-blind-report-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "diagnostic_pass_only" if passed_larger_study_gate else (
            "blocked_source_projection" if coverage < denominator else
            "preflight_only" if preflight_only else "blocked_capability"),
        "protocol_sha256": file_hash(PROTOCOL),
        "frozen_inputs_sha256": protocol["frozen_inputs_sha256"],
        "device": device_name if not preflight_only else "not_used",
        "training_started": False,
        "thresholds": {"positive": 0.70, "negative": 0.30, "ordinary": 0.50},
        "locked_denominator": denominator,
        "source_verified_sides": verified_sides,
        "projected": coverage,
        "scored": len(scored),
        "neural_model_used": not preflight_only,
        "metrics_counts_over_locked_denominator": totals if scored else {key: None for key in totals},
        "metrics_not_evaluated": not scored,
        "larger_blind_study_gate": passed_larger_study_gate,
        "promotion_allowed": False,
        "cve_claim_allowed": False,
        "network_access": False,
        "db_persistence": "not_attempted_local_docker_unavailable",
        "persistence_gate": False,
        "frontend_contract_required": True,
        "frontend_contract": {
            "contract_version": "ui-research-v1",
            "display_route": "/ops",
            "ledger_api": "/api/research/ledger",
            "projection": {"backend": "app/research_ops.py", "frontend": "web/index.html"},
            "stage_ids": ["source", "ast", "cfg", "dfg", "cpg", "memory", "decision"],
            "metric_keys": ["completed_runs", "expected_runs", "evidence_sha256", "status"],
            "status_mapping": ["blocked_source_projection", "blocked_capability", "blocked_frontend_visibility"],
            "architecture_graph": True,
            "evidence_hash": True,
            "refresh_seconds": 5,
            "privacy": {key: False for key in (
                "raw_source", "raw_response", "raw_payload", "evaluator_answer",
                "credentials", "external_target")},
            "progress_fields": ["completed_runs", "expected_runs"],
        },
        "completed_runs": len(rows),
        "expected_runs": denominator,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "rows": rows,
    }
    report["report_sha256"] = canonical_sha256(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    report = run(device_name=args.device, preflight_only=args.preflight_only)
    output = REPORT.with_name("pg585_frozen_blind_preflight_v1.json") if args.preflight_only else REPORT
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.preflight_only and report["status"] == "blocked_source_projection":
        # A failed source gate is itself the final result: never load the model
        # or turn parser coverage into an accuracy number.
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "status", "locked_denominator", "projected", "scored",
        "metrics_counts_over_locked_denominator", "report_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
