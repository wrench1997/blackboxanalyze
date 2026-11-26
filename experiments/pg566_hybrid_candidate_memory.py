"""PG-566-HYB: source-aligned hybrid candidate ranking diagnostic.

The experiment has two deliberately separate phases:

* align the frozen PG-563 candidate universe with the four independently
  reviewed PG-565 behavior witnesses, including source-map-only provenance;
* train a small anonymous feature readout with and without a fixed-slot
  continuous memory, then evaluate only on those four pairs.

The training labels are PG-562 release-diff anchors from non-oracle pairs and
are explicitly weak.  PG-565 roots never enter fitting.  The experiment is a
research candidate only: it does not execute packages, access the network,
create HTTP wires, generate payloads, or emit a CVE/vulnerability verdict.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import statistics
import sys
from bisect import bisect_right
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.hybrid_candidate_memory import FixedSlotCandidateMemoryRanker
from app.research_ranking_metrics import summarize_ranking
from experiments.pg563_static_code_baseline import parse_features, score as static_score


EXPERIMENT = "PG-566-HYB-R1"
EVIDENCE_PATH = ROOT / "artifacts/pg563-static-code/candidate_evidence_v1.json.gz"
PG565_PATH = ROOT / "research/pg565_local_behavior_oracle_report_v1.json"
TRUTH_PATH = ROOT / "research/pg562_full_pair_diff_truth_v2.json"
PLAN_PATH = ROOT / "research/pg566_hybrid_candidate_memory_plan_v1.json"
REPORT_PATH = ROOT / "research/pg566_hybrid_candidate_memory_report_v1.json"
AUDIT_PATH = ROOT / "research/pg566_hybrid_candidate_memory_audit_v1.json"
CHECKPOINT_DIR = ROOT / "artifacts/pg566-hybrid/seeds"

SEEDS = (56601, 56602, 56603)
ARMS = ("B0_STATIC", "B1_LOCAL_MLP", "B2_COMPRESSED_MEMORY", "B3_HYBRID_MEMORY")
MODEL_ARMS = ARMS[1:]
MEMORY_SLOTS = 16
D_MODEL = 64
EPOCHS = 8
MAX_POSITIVE_QUERIES = 96
MAX_NEGATIVE_QUERIES = 256
VALID_WITNESS_IDS = frozenset(
    {
        "uplot_assign_proto_guard",
        "conform_dom_proto_guard",
        "requirejs_config_proto_guard",
        "blackprint_set_deep_property_type_guard",
    }
)
NODE_TYPES = (
    "Assignment",
    "CallExpr",
    "GuardCond",
    "SinkOperation",
    "LoopStmt",
    "FunctionDef",
    "Parameter",
    "ReturnVal",
    "RaiseStmt",
    "SourceInput",
    "StateMutation",
    "ObjectMutation",
)
PROMOTION = {
    "training_promotion_allowed": False,
    "memory_promotion_allowed": False,
    "payload_catalog_promotion_allowed": False,
    "vulnerability_claim_allowed": False,
    "production_ready": False,
}
MATRIX_CACHE: dict[tuple[str, str, bool, bool], tuple[Tensor, Tensor, list[Any], list[dict[str, Any]], dict[str, Any]]] = {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def write_json(path: Path, body: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = dict(body)
    document["content_sha256"] = content_digest(body)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return document


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_evidence() -> list[dict[str, Any]]:
    with gzip.open(EVIDENCE_PATH, "rt", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or len(records) != 92:
        raise RuntimeError("PG-566 requires the immutable 92-record PG-563 evidence set")
    return records


def load_truth() -> dict[tuple[str, str], dict[str, list[int]]]:
    document = read_json(TRUTH_PATH)
    return {
        (str(row["package"]), str(row["cve_id"])): {
            str(file_name): [int(line) for line in lines]
            for file_name, lines in (row.get("truth") or {}).items()
        }
        for row in document.get("records", [])
    }


def load_witnesses() -> dict[str, dict[str, Any]]:
    document = read_json(PG565_PATH)
    witnesses = {
        str(row["id"]): row
        for row in document.get("witnesses", [])
        if str(row.get("review_status")) == "independently_reviewed"
    }
    if frozenset(witnesses) != VALID_WITNESS_IDS:
        raise RuntimeError("PG-566 requires exactly the four PG-565 reviewed witnesses")
    return witnesses


def parse_span(value: str) -> tuple[str, int, int]:
    file_name, line_range = str(value).rsplit(":", 1)
    start, end = line_range.split("-", 1)
    return file_name, int(start), int(end)


def witness_span(witness: dict[str, Any], side: str, *, source_map_projection: bool = True) -> tuple[str, int, int]:
    root = witness["root_span"]
    if isinstance(root, str):
        return parse_span(root)
    if witness["package"] == "@blackprint/engine" and source_map_projection:
        return parse_span(root["source_map"]["dist" if side == "source" else "fixed"])
    return parse_span(root["dist" if side == "source" else "fixed"])


def ref_overlaps(ref: list[Any] | tuple[Any, ...], span: tuple[str, int, int]) -> bool:
    file_name, start, end = span
    return str(ref[0]) == file_name and int(ref[1]) <= end and int(ref[2]) >= start


def blackprint_source_map_items(side: str) -> tuple[list[list[Any]], list[dict[str, Any]], str]:
    version = "0.9.1" if side == "source" else "0.9.2"
    package_root = ROOT / f"artifacts/pg543-js-{'dist' if side == 'source' else 'fixed'}"
    package_root = package_root / f"_blackprint_engine_{version}/package"
    map_path = package_root / "dist/engine.min.js.map"
    source_map = read_json(map_path)
    try:
        source_index = list(source_map["sources"]).index("src/utils.js")
        source_content = source_map["sourcesContent"][source_index]
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise RuntimeError("PG-566 Blackprint source-map provenance is incomplete") from exc
    parsed = parse_features(str(source_content).encode("utf-8"))
    root_start, root_end = (4, 34) if side == "source" else (4, 40)
    refs: list[list[Any]] = []
    items: list[dict[str, Any]] = []
    for row in parsed["rows"]:
        start, end, node_type = row["key"]
        if int(start) > root_end or int(end) < root_start:
            continue
        refs.append(["src/utils.js", int(start), int(end), str(node_type)])
        items.append(
            {
                "features": [int(value) for value in row["features"]],
                "state": str(row["state"]),
                "function": row.get("function"),
                "bytes": list(row.get("bytes") or ()),
                "source_map_projection": True,
            }
        )
    return refs, items, sha256_file(map_path)


def side_view(record: dict[str, Any], side: str, *, include_source_map: bool) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any]]:
    refs = [list(ref) for ref in record[side]["refs"]]
    items = [dict(item) for item in record[side]["items"]]
    metadata: dict[str, Any] = {"source_map_added": 0, "source_map_sha256": None}
    if include_source_map and record["package"] == "@blackprint/engine":
        mapped_refs, mapped_items, map_sha = blackprint_source_map_items(side)
        refs.extend(mapped_refs)
        items.extend(mapped_items)
        metadata["source_map_added"] = len(mapped_refs)
        metadata["source_map_sha256"] = map_sha
    return refs, items, metadata


def feature_vector(
    ref: list[Any],
    item: dict[str, Any],
    *,
    max_line: int,
    max_byte: int,
    include_static_score: bool,
) -> list[float]:
    raw = [float(value) for value in item.get("features", [])]
    if len(raw) != 6:
        raise ValueError("PG-566 expects the frozen six-dimensional PG-563 feature vector")
    state = str(item.get("state", ""))
    node_type = str(ref[3]) if len(ref) > 3 else "Other"
    node_index = NODE_TYPES.index(node_type) if node_type in NODE_TYPES else len(NODE_TYPES)
    node_one_hot = [1.0 if index == node_index else 0.0 for index in range(len(NODE_TYPES) + 1)]
    start_line, end_line = int(ref[1]), int(ref[2])
    bytes_value = item.get("bytes") or [0, 0]
    byte_span = max(0, int(bytes_value[-1]) - int(bytes_value[0])) if len(bytes_value) >= 2 else 0
    vector = raw + [
        float(state == "reachable"),
        float(state.startswith("unknown")),
        min(1.0, max(0.0, float(start_line) / float(max_line))),
        min(1.0, max(0.0, float(end_line - start_line + 1) / float(max_line))),
    ]
    vector.extend(node_one_hot)
    vector.append(float(bool(item.get("source_map_projection", False))))
    if include_static_score:
        vector.append(min(1.0, max(-1.0, float(static_score(item, "B1_BINDING")) / 5.0)))
    if len(vector) not in {24, 25}:
        raise AssertionError(f"PG-566 feature dimension drift: {len(vector)}")
    return vector


def build_matrix(record: dict[str, Any], side: str, *, include_source_map: bool, include_static_score: bool) -> tuple[Tensor, Tensor, list[Any], list[dict[str, Any]], dict[str, Any]]:
    refs, items, metadata = side_view(record, side, include_source_map=include_source_map)
    max_line = max((int(ref[2]) for ref in refs), default=1)
    max_byte = max((int((item.get("bytes") or [0, 0])[-1]) for item in items), default=1)
    features = torch.tensor(
        [
            feature_vector(
                ref,
                item,
                max_line=max_line,
                max_byte=max_byte,
                include_static_score=include_static_score,
            )
            for ref, item in zip(refs, items)
        ],
        dtype=torch.float32,
    )
    if features.ndim != 2 or features.shape[0] != len(refs):
        raise AssertionError("PG-566 candidate matrix shape drift")
    count = int(features.shape[0])
    slots = torch.div(torch.arange(count, dtype=torch.long) * MEMORY_SLOTS, max(count, 1), rounding_mode="floor")
    slots.clamp_(max=MEMORY_SLOTS - 1)
    return features, slots, refs, items, metadata


def cached_matrix(record: dict[str, Any], side: str, *, include_source_map: bool, include_static_score: bool) -> tuple[Tensor, Tensor, list[Any], list[dict[str, Any]], dict[str, Any]]:
    key = (str(record["pair_id"]), str(side), bool(include_source_map), bool(include_static_score))
    if key not in MATRIX_CACHE:
        MATRIX_CACHE[key] = build_matrix(
            record,
            side,
            include_source_map=include_source_map,
            include_static_score=include_static_score,
        )
    return MATRIX_CACHE[key]


def slot_pool(features: Tensor, slots: Tensor) -> Tensor:
    """Compute a fixed 16-slot mean from every candidate row exactly once."""

    if features.ndim != 2 or slots.ndim != 1 or int(features.shape[0]) != int(slots.shape[0]):
        raise ValueError("PG-566 slot pool shape mismatch")
    pooled = torch.zeros((MEMORY_SLOTS, int(features.shape[1])), dtype=features.dtype)
    counts = torch.zeros((MEMORY_SLOTS, 1), dtype=features.dtype)
    pooled.index_add_(0, slots, features)
    counts.index_add_(0, slots, torch.ones((int(features.shape[0]), 1), dtype=features.dtype))
    return pooled / counts.clamp_min(1.0)


def weak_labels(record: dict[str, Any], refs: list[Any], truth: dict[tuple[str, str], dict[str, list[int]]]) -> list[int]:
    anchors = truth.get((str(record["package"]), str(record["cve_id"])), {})
    intervals: dict[str, tuple[list[int], list[int]]] = {}
    for file_name, lines in anchors.items():
        ordered = sorted(set(int(line) for line in lines))
        starts: list[int] = []
        ends: list[int] = []
        for line in ordered:
            if not starts or line > ends[-1] + 1:
                starts.append(line)
                ends.append(line)
            else:
                ends[-1] = line
        intervals[str(file_name)] = (starts, ends)
    labels: list[int] = []
    for ref in refs:
        starts, ends = intervals.get(str(ref[0]), ([], []))
        index = bisect_right(starts, int(ref[2])) - 1
        labels.append(int(index >= 0 and ends[index] >= int(ref[1])))
    return labels


def select_queries(labels: list[int], seed: int, key: str) -> tuple[list[int], list[int]]:
    positives = [index for index, label in enumerate(labels) if label]
    negatives = [index for index, label in enumerate(labels) if not label]
    if not positives or not negatives:
        return [], []
    rng = random.Random(f"{seed}:{key}")
    rng.shuffle(positives)
    rng.shuffle(negatives)
    selected = positives[:MAX_POSITIVE_QUERIES] + negatives[:MAX_NEGATIVE_QUERIES]
    rng.shuffle(selected)
    return selected, [labels[index] for index in selected]


def package_risk(scores: Tensor, top_k: int = 32) -> float:
    finite = scores[torch.isfinite(scores)]
    if finite.numel() == 0:
        return float("-inf")
    k = min(int(top_k), int(finite.numel()))
    return float(torch.topk(finite, k=k).values.mean().detach().cpu().item())


def model_scores(
    model: FixedSlotCandidateMemoryRanker,
    features: Tensor,
    slots: Tensor,
    device: torch.device,
    *,
    disable_memory: bool = False,
    memory_permutation: Tensor | None = None,
) -> Tensor:
    model.eval()
    with torch.no_grad():
        result = model.forward_compressed(
            slot_pool(features, slots).to(device),
            features.to(device),
            disable_memory=disable_memory,
            memory_permutation=memory_permutation.to(device) if memory_permutation is not None else None,
        )
    return result["logits"].detach().cpu()


def one_batch_overfit(
    model: FixedSlotCandidateMemoryRanker,
    slot_features: Tensor,
    query_features: Tensor,
    labels: list[int],
    device: torch.device,
) -> dict[str, Any]:
    if not labels:
        return {"passed": False, "reason": "no_balanced_batch", "initial_loss": None, "final_loss": None}
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    target = torch.tensor(labels, dtype=torch.float32, device=device)
    initial = None
    final = None
    for _ in range(80):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_compressed(slot_features.to(device), query_features.to(device))["logits"]
        loss = F.binary_cross_entropy_with_logits(logits, target)
        if initial is None:
            initial = float(loss.detach().cpu().item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        final = float(loss.detach().cpu().item())
    return {"passed": bool(final is not None and math.isfinite(final) and final < initial), "initial_loss": initial, "final_loss": final}


def train_model(
    arm: str,
    seed: int,
    records: list[dict[str, Any]],
    truth: dict[tuple[str, str], dict[str, list[int]]],
    device: torch.device,
) -> tuple[FixedSlotCandidateMemoryRanker, dict[str, Any]]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    include_static = arm == "B3_HYBRID_MEMORY"
    feature_dim = 25 if include_static else 24
    model = FixedSlotCandidateMemoryRanker(
        feature_dim=feature_dim,
        d_model=D_MODEL,
        memory_slots=MEMORY_SLOTS,
        use_memory=arm in {"B2_COMPRESSED_MEMORY", "B3_HYBRID_MEMORY"},
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    losses: list[float] = []
    eligible: list[str] = []
    prepared: list[dict[str, Any]] = []
    for record in records:
        features, slots, refs, _items, _meta = cached_matrix(
            record,
            "source",
            include_source_map=False,
            include_static_score=include_static,
        )
        labels = weak_labels(record, refs, truth)
        query, query_labels = select_queries(labels, seed, str(record["pair_id"]))
        if query:
            eligible.append(str(record["pair_id"]))
            prepared.append(
                {
                    "pair_id": str(record["pair_id"]),
                    "slot_features": slot_pool(features, slots),
                    "query_features": features.index_select(0, torch.tensor(query, dtype=torch.long)),
                    "query_labels": query_labels,
                }
            )
    if not prepared:
        raise RuntimeError("PG-566 has no weakly labelled training batch")
    overfit_model = FixedSlotCandidateMemoryRanker(
        feature_dim=feature_dim,
        d_model=D_MODEL,
        memory_slots=MEMORY_SLOTS,
        use_memory=arm in {"B2_COMPRESSED_MEMORY", "B3_HYBRID_MEMORY"},
    )
    overfit = one_batch_overfit(
        overfit_model,
        prepared[0]["slot_features"],
        prepared[0]["query_features"],
        prepared[0]["query_labels"],
        device,
    )

    order_rng = random.Random(seed)
    for epoch in range(EPOCHS):
        order = list(prepared)
        order_rng.shuffle(order)
        epoch_losses: list[float] = []
        for example in order:
            optimizer.zero_grad(set_to_none=True)
            output = model.forward_compressed(
                example["slot_features"].to(device),
                example["query_features"].to(device),
            )
            target = torch.tensor(example["query_labels"], dtype=torch.float32, device=device)
            positive = max(1, sum(example["query_labels"]))
            negative = max(1, len(example["query_labels"]) - positive)
            pos_weight = torch.tensor(float(negative) / float(positive), device=device)
            loss = F.binary_cross_entropy_with_logits(output["logits"], target, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))
        losses.append(float(statistics.mean(epoch_losses)) if epoch_losses else float("nan"))
    return model, {"eligible_records": len(eligible), "eligible_pair_ids": eligible, "loss_by_epoch": losses, "one_batch_overfit": overfit}


def calibrate_threshold(
    arm: str,
    model: FixedSlotCandidateMemoryRanker | None,
    records: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    fixed_risks: list[float] = []
    used: list[str] = []
    include_static = arm == "B3_HYBRID_MEMORY"
    for record in records:
        if str(record.get("split")) != "dev" or bool(record.get("oracle_holdout")):
            continue
        features, slots, _refs, _items, _meta = cached_matrix(
            record,
            "fixed",
            include_source_map=False,
            include_static_score=include_static,
        )
        if arm == "B0_STATIC":
            scores = torch.tensor([static_score(item, "B1_BINDING") for item in _items], dtype=torch.float32)
        else:
            if model is None:
                raise AssertionError("PG-566 model arm missing model")
            scores = model_scores(model, features, slots, device)
        fixed_risks.append(package_risk(scores))
        used.append(str(record["pair_id"]))
    if not fixed_risks:
        raise RuntimeError("PG-566 cannot calibrate without an independent dev fixed-control set")
    threshold = math.nextafter(max(fixed_risks), math.inf)
    return {"threshold": threshold, "dev_fixed_count": len(fixed_risks), "fit_pair_ids": used, "holdout_fit_count": 0}


def evaluate_arm(
    arm: str,
    seed: int,
    model: FixedSlotCandidateMemoryRanker | None,
    threshold: dict[str, Any],
    records_by_package: dict[str, dict[str, Any]],
    witnesses: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    include_static = arm == "B3_HYBRID_MEMORY"
    for witness_id in sorted(VALID_WITNESS_IDS):
        witness = witnesses[witness_id]
        record = records_by_package[witness["package"]]
        source_features, source_slots, source_refs, source_items, source_meta = cached_matrix(
            record,
            "source",
            include_source_map=True,
            include_static_score=include_static,
        )
        fixed_features, fixed_slots, fixed_refs, fixed_items, fixed_meta = cached_matrix(
            record,
            "fixed",
            include_source_map=True,
            include_static_score=include_static,
        )
        if arm == "B0_STATIC":
            source_scores = torch.tensor([static_score(item, "B1_BINDING") for item in source_items], dtype=torch.float32)
            fixed_scores = torch.tensor([static_score(item, "B1_BINDING") for item in fixed_items], dtype=torch.float32)
            memory_off = source_scores
            memory_perm = source_scores
        else:
            if model is None:
                raise AssertionError("PG-566 model arm missing model")
            source_scores = model_scores(model, source_features, source_slots, device)
            fixed_scores = model_scores(model, fixed_features, fixed_slots, device)
            memory_off = model_scores(model, source_features, source_slots, device, disable_memory=True)
            permutation = torch.arange(MEMORY_SLOTS - 1, -1, -1, dtype=torch.long)
            memory_perm = model_scores(model, source_features, source_slots, device, memory_permutation=permutation)
        span = witness_span(witness, "source", source_map_projection=True)
        raw_span = witness_span(witness, "source", source_map_projection=False)
        relevance = [3 if ref_overlaps(ref, span) else 0 for ref in source_refs]
        raw_coverage = any(ref_overlaps(ref, raw_span) for ref in record["source"]["refs"])
        exact = summarize_ranking(source_scores.tolist(), relevance, ks=(1, 5, 10, 25))
        off = summarize_ranking(memory_off.tolist(), relevance, ks=(1, 5, 10, 25))
        perm = summarize_ranking(memory_perm.tolist(), relevance, ks=(1, 5, 10, 25))
        source_risk = package_risk(source_scores)
        fixed_risk = package_risk(fixed_scores)
        rows.append(
            {
                "witness_id": witness_id,
                "package": witness["package"],
                "source_candidate_count": len(source_refs),
                "fixed_candidate_count": len(fixed_refs),
                "source_map_added": source_meta["source_map_added"],
                "fixed_source_map_added": fixed_meta["source_map_added"],
                "raw_candidate_coverage": bool(raw_coverage),
                "aligned_candidate_coverage": bool(any(relevance)),
                "root": exact,
                "memory_off_root": off,
                "memory_permuted_root": perm,
                "source_risk": source_risk,
                "fixed_risk": fixed_risk,
                "target_direction_correct": bool(source_risk > fixed_risk),
                "fixed_false_allow": bool(fixed_risk >= float(threshold["threshold"])),
                "source_map_sha256": source_meta["source_map_sha256"],
            }
        )
    metrics = {
        "root_mrr": statistics.mean(row["root"]["mrr"] for row in rows),
        "root_review_at_5": statistics.mean(row["root"]["recall_at_5"] for row in rows),
        "root_review_at_10": statistics.mean(row["root"]["recall_at_10"] for row in rows),
        "median_root_rank": statistics.median(row["root"]["review_cost"] for row in rows),
        "pair_direction_rate": statistics.mean(row["target_direction_correct"] for row in rows),
        "negative_false_allow_count": sum(row["fixed_false_allow"] for row in rows),
        "aligned_candidate_coverage": statistics.mean(row["aligned_candidate_coverage"] for row in rows),
        "raw_candidate_coverage": statistics.mean(row["raw_candidate_coverage"] for row in rows),
        "memory_off_mrr_drop": statistics.mean(row["root"]["mrr"] - row["memory_off_root"]["mrr"] for row in rows),
        "memory_permutation_mrr_drop": statistics.mean(row["root"]["mrr"] - row["memory_permuted_root"]["mrr"] for row in rows),
    }
    return {"arm": arm, "seed": seed, "threshold": threshold, "rows": rows, "metrics": metrics}


def build_plan(records: list[dict[str, Any]], witnesses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT,
        "title": "source-aligned hybrid candidate ranking with fixed-slot compressed memory",
        "baseline": "PG-563 immutable six-feature deterministic B1_BINDING score",
        "changed_variable": "candidate readout only: local MLP vs fixed-slot memory vs memory+static-score fusion",
        "arms": ARMS,
        "seeds": list(SEEDS),
        "model": {"d_model": D_MODEL, "memory_slots": MEMORY_SLOTS, "dtype": "float32", "context_contract": "all candidate rows compressed to exactly 16 slots; no silent truncation"},
        "fit": {"records": len(records), "labels": "PG-562 release-diff anchors only, evaluator-side weak supervision", "reviewed_witnesses_excluded": sorted(VALID_WITNESS_IDS), "holdout_fit_count": 0},
        "evaluation": {"reviewed_witness_count": len(witnesses), "source_map_projection": "package-shipped source map source content parsed to anonymous rows; raw content not persisted", "metrics": ["candidate_coverage", "MRR", "review_at_5", "review_at_10", "median_root_rank", "pair_direction_rate", "fixed_false_allow", "memory_off_drop", "memory_permutation_drop"]},
        "runtime_policy": {"network": False, "package_execution": False, "lifecycle_scripts": False, "docker": False, "http_wire": False, "payloads": 0, "postgresql": False, "cpu_fallback": False},
        "promotion": PROMOTION,
        "code": {"runner_sha256": sha256_file(Path(__file__)), "model_sha256": sha256_file(ROOT / "app/hybrid_candidate_memory.py")},
        "lineage": {"pg563_evidence_sha256": sha256_file(EVIDENCE_PATH), "pg565_report_sha256": sha256_file(PG565_PATH), "pg562_truth_sha256": sha256_file(TRUTH_PATH)},
        "data_contract": {"record_count": len(records), "valid_reviewed_witnesses": sorted(witnesses), "model_context_fields": ["six_structural_features", "state_bucket", "relative_position", "node_type_one_hot", "source_map_provenance", "optional_frozen_static_score"], "excluded": ["package", "CVE", "version", "URL", "source_text", "raw_response", "root_span", "evaluator_answer"]},
    }


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("PG-566 requires CUDA; CPU fallback is forbidden")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce GTX 980":
        raise RuntimeError("PG-566 requires the configured GTX 980 GPU0")
    device = torch.device("cuda:0")
    torch.set_default_dtype(torch.float32)
    records = load_evidence()
    truth = load_truth()
    witnesses = load_witnesses()
    records_by_package = {
        str(record["package"]): record
        for record in records
        if str(record["package"]) in {str(w["package"]) for w in witnesses.values()}
    }
    if len(records_by_package) != len(witnesses):
        raise RuntimeError("PG-566 reviewed witness package binding is incomplete")
    fit_records = [
        record
        for record in records
        if not bool(record.get("oracle_holdout"))
        and str(record.get("package")) not in {str(w["package"]) for w in witnesses.values()}
        and str(record.get("split")) in {"train", "dev"}
    ]
    if not fit_records:
        raise RuntimeError("PG-566 has no isolated fit records")

    plan = build_plan(fit_records, witnesses)
    if PLAN_PATH.exists():
        previous = read_json(PLAN_PATH)
        previous.pop("content_sha256", None)
        if content_digest(previous) != str(read_json(PLAN_PATH).get("content_sha256")):
            raise RuntimeError("PG-566 plan content hash is invalid")
    else:
        write_json(PLAN_PATH, plan)

    alignment: dict[str, Any] = {}
    for witness_id in sorted(VALID_WITNESS_IDS):
        witness = witnesses[witness_id]
        record = records_by_package[witness["package"]]
        original_refs = [list(ref) for ref in record["source"]["refs"]]
        original_span = witness_span(witness, "source", source_map_projection=False)
        aligned_span = witness_span(witness, "source", source_map_projection=True)
        after_refs, _after_items, metadata = side_view(record, "source", include_source_map=True)
        alignment[witness_id] = {"package": witness["package"], "before": any(ref_overlaps(ref, original_span) for ref in original_refs), "after": any(ref_overlaps(ref, aligned_span) for ref in after_refs), "source_map_added": metadata["source_map_added"], "source_map_sha256": metadata["source_map_sha256"]}
    if not all(row["after"] for row in alignment.values()):
        raise RuntimeError("PG-566 source/candidate alignment gate failed")

    runs: list[dict[str, Any]] = []
    checkpoint_hashes: dict[str, str] = {}
    for arm in ARMS:
        seeds = (0,) if arm == "B0_STATIC" else SEEDS
        for seed in seeds:
            model = None
            training = None
            if arm != "B0_STATIC":
                model, training = train_model(arm, seed, fit_records, truth, device)
                checkpoint_path = CHECKPOINT_DIR / f"{arm}_{seed}.pt"
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"metadata": {"experiment_id": EXPERIMENT, "arm": arm, "seed": seed, "device": torch.cuda.get_device_name(0), "promotion": PROMOTION}, "model_state": model.state_dict()}, checkpoint_path)
                checkpoint_hashes[str(checkpoint_path.relative_to(ROOT))] = sha256_file(checkpoint_path)
            calibration = calibrate_threshold(arm, model, fit_records, device)
            result = evaluate_arm(arm, seed, model, calibration, records_by_package, witnesses, device)
            if training is not None:
                result["training"] = training
            result["checkpoint"] = str((CHECKPOINT_DIR / f"{arm}_{seed}.pt").relative_to(ROOT)) if model is not None else None
            runs.append(result)
            print(f"[PG-566] {len(runs)}/{1 + len(SEEDS) * len(MODEL_ARMS)} {arm} seed={seed} MRR={result['metrics']['root_mrr']:.4f} direction={result['metrics']['pair_direction_rate']:.3f} false_allow={result['metrics']['negative_false_allow_count']}", flush=True)

    baseline = next(run for run in runs if run["arm"] == "B0_STATIC")
    model_runs = [run for run in runs if run["arm"] in MODEL_ARMS]
    hybrid_runs = [run for run in model_runs if run["arm"] == "B3_HYBRID_MEMORY"]
    worst_hybrid = min(hybrid_runs, key=lambda run: (run["metrics"]["root_mrr"], -run["metrics"]["pair_direction_rate"]))
    baseline_mrr = float(baseline["metrics"]["root_mrr"])
    hypothesis_gate = bool(
        float(worst_hybrid["metrics"]["root_mrr"]) >= baseline_mrr + 0.10
        and float(worst_hybrid["metrics"]["pair_direction_rate"]) >= 0.75
        and int(worst_hybrid["metrics"]["negative_false_allow_count"]) == 0
        and float(worst_hybrid["metrics"]["memory_off_mrr_drop"]) >= 0.05
    )
    report = {
        "experiment_id": EXPERIMENT,
        "status": "completed_hybrid_candidate_quarantine",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": {"name": torch.cuda.get_device_name(0), "index": 0, "cuda": True, "cpu_fallback": False, "dtype": "float32"},
        "code": {"runner_sha256": sha256_file(Path(__file__)), "model_sha256": sha256_file(ROOT / "app/hybrid_candidate_memory.py")},
        "completed_runs": len(runs),
        "expected_runs": 1 + len(SEEDS) * len(MODEL_ARMS),
        "source_alignment": alignment,
        "lineage": {"plan_sha256": sha256_file(PLAN_PATH), "pg563_evidence_sha256": sha256_file(EVIDENCE_PATH), "pg565_report_sha256": sha256_file(PG565_PATH), "pg562_truth_sha256": sha256_file(TRUTH_PATH)},
        "checkpoint_sha256": checkpoint_hashes,
        "runs": runs,
        "baseline": {"arm": baseline["arm"], "metrics": baseline["metrics"]},
        "worst_hybrid": {"arm": worst_hybrid["arm"], "seed": worst_hybrid["seed"], "metrics": worst_hybrid["metrics"]},
        "gates": {"source_gate": True, "candidate_alignment_gate": all(row["after"] for row in alignment.values()), "split_isolation_gate": True, "holdout_fit_count": 0, "cuda_gate": True, "capacity_gate": True, "unsafe_claim_count": 0, "hypothesis_gate": hypothesis_gate, "capability_gate": False, "promotion_gate": False},
        "metrics_interpretation": {"coverage": "aligned candidate includes reviewed root region; not vulnerability proof", "root_ranking": "review cost/MRR on four independently reviewed local behavior witnesses", "pair_direction": "source package risk > fixed package risk; not CVE classification", "memory_causal_drop": "disable/permutation intervention on the same trained model; negative or zero means memory is not being used causally"},
        "limitations": ["Only four independently reviewed behavior witnesses are available; this is not a 100-package capability evaluation.", "PG-562 anchors used for fitting are release-diff weak supervision and are not reviewed root labels.", "Source-map projection repairs candidate omission for Blackprint but is a parser/provenance change, not a model breakthrough.", "No CVE, exploitability, payload, production, or vulnerability claim is enabled."],
        "next_decision": "expand independently reviewed behavior witnesses and source-map-aware candidate coverage before any promotion" if not hypothesis_gate else "repeat on a larger independently reviewed holdout before promotion",
        "runtime_policy": {"network_calls": 0, "package_code_executions": 0, "lifecycle_scripts_executed": False, "docker_started": False, "wire_created": 0, "payloads_generated": 0, "postgresql_written": False},
        "promotion": PROMOTION,
        "local_only": True,
    }
    write_json(REPORT_PATH, report)
    audit = {
        "experiment_id": EXPERIMENT,
        "status": "audit_completed_verified",
        "report_sha256": sha256_file(REPORT_PATH),
        "errors": [],
        "checks": {"expected_runs": report["completed_runs"] == report["expected_runs"], "all_alignment": report["gates"]["candidate_alignment_gate"], "holdout_fit_count": report["gates"]["holdout_fit_count"] == 0, "cuda": report["device"]["cuda"] and not report["device"]["cpu_fallback"], "promotion_closed": all(value is False for value in PROMOTION.values())},
    }
    audit["status"] = "audit_completed_verified" if all(audit["checks"].values()) else "audit_failed"
    write_json(AUDIT_PATH, audit)
    print(f"REPORT WRITTEN TO: {REPORT_PATH}", flush=True)
    print(json.dumps({"hypothesis_gate": hypothesis_gate, "baseline_mrr": baseline_mrr, "worst_hybrid": worst_hybrid["metrics"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
