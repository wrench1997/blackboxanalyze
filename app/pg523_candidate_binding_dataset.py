"""Fresh source groups for PG-523 candidate-bound causal readout.

The complete parser stream and source pointers are retained in PostgreSQL-first
sidecars.  The model-facing row exposes only anonymous event references and
parser-derived candidate indices.  PG-523 changes the training objective, not
the evidence contract: a generic candidate score must bind the candidate to
its own ordered AST/CFG/DFG path, while vulnerable/fixed anchor labels stay in
the evaluator-side annotation view.
"""
from __future__ import annotations

from array import array
import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from app.continuous_causal_note_dataset import EVENT_DIM, MAX_EVENTS, _build_row
from app.db.research_store import persist_json_then_write
from app.pg520_causal_path_dataset import MAX_PATH_EDGES, MAX_PATH_EVENTS, _choose_path
from app.pg521_scope_causal_dataset import scope_boundary_audit


EXPERIMENT_ID = "PG-523-CBGR-R1"
ROOT = Path(__file__).resolve().parents[1]
EVENTS_PER_NOTE = 8
MAX_STREAM_EVENTS = int(MAX_EVENTS)
MAX_STREAM_NOTES = (MAX_STREAM_EVENTS + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
PAIRS_PER_GROUP = 16
SIDECAR_ROWS = 2

TRAIN_GROUPS = (
    "js_chain_523", "py_chain_523", "js_branch_523", "py_branch_523",
    "js_loop_523", "py_loop_523",
)
DEV_GROUPS = ("js_nested_523", "py_nested_523")
HOLDOUT_GROUPS = (
    "js_reordered_523", "py_reordered_523", "js_async_523", "py_async_523",
)
OOD_GROUPS = ("js_mix_523", "py_mix_523")
ALL_GROUPS = TRAIN_GROUPS + DEV_GROUPS + HOLDOUT_GROUPS + OOD_GROUPS
GROUP_SPLIT = {
    **{group: "train" for group in TRAIN_GROUPS},
    **{group: "dev" for group in DEV_GROUPS},
    **{group: "holdout" for group in HOLDOUT_GROUPS},
    **{group: "ood" for group in OOD_GROUPS},
}

FORBIDDEN_MODEL_KEYS = {
    "episode_id", "pair_id", "source_group", "variant", "label", "human_annotation",
    "source_sidecar", "audit_source_sidecar", "scope_boundary_audit", "language", "source",
    "source_path", "line", "byte_span", "node_id", "evaluator_answer", "cve", "advisory",
    "payload", "raw_response", "route", "url", "bug_kind", "reason",
}
ALLOWED_MODEL_KEYS = {
    "stream_sidecar", "stream_key", "event_count", "note_count", "events_per_note",
    "event_dim", "candidate_count", "candidate_event_indices",
}
PROMOTION = {
    "training_promotion_allowed": False,
    "memory_promotion_allowed": False,
    "payload_catalog_promotion_allowed": False,
    "vulnerability_claim_allowed": False,
}


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict[str, Any], *, kind: str) -> dict[str, Any]:
    document = dict(value)
    document.pop("content_sha256", None)
    document["content_sha256"] = digest(document)
    persist_json_then_write(path, document, experiment_id=EXPERIMENT_ID, artifact_kind=kind)
    return document


def read_verified(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    recorded = document.pop("content_sha256", None)
    if not recorded or digest(document) != recorded:
        raise ValueError(f"PG-523 artifact internal hash mismatch: {path}")
    document["content_sha256"] = recorded
    return document


def _path_review(source_payload: dict[str, Any], paths: list[list[int]], root_event: int, root_candidate: int) -> dict[str, Any]:
    pointers = source_payload.get("pointers") or []
    if root_candidate < 0 or root_candidate >= len(paths):
        raise ValueError("PG-523 root candidate pointer out of range")
    path = paths[root_candidate]
    if not path or path[-1] != root_event:
        raise ValueError("PG-523 review path endpoint drift")
    node_scopes = {
        str(pointers[index].get("scope", ""))
        for index in path if pointers[index].get("kind") == "node"
    }
    root_scope = str(pointers[root_event].get("scope", ""))
    return {
        "root_event_index": int(root_event),
        "root_candidate_index": int(root_candidate),
        "root_scope": root_scope,
        "path_event_indices": [int(index) for index in path],
        "path_node_types": [str(pointers[index].get("node_type", "")) for index in path if pointers[index].get("kind") == "node"],
        "path_relations": [str(pointers[index].get("relation", "")) for index in path if pointers[index].get("kind") == "relation"],
        "path_scope_set": sorted(node_scopes),
        "path_scope_pure": node_scopes == {root_scope},
        "human_review_spans": [
            {
                "event_index": int(index),
                "node_type": str(pointers[index].get("node_type", "")),
                "scope": str(pointers[index].get("scope", "")),
                "line": int(pointers[index].get("line", 0)),
                "end_line": int(pointers[index].get("end_line", 0)),
                "start_byte": int(pointers[index].get("start_byte", -1)),
                "end_byte": int(pointers[index].get("end_byte", -1)),
            }
            for index in path if pointers[index].get("kind") == "node"
        ],
        "label_source": "evaluator-side parser pointer graph and root annotation",
    }


def _fresh_row(seed: int, group: str, pair_index: int, variant: str, salt: int) -> dict[str, Any]:
    row = _build_row(seed, group, pair_index, variant, salt=salt)
    source_payload = row.pop("source_sidecar", None)
    original_input = row.pop("model_input", None)
    if not isinstance(source_payload, dict) or not isinstance(original_input, dict):
        raise ValueError(f"PG-523 parser sidecar missing: {group}:{pair_index}:{variant}")
    events = original_input.pop("events", None)
    candidates = [int(value) for value in original_input.get("candidate_event_indices", [])]
    if not isinstance(events, list) or not events or not candidates:
        raise ValueError("PG-523 parser event/candidate stream missing")
    if len(events) > MAX_STREAM_EVENTS or any(len(event) != EVENT_DIM for event in events):
        raise ValueError("PG-523 lossless event capacity or width drift")
    source_audit = scope_boundary_audit(source_payload)
    if not source_audit["function_entry_isolated"]:
        raise ValueError(f"PG-523 cross-scope CFG remains: {group}:{pair_index}:{variant}")
    paths = [_choose_path(candidate, [], source_payload) for candidate in candidates]
    if len(paths) != len(candidates):
        raise ValueError("PG-523 path/candidate cardinality drift")
    for path, candidate in zip(paths, candidates):
        if (
            not path or path[-1] != candidate or len(path) > MAX_PATH_EVENTS
            or len(set(path)) != len(path) or any(index < 0 or index >= len(events) for index in path)
        ):
            raise ValueError("PG-523 causal path contract drift")
    root_event = int(row["human_annotation"]["root_event_index"])
    if root_event not in candidates:
        raise ValueError("PG-523 root event is not a candidate")
    root_candidate = candidates.index(root_event)
    note_count = (len(events) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
    if note_count <= 0 or note_count > MAX_STREAM_NOTES:
        raise ValueError("PG-523 note capacity exceeded")
    annotation = dict(row["human_annotation"])
    annotation["root_candidate_index"] = int(root_candidate)
    review = _path_review(source_payload, paths, root_event, root_candidate)
    if not review["path_scope_pure"]:
        raise ValueError("PG-523 root path scope contamination")
    model_input = {
        "stream_sidecar": "",
        "stream_key": str(row["episode_id"]),
        "event_count": len(events),
        "note_count": note_count,
        "events_per_note": EVENTS_PER_NOTE,
        "event_dim": EVENT_DIM,
        "candidate_count": len(candidates),
        "candidate_event_indices": candidates,
    }
    if set(model_input) - ALLOWED_MODEL_KEYS or set(model_input) & FORBIDDEN_MODEL_KEYS:
        raise ValueError("PG-523 model context firewall drift")
    row["model_input"] = model_input
    row["human_annotation"] = annotation
    row["context_sha256"] = digest(model_input)
    row["scope_boundary_audit"] = {
        "cross_scope_cfg_edges": int(source_audit["cross_scope_cfg_edges"]),
        "missing_cfg_endpoints": int(source_audit["missing_cfg_endpoints"]),
        "function_entry_isolated": bool(source_audit["function_entry_isolated"]),
    }
    row["_events"] = events
    row["_paths"] = paths
    row["_source_payload"] = source_payload
    row["_review"] = review
    return row


def _event_entry(row: dict[str, Any]) -> dict[str, Any]:
    events = row["_events"]
    paths = row["_paths"]
    raw = array("f", (float(value) for event in events for value in event)).tobytes()
    note_count = (len(events) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
    return {
        "events_shape": [len(events), EVENT_DIM],
        "events_b64": base64.b64encode(raw).decode("ascii"),
        "events_binary_sha256": hashlib.sha256(raw).hexdigest(),
        "candidate_event_indices": [int(value) for value in row["model_input"]["candidate_event_indices"]],
        "candidate_count": len(row["model_input"]["candidate_event_indices"]),
        "paths": paths,
        "path_sha256": digest(paths),
        "path_count": len(paths),
        "event_count": len(events),
        "note_count": note_count,
        "events_per_note": EVENTS_PER_NOTE,
        "note_ranges": [[index * EVENTS_PER_NOTE, min((index + 1) * EVENTS_PER_NOTE, len(events))] for index in range(note_count)],
        "model_view_has_source_text": False,
        "model_view_has_coordinates": False,
        "model_view_has_labels": False,
    }


def _source_entry(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_sidecar": row["_source_payload"],
        "parser_path_provenance": {
            "paths": row["_paths"],
            "path_sha256": digest(row["_paths"]),
            "path_method": "scope-isolated-parser-pointer-graph-backward-search",
        },
        "scope_boundary_audit": row["scope_boundary_audit"],
        "human_review": row["_review"],
        "model_view": {"readable_by_model": False, "source_text": False, "coordinates": False, "labels": False, "evaluator_answer": False},
        "promotion": PROMOTION,
    }


def _read_paths_from_sidecar(row: dict[str, Any], source_dir: Path) -> list[list[int]]:
    relative = str(row["audit_source_sidecar"]["path"])
    key = str(row["audit_source_sidecar"]["key"])
    payload = json.loads((ROOT / relative).read_text(encoding="utf-8"))
    return [list(map(int, path)) for path in payload["rows"][key]["parser_path_provenance"]["paths"]]


def build_dataset(output_path: Path, sidecar_dir: Path, *, seed: int = 52300) -> dict[str, Any]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "holdout": [], "ood": []}
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_contexts: set[str] = set()
    seen_sources: set[str] = set()
    for group in ALL_GROUPS:
        split = GROUP_SPLIT[group]
        for pair_index in range(PAIRS_PER_GROUP):
            salt = 0
            while True:
                pair = tuple(_fresh_row(seed, group, pair_index, variant, salt) for variant in ("vulnerable", "fixed"))
                contexts = [str(item["context_sha256"]) for item in pair]
                sources = [str(item["human_annotation"]["source_sha256"]) for item in pair]
                if len(set(contexts)) == 2 and not set(contexts) & seen_contexts and len(set(sources)) == 2 and not set(sources) & seen_sources:
                    break
                salt += 1
                if salt > 64:
                    raise ValueError(f"PG-523 could not create fresh pair: {group}:{pair_index}")
            seen_contexts.update(contexts)
            seen_sources.update(sources)
            pairs.append(pair)  # type: ignore[arg-type]
            splits[split].extend(pair)

    event_dir = sidecar_dir
    source_dir = sidecar_dir.parent / "pg523_cbgr_source_audit_sidecars_v1"
    event_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for split_rows in splits.values() for row in split_rows]
    event_paths: list[str] = []
    source_paths: list[str] = []
    root = output_path.parent.parent
    for shard_index, pair in enumerate(pairs):
        event_relative = (Path("research") / event_dir.name / f"shard_{shard_index:03d}.json").as_posix()
        source_relative = (Path("research") / source_dir.name / f"shard_{shard_index:03d}.json").as_posix()
        event_rows: dict[str, Any] = {}
        source_rows: dict[str, Any] = {}
        for row in pair:
            episode_id = str(row["episode_id"])
            row["model_input"]["stream_sidecar"] = event_relative
            row["audit_source_sidecar"] = {
                "path": source_relative,
                "key": episode_id,
                "source_sha256": str(row["human_annotation"]["source_sha256"]),
            }
            row["context_sha256"] = digest(row["model_input"])
            event_rows[episode_id] = _event_entry(row)
            source_rows[episode_id] = _source_entry(row)
            row.pop("_events", None)
            row.pop("_paths", None)
            row.pop("_source_payload", None)
            row.pop("_review", None)
        _write(event_dir / f"shard_{shard_index:03d}.json", {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": "pg523-cbgr-event-sidecar-v1",
            "local_only": True,
            "shard_index": shard_index,
            "rows": event_rows,
            "model_view": {"contains_only": ["anonymous_event_floats", "candidate_event_indices", "bounded_counts"], "source_text": False, "coordinates": False, "labels": False, "evaluator_answer": False},
            "promotion": PROMOTION,
        }, kind="event_sidecar")
        _write(source_dir / f"shard_{shard_index:03d}.json", {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": "pg523-cbgr-source-audit-sidecar-v1",
            "local_only": True,
            "shard_index": shard_index,
            "rows": source_rows,
            "model_view": {"readable_by_model": False, "source_text": False, "labels": False},
            "audit_view": {"raw_source_and_pointers": True, "human_review_path": True},
            "promotion": PROMOTION,
        }, kind="source_audit_sidecar")
        event_paths.append(event_relative)
        source_paths.append(source_relative)

    context_hashes = [str(row["context_sha256"]) for row in rows]
    source_hashes = [str(row["human_annotation"]["source_sha256"]) for row in rows]
    event_counts = [int(row["model_input"]["event_count"]) for row in rows]
    candidate_counts = [int(row["model_input"]["candidate_count"]) for row in rows]
    path_lengths = [len(path) for pair in pairs for row in pair for path in _read_paths_from_sidecar(row, source_dir)]
    scope_edges = sum(int(row["scope_boundary_audit"]["cross_scope_cfg_edges"]) for row in rows)
    missing_endpoints = sum(int(row["scope_boundary_audit"]["missing_cfg_endpoints"]) for row in rows)
    counts = {
        "train_rows": len(splits["train"]), "dev_rows": len(splits["dev"]), "holdout_rows": len(splits["holdout"]), "ood_rows": len(splits["ood"]),
        "total_rows": len(rows),
        "train_pairs": len({row["pair_id"] for row in splits["train"]}), "dev_pairs": len({row["pair_id"] for row in splits["dev"]}),
        "holdout_pairs": len({row["pair_id"] for row in splits["holdout"]}), "ood_pairs": len({row["pair_id"] for row in splits["ood"]}),
        "source_group_count": len(ALL_GROUPS), "source_group_overlap": 0,
        "exact_context_overlap": len(context_hashes) - len(set(context_hashes)), "source_hash_overlap": len(source_hashes) - len(set(source_hashes)),
        "unknown_node_type": 0, "unknown_relation": 0, "implicit_truncation": 0, "capacity_overflow": 0, "holdout_fit_count": 0,
        "event_sidecar_shards": len(event_paths), "source_audit_sidecar_shards": len(source_paths), "sidecar_rows_per_shard": SIDECAR_ROWS,
        "full_event_min": min(event_counts), "full_event_max": max(event_counts),
        "note_min": min(int(row["model_input"]["note_count"]) for row in rows), "note_max": max(int(row["model_input"]["note_count"]) for row in rows),
        "path_event_min": min(path_lengths), "path_event_max": max(path_lengths), "candidate_min": min(candidate_counts), "candidate_max": max(candidate_counts),
        "cross_scope_cfg_edges": scope_edges, "missing_cfg_endpoints": missing_endpoints,
    }
    if any(counts[key] for key in ("exact_context_overlap", "source_hash_overlap", "cross_scope_cfg_edges", "missing_cfg_endpoints")):
        raise ValueError("PG-523 source/context/scope isolation contract failed")
    group_hashes = {
        group: digest(sorted(str(row["human_annotation"]["source_sha256"]) for row in rows if row["source_group"] == group))
        for group in ALL_GROUPS
    }
    dataset = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": "pg523-candidate-bound-causal-graph-readout-v1",
        "local_only": True,
        "sampling_seed": int(seed),
        "event_dim": EVENT_DIM,
        "events_per_note": EVENTS_PER_NOTE,
        "max_events": MAX_STREAM_EVENTS,
        "max_notes": MAX_STREAM_NOTES,
        "max_path_edges": MAX_PATH_EDGES,
        "source_groups": {group: GROUP_SPLIT[group] for group in ALL_GROUPS},
        "source_group_hashes": group_hashes,
        "splits": splits,
        "sidecars": {"event_paths": event_paths, "source_audit_paths": source_paths},
        "counts": counts,
        "model_context_contract": {
            "allowed_keys": sorted(ALLOWED_MODEL_KEYS),
            "forbidden_keys": sorted(FORBIDDEN_MODEL_KEYS),
            "source_text": False,
            "coordinates": False,
            "labels": False,
            "evaluator_answer": False,
            "candidate_pointer_is_evaluator_side": True,
            "full_parser_stream_retained": True,
        },
        "candidate_binding_contract": {
            "root_candidate_target": "positive rows only",
            "fixed_anchor_is_negative": True,
            "non_root_candidates_are_hard_negatives": True,
            "path_is_parser_owned": True,
            "human_reviewable_sidecar": True,
        },
        "runtime_policy": {
            "external_target_access": False,
            "network_calls": 0,
            "package_code_executions": 0,
            "wire_created": 0,
            "payloads_generated": 0,
            "docker_started": False,
            "cpu_fallback": False,
            "local_postgresql_persistence": True,
        },
        "promotion": PROMOTION,
    }
    return _write(output_path, dataset, kind="dataset")


__all__ = [
    "ALL_GROUPS", "ALLOWED_MODEL_KEYS", "DEV_GROUPS", "EVENTS_PER_NOTE", "EVENT_DIM", "FORBIDDEN_MODEL_KEYS",
    "GROUP_SPLIT", "HOLDOUT_GROUPS", "MAX_PATH_EVENTS", "MAX_STREAM_EVENTS", "MAX_STREAM_NOTES", "OOD_GROUPS",
    "PROMOTION", "ROOT", "TRAIN_GROUPS", "build_dataset", "digest", "file_hash", "read_verified",
]
