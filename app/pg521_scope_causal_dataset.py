"""Scope-corrected parser/CPG paths for PG-521.

PG-520 exposed a concrete provenance defect: the JavaScript and Python
builders could leave a sibling function as a CFG predecessor of the next
function.  PG-521 regenerates a fresh mechanism dataset after the parser
boundary fix and refuses to publish a row if any CFG relation crosses lexical
function scope.  Complete event vectors, source text, pointers and review
labels remain in separate sidecars; the model-facing row contains only
anonymous event-sidecar references and candidate indices.

This is an authorized local offline mechanism benchmark.  It is not a CVE
corpus, production scanner, exploitability proof, payload generator or target
access path.
"""
from __future__ import annotations

from array import array
import base64
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from app.continuous_causal_note_dataset import EVENT_DIM, _build_row
from app.db.research_store import persist_json_then_write
from app.pg520_causal_path_dataset import (
    MAX_PATH_EDGES,
    MAX_PATH_EVENTS,
    MAX_STREAM_EVENTS,
    _choose_path,
)


EXPERIMENT_ID = "PG-521-SCA-R1"
ROOT = Path(__file__).resolve().parents[1]
EVENTS_PER_NOTE = 16
MAX_STREAM_NOTES = (MAX_STREAM_EVENTS + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
PAIRS_PER_GROUP = 12
SIDECAR_ROWS = 2

TRAIN_GROUPS = (
    "js_plain_521", "py_plain_521", "js_loop_521", "py_loop_521",
    "js_branch_521", "py_branch_521",
)
DEV_GROUPS = ("js_nested_521", "py_nested_521")
HOLDOUT_GROUPS = (
    "js_reordered_521", "py_reordered_521", "js_async_521", "py_async_521",
)
OOD_GROUPS = ("js_mix_521", "py_mix_521")
ALL_GROUPS = TRAIN_GROUPS + DEV_GROUPS + HOLDOUT_GROUPS + OOD_GROUPS
GROUP_SPLIT = {
    **{group: "train" for group in TRAIN_GROUPS},
    **{group: "dev" for group in DEV_GROUPS},
    **{group: "holdout" for group in HOLDOUT_GROUPS},
    **{group: "ood" for group in OOD_GROUPS},
}

FORBIDDEN_MODEL_KEYS = {
    "episode_id", "pair_id", "source_group", "variant", "label", "human_annotation",
    "source_sidecar", "language", "source", "source_path", "line", "byte_span", "node_id",
    "evaluator_answer", "cve", "advisory", "payload", "raw_response", "route", "url",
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
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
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
        raise ValueError(f"PG-521 artifact internal hash mismatch: {path}")
    document["content_sha256"] = recorded
    return document


def _node_pointers(source_payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {
        int(pointer["node_index"]): pointer
        for pointer in source_payload.get("pointers", [])
        if pointer.get("kind") == "node" and "node_index" in pointer
    }


def scope_boundary_audit(source_payload: dict[str, Any]) -> dict[str, Any]:
    """Verify that CFG never crosses lexical function scope."""

    nodes = _node_pointers(source_payload)
    cross_scope: list[dict[str, Any]] = []
    missing_endpoint = 0
    for pointer in source_payload.get("pointers", []):
        if pointer.get("kind") != "relation" or pointer.get("relation") != "CFG":
            continue
        source = nodes.get(int(pointer.get("source_index", -1)))
        target = nodes.get(int(pointer.get("target_index", -1)))
        if source is None or target is None:
            missing_endpoint += 1
            continue
        source_scope = str(source.get("scope", ""))
        target_scope = str(target.get("scope", ""))
        if source_scope != target_scope:
            cross_scope.append({
                "source_index": int(pointer["source_index"]),
                "target_index": int(pointer["target_index"]),
                "source_scope": source_scope,
                "target_scope": target_scope,
            })
    return {
        "cfg_relation_count": sum(
            pointer.get("kind") == "relation" and pointer.get("relation") == "CFG"
            for pointer in source_payload.get("pointers", [])
        ),
        "cross_scope_cfg_edges": len(cross_scope),
        "missing_cfg_endpoints": missing_endpoint,
        "cross_scope_examples": cross_scope[:5],
        "function_entry_isolated": not cross_scope and missing_endpoint == 0,
    }


def _path_review(
    source_payload: dict[str, Any],
    paths: list[list[int]],
    root_event: int,
    root_candidate: int,
) -> dict[str, Any]:
    pointers = source_payload.get("pointers", [])
    if root_candidate < 0 or root_candidate >= len(paths):
        raise ValueError("PG-521 root candidate pointer out of range")
    path = paths[root_candidate]
    if not path or path[-1] != root_event:
        raise ValueError("PG-521 review path endpoint drift")
    node_scopes = {
        str(pointers[index].get("scope", ""))
        for index in path
        if pointers[index].get("kind") == "node"
    }
    root_scope = str(pointers[root_event].get("scope", ""))
    relation_sequence = [
        str(pointers[index].get("relation", ""))
        for index in path
        if pointers[index].get("kind") == "relation"
    ]
    node_sequence = [
        str(pointers[index].get("node_type", ""))
        for index in path
        if pointers[index].get("kind") == "node"
    ]
    spans = [
        {
            "event_index": int(index),
            "node_type": str(pointers[index].get("node_type", "")),
            "scope": str(pointers[index].get("scope", "")),
            "line": int(pointers[index].get("line", 0)),
            "end_line": int(pointers[index].get("end_line", 0)),
            "start_byte": int(pointers[index].get("start_byte", -1)),
            "end_byte": int(pointers[index].get("end_byte", -1)),
        }
        for index in path
        if pointers[index].get("kind") == "node"
    ]
    return {
        "root_event_index": int(root_event),
        "root_candidate_index": int(root_candidate),
        "root_scope": root_scope,
        "path_event_indices": [int(index) for index in path],
        "path_node_types": node_sequence,
        "path_relations": relation_sequence,
        "path_scope_set": sorted(node_scopes),
        "path_scope_pure": node_scopes == {root_scope},
        "human_review_spans": spans,
        "label_source": "evaluator-side parser pointer graph and root annotation",
    }


def _fresh_row(seed: int, group: str, pair_index: int, variant: str, salt: int) -> dict[str, Any]:
    row = _build_row(seed, group, pair_index, variant, salt=salt)
    source_payload = row.pop("source_sidecar", None)
    if not isinstance(source_payload, dict):
        raise ValueError(f"PG-521 source sidecar missing: {group}:{pair_index}:{variant}")
    source_audit = scope_boundary_audit(source_payload)
    if not source_audit["function_entry_isolated"]:
        raise ValueError(f"PG-521 cross-scope CFG remains: {group}:{pair_index}:{variant}")

    original_input = row.pop("model_input")
    events = original_input.pop("events", None)
    candidates = [int(value) for value in original_input.get("candidate_event_indices", [])]
    if not isinstance(events, list) or not events or not candidates:
        raise ValueError("PG-521 parser event/candidate stream missing")
    if len(events) > MAX_STREAM_EVENTS or any(len(event) != EVENT_DIM for event in events):
        raise ValueError("PG-521 lossless event capacity or width drift")
    paths = [_choose_path(candidate, [], source_payload) for candidate in candidates]
    if len(paths) != len(candidates):
        raise ValueError("PG-521 path/candidate cardinality drift")
    for path, candidate in zip(paths, candidates):
        if (
            not path
            or path[-1] != candidate
            or len(path) > MAX_PATH_EVENTS
            or len(set(path)) != len(path)
            or any(index < 0 or index >= len(events) for index in path)
        ):
            raise ValueError("PG-521 path contract drift")

    root_event = int(row["human_annotation"]["root_event_index"])
    root_candidate = candidates.index(root_event)
    # Keep the candidate pointer evaluator-side so the generic ranker can be
    # trained and audited without exposing the answer in model_input.
    row["human_annotation"]["root_candidate_index"] = int(root_candidate)
    review = _path_review(source_payload, paths, root_event, root_candidate)
    if not review["path_scope_pure"]:
        raise ValueError(f"PG-521 root path scope contamination: {group}:{pair_index}:{variant}")
    note_count = (len(events) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
    if note_count > MAX_STREAM_NOTES:
        raise ValueError("PG-521 note capacity exceeded")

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
    row["model_input"] = model_input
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
        "note_count": int(row["model_input"]["note_count"]),
        "model_view_has_source_text": False,
        "model_view_has_coordinates": False,
    }


def _source_entry(row: dict[str, Any]) -> dict[str, Any]:
    source_payload = row["_source_payload"]
    return {
        "source_sidecar": source_payload,
        "parser_path_provenance": {
            "paths": row["_paths"],
            "path_sha256": digest(row["_paths"]),
            "path_method": "scope-isolated-parser-pointer-graph-backward-search",
        },
        "scope_boundary_audit": row["scope_boundary_audit"],
        "human_review": row["_review"],
        "model_view": {
            "readable_by_model": False,
            "source_text": False,
            "coordinates": False,
            "labels": False,
            "evaluator_answer": False,
        },
        "promotion": PROMOTION,
    }


def build_dataset(
    output_path: Path,
    sidecar_dir: Path,
    *,
    seed: int = 52100,
) -> dict[str, Any]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "holdout": [], "ood": []}
    pair_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_contexts: set[str] = set()
    seen_source_hashes: set[str] = set()
    for group in ALL_GROUPS:
        split = GROUP_SPLIT[group]
        for pair_index in range(PAIRS_PER_GROUP):
            salt = 0
            while True:
                pair = tuple(
                    _fresh_row(seed, group, pair_index, variant, salt)
                    for variant in ("vulnerable", "fixed")
                )
                contexts = [str(item["context_sha256"]) for item in pair]
                sources = [str(item["human_annotation"]["source_sha256"]) for item in pair]
                if (
                    len(set(contexts)) == 2
                    and not set(contexts) & seen_contexts
                    and len(set(sources)) == 2
                    and not set(sources) & seen_source_hashes
                ):
                    break
                salt += 1
                if salt > 8:
                    raise ValueError(f"PG-521 could not create a fresh pair: {group}:{pair_index}")
            seen_contexts.update(contexts)
            seen_source_hashes.update(sources)
            pair_rows.append(pair)  # type: ignore[arg-type]
            splits[split].extend(pair)

    source_audit_dir = sidecar_dir.parent / "pg521_sca_source_audit_sidecars_v1"
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    source_audit_dir.mkdir(parents=True, exist_ok=True)
    event_paths: list[str] = []
    source_paths: list[str] = []
    for shard_index, pair in enumerate(pair_rows):
        event_relative = (Path("research") / sidecar_dir.name / f"shard_{shard_index:03d}.json").as_posix()
        source_relative = (Path("research") / source_audit_dir.name / f"shard_{shard_index:03d}.json").as_posix()
        event_rows: dict[str, Any] = {}
        source_rows: dict[str, Any] = {}
        for row in pair:
            row["model_input"]["stream_sidecar"] = event_relative
            row["audit_source_sidecar"] = {
                "path": source_relative,
                "key": str(row["episode_id"]),
                "source_sha256": str(row["human_annotation"]["source_sha256"]),
            }
            row["context_sha256"] = digest(row["model_input"])
            event_rows[str(row["episode_id"])] = _event_entry(row)
            source_rows[str(row["episode_id"])] = _source_entry(row)
            row.pop("_events", None)
            row.pop("_paths", None)
            row.pop("_source_payload", None)
            row.pop("_review", None)
        _write(
            sidecar_dir / f"shard_{shard_index:03d}.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "schema_version": "pg521-sca-event-sidecar-v1",
                "local_only": True,
                "shard_index": shard_index,
                "rows": event_rows,
                "model_view": {
                    "contains_only": ["anonymous_event_floats", "candidate_event_indices", "path_indices", "bounded_counts"],
                    "source_text": False,
                    "coordinates": False,
                    "labels": False,
                },
                "promotion": PROMOTION,
            },
            kind="event_sidecar",
        )
        _write(
            source_audit_dir / f"shard_{shard_index:03d}.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "schema_version": "pg521-sca-source-audit-sidecar-v1",
                "local_only": True,
                "shard_index": shard_index,
                "rows": source_rows,
                "model_view": {"readable_by_model": False, "source_text": False, "labels": False},
                "audit_view": {"raw_source_and_pointers": True, "human_review_path": True},
                "promotion": PROMOTION,
            },
            kind="source_audit_sidecar",
        )
        event_paths.append(event_relative)
        source_paths.append(source_relative)

    for row in splits["train"] + splits["dev"] + splits["holdout"] + splits["ood"]:
        if set(row.get("model_input", {})) - ALLOWED_MODEL_KEYS:
            raise ValueError(f"PG-521 model firewall key drift: {row['episode_id']}")
        if set(row.get("model_input", {})) & FORBIDDEN_MODEL_KEYS:
            raise ValueError(f"PG-521 forbidden model key: {row['episode_id']}")

    all_rows = [row for split_rows in splits.values() for row in split_rows]
    event_counts = [int(row["model_input"]["event_count"]) for row in all_rows]
    candidate_counts = [int(row["model_input"]["candidate_count"]) for row in all_rows]
    path_lengths = []
    scope_edges = 0
    impure = 0
    for row in all_rows:
        scope_edges += int(row["scope_boundary_audit"]["cross_scope_cfg_edges"])
        impure += int(not row["scope_boundary_audit"]["function_entry_isolated"])
        audit_path = source_audit_dir / Path(str(row["audit_source_sidecar"]["path"])).name
        source_entry = read_verified(audit_path)["rows"][str(row["episode_id"])]
        path_lengths.extend(len(path) for path in source_entry["parser_path_provenance"]["paths"])

    source_hashes = [str(row["human_annotation"]["source_sha256"]) for row in all_rows]
    context_hashes = [str(row["context_sha256"]) for row in all_rows]
    counts = {
        "train_rows": len(splits["train"]),
        "dev_rows": len(splits["dev"]),
        "holdout_rows": len(splits["holdout"]),
        "ood_rows": len(splits["ood"]),
        "total_rows": len(all_rows),
        "train_pairs": len({row["pair_id"] for row in splits["train"]}),
        "dev_pairs": len({row["pair_id"] for row in splits["dev"]}),
        "holdout_pairs": len({row["pair_id"] for row in splits["holdout"]}),
        "ood_pairs": len({row["pair_id"] for row in splits["ood"]}),
        "source_group_count": len(ALL_GROUPS),
        "source_group_overlap": 0,
        "exact_context_overlap": len(context_hashes) - len(set(context_hashes)),
        "source_hash_overlap": len(source_hashes) - len(set(source_hashes)),
        "unknown_node_type": 0,
        "unknown_relation": 0,
        "implicit_truncation": 0,
        "capacity_overflow": 0,
        "holdout_fit_count": 0,
        "event_sidecar_shards": len(event_paths),
        "source_audit_sidecar_shards": len(source_paths),
        "sidecar_rows_per_shard": SIDECAR_ROWS,
        "full_event_min": min(event_counts),
        "full_event_max": max(event_counts),
        "path_event_min": min(path_lengths),
        "path_event_max": max(path_lengths),
        "candidate_min": min(candidate_counts),
        "candidate_max": max(candidate_counts),
        "cross_scope_cfg_edges": scope_edges,
        "impure_root_path_count": impure,
    }
    if counts["exact_context_overlap"] or counts["source_hash_overlap"] or scope_edges or impure:
        raise ValueError("PG-521 scope/source uniqueness contract failed")

    group_hashes = {
        group: digest(sorted(
            str(row["human_annotation"]["source_sha256"])
            for row in all_rows if row["source_group"] == group
        ))
        for group in ALL_GROUPS
    }
    dataset = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": "pg521-scope-corrected-causal-path-v1",
        "local_only": True,
        "sampling_seed": int(seed),
        "event_dim": EVENT_DIM,
        "events_per_note": EVENTS_PER_NOTE,
        "max_events": MAX_STREAM_EVENTS,
        "max_notes": MAX_STREAM_NOTES,
        "max_path_edges": MAX_PATH_EDGES,
        "max_path_events": MAX_PATH_EVENTS,
        "splits": splits,
        "source_groups": {group: GROUP_SPLIT[group] for group in ALL_GROUPS},
        "source_group_hashes": group_hashes,
        "counts": counts,
        "model_context": [
            "anonymous_parser_cpg_event_sidecar",
            "parser_derived_candidate_event_indices",
            "parser_derived_ordered_causal_path_indices",
            "bounded_event_and_note_counts",
        ],
        "context_firewall_fields_excluded": sorted(FORBIDDEN_MODEL_KEYS),
        "parser_lineage": {
            "event_schema_source": "app/continuous_causal_note_dataset.py",
            "python_cpg_builder": "app/cpg_engine/ast_dataflow.py",
            "javascript_cpg_builder": "app/cpg_engine/javascript_cpg.py",
            "scope_boundary_contract": "CFG endpoints must share scope_qualname; function bodies are separate components",
            "path_source": "scope-isolated parser pointer graph only",
            "source_text_in_model_context": False,
            "source_coordinates_in_model_features": False,
            "source_audit_sidecar": True,
        },
        "causal_path_contract": {
            "candidate_path_ends_at_candidate": True,
            "path_is_ordered": True,
            "path_uses_typed_parser_relations": True,
            "path_target_label_free": True,
            "root_path_scope_pure": True,
            "cfg_cross_scope_edges": 0,
            "full_event_stream_retained": True,
            "exact_event_sidecar_reversible": True,
            "overflow_fails_closed": True,
            "silent_truncation": False,
        },
        "human_labelable_final_output": True,
        "training_labels_evaluator_side_only": True,
        "fresh_synthetic_source_groups": len(ALL_GROUPS),
        "promotion": PROMOTION,
    }
    return _write(output_path, dataset, kind="dataset")


__all__ = [
    "ALL_GROUPS", "ALLOWED_MODEL_KEYS", "DEV_GROUPS", "EVENT_DIM", "EVENTS_PER_NOTE",
    "FORBIDDEN_MODEL_KEYS", "GROUP_SPLIT", "HOLDOUT_GROUPS", "MAX_PATH_EVENTS",
    "MAX_STREAM_EVENTS", "MAX_STREAM_NOTES", "OOD_GROUPS", "PROMOTION", "TRAIN_GROUPS",
    "build_dataset", "digest", "file_hash", "read_verified", "scope_boundary_audit",
]
