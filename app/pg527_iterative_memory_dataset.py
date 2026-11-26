"""PG-527 fresh source groups for iterative memory refinement.

The dataset keeps the exact parser/CPG event stream and human-review pointers
in PostgreSQL-first sidecars.  The model view is intentionally the same
anonymous bounded interface used by PG-526; the only new experiment variable
is how many deterministic memory-refinement steps are applied after the
candidate-time read.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json

from app.continuous_causal_note_dataset import EVENT_DIM
from app.db.research_store import persist_json_then_write
from app.pg523_candidate_binding_dataset import _event_entry
from app.pg525_pair_bundle_dataset import (
    ALLOWED_MODEL_KEYS,
    EVENTS_PER_NOTE,
    FORBIDDEN_MODEL_KEYS,
    MAX_PATH_EVENTS,
    MAX_STREAM_EVENTS,
    MAX_STREAM_NOTES,
    PROMOTION,
    _fresh_row as _pg525_fresh_row,
    _source_entry_pg525,
)


EXPERIMENT_ID = "PG-527-IMR-R1"
ROOT = Path(__file__).resolve().parents[1]
PAIRS_PER_GROUP = 16
SIDECAR_ROWS = 2

TRAIN_GROUPS = (
    "js_chain_527",
    "py_chain_527",
    "js_branch_527",
    "py_branch_527",
    "js_loop_527",
    "py_loop_527",
)
DEV_GROUPS = ("js_nested_527", "py_nested_527")
HOLDOUT_GROUPS = (
    "js_reordered_527",
    "py_reordered_527",
    "js_async_527",
    "py_async_527",
)
OOD_GROUPS = ("js_mix_527", "py_mix_527")
ALL_GROUPS = TRAIN_GROUPS + DEV_GROUPS + HOLDOUT_GROUPS + OOD_GROUPS
GROUP_SPLIT = {
    **{group: "train" for group in TRAIN_GROUPS},
    **{group: "dev" for group in DEV_GROUPS},
    **{group: "holdout" for group in HOLDOUT_GROUPS},
    **{group: "ood" for group in OOD_GROUPS},
}


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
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
        raise ValueError(f"PG-527 artifact internal hash mismatch: {path}")
    document["content_sha256"] = recorded
    return document


def _opaque_stream_key(
    seed: int, group: str, pair_index: int, variant: str, salt: int
) -> str:
    material = (
        f"{EXPERIMENT_ID}|{int(seed)}|{group}|{int(pair_index)}|{variant}|{int(salt)}"
    ).encode("utf-8")
    return "stream_" + hashlib.sha256(material).hexdigest()


def _fresh_row(
    seed: int, group: str, pair_index: int, variant: str, salt: int
) -> dict[str, Any]:
    row = _pg525_fresh_row(seed, group, pair_index, variant, salt)
    model_input = row["model_input"]
    model_input["stream_key"] = _opaque_stream_key(
        seed, group, pair_index, variant, salt
    )
    if set(model_input) - set(ALLOWED_MODEL_KEYS) or set(model_input) & set(
        FORBIDDEN_MODEL_KEYS
    ):
        raise ValueError("PG-527 model context firewall drift")
    row["context_sha256"] = digest(model_input)
    return row


def _source_entry_pg527(row: dict[str, Any]) -> dict[str, Any]:
    entry = _source_entry_pg525(row)
    entry["iterative_memory_contract"] = {
        "fixed_memory_slots": True,
        "query_conditioned_refinement": True,
        "max_refinement_steps": 6,
        "target_in_model_context": False,
        "new_output_heads": 0,
        "human_reviewable_sidecar": True,
    }
    return entry


def build_dataset(
    output_path: Path, sidecar_dir: Path, *, seed: int = 52700
) -> dict[str, Any]:
    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "dev": [],
        "holdout": [],
        "ood": [],
    }
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_contexts: set[str] = set()
    seen_sources: set[str] = set()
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
                sources = [
                    str(item["human_annotation"]["source_sha256"]) for item in pair
                ]
                if (
                    len(set(contexts)) == 2
                    and not set(contexts) & seen_contexts
                    and len(set(sources)) == 2
                    and not set(sources) & seen_sources
                ):
                    break
                salt += 1
                if salt > 64:
                    raise ValueError(f"PG-527 could not create fresh pair: {group}:{pair_index}")
            seen_contexts.update(contexts)
            seen_sources.update(sources)
            pairs.append(pair)  # type: ignore[arg-type]
            splits[split].extend(pair)

    event_dir = sidecar_dir
    source_dir = sidecar_dir.parent / "pg527_imr_source_audit_sidecars_v1"
    event_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for split_rows in splits.values() for row in split_rows]
    event_paths: list[str] = []
    source_paths: list[str] = []
    for shard_index, pair in enumerate(pairs):
        event_relative = (
            Path("research") / event_dir.name / f"shard_{shard_index:03d}.json"
        ).as_posix()
        source_relative = (
            Path("research") / source_dir.name / f"shard_{shard_index:03d}.json"
        ).as_posix()
        event_rows: dict[str, Any] = {}
        source_rows: dict[str, Any] = {}
        for row in pair:
            episode_id = str(row["episode_id"])
            stream_key = str(row["model_input"]["stream_key"])
            row["model_input"]["stream_sidecar"] = event_relative
            row["audit_source_sidecar"] = {
                "path": source_relative,
                "key": episode_id,
                "source_sha256": str(row["human_annotation"]["source_sha256"]),
            }
            row["context_sha256"] = digest(row["model_input"])
            event_rows[stream_key] = _event_entry(row)
            source_rows[episode_id] = _source_entry_pg527(row)
            for key in ("_events", "_paths", "_source_payload", "_review"):
                row.pop(key, None)
        _write(
            event_dir / f"shard_{shard_index:03d}.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "schema_version": "pg527-imr-event-sidecar-v1",
                "local_only": True,
                "shard_index": shard_index,
                "rows": event_rows,
                "model_view": {
                    "contains_only": [
                        "anonymous_event_floats",
                        "candidate_event_indices",
                        "parser_path_indices",
                        "bounded_counts",
                    ],
                    "source_text": False,
                    "coordinates": False,
                    "labels": False,
                    "evaluator_answer": False,
                },
                "promotion": PROMOTION,
            },
            kind="event_sidecar",
        )
        _write(
            source_dir / f"shard_{shard_index:03d}.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "schema_version": "pg527-imr-source-audit-sidecar-v1",
                "local_only": True,
                "shard_index": shard_index,
                "rows": source_rows,
                "model_view": {
                    "readable_by_model": False,
                    "source_text": False,
                    "coordinates": False,
                    "labels": False,
                    "evaluator_answer": False,
                },
                "audit_view": {
                    "raw_source_and_pointers": True,
                    "human_review_path": True,
                },
                "promotion": PROMOTION,
            },
            kind="source_audit_sidecar",
        )
        event_paths.append(event_relative)
        source_paths.append(source_relative)

    context_hashes = [str(row["context_sha256"]) for row in rows]
    source_hashes = [str(row["human_annotation"]["source_sha256"]) for row in rows]
    event_counts = [int(row["model_input"]["event_count"]) for row in rows]
    candidate_counts = [int(row["model_input"]["candidate_count"]) for row in rows]
    path_lengths = [
        len(path)
        for relative in source_paths
        for entry in read_verified(ROOT / relative)["rows"].values()
        for path in entry["parser_path_provenance"]["paths"]
    ]
    scope_edges = sum(
        int(row["scope_boundary_audit"]["cross_scope_cfg_edges"]) for row in rows
    )
    missing_endpoints = sum(
        int(row["scope_boundary_audit"]["missing_cfg_endpoints"]) for row in rows
    )
    counts = {
        "train_rows": len(splits["train"]),
        "dev_rows": len(splits["dev"]),
        "holdout_rows": len(splits["holdout"]),
        "ood_rows": len(splits["ood"]),
        "total_rows": len(rows),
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
        "note_min": min(int(row["model_input"]["note_count"]) for row in rows),
        "note_max": max(int(row["model_input"]["note_count"]) for row in rows),
        "path_event_min": min(path_lengths),
        "path_event_max": max(path_lengths),
        "candidate_min": min(candidate_counts),
        "candidate_max": max(candidate_counts),
        "cross_scope_cfg_edges": scope_edges,
        "missing_cfg_endpoints": missing_endpoints,
    }
    if any(
        counts[key]
        for key in (
            "exact_context_overlap",
            "source_hash_overlap",
            "cross_scope_cfg_edges",
            "missing_cfg_endpoints",
        )
    ):
        raise ValueError("PG-527 source/context/scope isolation contract failed")
    group_hashes = {
        group: digest(
            sorted(
                str(row["human_annotation"]["source_sha256"])
                for row in rows
                if row["source_group"] == group
            )
        )
        for group in ALL_GROUPS
    }
    return _write(
        output_path,
        {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": "pg527-iterative-memory-v1",
            "local_only": True,
            "sampling_seed": int(seed),
            "event_dim": EVENT_DIM,
            "events_per_note": EVENTS_PER_NOTE,
            "max_events": MAX_STREAM_EVENTS,
            "max_notes": MAX_STREAM_NOTES,
            "max_path_events": MAX_PATH_EVENTS,
            "source_groups": {group: GROUP_SPLIT[group] for group in ALL_GROUPS},
            "source_group_hashes": group_hashes,
            "splits": splits,
            "sidecars": {
                "event_paths": event_paths,
                "source_audit_paths": source_paths,
            },
            "counts": counts,
            "model_context_contract": {
                "allowed_keys": sorted(ALLOWED_MODEL_KEYS),
                "forbidden_keys": sorted(FORBIDDEN_MODEL_KEYS),
                "source_text": False,
                "coordinates": False,
                "labels": False,
                "evaluator_answer": False,
                "full_parser_stream_retained": True,
                "opaque_stream_key": True,
            },
            "iterative_memory_contract": {
                "fixed_memory_slots": 8,
                "query_conditioned_steps": [0, 2, 4, 6],
                "deterministic": True,
                "new_output_heads": 0,
                "target_in_model_context": False,
                "full_stream_is_lossless_sidecar": True,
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
        },
        kind="dataset",
    )


__all__ = [
    "ALL_GROUPS",
    "ALLOWED_MODEL_KEYS",
    "DEV_GROUPS",
    "EVENTS_PER_NOTE",
    "EVENT_DIM",
    "FORBIDDEN_MODEL_KEYS",
    "GROUP_SPLIT",
    "HOLDOUT_GROUPS",
    "MAX_PATH_EVENTS",
    "MAX_STREAM_EVENTS",
    "MAX_STREAM_NOTES",
    "OOD_GROUPS",
    "PROMOTION",
    "ROOT",
    "TRAIN_GROUPS",
    "build_dataset",
    "digest",
    "file_hash",
    "read_verified",
]
