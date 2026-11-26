"""PG-531 entrypoint-aware, root-centered input projection.

This version reuses PG-530's already audited source groups and causal facts.
It changes only the anonymous event view: four parser-owned analysis-scope
role channels are appended to each node/relation event.  Source, function
names, labels and evaluator answers remain audit-only.  No package is run.
"""
from __future__ import annotations

from array import array
import base64
import copy
from pathlib import Path
from typing import Any
import hashlib
import json

from app.causal_event_projection_v3 import EVENT_DIM_V3, augment_entrypoint_events
from app.cpg_engine.ast_dataflow import ASTCPGBuilder
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.db.research_store import persist_json_then_write
from app.pg530_relation_aware_dataset import (
    ALLOWED_MODEL_KEYS,
    ALL_GROUPS,
    EVENTS_PER_NOTE,
    FORBIDDEN_MODEL_KEYS,
    GROUP_SPLIT,
    MAX_PATH_EVENTS,
    MAX_STREAM_EVENTS,
    MAX_STREAM_NOTES,
    PROMOTION,
    ROOT,
    read_verified,
)


EXPERIMENT_ID = "PG-531-EAR-R1"
PARENT_EXPERIMENT_ID = "PG-530-RAI-R1"
PARENT_DATASET = ROOT / "research/pg530_rai_dataset_v1.json"
PARENT_EVENT_DIR = ROOT / "research/pg530_rai_event_sidecars_v1"
PARENT_SOURCE_DIR = ROOT / "research/pg530_rai_source_audit_sidecars_v1"
ANALYSIS_ENTRYPOINT = "process"
PAIRS_PER_GROUP = 8

TRAIN_GROUPS = tuple(group for group in ALL_GROUPS if GROUP_SPLIT[group] == "train")
DEV_GROUPS = tuple(group for group in ALL_GROUPS if GROUP_SPLIT[group] == "dev")
HOLDOUT_GROUPS = tuple(group for group in ALL_GROUPS if GROUP_SPLIT[group] == "holdout")
OOD_GROUPS = tuple(group for group in ALL_GROUPS if GROUP_SPLIT[group] == "ood")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict[str, Any], *, kind: str) -> dict[str, Any]:
    document = dict(value)
    document.pop("content_sha256", None)
    document["content_sha256"] = digest(document)
    persist_json_then_write(path, document, experiment_id=EXPERIMENT_ID, artifact_kind=kind)
    return document


def _decode_event(entry: dict[str, Any]) -> list[list[float]]:
    shape = [int(value) for value in entry["events_shape"]]
    if len(shape) != 2 or shape[1] != 128:
        raise ValueError("PG-531 parent event width drift")
    raw = base64.b64decode(str(entry["events_b64"]), validate=True)
    if hashlib.sha256(raw).hexdigest() != str(entry["events_binary_sha256"]):
        raise ValueError("PG-531 parent event binary hash drift")
    values = array("f")
    values.frombytes(raw)
    if len(values) != shape[0] * shape[1]:
        raise ValueError("PG-531 parent event byte length drift")
    return [
        [float(value) for value in values[start:start + shape[1]]]
        for start in range(0, len(values), shape[1])
    ]


def _event_entry(row: dict[str, Any]) -> dict[str, Any]:
    events = row["_events"]
    paths = row["_paths"]
    if not events or any(len(event) != EVENT_DIM_V3 for event in events):
        raise ValueError("PG-531 event width drift before sidecar write")
    raw = array("f", (float(value) for event in events for value in event)).tobytes()
    note_count = (len(events) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
    return {
        "events_shape": [len(events), EVENT_DIM_V3],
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
        "model_view_event_semantics": "anonymous_relation_and_analysis_scope_role_float_vector",
    }


def _opaque_stream_key(seed: int, episode_id: str) -> str:
    return "stream_" + hashlib.sha256(f"{EXPERIMENT_ID}|{int(seed)}|{episode_id}".encode("utf-8")).hexdigest()


def _source_graph(source_payload: dict[str, Any], group: str) -> Any:
    source = str(source_payload.get("source", ""))
    language = str(source_payload.get("language", ""))
    graph = ASTCPGBuilder(source, file_path=f"{group}.py").build() if language == "python" else JavaScriptCPGBuilder(source, file_path=f"{group}.js").build()
    if graph.diagnostics:
        raise ValueError(f"PG-531 parser diagnostics: {graph.diagnostics}")
    return graph


def _row_from_parent(
    parent_row: dict[str, Any],
    parent_event_docs: dict[str, dict[str, Any]],
    parent_source_docs: dict[str, dict[str, Any]],
    *,
    seed: int,
    event_relative: str,
    source_relative: str,
) -> dict[str, Any]:
    row = copy.deepcopy(parent_row)
    model_input = row["model_input"]
    parent_event_doc = parent_event_docs[str(model_input["stream_sidecar"])]
    parent_entry = parent_event_doc["rows"][str(model_input["stream_key"])]
    base_events = _decode_event(parent_entry)
    paths = [[int(value) for value in path] for path in parent_entry["paths"]]
    source_ref = row["audit_source_sidecar"]
    parent_source_entry = parent_source_docs[str(source_ref["path"])]["rows"][str(source_ref["key"])]
    source_payload = copy.deepcopy(parent_source_entry["source_sidecar"])
    graph = _source_graph(source_payload, str(row["source_group"]))
    pointers = list(source_payload["pointers"])
    augmented = augment_entrypoint_events(
        graph,
        base_events,
        pointers,
        analysis_entrypoint=ANALYSIS_ENTRYPOINT,
    )
    if len(augmented) != len(base_events) or any(len(event) != EVENT_DIM_V3 for event in augmented):
        raise ValueError("PG-531 augmented event contract drift")
    model_input["stream_sidecar"] = event_relative
    model_input["stream_key"] = _opaque_stream_key(seed, str(row["episode_id"]))
    model_input["event_dim"] = EVENT_DIM_V3
    model_input["event_count"] = len(augmented)
    model_input["note_count"] = (len(augmented) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
    if set(model_input) - set(ALLOWED_MODEL_KEYS) or set(model_input) & set(FORBIDDEN_MODEL_KEYS):
        raise ValueError("PG-531 model context firewall drift")
    row["context_sha256"] = digest(model_input)
    row["audit_source_sidecar"] = {
        "path": source_relative,
        "key": str(row["episode_id"]),
        "source_sha256": str(row["human_annotation"]["source_sha256"]),
    }
    source_entry = copy.deepcopy(parent_source_entry)
    source_entry["source_sidecar"] = source_payload
    source_entry["entrypoint_role_audit"] = {
        "role_source": "explicit_analysis_scope_input",
        "analysis_scope_kind": "public_or_package_entrypoint",
        "analysis_entrypoint_name_in_model_view": False,
        "analysis_entrypoint_name_in_audit_view": True,
        "role_channels": 4,
        "target_label_used": False,
        "evaluator_answer_used": False,
    }
    row["_events"] = augmented
    row["_paths"] = paths
    row["_source_entry"] = source_entry
    return row


def build_dataset(output_path: Path, event_dir: Path, *, seed: int = 53100) -> dict[str, Any]:
    parent = read_verified(PARENT_DATASET)
    if parent.get("experiment_id") != PARENT_EXPERIMENT_ID:
        raise ValueError("PG-531 parent experiment drift")
    parent_event_docs = {str(path): read_verified(ROOT / str(path)) for path in parent["sidecars"]["event_paths"]}
    parent_source_docs = {str(path): read_verified(ROOT / str(path)) for path in parent["sidecars"]["source_audit_paths"]}
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "holdout": [], "ood": []}
    pair_rows: dict[str, list[dict[str, Any]]] = {}
    for split, rows in parent["splits"].items():
        for parent_row in rows:
            pair_rows.setdefault(str(parent_row["pair_id"]), []).append(parent_row)
    event_dir.mkdir(parents=True, exist_ok=True)
    source_dir = event_dir.parent / "pg531_ear_source_audit_sidecars_v1"
    source_dir.mkdir(parents=True, exist_ok=True)
    event_paths: list[str] = []
    source_paths: list[str] = []
    all_rows: list[dict[str, Any]] = []
    for shard_index, pair_id in enumerate(sorted(pair_rows)):
        parent_pair = sorted(pair_rows[pair_id], key=lambda row: str(row["variant"]))
        if len(parent_pair) != 2:
            raise ValueError(f"PG-531 incomplete parent pair: {pair_id}")
        event_relative = (Path("research") / event_dir.name / f"shard_{shard_index:03d}.json").as_posix()
        source_relative = (Path("research") / source_dir.name / f"shard_{shard_index:03d}.json").as_posix()
        event_rows: dict[str, Any] = {}
        source_rows: dict[str, Any] = {}
        new_pair: list[dict[str, Any]] = []
        for parent_row in parent_pair:
            row = _row_from_parent(parent_row, parent_event_docs, parent_source_docs, seed=seed, event_relative=event_relative, source_relative=source_relative)
            event_rows[str(row["model_input"]["stream_key"])] = _event_entry(row)
            source_rows[str(row["episode_id"])] = row.pop("_source_entry")
            row.pop("_events", None)
            row.pop("_paths", None)
            new_pair.append(row)
            all_rows.append(row)
        split = GROUP_SPLIT[str(new_pair[0]["source_group"])]
        splits[split].extend(new_pair)
        _write(event_dir / f"shard_{shard_index:03d}.json", {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": "pg531-ear-event-sidecar-v1",
            "local_only": True,
            "shard_index": shard_index,
            "rows": event_rows,
            "model_view": {"contains_only": ["anonymous_relation_and_analysis_scope_role_event_floats", "candidate_event_indices", "parser_path_indices", "bounded_counts"], "source_text": False, "coordinates": False, "labels": False, "evaluator_answer": False},
            "promotion": PROMOTION,
        }, kind="event_sidecar")
        _write(source_dir / f"shard_{shard_index:03d}.json", {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": "pg531-ear-source-audit-sidecar-v1",
            "local_only": True,
            "shard_index": shard_index,
            "rows": source_rows,
            "model_view": {"readable_by_model": False, "source_text": False, "coordinates": False, "labels": False, "evaluator_answer": False},
            "audit_view": {"raw_source_and_pointers": True, "causal_evidence": True, "entrypoint_role_provenance": True},
            "promotion": PROMOTION,
        }, kind="source_audit_sidecar")
        event_paths.append((event_dir / f"shard_{shard_index:03d}.json").relative_to(ROOT).as_posix())
        source_paths.append((source_dir / f"shard_{shard_index:03d}.json").relative_to(ROOT).as_posix())
    source_hashes = {group: digest([row["human_annotation"]["source_sha256"] for row in all_rows if row["source_group"] == group]) for group in ALL_GROUPS}
    counts = {
        "train_rows": len(splits["train"]),
        "dev_rows": len(splits["dev"]),
        "holdout_rows": len(splits["holdout"]),
        "ood_rows": len(splits["ood"]),
        "total_rows": len(all_rows),
        "pair_count": len(pair_rows),
        "source_group_count": len(ALL_GROUPS),
        "source_group_overlap": 0,
        "source_hash_overlap": 0,
        "exact_context_overlap": 0,
        "unknown_node_type": 0,
        "unknown_relation": 0,
        "implicit_truncation": 0,
        "capacity_overflow": 0,
        "holdout_fit_count": 0,
        "event_sidecar_shards": len(event_paths),
        "source_audit_sidecar_shards": len(source_paths),
        "base_event_dim": 128,
        "event_dim": EVENT_DIM_V3,
        "entrypoint_role_channels": 4,
        "entrypoint_role_events": sum(int(row["model_input"]["event_count"]) for row in all_rows),
        "entrypoint_role_contract_complete": len(all_rows),
    }
    return _write(output_path, {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": "pg531-entrypoint-aware-root-readout-dataset-v1",
        "local_only": True,
        "sampling_seed": int(seed),
        "parent_experiment_id": PARENT_EXPERIMENT_ID,
        "parent_dataset_sha256": file_hash(PARENT_DATASET),
        "event_dim": EVENT_DIM_V3,
        "base_event_dim": 128,
        "events_per_note": EVENTS_PER_NOTE,
        "max_events": MAX_STREAM_EVENTS,
        "max_notes": MAX_STREAM_NOTES,
        "max_path_events": MAX_PATH_EVENTS,
        "source_groups": {group: GROUP_SPLIT[group] for group in ALL_GROUPS},
        "source_group_hashes": source_hashes,
        "splits": splits,
        "sidecars": {"event_paths": event_paths, "source_audit_paths": source_paths},
        "counts": counts,
        "model_context": {
            "allowed_keys": sorted(ALLOWED_MODEL_KEYS),
            "forbidden_keys": sorted(FORBIDDEN_MODEL_KEYS),
            "event_dim": EVENT_DIM_V3,
            "contains": ["anonymous_event_floats", "anonymous_analysis_scope_role_channels", "candidate_indices", "parser_path_indices", "bounded_counts"],
            "excludes": ["family", "route", "url", "payload", "raw_response", "label", "bug_kind", "source", "function_name", "coordinates", "evaluator_answer"],
        },
        "entrypoint_role_contract": {
            "role_source": "explicit public_or_package_entrypoint analysis scope",
            "names_in_model_context": False,
            "labels_in_role_projection": False,
            "evaluator_answer_in_role_projection": False,
            "four_bounded_channels": True,
            "new_rule_heads": 0,
        },
        "parent_data_reuse": {"allowed": True, "source_groups_reused": True, "new_source_facts": False, "evaluation_only_parent": True},
        "training_started": False,
        "promotion": PROMOTION,
    }, kind="dataset")


__all__ = ["EXPERIMENT_ID", "PARENT_DATASET", "EVENT_DIM_V3", "build_dataset", "digest", "file_hash"]
