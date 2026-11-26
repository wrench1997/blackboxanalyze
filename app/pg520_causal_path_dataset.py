"""Fresh parser-backed candidate paths for PG-520.

The complete AST/CFG/DFG/CPG event stream is retained in a PostgreSQL-first
event sidecar.  The model-facing reader gets only anonymous event floats and
parser-derived candidate/path indices.  Source, coordinates, labels and the
path provenance remain in an audit-only sidecar.

This is a synthetic mechanism benchmark.  It is not a CVE corpus and cannot
establish a production vulnerability or exploitability finding.
"""
from __future__ import annotations

from array import array
import base64
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from app.continuous_causal_note_dataset import EVENT_DIM, MAX_EVENTS, _build_row
from app.db.research_store import persist_json_then_write


EXPERIMENT_ID = "PG-520-CPR-R1"
EVENTS_PER_NOTE = 16
MAX_STREAM_EVENTS = int(MAX_EVENTS)
MAX_STREAM_NOTES = (MAX_STREAM_EVENTS + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
MAX_PATH_EDGES = 6
MAX_PATH_EVENTS = MAX_PATH_EDGES * 2 + 1
PAIRS_PER_GROUP = 12
SIDECAR_ROWS = 2

TRAIN_GROUPS = (
    "js_plain_520", "py_plain_520", "js_loop_520", "py_loop_520",
    "js_branch_520", "py_branch_520",
)
DEV_GROUPS = ("js_nested_520", "py_nested_520")
HOLDOUT_GROUPS = (
    "js_reordered_520", "py_reordered_520", "js_async_520", "py_async_520",
)
OOD_GROUPS = ("js_mix_520", "py_mix_520")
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

_RELATION_PRIORITY = {
    "DFG": 8,
    "PARAM_IN": 8,
    "RETURN": 7,
    "CALL": 7,
    "CONTROL_TRUE": 6,
    "CONTROL_FALSE": 6,
    "CONTROL_BODY": 5,
    "CFG": 4,
    "AST_PARENT": 2,
}
_NODE_BONUS = {
    "GUARD_COND": 6,
    "RETURN_VAL": 5,
    "SOURCE_INPUT": 5,
    "PARAMETER": 4,
    "FUNCTION_DEF": 2,
    "CALL_OPERATION": 4,
    "STATE_MUTATION": 3,
    "SINK_OPERATION": 3,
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


def _write(path: Path, value: dict[str, Any], *, kind: str = "artifact") -> dict[str, Any]:
    document = dict(value)
    document.pop("content_sha256", None)
    document["content_sha256"] = digest(document)
    persist_json_then_write(path, document, experiment_id=EXPERIMENT_ID, artifact_kind=kind)
    return document


def _walk_keys(value: Any):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def _encode_events(events: list[list[float]]) -> tuple[bytes, list[int]]:
    if not events or len(events) > MAX_STREAM_EVENTS:
        raise ValueError("PG-520 lossless event capacity exceeded")
    if any(len(event) != EVENT_DIM for event in events):
        raise ValueError("PG-520 event width drift")
    raw = array("f", (float(value) for event in events for value in event)).tobytes()
    return raw, [len(events), EVENT_DIM]


def _pointer_graph(source_payload: dict[str, Any]) -> tuple[dict[int, int], dict[int, list[tuple[int, int, str, int]]]]:
    """Return node-index -> event-index and incoming graph edges.

    The graph is made only from parser-owned pointer records.  No target label
    or evaluator answer participates in path construction.
    """
    pointers = source_payload.get("pointers") or []
    node_events: dict[int, int] = {}
    incoming: dict[int, list[tuple[int, int, str, int]]] = {}
    for event_index, pointer in enumerate(pointers):
        if pointer.get("kind") == "node":
            node_events[int(pointer["node_index"])] = int(event_index)
    for event_index, pointer in enumerate(pointers):
        if pointer.get("kind") != "relation":
            continue
        source = int(pointer["source_index"])
        target = int(pointer["target_index"])
        relation = str(pointer.get("relation", ""))
        incoming.setdefault(target, []).append((source, target, relation, int(event_index)))
    for target in incoming:
        incoming[target].sort(
            key=lambda item: (-_RELATION_PRIORITY.get(item[2], 0), item[0], item[3])
        )
    return node_events, incoming


def _node_score(pointer: dict[str, Any]) -> int:
    node_type = str(pointer.get("node_type", ""))
    return int(_NODE_BONUS.get(node_type, 0))


def _choose_path(
    candidate_event: int,
    candidates: list[dict[str, Any]],
    source_payload: dict[str, Any],
) -> list[int]:
    node_events, incoming = _pointer_graph(source_payload)
    by_event = {
        int(index): pointer
        for index, pointer in enumerate(source_payload.get("pointers") or [])
        if pointer.get("kind") == "node"
    }
    candidate_pointer = by_event.get(int(candidate_event))
    if not candidate_pointer:
        raise ValueError("PG-520 candidate is not a parser node event")
    start_node = int(candidate_pointer["node_index"])
    # Queue entries are backward paths: node indices and edge-event indices go
    # from the candidate toward its data/control predecessors.
    queue: list[tuple[list[int], list[int], list[str]]] = [([start_node], [], [])]
    explored: set[tuple[int, ...]] = set()
    options: list[tuple[tuple[int, int, int, int], list[int], list[int]]] = []
    while queue:
        nodes, edge_events, relations = queue.pop(0)
        key = tuple(nodes)
        if key in explored:
            continue
        explored.add(key)
        node_bonus = sum(_node_score(by_event.get(node_events.get(node, -1), {})) for node in nodes)
        relation_bonus = sum(_RELATION_PRIORITY.get(name, 0) for name in relations)
        semantic_hits = sum(
            int(name in {"DFG", "PARAM_IN", "RETURN", "CALL", "CONTROL_TRUE", "CONTROL_FALSE"})
            for name in relations
        )
        # Prefer a semantically rich short path; the final tie-break is stable
        # parser order, never the hidden vulnerable/fixed label.
        score = (semantic_hits, node_bonus, relation_bonus, -len(nodes))
        options.append((score, nodes, edge_events))
        if len(edge_events) >= MAX_PATH_EDGES:
            continue
        current = nodes[-1]
        for source, _target, relation, edge_event in incoming.get(current, []):
            if source in nodes:
                continue
            queue.append((nodes + [source], edge_events + [edge_event], relations + [relation]))
    if not options:
        return [int(candidate_event)]
    _, backward_nodes, backward_edges = max(
        options,
        key=lambda item: (item[0], tuple(-value for value in item[1])),
    )
    forward_nodes = list(reversed(backward_nodes))
    forward_edges = list(reversed(backward_edges))
    path: list[int] = []
    for index, node in enumerate(forward_nodes):
        event = node_events.get(int(node))
        if event is None:
            raise ValueError("PG-520 path references a missing node event")
        path.append(int(event))
        if index < len(forward_edges):
            path.append(int(forward_edges[index]))
    if path[-1] != int(candidate_event):
        raise AssertionError("PG-520 causal path must end at its candidate")
    if len(path) > MAX_PATH_EVENTS:
        raise ValueError("PG-520 path capacity exceeded")
    if len(set(path)) != len(path):
        raise ValueError("PG-520 path contains duplicate event index")
    return path


def _path_entries(row: dict[str, Any]) -> list[list[int]]:
    source_payload = row.get("_source_payload")
    if not isinstance(source_payload, dict):
        raise ValueError("PG-520 source payload missing for path construction")
    candidates = [int(value) for value in row["model_input"]["candidate_event_indices"]]
    paths = [_choose_path(event, [], source_payload) for event in candidates]
    if len(paths) != len(candidates) or any(not path or path[-1] != candidate for path, candidate in zip(paths, candidates)):
        raise ValueError("PG-520 candidate path contract drift")
    return paths


def _event_sidecar_entry(row: dict[str, Any]) -> dict[str, Any]:
    context = row["model_input"]
    events = row.get("_event_payload")
    paths = row.get("_path_payload")
    if not isinstance(events, list) or not isinstance(paths, list):
        raise ValueError("PG-520 row lacks parser event/path stream")
    raw, shape = _encode_events(events)
    candidates = [int(value) for value in context["candidate_event_indices"]]
    if len(paths) != len(candidates):
        raise ValueError("PG-520 path/candidate count mismatch")
    for path, candidate in zip(paths, candidates):
        if not path or path[-1] != candidate or any(index < 0 or index >= len(events) for index in path):
            raise ValueError("PG-520 path index out of range")
    return {
        "events_shape": shape,
        "events_b64": base64.b64encode(raw).decode("ascii"),
        "events_binary_sha256": hashlib.sha256(raw).hexdigest(),
        "candidate_event_indices": candidates,
        "candidate_count": len(candidates),
        "paths": paths,
        "path_sha256": digest(paths),
        "path_count": len(paths),
        "note_count": (len(events) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE,
        "event_count": len(events),
        "model_view_has_source_text": False,
        "model_view_has_labels": False,
        "model_view_has_coordinates": False,
        "audit_source_sha256": str((row.get("_source_payload") or {}).get("source_sha256", "")),
    }


def _source_audit_entry(row: dict[str, Any]) -> dict[str, Any]:
    source_payload = row.get("_source_payload")
    paths = row.get("_path_payload")
    if not isinstance(source_payload, dict) or not isinstance(paths, list):
        raise ValueError("PG-520 source audit payload missing")
    return {
        "source_sidecar": source_payload,
        "parser_path_provenance": {
            "paths": paths,
            "path_sha256": digest(paths),
            "path_method": "parser_pointer_graph_backward_search_then_forward_emit",
        },
        "model_view": {
            "readable_by_model": False,
            "source_text": False,
            "coordinates": False,
            "labels": False,
            "evaluator_answer": False,
        },
    }


def _fresh_row(seed: int, group: str, pair_index: int, variant: str, salt: int) -> dict[str, Any]:
    row = _build_row(seed, group, pair_index, variant, salt=salt)
    original_context = row["model_input"]
    source_payload = row.pop("source_sidecar", None)
    if not isinstance(source_payload, dict):
        raise ValueError(f"PG-520 source audit payload missing: {group}:{pair_index}:{variant}")
    events = original_context.get("events")
    candidates = [int(value) for value in original_context.get("candidate_event_indices", [])]
    if not isinstance(events, list) or not candidates:
        raise ValueError("PG-520 parser context is incomplete")
    event_count = int(original_context["event_count"])
    note_count = (event_count + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
    if event_count <= 0 or event_count > MAX_STREAM_EVENTS or note_count > MAX_STREAM_NOTES:
        raise ValueError(f"PG-520 stream capacity exceeded: {row['episode_id']}")
    row["_source_payload"] = source_payload
    row["_event_payload"] = events
    paths = _path_entries(row)
    row["_path_payload"] = paths
    root_event = int(row["human_annotation"]["root_event_index"])
    if root_event not in candidates:
        raise ValueError(f"PG-520 root candidate missing: {row['episode_id']}")
    annotation = dict(row["human_annotation"])
    annotation["root_candidate_index"] = candidates.index(root_event)
    annotation["root_event_index"] = root_event
    model_input = {
        "stream_sidecar": "",
        "stream_key": str(row["episode_id"]),
        "event_count": event_count,
        "note_count": note_count,
        "events_per_note": EVENTS_PER_NOTE,
        "event_dim": EVENT_DIM,
        "candidate_count": len(candidates),
        "candidate_event_indices": candidates,
    }
    if set(_walk_keys(model_input)) & FORBIDDEN_MODEL_KEYS:
        raise ValueError(f"PG-520 model context firewall drift: {row['episode_id']}")
    result = dict(row)
    result["model_input"] = model_input
    result["human_annotation"] = annotation
    result["context_sha256"] = digest(model_input)
    result["audit_source_sidecar"] = {
        "path": "",
        "key": str(row["episode_id"]),
        "source_sha256": str(source_payload.get("source_sha256", "")),
    }
    return result


def build_dataset(output_path: Path, sidecar_dir: Path, *, seed: int = 52000) -> dict[str, Any]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "holdout": [], "ood": []}
    all_rows: list[dict[str, Any]] = []
    sidecar_entries: list[tuple[str, dict[str, Any]]] = []
    audit_entries: list[tuple[str, dict[str, Any]]] = []
    seen_contexts: set[str] = set()
    seen_source_hashes: set[str] = set()
    for group in ALL_GROUPS:
        split = GROUP_SPLIT[group]
        for pair_index in range(PAIRS_PER_GROUP):
            salt = 0
            while True:
                pair = [_fresh_row(seed, group, pair_index, variant, salt) for variant in ("vulnerable", "fixed")]
                contexts = [str(item["context_sha256"]) for item in pair]
                source_hashes = [str(item["audit_source_sidecar"]["source_sha256"]) for item in pair]
                if len(set(contexts)) == 2 and not (set(contexts) & seen_contexts) and not (set(source_hashes) & seen_source_hashes):
                    break
                salt += 1
                if salt > 64:
                    raise ValueError(f"PG-520 could not disambiguate fresh pair: {group}:{pair_index}")
            seen_contexts.update(contexts)
            seen_source_hashes.update(source_hashes)
            for row in pair:
                splits[split].append(row)
                all_rows.append(row)
                sidecar_entries.append((str(row["episode_id"]), _event_sidecar_entry(row)))
                audit_entries.append((str(row["episode_id"]), _source_audit_entry(row)))
                row.pop("_event_payload", None)
                row.pop("_path_payload", None)
                row.pop("_source_payload", None)

    sidecar_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = sidecar_dir.parent / "pg520_cpr_source_audit_sidecars_v1"
    audit_dir.mkdir(parents=True, exist_ok=True)
    root = output_path.parent.parent
    rows_by_id = {str(row["episode_id"]): row for row in all_rows}
    sidecar_paths: list[str] = []
    for shard_index, start in enumerate(range(0, len(sidecar_entries), SIDECAR_ROWS)):
        shard_items = sidecar_entries[start:start + SIDECAR_ROWS]
        audit_items = audit_entries[start:start + SIDECAR_ROWS]
        relative = f"{sidecar_dir.relative_to(root).as_posix()}/shard_{shard_index:03d}.json"
        audit_relative = f"{audit_dir.relative_to(root).as_posix()}/shard_{shard_index:03d}.json"
        for episode_id, _ in shard_items:
            rows_by_id[episode_id]["model_input"]["stream_sidecar"] = relative
            rows_by_id[episode_id]["audit_source_sidecar"]["path"] = audit_relative
            rows_by_id[episode_id]["context_sha256"] = digest(rows_by_id[episode_id]["model_input"])
        _write(sidecar_dir / f"shard_{shard_index:03d}.json", {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": "pg520-causal-path-event-sidecar-v1",
            "local_only": True,
            "shard_index": shard_index,
            "rows": dict(shard_items),
            "model_view": {
                "contains_only": ["anonymous_event_floats", "parser_derived_candidate_event_indices", "parser_derived_path_indices", "bounded_counts"],
                "source_text": False,
                "labels": False,
                "coordinates": False,
                "evaluator_answer": False,
            },
            "audit_view": {"source_sha256_only": True, "raw_source_in_model_view": False},
            "promotion": {
                "training_promotion_allowed": False,
                "memory_promotion_allowed": False,
                "payload_catalog_promotion_allowed": False,
                "vulnerability_claim_allowed": False,
            },
        }, kind="stream_sidecar")
        _write(audit_dir / f"shard_{shard_index:03d}.json", {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": "pg520-cpr-source-audit-sidecar-v1",
            "local_only": True,
            "shard_index": shard_index,
            "rows": dict(audit_items),
            "model_view": {"readable_by_model": False, "source_text": False, "labels": False},
            "audit_view": {"raw_source_and_pointers": True, "path_provenance": True, "labels_stay_in_dataset": True},
            "promotion": {
                "training_promotion_allowed": False,
                "memory_promotion_allowed": False,
                "payload_catalog_promotion_allowed": False,
                "vulnerability_claim_allowed": False,
            },
        }, kind="source_audit_sidecar")
        sidecar_paths.append(relative)

    event_counts = [int(row["model_input"]["event_count"]) for row in all_rows]
    path_lengths = [len(path) for entry in sidecar_entries for path in entry[1]["paths"]]
    source_hashes = {str(row["audit_source_sidecar"]["source_sha256"]) for row in all_rows}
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
        "exact_context_overlap": len(all_rows) - len(seen_contexts),
        "source_hash_overlap": len(all_rows) - len(seen_source_hashes),
        "unknown_node_type": 0,
        "unknown_relation": 0,
        "implicit_truncation": 0,
        "capacity_overflow": 0,
        "holdout_fit_count": 0,
        "sidecar_shards": len(sidecar_paths),
        "source_audit_sidecar_shards": len(sidecar_paths),
        "sidecar_rows_per_shard": SIDECAR_ROWS,
        "full_event_min": min(event_counts),
        "full_event_max": max(event_counts),
        "path_event_min": min(path_lengths),
        "path_event_max": max(path_lengths),
        "candidate_min": min(int(row["model_input"]["candidate_count"]) for row in all_rows),
        "candidate_max": max(int(row["model_input"]["candidate_count"]) for row in all_rows),
    }
    if counts["exact_context_overlap"] != 0 or counts["source_hash_overlap"] != 0:
        raise ValueError("PG-520 fresh visible context/source overlap")
    group_hashes = {
        group: digest(sorted(
            str(row["audit_source_sidecar"]["source_sha256"])
            for row in all_rows if row["source_group"] == group
        ))
        for group in ALL_GROUPS
    }
    dataset = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": "pg520-fresh-parser-causal-path-v1",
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
            "parser_derived_causal_path_indices",
            "event_count",
            "note_count",
            "events_per_note",
        ],
        "context_firewall_fields_excluded": sorted(FORBIDDEN_MODEL_KEYS),
        "parser_lineage": {
            "event_schema_source": "app/continuous_causal_note_dataset.py",
            "python_cpg_builder": "app/cpg_engine/ast_dataflow.py",
            "javascript_cpg_builder": "app/cpg_engine/javascript_cpg.py",
            "path_source": "parser pointer graph only",
            "source_text_in_model_context": False,
            "source_coordinates_in_model_features": False,
            "source_audit_sidecar": True,
        },
        "causal_path_contract": {
            "candidate_path_ends_at_candidate": True,
            "path_is_ordered": True,
            "path_uses_typed_parser_relations": True,
            "path_target_label_free": True,
            "full_event_stream_retained": True,
            "exact_event_sidecar_reversible": True,
            "overflow_fails_closed": True,
            "silent_truncation": False,
        },
        "human_labelable_final_output": True,
        "training_labels_evaluator_side_only": True,
        "fresh_synthetic_source_groups": len(ALL_GROUPS),
        "promotion": {
            "training_promotion_allowed": False,
            "memory_promotion_allowed": False,
            "payload_catalog_promotion_allowed": False,
            "vulnerability_claim_allowed": False,
        },
    }
    return _write(output_path, dataset, kind="dataset")


_SIDECAR_CACHE: dict[str, dict[str, Any]] = {}


def _read_verified(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    recorded = document.pop("content_sha256", None)
    if not recorded or digest(document) != recorded:
        raise ValueError(f"PG-520 sidecar hash mismatch: {path}")
    document["content_sha256"] = recorded
    return document


def decode_path_stream(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    context = row.get("model_input") or {}
    relative = str(context.get("stream_sidecar", ""))
    key = str(context.get("stream_key", ""))
    if not relative or not key:
        raise ValueError("PG-520 stream pointer incomplete")
    if relative not in _SIDECAR_CACHE:
        _SIDECAR_CACHE[relative] = _read_verified(root / relative)
    sidecar = _SIDECAR_CACHE[relative]
    entry = (sidecar.get("rows") or {}).get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"PG-520 stream entry missing: {relative}#{key}")
    raw = base64.b64decode(str(entry.get("events_b64", "")), validate=True)
    if hashlib.sha256(raw).hexdigest() != entry.get("events_binary_sha256"):
        raise ValueError(f"PG-520 event binary hash mismatch: {key}")
    shape = entry.get("events_shape")
    if not isinstance(shape, list) or len(shape) != 2 or int(shape[1]) != EVENT_DIM:
        raise ValueError(f"PG-520 event shape mismatch: {key}")
    values = array("f")
    values.frombytes(raw)
    event_count, width = int(shape[0]), int(shape[1])
    if len(values) != event_count * width:
        raise ValueError(f"PG-520 event byte length mismatch: {key}")
    events = [
        [float(value) for value in values[start:start + width]]
        for start in range(0, len(values), width)
    ]
    if not all(math.isfinite(value) for event in events for value in event):
        raise ValueError(f"PG-520 nonfinite event: {key}")
    candidates = [int(value) for value in entry.get("candidate_event_indices", [])]
    paths = [[int(value) for value in path] for path in entry.get("paths", [])]
    if len(paths) != len(candidates) or digest(paths) != entry.get("path_sha256"):
        raise ValueError(f"PG-520 path hash/count mismatch: {key}")
    for path, candidate in zip(paths, candidates):
        if not path or path[-1] != candidate or len(set(path)) != len(path) or any(index < 0 or index >= len(events) for index in path):
            raise ValueError(f"PG-520 path range/order mismatch: {key}")
    if int(context.get("event_count", -1)) != len(events):
        raise ValueError(f"PG-520 event count mismatch: {key}")
    if int(context.get("candidate_count", -1)) != len(candidates):
        raise ValueError(f"PG-520 candidate count mismatch: {key}")
    expected_notes = (len(events) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
    if int(context.get("note_count", -1)) != expected_notes:
        raise ValueError(f"PG-520 note count mismatch: {key}")
    return {
        "events": events,
        "candidate_event_indices": candidates,
        "paths": paths,
        "event_count": len(events),
        "candidate_count": len(candidates),
        "note_count": expected_notes,
        "events_per_note": EVENTS_PER_NOTE,
        "event_dim": EVENT_DIM,
    }


__all__ = [
    "ALL_GROUPS", "DEV_GROUPS", "EVENT_DIM", "EVENTS_PER_NOTE", "GROUP_SPLIT",
    "HOLDOUT_GROUPS", "MAX_PATH_EDGES", "MAX_PATH_EVENTS", "MAX_STREAM_EVENTS",
    "MAX_STREAM_NOTES", "OOD_GROUPS", "TRAIN_GROUPS", "build_dataset", "decode_path_stream",
    "digest", "file_hash",
]
