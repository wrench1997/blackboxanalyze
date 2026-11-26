"""Lossless-sidecar, sparse graph view for PG-517-SGNE.

The parser/CPG remains the source of truth.  This module derives a compact
neural view consisting of typed nodes, bidirectional typed edges, candidate
node indices and a bounded note count.  It deliberately does not turn the
graph into a text prompt: source/pointer/evaluator data stays in the audit
sidecar, while the model receives only anonymous numeric tensors.
"""
from __future__ import annotations

from array import array
import base64
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from app.continuous_causal_note_dataset import EVENT_DIM, RELATION_TYPES, SCALAR_BASE
from app.db.research_store import persist_json_then_write


EXPERIMENT_ID = "PG-517-SGNE-R1"
GRAPH_EVENT_DIM = EVENT_DIM
EDGE_DIM = 21
NOTE_NODE_LIMIT = 32
MAX_GRAPH_NODES = 512
MAX_GRAPH_EDGES = 2048
MAX_GRAPH_NOTES = 32
SIDECAR_ROWS = 2
_SIDECAR_CACHE: dict[str, dict[str, Any]] = {}


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_verified(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    recorded = document.pop("content_sha256", None)
    if not recorded or digest(document) != recorded:
        raise ValueError(f"PG-517 artifact internal hash mismatch: {path}")
    document["content_sha256"] = recorded
    return document


def write_artifact(path: Path, value: dict[str, Any], kind: str) -> dict[str, Any]:
    document = dict(value)
    document.pop("content_sha256", None)
    document["content_sha256"] = digest(document)
    persist_json_then_write(path, document, experiment_id=EXPERIMENT_ID, artifact_kind=kind)
    return document


def _decode_b64(value: str, *, where: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"PG-517 invalid base64 at {where}") from exc


def _decode_floats(raw: bytes, *, where: str) -> list[float]:
    values = array("f")
    values.frombytes(raw)
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"PG-517 nonfinite float at {where}")
    return result


def _decode_ints(raw: bytes, *, where: str) -> list[int]:
    values = array("i")
    values.frombytes(raw)
    return [int(value) for value in values]


def _parent_entry(root: Path, row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    context = row["model_input"]
    relative = str(context["region_sidecar"])
    sidecar_path = root / relative
    if relative not in _SIDECAR_CACHE:
        _SIDECAR_CACHE[relative] = _read_verified(sidecar_path)
    sidecar = _SIDECAR_CACHE[relative]
    key = str(context["region_key"])
    entry = (sidecar.get("rows") or {}).get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"PG-517 parent sidecar entry missing: {relative}#{key}")
    return context, entry


def _full_events(root: Path, row: dict[str, Any]) -> tuple[list[list[float]], dict[str, Any]]:
    context, entry = _parent_entry(root, row)
    raw = _decode_b64(entry["full_events_b64"], where=f"{row['episode_id']}:full_events")
    if hashlib.sha256(raw).hexdigest() != entry.get("full_events_binary_sha256"):
        raise ValueError(f"PG-517 parent full-event hash mismatch: {row['episode_id']}")
    shape = entry.get("full_events_shape")
    if not isinstance(shape, list) or len(shape) != 2 or shape[1] != GRAPH_EVENT_DIM:
        raise ValueError(f"PG-517 parent full-event shape mismatch: {row['episode_id']}")
    flat = _decode_floats(raw, where=f"{row['episode_id']}:full_events")
    expected = int(shape[0]) * int(shape[1])
    if len(flat) != expected:
        raise ValueError(f"PG-517 parent full-event length mismatch: {row['episode_id']}")
    return [flat[index:index + GRAPH_EVENT_DIM] for index in range(0, len(flat), GRAPH_EVENT_DIM)], entry["source_sidecar"]


def _node_features(values: list[float]) -> list[float]:
    if len(values) != GRAPH_EVENT_DIM:
        raise ValueError("PG-517 node feature width drift")
    result = list(values)
    # Whole-file index, absolute byte start and absolute line index are
    # parser coordinates, not semantic evidence.  Graph order, span length,
    # typed nodes and edges retain the logic without leaking decoy placement.
    for offset in (SCALAR_BASE, SCALAR_BASE + 1, SCALAR_BASE + 3):
        if offset < len(result):
            result[offset] = 0.0
    return result


def _edge_feature(
    *,
    relation: str,
    source: int,
    target: int,
    source_pointer: dict[str, Any],
    target_pointer: dict[str, Any],
    variable_slot: int,
    reverse: bool,
) -> list[float]:
    if relation not in RELATION_TYPES:
        raise ValueError(f"PG-517 unregistered relation: {relation}")
    result = [0.0] * EDGE_DIM
    result[RELATION_TYPES.index(relation)] = 1.0
    offset = len(RELATION_TYPES)
    delta = int(target) - int(source)
    result[offset] = float(reverse)
    result[offset + 1] = float(delta > 0)
    result[offset + 2] = float(abs(delta) == 1)
    result[offset + 3] = float(delta < 0)
    result[offset + 4] = math.log1p(abs(delta)) / math.log1p(MAX_GRAPH_NODES)
    result[offset + 5] = float(source_pointer.get("scope") == target_pointer.get("scope"))
    result[offset + 6] = float(int(variable_slot) % 8) / 8.0
    result[offset + 7] = float(bool(source_pointer.get("start_byte") is not None))
    result[offset + 8] = float(bool(target_pointer.get("start_byte") is not None))
    result[offset + 9] = float(source_pointer.get("node_type") == target_pointer.get("node_type"))
    return result


def _graph_entry(root: Path, row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    events, source_sidecar = _full_events(root, row)
    pointers = list(source_sidecar.get("pointers") or [])
    node_pointers = [pointer for pointer in pointers if pointer.get("kind") == "node"]
    node_pointers.sort(key=lambda pointer: int(pointer.get("node_index", -1)))
    node_count = len(node_pointers)
    if node_count <= 0 or node_count > MAX_GRAPH_NODES:
        raise ValueError(f"PG-517 graph node capacity exceeded: {row['episode_id']}")
    event_to_node: dict[int, int] = {}
    node_features: list[list[float]] = []
    for event_index, pointer in enumerate(pointers):
        if pointer.get("kind") != "node":
            continue
        node_index = int(pointer["node_index"])
        event_to_node[event_index] = node_index
        node_event = events[event_index]
        node_features.append(_node_features(node_event))
    if len(node_features) != node_count:
        raise ValueError(f"PG-517 node/event cardinality mismatch: {row['episode_id']}")
    pointer_by_index = {int(pointer["node_index"]): pointer for pointer in node_pointers}

    edge_index: list[list[int]] = [[], []]
    edge_features: list[list[float]] = []
    seen_edges: set[tuple[int, int, str, int, bool]] = set()
    for pointer in pointers:
        if pointer.get("kind") != "relation":
            continue
        original_source = int(pointer["source_index"])
        original_target = int(pointer["target_index"])
        relation = str(pointer["relation"])
        variable_slot = int(pointer.get("variable_slot", 0))
        if original_source not in pointer_by_index or original_target not in pointer_by_index:
            raise ValueError(f"PG-517 edge references missing node: {row['episode_id']}")
        for source, target, reverse in ((original_source, original_target, False), (original_target, original_source, True)):
            key = (source, target, relation, variable_slot, reverse)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            edge_index[0].append(source)
            edge_index[1].append(target)
            left = pointer_by_index[original_source]
            right = pointer_by_index[original_target]
            edge_features.append(_edge_feature(
                relation=relation,
                source=source,
                target=target,
                source_pointer=left,
                target_pointer=right,
                variable_slot=variable_slot,
                reverse=reverse,
            ))
    edge_count = len(edge_features)
    if edge_count <= 0 or edge_count > MAX_GRAPH_EDGES:
        raise ValueError(f"PG-517 graph edge capacity exceeded: {row['episode_id']}")

    candidate_nodes: list[int] = []
    for event_index in source_sidecar.get("candidate_event_indices", []):
        node_index = event_to_node.get(int(event_index))
        if node_index is None:
            raise ValueError(f"PG-517 candidate event is not a node: {row['episode_id']}")
        candidate_nodes.append(node_index)
    if not candidate_nodes or len(candidate_nodes) > node_count:
        raise ValueError(f"PG-517 candidate contract drift: {row['episode_id']}")
    note_count = (node_count + NOTE_NODE_LIMIT - 1) // NOTE_NODE_LIMIT
    if note_count > MAX_GRAPH_NOTES:
        raise ValueError(f"PG-517 note capacity exceeded: {row['episode_id']}")

    node_raw = array("f", (value for node in node_features for value in node)).tobytes()
    edge_index_raw = array("i", (value for axis in edge_index for value in axis)).tobytes()
    edge_raw = array("f", (value for edge in edge_features for value in edge)).tobytes()
    candidate_raw = array("i", candidate_nodes).tobytes()
    graph_payload = {
        "node_shape": [node_count, GRAPH_EVENT_DIM],
        "node_b64": base64.b64encode(node_raw).decode("ascii"),
        "node_binary_sha256": hashlib.sha256(node_raw).hexdigest(),
        "edge_index_shape": [2, edge_count],
        "edge_index_b64": base64.b64encode(edge_index_raw).decode("ascii"),
        "edge_index_binary_sha256": hashlib.sha256(edge_index_raw).hexdigest(),
        "edge_shape": [edge_count, EDGE_DIM],
        "edge_b64": base64.b64encode(edge_raw).decode("ascii"),
        "edge_binary_sha256": hashlib.sha256(edge_raw).hexdigest(),
        "candidate_shape": [len(candidate_nodes)],
        "candidate_b64": base64.b64encode(candidate_raw).decode("ascii"),
        "candidate_binary_sha256": hashlib.sha256(candidate_raw).hexdigest(),
        "note_count": note_count,
        "audit": {
            "parent_region_sidecar": str(row["model_input"]["region_sidecar"]),
            "parent_region_key": str(row["model_input"]["region_key"]),
            "source_sha256": str(source_sidecar.get("source_sha256", "")),
            "pointer_sha256": str(source_sidecar.get("pointer_sha256", "")),
            "full_event_sha256": str(source_sidecar.get("full_event_sha256", "")),
            "node_event_indices": [
                int(index) for index, pointer in enumerate(pointers) if pointer.get("kind") == "node"
            ],
            "candidate_event_indices": [int(index) for index in source_sidecar.get("candidate_event_indices", [])],
        },
    }
    context = {
        "graph_sidecar": "",
        "graph_key": str(row["episode_id"]),
        "node_count": node_count,
        "edge_count": edge_count,
        "candidate_count": len(candidate_nodes),
        "note_count": note_count,
        "event_dim": GRAPH_EVENT_DIM,
        "edge_dim": EDGE_DIM,
        "node_binary_sha256": graph_payload["node_binary_sha256"],
        "edge_index_binary_sha256": graph_payload["edge_index_binary_sha256"],
        "edge_binary_sha256": graph_payload["edge_binary_sha256"],
        "candidate_binary_sha256": graph_payload["candidate_binary_sha256"],
    }
    result = dict(row)
    result["model_input"] = context
    result["human_annotation"] = dict(row["human_annotation"])
    result["context_sha256"] = digest(context)
    return result, graph_payload


def build_sparse_graph_dataset(parent_path: Path, output_path: Path, sidecar_dir: Path, *, seed: int = 51700) -> dict[str, Any]:
    parent = _read_verified(parent_path)
    all_rows: list[dict[str, Any]] = []
    split_rows: dict[str, list[dict[str, Any]]] = {key: [] for key in parent["splits"]}
    graph_entries: list[tuple[str, dict[str, Any]]] = []
    for split, rows in parent["splits"].items():
        for row in rows:
            transformed, graph_payload = _graph_entry(parent_path.parent.parent, row)
            split_rows[split].append(transformed)
            all_rows.append(transformed)
            graph_entries.append((str(row["episode_id"]), graph_payload))

    sidecar_dir.mkdir(parents=True, exist_ok=True)
    sidecar_paths: list[str] = []
    for shard_index, start in enumerate(range(0, len(graph_entries), SIDECAR_ROWS)):
        rows = dict(graph_entries[start:start + SIDECAR_ROWS])
        relative = f"{sidecar_dir.relative_to(parent_path.parent.parent).as_posix()}/shard_{shard_index:03d}.json"
        for episode_id, _ in rows.items():
            for row in all_rows:
                if row["episode_id"] == episode_id:
                    row["model_input"]["graph_sidecar"] = relative
                    row["context_sha256"] = digest(row["model_input"])
                    break
        write_artifact(sidecar_dir / f"shard_{shard_index:03d}.json", {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": "pg517-sgne-graph-sidecar-v1",
            "local_only": True,
            "shard_index": shard_index,
            "rows": rows,
            "full_graph_is_audit_derived": True,
            "source_and_pointer_metadata_are_audit_only": True,
            "promotion": {
                "training_promotion_allowed": False,
                "memory_promotion_allowed": False,
                "payload_catalog_promotion_allowed": False,
                "vulnerability_claim_allowed": False,
            },
        }, "graph_sidecar")
        sidecar_paths.append(relative)

    node_counts = [int(row["model_input"]["node_count"]) for row in all_rows]
    edge_counts = [int(row["model_input"]["edge_count"]) for row in all_rows]
    candidate_counts = [int(row["model_input"]["candidate_count"]) for row in all_rows]
    contexts = [row["context_sha256"] for row in all_rows]
    output = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": "pg517-sgne-dataset-v1",
        "local_only": True,
        "sampling_seed": int(seed),
        "parent_dataset_sha256": file_hash(parent_path),
        "splits": split_rows,
        "source_groups": parent.get("source_groups", {}),
        "source_group_hashes": parent.get("source_group_hashes", {}),
        "counts": {
            "train_rows": len(split_rows.get("train", [])),
            "dev_rows": len(split_rows.get("dev", [])),
            "holdout_rows": len(split_rows.get("holdout", [])),
            "ood_rows": len(split_rows.get("ood", [])),
            "total_rows": len(all_rows),
            "source_group_overlap": int(parent["counts"].get("source_group_overlap", 0)),
            "exact_context_overlap": len(contexts) - len(set(contexts)),
            "unknown_node_type": int(parent["counts"].get("unknown_node_type", 0)),
            "unknown_relation": int(parent["counts"].get("unknown_relation", 0)),
            "implicit_truncation": 0,
            "capacity_overflow": 0,
            "holdout_fit_count": 0,
            "graph_node_min": min(node_counts),
            "graph_node_max": max(node_counts),
            "graph_edge_min": min(edge_counts),
            "graph_edge_max": max(edge_counts),
            "candidate_min": min(candidate_counts),
            "candidate_max": max(candidate_counts),
            "note_min": min(int(row["model_input"]["note_count"]) for row in all_rows),
            "note_max": max(int(row["model_input"]["note_count"]) for row in all_rows),
            "node_capacity_overflow": int(sum(value > MAX_GRAPH_NODES for value in node_counts)),
            "edge_capacity_overflow": int(sum(value > MAX_GRAPH_EDGES for value in edge_counts)),
            "note_capacity_overflow": int(sum(int(row["model_input"]["note_count"]) > MAX_GRAPH_NOTES for row in all_rows)),
            "sidecar_shards": len(sidecar_paths),
            "sidecar_rows_per_shard": SIDECAR_ROWS,
        },
        "model_context": [
            "anonymous_parser_node_features",
            "bidirectional_typed_ast_cfg_dfg_call_edges",
            "parser_derived_candidate_node_queries",
            "continuous_note_matrix",
        ],
        "context_firewall_fields_excluded": [
            "episode_id", "pair_id", "source_group", "variant", "label", "human_annotation",
            "source_sidecar", "language", "source", "source_path", "line", "byte_span", "node_id",
            "evaluator_answer", "cve", "advisory", "payload", "raw_response", "route", "url",
        ],
        "graph_contract": {
            "lossless_parent_graph_retained": True,
            "full_graph_encoded_once": True,
            "node_feature_dim": GRAPH_EVENT_DIM,
            "edge_feature_dim": EDGE_DIM,
            "max_graph_nodes": MAX_GRAPH_NODES,
            "max_graph_edges": MAX_GRAPH_EDGES,
            "note_node_limit": NOTE_NODE_LIMIT,
            "max_notes": MAX_GRAPH_NOTES,
            "absolute_file_coordinates_zeroed": True,
            "silent_truncation": False,
            "candidate_identity_parser_derived": True,
        },
        "training_labels_evaluator_side_only": True,
        "promotion": {
            "training_promotion_allowed": False,
            "memory_promotion_allowed": False,
            "payload_catalog_promotion_allowed": False,
            "vulnerability_claim_allowed": False,
        },
    }
    for split_rows_list in split_rows.values():
        for row in split_rows_list:
            row["model_input"]["graph_sidecar"] = row["model_input"]["graph_sidecar"]
    return write_artifact(output_path, output, "dataset")


def decode_graph(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    context = row["model_input"]
    relative = str(context["graph_sidecar"])
    if relative not in _SIDECAR_CACHE:
        _SIDECAR_CACHE[relative] = _read_verified(root / relative)
    sidecar = _SIDECAR_CACHE[relative]
    key = str(context["graph_key"])
    entry = (sidecar.get("rows") or {}).get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"PG-517 graph entry missing: {relative}#{key}")
    node_raw = _decode_b64(entry["node_b64"], where=f"{key}:nodes")
    edge_index_raw = _decode_b64(entry["edge_index_b64"], where=f"{key}:edge_index")
    edge_raw = _decode_b64(entry["edge_b64"], where=f"{key}:edges")
    candidate_raw = _decode_b64(entry["candidate_b64"], where=f"{key}:candidates")
    for raw, field in ((node_raw, "node"), (edge_index_raw, "edge_index"), (edge_raw, "edge"), (candidate_raw, "candidate")):
        if hashlib.sha256(raw).hexdigest() != entry[f"{field}_binary_sha256"]:
            raise ValueError(f"PG-517 graph binary hash mismatch: {key}:{field}")
    node_shape = entry["node_shape"]
    edge_shape = entry["edge_shape"]
    edge_index_shape = entry["edge_index_shape"]
    candidate_shape = entry["candidate_shape"]
    nodes = _decode_floats(node_raw, where=f"{key}:nodes")
    edges = _decode_floats(edge_raw, where=f"{key}:edges")
    edge_index = _decode_ints(edge_index_raw, where=f"{key}:edge_index")
    candidates = _decode_ints(candidate_raw, where=f"{key}:candidates")
    if len(nodes) != int(node_shape[0]) * int(node_shape[1]):
        raise ValueError(f"PG-517 node shape mismatch: {key}")
    if len(edges) != int(edge_shape[0]) * int(edge_shape[1]):
        raise ValueError(f"PG-517 edge shape mismatch: {key}")
    if len(edge_index) != int(edge_index_shape[0]) * int(edge_index_shape[1]):
        raise ValueError(f"PG-517 edge-index shape mismatch: {key}")
    if len(candidates) != int(candidate_shape[0]):
        raise ValueError(f"PG-517 candidate shape mismatch: {key}")
    if int(context["node_count"]) != int(node_shape[0]) or int(context["edge_count"]) != int(edge_shape[0]) or int(context["candidate_count"]) != int(candidate_shape[0]):
        raise ValueError(f"PG-517 context cardinality mismatch: {key}")
    return {
        "node_features": [nodes[index:index + GRAPH_EVENT_DIM] for index in range(0, len(nodes), GRAPH_EVENT_DIM)],
        "edge_index": [edge_index[:int(edge_index_shape[1])], edge_index[int(edge_index_shape[1]):]],
        "edge_features": [edges[index:index + EDGE_DIM] for index in range(0, len(edges), EDGE_DIM)],
        "candidate_nodes": candidates,
        "note_count": int(entry["note_count"]),
        "audit": entry.get("audit", {}),
    }


__all__ = [
    "EDGE_DIM", "EXPERIMENT_ID", "GRAPH_EVENT_DIM", "MAX_GRAPH_EDGES", "MAX_GRAPH_NODES",
    "MAX_GRAPH_NOTES", "NOTE_NODE_LIMIT", "build_sparse_graph_dataset", "decode_graph",
    "digest", "file_hash", "write_artifact",
]
