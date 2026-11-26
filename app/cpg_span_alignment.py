"""Parser-owned syntax/CPG alignment blocks for PG-513.

The older graph and source arms encoded two candidate-local summaries and
left the model to infer their correspondence.  This module makes that
correspondence explicit without passing raw source, labels, package names or
absolute source identifiers to a model:

* one block is anchored to one parser CPG node (or a lossless continuation of
  that node);
* the block contains the frozen-vocabulary syntax projection for that node,
  the node event features used by PG-507, and typed incoming relation IDs;
* source byte spans and node IDs are retained only in the audit pointer
  sidecar; the model-facing block has no coordinates or identifiers;
* blocks are covered by overlapping windows.  Oversized nodes or relation
  fan-in are split into continuations, never silently truncated.

This is representation plumbing only.  It does not infer exploitability,
execute package code, contact a target, or produce payloads.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any, Sequence

from app.cpg_candidate_trace import (
    RELATION_TYPES,
    _child_slot,
    _node_event,
)
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.logic_region_projection import (
    VOCAB,
    RegionTokenizer,
    project_regions_from_graph,
)


ALIGNMENT_SCHEMA = "pg513-parser-cpg-alignment-v1"
DEFAULT_BLOCK_TOKENS = 128
DEFAULT_RELATION_IDS = 32
DEFAULT_WINDOW_BLOCKS = 64
DEFAULT_WINDOW_OVERLAP = 16
RELATION_INDEX = {name: index for index, name in enumerate(RELATION_TYPES)}


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _chunk(values: Sequence[Any], size: int) -> list[list[Any]]:
    if int(size) <= 0:
        raise ValueError("chunk size must be positive")
    if not values:
        return [[]]
    return [list(values[start:start + int(size)]) for start in range(0, len(values), int(size))]


def _window_cover(blocks: list[dict[str, Any]], *, window_size: int, overlap: int) -> list[dict[str, Any]]:
    if not blocks:
        raise ValueError("empty parser/CPG block stream")
    if int(window_size) <= 0 or int(overlap) < 0 or int(overlap) >= int(window_size):
        raise ValueError("invalid aligned-block window contract")
    stride = int(window_size) - int(overlap)
    windows: list[dict[str, Any]] = []
    start = 0
    while start < len(blocks):
        end = min(len(blocks), start + int(window_size))
        selected = blocks[start:end]
        # ``model_blocks`` is deliberately separated from pointers.  The
        # former is safe input; the latter is audit-only evidence.
        model_blocks = [
            {
                "token_ids": list(map(int, block["token_ids"])),
                "event_features": [float(value) for value in block["event_features"]],
                "relation_ids": list(map(int, block["relation_ids"])),
            }
            for block in selected
        ]
        pointers = [dict(block["pointer"]) for block in selected]
        windows.append({
            "start_block": int(start),
            "end_block": int(end),
            "block_count": len(selected),
            "blocks": model_blocks,
            "pointers": pointers,
            "model_sha256": _sha(model_blocks),
            "pointer_sha256": _sha(pointers),
        })
        if end >= len(blocks):
            break
        start += stride
    covered: set[int] = set()
    for window in windows:
        covered.update(range(int(window["start_block"]), int(window["end_block"])))
    if covered != set(range(len(blocks))):
        raise AssertionError("aligned block windows do not cover the complete stream")
    return windows


def _relation_rows(graph: Any, node: Any, evidence_ids: set[int], positions: dict[int, int]) -> list[tuple[int, int, str, int | None]]:
    incoming: list[tuple[int, int, str, int | None]] = []
    for edge in graph.edges:
        if int(edge.target_id) == int(node.node_id) and int(edge.source_id) in evidence_ids:
            incoming.append((int(edge.source_id), int(edge.target_id), str(edge.edge_type), None))
    for guard_id, branch in node.control_dependencies:
        if int(guard_id) in evidence_ids:
            branch_key = str(branch).lower()
            relation_name = {
                "true": "CONTROL_TRUE",
                "false": "CONTROL_FALSE",
                "body": "CONTROL_BODY",
                "try": "CONTROL_TRY",
                "catch": "CONTROL_CATCH",
            }.get(branch_key, "CONTROL_OTHER")
            incoming.append((int(guard_id), int(node.node_id), relation_name, None))
    parent_id = node.ast_parent_id
    if parent_id is not None and int(parent_id) in evidence_ids:
        parent = graph.nodes[int(parent_id)]
        incoming.append((int(parent.node_id), int(node.node_id), "AST_PARENT", _child_slot(parent, node)))
    deduped: list[tuple[int, int, str, int | None]] = []
    seen: set[tuple[int, int, str, int | None]] = set()
    for row in sorted(incoming, key=lambda value: (positions.get(value[0], 0), value[2], value[3] or -1)):
        if row[2] not in RELATION_INDEX:
            raise ValueError("unknown parser relation: " + row[2])
        if row not in seen:
            seen.add(row)
            deduped.append(row)
    return deduped


def _model_tokens(tokenizer: RegionTokenizer, node: Any, own_ids: set[int], effect_ids: set[int]) -> list[int]:
    syntax = tokenizer.node_tokens(node)
    node_type = "CPG:" + str(node.node_type.value)
    role = "EFFECT" if int(node.node_id) in effect_ids else "CONDITION" if node.node_type.value == "GuardCond" else "OTHER"
    names = ["NODE", node_type, role, *syntax]
    unknown = [name for name in names if name not in VOCAB]
    if unknown:
        raise ValueError("parser alignment token outside frozen vocabulary: " + repr(unknown[:3]))
    # ``own_ids`` is deliberately consumed only to validate the parser-side
    # region membership.  Membership itself is represented by the historical
    # event feature and is not converted into an evaluator label.
    if int(node.node_id) not in own_ids and int(node.node_id) not in effect_ids:
        # Callee evidence is valid; no special token is needed because the
        # CPG event's role flags retain the distinction.
        pass
    return [int(VOCAB[name]) for name in names]


def _region_blocks(
    source: str,
    graph: Any,
    region: Any,
    *,
    block_tokens: int,
    relation_ids_per_block: int,
    window_blocks: int,
    window_overlap: int,
) -> dict[str, Any]:
    source_length = len(source.encode("utf-8"))
    evidence_ids = {int(value) for value in region.evidence_node_ids}
    own_ids = {int(value) for value in region.own_node_ids}
    effect_ids = {int(value) for value in region.effect_node_ids}
    if not evidence_ids or any(node_id not in graph.nodes for node_id in evidence_ids):
        raise ValueError("alignment region references missing CPG node")
    ordered = sorted(
        (graph.nodes[node_id] for node_id in evidence_ids),
        key=lambda node: (int(node.start_byte), int(node.end_byte), int(node.node_id)),
    )
    positions = {int(node.node_id): index for index, node in enumerate(ordered)}
    incoming: dict[int, list[Any]] = defaultdict(list)
    outgoing: dict[int, list[Any]] = defaultdict(list)
    for edge in graph.edges:
        source_id = int(edge.source_id)
        target_id = int(edge.target_id)
        if source_id in evidence_ids and target_id in evidence_ids:
            incoming[target_id].append(edge)
            outgoing[source_id].append(edge)

    tokenizer = RegionTokenizer(source.encode("utf-8"))
    blocks: list[dict[str, Any]] = []
    node_chunk_total = 0
    for node_index, node in enumerate(ordered):
        event = _node_event(
            node,
            index=node_index,
            node_count=len(ordered),
            source_length=source_length,
            nodes=graph.nodes,
            own_ids=own_ids,
            effect_ids=effect_ids,
            incoming=incoming,
            outgoing=outgoing,
        )
        token_ids = _model_tokens(tokenizer, node, own_ids, effect_ids)
        relation_rows = _relation_rows(graph, node, evidence_ids, positions)
        relation_ids = [RELATION_INDEX[row[2]] for row in relation_rows]
        token_chunks = _chunk(token_ids, int(block_tokens))
        relation_chunks = _chunk(relation_ids, int(relation_ids_per_block))
        node_chunk_total += len(token_chunks) * len(relation_chunks)
        for token_index, token_chunk in enumerate(token_chunks):
            for relation_index, relation_chunk in enumerate(relation_chunks):
                if not token_chunk:
                    raise ValueError("empty syntax continuation in aligned block")
                blocks.append({
                    "token_ids": token_chunk,
                    "event_features": event,
                    "relation_ids": relation_chunk,
                    "pointer": {
                        "node_id": int(node.node_id),
                        "node_index": int(node_index),
                        "start_byte": int(node.start_byte),
                        "end_byte": int(node.end_byte),
                        "node_type": str(node.node_type.value),
                        "token_chunk": int(token_index),
                        "token_chunk_count": len(token_chunks),
                        "relation_chunk": int(relation_index),
                        "relation_chunk_count": len(relation_chunks),
                        "relation_count": len(relation_ids),
                    },
                })
    windows = _window_cover(blocks, window_size=window_blocks, overlap=window_overlap)
    model_blocks = [
        {
            "token_ids": list(map(int, block["token_ids"])),
            "event_features": [float(value) for value in block["event_features"]],
            "relation_ids": list(map(int, block["relation_ids"])),
        }
        for block in blocks
    ]
    pointers = [dict(block["pointer"]) for block in blocks]
    return {
        "region_id": str(region.region_id),
        "block_count": len(blocks),
        "node_count": len(ordered),
        "relation_count": sum(len(_relation_rows(graph, node, evidence_ids, positions)) for node in ordered),
        "max_block_tokens": max(len(block["token_ids"]) for block in blocks),
        "max_relation_ids": max((len(block["relation_ids"]) for block in blocks), default=0),
        "node_continuation_count": int(node_chunk_total - len(ordered)),
        "model_sha256": _sha(model_blocks),
        "pointer_sha256": _sha(pointers),
        "blocks": model_blocks,
        "windows": windows,
        "pointers": pointers,
        "window_size": int(window_blocks),
        "window_overlap": int(window_overlap),
    }


def build_aligned_region_blocks(
    source: str,
    *,
    file_path: str = "",
    block_tokens: int = DEFAULT_BLOCK_TOKENS,
    relation_ids_per_block: int = DEFAULT_RELATION_IDS,
    window_blocks: int = DEFAULT_WINDOW_BLOCKS,
    window_overlap: int = DEFAULT_WINDOW_OVERLAP,
    include_full_blocks: bool = True,
) -> dict[str, Any]:
    """Build parser-owned syntax/CPG blocks for every projected region.

    ``block_tokens`` and ``relation_ids_per_block`` are per-block capacities.
    A node exceeding either is represented by continuation blocks.  The only
    hard failures are invalid input, unknown vocabulary/relation, or a window
    coverage violation; no truncation fallback exists.
    """

    if int(block_tokens) <= 0 or int(relation_ids_per_block) <= 0:
        raise ValueError("aligned block capacities must be positive")
    graph = JavaScriptCPGBuilder(source, file_path=file_path).build()
    regions, stats = project_regions_from_graph(source, graph, file_path=file_path)
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    region_blocks: dict[str, Any] = {}
    for region in regions:
        built = _region_blocks(
            source,
            graph,
            region,
            block_tokens=int(block_tokens),
            relation_ids_per_block=int(relation_ids_per_block),
            window_blocks=int(window_blocks),
            window_overlap=int(window_overlap),
        )
        if not include_full_blocks:
            built = dict(built)
            built.pop("blocks", None)
            built.pop("pointers", None)
        region_blocks[str(region.region_id)] = built
    return {
        "schema_version": ALIGNMENT_SCHEMA,
        "source_sha256": source_sha256,
        "region_ids": [str(region.region_id) for region in regions],
        "region_blocks": region_blocks,
        "stats": dict(
            stats,
            alignment_region_count=len(region_blocks),
            alignment_block_count=sum(int(value["block_count"]) for value in region_blocks.values()),
            alignment_window_count=sum(len(value["windows"]) for value in region_blocks.values()),
            alignment_node_continuation_count=sum(int(value["node_continuation_count"]) for value in region_blocks.values()),
            alignment_unknown_token=0,
            alignment_implicit_truncation=0,
            alignment_capacity_overflow=0,
        ),
        "block_tokens": int(block_tokens),
        "relation_ids_per_block": int(relation_ids_per_block),
        "window_blocks": int(window_blocks),
        "window_overlap": int(window_overlap),
        "pointer_metadata_is_audit_only": True,
        "raw_source_included": False,
    }


__all__ = [
    "ALIGNMENT_SCHEMA",
    "DEFAULT_BLOCK_TOKENS",
    "DEFAULT_RELATION_IDS",
    "DEFAULT_WINDOW_BLOCKS",
    "DEFAULT_WINDOW_OVERLAP",
    "RELATION_INDEX",
    "build_aligned_region_blocks",
]
