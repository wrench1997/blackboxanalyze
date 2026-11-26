"""Source-proven causal-path evidence for PG-489.

The full source-aligned AST/CFG/DFG projection remains durable evidence.  This
module only derives a bounded focus mask by walking existing semantic edges
from call expressions to syntactic write nodes.  It never reads a label,
package name, evaluator answer, or vulnerability description, and it does not
replace the original graph or source bytes.
"""
from __future__ import annotations

from collections import deque
import heapq
import random
from typing import Any, Iterable, Sequence

from app.aligned_source_graph import RELATION_IDS


SEMANTIC_RELATION_NAMES = (
    "LEXICAL_USE",
    "LEXICAL_DECL",
    "ACTUAL_FORMAL",
    "FORMAL_ACTUAL",
    "CALLEE_CALL",
    "CALL_CALLEE",
    "RETURN_CALL",
    "CALL_RETURN",
    "CFG",
    "DFG",
    "CONTROL_TRUE",
    "CONTROL_FALSE",
    "CONTROL_OTHER",
)
SEMANTIC_RELATION_IDS = frozenset(RELATION_IDS[name] for name in SEMANTIC_RELATION_NAMES)
PATH_RELATION_NAMES = ("AST_CHILD", "AST_PARENT", *SEMANTIC_RELATION_NAMES)
PATH_RELATION_IDS = frozenset(RELATION_IDS[name] for name in PATH_RELATION_NAMES)
WRITE_NODE_TYPES = frozenset(
    {
        "assignment_expression",
        "augmented_assignment_expression",
        "update_expression",
    }
)
START_NODE_TYPE = "call_expression"


def _validate_view(program: dict[str, Any], edges: Sequence[Sequence[int]]) -> None:
    nodes = program.get("nodes")
    view = program.get("view")
    if not isinstance(nodes, list) or not isinstance(view, dict):
        raise ValueError("causal path requires source-aligned nodes and view")
    node_count = len(nodes)
    if len(view.get("node_types", [])) != node_count or len(view.get("own_mask", [])) != node_count:
        raise ValueError("causal path node metadata mismatch")
    for edge in edges:
        if len(edge) != 4:
            raise ValueError("causal path edge schema")
        left, right, relation, _slot = (int(value) for value in edge)
        if not 0 <= left < node_count or not 0 <= right < node_count:
            raise ValueError("causal path edge endpoint outside source")
        if not 0 <= relation < len(RELATION_IDS):
            raise ValueError("causal path relation outside fixed vocabulary")


def _path_adjacency(edges: Sequence[Sequence[int]], node_count: int) -> list[list[tuple[int, int]]]:
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(node_count)]
    for left, right, relation, _slot in edges:
        relation_id = int(relation)
        if relation_id in PATH_RELATION_IDS:
            adjacency[int(left)].append((int(right), relation_id))
    for row in adjacency:
        row.sort(key=lambda item: (item[0], item[1]))
    return adjacency


def _causal_score(relations: Sequence[int]) -> int:
    relation_ids = {int(value) for value in relations}
    score = 0
    if RELATION_IDS["DFG"] in relation_ids:
        score += 32
    if relation_ids & {
        RELATION_IDS["CONTROL_TRUE"],
        RELATION_IDS["CONTROL_FALSE"],
        RELATION_IDS["CONTROL_OTHER"],
    }:
        score += 16
    if relation_ids & {RELATION_IDS["RETURN_CALL"], RELATION_IDS["CALL_RETURN"]}:
        score += 8
    if relation_ids & {
        RELATION_IDS["LEXICAL_USE"],
        RELATION_IDS["LEXICAL_DECL"],
        RELATION_IDS["ACTUAL_FORMAL"],
        RELATION_IDS["FORMAL_ACTUAL"],
    }:
        score += 4
    if RELATION_IDS["CFG"] in relation_ids:
        score += 2
    if any(value not in {RELATION_IDS["AST_CHILD"], RELATION_IDS["AST_PARENT"]}
           for value in relation_ids):
        score += 1
    return score


def _best_causal_path(
    adjacency: Sequence[Sequence[tuple[int, int]]],
    start: int,
    target: int,
    max_hops: int,
) -> tuple[list[int], list[int]] | None:
    if start == target:
        return ([start], [])
    # The priority favours paths that expose data/control/return facts before
    # shorter AST shortcuts.  A path is still bounded and simple, so this is a
    # deterministic source-navigation search, not a semantic labeler.
    queue: list[tuple[int, int, int, tuple[int, ...], tuple[int, ...], int]] = [
        (0, 0, start, (start,), (), 0)
    ]
    candidates: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = []
    explored = 0
    while queue:
        _priority, _length, current, path, relations, flags = heapq.heappop(queue)
        explored += 1
        if explored > 6000:
            break
        if current == target:
            candidates.append((_causal_score(relations), len(relations), path, relations))
            continue
        if len(relations) >= max_hops:
            continue
        for next_node, relation in adjacency[current]:
            if next_node in path:
                continue
            next_path = path + (next_node,)
            next_relations = relations + (relation,)
            next_score = _causal_score(next_relations)
            heapq.heappush(
                queue,
                (-next_score, len(next_relations), next_node, next_path, next_relations, flags),
            )
    if not candidates:
        return None
    _score, _length, path, relations = max(
        candidates,
        key=lambda row: (row[0], -row[1], tuple(-value for value in row[2])),
    )
    return list(path), list(relations)


def build_causal_path_evidence(
    program: dict[str, Any],
    *,
    edges: Sequence[Sequence[int]] | None = None,
    max_hops: int = 12,
    max_paths: int = 8,
) -> dict[str, Any]:
    """Build a deterministic, source-only path focus for one projected region.

    Starts are owned call expressions and targets are owned syntactic writes.
    A path is retained only when the existing directed semantic graph connects
    those endpoints.  If no path exists, the function returns an explicit
    fallback mask and reason; callers must treat that as a failed preflight,
    never as silently complete evidence.
    """
    if max_hops < 1 or max_paths < 1:
        raise ValueError("causal path bounds must be positive")
    view = program.get("view") or {}
    graph_edges = edges if edges is not None else view.get("edges", [])
    _validate_view(program, graph_edges)
    nodes = program["nodes"]
    own = [index for index, value in enumerate(view["own_mask"]) if float(value) > 0]
    own_set = set(own)
    starts = sorted(index for index in own if nodes[index].get("type") == START_NODE_TYPE)
    targets = sorted(index for index in own if nodes[index].get("type") in WRITE_NODE_TYPES)
    adjacency = _path_adjacency(graph_edges, len(nodes))

    candidates: list[tuple[int, int, list[int], list[int]]] = []
    for start in starts:
        for target in targets:
            found = _best_causal_path(adjacency, start, target, max_hops)
            if found is not None:
                path_nodes, relations = found
                candidates.append((_causal_score(relations), len(relations), start, path_nodes, relations))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2], row[3][-1], row[3]))
    selected = candidates[:max_paths]

    path_nodes: set[int] = set()
    paths: list[dict[str, Any]] = []
    for causal_score, hops, start, node_ids, relations in selected:
        path_nodes.update(node_ids)
        paths.append(
            {
                "start": start,
                "target": node_ids[-1],
                "node_ids": node_ids,
                "relation_ids": relations,
                "hops": hops,
                "causal_score": causal_score,
                "contains_dfg": RELATION_IDS["DFG"] in relations,
                "contains_control": bool(
                    set(relations)
                    & {
                        RELATION_IDS["CONTROL_TRUE"],
                        RELATION_IDS["CONTROL_FALSE"],
                        RELATION_IDS["CONTROL_OTHER"],
                    }
                ),
            }
        )

    fallback_reason = None
    if not paths:
        # Keep a visible, bounded fallback so a caller can render diagnostics;
        # the experiment gate rejects it rather than treating ownership as a
        # causal path.
        path_nodes.update(own_set)
        fallback_reason = "no_directed_call_to_owned_write_path"

    mask = [1.0 if index in path_nodes else 0.0 for index in range(len(nodes))]
    return {
        "path_mask": mask,
        "path_nodes": sorted(path_nodes),
        "paths": paths,
        "start_nodes": starts,
        "target_nodes": targets,
        "semantic_edge_count": sum(
            int(int(edge[2]) in SEMANTIC_RELATION_IDS) for edge in graph_edges
        ),
        "path_count": len(paths),
        "max_hops": max_hops,
        "max_paths": max_paths,
        "fallback_reason": fallback_reason,
        "source_only": True,
    }


def shuffle_semantic_edges(program: dict[str, Any], seed: int) -> list[list[int]]:
    """Shuffle semantic destinations for a diagnostic route-ablation only."""
    original = [list(edge) for edge in (program.get("view") or {}).get("edges", [])]
    grouped: dict[int, list[int]] = {}
    for edge in original:
        relation = int(edge[2])
        if relation in SEMANTIC_RELATION_IDS:
            grouped.setdefault(relation, []).append(int(edge[1]))
    rng = random.Random(seed)
    permutations: dict[int, list[int]] = {}
    for relation, destinations in grouped.items():
        values = list(destinations)
        rng.shuffle(values)
        permutations[relation] = values
    offsets = {relation: 0 for relation in grouped}
    shuffled: list[list[int]] = []
    for edge in original:
        relation = int(edge[2])
        copy = list(edge)
        if relation in permutations:
            index = offsets[relation]
            copy[1] = permutations[relation][index]
            offsets[relation] = index + 1
        shuffled.append(copy)
    return shuffled


def shuffled_causal_path_evidence(program: dict[str, Any], seed: int) -> dict[str, Any]:
    return build_causal_path_evidence(program, edges=shuffle_semantic_edges(program, seed))


def path_contract_summary(program: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    """Return bounded, non-source metadata suitable for an audit/report."""
    return {
        "node_count": len(program.get("nodes", [])),
        "path_node_count": len(evidence.get("path_nodes", [])),
        "path_count": int(evidence.get("path_count", 0)),
        "start_count": len(evidence.get("start_nodes", [])),
        "target_count": len(evidence.get("target_nodes", [])),
        "semantic_edge_count": int(evidence.get("semantic_edge_count", 0)),
        "fallback_reason": evidence.get("fallback_reason"),
        "source_only": evidence.get("source_only") is True,
    }
