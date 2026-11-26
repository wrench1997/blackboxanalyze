"""Source-derived logic slices for PG499.

The full source and CPG remain the durable evidence.  This module only
selects a bounded, reversible view around existing condition/effect facts so
the code encoder does not have to consume unrelated nodes.  It never reads a
pair label, evaluator answer, package name, advisory or runtime response.

The projection is intentionally deterministic and auditable:

``condition nodes -> existing CFG/DFG/control/call/return path -> effect``

AST parent/child context is added only as a local syntax closure.  If the
source graph cannot connect the required endpoints, the projection fails
closed instead of inventing a path.
"""
from __future__ import annotations

import hashlib
import heapq
from typing import Any, Iterable, Mapping, Sequence


# These IDs are the frozen PG486+ relation vocabulary.  Keeping the mapping
# local makes the manifest self-describing without importing a model module.
AST_CHILD = 0
AST_PARENT = 1
LEXICAL_USE = 2
LEXICAL_DECL = 3
ACTUAL_FORMAL = 4
FORMAL_ACTUAL = 5
CALLEE_CALL = 6
CALL_CALLEE = 7
RETURN_CALL = 8
CALL_RETURN = 9
CFG = 10
DFG = 11
CONTROL_TRUE = 12
CONTROL_FALSE = 13
CONTROL_OTHER = 14

AST_RELATIONS = frozenset({AST_CHILD, AST_PARENT})
CAUSAL_RELATIONS = frozenset({
    ACTUAL_FORMAL, FORMAL_ACTUAL, CALLEE_CALL, CALL_CALLEE,
    RETURN_CALL, CALL_RETURN, CFG, DFG,
    CONTROL_TRUE, CONTROL_FALSE, CONTROL_OTHER,
})


def _ints(values: Iterable[Any]) -> list[int]:
    return [int(value) for value in values]


def _validate_program(program: Mapping[str, Any]) -> tuple[list[dict], dict]:
    nodes = list(program.get("nodes") or [])
    view = dict(program.get("view") or {})
    count = len(nodes)
    for key in ("node_types", "own_mask", "positions", "node_token_ranges"):
        if len(view.get(key) or []) != count:
            raise ValueError(f"logic slice {key} length mismatch")
    if count == 0:
        raise ValueError("logic slice cannot be built from an empty graph")
    source = str(program.get("source", ""))
    raw = source.encode("utf-8")
    for index, node in enumerate(nodes):
        start, end = int(node["start_byte"]), int(node["end_byte"])
        if not 0 <= start < end <= len(raw):
            raise ValueError(f"logic slice node span {index} outside source")
        expected = node.get("source_slice_sha256")
        if expected and hashlib.sha256(raw[start:end]).hexdigest() != expected:
            raise ValueError(f"logic slice source hash mismatch at node {index}")
    return nodes, view


def _edge_rows(view: Mapping[str, Any], count: int) -> list[tuple[int, int, int, int]]:
    result = []
    for row in view.get("edges") or []:
        if len(row) != 4:
            raise ValueError("logic slice edge schema changed")
        source, target, relation, slot = map(int, row)
        if not 0 <= source < count or not 0 <= target < count:
            raise ValueError("logic slice edge endpoint outside graph")
        if source != target:
            result.append((source, target, relation, slot))
    return sorted(set(result))


def _weight(relation: int) -> int:
    if relation in CAUSAL_RELATIONS:
        return 1
    if relation in AST_RELATIONS:
        return 2
    return 3


def _adjacency(edges: Sequence[tuple[int, int, int, int]], count: int):
    adjacency: list[list[tuple[int, int, int, int]]] = [[] for _ in range(count)]
    for source, target, relation, slot in edges:
        # Path discovery is undirected so a source-level dependency cannot be
        # missed merely because the stored edge direction is reverse-flow.
        adjacency[source].append((target, _weight(relation), relation, slot))
        adjacency[target].append((source, _weight(relation), relation, slot))
    for row in adjacency:
        row.sort(key=lambda item: (item[1], item[0], item[2], item[3]))
    return adjacency


def _shortest_path(
    adjacency: Sequence[Sequence[tuple[int, int, int, int]]],
    start: int,
    targets: set[int],
) -> tuple[int, ...] | None:
    distances = {int(start): (0, 0)}
    previous: dict[int, int] = {}
    queue: list[tuple[int, int, int]] = [(0, 0, int(start))]
    while queue:
        cost, hops, current = heapq.heappop(queue)
        if distances.get(current) != (cost, hops):
            continue
        if current in targets:
            path = [current]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return tuple(reversed(path))
        for neighbor, edge_cost, _relation, _slot in adjacency[current]:
            candidate = (cost + edge_cost, hops + 1)
            if neighbor not in distances or candidate < distances[neighbor]:
                distances[neighbor] = candidate
                previous[neighbor] = current
                heapq.heappush(queue, (candidate[0], candidate[1], neighbor))
    return None


def _neighbors(
    edges: Sequence[tuple[int, int, int, int]],
    selected: set[int],
    *,
    include_relations: frozenset[int],
    hops: int,
) -> set[int]:
    adjacency: dict[int, set[int]] = {}
    for source, target, relation, _slot in edges:
        if relation not in include_relations:
            continue
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)
    frontier = set(selected)
    result = set(selected)
    for _ in range(int(hops)):
        frontier = {neighbor for node in frontier for neighbor in adjacency.get(node, ())}
        result.update(frontier)
    return result


def build_logic_slice(
    program: Mapping[str, Any],
    context: Mapping[str, Sequence[Any]],
    *,
    mode: str = "causal",
    position_mode: str = "local",
) -> dict[str, Any]:
    """Build a deterministic induced graph slice from source facts.

    ``mode='path'`` retains the shortest causal paths plus the marked
    endpoints.  ``mode='causal'`` adds one hop of data/control/call context
    and one AST closure hop.  ``position_mode='local'`` gives the selected
    nodes a dense order for the local source window; ``global`` preserves the
    original native-token positions for a matched position ablation.
    """
    if mode not in {"path", "causal"}:
        raise ValueError("unknown logic slice mode")
    if position_mode not in {"local", "global"}:
        raise ValueError("unknown logic slice position mode")
    nodes, view = _validate_program(program)
    count = len(nodes)
    edges = _edge_rows(view, count)
    adjacency = _adjacency(edges, count)
    condition_values = list(context.get("condition_mask", ()))
    effect_values = list(context.get("effect_mask", ()))
    if len(condition_values) != count or len(effect_values) != count:
        raise ValueError("logic slice context length mismatch")
    condition = {i for i, value in enumerate(condition_values) if float(value) > 0}
    effect = {i for i, value in enumerate(effect_values) if float(value) > 0}
    own = {i for i, value in enumerate(view.get("own_mask", ())) if float(value) > 0}
    if len(condition) == 0 or len(effect) == 0 or len(own) == 0:
        raise ValueError("logic slice requires source-derived condition/effect/owner facts")
    core = set(condition) | set(effect)
    paths: list[tuple[int, ...]] = []
    for start in sorted(condition):
        path = _shortest_path(adjacency, start, set(effect))
        if path is None:
            raise ValueError("logic slice causal endpoints are not connected")
        paths.append(path)
        core.update(path)

    if mode == "causal":
        core = _neighbors(edges, core, include_relations=CAUSAL_RELATIONS, hops=1)
        core = _neighbors(edges, core, include_relations=AST_RELATIONS, hops=1)
    # The graph is source-derived; if the endpoint closure did not carry an
    # owned node, include the closest owned node by source order rather than
    # silently handing an invalid view to the model.
    if not core & own:
        endpoint = min(core)
        owner = min(own, key=lambda item: (abs(item - endpoint), item))
        core.add(owner)

    selected = sorted(core, key=lambda index: (
        int(nodes[index]["start_byte"]), -int(nodes[index]["end_byte"]), index
    ))
    remap = {old: new for new, old in enumerate(selected)}
    induced = [
        (remap[source], remap[target], relation, slot)
        for source, target, relation, slot in edges
        if source in remap and target in remap
    ]
    induced.sort()
    raw = str(program["source"]).encode("utf-8")
    start_byte = min(int(nodes[index]["start_byte"]) for index in selected)
    end_byte = max(int(nodes[index]["end_byte"]) for index in selected)
    source_span = raw[start_byte:end_byte]
    old_positions = [int(view["positions"][index]) for index in selected]
    positions = list(range(len(selected))) if position_mode == "local" else old_positions
    condition_mask = [float(context["condition_mask"][index]) for index in selected]
    effect_mask = [float(context["effect_mask"][index]) for index in selected]
    own_mask = [float(view["own_mask"][index]) for index in selected]
    if not any(condition_mask) or not any(effect_mask) or not any(own_mask):
        raise ValueError("logic slice lost a required source role")

    original_ranges = [list(map(int, view["node_token_ranges"][index])) for index in selected]
    return {
        "mode": mode,
        "position_mode": position_mode,
        "selected_node_ids": selected,
        "path_node_ids": sorted({index for path in paths for index in path}),
        "condition_node_ids": sorted(condition),
        "effect_node_ids": sorted(effect),
        "source_start_byte": start_byte,
        "source_end_byte": end_byte,
        "source_span_sha256": hashlib.sha256(source_span).hexdigest(),
        "source_sha256": str(program["source_sha256"]),
        "node_token_ranges_full": original_ranges,
        "node_types": [int(view["node_types"][index]) for index in selected],
        "own_mask": own_mask,
        "positions": positions,
        "condition_mask": condition_mask,
        "effect_mask": effect_mask,
        "focus_mask": [1.0] * len(selected),
        "edges": induced,
        "node_count": len(selected),
        "edge_count": len(induced),
        "source_span_byte_count": len(source_span),
        "path_complete": True,
    }


__all__ = [
    "AST_CHILD", "AST_PARENT", "CAUSAL_RELATIONS", "build_logic_slice",
]
