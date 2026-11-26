"""Source-only role masks for PG-493 condition/effect binding."""
from __future__ import annotations

from collections import deque
from typing import Any, Sequence

from app.aligned_source_graph import RELATION_IDS


AST_CHILD = RELATION_IDS["AST_CHILD"]
CONTROL_NODES = frozenset(
    {"if_statement", "while_statement", "for_statement", "switch_statement", "conditional_expression"}
)
WRITE_NODES = frozenset(
    {"assignment_expression", "augmented_assignment_expression", "update_expression"}
)
NON_CONDITION_CHILDREN = frozenset(
    {"if", "else", "for", "while", "switch", "case", "default", "statement_block", "expression_statement"}
)


def _children(edges: Sequence[Sequence[int]], count: int) -> list[list[int]]:
    result: list[list[int]] = [[] for _ in range(count)]
    for edge in edges:
        if len(edge) != 4:
            raise ValueError("binding context edge schema")
        left, right, relation, _slot = (int(value) for value in edge)
        if not 0 <= left < count or not 0 <= right < count:
            raise ValueError("binding context edge endpoint")
        if relation == AST_CHILD:
            result[left].append(right)
    for row in result:
        row.sort()
    return result


def _condition_descendants(
    nodes: list[dict[str, Any]], children: list[list[int]], control_ids: set[int], capacity: int
) -> set[int]:
    condition: set[int] = set()
    queue: deque[int] = deque()
    for control_id in sorted(control_ids):
        roots = [
            child for child in children[control_id]
            if str(nodes[child].get("type", "")) not in NON_CONDITION_CHILDREN
        ]
        for root in roots:
            queue.append(root)
    while queue:
        node_id = queue.popleft()
        if node_id in condition:
            continue
        if len(condition) >= capacity:
            raise ValueError("binding condition context capacity overflow")
        if str(nodes[node_id].get("type", "")) == "statement_block":
            continue
        condition.add(node_id)
        for child in children[node_id]:
            if str(nodes[child].get("type", "")) != "statement_block":
                queue.append(child)
    return condition


def binding_role_masks(
    program: dict[str, Any],
    path_evidence: dict[str, Any],
    *,
    capacity: int = 128,
) -> dict[str, Any]:
    """Return path, condition and terminal effect masks from source graph facts."""
    nodes = program.get("nodes")
    view = program.get("view") or {}
    if not isinstance(nodes, list) or not isinstance(view, dict):
        raise ValueError("binding context requires source-aligned program")
    base = {int(value) for value in path_evidence.get("path_nodes", [])}
    if not base or any(value < 0 or value >= len(nodes) for value in base):
        raise ValueError("binding context path schema")
    children = _children(view.get("edges", []), len(nodes))
    controls = {
        node_id for node_id in base
        if str(nodes[node_id].get("type", "")) in CONTROL_NODES
    }
    condition = _condition_descendants(nodes, children, controls, capacity)
    effect = {
        node_id for node_id in base
        if str(nodes[node_id].get("type", "")) in WRITE_NODES
    }
    if not effect:
        effect = {
            int(path.get("target"))
            for path in path_evidence.get("paths", [])
            if path.get("target") is not None
        }
    if not effect or any(value < 0 or value >= len(nodes) for value in effect):
        raise ValueError("binding context has no source write effect")
    closure = base | condition
    return {
        "path_mask": [1.0 if index in base else 0.0 for index in range(len(nodes))],
        "condition_mask": [1.0 if index in condition else 0.0 for index in range(len(nodes))],
        "effect_mask": [1.0 if index in effect else 0.0 for index in range(len(nodes))],
        "path_nodes": sorted(base),
        "condition_nodes": sorted(condition),
        "effect_nodes": sorted(effect),
        "closure_nodes": sorted(closure),
        "condition_count": len(condition),
        "effect_count": len(effect),
        "capacity": capacity,
        "source_only": True,
    }


__all__ = ["binding_role_masks"]
