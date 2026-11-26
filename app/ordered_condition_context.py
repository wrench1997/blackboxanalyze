"""Source-derived ordered AST condition context for PG-494.

The graph and source remain lossless outside the scorer.  This module only
projects an auditable post-order traversal of the already selected condition
subtree, preserving AST child slots and depth.  It never reads labels,
package names, evaluator answers, or runtime observations.
"""
from __future__ import annotations

from typing import Any, Sequence

from app.aligned_source_graph import RELATION_IDS


AST_CHILD = RELATION_IDS["AST_CHILD"]


def _children(edges: Sequence[Sequence[int]], count: int) -> list[list[tuple[int, int]]]:
    children: list[list[tuple[int, int]]] = [[] for _ in range(count)]
    for edge in edges:
        if len(edge) != 4:
            raise ValueError("ordered condition edge schema")
        left, right, relation, slot = (int(value) for value in edge)
        if not 0 <= left < count or not 0 <= right < count:
            raise ValueError("ordered condition edge endpoint")
        if relation == AST_CHILD:
            children[left].append((slot, right))
    for row in children:
        row.sort(key=lambda item: (item[0], item[1]))
    return children


def _source_order(nodes: list[dict[str, Any]], node_id: int) -> tuple[int, int]:
    # Aligned nodes normally expose start_byte.  The id is a deterministic
    # fallback for tiny test fixtures and never carries a semantic label.
    value = nodes[node_id].get("start_byte")
    return (int(value) if isinstance(value, int) else node_id, node_id)


def ordered_condition_context(
    program: dict[str, Any],
    role_context: dict[str, Any],
    *,
    capacity: int = 128,
) -> dict[str, Any]:
    """Return a source-only post-order condition tree and role masks."""
    if capacity < 1:
        raise ValueError("ordered condition capacity must be positive")
    nodes = program.get("nodes")
    view = program.get("view") or {}
    if not isinstance(nodes, list) or not isinstance(view, dict):
        raise ValueError("ordered condition requires source-aligned program")
    condition_nodes = sorted({int(value) for value in role_context.get("condition_nodes", [])})
    if not condition_nodes:
        raise ValueError("ordered condition requires condition nodes")
    if len(condition_nodes) > capacity or any(value < 0 or value >= len(nodes) for value in condition_nodes):
        raise ValueError("ordered condition capacity or endpoint")
    children = _children(view.get("edges", []), len(nodes))
    condition_set = set(condition_nodes)
    parents = {child: parent for parent in condition_nodes for _slot, child in children[parent] if child in condition_set}
    roots = sorted(
        (node_id for node_id in condition_nodes if node_id not in parents),
        key=lambda node_id: _source_order(nodes, node_id),
    )
    if not roots:
        raise ValueError("ordered condition tree has no root")

    sequence: list[int] = []
    depths: list[int] = []
    slots: list[int] = []
    parent_ids: list[int] = []
    root_flags: list[int] = []
    visited: set[int] = set()

    def visit(node_id: int, depth: int, incoming_slot: int, parent_id: int) -> None:
        if node_id in visited:
            return
        visited.add(node_id)
        for child_slot, child_id in children[node_id]:
            if child_id in condition_set:
                visit(child_id, depth + 1, child_slot, node_id)
        sequence.append(node_id)
        depths.append(depth)
        slots.append(incoming_slot)
        parent_ids.append(parent_id)
        root_flags.append(int(node_id in roots))

    for root_id in roots:
        visit(root_id, 0, -1, -1)
    # A malformed or sparse AST must not silently drop selected nodes.
    for node_id in sorted(condition_set - visited, key=lambda value: _source_order(nodes, value)):
        visit(node_id, 0, -1, -1)
    if len(sequence) != len(condition_set) or len(sequence) > capacity:
        raise ValueError("ordered condition tree coverage or capacity")
    if len(set(sequence)) != len(sequence):
        raise ValueError("ordered condition tree duplicate node")

    result = dict(role_context)
    result.update(
        {
            "condition_sequence": sequence,
            "condition_depth": depths,
            "condition_child_slots": slots,
            "condition_parent_ids": parent_ids,
            "condition_root_flags": root_flags,
            "condition_tree_roots": roots,
            "condition_tree_count": len(sequence),
            "condition_tree_capacity": capacity,
            "ordered_postorder": True,
            "source_only": True,
        }
    )
    return result


__all__ = ["AST_CHILD", "ordered_condition_context"]
