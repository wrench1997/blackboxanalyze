"""Source-only semantic context for PG-492.

The existing causal path is intentionally kept intact.  This module derives a
small, auditable focus expansion from the already projected AST and a bounded
semantic kind vocabulary.  It never reads a package name, label, evaluator
answer, mutation, or runtime result.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Sequence

from app.aligned_source_graph import RELATION_IDS


# The vocabulary is deliberately structural and lexical-semantic, not a
# vulnerability taxonomy.  Unknown syntax remains OTHER instead of being
# guessed from an identifier or package name.
SEMANTIC_KINDS = (
    "OTHER",
    "return",
    "return_statement",
    "if",
    "if_statement",
    "while",
    "while_statement",
    "for",
    "for_statement",
    "switch",
    "switch_statement",
    "throw",
    "true",
    "false",
    "null",
    "undefined",
    "===",
    "!==",
    "==",
    "!=",
    ">",
    "<",
    ">=",
    "<=",
    "&&",
    "||",
    "!",
    "=",
    "+=",
    "-=",
    "binary_expression",
    "unary_expression",
    "parenthesized_expression",
    "call_expression",
    "assignment_expression",
    "augmented_assignment_expression",
    "update_expression",
    "subscript_expression",
    "member_expression",
    "variable_declarator",
)
SEMANTIC_KIND_IDS = {name: index for index, name in enumerate(SEMANTIC_KINDS)}

AST_CHILD = RELATION_IDS["AST_CHILD"]
CONTROL_NODES = frozenset(
    {
        "if_statement",
        "while_statement",
        "for_statement",
        "switch_statement",
        "conditional_expression",
    }
)
NON_CONDITION_CHILDREN = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "switch",
        "case",
        "default",
        "statement_block",
        "expression_statement",
    }
)


def semantic_node_ids(program: dict[str, Any]) -> list[int]:
    """Map each source-aligned AST node to a fixed semantic kind."""
    nodes = program.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("semantic context requires source-aligned nodes")
    result: list[int] = []
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError("semantic node schema")
        result.append(SEMANTIC_KIND_IDS.get(str(node.get("type", "")), 0))
    return result


def _ast_children(edges: Sequence[Sequence[int]], node_count: int) -> list[list[int]]:
    children: list[list[int]] = [[] for _ in range(node_count)]
    for edge in edges:
        if len(edge) != 4:
            raise ValueError("semantic context edge schema")
        left, right, relation, _slot = (int(value) for value in edge)
        if not 0 <= left < node_count or not 0 <= right < node_count:
            raise ValueError("semantic context edge endpoint")
        if relation == AST_CHILD:
            children[left].append(right)
    for row in children:
        row.sort()
    return children


def guard_context_mask(
    program: dict[str, Any],
    path_evidence: dict[str, Any],
    *,
    max_added_nodes: int = 128,
) -> dict[str, Any]:
    """Add the condition subtree for control nodes already on a causal path.

    The path remains the primary evidence.  Only AST descendants of an
    on-path control statement are added, and statement bodies are excluded so
    the mask does not silently become a whole-function summary.
    """
    if max_added_nodes < 1:
        raise ValueError("semantic context capacity must be positive")
    nodes = program.get("nodes")
    view = program.get("view") or {}
    edges = view.get("edges", [])
    if not isinstance(nodes, list) or not isinstance(view, dict):
        raise ValueError("semantic context requires source-aligned program")
    base_nodes = {int(value) for value in path_evidence.get("path_nodes", [])}
    if not base_nodes:
        raise ValueError("semantic context requires a nonempty causal path")
    if any(value < 0 or value >= len(nodes) for value in base_nodes):
        raise ValueError("causal path node outside source")
    children = _ast_children(edges, len(nodes))
    closure = set(base_nodes)
    queue: deque[int] = deque()

    for node_id in sorted(base_nodes):
        if str(nodes[node_id].get("type", "")) not in CONTROL_NODES:
            continue
        roots = [
            child
            for child in children[node_id]
            if str(nodes[child].get("type", "")) not in NON_CONDITION_CHILDREN
        ]
        # A parser may omit a parenthesized wrapper; retaining the non-body
        # direct children still gives an explicit, source-derived condition.
        if not roots:
            roots = [
                child
                for child in children[node_id]
                if str(nodes[child].get("type", "")) not in {"statement_block"}
            ]
        for child in roots:
            queue.append(child)

    added: list[int] = []
    while queue:
        node_id = queue.popleft()
        if node_id in closure:
            continue
        if len(added) >= max_added_nodes:
            raise ValueError("semantic guard context capacity overflow")
        closure.add(node_id)
        added.append(node_id)
        node_type = str(nodes[node_id].get("type", ""))
        if node_type == "statement_block":
            continue
        for child in children[node_id]:
            if str(nodes[child].get("type", "")) == "statement_block":
                continue
            queue.append(child)

    mask = [1.0 if index in closure else 0.0 for index in range(len(nodes))]
    return {
        "mask": mask,
        "path_nodes": sorted(base_nodes),
        "closure_nodes": sorted(closure),
        "added_nodes": sorted(added),
        "added_count": len(added),
        "control_nodes_on_path": sorted(
            node_id for node_id in base_nodes
            if str(nodes[node_id].get("type", "")) in CONTROL_NODES
        ),
        "max_added_nodes": max_added_nodes,
        "source_only": True,
    }


__all__ = [
    "SEMANTIC_KINDS",
    "SEMANTIC_KIND_IDS",
    "semantic_node_ids",
    "guard_context_mask",
]
