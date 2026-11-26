"""Parser-backed continuous-note dataset for PG-514.

The dataset is deliberately generated from small JavaScript and Python source
programs, then converted through the repository's CPG builders into an
ordered event stream.  It is not a CVE corpus and it is not executable test
traffic.  The model-facing view contains only bounded, anonymous structural
features; source text, coordinates, labels and human explanations remain in
the evaluator-side annotation/pointer view.

The important distinction from the older page benchmark is that one event is
not a hand-written ``suspicious`` bit.  Node type, relation type, branch
polarity, local operator shape and canonical def-use slots are all derived
from the parser/CPG.  A long stream is stored losslessly and is later grouped
into fixed-size notes by the ranker.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from typing import Any, Iterable

from app.cpg_engine.ast_dataflow import ASTCPGBuilder, CPGGraph, CPGNode, NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder


# The categorical prefix is intentionally explicit: node kind, relation kind,
# parser role and operator shape are followed by scalar topology facts.  Keep
# a little reserved tail so future parser facts can be added without changing
# the note contract.
# R4 keeps the complete event stream as the source of truth, but spends the
# previously reserved feature tail on parser-derived edge incidence and
# generic semantic facts.  These are deliberately not vulnerability labels:
# they make a rare CFG/DFG/guard event visible after note pooling without
# collapsing the graph into a hand-written rule bit.
EVENT_DIM = 112
EVENTS_PER_NOTE = 8
MAX_NOTES = 192
MAX_EVENTS = EVENTS_PER_NOTE * MAX_NOTES
NODE_TYPES = tuple(node_type.value for node_type in NodeType)
RELATION_TYPES = (
    "AST_PARENT", "CFG", "DFG", "CALL", "PARAM_IN", "RETURN", "DOM",
    "CONTROL_TRUE", "CONTROL_FALSE", "CONTROL_BODY", "CONTROL_OTHER",
)
NODE_OFFSET = 1
RELATION_OFFSET = NODE_OFFSET + len(NODE_TYPES)
ROLE_OFFSET = RELATION_OFFSET + len(RELATION_TYPES)
ROLE_NAMES = (
    "function", "parameter", "guard", "return", "source", "sink",
    "state_mutation", "call", "loop", "raise", "terminating", "effect",
)
OPERATOR_NAMES = (
    "gt", "ge", "lt", "le", "eq", "ne", "and", "or", "not",
    "add", "sub", "member", "index", "literal", "call", "assign",
)
OPERATOR_OFFSET = ROLE_OFFSET + len(ROLE_NAMES)
OPERATOR_COUNT = len(OPERATOR_NAMES)
EDGE_IN_OFFSET = OPERATOR_OFFSET + OPERATOR_COUNT
EDGE_OUT_OFFSET = EDGE_IN_OFFSET + len(RELATION_TYPES)
SEMANTIC_NAMES = (
    "assignment", "computed_lhs", "dynamic_key", "guard_use",
    "call", "return", "has_defs", "has_uses",
)
SEMANTIC_OFFSET = EDGE_OUT_OFFSET + len(RELATION_TYPES)
SCALAR_OFFSET = SEMANTIC_OFFSET + len(SEMANTIC_NAMES)
SCALAR_COUNT = EVENT_DIM - SCALAR_OFFSET
SCALAR_BASE = SCALAR_OFFSET
if SCALAR_BASE > EVENT_DIM:
    raise AssertionError("continuous-note event schema exceeds EVENT_DIM")

BUG_KINDS = ("missing_guard", "polarity_flip", "wrong_binding")
VARIANTS = ("vulnerable", "fixed")
TRAIN_GROUPS = ("js_linear", "py_linear", "js_chain", "py_chain")
DEV_GROUPS = ("mixed_branch", "mixed_loop")
HOLDOUT_GROUPS = ("js_nested", "py_nested", "js_reordered", "py_reordered")
OOD_GROUPS = ("js_async_shape", "py_async_shape")
ALL_GROUPS = TRAIN_GROUPS + DEV_GROUPS + HOLDOUT_GROUPS + OOD_GROUPS
GROUP_SPLIT = {
    **{group: "train" for group in TRAIN_GROUPS},
    **{group: "dev" for group in DEV_GROUPS},
    **{group: "holdout" for group in HOLDOUT_GROUPS},
    **{group: "ood" for group in OOD_GROUPS},
}
PAIRS_PER_GROUP = 12


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _finite(value: float) -> float:
    if not math.isfinite(float(value)):
        raise ValueError("non-finite event feature")
    return float(max(-1.0, min(1.0, float(value))))


def _node_type_index(node: CPGNode) -> int:
    try:
        return NODE_TYPES.index(node.node_type.value)
    except ValueError as exc:
        raise ValueError(f"unregistered CPG node type: {node.node_type}") from exc


def _text(node: CPGNode) -> str:
    return str(node.raw_code or "").lower()


def _operator_flags(text: str) -> list[float]:
    # Token-aware ordering prevents >= from also becoming gt and <= from also
    # becoming lt.  The result contains operator *shape*, never identifiers.
    patterns = (
        ("gt", r"(?<![<>])>(?!=)"), ("ge", r">="),
        ("lt", r"(?<![<>])<(?!=)"), ("le", r"<="),
        ("eq", r"===|(?<![=!])==(?!=)"), ("ne", r"!==|!="),
        ("and", r"&&|\band\b"), ("or", r"\|\||\bor\b"),
        ("not", r"(?<![=!])!(?!=)|\bnot\b"),
        ("add", r"\+"), ("sub", r"-"), ("member", r"\."),
        ("index", r"\["), ("literal", r"[\"'`]"),
        ("call", r"\("), ("assign", r"(?<![<>=!])=(?!=)"),
    )
    result: list[float] = []
    for _, pattern in patterns:
        result.append(1.0 if re.search(pattern, text) else 0.0)
    return result


def _roles(node: CPGNode, *, effect_ids: set[int]) -> list[float]:
    kind = node.node_type
    fact = node.semantic_fact or {}
    return [
        float(kind == NodeType.FUNCTION_DEF),
        float(kind == NodeType.PARAMETER),
        float(kind == NodeType.GUARD_COND),
        float(kind == NodeType.RETURN_VAL),
        float(kind == NodeType.SOURCE_INPUT),
        float(kind in {NodeType.SINK_OPERATION, NodeType.STATE_MUTATION} or int(node.node_id) in effect_ids),
        float(kind == NodeType.STATE_MUTATION or int(node.node_id) in effect_ids),
        float(bool(node.calls) or bool(node.call_edge_targets)),
        float(kind == NodeType.LOOP_STMT),
        float(kind == NodeType.RAISE_STMT),
        float(bool(fact.get("terminates"))),
        float(int(node.node_id) in effect_ids),
    ]


def _scope_depth(node: CPGNode) -> int:
    scope = str(node.scope_qualname or node.scope_id or "")
    return max(0, len([part for part in scope.split(".") if part]))


def _event_for_node(
    node: CPGNode,
    *,
    node_index: int,
    node_count: int,
    source_length: int,
    incoming: dict[int, list[Any]],
    outgoing: dict[int, list[Any]],
    effect_ids: set[int],
    binding_slots: dict[str, int],
) -> list[float]:
    """Build one anonymous event from parser-owned CPG facts."""

    value = [0.0] * EVENT_DIM
    value[0] = 1.0
    value[NODE_OFFSET + _node_type_index(node)] = 1.0
    value[ROLE_OFFSET:ROLE_OFFSET + len(ROLE_NAMES)] = _roles(node, effect_ids=effect_ids)
    text = _text(node)
    # An aliased guard may have no operator in its raw text (for example
    # ``if (permitted)``).  The parser has already recovered the comparison
    # through the DFG; include that fact in the anonymous event projection so
    # the model can distinguish predicate polarity without receiving names or
    # labels.
    comparison_text = " ".join(
        f"{item.get('expression', '')} {item.get('operator', '')} {item.get('literal', '')}"
        for item in (node.semantic_fact or {}).get("comparisons", [])
    )
    operators = _operator_flags(f"{text} {comparison_text}")
    value[OPERATOR_OFFSET:OPERATOR_OFFSET + len(operators)] = operators
    scalars = [
        float(node_index) / max(1, node_count - 1),
        float(max(0, node.start_byte)) / max(1, source_length),
        float(max(0, node.end_byte - node.start_byte)) / max(1, source_length),
        float(max(0, node.line_num)) / max(1, node_count),
        float(max(0, node.end_line - node.line_num + 1)) / max(1, node_count),
        math.log1p(len(node.cfg_prev)) / math.log1p(8),
        math.log1p(len(node.cfg_next)) / math.log1p(8),
        math.log1p(len(node.dfg_sources)) / math.log1p(8),
        math.log1p(len(node.call_edge_targets)) / math.log1p(8),
        math.log1p(len(node.control_dependencies)) / math.log1p(8),
        math.log1p(len(incoming.get(int(node.node_id), ()))) / math.log1p(8),
        math.log1p(len(outgoing.get(int(node.node_id), ()))) / math.log1p(8),
        math.log1p(len(node.var_defs) + len(node.var_uses)) / math.log1p(8),
        float(_scope_depth(node)) / 8.0,
        float(bool(node.ast_parent_id)),
        float(bool(node.lock_context_ids)),
    ]
    incoming_names = [str(edge.edge_type) for edge in incoming.get(int(node.node_id), ())]
    outgoing_names = [str(edge.edge_type) for edge in outgoing.get(int(node.node_id), ())]
    for _, branch in node.control_dependencies:
        branch_name = str(branch).lower()
        incoming_names.append({
            "true": "CONTROL_TRUE",
            "false": "CONTROL_FALSE",
            "body": "CONTROL_BODY",
        }.get(branch_name, "CONTROL_OTHER"))
    for relation_index, relation in enumerate(RELATION_TYPES):
        value[EDGE_IN_OFFSET + relation_index] = float(relation in incoming_names)
        value[EDGE_OUT_OFFSET + relation_index] = float(relation in outgoing_names)

    fact = node.semantic_fact or {}
    semantic = [
        float(bool(fact.get("assignment_present"))),
        float(bool(fact.get("computed_lhs"))),
        float(bool(fact.get("dynamic_key"))),
        float(bool(fact.get("guard_uses"))),
        float(bool(node.calls) or bool(node.call_edge_targets)),
        float(node.node_type == NodeType.RETURN_VAL),
        float(bool(node.var_defs)),
        float(bool(node.var_uses)),
    ]
    value[SEMANTIC_OFFSET:SEMANTIC_OFFSET + len(semantic)] = semantic

    # Four local binding slots make a variable's identity survive pooling.
    # Slots are canonicalized inside each lexical scope, so decoy functions
    # cannot renumber the target function.  Names never enter the model view.
    scope = str(node.scope_qualname or node.scope_id or "")
    keys: list[str] = []
    for name in (*node.var_defs, *node.var_uses):
        key = str(name)
        if key and key not in keys:
            keys.append(key)
    for key in keys[:4]:
        scalars.append(float(binding_slots.get((scope, key), 0) % 32) / 32.0)
    scalars.extend([0.0] * (4 - min(4, len(keys))))
    scalars.append(float(max(0, len(keys) - 4)) / 8.0)
    scalars.extend([
        math.log1p(len(incoming_names)) / math.log1p(8),
        math.log1p(len(outgoing_names)) / math.log1p(8),
    ])
    if len(scalars) > EVENT_DIM - SCALAR_BASE:
        raise AssertionError(f"node scalar contract drift: {len(scalars)}")
    value[SCALAR_BASE:SCALAR_BASE + len(scalars)] = [_finite(item) for item in scalars]
    return value


def _relation_for_edge(
    relation: str,
    source: CPGNode,
    target: CPGNode,
    *,
    source_index: int,
    target_index: int,
    node_count: int,
    source_length: int,
    binding_slot: int = 0,
) -> list[float]:
    value = [0.0] * EVENT_DIM
    try:
        relation_index = RELATION_TYPES.index(relation)
    except ValueError as exc:
        raise ValueError(f"unregistered CPG relation type: {relation}") from exc
    value[RELATION_OFFSET + relation_index] = 1.0
    # Relation events carry local topology but no whole-file node or byte
    # coordinates.  Full-file coordinates mostly expose synthetic decoy
    # insertion positions and are not stable across source groups.
    delta = int(target_index) - int(source_index)
    scalars = [
        float(delta > 0),
        float(abs(delta) == 1),
        float(delta < 0),
        float(_node_type_index(source)) / max(1, len(NODE_TYPES) - 1),
        float(_node_type_index(target)) / max(1, len(NODE_TYPES) - 1),
        float(source.node_type == target.node_type),
        float(source.scope_qualname == target.scope_qualname),
        math.log1p(len(source.var_defs) + len(source.var_uses)) / math.log1p(8),
        math.log1p(len(target.var_defs) + len(target.var_uses)) / math.log1p(8),
        float(binding_slot % 8) / 8.0,
        float(relation in {"CONTROL_TRUE", "CONTROL_BODY"}),
        float(relation == "CONTROL_FALSE"),
        float(relation in {"DFG", "PARAM_IN", "RETURN"}),
        float(relation in {"CALL", "RETURN"}),
        float(bool(source.ast_parent_id)),
        float(bool(target.ast_parent_id)),
    ]
    if len(scalars) > EVENT_DIM - SCALAR_BASE:
        raise AssertionError(f"relation scalar contract drift: {len(scalars)}")
    value[SCALAR_BASE:SCALAR_BASE + len(scalars)] = [_finite(item) for item in scalars]
    return value


def _canonical_binding_slots(graph: CPGGraph) -> dict[tuple[str, str], int]:
    names_by_scope: dict[str, list[str]] = defaultdict(list)
    for node in sorted(graph.nodes.values(), key=lambda item: (item.start_byte, item.node_id)):
        scope = str(node.scope_qualname or node.scope_id or "")
        for name in (*node.var_defs, *node.var_uses):
            key = str(name)
            if key and key not in names_by_scope[scope]:
                names_by_scope[scope].append(key)
    return {
        (scope, name): index
        for scope, names in names_by_scope.items()
        for index, name in enumerate(names, start=1)
    }


def _graph_event_stream(
    graph: CPGGraph,
    *,
    target_function: str,
    source_length: int,
) -> tuple[list[list[float]], dict[str, Any]]:
    nodes = sorted(graph.nodes.values(), key=lambda item: (item.start_byte, item.end_byte, item.node_id))
    if not nodes:
        raise ValueError("generated source produced an empty CPG")
    node_index = {int(node.node_id): index for index, node in enumerate(nodes)}
    incoming: dict[int, list[Any]] = defaultdict(list)
    outgoing: dict[int, list[Any]] = defaultdict(list)
    for edge in graph.edges:
        if int(edge.source_id) in node_index and int(edge.target_id) in node_index:
            incoming[int(edge.target_id)].append(edge)
            outgoing[int(edge.source_id)].append(edge)
    effect_ids = {
        int(node.node_id)
        for node in nodes
        if node.node_type in {NodeType.STATE_MUTATION, NodeType.SINK_OPERATION}
        or (
            node.node_type == NodeType.ASSIGNMENT
            and str((node.semantic_fact or {}).get("kind", "")) in {"computed_write", "property_write"}
        )
    }
    target_nodes = [
        node for node in nodes
        if str(node.scope_qualname or node.scope_id or "").split(".")[-1] == target_function
    ]
    if not target_nodes:
        raise ValueError("target function was not represented in CPG")
    target_effects = [node for node in target_nodes if int(node.node_id) in effect_ids]
    if not target_effects:
        raise ValueError("target function has no parser-recognized effect node")
    binding_slots = _canonical_binding_slots(graph)
    events: list[list[float]] = []
    pointers: list[dict[str, Any]] = []
    candidate_event_indices: list[int] = []
    for index, node in enumerate(nodes):
        node_event_index = len(events)
        events.append(_event_for_node(
            node,
            node_index=index,
            node_count=len(nodes),
            source_length=source_length,
            incoming=incoming,
            outgoing=outgoing,
            effect_ids=effect_ids,
            binding_slots=binding_slots,
        ))
        pointers.append({
            "kind": "node",
            "node_index": int(index),
            "node_type": str(node.node_type.value),
            "scope": str(node.scope_qualname or node.scope_id or ""),
            "line": int(node.line_num),
            "end_line": int(node.end_line),
            "start_byte": int(node.start_byte),
            "end_byte": int(node.end_byte),
        })
        if int(node.node_id) in effect_ids:
            candidate_event_indices.append(node_event_index)
        relation_rows: list[tuple[int, int, str, str | None]] = []
        for edge in sorted(incoming.get(int(node.node_id), ()), key=lambda item: (item.edge_type, item.source_id)):
            relation_rows.append((int(edge.source_id), int(edge.target_id), str(edge.edge_type), edge.variable))
        for guard_id, branch in node.control_dependencies:
            if int(guard_id) in node_index:
                branch_name = str(branch).lower()
                relation_name = {
                    "true": "CONTROL_TRUE",
                    "false": "CONTROL_FALSE",
                    "body": "CONTROL_BODY",
                }.get(branch_name, "CONTROL_OTHER")
                relation_rows.append((int(guard_id), int(node.node_id), relation_name, None))
        seen: set[tuple[int, int, str, str | None]] = set()
        for source_id, target_id, relation, variable in relation_rows:
            key = (source_id, target_id, relation, variable)
            if key in seen:
                continue
            seen.add(key)
            source = graph.nodes.get(source_id)
            target = graph.nodes.get(target_id)
            if source is None or target is None:
                raise ValueError("CPG relation references a missing node")
            source_scope = str(source.scope_qualname or source.scope_id or "")
            slot = binding_slots.get((source_scope, str(variable)), 0) if variable else 0
            events.append(_relation_for_edge(
                relation,
                source,
                target,
                source_index=node_index[source_id],
                target_index=node_index[target_id],
                node_count=len(nodes),
                source_length=source_length,
                binding_slot=slot,
            ))
            pointers.append({
                "kind": "relation",
                "source_index": int(node_index[source_id]),
                "target_index": int(node_index[target_id]),
                "relation": relation,
                "variable_slot": int(slot % 8),
            })
    if len(events) != len(pointers) or not events:
        raise AssertionError("CPG event/pointer cardinality mismatch")
    root_node = min(target_effects, key=lambda item: (item.start_byte, item.node_id))
    root_node_index = node_index[int(root_node.node_id)]
    root_event_index = next(
        index for index, pointer in enumerate(pointers)
        if pointer.get("kind") == "node" and pointer.get("node_index") == root_node_index
    )
    target_event_indices = [
        index for index, pointer in enumerate(pointers)
        if pointer.get("kind") == "node" and pointer.get("scope", "").split(".")[-1] == target_function
    ]
    if len(events) > MAX_EVENTS:
        raise ValueError(f"generated CPG event stream exceeds lossless capacity: {len(events)}")
    sidecar = {
        "pointers": pointers,
        "root_event_index": int(root_event_index),
        "root_node_index": int(root_node_index),
        "target_event_indices": target_event_indices,
        "candidate_event_indices": candidate_event_indices,
        "event_sha256": _digest(events),
        "pointer_sha256": _digest(pointers),
        "node_count": len(nodes),
        "relation_count": sum(pointer.get("kind") == "relation" for pointer in pointers),
    }
    return events, sidecar


def _target_source(language: str, bug_kind: str, variant: str) -> str:
    if bug_kind not in BUG_KINDS or variant not in VARIANTS:
        raise ValueError("unknown generated target variant")
    if language == "python":
        if bug_kind == "missing_guard":
            body = (
                "    state['balance'] = value\n"
                if variant == "vulnerable" else
                "    if value > 0:\n        state['balance'] = value\n"
            )
            return "def process(value, state):\n" + body + "    return state\n"
        if bug_kind == "polarity_flip":
            condition = "value <= 0" if variant == "vulnerable" else "value > 0"
            return (
                "def process(value, state):\n"
                f"    permitted = {condition}\n"
                "    if permitted:\n"
                "        state['balance'] = value\n"
                "    return state\n"
            )
        assigned = "other" if variant == "vulnerable" else "value"
        return (
            "def process(value, other, state):\n"
            "    permitted = value > 0\n"
            "    if permitted:\n"
            f"        state['balance'] = {assigned}\n"
            "    return state\n"
        )
    if bug_kind == "missing_guard":
        body = (
            '  state["balance"] = value;\n'
            if variant == "vulnerable" else
            '  if (value > 0) { state["balance"] = value; }\n'
        )
        return "function process(value, state) {\n" + body + "  return state;\n}\n"
    if bug_kind == "polarity_flip":
        condition = "value <= 0" if variant == "vulnerable" else "value > 0"
        return (
            "function process(value, state) {\n"
            f"  const permitted = {condition};\n"
            "  if (permitted) { state[\"balance\"] = value; }\n"
            "  return state;\n}\n"
        )
    assigned = "other" if variant == "vulnerable" else "value"
    return (
        "function process(value, other, state) {\n"
        "  const permitted = value > 0;\n"
        f"  if (permitted) {{ state[\"balance\"] = {assigned}; }}\n"
        "  return state;\n}\n"
    )


def _decoy_source(language: str, index: int, style: str) -> str:
    if language == "python":
        if style in {"loop", "async"}:
            return (
                f"def helper_{index}(value, state):\n"
                "    total = 0\n"
                "    for item in (value, value + 1):\n"
                "        total += item\n"
                "    if total >= 0:\n"
                f"        state['d{index}'] = total\n"
                "    return state\n\n"
            )
        return (
            f"def helper_{index}(value, state):\n"
            "    normalized = value + 1\n"
            "    if normalized >= 0:\n"
            f"        state['d{index}'] = normalized\n"
            "    return state\n\n"
        )
    if style in {"loop", "async"}:
        return (
            f"function helper_{index}(value, state) {{\n"
            "  let total = 0;\n"
            "  for (const item of [value, value + 1]) { total += item; }\n"
            f"  if (total >= 0) {{ state[\"d{index}\"] = total; }}\n"
            "  return state;\n}\n\n"
        )
    return (
        f"function helper_{index}(value, state) {{\n"
        "  const normalized = value + 1;\n"
        f"  if (normalized >= 0) {{ state[\"d{index}\"] = normalized; }}\n"
        "  return state;\n}\n\n"
    )


def _source_for_row(
    seed: int,
    group: str,
    pair_index: int,
    variant: str,
    *,
    salt: int = 0,
) -> tuple[str, str, str]:
    rng = random.Random(f"pg514-source:{seed}:{group}:{pair_index}:{salt}")
    language = "python" if group.startswith("py") else "javascript"
    style = "loop" if "loop" in group or "async" in group else "plain"
    if "nested" in group:
        style = "loop"
    decoy_count = 34 + rng.randint(0, 10)
    target = _target_source(language, BUG_KINDS[pair_index % len(BUG_KINDS)], variant)
    decoys = [_decoy_source(language, index, style) for index in range(decoy_count)]
    if "reordered" in group:
        rng.shuffle(decoys)
    insert_at = rng.randint(0, len(decoys))
    pieces = decoys[:insert_at] + [target + "\n"] + decoys[insert_at:]
    return "".join(pieces), language, BUG_KINDS[pair_index % len(BUG_KINDS)]


def _build_row(
    seed: int,
    group: str,
    pair_index: int,
    variant: str,
    *,
    salt: int = 0,
) -> dict[str, Any]:
    source, language, bug_kind = _source_for_row(
        seed, group, pair_index, variant, salt=salt
    )
    if language == "python":
        graph = ASTCPGBuilder(source, file_path=f"{group}.py").build()
    else:
        graph = JavaScriptCPGBuilder(source, file_path=f"{group}.js").build()
    if graph.diagnostics:
        raise ValueError(f"generated source parser diagnostics: {graph.diagnostics}")
    events, sidecar = _graph_event_stream(
        graph,
        target_function="process",
        source_length=len(source.encode("utf-8")),
    )
    note_count = (len(events) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE
    if note_count > MAX_NOTES:
        raise ValueError("generated event stream exceeds note capacity")
    model_input = {
        "events": [[_finite(value) for value in event] for event in events],
        "event_count": len(events),
        "note_count": note_count,
        "events_per_note": EVENTS_PER_NOTE,
        "event_dim": EVENT_DIM,
        # Generic parser candidate interface: every state/sink effect is
        # eligible for review.  The target label is not used to construct it.
        "candidate_event_indices": list(sidecar["candidate_event_indices"]),
        "candidate_note_indices": sorted({
            int(index) // EVENTS_PER_NOTE
            for index in sidecar["candidate_event_indices"]
        }),
    }
    root_note = int(sidecar["root_event_index"]) // EVENTS_PER_NOTE
    label = 1 if variant == "vulnerable" else 0
    if bug_kind == "missing_guard":
        reason = "state mutation is not controlled by a dominating predicate"
    elif bug_kind == "polarity_flip":
        reason = "guard operator sends the unsafe polarity into the state mutation"
    else:
        reason = "guarded state mutation consumes a different binding than the checked value"
    return {
        "episode_id": f"{group}-{pair_index:02d}-{variant}",
        "pair_id": f"{group}-{pair_index:02d}",
        "source_group": group,
        "variant": variant,
        "model_input": model_input,
        "label": label,
        "human_annotation": {
            "label": "suspicious" if label else "clean",
            "reason": reason if label else "paired control preserves the intended source-to-effect contract",
            "bug_kind": bug_kind if label else "none",
            "language": language,
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "root_event_index": int(sidecar["root_event_index"]),
            "root_note_index": root_note,
            "causal_event_indices": list(sidecar["target_event_indices"]),
        },
        "source_sidecar": {
            "source": source,
            "language": language,
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "pointers": sidecar["pointers"],
            "event_sha256": sidecar["event_sha256"],
            "pointer_sha256": sidecar["pointer_sha256"],
            "root_event_index": int(sidecar["root_event_index"]),
            "root_note_index": root_note,
            "candidate_event_indices": list(sidecar["candidate_event_indices"]),
        },
        "context_sha256": _digest(model_input),
    }


def build_dataset(seed: int = 51400) -> dict[str, Any]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "holdout": [], "ood": []}
    seen_contexts: set[str] = set()
    for group in ALL_GROUPS:
        split = GROUP_SPLIT[group]
        for pair_index in range(PAIRS_PER_GROUP):
            # A benign decoy layout can occasionally produce the same
            # model-facing graph moments in two independent source groups.
            # Retry only the synthetic decoy salt until both pair members are
            # unique; the retry never changes labels or evaluator pointers.
            salt = 0
            while True:
                pair_rows = [
                    _build_row(seed, group, pair_index, variant, salt=salt)
                    for variant in VARIANTS
                ]
                pair_contexts = [row["context_sha256"] for row in pair_rows]
                if len(set(pair_contexts)) == len(pair_contexts) and not (set(pair_contexts) & seen_contexts):
                    break
                salt += 1
                if salt > 32:
                    raise ValueError("PG-514 could not disambiguate synthetic source moments")
            seen_contexts.update(pair_contexts)
            splits[split].extend(pair_rows)
    all_rows = [row for rows in splits.values() for row in rows]
    contexts = [row["context_sha256"] for row in all_rows]
    if len(contexts) != len(set(contexts)):
        raise ValueError("PG-514 visible context overlap")
    source_groups = {
        group: GROUP_SPLIT[group]
        for group in ALL_GROUPS
    }
    source_hashes = {
        group: _digest([
            row["human_annotation"]["source_sha256"]
            for row in all_rows if row["source_group"] == group
        ])
        for group in ALL_GROUPS
    }
    return {
        "experiment_id": "PG-514-CNMG",
        "schema_version": "parser-backed-continuous-causal-note-v1",
        "local_only": True,
        "sampling_seed": int(seed),
        "event_dim": EVENT_DIM,
        "events_per_note": EVENTS_PER_NOTE,
        "max_notes": MAX_NOTES,
        "splits": splits,
        "source_groups": source_groups,
        "source_group_hashes": source_hashes,
        "counts": {
            "train_rows": len(splits["train"]),
            "dev_rows": len(splits["dev"]),
            "holdout_rows": len(splits["holdout"]),
            "ood_rows": len(splits["ood"]),
            "total_rows": len(all_rows),
            "source_group_overlap": 0,
            "exact_context_overlap": 0,
            "unknown_node_type": 0,
            "unknown_relation": 0,
            "implicit_truncation": 0,
            "capacity_overflow": 0,
            "holdout_fit_count": 0,
        },
        "model_context": [
            "ordered_anonymous_cpg_events",
            "event_node_relation_features",
            "canonical_def_use_slots",
            "note_positions",
            "valid_event_mask",
        ],
        "context_firewall_fields_excluded": [
            "episode_id", "pair_id", "source_group", "variant", "label",
            "human_annotation", "source_sidecar", "language", "source",
            "source_path", "line", "byte_span", "node_id", "evaluator_answer",
            "cve", "advisory", "payload", "raw_response", "route", "url",
        ],
        "human_labelable_final_output": True,
        "continuous_memory_contract": {
            "full_event_stream_retained": True,
            "stream_order_preserved": True,
            "notes_are_bounded": True,
            "memory_matrix_is_opaque": True,
            "pointer_sidecar_is_reversible": True,
            "silent_truncation": False,
            "overflow_fails_closed": True,
        },
        "training_labels_evaluator_side_only": True,
        "fresh_synthetic_source_groups": len(ALL_GROUPS),
        "promotion": {
            "training_promotion_allowed": False,
            "memory_promotion_allowed": False,
            "payload_catalog_promotion_allowed": False,
            "vulnerability_claim_allowed": False,
        },
    }


__all__ = [
    "ALL_GROUPS", "BUG_KINDS", "DEV_GROUPS", "EVENT_DIM", "EVENTS_PER_NOTE",
    "GROUP_SPLIT", "HOLDOUT_GROUPS", "MAX_EVENTS", "MAX_NOTES", "OOD_GROUPS",
    "PAIRS_PER_GROUP", "RELATION_TYPES", "TRAIN_GROUPS", "build_dataset",
]
