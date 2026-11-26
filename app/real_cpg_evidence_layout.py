"""Target-anchored CPG evidence layout for PG-553.

PG-552 kept all node events first and appended all relation events afterwards.
That is a valid graph serialization, but it is a poor candidate-window layout:
an early candidate's bounded prefix often contains no CFG/DFG/CALL evidence.
This module is an independent diagnostic layout.  It emits each incoming
relation immediately before its target node and includes relation events in a
bounded candidate path.  It retains the same anonymous event schema and the
same candidate/window contract as PG-552; no labels, source text, coordinates,
package identity or evaluator data enter the model view.

The layout is static source-analysis evidence, not an online execution trace.
It deliberately does not execute JavaScript, resolve dependencies, access the
network, or compare a vulnerable and fixed tree while building a projection.
"""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from app.continuous_causal_note_dataset import (
    RELATION_TYPES,
    _canonical_binding_slots,
    _event_for_node,
    _relation_for_edge,
)
from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.real_cpg_window_projection import (
    ALLOWED_EXTENSIONS,
    MAX_CANDIDATES_PER_WINDOW,
    MAX_FILES,
    MAX_PATH_EVENTS,
    CandidateMeta,
    FileProjection,
    TreeProjection,
    _is_relevant_candidate,
    _relation_name,
    _safe_files,
    _sanitize_event,
    _scope_depth,
    iter_candidate_windows,
    model_view,
)


def _edge_rows(
    graph: CPGGraph,
    nodes: list[CPGNode],
    node_index: dict[int, int],
) -> tuple[
    dict[int, list[Any]],
    dict[int, list[Any]],
    dict[int, list[tuple[int, str]]],
    dict[int, list[tuple[int, int, str, str | None]]],
]:
    incoming: dict[int, list[Any]] = defaultdict(list)
    outgoing: dict[int, list[Any]] = defaultdict(list)
    predecessors: dict[int, list[tuple[int, str]]] = defaultdict(list)
    control_relations: dict[int, list[tuple[int, int, str, str | None]]] = defaultdict(list)
    for edge in graph.edges:
        source_id = int(edge.source_id)
        target_id = int(edge.target_id)
        if source_id not in node_index or target_id not in node_index:
            continue
        relation = _relation_name(str(edge.edge_type))
        incoming[target_id].append(edge)
        outgoing[source_id].append(edge)
        predecessors[target_id].append((source_id, relation))
    for node in nodes:
        target_id = int(node.node_id)
        for guard_id, branch in node.control_dependencies:
            guard_id = int(guard_id)
            if guard_id not in node_index:
                continue
            relation = {
                "true": "CONTROL_TRUE",
                "false": "CONTROL_FALSE",
                "body": "CONTROL_BODY",
            }.get(str(branch).lower(), "CONTROL_OTHER")
            control_relations[target_id].append((guard_id, target_id, relation, None))
            predecessors[target_id].append((guard_id, relation))
    return incoming, outgoing, predecessors, control_relations


def _rows_for_target(
    target_id: int,
    incoming: dict[int, list[Any]],
    control_relations: dict[int, list[tuple[int, int, str, str | None]]],
) -> list[tuple[int, int, str, str | None]]:
    rows: list[tuple[int, int, str, str | None]] = []
    for edge in sorted(
        incoming.get(target_id, ()),
        key=lambda item: (
            str(getattr(item, "edge_type", item[2] if isinstance(item, tuple) else "")),
            int(getattr(item, "source_id", item[0] if isinstance(item, tuple) else 0)),
        ),
    ):
        if isinstance(edge, tuple):
            rows.append((int(edge[0]), int(edge[1]), str(edge[2]), edge[3]))
        else:
            rows.append((int(edge.source_id), int(edge.target_id), str(edge.edge_type), edge.variable))
    rows.extend(control_relations.get(target_id, ()))
    return rows


def _target_anchored_file(graph: CPGGraph, source_length: int, relative_path: str) -> FileProjection:
    nodes = sorted(
        graph.nodes.values(),
        key=lambda item: (int(item.start_byte), int(item.end_byte), int(item.node_id)),
    )
    if not nodes:
        raise ValueError("real CPG file has no nodes")
    node_index = {int(node.node_id): index for index, node in enumerate(nodes)}
    incoming, outgoing, predecessors, control_relations = _edge_rows(graph, nodes, node_index)
    effect_ids = {
        int(node.node_id)
        for node in nodes
        if node.node_type in {NodeType.STATE_MUTATION, NodeType.SINK_OPERATION}
        or (
            node.node_type == NodeType.ASSIGNMENT
            and str((node.semantic_fact or {}).get("kind", "")) in {"computed_write", "property_write"}
        )
    }
    binding_slots = _canonical_binding_slots(graph)
    events: list[list[float]] = []
    node_event_indices: dict[int, int] = {}
    relation_event_indices: dict[tuple[int, int, str, str | None], int] = {}
    relation_event_lookup: dict[tuple[int, int, str], int] = {}
    seen_relations: set[tuple[int, int, str, str | None]] = set()
    relation_count = 0

    def emit_relation(row: tuple[int, int, str, str | None]) -> None:
        nonlocal relation_count
        source_id, target_id, relation, variable = row
        key = (int(source_id), int(target_id), str(relation), variable)
        if key in seen_relations:
            return
        source = graph.nodes.get(int(source_id))
        target = graph.nodes.get(int(target_id))
        if source is None or target is None:
            raise ValueError("real CPG relation references a missing node")
        source_scope = str(source.scope_qualname or source.scope_id or "")
        slot = binding_slots.get((source_scope, str(variable)), 0) if variable else 0
        relation_event_indices[key] = len(events)
        relation_event_lookup.setdefault((int(source_id), int(target_id), str(relation)), len(events))
        events.append(
            _sanitize_event(
                _relation_for_edge(
                    str(relation),
                    source,
                    target,
                    source_index=node_index[int(source_id)],
                    target_index=node_index[int(target_id)],
                    node_count=len(nodes),
                    source_length=source_length,
                    binding_slot=slot,
                )
            )
        )
        seen_relations.add(key)
        relation_count += 1

    # Relation events are target-anchored.  Every target node's incoming graph
    # evidence is available immediately before that node's event, so a
    # bounded prefix can observe its DFG/CFG/CALL facts.
    for index, node in enumerate(nodes):
        for row in _rows_for_target(int(node.node_id), incoming, control_relations):
            emit_relation(row)
        node_event_indices[int(node.node_id)] = len(events)
        events.append(
            _sanitize_event(
                _event_for_node(
                    node,
                    node_index=index,
                    node_count=len(nodes),
                    source_length=source_length,
                    incoming=incoming,
                    outgoing=outgoing,
                    effect_ids=effect_ids,
                    binding_slots=binding_slots,
                )
            )
        )

    candidates: list[CandidateMeta] = []
    for node in nodes:
        if not _is_relevant_candidate(node):
            continue
        candidates.append(
            CandidateMeta(
                file=relative_path,
                line=int(node.line_num),
                end_line=int(node.end_line),
                node_type=str(node.node_type.value),
                scope_depth=_scope_depth(node),
                event_index=int(node_event_indices[int(node.node_id)]),
                node_id=int(node.node_id),
                start_byte=int(getattr(node, "start_byte", -1)),
                end_byte=int(getattr(node, "end_byte", -1)),
                ast_type=str(getattr(node, "ast_type", "")),
                scope_qualname=str(getattr(node, "scope_qualname", "") or getattr(node, "scope_id", "")),
            )
        )
    candidates.sort(key=lambda item: (item.event_index, item.line, item.node_id))

    priority = {
        "DFG": 0,
        "PARAM_IN": 1,
        "RETURN": 2,
        "CONTROL_TRUE": 3,
        "CONTROL_FALSE": 3,
        "CONTROL_BODY": 3,
        "CFG": 4,
        "CALL": 5,
        "AST_PARENT": 6,
        "DOM": 7,
    }
    node_predecessors = {
        target_id: [
            source_id
            for source_id, _ in sorted(
                rows,
                key=lambda item: (priority.get(item[1], 99), node_index.get(item[0], 10**9)),
            )
        ]
        for target_id, rows in predecessors.items()
    }

    def path_for(node_id: int) -> list[int]:
        chosen = [int(node_id)]
        chosen_pairs: list[tuple[int, int, str]] = []
        seen = {int(node_id)}
        queue: deque[int] = deque([int(node_id)])
        while queue and len(chosen) < MAX_PATH_EVENTS:
            current = queue.popleft()
            for predecessor in node_predecessors.get(current, ()):
                if predecessor in seen or predecessor not in node_event_indices:
                    continue
                relation = next(
                    (
                        item[1]
                        for item in predecessors.get(current, ())
                        if int(item[0]) == int(predecessor)
                    ),
                    "CFG",
                )
                seen.add(predecessor)
                chosen.append(int(predecessor))
                chosen_pairs.append((int(predecessor), int(current), str(relation)))
                queue.append(int(predecessor))
                if len(chosen) >= MAX_PATH_EVENTS:
                    break
        indices = {int(node_event_indices[item]) for item in chosen}
        for source_id, target_id, relation in chosen_pairs:
            relation_event_index = relation_event_lookup.get(
                (int(source_id), int(target_id), str(relation))
            )
            if relation_event_index is not None:
                indices.add(int(relation_event_index))
        # A source-order prefix must end at the candidate.  Loop-back edges can
        # point from a later source node to an earlier target; retain their
        # relation token only when it occurs before the candidate event.
        candidate_index = int(node_event_indices[int(node_id)])
        ordered = sorted(index for index in indices if index <= candidate_index)
        if len(ordered) > MAX_PATH_EVENTS:
            ordered = ordered[-MAX_PATH_EVENTS:]
        if not ordered or ordered[-1] != candidate_index:
            ordered = [candidate_index]
        return ordered

    paths = [path_for(item.node_id) for item in candidates]
    if any(not path or path[-1] != item.event_index for path, item in zip(paths, candidates)):
        raise ValueError("target-anchored candidate path endpoint drift")
    return FileProjection(
        relative_path=relative_path,
        events=events,
        node_event_indices=node_event_indices,
        node_predecessors=node_predecessors,
        candidates=candidates,
        paths=paths,
        node_count=len(nodes),
        relation_count=relation_count,
        relation_event_indices=relation_event_indices,
    )


def project_file_target_anchored(path: Path, tree: Path, *, max_file_bytes: int = 250_000) -> FileProjection:
    if path.is_symlink() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("file is outside the JavaScript source allowlist")
    if int(path.stat().st_size) > int(max_file_bytes):
        raise OverflowError("file_size_capacity_exceeded")
    source = path.read_text(encoding="utf-8", errors="replace")
    relative = str(path.relative_to(tree)).replace("\\", "/")
    graph = JavaScriptCPGBuilder(source, file_path=relative).build()
    if graph.diagnostics:
        raise ValueError(";".join(str(item) for item in graph.diagnostics[:4]))
    if not graph.nodes:
        return FileProjection(
            relative_path=relative,
            events=[],
            node_event_indices={},
            node_predecessors={},
            candidates=[],
            paths=[],
            node_count=0,
            relation_count=0,
        )
    return _target_anchored_file(graph, len(source.encode("utf-8")), relative)


def project_tree_target_anchored(
    tree: Path,
    *,
    max_files: int = MAX_FILES,
    max_file_bytes: int = 250_000,
) -> TreeProjection:
    selected, files_truncated = _safe_files(tree, max_files)
    stats = {
        "files_discovered": len(selected) + files_truncated,
        "files_considered": 0,
        "files_parsed": 0,
        "files_skipped_big": 0,
        "files_truncated": int(files_truncated),
        "files_read_error": 0,
        "cpg_errors": 0,
        "nodes_seen": 0,
        "relations_seen": 0,
        "event_count": 0,
        "candidate_count": 0,
        "files_over_max_events": 0,
    }
    projections: list[FileProjection] = []
    for path in selected:
        stats["files_considered"] += 1
        try:
            item = project_file_target_anchored(path, tree, max_file_bytes=max_file_bytes)
        except OverflowError:
            stats["files_skipped_big"] += 1
            continue
        except (OSError, UnicodeError):
            stats["files_read_error"] += 1
            continue
        except Exception:
            stats["cpg_errors"] += 1
            continue
        projections.append(item)
        stats["files_parsed"] += 1
        stats["nodes_seen"] += item.node_count
        stats["relations_seen"] += item.relation_count
        stats["event_count"] += item.event_count
        stats["candidate_count"] += len(item.candidates)
        if item.event_count > 1536:
            stats["files_over_max_events"] += 1
    if not projections:
        status = "no_source_files" if not selected else "parser_or_capacity_blocked"
    elif stats["files_parsed"] < stats["files_considered"]:
        status = "partially_parsed"
    else:
        status = "parsed"
    return TreeProjection(files=projections, stats=stats, status=status)


__all__ = [
    "MAX_CANDIDATES_PER_WINDOW",
    "iter_candidate_windows",
    "model_view",
    "project_file_target_anchored",
    "project_tree_target_anchored",
]
