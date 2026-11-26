"""Real-source JavaScript CPG to bounded anonymous candidate windows.

PG-552 uses this adapter as a representation diagnostic.  It parses local
JavaScript-family source files with the existing Tree-sitter CPG builder and
projects each candidate into a bounded, causal prefix window.  The model sees
only anonymous parser-derived float events, candidate positions and a path of
event indices.  File names, source text, coordinates, package metadata and
labels remain evaluator-side objects and are never returned by
``model_view``.

The adapter intentionally does not execute a package, resolve dependencies or
compare a vulnerable tree with a fixed tree.  A window is a capacity adapter,
not a semantic verdict.  If a file is too large, unreadable or outside the
allowlisted extension set, the status is recorded explicitly instead of
silently truncating it.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import hashlib
import math
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.continuous_causal_note_dataset import (
    EVENT_DIM,
    EVENTS_PER_NOTE,
    MAX_EVENTS,
    MAX_NOTES,
    RELATION_TYPES,
    SCALAR_BASE,
    _canonical_binding_slots,
    _event_for_node,
    _finite,
    _relation_for_edge,
)
ALLOWED_EXTENSIONS = frozenset({".js", ".cjs", ".mjs"})
WINDOW_EVENTS = 512
WINDOW_STRIDE = 384
MAX_FILES = 400
MAX_FILE_BYTES = 250_000
MAX_CANDIDATES_PER_WINDOW = 512
MAX_PATH_EVENTS = 13
RELEVANT_CANDIDATE_TYPES = frozenset(
    {
        NodeType.ASSIGNMENT,
        NodeType.GUARD_COND,
        NodeType.CALL_EXPR,
        NodeType.RETURN_VAL,
        NodeType.RAISE_STMT,
        NodeType.STATE_MUTATION,
        NodeType.SANITIZER_CALL,
        NodeType.DECODER_CALL,
        NodeType.SOURCE_INPUT,
        NodeType.SINK_OPERATION,
        NodeType.LOCK_CONTEXT,
        NodeType.TRY_CONTEXT,
        NodeType.LOOP_STMT,
    }
)
RELEVANT_CANDIDATE_FACT_KEYS = frozenset(
    {
        "effect_type",
        "assignment_present",
        "computed_lhs",
        "dynamic_key",
        "guard_uses",
        "comparisons",
        "comparison_facts",
        "resolved_call_count",
        "unresolved_call_count",
    }
)


@dataclass(frozen=True)
class CandidateMeta:
    """Evaluator-side identity for one parser candidate."""

    file: str
    line: int
    end_line: int
    node_type: str
    scope_depth: int
    event_index: int
    node_id: int
    # These coordinates are deliberately evaluator-side only.  The model
    # receives event indices and anonymous event floats, never source bytes,
    # names or this identity record.  Keeping the exact span here prevents a
    # same-line/same-kind AST node from being mistaken for another candidate.
    start_byte: int = -1
    end_byte: int = -1
    ast_type: str = ""
    scope_qualname: str = ""


@dataclass
class FileProjection:
    """Full anonymous event stream plus evaluator-side candidate metadata."""

    relative_path: str
    events: list[list[float]]
    node_event_indices: dict[int, int]
    node_predecessors: dict[int, list[int]]
    candidates: list[CandidateMeta]
    paths: list[list[int]]
    node_count: int
    relation_count: int
    # Evaluator-side mapping retained for representation audits.  The model
    # only receives the anonymous event array and path indices; this mapping
    # is never returned by ``model_view``.
    relation_event_indices: dict[tuple[int, int, str, str | None], int] = field(default_factory=dict)

    @property
    def event_count(self) -> int:
        return len(self.events)


@dataclass
class TreeProjection:
    """Projection result for one local package tree."""

    files: list[FileProjection]
    stats: dict[str, int]
    status: str

    @property
    def event_count(self) -> int:
        return sum(item.event_count for item in self.files)

    @property
    def candidate_count(self) -> int:
        return sum(len(item.candidates) for item in self.files)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _safe_files(tree: Path, max_files: int) -> tuple[list[Path], int]:
    if not tree.is_dir():
        return [], 0
    files = [
        path
        for path in sorted(tree.rglob("*"))
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in ALLOWED_EXTENSIONS
        and "node_modules" not in path.parts
        and not path.name.endswith((".min.js", ".min.cjs", ".min.mjs"))
    ]
    limit = max(1, int(max_files))
    return files[:limit], max(0, len(files) - limit)


def _scope_depth(node: CPGNode) -> int:
    scope = str(node.scope_qualname or node.scope_id or "")
    return len([part for part in scope.split(".") if part])


def _is_relevant_candidate(node: CPGNode) -> bool:
    """Exclude declarations/parameters whose generic facts create noise."""

    if node.node_type in RELEVANT_CANDIDATE_TYPES:
        return True
    fact = node.semantic_fact or {}
    return bool(RELEVANT_CANDIDATE_FACT_KEYS.intersection(fact))


def _sanitize_event(event: Sequence[float]) -> list[float]:
    """Remove absolute source coordinates while retaining relative order.

    The historical event encoder places normalized byte span and line values
    immediately after the normalized event order.  PG-552 keeps the first
    value (relative order inside the parsed file) and removes the four source
    coordinate values so a package path or line number cannot become a
    shortcut.  All other dimensions are parser-derived structural facts.
    """

    if len(event) != EVENT_DIM:
        raise ValueError("real CPG event width drift")
    value = [_finite(float(item)) for item in event]
    value[SCALAR_BASE + 1 : SCALAR_BASE + 5] = [0.0] * 4
    return value


def _relation_name(edge_type: str) -> str:
    if edge_type not in RELATION_TYPES:
        raise ValueError(f"unregistered CPG relation type: {edge_type}")
    return edge_type


def _graph_events(graph: CPGGraph, source_length: int, relative_path: str) -> FileProjection:
    nodes = sorted(
        graph.nodes.values(),
        key=lambda item: (int(item.start_byte), int(item.end_byte), int(item.node_id)),
    )
    if not nodes:
        raise ValueError("real CPG file has no nodes")
    node_index = {int(node.node_id): index for index, node in enumerate(nodes)}
    incoming: dict[int, list[Any]] = defaultdict(list)
    outgoing: dict[int, list[Any]] = defaultdict(list)
    predecessors: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for edge in graph.edges:
        source_id = int(edge.source_id)
        target_id = int(edge.target_id)
        if source_id not in node_index or target_id not in node_index:
            continue
        relation = _relation_name(str(edge.edge_type))
        incoming[target_id].append(edge)
        outgoing[source_id].append(edge)
        predecessors[target_id].append((source_id, relation))
    control_relations: dict[int, list[tuple[int, int, str, str | None]]] = defaultdict(list)
    for node in nodes:
        for guard_id, branch in node.control_dependencies:
            guard_id = int(guard_id)
            if guard_id not in node_index:
                continue
            branch_name = str(branch).lower()
            relation = {
                "true": "CONTROL_TRUE",
                "false": "CONTROL_FALSE",
                "body": "CONTROL_BODY",
            }.get(branch_name, "CONTROL_OTHER")
            control_relations[int(node.node_id)].append((guard_id, int(node.node_id), relation, None))
            predecessors[int(node.node_id)].append((guard_id, relation))

    effect_ids = {
        int(node.node_id)
        for node in nodes
        if node.node_type in {NodeType.STATE_MUTATION, NodeType.SINK_OPERATION}
        or (
            node.node_type == NodeType.ASSIGNMENT
            and str((node.semantic_fact or {}).get("kind", ""))
            in {"computed_write", "property_write"}
        )
    }
    binding_slots = _canonical_binding_slots(graph)
    events: list[list[float]] = []
    node_event_indices: dict[int, int] = {}
    relation_count = 0

    # Emit all node events first.  This makes every candidate address stable
    # before relation events are appended and avoids using line ordering as a
    # graph identity.
    for index, node in enumerate(nodes):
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

    # Relation events are appended after node events.  The pointer is only
    # needed for audit/debug; the model sees the anonymous relation vector.
    seen_relations: set[tuple[int, int, str, str | None]] = set()
    relation_event_indices: dict[tuple[int, int, str, str | None], int] = {}
    for node in nodes:
        target_id = int(node.node_id)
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
        for source_id, _, relation, variable in rows:
            key = (source_id, target_id, relation, variable)
            if key in seen_relations:
                continue
            seen_relations.add(key)
            source = graph.nodes.get(source_id)
            target = graph.nodes.get(target_id)
            if source is None or target is None:
                raise ValueError("real CPG relation references a missing node")
            source_scope = str(source.scope_qualname or source.scope_id or "")
            slot = binding_slots.get((source_scope, str(variable)), 0) if variable else 0
            relation_event_indices[key] = len(events)
            events.append(
                _sanitize_event(
                    _relation_for_edge(
                        relation,
                        source,
                        target,
                        source_index=node_index[source_id],
                        target_index=node_index[target_id],
                        node_count=len(nodes),
                        source_length=source_length,
                        binding_slot=slot,
                    )
                )
            )
            relation_count += 1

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

    # A bounded backward graph walk produces a path that ends at the candidate.
    # Paths contain node events only; relation topology is already present in
    # the event stream.  Priority makes DFG/branch facts win over incidental
    # AST edges without inventing a rule label.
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
    node_predecessors: dict[int, list[int]] = {}
    for target_id, rows in predecessors.items():
        ordered = sorted(
            rows,
            key=lambda item: (priority.get(item[1], 99), node_index.get(item[0], 10**9)),
        )
        node_predecessors[target_id] = [source_id for source_id, _ in ordered]

    def path_for(node_id: int) -> list[int]:
        chosen = [int(node_id)]
        seen = {int(node_id)}
        queue: deque[int] = deque([int(node_id)])
        while queue and len(chosen) < MAX_PATH_EVENTS:
            current = queue.popleft()
            for predecessor in node_predecessors.get(current, ()):
                if predecessor in seen or predecessor not in node_event_indices:
                    continue
                seen.add(predecessor)
                chosen.append(predecessor)
                queue.append(predecessor)
                if len(chosen) >= MAX_PATH_EVENTS:
                    break
        return [node_event_indices[item] for item in reversed(chosen)]

    paths = [path_for(item.node_id) for item in candidates]
    if any(not path or path[-1] != item.event_index for path, item in zip(paths, candidates)):
        raise ValueError("real CPG candidate path endpoint drift")
    if len(events) > max(MAX_EVENTS, 1):
        # The full graph is retained in memory for this diagnostic and is
        # windowed later.  The event stream is not silently cut here.
        pass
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


def project_file(path: Path, tree: Path, *, max_file_bytes: int = MAX_FILE_BYTES) -> FileProjection:
    if path.is_symlink() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("file is outside the JavaScript source allowlist")
    size = int(path.stat().st_size)
    if size > int(max_file_bytes):
        raise OverflowError("file_size_capacity_exceeded")
    source = path.read_text(encoding="utf-8", errors="replace")
    relative = str(path.relative_to(tree)).replace("\\", "/")
    graph = JavaScriptCPGBuilder(source, file_path=relative).build()
    if graph.diagnostics:
        raise ValueError(";".join(str(item) for item in graph.diagnostics[:4]))
    if not graph.nodes:
        # An empty re-export/module shell is valid JavaScript.  It contributes
        # no candidate window, but it is still a successfully parsed file and
        # must not be misreported as a CPG failure.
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
    return _graph_events(graph, len(source.encode("utf-8")), relative)


def project_tree(
    tree: Path,
    *,
    max_files: int = MAX_FILES,
    max_file_bytes: int = MAX_FILE_BYTES,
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
            if int(path.stat().st_size) > int(max_file_bytes):
                stats["files_skipped_big"] += 1
                continue
            item = project_file(path, tree, max_file_bytes=max_file_bytes)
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
        if item.event_count > MAX_EVENTS:
            stats["files_over_max_events"] += 1
    if not projections:
        status = "no_source_files" if not selected else "parser_or_capacity_blocked"
    elif stats["files_parsed"] < stats["files_considered"]:
        status = "partially_parsed"
    else:
        status = "parsed"
    return TreeProjection(files=projections, stats=stats, status=status)


def _summary(projection: TreeProjection) -> dict[str, Any]:
    stats = {str(key): int(value) for key, value in projection.stats.items()}
    candidate_digest = hashlib.sha256()
    event_digest = hashlib.sha256()
    for file_projection in projection.files:
        candidate_digest.update(
            repr(
                [
                    (item.line, item.end_line, item.node_type, item.scope_depth, item.event_index)
                    for item in file_projection.candidates
                ]
            ).encode("utf-8")
        )
        for event in file_projection.events:
            for value in event:
                event_digest.update(bytes(float(value).hex(), "ascii"))
    return {
        "status": projection.status,
        "stats": stats,
        "candidate_event_sha256": candidate_digest.hexdigest(),
        "anonymous_event_sha256": event_digest.hexdigest(),
        "model_view_contract": {
            "contains_only": [
                "anonymous_event_floats",
                "candidate_event_indices",
                "causal_path_event_indices",
                "valid_event_mask",
            ],
            "source_text": False,
            "absolute_coordinates": False,
            "file_names": False,
            "package_metadata": False,
            "labels": False,
            "evaluator_answer": False,
        },
    }


def project_tree_summary(tree: Path, *, max_files: int = MAX_FILES, max_file_bytes: int = MAX_FILE_BYTES) -> dict[str, Any]:
    return _summary(project_tree(tree, max_files=max_files, max_file_bytes=max_file_bytes))


def _summary_worker(tree_name: str, max_files: int, max_file_bytes: int, connection: Any) -> None:
    try:
        connection.send({"ok": True, "value": project_tree_summary(Path(tree_name), max_files=max_files, max_file_bytes=max_file_bytes)})
    except BaseException as exc:
        connection.send({"ok": False, "error": repr(exc)})
    finally:
        connection.close()


def project_tree_summary_with_timeout(
    tree: Path,
    *,
    timeout_seconds: float = 30.0,
    max_files: int = MAX_FILES,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> dict[str, Any]:
    if float(timeout_seconds) <= 0:
        raise ValueError("timeout_seconds must be positive")
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_summary_worker,
        args=(str(tree), int(max_files), int(max_file_bytes), sender),
    )
    process.start()
    sender.close()
    packet: dict[str, Any] | None = None
    try:
        if receiver.poll(float(timeout_seconds)):
            packet = receiver.recv()
    finally:
        receiver.close()
        if process.is_alive():
            process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
    if packet and packet.get("ok"):
        return dict(packet["value"])
    if packet and not packet.get("ok"):
        return {"status": "parser_error", "error": str(packet.get("error", "worker_error")), "stats": {}}
    return {"status": "timeout", "error": f"timeout_after_{float(timeout_seconds):g}s", "stats": {"timed_out": 1}}


def window_for_candidates(
    file_projection: FileProjection,
    candidate_slots: Sequence[int],
    *,
    start: int | None = None,
    end: int | None = None,
    window_events: int = WINDOW_EVENTS,
) -> dict[str, Any]:
    """Create one model-only window containing one or more candidates."""

    if not candidate_slots:
        raise ValueError("window requires a candidate")
    if len(candidate_slots) > MAX_CANDIDATES_PER_WINDOW:
        raise ValueError("candidate window capacity exceeded")
    chosen = [file_projection.candidates[int(index)] for index in candidate_slots]
    first = min(item.event_index for item in chosen)
    last = max(item.event_index for item in chosen)
    if start is None:
        start = max(0, first - max(0, int(window_events) - WINDOW_STRIDE))
    if end is None:
        end = min(file_projection.event_count, int(start) + int(window_events))
    start = max(0, int(start))
    end = min(file_projection.event_count, int(end))
    if end <= start or first < start or last >= end:
        raise ValueError("candidate is outside the requested window")
    events = [list(event) for event in file_projection.events[start:end]]
    local_candidates = [int(item.event_index - start) for item in chosen]
    local_paths: list[list[int]] = []
    for slot, item in zip(candidate_slots, chosen):
        global_path = file_projection.paths[int(slot)]
        path = [int(index - start) for index in global_path if start <= index <= item.event_index]
        if not path or path[-1] != local_candidates[len(local_paths)]:
            path = [local_candidates[len(local_paths)]]
        # Preserve order and reject duplicate event indices.
        unique: list[int] = []
        for index in path:
            if index not in unique:
                unique.append(index)
        path = unique[-MAX_PATH_EVENTS:]
        if path[-1] != local_candidates[len(local_paths)]:
            path = [local_candidates[len(local_paths)]]
        local_paths.append(path)
    return {
        "events": events,
        "event_count": len(events),
        "note_count": (len(events) + EVENTS_PER_NOTE - 1) // EVENTS_PER_NOTE,
        "events_per_note": EVENTS_PER_NOTE,
        "event_dim": EVENT_DIM,
        "candidate_event_indices": local_candidates,
        "paths": local_paths,
    }


def iter_candidate_windows(
    file_projection: FileProjection,
    *,
    window_events: int = WINDOW_EVENTS,
    window_stride: int = WINDOW_STRIDE,
) -> Iterable[tuple[list[int], dict[str, Any]]]:
    """Yield overlapping source-order groups without silently dropping candidates."""

    buckets: dict[int, list[int]] = defaultdict(list)
    stride = max(1, int(window_stride))
    for slot, candidate in enumerate(file_projection.candidates):
        buckets[int(candidate.event_index) // stride].append(slot)
    for bucket in sorted(buckets):
        slots = buckets[bucket]
        base_start = bucket * stride
        start = max(0, base_start - max(0, int(window_events) - stride))
        end = min(file_projection.event_count, start + int(window_events))
        for offset in range(0, len(slots), MAX_CANDIDATES_PER_WINDOW):
            subset = slots[offset : offset + MAX_CANDIDATES_PER_WINDOW]
            yield subset, window_for_candidates(
                file_projection,
                subset,
                start=start,
                end=end,
                window_events=window_events,
            )


def model_view(window: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact model-facing shape and fail on side-channel fields."""

    allowed = {
        "events",
        "event_count",
        "note_count",
        "events_per_note",
        "event_dim",
        "candidate_event_indices",
        "paths",
    }
    if set(window) - allowed:
        raise ValueError("window contains evaluator-side fields")
    view = {key: window[key] for key in allowed}
    if any(key in repr(view).casefold() for key in ("source", "package", "cve", "payload", "answer", "url")):
        # This is intentionally conservative: numeric model views should not
        # accidentally acquire a textual side channel in a future extension.
        raise ValueError("model window text firewall failed")
    return view


__all__ = [
    "ALLOWED_EXTENSIONS",
    "CandidateMeta",
    "FileProjection",
    "MAX_CANDIDATES_PER_WINDOW",
    "MAX_FILE_BYTES",
    "MAX_FILES",
    "MAX_PATH_EVENTS",
    "TreeProjection",
    "WINDOW_EVENTS",
    "WINDOW_STRIDE",
    "iter_candidate_windows",
    "model_view",
    "project_file",
    "project_tree",
    "project_tree_summary",
    "project_tree_summary_with_timeout",
    "window_for_candidates",
]
