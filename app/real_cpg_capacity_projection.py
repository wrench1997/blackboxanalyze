"""Lossless large-file capacity adapter for the real JavaScript CPG.

PG-557 showed that the expensive part of the existing projection is not the
Tree-sitter syntax parse.  It is feeding a multi-megabyte bundle through one
Python CPG builder state: definition frontiers, callback traversal and graph
finalisation then grow together.  This module keeps the full source in
memory only long enough to parse it once, shards oversized syntax units into
bounded, source-mapped regions, builds the existing CPG per region, and
merges only evidence that can be established without guessing.

The adapter is deliberately separate from the PG-552/553 baseline.  It is a
capacity/representation preflight, not a security verdict.  It never runs a
package, resolves dependencies, opens a network connection, creates a wire,
or emits a payload.  An omitted cross-region relation is recorded as unknown;
it is never silently turned into a CFG/DFG/CALL edge.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import tree_sitter
import tree_sitter_javascript

from app.cpg_engine.ast_dataflow import CPGEdge, CPGGraph, CPGNode, NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.continuous_causal_note_dataset import EVENT_DIM, _event_for_node
from app.real_cpg_evidence_layout import _target_anchored_file
from app.real_cpg_window_projection import (
    ALLOWED_EXTENSIONS,
    MAX_CANDIDATES_PER_WINDOW,
    MAX_PATH_EVENTS,
    CandidateMeta,
    FileProjection,
    TreeProjection,
    _graph_events,
    _is_relevant_candidate,
    _relation_name,
    _safe_files,
    _sanitize_event,
    _scope_depth,
    iter_candidate_windows,
    model_view,
)


# Keep every builder invocation well below the PG-557 multi-megabyte failure
# mode.  The full source is never cut; only the builder's working region is
# bounded.
REGION_BYTES = 200_000
MAX_FILES = 5_000
MAX_SOURCE_BYTES = 64 * 1024 * 1024
FUNCTION_TYPES = frozenset(
    {
        "function_declaration",
        "function_expression",
        "arrow_function",
        "method_definition",
        "generator_function_declaration",
    }
)
STATEMENT_TYPES = frozenset(
    {
        "expression_statement",
        "lexical_declaration",
        "variable_declaration",
        "using_declaration",
        "return_statement",
        "throw_statement",
        "if_statement",
        "for_statement",
        "for_in_statement",
        "for_of_statement",
        "while_statement",
        "do_statement",
        "try_statement",
        "switch_statement",
        "class_declaration",
        "import_statement",
        "export_statement",
    }
)
IGNORED_SYNTAX_TYPES = frozenset({"comment", "identifier", "property_identifier", "string", "template_string"})


@dataclass(frozen=True)
class SourceSegment:
    """Mapping from a generated region byte span to original source bytes."""

    local_start: int
    local_end: int
    source_start: int
    source_end: int


@dataclass(frozen=True)
class RegionSpec:
    """One bounded CPG builder input and its source mapping."""

    kind: str
    source_start: int
    source_end: int
    snippet: bytes
    segments: tuple[SourceSegment, ...]
    full_source_spans: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class RegionBuildResult:
    graph: CPGGraph | None
    spec: RegionSpec
    error: str | None = None


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _line_starts(source: bytes) -> list[int]:
    starts = [0]
    for index, value in enumerate(source):
        if value == 10:
            starts.append(index + 1)
    return starts


def _line_at(starts: Sequence[int], offset: int) -> int:
    return bisect_right(starts, max(0, int(offset)))


def _node_size(node: tree_sitter.Node) -> int:
    return max(0, int(node.end_byte) - int(node.start_byte))


def _named_children(node: tree_sitter.Node) -> list[tree_sitter.Node]:
    return [child for child in node.named_children if int(child.end_byte) > int(child.start_byte)]


def _syntax_error_profile(root: tree_sitter.Node) -> tuple[bool, bool]:
    """Return (parser_error, recoverable_missing_semicolon_only).

    Some minified ESM bundles rely on JavaScript automatic semicolon
    insertion.  The Tree-sitter grammar can expose that as a missing ``;``
    recovery node even though there is no ERROR node and the code is
    executable JavaScript.  Keep the recovery count explicit, but do not
    misclassify this narrow parser recovery as a lost source region.
    """

    errors: list[tree_sitter.Node] = []
    stack = [root]
    while stack:
        current = stack.pop()
        if current.is_missing or current.type == "ERROR":
            errors.append(current)
        stack.extend(reversed(current.children))
    if not errors:
        return False, False
    recoverable = all(bool(item.is_missing) and str(item.type) == ";" for item in errors)
    return True, recoverable


def _exact_region(source: bytes, start: int, end: int, kind: str) -> RegionSpec:
    start = max(0, int(start))
    end = max(start, min(len(source), int(end)))
    snippet = source[start:end]
    return RegionSpec(
        kind=str(kind),
        source_start=start,
        source_end=end,
        snippet=snippet,
        segments=(SourceSegment(0, len(snippet), start, end),),
        full_source_spans=((start, end),),
    )


def _wrapped_region(source: bytes, node: tree_sitter.Node) -> RegionSpec:
    """Make an expression/function node a valid standalone program."""

    start, end = int(node.start_byte), int(node.end_byte)
    raw = source[start:end]
    if node.type == "method_definition":
        prefix, suffix = b"({", b"});"
    else:
        prefix, suffix = b"(", b");"
    snippet = prefix + raw + suffix
    return RegionSpec(
        kind=f"wrapped_{node.type}",
        source_start=start,
        source_end=end,
        snippet=snippet,
        segments=(SourceSegment(len(prefix), len(prefix) + len(raw), start, end),),
        full_source_spans=((start, end),),
    )


def _function_body(node: tree_sitter.Node) -> tree_sitter.Node | None:
    try:
        body = node.child_by_field_name("body")
    except Exception:
        body = None
    return body if body is not None else None


def _function_wrapper(node_type: str) -> tuple[bytes, bytes]:
    if node_type == "method_definition":
        return b"({", b"});"
    if node_type in {"function_expression", "arrow_function"}:
        return b"(", b");"
    return b"", b""


def _function_chunks(source: bytes, node: tree_sitter.Node, limit: int) -> list[RegionSpec]:
    """Split a large function body into source-mapped, valid function regions.

    Each chunk repeats only the original function header and wraps a
    contiguous set of complete body statements.  The repeated header is a
    parser scaffold, not model input; node offsets are mapped back to the
    original file before event creation.  Cross-chunk DFG/CFG is linked only
    later when the same lexical scope and ordering make the relation explicit.
    """

    body = _function_body(node)
    if body is None:
        return []
    if body.type not in {"statement_block", "class_body"}:
        # Bundlers commonly use a giant arrow/function expression whose body
        # is one expression.  It cannot be safely split into arbitrary byte
        # slices, but its nested function expressions are independently
        # parseable and account for most executable logic.  Recover those
        # regions explicitly and leave the enclosing expression relation
        # unknown.
        nested_regions: list[RegionSpec] = []
        for nested in _maximal_functions(body):
            if _node_size(nested) <= limit:
                nested_regions.append(
                    _wrapped_region(source, nested)
                    if nested.type in {"function_expression", "arrow_function", "method_definition"}
                    else _exact_region(source, int(nested.start_byte), int(nested.end_byte), "nested_function")
                )
            else:
                nested_regions.extend(_function_chunks(source, nested, limit))
        return nested_regions
    statements = _named_children(body)
    if not statements:
        return []
    node_start, body_start = int(node.start_byte), int(body.start_byte)
    header = source[node_start:body_start]
    prefix, suffix = _function_wrapper(str(node.type))
    overhead = len(prefix) + len(header) + 2 + len(suffix)
    budget = int(limit) - overhead
    if budget <= 64:
        return []
    result: list[RegionSpec] = []
    current: list[tree_sitter.Node] = []
    current_bytes = 0

    def flush() -> None:
        nonlocal current, current_bytes
        if not current:
            return
        pieces: list[bytes] = [prefix, header, b"{"]
        segments: list[SourceSegment] = []
        local_offset = len(prefix) + len(header) + 1
        for position, statement in enumerate(current):
            raw_start, raw_end = int(statement.start_byte), int(statement.end_byte)
            raw = source[raw_start:raw_end]
            if position:
                pieces.append(b"\n")
                local_offset += 1
            pieces.append(raw)
            segments.append(SourceSegment(local_offset, local_offset + len(raw), raw_start, raw_end))
            local_offset += len(raw)
        pieces.extend([b"}", suffix])
        snippet = b"".join(pieces)
        header_segment = SourceSegment(len(prefix), len(prefix) + len(header), node_start, body_start)
        result.append(
            RegionSpec(
                kind="function_chunk",
                source_start=int(current[0].start_byte),
                source_end=int(current[-1].end_byte),
                snippet=snippet,
                segments=(header_segment, *segments),
                full_source_spans=tuple(
                    (int(statement.start_byte), int(statement.end_byte)) for statement in current
                ),
            )
        )
        current = []
        current_bytes = 0

    nested_regions: list[RegionSpec] = []
    for statement in statements:
        size = _node_size(statement) + (1 if current else 0)
        if size > budget:
            flush()
            # A single over-sized statement is intentionally not fabricated
            # into a smaller CPG region here.  Recover independently bounded
            # nested functions from it instead; the enclosing statement's
            # cross-function dataflow remains unknown and is recorded by the
            # caller rather than invented.
            for nested in _maximal_functions(statement):
                if _node_size(nested) <= limit:
                    nested_regions.append(
                        _wrapped_region(source, nested)
                        if nested.type in {"function_expression", "arrow_function", "method_definition"}
                        else _exact_region(source, int(nested.start_byte), int(nested.end_byte), "nested_function")
                    )
                else:
                    nested_regions.extend(_function_chunks(source, nested, limit))
            continue
        if current and current_bytes + size > budget:
            flush()
        current.append(statement)
        current_bytes += size
    flush()
    return [*result, *nested_regions]


def _maximal_functions(node: tree_sitter.Node) -> list[tree_sitter.Node]:
    result: list[tree_sitter.Node] = []
    stack: list[tree_sitter.Node] = list(reversed(_named_children(node)))
    while stack:
        current = stack.pop()
        if current.type in FUNCTION_TYPES:
            result.append(current)
            # An outer function region already contains nested callback
            # syntax; do not duplicate all nested bodies.
            continue
        stack.extend(reversed(_named_children(current)))
    return sorted(result, key=lambda item: (int(item.start_byte), int(item.end_byte)))


def _group_small_children(source: bytes, children: Sequence[tree_sitter.Node], limit: int) -> list[RegionSpec]:
    """Group adjacent complete syntax children into valid program snippets."""

    result: list[RegionSpec] = []
    current: list[tree_sitter.Node] = []
    current_start = current_end = 0
    for child in children:
        size = _node_size(child)
        if size <= 0 or child.type in IGNORED_SYNTAX_TYPES:
            continue
        if size > limit:
            if current:
                result.append(_exact_region(source, current_start, current_end, "syntax_group"))
                current = []
            continue
        if not current:
            current = [child]
            current_start, current_end = int(child.start_byte), int(child.end_byte)
            continue
        proposed_end = int(child.end_byte)
        if proposed_end - current_start <= limit:
            current.append(child)
            current_end = proposed_end
        else:
            result.append(_exact_region(source, current_start, current_end, "syntax_group"))
            current = [child]
            current_start, current_end = int(child.start_byte), int(child.end_byte)
    if current:
        result.append(_exact_region(source, current_start, current_end, "syntax_group"))
    return result


def _regions_for_large_node(source: bytes, node: tree_sitter.Node, limit: int) -> list[RegionSpec]:
    functions = _maximal_functions(node)
    result: list[RegionSpec] = []
    if functions:
        for function in functions:
            if _node_size(function) <= limit:
                result.append(
                    _wrapped_region(source, function)
                    if function.type in {"function_expression", "arrow_function", "method_definition"}
                    else _exact_region(source, int(function.start_byte), int(function.end_byte), "function")
                )
            else:
                result.extend(_function_chunks(source, function, limit))
        # Include non-function direct children where they are independently
        # parseable.  Overlapping wrapper/function regions are excluded.
        function_spans = [(int(item.start_byte), int(item.end_byte)) for item in functions]
        outside = [
            child
            for child in _named_children(node)
            if not any(
                int(child.start_byte) >= start and int(child.end_byte) <= end
                for start, end in function_spans
            )
        ]
        result.extend(_group_small_children(source, outside, limit))
        return result
    children = _named_children(node)
    if children:
        result.extend(_group_small_children(source, children, limit))
        for child in children:
            if _node_size(child) > limit:
                result.extend(_regions_for_large_node(source, child, limit))
    return result


def _region_specs(source: bytes, root: tree_sitter.Node, limit: int) -> tuple[list[RegionSpec], dict[str, int]]:
    """Create bounded regions and explicit source coverage counters."""

    top = _named_children(root)
    specs: list[RegionSpec] = []
    oversized = 0
    oversized_unresolved = 0
    for child in top:
        # Comments are named Tree-sitter nodes but never contribute executable
        # CPG evidence.  A generated banner can itself be larger than the
        # region limit; treating it as an unresolved code node would create a
        # false capacity failure.
        if child.type in IGNORED_SYNTAX_TYPES:
            continue
        if _node_size(child) <= limit:
            # A top-level sequence is a valid JavaScript program.  Grouping
            # is done after this loop so thousands of declarations do not
            # become thousands of builder processes.
            specs.append(_exact_region(source, int(child.start_byte), int(child.end_byte), "top_level"))
        else:
            oversized += 1
            expanded = _regions_for_large_node(source, child, limit)
            if not expanded:
                oversized_unresolved += 1
            specs.extend(expanded)
    # Merge adjacent exact top-level regions.  Wrapper/chunk regions stay
    # independent because their generated scaffolds need distinct mappings.
    merged: list[RegionSpec] = []
    pending: list[RegionSpec] = []
    for spec in sorted(specs, key=lambda item: (item.source_start, item.source_end, item.kind)):
        if spec.kind == "top_level":
            if pending and pending[-1].kind == "top_level" and spec.source_end - pending[0].source_start <= limit:
                pending.append(spec)
            else:
                if pending:
                    merged.append(_exact_region(source, pending[0].source_start, pending[-1].source_end, "top_level_group"))
                pending = [spec]
        else:
            if pending:
                merged.append(_exact_region(source, pending[0].source_start, pending[-1].source_end, "top_level_group"))
                pending = []
            merged.append(spec)
    if pending:
        merged.append(_exact_region(source, pending[0].source_start, pending[-1].source_end, "top_level_group"))
    # Exact duplicate source spans can arise when an oversized wrapper has a
    # direct function child.  Keep the richer function/chunk representation.
    unique: list[RegionSpec] = []
    seen: set[tuple[str, int, int, bytes]] = set()
    for spec in merged:
        key = (spec.kind, int(spec.source_start), int(spec.source_end), spec.snippet[:32])
        if key in seen:
            continue
        seen.add(key)
        unique.append(spec)
    # A bundle may contain hundreds of independently parseable function
    # regions.  They are complete programs when concatenated, so batch them
    # into a bounded builder input.  This keeps the number of expensive
    # Python builder initialisations small without rejoining source spans or
    # inventing relations between the functions.
    batched: list[RegionSpec] = []
    current: list[RegionSpec] = []
    current_size = 0

    def flush_batch() -> None:
        nonlocal current, current_size
        if not current:
            return
        pieces: list[bytes] = []
        segments: list[SourceSegment] = []
        spans: list[tuple[int, int]] = []
        local_offset = 0
        for index, item in enumerate(current):
            if index:
                pieces.append(b"\n")
                local_offset += 1
            pieces.append(item.snippet)
            segments.extend(
                SourceSegment(
                    local_start=int(segment.local_start) + local_offset,
                    local_end=int(segment.local_end) + local_offset,
                    source_start=int(segment.source_start),
                    source_end=int(segment.source_end),
                )
                for segment in item.segments
            )
            spans.extend(item.full_source_spans or ((item.source_start, item.source_end),))
            local_offset += len(item.snippet)
        batched.append(
            RegionSpec(
                kind="region_batch",
                source_start=min(start for start, _ in spans),
                source_end=max(end for _, end in spans),
                snippet=b"".join(pieces),
                segments=tuple(segments),
                full_source_spans=tuple(spans),
            )
        )
        current = []
        current_size = 0

    for item in unique:
        extra = len(item.snippet) + (1 if current else 0)
        if current and current_size + extra > limit:
            flush_batch()
        current.append(item)
        current_size += extra
    flush_batch()
    return batched, {
        "regions_discovered": len(batched),
        "region_units_before_batching": len(unique),
        "oversized_syntax_nodes": oversized,
        "oversized_unresolved_nodes": oversized_unresolved,
    }


def _map_offset(segments: Sequence[SourceSegment], local_offset: int) -> int:
    value = max(0, int(local_offset))
    for segment in segments:
        if segment.local_start <= value <= segment.local_end:
            delta = min(value - segment.local_start, segment.source_end - segment.source_start)
            return max(segment.source_start, min(segment.source_end, segment.source_start + delta))
    if not segments:
        return value
    nearest = min(
        segments,
        key=lambda segment: min(abs(value - segment.local_start), abs(value - segment.local_end)),
    )
    return nearest.source_start if value < nearest.local_start else nearest.source_end


def _map_graph_coordinates(graph: CPGGraph, spec: RegionSpec, starts: Sequence[int]) -> None:
    for node in graph.nodes.values():
        start = _map_offset(spec.segments, int(node.start_byte))
        end = _map_offset(spec.segments, int(node.end_byte))
        if end < start:
            end = start
        node.start_byte = start
        node.end_byte = end
        node.line_num = _line_at(starts, start)
        node.end_line = _line_at(starts, end)
    graph.file_path = str(graph.file_path or "")
    # Avoid retaining a region's raw source in the merged sidecar.
    graph.raw_source_code = ""


def _append_edge(
    graph: CPGGraph,
    source_id: int,
    target_id: int,
    relation: str,
    variable: str | None = None,
    edge_keys: set[tuple[int, int, str, str | None]] | None = None,
) -> None:
    if source_id not in graph.nodes or target_id not in graph.nodes:
        return
    key = (int(source_id), int(target_id), str(relation), variable)
    if edge_keys is None:
        if any(
            int(edge.source_id) == key[0]
            and int(edge.target_id) == key[1]
            and str(edge.edge_type) == key[2]
            and edge.variable == key[3]
            for edge in graph.edges
        ):
            return
    elif key in edge_keys:
        return
    if edge_keys is not None:
        edge_keys.add(key)
    graph.edges.append(CPGEdge(source_id, target_id, relation, variable))
    source = graph.nodes[source_id]
    target = graph.nodes[target_id]
    if relation == "CFG":
        if target_id not in source.cfg_next:
            source.cfg_next.append(target_id)
        if source_id not in target.cfg_prev:
            target.cfg_prev.append(source_id)
    elif relation == "DFG":
        if source_id not in target.dfg_sources:
            target.dfg_sources.append(source_id)
    elif relation == "CALL" and target_id not in source.call_edge_targets:
        source.call_edge_targets.append(target_id)


def _merge_graphs(graphs: Sequence[CPGGraph], relative_path: str) -> CPGGraph:
    merged = CPGGraph(file_path=relative_path, raw_source_code="", language="javascript")
    for graph in graphs:
        merged.nodes.update(graph.nodes)
        merged.edges.extend(graph.edges)
        merged.source_nodes.extend(graph.source_nodes)
        merged.sink_nodes.extend(graph.sink_nodes)
        merged.guard_nodes.extend(graph.guard_nodes)
        merged.lock_nodes.extend(graph.lock_nodes)
        merged.function_nodes.update(graph.function_nodes)
        merged.class_nodes.update(graph.class_nodes)
        if merged.entry_node_id is None:
            merged.entry_node_id = graph.entry_node_id
    # De-duplicate local edges before adding cross-region evidence.
    unique_edges: list[CPGEdge] = []
    seen_edges: set[tuple[int, int, str, str | None]] = set()
    for edge in merged.edges:
        key = (int(edge.source_id), int(edge.target_id), str(edge.edge_type), edge.variable)
        if key not in seen_edges:
            seen_edges.add(key)
            unique_edges.append(edge)
    merged.edges = unique_edges
    # Cross-region relation reconstruction can touch thousands of nodes.  A
    # set-backed key index keeps deduplication linear in the number of edges;
    # the compatibility path in _append_edge remains available to callers
    # outside this merge routine.
    edge_keys = set(seen_edges)

    ordered = sorted(merged.nodes.values(), key=lambda item: (int(item.start_byte), int(item.end_byte), int(item.node_id)))
    definitions: dict[tuple[str, str], list[int]] = defaultdict(list)
    for node in ordered:
        scope = str(node.scope_qualname or node.scope_id or "")
        for name in node.var_uses:
            candidates = definitions.get((scope, str(name)), [])
            if len(candidates) == 1:
                _append_edge(merged, candidates[0], int(node.node_id), "DFG", str(name), edge_keys)
        for name in node.var_defs:
            definitions[(scope, str(name))].append(int(node.node_id))

    # A region boundary is sequential only inside one lexical scope.  This
    # is intentionally conservative and never links two sibling functions.
    by_scope: dict[str, list[CPGNode]] = defaultdict(list)
    for node in ordered:
        by_scope[str(node.scope_qualname or node.scope_id or "")].append(node)
    for scope_nodes in by_scope.values():
        for previous, current in zip(scope_nodes, scope_nodes[1:]):
            if int(previous.end_byte) > int(current.start_byte):
                continue
            if previous.node_type == NodeType.FUNCTION_DEF or current.node_type == NodeType.FUNCTION_DEF:
                continue
            _append_edge(merged, int(previous.node_id), int(current.node_id), "CFG", None, edge_keys)

    function_by_name: dict[str, list[CPGNode]] = defaultdict(list)
    for node in ordered:
        if node.node_type == NodeType.FUNCTION_DEF:
            name = str(node.scope_qualname or "").rsplit(".", 1)[-1]
            if name:
                function_by_name[name].append(node)
    for caller in ordered:
        if not caller.calls or caller.node_type == NodeType.FUNCTION_DEF:
            continue
        for call_name in caller.calls:
            leaf = str(call_name).rsplit(".", 1)[-1]
            targets = function_by_name.get(leaf, [])
            if len(targets) != 1:
                continue
            target = targets[0]
            target_scope = str(target.scope_qualname or "")
            caller_scope = str(caller.scope_qualname or "")
            if "." in target_scope and not (
                caller_scope == target_scope.rsplit(".", 1)[0]
                or caller_scope.startswith(target_scope.rsplit(".", 1)[0] + ".")
            ):
                continue
            _append_edge(merged, int(caller.node_id), int(target.node_id), "CALL", leaf, edge_keys)
    merged.source_nodes = sorted(set(merged.source_nodes))
    merged.sink_nodes = sorted(set(merged.sink_nodes))
    merged.guard_nodes = sorted(set(merged.guard_nodes))
    merged.lock_nodes = sorted(set(merged.lock_nodes))
    return merged


def _build_region(source: bytes, relative_path: str, spec: RegionSpec, start_node_id: int, starts: Sequence[int]) -> RegionBuildResult:
    try:
        text = spec.snippet.decode("utf-8", errors="replace")
        graph = JavaScriptCPGBuilder(text, file_path=relative_path, start_node_id=int(start_node_id)).build()
        if graph.diagnostics:
            return RegionBuildResult(None, spec, ";".join(str(item) for item in graph.diagnostics[:4]))
        _map_graph_coordinates(graph, spec, starts)
        return RegionBuildResult(graph, spec)
    except Exception as exc:
        return RegionBuildResult(None, spec, repr(exc))


def project_file_candidate_metadata(
    path: Path,
    tree: Path,
    *,
    region_bytes: int = REGION_BYTES,
    max_source_bytes: int = MAX_SOURCE_BYTES,
) -> tuple[list[CandidateMeta], dict[str, int | str | bool]]:
    """Extract complete evaluator-side candidate metadata without event graphs.

    Candidate identity does not require the anonymous event vectors or the
    cross-region relation reconstruction performed by
    :func:`project_file_capacity`.  Reusing the same region splitter and CPG
    builder here keeps source mapping identical while releasing each region
    immediately after its candidates are copied.  This is the bounded path
    for identity audits on very large distributions.
    """

    if path.is_symlink() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("file is outside the JavaScript source allowlist")
    source = path.read_bytes()
    if len(source) > int(max_source_bytes):
        raise OverflowError("source_file_capacity_exceeded")
    relative = str(path.relative_to(tree)).replace("\\", "/")
    parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
    syntax = parser.parse(source)
    starts = _line_starts(source)
    specs, region_stats = _region_specs(source, syntax.root_node, max(1024, int(region_bytes)))
    syntax_parser_error, syntax_recoverable = _syntax_error_profile(syntax.root_node)
    syntax_has_error = bool(syntax_parser_error and not syntax_recoverable)
    candidates: list[CandidateMeta] = []
    failures = 0
    failure_bytes = 0
    nodes_seen = 0
    relations_seen = 0
    next_node_id = 0
    for spec in specs:
        built = _build_region(source, relative, spec, next_node_id, starts)
        if built.graph is None:
            failures += 1
            failure_bytes += max(0, int(spec.source_end) - int(spec.source_start))
            continue
        graph = built.graph
        ordered_nodes = sorted(
            graph.nodes.values(),
            key=lambda item: (int(item.start_byte), int(item.end_byte), int(item.node_id)),
        )
        nodes_seen += len(ordered_nodes)
        relations_seen += len(graph.edges)
        for event_index, node in enumerate(ordered_nodes):
            if not _is_relevant_candidate(node):
                continue
            candidates.append(
                CandidateMeta(
                    file=relative,
                    line=int(node.line_num),
                    end_line=int(node.end_line),
                    node_type=str(node.node_type.value),
                    scope_depth=_scope_depth(node),
                    event_index=int(event_index),
                    node_id=int(node.node_id),
                    start_byte=int(getattr(node, "start_byte", -1)),
                    end_byte=int(getattr(node, "end_byte", -1)),
                    ast_type=str(getattr(node, "ast_type", "")),
                    scope_qualname=str(getattr(node, "scope_qualname", "") or getattr(node, "scope_id", "")),
                )
            )
        next_node_id = max(next_node_id, max(graph.nodes, default=next_node_id - 1) + 1)
        del ordered_nodes
        del graph
        del built
    candidates.sort(key=lambda item: (int(item.start_byte), int(item.end_byte), int(item.node_id)))
    if syntax_has_error:
        status = "capacity_metadata_syntax_error"
    elif failures:
        status = "capacity_metadata_partially_parsed"
    else:
        status = "capacity_metadata_parsed"
    return candidates, {
        **region_stats,
        "status": status,
        "regions_built": len(specs) - failures,
        "region_failures": failures,
        "region_failure_bytes": failure_bytes,
        "source_bytes": len(source),
        "source_sha256": _sha256(source),
        "syntax_has_error": syntax_has_error,
        "syntax_parser_error": syntax_parser_error,
        "syntax_recoverable": syntax_recoverable,
        "nodes_seen": nodes_seen,
        "relations_seen": relations_seen,
        "candidate_count": len(candidates),
    }


def project_file_capacity(
    path: Path,
    tree: Path,
    *,
    region_bytes: int = REGION_BYTES,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    anchored: bool = True,
) -> tuple[list[FileProjection], dict[str, int | str | bool]]:
    """Project one file through bounded source-mapped CPG regions."""

    if path.is_symlink() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("file is outside the JavaScript source allowlist")
    source = path.read_bytes()
    if len(source) > int(max_source_bytes):
        raise OverflowError("source_file_capacity_exceeded")
    relative = str(path.relative_to(tree)).replace("\\", "/")
    parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
    syntax = parser.parse(source)
    starts = _line_starts(source)
    specs, region_stats = _region_specs(source, syntax.root_node, max(1024, int(region_bytes)))
    syntax_parser_error, syntax_recoverable = _syntax_error_profile(syntax.root_node)
    syntax_has_error = bool(syntax_parser_error and not syntax_recoverable)
    if not specs:
        # Empty files and comment/module shells are valid JavaScript inputs.
        # Preserve the baseline contract instead of turning a zero-node file
        # into an unexplained parser failure.
        empty = FileProjection(
            relative_path=relative,
            events=[],
            node_event_indices={},
            node_predecessors={},
            candidates=[],
            paths=[],
            node_count=0,
            relation_count=0,
        )
        return [empty], {
            **region_stats,
            "status": "capacity_syntax_error" if syntax_has_error else "capacity_parsed",
            "regions_built": 0,
            "region_failures": 0,
            "region_failure_bytes": 0,
            "unknown_region_boundaries": 0,
            "source_bytes": len(source),
            "source_sha256": _sha256(source),
            "syntax_has_error": syntax_has_error,
            "syntax_parser_error": syntax_parser_error,
            "syntax_recoverable": syntax_recoverable,
            "nodes_seen": 0,
            "relations_seen": 0,
        }
    builds: list[CPGGraph] = []
    failures = 0
    failure_bytes = 0
    next_node_id = 0
    for spec in specs:
        built = _build_region(source, relative, spec, next_node_id, starts)
        if built.graph is None:
            failures += 1
            failure_bytes += max(0, int(spec.source_end) - int(spec.source_start))
            continue
        builds.append(built.graph)
        next_node_id = max(next_node_id, max(built.graph.nodes, default=next_node_id - 1) + 1)
    if not builds:
        return [], {
            **region_stats,
            "status": "capacity_no_cpg_regions",
            "regions_built": 0,
            "region_failures": failures,
            "region_failure_bytes": failure_bytes,
            "unknown_region_boundaries": max(0, len(specs) - 1),
            "source_bytes": len(source),
            "source_sha256": _sha256(source),
            "syntax_has_error": syntax_has_error,
            "syntax_parser_error": syntax_parser_error,
            "syntax_recoverable": syntax_recoverable,
            "nodes_seen": 0,
            "relations_seen": 0,
        }
    merged = _merge_graphs(builds, relative)
    if not merged.nodes:
        return [], {
            **region_stats,
            "status": "capacity_empty_cpg",
            "regions_built": len(builds),
            "region_failures": failures,
            "region_failure_bytes": failure_bytes,
            "unknown_region_boundaries": max(0, len(specs) - 1),
            "source_bytes": len(source),
            "source_sha256": _sha256(source),
            "syntax_has_error": syntax_has_error,
            "syntax_parser_error": syntax_parser_error,
            "syntax_recoverable": syntax_recoverable,
            "nodes_seen": 0,
            "relations_seen": 0,
        }
    projection = _target_anchored_file(merged, len(source), relative) if anchored else _graph_events(merged, len(source), relative)
    if syntax_has_error:
        status = "capacity_syntax_error"
    elif failures:
        status = "capacity_partially_parsed"
    else:
        status = "capacity_parsed"
    return [projection], {
        **region_stats,
        "status": status,
        "regions_built": len(builds),
        "region_failures": failures,
        "region_failure_bytes": failure_bytes,
        "unknown_region_boundaries": max(0, len(specs) - 1),
        "source_bytes": len(source),
        "source_sha256": _sha256(source),
        "syntax_has_error": syntax_has_error,
        "syntax_parser_error": syntax_parser_error,
        "syntax_recoverable": syntax_recoverable,
        "node_count": int(merged.nodes.__len__()),
        "nodes_seen": int(len(merged.nodes)),
        "relations_seen": int(len(merged.edges)),
        "candidate_count": len(projection.candidates),
        "event_count": projection.event_count,
        "relation_count": projection.relation_count,
    }


def project_tree_capacity(
    tree: Path,
    *,
    max_files: int = MAX_FILES,
    region_bytes: int = REGION_BYTES,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    anchored: bool = True,
) -> TreeProjection:
    """Project all allowlisted files without a silent large-file skip."""

    selected, files_truncated = _safe_files(tree, max_files)
    stats: dict[str, int] = {
        "files_discovered": len(selected) + files_truncated,
        "files_considered": 0,
        "files_parsed": 0,
        "files_chunked": 0,
        "files_structural_partial": 0,
        "files_skipped_big": 0,
        "files_truncated": int(files_truncated),
        "files_read_error": 0,
        "cpg_errors": 0,
        "regions_discovered": 0,
        "regions_built": 0,
        "region_failures": 0,
        "region_failure_bytes": 0,
        "unknown_region_boundaries": 0,
        "oversized_syntax_nodes": 0,
        "oversized_unresolved_nodes": 0,
        "syntax_error_files": 0,
        "syntax_recoverable_files": 0,
        "nodes_seen": 0,
        "relations_seen": 0,
        "event_count": 0,
        "candidate_count": 0,
        "source_bytes": 0,
    }
    projections: list[FileProjection] = []
    for path in selected:
        stats["files_considered"] += 1
        try:
            rows, detail = project_file_capacity(
                path,
                tree,
                region_bytes=region_bytes,
                max_source_bytes=max_source_bytes,
                anchored=anchored,
            )
        except OverflowError:
            stats["files_skipped_big"] += 1
            continue
        except (OSError, UnicodeError):
            stats["files_read_error"] += 1
            continue
        except Exception:
            stats["cpg_errors"] += 1
            continue
        for key in (
            "regions_discovered",
            "regions_built",
            "region_failures",
            "region_failure_bytes",
            "unknown_region_boundaries",
            "oversized_syntax_nodes",
            "oversized_unresolved_nodes",
            "nodes_seen",
            "relations_seen",
            "event_count",
            "candidate_count",
            "source_bytes",
        ):
            value = detail.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                stats[key] += int(value)
        detail_status = str(detail.get("status", ""))
        stats["files_parsed"] += 1 if detail_status in {"capacity_parsed", "capacity_partially_parsed", "capacity_syntax_error"} else 0
        stats["files_chunked"] += 1 if detail.get("regions_discovered", 0) > 1 else 0
        stats["syntax_error_files"] += 1 if bool(detail.get("syntax_has_error")) else 0
        stats["syntax_recoverable_files"] += 1 if bool(detail.get("syntax_recoverable")) else 0
        stats["files_structural_partial"] += 1 if detail_status != "capacity_parsed" else 0
        projections.extend(rows)
    if not projections:
        status = "no_source_files" if not selected else "capacity_blocked"
    elif (
        stats["files_parsed"] < stats["files_considered"]
        or stats["region_failures"]
        or stats["syntax_error_files"]
        or stats["oversized_unresolved_nodes"]
    ):
        status = "capacity_partially_parsed"
    else:
        status = "capacity_parsed"
    return TreeProjection(files=projections, stats={**stats, "anchored": int(bool(anchored))}, status=status)


def capacity_summary(projection: TreeProjection) -> dict[str, Any]:
    stats = {str(key): int(value) if isinstance(value, (int, float)) else value for key, value in projection.stats.items()}
    candidate_digest = hashlib.sha256()
    event_digest = hashlib.sha256()
    for file_projection in projection.files:
        _update_projection_digests(file_projection, candidate_digest, event_digest)
    return _capacity_summary_document(projection.status, stats, candidate_digest, event_digest)


def _update_projection_digests(
    file_projection: FileProjection,
    candidate_digest: Any,
    event_digest: Any,
) -> None:
    candidate_digest.update(
        repr(
            [
                (item.line, item.end_line, item.node_type, item.scope_depth, item.event_index)
                for item in file_projection.candidates
            ]
        ).encode("utf-8")
    )
    for event in file_projection.events:
        event_digest.update(repr([round(float(value), 7) for value in event]).encode("ascii"))


def _capacity_model_contract() -> dict[str, Any]:
    return {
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
        "version_or_cve": False,
        "labels": False,
        "changed_lines": False,
        "evaluator_answer": False,
        "event_dim": int(EVENT_DIM),
        "window_events": 512,
        "max_path_events": int(MAX_PATH_EVENTS),
    }


def _capacity_summary_document(
    status: str,
    stats: Mapping[str, Any],
    candidate_digest: Any,
    event_digest: Any,
) -> dict[str, Any]:
    return {
        "status": str(status),
        "stats": stats,
        "candidate_event_sha256": candidate_digest.hexdigest(),
        "anonymous_event_sha256": event_digest.hexdigest(),
        "model_view_contract": _capacity_model_contract(),
    }


def project_tree_capacity_summary(
    tree: Path,
    *,
    max_files: int = MAX_FILES,
    region_bytes: int = REGION_BYTES,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    anchored: bool = True,
    firewall_limit: int = 2,
) -> dict[str, Any]:
    """Stream a capacity summary without retaining every file projection.

    A package can contain thousands of JavaScript files.  Keeping all event
    arrays until the end makes the preflight's RAM proportional to the whole
    package, which is unnecessary for a capacity gate.  This routine folds
    bounded counters and digests one file at a time; oracle evaluation still
    uses ``project_tree_capacity`` because it needs the selected target file.
    """

    selected, files_truncated = _safe_files(tree, max_files)
    stats: dict[str, int] = {
        "files_discovered": len(selected) + files_truncated,
        "files_considered": 0,
        "files_parsed": 0,
        "files_chunked": 0,
        "files_structural_partial": 0,
        "files_skipped_big": 0,
        "files_truncated": int(files_truncated),
        "files_read_error": 0,
        "cpg_errors": 0,
        "regions_discovered": 0,
        "regions_built": 0,
        "region_failures": 0,
        "region_failure_bytes": 0,
        "unknown_region_boundaries": 0,
        "oversized_syntax_nodes": 0,
        "oversized_unresolved_nodes": 0,
        "syntax_error_files": 0,
        "syntax_recoverable_files": 0,
        "nodes_seen": 0,
        "relations_seen": 0,
        "event_count": 0,
        "candidate_count": 0,
        "source_bytes": 0,
    }
    candidate_digest = hashlib.sha256()
    event_digest = hashlib.sha256()
    successful_files = 0
    firewall_checked = 0
    firewall_passed = True
    firewall_reason = ""
    for path in selected:
        stats["files_considered"] += 1
        try:
            rows, detail = project_file_capacity(
                path,
                tree,
                region_bytes=region_bytes,
                max_source_bytes=max_source_bytes,
                anchored=anchored,
            )
        except OverflowError:
            stats["files_skipped_big"] += 1
            continue
        except (OSError, UnicodeError):
            stats["files_read_error"] += 1
            continue
        except Exception:
            stats["cpg_errors"] += 1
            continue
        detail_status = str(detail.get("status", ""))
        if detail_status in {"capacity_parsed", "capacity_partially_parsed", "capacity_syntax_error"}:
            stats["files_parsed"] += 1
            successful_files += 1
        stats["files_chunked"] += int(detail.get("regions_discovered", 0) or 0) > 1
        stats["syntax_error_files"] += int(bool(detail.get("syntax_has_error")))
        stats["syntax_recoverable_files"] += int(bool(detail.get("syntax_recoverable")))
        stats["files_structural_partial"] += int(detail_status != "capacity_parsed")
        for key in (
            "regions_discovered",
            "regions_built",
            "region_failures",
            "region_failure_bytes",
            "unknown_region_boundaries",
            "oversized_syntax_nodes",
            "oversized_unresolved_nodes",
            "nodes_seen",
            "relations_seen",
            "event_count",
            "candidate_count",
            "source_bytes",
        ):
            value = detail.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                stats[key] += int(value)
        for item in rows:
            _update_projection_digests(item, candidate_digest, event_digest)
            if firewall_checked < int(firewall_limit):
                try:
                    for _, window in iter_candidate_windows(item):
                        model_view(window)
                        firewall_checked += 1
                        break
                except Exception as exc:
                    firewall_passed = False
                    firewall_reason = type(exc).__name__
                    firewall_checked += 1
        del rows
    if successful_files == 0:
        status = "no_source_files" if not selected else "capacity_blocked"
    elif (
        stats["files_parsed"] < stats["files_considered"]
        or stats["region_failures"]
        or stats["syntax_error_files"]
        or stats["oversized_unresolved_nodes"]
    ):
        status = "capacity_partially_parsed"
    else:
        status = "capacity_parsed"
    return {
        **_capacity_summary_document(status, stats, candidate_digest, event_digest),
        "model_view_firewall": {
            "checked": firewall_checked,
            "passed": firewall_passed,
            **({"reason": firewall_reason} if firewall_reason else {}),
        },
    }


def _capacity_file_summary_task(args: tuple[str, str, int, int, bool, int]) -> dict[str, Any]:
    """Build and fold one file in a killable pool worker.

    The task returns no graph or event array.  Keeping the worker boundary at
    one file prevents a multi-thousand-file package from accumulating CPG
    objects in one process while still allowing independent files to use
    multiple CPU cores.
    """

    path_name, tree_name, region_bytes, max_source_bytes, anchored, firewall_limit = args
    path = Path(path_name)
    tree = Path(tree_name)
    try:
        rows, detail = project_file_capacity(
            path,
            tree,
            region_bytes=int(region_bytes),
            max_source_bytes=int(max_source_bytes),
            anchored=bool(anchored),
        )
    except OverflowError as exc:
        return {"ok": False, "kind": "overflow", "reason": str(exc)}
    except (OSError, UnicodeError) as exc:
        return {"ok": False, "kind": "read_error", "reason": type(exc).__name__}
    except BaseException as exc:
        return {"ok": False, "kind": "cpg_error", "reason": type(exc).__name__}
    candidate_digest = hashlib.sha256()
    event_digest = hashlib.sha256()
    checked = 0
    firewall_passed = True
    firewall_reason = ""
    for item in rows:
        _update_projection_digests(item, candidate_digest, event_digest)
        if checked < int(firewall_limit):
            try:
                for _, window in iter_candidate_windows(item):
                    model_view(window)
                    checked += 1
                    break
            except Exception as exc:
                firewall_passed = False
                firewall_reason = type(exc).__name__
                checked += 1
    return {
        "ok": True,
        "detail": detail,
        "candidate_event_sha256": candidate_digest.hexdigest(),
        "anonymous_event_sha256": event_digest.hexdigest(),
        "firewall": {
            "checked": checked,
            "passed": firewall_passed,
            **({"reason": firewall_reason} if firewall_reason else {}),
        },
    }


def project_tree_capacity_summary_parallel(
    tree: Path,
    *,
    max_files: int = MAX_FILES,
    region_bytes: int = REGION_BYTES,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    anchored: bool = True,
    firewall_limit: int = 2,
    workers: int = 2,
) -> dict[str, Any]:
    """Parallel, bounded-memory variant of ``project_tree_capacity_summary``.

    Files are submitted in sorted order and consumed in that same order, so
    the folded digests are replay-stable.  Each child handles one file only;
    the caller's tree worker remains the outer timeout boundary.
    """

    selected, files_truncated = _safe_files(tree, max_files)
    stats: dict[str, int] = {
        "files_discovered": len(selected) + files_truncated,
        "files_considered": 0,
        "files_parsed": 0,
        "files_chunked": 0,
        "files_structural_partial": 0,
        "files_skipped_big": 0,
        "files_truncated": int(files_truncated),
        "files_read_error": 0,
        "cpg_errors": 0,
        "regions_discovered": 0,
        "regions_built": 0,
        "region_failures": 0,
        "region_failure_bytes": 0,
        "unknown_region_boundaries": 0,
        "oversized_syntax_nodes": 0,
        "oversized_unresolved_nodes": 0,
        "syntax_error_files": 0,
        "syntax_recoverable_files": 0,
        "nodes_seen": 0,
        "relations_seen": 0,
        "event_count": 0,
        "candidate_count": 0,
        "source_bytes": 0,
    }
    candidate_digest = hashlib.sha256()
    event_digest = hashlib.sha256()
    firewall_checked = 0
    firewall_passed = True
    firewall_reason = ""
    worker_count = max(1, min(int(workers), max(1, len(selected))))
    tasks = [
        (
            str(path),
            str(tree),
            int(region_bytes),
            int(max_source_bytes),
            bool(anchored),
            int(firewall_limit),
        )
        for path in selected
    ]
    context = mp.get_context("spawn")
    with context.Pool(processes=worker_count) as pool:
        results = pool.imap(_capacity_file_summary_task, tasks, chunksize=1)
        for result in results:
            stats["files_considered"] += 1
            if not result.get("ok"):
                kind = str(result.get("kind", "cpg_error"))
                if kind == "overflow":
                    stats["files_skipped_big"] += 1
                elif kind == "read_error":
                    stats["files_read_error"] += 1
                else:
                    stats["cpg_errors"] += 1
                continue
            detail = result.get("detail") or {}
            detail_status = str(detail.get("status", ""))
            if detail_status in {"capacity_parsed", "capacity_partially_parsed", "capacity_syntax_error"}:
                stats["files_parsed"] += 1
            stats["files_chunked"] += int(int(detail.get("regions_discovered", 0) or 0) > 1)
            stats["syntax_error_files"] += int(bool(detail.get("syntax_has_error")))
            stats["syntax_recoverable_files"] += int(bool(detail.get("syntax_recoverable")))
            stats["files_structural_partial"] += int(detail_status != "capacity_parsed")
            for key in (
                "regions_discovered",
                "regions_built",
                "region_failures",
                "region_failure_bytes",
                "unknown_region_boundaries",
                "oversized_syntax_nodes",
                "oversized_unresolved_nodes",
                "nodes_seen",
                "relations_seen",
                "event_count",
                "candidate_count",
                "source_bytes",
            ):
                value = detail.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    stats[key] += int(value)
            candidate_digest.update(str(result.get("candidate_event_sha256", "")).encode("ascii"))
            event_digest.update(str(result.get("anonymous_event_sha256", "")).encode("ascii"))
            firewall = result.get("firewall") or {}
            if firewall_checked < int(firewall_limit) and int(firewall.get("checked", 0) or 0) > 0:
                firewall_checked += int(firewall.get("checked", 0) or 0)
                if firewall.get("passed") is not True:
                    firewall_passed = False
                    firewall_reason = str(firewall.get("reason", "firewall_failed"))
    if not selected:
        status = "no_source_files"
    elif stats["files_parsed"] < stats["files_considered"]:
        status = "capacity_partially_parsed"
    elif (
        stats["region_failures"]
        or stats["syntax_error_files"]
        or stats["oversized_unresolved_nodes"]
    ):
        status = "capacity_partially_parsed"
    else:
        status = "capacity_parsed"
    return {
        **_capacity_summary_document(status, stats, candidate_digest, event_digest),
        "model_view_firewall": {
            "checked": firewall_checked,
            "passed": firewall_passed,
            **({"reason": firewall_reason} if firewall_reason else {}),
        },
    }


__all__ = [
    "MAX_FILES",
    "MAX_SOURCE_BYTES",
    "REGION_BYTES",
    "capacity_summary",
    "project_tree_capacity_summary",
    "project_tree_capacity_summary_parallel",
    "iter_candidate_windows",
    "model_view",
    "project_file_capacity",
    "project_tree_capacity",
]
