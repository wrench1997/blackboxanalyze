"""Anonymous high-granularity facts derived from a JavaScript CPG.

The projection keeps graph structure useful for a later candidate readout,
while deliberately dropping source text, identifiers, paths and evaluator
labels.  It is a representation adapter, not a vulnerability verdict.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Iterable

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.real_cpg_capacity_projection import (
    FUNCTION_TYPES,
    _build_region,
    _exact_region,
    _line_starts,
    _merge_graphs,
    _region_specs,
)


HIGH_GRANULARITY_SCHEMA = (
    "node_type_id",
    "scope_local_id",
    "scope_depth",
    "scope_context_known",
    "ast_depth",
    "cfg_reachable",
    "cfg_pred_count",
    "cfg_succ_count",
    "cfg_backedge_count",
    "dominator_depth",
    "dominated_child_count",
    "dfg_source_count",
    "dfg_sink_count",
    "dfg_from_input",
    "dfg_to_sink",
    "call_target_count",
    "call_in_count",
    "param_in_count",
    "return_out_count",
    "control_dependency_count",
    "dominating_guard_count",
    "guard_effect_distance_bucket",
    "comparison_count",
    "resolved_call_count",
    "unresolved_call_count",
    "effect_kind_id",
    "dynamic_semantics",
    "terminates",
    "call_depth",
)

NODE_TYPE_ORDER = tuple(item.value for item in NodeType)
EFFECT_KINDS = (
    "",
    "assignment",
    "property_write",
    "computed_write",
    "state_mutation",
    "sink_operation",
    "call",
    "return",
    "guard",
    "source",
    "other",
)


@dataclass(frozen=True)
class ParsedGraph:
    graph: CPGGraph
    stats: dict[str, Any]
    complete_scopes: frozenset[str]


def _scope(node: CPGNode) -> str:
    return str(node.scope_qualname or node.scope_id or "<module>")


def _reachable(graph: CPGGraph) -> set[int]:
    roots = {int(node.node_id) for node in graph.nodes.values() if node.node_type == NodeType.FUNCTION_DEF}
    if graph.entry_node_id is not None and graph.entry_node_id in graph.nodes:
        roots.add(int(graph.entry_node_id))
    if not roots:
        roots = {int(node.node_id) for node in graph.nodes.values() if not node.cfg_prev}
    seen: set[int] = set()
    queue: deque[int] = deque(sorted(roots))
    while queue:
        current = queue.popleft()
        if current in seen or current not in graph.nodes:
            continue
        seen.add(current)
        queue.extend(int(value) for value in graph.nodes[current].cfg_next)
    return seen


def _closure(starts: Iterable[int], adjacency: dict[int, list[int]]) -> set[int]:
    seen: set[int] = set()
    queue: deque[int] = deque(int(value) for value in starts)
    while queue:
        current = queue.popleft()
        if current in seen:
            continue
        seen.add(current)
        queue.extend(int(value) for value in adjacency.get(current, ()))
    return seen


def parse_source_window_graph(
    source: bytes,
    relative_path: str,
    target_line_ranges: Iterable[tuple[int, int]],
    *,
    context_lines: int = 16,
    max_window_bytes: int = 512_000,
) -> ParsedGraph:
    """Build bounded graphs around candidate lines without parsing the whole file.

    This path is deliberately an approximate representation adapter.  It is
    useful for repairing missing candidate facts in very large distributions,
    but it never upgrades a line-only reference to an exact root witness.  A
    long single-line bundle cannot be safely localized without byte/column
    coordinates and is rejected by the capacity gate instead of being
    silently truncated.
    """

    starts = _line_starts(source)
    line_count = max(1, len(starts))
    requested = list(target_line_ranges)
    if not requested:
        raise ValueError("candidate_window_requires_target_lines")
    windows: list[tuple[int, int]] = []
    for start_line, end_line in requested:
        start_line = max(1, int(start_line) - int(context_lines))
        end_line = min(line_count, max(start_line, int(end_line) + int(context_lines)))
        start_byte = int(starts[min(len(starts) - 1, start_line - 1)])
        end_index = min(len(starts), end_line)
        end_byte = len(source) if end_index >= len(starts) else int(starts[end_index])
        if end_byte - start_byte > int(max_window_bytes):
            raise ValueError("candidate_window_capacity_exceeded")
        windows.append((start_byte, max(start_byte, end_byte)))
    windows.sort()
    merged_windows: list[tuple[int, int]] = []
    for start_byte, end_byte in windows:
        if merged_windows and start_byte <= merged_windows[-1][1]:
            previous_start, previous_end = merged_windows[-1]
            merged_windows[-1] = (previous_start, max(previous_end, end_byte))
        else:
            merged_windows.append((start_byte, end_byte))
    if len(source) <= int(max_window_bytes):
        merged_windows = [(0, len(source))]

    builds: list[CPGGraph] = []
    failures: list[str] = []
    next_node_id = 0
    for start_byte, end_byte in merged_windows:
        spec = _exact_region(source, start_byte, end_byte, "candidate_window")
        built = _build_region(source, relative_path, spec, next_node_id, starts)
        if built.graph is None:
            failures.append(str(built.error or "unknown_window_failure"))
            continue
        builds.append(built.graph)
        next_node_id = max(next_node_id, max(built.graph.nodes, default=next_node_id - 1) + 1)
    if not builds:
        raise ValueError("no_candidate_windows_built")
    graph = _merge_graphs(builds, relative_path)
    graph.raw_source_code = ""
    graph.compute_dominators()
    return ParsedGraph(
        graph=graph,
        stats={
            "source_bytes": len(source),
            "source_syntax_error": None,
            "regions_discovered": len(merged_windows),
            "regions_built": len(builds),
            "region_failures": len(failures),
            "regions_selected_for_target_lines": len(merged_windows),
            "window_mode": True,
            "window_context_lines": int(context_lines),
            "window_max_bytes": int(max_window_bytes),
            "diagnostics": failures[:4],
        },
        complete_scopes=frozenset(),
    )


def parse_source_graph(
    source: bytes,
    relative_path: str,
    *,
    region_bytes: int = 20_000,
    target_line_ranges: Iterable[tuple[int, int]] | None = None,
) -> ParsedGraph:
    """Build a source-mapped graph without retaining source text."""

    if target_line_ranges:
        return parse_source_window_graph(source, relative_path, target_line_ranges)

    import tree_sitter
    import tree_sitter_javascript

    parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
    syntax = parser.parse(source)
    starts = _line_starts(source)
    specs, region_stats = _region_specs(source, syntax.root_node, int(region_bytes))
    if len(source) <= int(region_bytes):
        specs = [_exact_region(source, 0, len(source), "whole_file")]
    if target_line_ranges and len(source) > int(region_bytes):
        target_byte_ranges: list[tuple[int, int]] = []
        for start_line, end_line in target_line_ranges:
            start_line = max(1, int(start_line))
            end_line = max(start_line, int(end_line))
            start_index = min(len(starts) - 1, start_line - 1)
            end_index = min(len(starts), end_line)
            start_byte = int(starts[start_index])
            end_byte = len(source) if end_index >= len(starts) else int(starts[end_index])
            target_byte_ranges.append((start_byte, max(start_byte, end_byte)))

        def overlaps_target(spec: Any) -> bool:
            spans = tuple(getattr(spec, "full_source_spans", ()) or ())
            if not spans:
                spans = ((int(spec.source_start), int(spec.source_end)),)
            return any(
                int(span_start) <= target_end and int(span_end) >= target_start
                for span_start, span_end in spans
                for target_start, target_end in target_byte_ranges
            )

        specs = [spec for spec in specs if overlaps_target(spec)]
        region_stats = dict(region_stats)
        region_stats["regions_selected_for_target_lines"] = len(specs)

    function_spans: set[tuple[int, int]] = set()
    stack = [syntax.root_node]
    while stack:
        node = stack.pop()
        if node.type in FUNCTION_TYPES:
            function_spans.add((int(node.start_byte), int(node.end_byte)))
        stack.extend(node.named_children)

    builds: list[CPGGraph] = []
    failures: list[str] = []
    next_node_id = 0
    complete_scopes: set[str] = set()
    for spec in specs:
        built = _build_region(source, relative_path, spec, next_node_id, starts)
        if built.graph is None:
            failures.append(str(built.error or "unknown_region_failure"))
            continue
        builds.append(built.graph)
        next_node_id = max(next_node_id, max(built.graph.nodes, default=next_node_id - 1) + 1)
        if spec.kind == "whole_file":
            complete_scopes.update(_scope(node) for node in built.graph.nodes.values())
        else:
            complete_scopes.update(
                _scope(node)
                for node in built.graph.nodes.values()
                if node.node_type == NodeType.FUNCTION_DEF
                and (int(node.start_byte), int(node.end_byte)) in function_spans
            )
    if not builds:
        raise ValueError("no_cpg_regions_built")
    graph = _merge_graphs(builds, relative_path)
    graph.raw_source_code = ""
    graph.compute_dominators()
    stats = {
        "source_bytes": len(source),
        "source_syntax_error": bool(syntax.root_node.has_error),
        "regions_discovered": len(specs),
        "regions_built": len(builds),
        "region_failures": len(failures),
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "diagnostics": failures[:4],
    }
    return ParsedGraph(graph=graph, stats=stats, complete_scopes=frozenset(complete_scopes))


def _ast_depths(graph: CPGGraph) -> dict[int, int]:
    cache: dict[int, int] = {}

    def depth(node_id: int, active: set[int] | None = None) -> int:
        if node_id in cache:
            return cache[node_id]
        active = set() if active is None else active
        if node_id in active or node_id not in graph.nodes:
            return 0
        active.add(node_id)
        node = graph.nodes[node_id]
        parent = node.ast_parent_id if node.ast_parent_id in graph.nodes else node.parent_id
        value = 0 if parent is None else 1 + depth(int(parent), active)
        active.remove(node_id)
        cache[node_id] = value
        return value

    return {int(node_id): depth(int(node_id)) for node_id in graph.nodes}


def _dominator_depths(graph: CPGGraph) -> tuple[dict[int, int], dict[int, int]]:
    parent = dict(getattr(graph, "_dominator_idom", {}))
    depths: dict[int, int] = {}

    def depth(node_id: int, active: set[int] | None = None) -> int:
        if node_id in depths:
            return depths[node_id]
        active = set() if active is None else active
        if node_id in active:
            return 0
        active.add(node_id)
        value = 0 if parent.get(node_id) is None else 1 + depth(int(parent[node_id]), active)
        active.remove(node_id)
        depths[node_id] = value
        return value

    child_counts: CounterLike = CounterLike()
    for node_id, parent_id in parent.items():
        if parent_id is not None:
            child_counts[int(parent_id)] += 1
    for node_id in graph.nodes:
        depth(int(node_id))
    return depths, dict(child_counts)


class CounterLike(dict[int, int]):
    def __missing__(self, key: int) -> int:
        self[key] = 0
        return 0

    def __getitem__(self, key: int) -> int:
        if key not in self:
            self[key] = 0
        return dict.__getitem__(self, key)


def _call_depth_by_scope(graph: CPGGraph) -> dict[str, int]:
    functions = {int(node.node_id): node for node in graph.nodes.values() if node.node_type == NodeType.FUNCTION_DEF}
    incoming: dict[int, int] = defaultdict(int)
    successors: dict[int, list[int]] = defaultdict(list)
    for edge in graph.edges:
        if str(edge.edge_type) != "CALL" or int(edge.target_id) not in functions or int(edge.source_id) not in graph.nodes:
            continue
        caller = graph.nodes[int(edge.source_id)]
        caller_fn = next((candidate for candidate in functions.values() if _scope(candidate) == _scope(caller)), None)
        if caller_fn is None:
            continue
        successors[int(caller_fn.node_id)].append(int(edge.target_id))
        incoming[int(edge.target_id)] += 1
    roots = [node_id for node_id in functions if incoming[node_id] == 0]
    depths: dict[int, int] = {}
    queue: deque[tuple[int, int]] = deque((node_id, 0) for node_id in roots)
    while queue:
        node_id, value = queue.popleft()
        if node_id in depths and depths[node_id] <= value:
            continue
        depths[node_id] = value
        queue.extend((target, value + 1) for target in successors.get(node_id, ()))
    by_scope: dict[str, int] = {}
    for node_id, node in functions.items():
        by_scope[_scope(node)] = int(depths.get(node_id, 0))
    return by_scope


def _effect_kind(node: CPGNode) -> int:
    fact = node.semantic_fact or {}
    kind = str(fact.get("kind", ""))
    if not kind:
        if node.node_type == NodeType.CALL_EXPR:
            kind = "call"
        elif node.node_type == NodeType.RETURN_VAL:
            kind = "return"
        elif node.node_type == NodeType.GUARD_COND:
            kind = "guard"
        elif node.node_type in {NodeType.SOURCE_INPUT, NodeType.PARAMETER}:
            kind = "source"
        elif node.node_type == NodeType.SINK_OPERATION:
            kind = "sink_operation"
        elif node.node_type == NodeType.STATE_MUTATION:
            kind = "state_mutation"
        elif node.node_type == NodeType.ASSIGNMENT:
            kind = "assignment"
        else:
            kind = "other"
    try:
        return EFFECT_KINDS.index(kind)
    except ValueError:
        return EFFECT_KINDS.index("other")


def extract_node_facts(parsed: ParsedGraph) -> dict[int, dict[str, int | float | bool]]:
    """Return only anonymous, bounded node facts keyed by evaluator-side ID."""

    graph = parsed.graph
    nodes = graph.nodes
    reachable = _reachable(graph)
    ast_depth = _ast_depths(graph)
    dom_depth, dominated_child_count = _dominator_depths(graph)
    call_depth = _call_depth_by_scope(graph)
    scope_values = sorted({_scope(node) for node in nodes.values()})
    scope_ids = {value: index for index, value in enumerate(scope_values)}
    node_types = {value: index for index, value in enumerate(NODE_TYPE_ORDER)}

    incoming: dict[int, list[Any]] = defaultdict(list)
    outgoing: dict[int, list[Any]] = defaultdict(list)
    dfg_forward: dict[int, list[int]] = defaultdict(list)
    dfg_reverse: dict[int, list[int]] = defaultdict(list)
    cfg_backedges: dict[int, int] = defaultdict(int)
    call_in: dict[int, int] = defaultdict(int)
    for edge in graph.edges:
        source_id, target_id = int(edge.source_id), int(edge.target_id)
        if source_id not in nodes or target_id not in nodes:
            continue
        incoming[target_id].append(edge)
        outgoing[source_id].append(edge)
        if str(edge.edge_type) == "DFG":
            dfg_forward[source_id].append(target_id)
            dfg_reverse[target_id].append(source_id)
        elif str(edge.edge_type) == "CALL":
            call_in[target_id] += 1
        elif str(edge.edge_type) == "CFG" and int(nodes[target_id].start_byte) <= int(nodes[source_id].start_byte):
            cfg_backedges[source_id] += 1

    source_starts = list(graph.source_nodes) + [node.node_id for node in nodes.values() if node.node_type == NodeType.PARAMETER]
    sink_ends = list(graph.sink_nodes) + [node.node_id for node in nodes.values() if node.node_type == NodeType.SINK_OPERATION]
    dfg_from_input = _closure(source_starts, dfg_forward)
    dfg_to_sink = _closure(sink_ends, dfg_reverse)
    guards_by_scope: dict[str, list[CPGNode]] = defaultdict(list)
    for node in nodes.values():
        if node.node_type == NodeType.GUARD_COND:
            guards_by_scope[_scope(node)].append(node)

    facts: dict[int, dict[str, int | float | bool]] = {}
    for node in nodes.values():
        node_id = int(node.node_id)
        scope = _scope(node)
        fact = node.semantic_fact or {}
        controls = [int(item[0]) for item in node.control_dependencies if int(item[0]) in nodes]
        dominating_guards = [guard_id for guard_id in controls if graph.dominates(guard_id, node_id)]
        distances = [
            abs(int(node.line_num) - int(nodes[guard_id].line_num))
            for guard_id in dominating_guards
            if int(nodes[guard_id].line_num) > 0 and int(node.line_num) > 0
        ]
        distance = min(distances, default=-1)
        distance_bucket = 0 if distance < 0 else 1 if distance == 0 else 2 if distance <= 2 else 3 if distance <= 8 else 4
        edge_in = incoming.get(node_id, ())
        edge_out = outgoing.get(node_id, ())
        facts[node_id] = {
            "node_type_id": int(node_types.get(str(node.node_type.value), len(node_types))),
            "scope_local_id": int(scope_ids[scope]),
            "scope_depth": int(len([part for part in scope.split(".") if part and part != "<module>"])),
            "scope_context_known": bool(scope in parsed.complete_scopes),
            "ast_depth": int(ast_depth.get(node_id, 0)),
            "cfg_reachable": bool(node_id in reachable),
            "cfg_pred_count": int(len(node.cfg_prev)),
            "cfg_succ_count": int(len(node.cfg_next)),
            "cfg_backedge_count": int(cfg_backedges.get(node_id, 0)),
            "dominator_depth": int(dom_depth.get(node_id, 0)),
            "dominated_child_count": int(dominated_child_count.get(node_id, 0)),
            "dfg_source_count": int(len(node.dfg_sources)),
            "dfg_sink_count": int(sum(str(edge.edge_type) == "DFG" for edge in edge_out)),
            "dfg_from_input": bool(node_id in dfg_from_input),
            "dfg_to_sink": bool(node_id in dfg_to_sink),
            "call_target_count": int(len(node.call_edge_targets)),
            "call_in_count": int(call_in.get(node_id, 0)),
            "param_in_count": int(len(node.param_in_edges)),
            "return_out_count": int(len(node.return_out_edges)),
            "control_dependency_count": int(len(controls)),
            "dominating_guard_count": int(len(dominating_guards)),
            "guard_effect_distance_bucket": int(distance_bucket),
            "comparison_count": int(len(fact.get("comparison_facts") or fact.get("comparisons") or [])),
            "resolved_call_count": int(fact.get("resolved_call_count", 0) or 0),
            "unresolved_call_count": int(fact.get("unresolved_call_count", 0) or 0),
            "effect_kind_id": int(_effect_kind(node)),
            "dynamic_semantics": bool(
                fact.get("computed_lhs")
                or fact.get("dynamic_key")
                or fact.get("opaque_dynamic")
                or fact.get("dynamic_call")
            ),
            "terminates": bool(fact.get("terminates") or node.node_type in {NodeType.RETURN_VAL, NodeType.RAISE_STMT}),
            "call_depth": int(call_depth.get(scope, 0)),
        }
    return facts


def _aggregate_ambiguous_facts(
    candidate_facts: Iterable[dict[str, int | float | bool]],
) -> dict[str, int | float | bool]:
    """Pool facts for one span without selecting an arbitrary graph node.

    This is an explicitly lossy *representation adapter* for PG-576.  It is
    never used by the frozen PG-568/PG-569 builders.  Numeric relation counts
    use a conservative maximum, boolean reachability uses existential OR,
    scope identity is suppressed, and mixed effect kinds become ``0``.  The
    output must be labelled as aggregated/approximate, never as an exact root
    binding.
    """

    rows = list(candidate_facts)
    if not rows:
        raise ValueError("cannot aggregate an empty fact set")
    boolean_fields = {
        "scope_context_known",
        "cfg_reachable",
        "dfg_from_input",
        "dfg_to_sink",
        "dynamic_semantics",
        "terminates",
    }
    suppressed_fields = {"scope_local_id"}
    mixed_categorical_fields = {"effect_kind_id"}
    result: dict[str, int | float | bool] = {}
    for field in HIGH_GRANULARITY_SCHEMA:
        values = [row[field] for row in rows]
        if field in suppressed_fields:
            result[field] = 0
        elif field in boolean_fields:
            result[field] = any(bool(value) for value in values)
        elif field in mixed_categorical_fields:
            result[field] = values[0] if all(value == values[0] for value in values) else 0
        elif field == "guard_effect_distance_bucket":
            positive = [int(value) for value in values if int(value) > 0]
            result[field] = min(positive) if positive else 0
        else:
            result[field] = max(values)
    return result


def match_candidate_refs(
    parsed: ParsedGraph,
    facts: dict[int, dict[str, int | float | bool]],
    refs: Iterable[Iterable[Any]],
    *,
    aggregate_ambiguous: bool = False,
    allow_bounded_overlap: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Bind candidate refs to facts, optionally using PG-576 conservative pooling.

    The default remains fail-closed and preserves the PG-568/PG-569 contract:
    ambiguous or missing spans have no fabricated fact.  PG-576 may opt into
    explicitly tagged aggregate/overlap rows for a new sidecar lineage.
    """

    graph = parsed.graph
    by_key: dict[tuple[int, int, str], list[int]] = defaultdict(list)
    for node in graph.nodes.values():
        by_key[(int(node.line_num), int(node.end_line), str(node.node_type.value))].append(int(node.node_id))
    rows: list[dict[str, Any]] = []
    counts = {
        "exact": 0,
        "ambiguous": 0,
        "ambiguous_aggregated": 0,
        "overlap_approx": 0,
        "overlap_aggregated": 0,
        "missing": 0,
    }
    for index, ref in enumerate(refs):
        values = list(ref)
        if len(values) < 4:
            raise ValueError("candidate reference shape drift")
        key = (int(values[1]), int(values[2]), str(values[3]))
        matches = by_key.get(key, [])
        if len(matches) == 1:
            counts["exact"] += 1
            rows.append({"candidate_index": index, "binding_status": "exact", "fact": facts[matches[0]]})
        elif len(matches) > 1:
            if aggregate_ambiguous:
                counts["ambiguous_aggregated"] += 1
                rows.append(
                    {
                        "candidate_index": index,
                        "binding_status": "ambiguous_aggregated",
                        "fact": _aggregate_ambiguous_facts(facts[node_id] for node_id in matches),
                    }
                )
            else:
                counts["ambiguous"] += 1
                rows.append({"candidate_index": index, "binding_status": "ambiguous", "fact": None})
        else:
            overlap_matches: list[int] = []
            if allow_bounded_overlap:
                start, end, node_type = key
                for node in graph.nodes.values():
                    if str(node.node_type.value) != node_type:
                        continue
                    node_start, node_end = int(node.line_num), int(node.end_line)
                    if node_end < start - 1 or node_start > end + 1:
                        continue
                    overlap_matches.append(int(node.node_id))
            if overlap_matches and aggregate_ambiguous:
                counts["overlap_aggregated"] += 1
                rows.append(
                    {
                        "candidate_index": index,
                        "binding_status": "overlap_aggregated",
                        "fact": _aggregate_ambiguous_facts(facts[node_id] for node_id in overlap_matches),
                    }
                )
            elif len(overlap_matches) == 1:
                counts["overlap_approx"] += 1
                rows.append(
                    {
                        "candidate_index": index,
                        "binding_status": "overlap_approx",
                        "fact": facts[overlap_matches[0]],
                    }
                )
            else:
                counts["missing"] += 1
                rows.append({"candidate_index": index, "binding_status": "missing", "fact": None})
    return rows, counts


def schema_digest() -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps(HIGH_GRANULARITY_SCHEMA, separators=(",", ":")).encode("utf-8")).hexdigest()
