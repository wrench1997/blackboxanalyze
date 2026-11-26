"""PG-433 causal call-graph context and hard-negative line ranking.

PG-432 proved that generic candidate generation can retain the real boundary,
but its compact function units were disconnected from one another.  This
module adds a bounded, source-derived function graph to the existing semantic
line representation.  Edges are emitted only when a static call name resolves
to a unique function or when a parser-visible dispatch table supplies the
possible targets; unresolved dynamic behavior is represented as uncertainty,
never as an invented edge.

The learned model keeps exactly the existing two localization outputs
(``root_cause`` and ``call_site``).  Package names, versions, advisory IDs,
expected lines and evaluator answers remain outside the feature tensors.
This is a local research component, not a vulnerability oracle or a wire
generator.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from app.anchor_free_js_ranker import (
    AnchorFreePreparedCase,
    AnchorFreeUnit,
    _generic_boundary_lines,
    _resolve_module,
    _source_files,
    prepare_anchor_free_case,
)
from app.js_package_logic_lab import MODEL_APP_PATH, PackageCase
from app.semantic_js_line_ranker import (
    SEMANTIC_FEATURE_DIM,
    SEMANTIC_FEATURE_NAMES,
    FunctionSpan,
    SemanticLineEvidence,
    function_spans,
    top_semantic_ranked,
)


GRAPH_FEATURE_NAMES: Tuple[str, ...] = (
    "graph_function_reachable",
    "graph_function_is_entry",
    "graph_entry_distance",
    "graph_entry_path_count",
    "graph_reaches_boundary",
    "graph_boundary_distance",
    "graph_on_entry_effect_path",
    "graph_direct_boundary_callee",
    "graph_line_is_boundary",
    "graph_line_calls_boundary",
    "graph_dynamic_dispatch",
    "graph_has_verified_caller",
    "graph_callee_count",
    "graph_caller_count",
    "graph_static_dispatch_confidence",
    "graph_source_in_entry_tree",
)
GRAPH_FEATURE_DIM = len(GRAPH_FEATURE_NAMES)
CAUSAL_FEATURE_DIM = SEMANTIC_FEATURE_DIM + GRAPH_FEATURE_DIM

_CALL_RE = re.compile(r"(?<![A-Za-z0-9_$.])([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_DYNAMIC_CALL_RE = re.compile(
    r"\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\[\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\]\s*\("
)
_IMPORT_RE = re.compile(
    r"(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*require\(\s*['\"]([^'\"]+)['\"]\s*\)"
)
_OBJECT_ASSIGN_RE = re.compile(r"(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*\{")
_FUNCTION_ASSIGN_RE = re.compile(
    r"(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*"
    r"(?:function(?:\s+[A-Za-z_$][A-Za-z0-9_$]*)?\s*\(|"
    r"(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>)"
)
_OBJECT_METHOD_RE = re.compile(r"(?:^|[,{}\n])\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_KEYWORDS = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "function",
        "return",
        "typeof",
        "delete",
        "void",
        "new",
        "with",
        "super",
    }
)


@dataclass(frozen=True)
class FunctionGraphNode:
    """A source function and its parser-resolved local call relations."""

    node_id: int
    source_path: str
    name: str
    start_line: int
    end_line: int
    depth: int
    boundary_lines: Tuple[int, ...]
    direct_callees: Tuple[int, ...]
    dynamic_dispatch: bool
    entry: bool
    entry_distance: Optional[int]
    entry_path_count: int
    boundary_distance: Optional[int]
    verified_caller_count: int

    @property
    def reachable(self) -> bool:
        return self.entry_distance is not None

    @property
    def reaches_boundary(self) -> bool:
        return self.boundary_distance is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": int(self.node_id),
            "source_path": self.source_path,
            "name": self.name,
            "start_line": int(self.start_line),
            "end_line": int(self.end_line),
            "depth": int(self.depth),
            "boundary_lines": list(self.boundary_lines),
            "direct_callees": list(self.direct_callees),
            "dynamic_dispatch": bool(self.dynamic_dispatch),
            "entry": bool(self.entry),
            "entry_distance": self.entry_distance,
            "entry_path_count": int(self.entry_path_count),
            "boundary_distance": self.boundary_distance,
            "verified_caller_count": int(self.verified_caller_count),
        }


@dataclass(frozen=True)
class StaticPackageGraph:
    """Bounded static graph summary used to enrich line records."""

    nodes: Tuple[FunctionGraphNode, ...]
    edges: Tuple[Tuple[int, int], ...]
    entry_nodes: Tuple[int, ...]
    source_file_count: int
    dynamic_dispatch_edge_count: int
    unresolved_dynamic_dispatch_count: int
    callback_edge_count: int
    callback_edges: Tuple[Tuple[int, int], ...]
    unit_node_ids: Mapping[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "function_count": len(self.nodes),
            "verified_edge_count": len(self.edges),
            "entry_nodes": list(self.entry_nodes),
            "source_file_count": int(self.source_file_count),
            "dynamic_dispatch_edge_count": int(self.dynamic_dispatch_edge_count),
            "unresolved_dynamic_dispatch_count": int(self.unresolved_dynamic_dispatch_count),
            "callback_edge_count": int(self.callback_edge_count),
            "callback_edge_provenance": [list(edge) for edge in self.callback_edges],
            "unit_node_count": len(self.unit_node_ids),
            "edge_provenance": "unique static call, parser-visible dispatch table, or known-iterator callback",
            "nodes": [node.to_dict() for node in self.nodes],
        }


@dataclass(frozen=True)
class CausalPreparedCase:
    """PG-432 preparation plus graph-enriched, label-free features."""

    base: AnchorFreePreparedCase
    static_graph: StaticPackageGraph
    graph_features: Tensor
    features: Tensor

    @property
    def case(self) -> PackageCase:
        return self.base.case

    @property
    def model_files(self) -> Mapping[str, str]:
        return self.base.model_files

    @property
    def units(self) -> Tuple[AnchorFreeUnit, ...]:
        return self.base.units

    @property
    def execution(self) -> Any:
        return self.base.execution

    @property
    def records(self) -> Tuple[SemanticLineEvidence, ...]:
        return self.base.records

    @property
    def root_labels(self) -> Tensor:
        return self.base.root_labels

    @property
    def call_labels(self) -> Tensor:
        return self.base.call_labels

    @property
    def root_unit_path(self) -> Optional[str]:
        return self.base.root_unit_path

    @property
    def root_local_line(self) -> Optional[int]:
        return self.base.root_local_line


def _normalized(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def _relative_package_path(package_root: Path, path: Path) -> str:
    return _normalized(path.resolve().relative_to(package_root.resolve()))


def _balanced_object_text(source: str, opening_index: int) -> str:
    """Extract one object literal without executing or evaluating it."""

    depth = 0
    quote = ""
    escaped = False
    started = False
    for index in range(int(opening_index), len(source)):
        char = source[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {"'", '"', "`"}:
            quote = char
            continue
        if char == "{":
            depth += 1
            started = True
        elif char == "}" and started:
            depth -= 1
            if depth == 0:
                return source[opening_index : index + 1]
    return source[opening_index:]


def _dispatch_table_methods(source: str) -> Dict[str, Set[str]]:
    """Collect method names from literal dispatch tables, parser-only."""

    result: Dict[str, Set[str]] = {}
    for match in _OBJECT_ASSIGN_RE.finditer(source):
        table_name = match.group(1)
        opening = source.find("{", match.start(), match.end())
        if opening < 0:
            continue
        body = _balanced_object_text(source, opening)
        methods = {
            item.group(1)
            for item in _OBJECT_METHOD_RE.finditer(body)
            if item.group(1) not in _KEYWORDS
        }
        if methods:
            result[table_name] = methods
    return result


def _direct_call_names(
    source: str,
    span: FunctionSpan,
    nested_ranges: Sequence[Tuple[int, int]],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return direct names and computed-dispatch table names for one function."""

    lines = source.splitlines()
    direct: Set[str] = set()
    dynamic_tables: Set[str] = set()
    for line_num in range(max(1, span.start_line), min(len(lines), span.end_line) + 1):
        if any(start <= line_num <= end for start, end in nested_ranges):
            continue
        line = lines[line_num - 1]
        for match in _DYNAMIC_CALL_RE.finditer(line):
            dynamic_tables.add(match.group(1))
        for match in _CALL_RE.finditer(line):
            name = match.group(1)
            prefix = line[: match.start()]
            if name in _KEYWORDS or re.search(r"\bfunction\s*$", prefix):
                continue
            direct.add(name)
    return tuple(sorted(direct)), tuple(sorted(dynamic_tables))


_CALLBACK_METHODS = frozenset(
    {
        "forEach",
        "map",
        "reduce",
        "filter",
        "some",
        "every",
        "find",
        "findIndex",
        "sort",
        "replace",
        "then",
        "catch",
        "finally",
        "each",
        "walk",
        "iterate",
        "forIn",
        "forOwn",
    }
)


def _parser_visible_callback(source: str, span: FunctionSpan) -> bool:
    """Recognize callback syntax without treating every nested function as reachable.

    A nested declaration/helper is not automatically executed.  This check is
    intentionally limited to function expressions or arrows passed to a
    well-known iterator/promise method in a short source window.  Unresolved
    dynamic dispatch remains absent from the graph.
    """

    lines = source.splitlines()
    start = max(int(span.start_line) - 1, 0)
    window = "\n".join(lines[max(start - 2, 0) : min(start + 2, len(lines))])
    methods = "|".join(sorted(re.escape(name) for name in _CALLBACK_METHODS))
    function_pattern = rf"(?:\.|\b)(?:{methods})\s*\([^\n{{}}]*\bfunction\b"
    arrow_pattern = rf"(?:\.|\b)(?:{methods})\s*\([^\n{{}}]*=>"
    return bool(re.search(function_pattern, window) or re.search(arrow_pattern, window))


def _function_refs(source_files: Sequence[Tuple[Path, str]]) -> List[Tuple[Path, str, FunctionSpan]]:
    result: List[Tuple[Path, str, FunctionSpan]] = []
    for path, source in source_files:
        result.extend((path, source, span) for span in function_spans(source))
    return result


def _entry_candidates(
    case: PackageCase,
    refs: Sequence[Tuple[Path, str, FunctionSpan]],
    source_files: Sequence[Tuple[Path, str]],
) -> Tuple[int, ...]:
    """Resolve the observable API to an exported function without labels."""

    api_name = str(case.spec.api_name)
    direct = [index for index, (_path, _source, span) in enumerate(refs) if span.name == api_name]
    if direct:
        return tuple(sorted(set(direct)))

    package_root = case.runtime_source_root
    entry_path = (package_root / case.spec.entry_relative).resolve()
    by_path: Dict[Path, List[int]] = defaultdict(list)
    for index, (path, _source, _span) in enumerate(refs):
        by_path[path.resolve()].append(index)

    # CommonJS anonymous export, e.g. minimist's module.exports = function (...).
    for index, (path, source, span) in enumerate(refs):
        if path.resolve() != entry_path:
            continue
        export_lines = [
            line_no
            for line_no, line in enumerate(source.splitlines(), start=1)
            if "module.exports = function" in line
        ]
        if any(span.start_line <= line_no <= span.end_line for line_no in export_lines):
            return (index,)

    # Entry object re-export, e.g. qs/lib/index.js's { parse: parse }.
    imports: Dict[Path, Dict[str, Path]] = {}
    for path, source in source_files:
        local: Dict[str, Path] = {}
        for match in _IMPORT_RE.finditer(source):
            resolved = _resolve_module(package_root, path, match.group(2))
            if resolved is not None:
                local[match.group(1)] = resolved.resolve()
        imports[path.resolve()] = local
    entry_source = next((source for path, source in source_files if path.resolve() == entry_path), "")
    property_pattern = re.compile(rf"\b{re.escape(api_name)}\s*:\s*([A-Za-z_$][A-Za-z0-9_$]*)")
    property_match = property_pattern.search(entry_source)
    if property_match:
        variable = property_match.group(1)
        target_path = imports.get(entry_path, {}).get(variable)
        if target_path is not None:
            exported = [
                index
                for index, (path, source, span) in enumerate(refs)
                if path.resolve() == target_path
                and any(
                    span.start_line <= line_no <= span.end_line
                    for line_no, line in enumerate(source.splitlines(), start=1)
                    if "module.exports = function" in line
                )
            ]
            if exported:
                return (exported[0],)
        local_named = [
            index
            for index, (path, _source, span) in enumerate(refs)
            if path.resolve() == entry_path and span.name == variable
        ]
        if local_named:
            return (local_named[0],)

    # A named function exported from a non-entry file is still a valid static
    # API target when the package entry graph imported that file.
    named = [index for index, (_path, _source, span) in enumerate(refs) if span.name == api_name]
    return tuple(sorted(set(named)))


def build_static_package_graph(case: PackageCase, units: Sequence[AnchorFreeUnit]) -> StaticPackageGraph:
    """Build a conservative function graph from the package entry tree."""

    source_files = _source_files(case.runtime_source_root)
    refs = _function_refs(source_files)
    if not refs:
        raise ValueError(f"PG-433 found no functions in package entry tree: {case.case_id}")
    # Resolve each source path once.  The lodash fixture is a deliberately
    # large monolith; repeatedly calling Path.resolve() inside the per-function
    # nesting scan turns a bounded analysis into an avoidable quadratic I/O
    # hot path.  These indices are only an implementation optimization: they
    # do not add edges or change the provenance rule.
    ref_path_keys = tuple(path.resolve() for path, _source, _span in refs)
    refs_by_path: Dict[Path, List[int]] = defaultdict(list)
    for ref_index, path_key in enumerate(ref_path_keys):
        refs_by_path[path_key].append(ref_index)
    dispatch_tables: Dict[str, Set[str]] = {}
    for _path, source in source_files:
        for table, methods in _dispatch_table_methods(source).items():
            dispatch_tables.setdefault(table, set()).update(methods)

    name_index: Dict[str, List[int]] = defaultdict(list)
    path_name_index: Dict[Tuple[Path, str], List[int]] = defaultdict(list)
    alias_index: Dict[Tuple[Path, str], List[int]] = defaultdict(list)
    for index, (path, _source, span) in enumerate(refs):
        name_index[span.name].append(index)
        path_name_index[(ref_path_keys[index], span.name)].append(index)
    for path, source in source_files:
        path_key = path.resolve()
        for line_no, line in enumerate(source.splitlines(), start=1):
            match = _FUNCTION_ASSIGN_RE.search(line)
            if not match:
                continue
            variable = match.group(1)
            candidates = [
                index
                for index in refs_by_path.get(path_key, ())
                if refs[index][2].start_line == line_no
            ]
            if candidates:
                alias_index[(path_key, variable)].extend(candidates)

    edges: Dict[int, Set[int]] = defaultdict(set)
    dynamic_edges: Set[Tuple[int, int]] = set()
    dynamic_unresolved = 0
    callback_edges: Set[Tuple[int, int]] = set()
    node_boundary_lines: Dict[int, Tuple[int, ...]] = {}
    node_dynamic_dispatch: Dict[int, bool] = {}
    for index, (path, source, span) in enumerate(refs):
        path_key = ref_path_keys[index]
        nested_ranges = [
            (other.start_line, other.end_line)
            for other_index in refs_by_path.get(path_key, ())
            for other in (refs[other_index][2],)
            if other_index != index
            and other.start_line >= span.start_line
            and other.end_line <= span.end_line
            and (other.end_line - other.start_line) < (span.end_line - span.start_line)
        ]
        direct_names, dynamic_tables = _direct_call_names(source, span, nested_ranges)
        node_boundary_lines[index] = tuple(_generic_boundary_lines(span))
        node_dynamic_dispatch[index] = bool(dynamic_tables)
        for name in direct_names:
            aliases = alias_index.get((path.resolve(), name), [])
            same_file = path_name_index.get((path.resolve(), name), [])
            targets = aliases if len(aliases) == 1 else (same_file if len(same_file) == 1 else name_index.get(name, []))
            if len(targets) == 1:
                edges[index].add(targets[0])
        for table in dynamic_tables:
            methods = dispatch_tables.get(table)
            if not methods:
                dynamic_unresolved += 1
                continue
            resolved_any = False
            for method in sorted(methods):
                aliases = alias_index.get((path.resolve(), method), [])
                same_file = path_name_index.get((path.resolve(), method), [])
                targets = aliases if len(aliases) == 1 else (same_file if len(same_file) == 1 else name_index.get(method, []))
                if len(targets) == 1:
                    edges[index].add(targets[0])
                    dynamic_edges.add((index, targets[0]))
                    resolved_any = True
            if not resolved_any:
                dynamic_unresolved += 1

    # A callback passed to a known iterator is a real reachable relation, but
    # it is not represented by a direct call name in the parent function's
    # body because the callback is an anonymous nested function.  Preserve
    # only parser-visible iterator callbacks; ordinary nested helpers remain
    # disconnected unless a normal static call resolves to them.
    for child_index, (child_path, child_source, child_span) in enumerate(refs):
        if not _parser_visible_callback(child_source, child_span):
            continue
        parents = [
            (parent_index, parent_span)
            for parent_index, (parent_path, _parent_source, parent_span) in enumerate(refs)
            if parent_index != child_index
            and parent_path.resolve() == child_path.resolve()
            and parent_span.start_line <= child_span.start_line
            and child_span.end_line <= parent_span.end_line
            and (parent_span.end_line - parent_span.start_line)
            > (child_span.end_line - child_span.start_line)
        ]
        if not parents:
            continue
        parent_index, _parent_span = min(
            parents,
            key=lambda item: (
                item[1].end_line - item[1].start_line,
                item[1].start_line,
                item[0],
            ),
        )
        callback_edges.add((parent_index, child_index))

    # Resolve named callbacks such as ``forIn(source, copy)``.  The call
    # itself may be external, but the callback symbol is parser-visible and
    # can be linked to exactly one same-file function without guessing.
    identifier_pattern = re.compile(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b")
    method_pattern = re.compile(
        rf"(?:\.|\b)(?:{'|'.join(sorted(re.escape(name) for name in _CALLBACK_METHODS))})"
        rf"\s*\(([^\n]*)\)"
    )
    for parent_index, (parent_path, parent_source, parent_span) in enumerate(refs):
        nested_ranges = [
            (other.start_line, other.end_line)
            for other_index in refs_by_path.get(parent_path.resolve(), ())
            for other in (refs[other_index][2],)
            if other_index != parent_index
            and parent_span.start_line <= other.start_line
            and other.end_line <= parent_span.end_line
            and (other.end_line - other.start_line) < (parent_span.end_line - parent_span.start_line)
        ]
        lines = parent_source.splitlines()
        for line_no in range(max(1, parent_span.start_line), min(len(lines), parent_span.end_line) + 1):
            if any(start <= line_no <= end for start, end in nested_ranges):
                continue
            line = lines[line_no - 1]
            for match in method_pattern.finditer(line):
                for callback_name in identifier_pattern.findall(match.group(1)):
                    targets = [
                        target_index
                        for target_index in refs_by_path.get(parent_path.resolve(), ())
                        if refs[target_index][2].name == callback_name
                        and target_index != parent_index
                    ]
                    if len(targets) == 1:
                        callback_edges.add((parent_index, targets[0]))

    entries = _entry_candidates(case, refs, source_files)
    entry_distance: Dict[int, int] = {}
    entry_path_count: Dict[int, int] = defaultdict(int)
    queue: deque[int] = deque()
    for entry in entries:
        entry_distance[entry] = 0
        entry_path_count[entry] = 1
        queue.append(entry)
    while queue:
        current = queue.popleft()
        next_distance = entry_distance[current] + 1
        reach_targets = set(edges.get(current, set()))
        reach_targets.update(
            target
            for caller, target in callback_edges
            if caller == current
        )
        for target in sorted(reach_targets):
            previous = entry_distance.get(target)
            entry_path_count[target] = min(entry_path_count.get(target, 0) + entry_path_count[current], 8)
            if previous is None or next_distance < previous:
                entry_distance[target] = next_distance
                queue.append(target)

    reverse_edges: Dict[int, Set[int]] = defaultdict(set)
    for caller, callees in edges.items():
        for callee in callees:
            reverse_edges[callee].add(caller)
    for caller, callee in callback_edges:
        reverse_edges[callee].add(caller)
    boundary_nodes = {index for index, lines in node_boundary_lines.items() if lines}
    boundary_distance: Dict[int, int] = {}
    queue = deque()
    for node in sorted(boundary_nodes):
        boundary_distance[node] = 0
        queue.append(node)
    while queue:
        current = queue.popleft()
        for caller in sorted(reverse_edges.get(current, set())):
            if caller not in boundary_distance:
                boundary_distance[caller] = boundary_distance[current] + 1
                queue.append(caller)

    caller_counts: Dict[int, int] = defaultdict(int)
    for caller, callees in edges.items():
        for callee in callees:
            caller_counts[callee] += 1
    for _caller, callee in callback_edges:
        caller_counts[callee] += 1

    nodes = tuple(
        FunctionGraphNode(
            node_id=index,
            source_path=_normalized(path),
            name=span.name,
            start_line=int(span.start_line),
            end_line=int(span.end_line),
            depth=int(span.depth),
            boundary_lines=node_boundary_lines[index],
            direct_callees=tuple(sorted(edges.get(index, set()))),
            dynamic_dispatch=bool(node_dynamic_dispatch.get(index, False)),
            entry=index in entries,
            entry_distance=entry_distance.get(index),
            entry_path_count=min(int(entry_path_count.get(index, 0)), 8),
            boundary_distance=boundary_distance.get(index),
            verified_caller_count=int(caller_counts.get(index, 0)),
        )
        for index, (path, _source, span) in enumerate(refs)
    )

    unit_node_ids: Dict[str, int] = {}
    for unit in units:
        actual = Path(unit.actual_source_path).resolve()
        exact = [
            index
            for index in refs_by_path.get(actual, ())
            for span in (refs[index][2],)
            if span.start_line == unit.start_line
            and span.end_line == unit.end_line
            and span.name == unit.function_name
        ]
        if not exact:
            exact = [
                index
                for index in refs_by_path.get(actual, ())
                for span in (refs[index][2],)
                if span.start_line <= unit.start_line <= span.end_line
                and span.name == unit.function_name
            ]
        if exact:
            unit_node_ids[unit.model_path] = min(exact, key=lambda item: nodes[item].end_line - nodes[item].start_line)

    return StaticPackageGraph(
        nodes=nodes,
        edges=tuple(sorted((caller, callee) for caller, callees in edges.items() for callee in callees)),
        entry_nodes=tuple(sorted(entries)),
        source_file_count=len(source_files),
        dynamic_dispatch_edge_count=len(dynamic_edges),
        unresolved_dynamic_dispatch_count=int(dynamic_unresolved),
        callback_edge_count=len(callback_edges),
        callback_edges=tuple(sorted(callback_edges)),
        unit_node_ids=unit_node_ids,
    )


def _line_call_names(line: str) -> Set[str]:
    return {
        match.group(1)
        for match in _CALL_RE.finditer(line)
        if match.group(1) not in _KEYWORDS
    }


def graph_line_feature_vector(
    record: SemanticLineEvidence,
    graph: StaticPackageGraph,
    units: Sequence[AnchorFreeUnit],
) -> List[float]:
    """Return bounded graph facts aligned with one generic model line."""

    unit = next((item for item in units if item.model_path == record.file_path), None)
    node_id = graph.unit_node_ids.get(record.file_path) if unit is not None else None
    node = graph.nodes[node_id] if node_id is not None and 0 <= node_id < len(graph.nodes) else None
    if node is None:
        return [0.0] * GRAPH_FEATURE_DIM

    actual_line = int(unit.start_line) + int(record.line_num) - 1
    line_is_boundary = actual_line in node.boundary_lines
    callees = [graph.nodes[target] for target in node.direct_callees if 0 <= target < len(graph.nodes)]
    line_names = _line_call_names(record.raw_code)
    line_calls_boundary = bool(
        line_names
        and any(callee.name in line_names and callee.reaches_boundary for callee in callees)
    )
    static_confidence = 0.0 if node.dynamic_dispatch and not node.direct_callees else 1.0
    return [
        float(node.reachable),
        float(node.entry),
        min(float(node.entry_distance or 0) / 8.0, 1.0),
        min(float(node.entry_path_count) / 8.0, 1.0),
        float(node.reaches_boundary),
        min(float(node.boundary_distance or 0) / 8.0, 1.0),
        float(node.reachable and node.reaches_boundary),
        float(any(callee.reaches_boundary for callee in callees)),
        float(line_is_boundary),
        float(line_calls_boundary),
        float(node.dynamic_dispatch),
        float(node.verified_caller_count > 0),
        min(float(len(callees)) / 8.0, 1.0),
        min(float(node.verified_caller_count) / 8.0, 1.0),
        static_confidence,
        1.0,
    ]


def graph_feature_tensor(
    records: Sequence[SemanticLineEvidence],
    graph: StaticPackageGraph,
    units: Sequence[AnchorFreeUnit],
    *,
    device: Optional[torch.device] = None,
) -> Tensor:
    return torch.tensor(
        [graph_line_feature_vector(record, graph, units) for record in records],
        dtype=torch.float32,
        device=device,
    )


def prepare_causal_case(case: PackageCase) -> CausalPreparedCase:
    base = prepare_anchor_free_case(case)
    static_graph = build_static_package_graph(case, base.units)
    graph_features = graph_feature_tensor(base.records, static_graph, base.units, device=base.features.device)
    features = torch.cat([base.features, graph_features], dim=-1)
    return CausalPreparedCase(
        base=base,
        static_graph=static_graph,
        graph_features=graph_features,
        features=features,
    )


class CausalGraphRanker(nn.Module):
    """Two-head root/call ranker with a causal graph representation."""

    def __init__(self, feature_dim: int = CAUSAL_FEATURE_DIM, hidden_dim: int = 96) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
        )
        self.root_head = nn.Linear(self.hidden_dim // 2, 1)
        self.call_head = nn.Linear(self.hidden_dim // 2, 1)

    def forward(self, features: Tensor) -> Dict[str, Tensor]:
        hidden = self.encoder(features)
        return {
            "root_cause_logit": self.root_head(hidden).squeeze(-1),
            "call_site_logit": self.call_head(hidden).squeeze(-1),
        }


def _ranking_losses(scores: Tensor, labels: Tensor, hard_negative: bool) -> Tuple[Tensor, Tensor, Tensor]:
    positive = scores[labels > 0.5]
    negative = scores[labels <= 0.5]
    if positive.numel() == 0 or negative.numel() == 0:
        zero = scores.new_zeros(())
        return zero, zero, zero
    listwise = -F.log_softmax(scores, dim=0)[labels > 0.5].mean()
    hardest = negative.topk(min(int(8), int(negative.numel()))).values
    pairwise = F.softplus(1.0 - positive.mean() + hardest.max())
    hard = F.softplus(1.0 - positive.mean() + hardest.mean()) if hard_negative else scores.new_zeros(())
    return listwise, pairwise, hard


def train_causal_graph_ranker(
    groups: Sequence[Tuple[Tensor, Tensor, Tensor]],
    *,
    seed: int,
    hard_negative: bool,
    feature_dim: int = CAUSAL_FEATURE_DIM,
    epochs: int = 72,
    learning_rate: float = 2e-3,
    device: Optional[torch.device] = None,
) -> Tuple[CausalGraphRanker, List[float]]:
    """Train the two existing score slots with optional hard-negative loss."""

    if not groups:
        raise ValueError("PG-433 requires at least one training group")
    torch.manual_seed(int(seed))
    target_device = device or groups[0][0].device
    model = CausalGraphRanker(feature_dim=feature_dim).to(target_device)
    prepared = [
        (features.to(target_device), root.to(target_device).float(), call.to(target_device).float())
        for features, root, call in groups
    ]
    root_labels = torch.cat([
        root[(features[:, 0] > 0.5) & (features[:, 12] > 0.5)]
        for features, root, _call in prepared
        if bool(((features[:, 0] > 0.5) & (features[:, 12] > 0.5)).any())
    ])
    call_labels = torch.cat([
        call[features[:, 1] > 0.5]
        for features, _root, call in prepared
        if bool((features[:, 1] > 0.5).any())
    ])
    root_pos = max(float((root_labels > 0.5).sum().item()), 1.0)
    root_neg = max(float((root_labels <= 0.5).sum().item()), 1.0)
    call_pos = max(float((call_labels > 0.5).sum().item()), 1.0)
    call_neg = max(float((call_labels <= 0.5).sum().item()), 1.0)
    root_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([root_neg / root_pos], device=target_device))
    call_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([call_neg / call_pos], device=target_device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    history: List[float] = []
    for _epoch in range(max(int(epochs), 1)):
        model.train()
        root_logits: List[Tensor] = []
        root_targets: List[Tensor] = []
        call_logits: List[Tensor] = []
        call_targets: List[Tensor] = []
        listwise_losses: List[Tensor] = []
        pairwise_losses: List[Tensor] = []
        hard_losses: List[Tensor] = []
        for features, root, call in prepared:
            output = model(features)
            dependency = features[:, 0] > 0.5
            candidate = features[:, 12] > 0.5
            application = features[:, 1] > 0.5
            candidate_mask = dependency & candidate
            if bool(candidate_mask.any()):
                scores = output["root_cause_logit"][candidate_mask]
                labels = root[candidate_mask]
                root_logits.append(scores)
                root_targets.append(labels)
                listwise, pairwise, hard = _ranking_losses(scores, labels, hard_negative)
                if bool((labels > 0.5).any()):
                    listwise_losses.append(listwise)
                    pairwise_losses.append(pairwise)
                    if hard_negative:
                        hard_losses.append(hard)
            if bool(application.any()):
                call_logits.append(output["call_site_logit"][application])
                call_targets.append(call[application])
        root_loss = root_loss_fn(torch.cat(root_logits), torch.cat(root_targets)) if root_logits else features.new_zeros(())
        call_loss = call_loss_fn(torch.cat(call_logits), torch.cat(call_targets)) if call_logits else root_loss.new_zeros(())
        listwise = torch.stack(listwise_losses).mean() if listwise_losses else root_loss.new_zeros(())
        pairwise = torch.stack(pairwise_losses).mean() if pairwise_losses else root_loss.new_zeros(())
        hard = torch.stack(hard_losses).mean() if hard_losses else root_loss.new_zeros(())
        loss = root_loss + 0.35 * call_loss + 0.9 * listwise + 0.65 * pairwise + (1.25 * hard if hard_negative else 0.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.detach().item()))
    return model, history


def score_causal_lines(
    model: nn.Module,
    item: CausalPreparedCase,
    *,
    use_graph: bool = True,
) -> List[Dict[str, Any]]:
    """Score one prepared case with generic model paths and graph evidence."""

    device = next(model.parameters()).device
    base = item.base.features.to(device)
    features = item.features.to(device) if use_graph else base
    model.eval()
    with torch.no_grad():
        output = model(features)
        root = torch.sigmoid(output["root_cause_logit"]).detach().cpu().tolist()
        call = torch.sigmoid(output["call_site_logit"]).detach().cpu().tolist()
    result: List[Dict[str, Any]] = []
    for index, record in enumerate(item.records):
        result.append(
            {
                "file_path": record.file_path,
                "line_num": int(record.line_num),
                "raw_code": record.raw_code,
                "root_cause_score": round(float(root[index]), 8),
                "call_site_score": round(float(call[index]), 8),
                "semantic_tags": list(record.semantic_tags),
                "evidence": record.to_dict(),
                "graph_evidence": {
                    name: round(float(value), 8)
                    for name, value in zip(
                        GRAPH_FEATURE_NAMES,
                        item.graph_features[index].detach().cpu().tolist(),
                    )
                },
            }
        )
    return result


__all__ = [
    "CAUSAL_FEATURE_DIM",
    "CausalGraphRanker",
    "CausalPreparedCase",
    "GRAPH_FEATURE_DIM",
    "GRAPH_FEATURE_NAMES",
    "FunctionGraphNode",
    "StaticPackageGraph",
    "build_static_package_graph",
    "graph_feature_tensor",
    "prepare_causal_case",
    "score_causal_lines",
    "top_semantic_ranked",
    "train_causal_graph_ranker",
]
