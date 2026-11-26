"""Full-source, span-aligned semantic projection for JavaScript cases.

PG-461 showed that grouping candidate writes by a static function region is
not enough: the model preparation graph is built from isolated function
slices, while the package graph is built from whole-file spans.  This module
builds a bounded native JavaScript CPG from each real source file and maps
records back by ``source_path + absolute line + lexical scope``.  It is an
evaluator-side representation audit; it never consumes a root label, fixed
guard, advisory, runtime answer, or package identity while constructing
evidence.

The projection is intentionally read-only.  It does not add candidates,
change model context, train weights, execute lifecycle scripts, make network
requests, create a wire, or emit a payload.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from app.anchor_free_js_ranker import _source_files
from app.cpg_engine.ast_dataflow import NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.effect_provenance_features import (
    _actual_line,
    _line_parts,
    _static_nodes_containing_line,
    _units,
)


_RESERVED = frozenset({"__proto__", "constructor", "prototype"})
_PARAMETER_LIKE = re.compile(r"(?:^|[_$])(?:arg|input|value|val|key|prop|path|data|source|target|obj|object|options?)(?:$|[_$])", re.I)
_DYNAMIC_WRITE = re.compile(r"\[[A-Za-z_$][A-Za-z0-9_$]*\]\s*(?:\+=|-=|\*=|/=|=)")
_CALL = re.compile(r"(?:^|[^A-Za-z0-9_$])([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")


def _norm(value: Any) -> str:
    return str(value or "").replace("\\", "/").casefold()


@dataclass(frozen=True)
class NativeFunctionRange:
    node_id: int
    name: str
    scope: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class NativeSourceFile:
    source_path: str
    source_sha256: str
    graph: Any
    functions: Tuple[NativeFunctionRange, ...]


def _source_paths(item: Any) -> Tuple[Path, ...]:
    """Return the real JS files represented by the generic units."""

    seen: Dict[str, Path] = {}
    for unit in _units(item):
        raw = str(getattr(unit, "actual_source_path", ""))
        if not raw:
            continue
        path = Path(raw).resolve()
        if path.suffix.lower() not in {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}:
            continue
        seen.setdefault(_norm(path), path)
    # The units are already constrained to the package entry tree.  Sorting
    # makes the projection deterministic and keeps source hashes auditable.
    return tuple(seen[key] for key in sorted(seen))


def _function_ranges(graph: Any) -> Tuple[NativeFunctionRange, ...]:
    result: List[NativeFunctionRange] = []
    for node in tuple(getattr(graph, "nodes", {}).values()):
        if getattr(node, "node_type", None) != NodeType.FUNCTION_DEF:
            continue
        ast_node = getattr(node, "ast_node", None)
        start = int(getattr(ast_node, "start_point", (int(getattr(node, "line_num", 1)) - 1, 0))[0]) + 1
        end = int(getattr(ast_node, "end_point", (start - 1, 0))[0]) + 1
        if end < start:
            end = start
        result.append(
            NativeFunctionRange(
                node_id=int(getattr(node, "node_id", -1)),
                name=str(getattr(node, "scope_qualname", "")).rsplit(".", 1)[-1]
                or str(getattr(node, "raw_code", "")),
                scope=str(getattr(node, "scope_qualname", "")),
                start_line=start,
                end_line=end,
            )
        )
    return tuple(sorted(result, key=lambda value: (value.start_line, value.end_line - value.start_line, value.node_id)))


def build_full_source_projection(item: Any) -> Tuple[NativeSourceFile, ...]:
    """Parse each represented source file once with the native JS adapter."""

    result: List[NativeSourceFile] = []
    for path in _source_paths(item):
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        builder = JavaScriptCPGBuilder(
            source,
            file_path=str(path).replace("\\", "/"),
            language="typescript" if path.suffix.lower() in {".ts", ".tsx"} else "javascript",
            start_node_id=0,
        )
        graph = builder.build()
        result.append(
            NativeSourceFile(
                source_path=str(path).replace("\\", "/"),
                source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
                graph=graph,
                functions=_function_ranges(graph),
            )
        )
    return tuple(result)


def _file_for_record(item: Any, record: Any, files: Sequence[NativeSourceFile]) -> Optional[NativeSourceFile]:
    source = _norm(next((getattr(unit, "actual_source_path", "") for unit in _units(item) if str(getattr(unit, "model_path", "")) == str(getattr(record, "file_path", ""))), ""))
    return next((value for value in files if _norm(value.source_path) == source), None)


def _static_owner(item: Any, record: Any) -> Any:
    nodes = list(_static_nodes_containing_line(item, record))
    if not nodes:
        return None
    return min(
        nodes,
        key=lambda value: (
            int(getattr(value, "end_line", 0)) - int(getattr(value, "start_line", 0)),
            int(getattr(value, "node_id", -1)),
        ),
    )


def _native_owner(
    item: Any,
    record: Any,
    source_file: NativeSourceFile,
    static_owner: Any,
) -> Optional[NativeFunctionRange]:
    line = _actual_line(item, record)
    containing = [
        value
        for value in source_file.functions
        if value.start_line <= line <= value.end_line
    ]
    if not containing:
        return None
    static_name = str(getattr(static_owner, "name", "")) if static_owner is not None else ""
    name_matches = [value for value in containing if value.name == static_name]
    pool = name_matches or containing
    return min(pool, key=lambda value: (value.end_line - value.start_line, value.node_id))


def _nodes_at_record(
    item: Any,
    record: Any,
    source_file: NativeSourceFile,
    owner: Optional[NativeFunctionRange],
) -> Tuple[Any, ...]:
    line = _actual_line(item, record)
    nodes = [
        value
        for value in tuple(getattr(source_file.graph, "nodes", {}).values())
        if int(getattr(value, "line_num", -1)) == line
        and (owner is None or str(getattr(value, "scope_qualname", "")) == owner.scope)
    ]
    if nodes:
        return tuple(sorted(nodes, key=lambda value: int(getattr(value, "node_id", -1))))
    # A multiline assignment can be represented by its first AST node.  Do
    # not silently associate a different lexical function; return only nodes
    # in the verified owner span as a bounded fallback.
    return tuple(
        sorted(
            (
                value
                for value in tuple(getattr(source_file.graph, "nodes", {}).values())
                if int(getattr(value, "line_num", -1)) == line
                and owner is not None
                and owner.start_line <= int(getattr(value, "line_num", -1)) <= owner.end_line
            ),
            key=lambda value: int(getattr(value, "node_id", -1)),
        )
    )


def _transitive_sources(graph: Any, nodes: Sequence[Any], *, limit: int = 64) -> Tuple[Any, ...]:
    """Follow only native DFG edges in one lexical source graph."""

    by_id = {int(getattr(value, "node_id", -1)): value for value in tuple(getattr(graph, "nodes", {}).values())}
    seen: Set[int] = set()
    queue: deque[int] = deque(
        int(source_id)
        for node in nodes
        for source_id in tuple(getattr(node, "dfg_sources", ()) or ())
    )
    while queue and len(seen) < limit:
        current = queue.popleft()
        if current in seen or current not in by_id:
            continue
        seen.add(current)
        queue.extend(int(value) for value in tuple(getattr(by_id[current], "dfg_sources", ()) or ()))
    return tuple(by_id[value] for value in sorted(seen) if value in by_id)


def _is_strong_guard(node: Any) -> bool:
    raw = str(getattr(node, "raw_code", ""))
    if any(value in raw.lower() for value in _RESERVED):
        return True
    fact = getattr(node, "semantic_fact", {}) or {}
    return any(
        str(comparison.get("literal", "")).lower() in _RESERVED
        or str(comparison.get("expression", "")).lower() in _RESERVED
        for comparison in fact.get("comparisons", ())
    )


def _static_edges(graph: Any) -> Dict[int, Tuple[int, ...]]:
    adjacency: Dict[int, Set[int]] = defaultdict(set)
    for caller, target in tuple(getattr(graph, "edges", ()) or ()):
        adjacency[int(caller)].add(int(target))
    for caller, target in tuple(getattr(graph, "callback_edges", ()) or ()):
        adjacency[int(caller)].add(int(target))
    return {key: tuple(sorted(value)) for key, value in adjacency.items()}


def _static_effect_regions(item: Any) -> Set[int]:
    """Index dynamic-write regions once per prepared case."""

    result: Set[int] = set()
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    for record in records:
        if not bool(getattr(record, "property_write_candidate", False)):
            continue
        if not bool(getattr(record, "dynamic_key_like", False)):
            continue
        region = _static_owner(item, record)
        if region is not None:
            result.add(int(getattr(region, "node_id", -1)))
    return result


def _static_effect_closure(
    item: Any,
    owner: Any,
    *,
    effect_regions: Optional[Set[int]] = None,
    adjacency: Optional[Mapping[int, Sequence[int]]] = None,
    max_hops: int = 4,
) -> Tuple[bool, bool, int]:
    """Find source-derived dynamic writes in direct/callback descendants."""

    static = getattr(getattr(item, "base", None), "static_graph", None)
    if static is None or owner is None:
        return False, False, 0
    nodes = tuple(getattr(static, "nodes", ()) or ())
    by_id = {int(getattr(value, "node_id", -1)): value for value in nodes}
    active_adjacency = dict(adjacency or _static_edges(static))
    active_effect_regions = set(effect_regions or _static_effect_regions(item))
    root = int(getattr(owner, "node_id", -1))
    seen = {root}
    queue: deque[Tuple[int, int]] = deque([(root, 0)])
    direct = False
    descendant = False
    min_hop: Optional[int] = None
    while queue:
        current, hop = queue.popleft()
        for target in active_adjacency.get(current, ()):
            if target in seen or hop >= max_hops:
                continue
            seen.add(target)
            next_hop = hop + 1
            if target in active_effect_regions:
                descendant = True
                min_hop = next_hop if min_hop is None else min(min_hop, next_hop)
                if next_hop == 1:
                    direct = True
            queue.append((target, next_hop))
    return direct, descendant, int(min_hop or 0)


def source_semantic_descriptor(
    item: Any,
    index: int,
    source_files: Sequence[NativeSourceFile],
    effect_row: Optional[Sequence[float]] = None,
    *,
    static_owner: Any = None,
    static_effect_regions: Optional[Set[int]] = None,
    static_adjacency: Optional[Mapping[int, Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Build one full-source descriptor from parser/CFG/DFG facts only."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    record = records[int(index)]
    source_file = _file_for_record(item, record, source_files)
    active_static_owner = static_owner if static_owner is not None else _static_owner(item, record)
    if source_file is None:
        return {
            "source_file_available": False,
            "source_line": int(_actual_line(item, record)),
            "native_owner": "",
            "native_scope": "",
            "native_node_count": 0,
            "native_dfg_source_count": 0,
            "native_parameter_flow": False,
            "native_tainted_flow": False,
            "native_guard_count": 0,
            "native_strong_guard_count": 0,
            "native_terminating_guard_count": 0,
            "native_call_count": 0,
            "native_callback_target_count": 0,
            "static_direct_effect_descendant": False,
            "static_effect_descendant": False,
            "static_effect_hops": 0,
            "dynamic_write": bool(_DYNAMIC_WRITE.search(str(getattr(record, "raw_code", "")))),
            "descriptor": ("missing", int(_actual_line(item, record))),
        }
    owner = _native_owner(item, record, source_file, active_static_owner)
    nodes = _nodes_at_record(item, record, source_file, owner)
    graph = source_file.graph
    transitive = _transitive_sources(graph, nodes)
    guards: Dict[int, Any] = {}
    for node in nodes:
        for guard_id, _branch in tuple(getattr(node, "control_dependencies", ()) or ()):
            guard = getattr(graph, "nodes", {}).get(int(guard_id))
            if guard is not None:
                guards[int(guard_id)] = guard
    parameter_flow = any(getattr(node, "node_type", None) == NodeType.PARAMETER for node in transitive)
    tainted_flow = any(bool(getattr(node, "is_tainted", False)) for node in transitive)
    calls = tuple(
        sorted(
            {
                str(call).split(".")[-1]
                for node in nodes
                for call in tuple(getattr(node, "calls", ()) or ())
                if str(call)
            }
        )
    )
    callback_targets = tuple(
        sorted(
            {
                int(target)
                for node in nodes
                for target in tuple(getattr(node, "call_edge_targets", ()) or ())
            }
        )
    )
    direct_effect, descendant_effect, effect_hops = _static_effect_closure(
        item,
        active_static_owner,
        effect_regions=static_effect_regions,
        adjacency=static_adjacency,
    )
    dynamic_write = bool(
        getattr(record, "property_write_candidate", False)
        and getattr(record, "dynamic_key_like", False)
        and _DYNAMIC_WRITE.search(str(getattr(record, "raw_code", "")))
    )
    descriptor = (
        _norm(source_file.source_path),
        str(owner.scope if owner is not None else ""),
        tuple(sorted(str(getattr(node, "node_type", "")) for node in nodes)),
        bool(dynamic_write),
        bool(parameter_flow),
        bool(tainted_flow),
        tuple(sorted((int(key), _is_strong_guard(value)) for key, value in guards.items())),
        bool(direct_effect),
        bool(descendant_effect),
        int(effect_hops),
        tuple(sorted(calls)),
        len(callback_targets),
    )
    return {
        "source_file_available": True,
        "source_sha256": source_file.source_sha256,
        "source_line": int(_actual_line(item, record)),
        "static_owner_id": int(getattr(active_static_owner, "node_id", -1)) if active_static_owner is not None else -1,
        "static_owner_name": str(getattr(active_static_owner, "name", "")) if active_static_owner is not None else "",
        "native_owner": str(owner.name if owner is not None else ""),
        "native_scope": str(owner.scope if owner is not None else ""),
        "native_node_ids": tuple(int(getattr(node, "node_id", -1)) for node in nodes),
        "native_node_count": len(nodes),
        "native_dfg_source_count": len(transitive),
        "native_parameter_flow": bool(parameter_flow),
        "native_tainted_flow": bool(tainted_flow),
        "native_guard_count": len(guards),
        "native_strong_guard_count": sum(int(_is_strong_guard(value)) for value in guards.values()),
        "native_terminating_guard_count": sum(
            int(bool((getattr(value, "semantic_fact", {}) or {}).get("terminates")))
            for value in guards.values()
        ),
        "native_cfg_predecessor_count": sum(len(tuple(getattr(node, "cfg_prev", ()) or ())) for node in nodes),
        "native_cfg_successor_count": sum(len(tuple(getattr(node, "cfg_next", ()) or ())) for node in nodes),
        "native_call_count": len(calls),
        "native_calls": calls,
        "native_callback_target_count": len(callback_targets),
        "static_direct_effect_descendant": bool(direct_effect),
        "static_effect_descendant": bool(descendant_effect),
        "static_effect_hops": int(effect_hops),
        "dynamic_write": bool(dynamic_write),
        "leaf_write": bool(getattr(record, "leaf_write_like", False)),
        "aggregate_write": bool(getattr(record, "aggregate_write", False)),
        "constant_initializer_write": bool(getattr(record, "constant_initializer_write", False)),
        "guarded_by_existing_record": bool(getattr(record, "guard_before_line", False)),
        "descriptor": descriptor,
    }


def source_semantic_score(descriptor: Mapping[str, Any]) -> float:
    """A fixed, label-free diagnostic rubric for source evidence.

    The score is deliberately not a vulnerability verdict.  It orders only
    source facts that are already available to the analyzer and is reported
    so the evaluator can test whether the representation contains a usable
    signal before a learner is trained on it.
    """

    score = 0.0
    score += 2.0 * float(bool(descriptor.get("dynamic_write")))
    score += 1.0 * float(bool(descriptor.get("leaf_write")))
    score += 1.25 * float(bool(descriptor.get("native_parameter_flow")))
    score += 0.75 * float(bool(descriptor.get("native_tainted_flow")))
    score += 1.25 * float(bool(descriptor.get("static_direct_effect_descendant")))
    score += 0.50 * float(bool(descriptor.get("static_effect_descendant")))
    score += 0.25 * float(bool(descriptor.get("native_cfg_predecessor_count")))
    score -= 1.0 * float(bool(descriptor.get("aggregate_write")))
    score -= 0.75 * float(bool(descriptor.get("constant_initializer_write")))
    score -= 0.50 * float(bool(descriptor.get("native_strong_guard_count")))
    return round(float(score), 6)


def project_source_semantics(item: Any, effect_features: Optional[Any] = None) -> Dict[str, Any]:
    """Project every record with one full-source parser snapshot."""

    files = build_full_source_projection(item)
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    static_owners = {
        int(index): _static_owner(item, record)
        for index, record in enumerate(records)
    }
    static_effect_regions = _static_effect_regions(item)
    static_adjacency = _static_edges(getattr(getattr(item, "base", None), "static_graph", None))
    descriptors = {
        int(index): source_semantic_descriptor(
            item,
            int(index),
            files,
            effect_features[index].tolist() if effect_features is not None else None,
            static_owner=static_owners[int(index)],
            static_effect_regions=static_effect_regions,
            static_adjacency=static_adjacency,
        )
        for index in range(len(records))
    }
    return {
        "source_files": tuple(
            {
                "source_path": value.source_path,
                "source_sha256": value.source_sha256,
                "node_count": len(getattr(value.graph, "nodes", {})),
                "function_count": len(value.functions),
            }
            for value in files
        ),
        "descriptors": descriptors,
        "source_file_count": len(files),
        "source_node_count": sum(int(row["node_count"]) for row in (
            {
                "node_count": len(getattr(value.graph, "nodes", {}))
            }
            for value in files
        )),
    }


__all__ = [
    "NativeFunctionRange",
    "NativeSourceFile",
    "build_full_source_projection",
    "project_source_semantics",
    "source_semantic_descriptor",
    "source_semantic_score",
]
