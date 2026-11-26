"""Label-free observed-call-path facts for offline JavaScript localization.

PG-445 projected whether a line was lexically contained by an exported entry
function, but that is weaker than the evidence available in the fixture: the
application call is observed, the package entry is resolved, and nested
callbacks can be reached through a bounded lexical-containment relation.

This module keeps those facts separate from evaluator labels.  It never reads
the vulnerable line, fixed guard, package advisory, or expected answer while
building model-facing numeric features.  The evaluator may use the same
projection to audit label/path alignment, but the path vector itself contains
only bounded numeric facts.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor


OBSERVED_CALL_PATH_FEATURE_NAMES: Tuple[str, ...] = (
    "observed_entry_path_member",
    "observed_direct_path_member",
    "observed_lexical_callback_member",
    "observed_entry_containment",
    "observed_path_hop_bucket",
    "observed_boundary_member",
    "observed_path_proof",
    "observed_dynamic_uncertainty",
)
OBSERVED_CALL_PATH_FEATURE_DIM = len(OBSERVED_CALL_PATH_FEATURE_NAMES)

_APP_REQUIRE_RE = re.compile(
    r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*"
    r"require\(\s*['\"]\.\/dependency\/entry\.js['\"]\s*\)"
)
_APP_CALL_RE = re.compile(r"\blibrary(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*\s*\(")


def _norm_path(value: Any) -> str:
    return str(value or "").replace("\\", "/").casefold()


def _graph(item: Any) -> Any:
    return getattr(getattr(item, "base", None), "static_graph", None)


def _records(item: Any) -> Tuple[Any, ...]:
    return tuple(getattr(getattr(item, "base", None), "records", ()) or ())


def _units(item: Any) -> Tuple[Any, ...]:
    return tuple(getattr(getattr(item, "base", None), "units", ()) or ())


def _unit_by_model_path(item: Any) -> Dict[str, Any]:
    return {
        str(getattr(unit, "model_path", "")): unit
        for unit in _units(item)
    }


def _node_contains(outer: Any, inner: Any) -> bool:
    return (
        _norm_path(getattr(outer, "source_path", ""))
        == _norm_path(getattr(inner, "source_path", ""))
        and int(getattr(outer, "start_line", 0)) <= int(getattr(inner, "start_line", 0))
        and int(getattr(inner, "end_line", 0)) <= int(getattr(outer, "end_line", 0))
        and (
            int(getattr(outer, "end_line", 0)) - int(getattr(outer, "start_line", 0))
            > int(getattr(inner, "end_line", 0)) - int(getattr(inner, "start_line", 0))
            or int(getattr(outer, "node_id", -1)) != int(getattr(inner, "node_id", -1))
        )
    )


def _lexical_edges(nodes: Sequence[Any]) -> Tuple[Tuple[int, int], ...]:
    """Connect each nested function to its nearest enclosing function."""

    result: List[Tuple[int, int]] = []
    for child in nodes:
        candidates = [outer for outer in nodes if _node_contains(outer, child)]
        if not candidates:
            continue
        parent = min(
            candidates,
            key=lambda node: (
                int(getattr(node, "end_line", 0)) - int(getattr(node, "start_line", 0)),
                int(getattr(node, "node_id", -1)),
            ),
        )
        result.append((int(getattr(parent, "node_id", -1)), int(getattr(child, "node_id", -1))))
    return tuple(sorted(set(edge for edge in result if edge[0] >= 0 and edge[1] >= 0)))


def _callback_reference_edges(item: Any, nodes: Sequence[Any]) -> Tuple[Tuple[int, int], ...]:
    """Infer named callback references passed between sibling functions.

    The JavaScript CPG already resolves ordinary call expressions.  A common
    library shape instead passes a function as a callback argument (for
    example ``forIn(obj, copy, target)``), which is a data/control relation
    rather than a call expression on the same line.  This bounded parser-only
    supplement uses the actual source span and the nested function name; it
    adds no labels and refuses anonymous/dynamic targets.
    """

    case = getattr(item, "case", None)
    root = getattr(case, "runtime_source_root", None)
    if root is None:
        return ()
    by_source: Dict[str, str] = {}
    for node in nodes:
        source_path = str(getattr(node, "source_path", ""))
        if not source_path or source_path in by_source:
            continue
        try:
            by_source[source_path] = Path(source_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            by_source[source_path] = ""
    nodes_by_source_name: Dict[str, Dict[str, List[Any]]] = {}
    for node in nodes:
        source_path = _norm_path(getattr(node, "source_path", ""))
        name = str(getattr(node, "name", ""))
        if not source_path or not name or name.startswith("fn_line_"):
            continue
        nodes_by_source_name.setdefault(source_path, {}).setdefault(name, []).append(node)

    # Capture identifiers used as call arguments, where callback references
    # normally appear.  Indexing names first is important for monolithic
    # bundles such as lodash: it avoids a caller-by-callee Cartesian product.
    callback_arg = re.compile(
        r"(?:\(|,)\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*(?=[,)])"
    )
    result: List[Tuple[int, int]] = []
    for caller in nodes:
        source = by_source.get(str(getattr(caller, "source_path", "")), "")
        if not source:
            continue
        lines = source.splitlines()
        body = "\n".join(lines[max(int(getattr(caller, "start_line", 1)) - 1, 0):int(getattr(caller, "end_line", 0))])
        source_names = nodes_by_source_name.get(_norm_path(getattr(caller, "source_path", "")), {})
        for name in {match.group(1) for match in callback_arg.finditer(body)}:
            for callee in source_names.get(name, ()):
                if caller is callee:
                    continue
                result.append((int(getattr(caller, "node_id", -1)), int(getattr(callee, "node_id", -1))))
    return tuple(sorted(set(edge for edge in result if edge[0] >= 0 and edge[1] >= 0)))


def _runtime_path_contract(item: Any) -> Dict[str, bool]:
    case = getattr(item, "case", None)
    app_code = str(getattr(case, "app_code", "") or "")
    witness = getattr(getattr(item, "base", None), "execution", None)
    witness = getattr(witness, "witness", None)
    return {
        "app_require_present": bool(_APP_REQUIRE_RE.search(app_code)),
        "app_call_marker_present": "PG430_CALL_SITE" in app_code,
        "app_library_call_present": bool(_APP_CALL_RE.search(app_code)),
        "runtime_library_call_observed": bool(getattr(witness, "library_call_observed", False)),
    }


@dataclass(frozen=True)
class ObservedCallPath:
    """Bounded static/runtime path closure for one prepared case."""

    entry_node_ids: Tuple[int, ...]
    direct_path_node_ids: Tuple[int, ...]
    lexical_path_node_ids: Tuple[int, ...]
    path_hops: Mapping[int, int]
    containing_node_ids: Mapping[int, Tuple[int, ...]]
    runtime_contract: Mapping[str, bool]
    dynamic_uncertainty: int

    @property
    def observed_path_node_ids(self) -> Tuple[int, ...]:
        return self.lexical_path_node_ids

    @property
    def proof_available(self) -> bool:
        return bool(
            self.runtime_contract.get("app_require_present")
            and self.runtime_contract.get("app_call_marker_present")
            and self.runtime_contract.get("app_library_call_present")
            and self.runtime_contract.get("runtime_library_call_observed")
            and self.entry_node_ids
        )


def build_observed_call_path(item: Any) -> ObservedCallPath:
    """Build the observed entry-to-nested-function closure without labels."""

    graph = _graph(item)
    nodes = tuple(getattr(graph, "nodes", ()) or ())
    node_by_id = {
        int(getattr(node, "node_id", -1)): node
        for node in nodes
        if int(getattr(node, "node_id", -1)) >= 0
    }
    entries = tuple(
        int(node_id)
        for node_id in tuple(getattr(graph, "entry_nodes", ()) or ())
        if int(node_id) in node_by_id
    )
    lexical = _lexical_edges(nodes)
    callback = _callback_reference_edges(item, nodes)
    adjacency: Dict[int, List[Tuple[int, str]]] = {}
    for caller, callee in tuple(getattr(graph, "edges", ()) or ()):
        adjacency.setdefault(int(caller), []).append((int(callee), "direct"))
    for parent, child in lexical:
        adjacency.setdefault(int(parent), []).append((int(child), "lexical"))
    for caller, callee in callback:
        adjacency.setdefault(int(caller), []).append((int(callee), "callback"))
    direct_adjacency: Dict[int, List[int]] = {}
    for caller, callee in tuple(getattr(graph, "edges", ()) or ()):
        direct_adjacency.setdefault(int(caller), []).append(int(callee))

    direct_seen: set[int] = set(entries)
    direct_queue: deque[int] = deque(entries)
    while direct_queue:
        current = direct_queue.popleft()
        for target in sorted(direct_adjacency.get(current, ())):
            if target not in direct_seen and target in node_by_id:
                direct_seen.add(target)
                direct_queue.append(target)

    seen: set[int] = set(entries)
    hops: Dict[int, int] = {node_id: 0 for node_id in entries}
    queue: deque[int] = deque(entries)
    while queue:
        current = queue.popleft()
        for target, _kind in sorted(adjacency.get(current, ()), key=lambda pair: (pair[0], pair[1])):
            if target not in node_by_id or target in seen:
                continue
            seen.add(target)
            hops[target] = min(hops.get(target, 99), hops[current] + 1)
            queue.append(target)

    units = _unit_by_model_path(item)
    containing: Dict[int, Tuple[int, ...]] = {}
    for index, record in enumerate(_records(item)):
        unit = units.get(str(getattr(record, "file_path", "")))
        if unit is None:
            containing[index] = ()
            continue
        source_path = _norm_path(getattr(unit, "actual_source_path", ""))
        actual_line = int(getattr(unit, "start_line", 1)) + int(
            getattr(record, "line_num", 1)
        ) - 1
        matched = tuple(sorted(
            int(getattr(node, "node_id", -1))
            for node in nodes
            if _norm_path(getattr(node, "source_path", "")) == source_path
            and int(getattr(node, "start_line", 0)) <= actual_line <= int(getattr(node, "end_line", -1))
        ))
        containing[index] = matched

    runtime_contract = _runtime_path_contract(item)
    return ObservedCallPath(
        entry_node_ids=tuple(sorted(set(entries))),
        direct_path_node_ids=tuple(sorted(direct_seen)),
        lexical_path_node_ids=tuple(sorted(seen)),
        path_hops=hops,
        containing_node_ids=containing,
        runtime_contract=runtime_contract,
        dynamic_uncertainty=int(
            getattr(graph, "unresolved_dynamic_dispatch_count", 0) or 0
        ),
    )


def observed_call_path_features(item: Any, *, path: Optional[ObservedCallPath] = None) -> Tensor:
    """Return numeric, label-free path facts aligned with model records."""

    active = path or build_observed_call_path(item)
    graph = _graph(item)
    nodes = {
        int(getattr(node, "node_id", -1)): node
        for node in tuple(getattr(graph, "nodes", ()) or ())
    }
    proof = 1.0 if active.proof_available else 0.0
    entry_ids = set(active.entry_node_ids)
    direct_ids = set(active.direct_path_node_ids)
    path_ids = set(active.observed_path_node_ids)
    units = _unit_by_model_path(item)
    rows: List[List[float]] = []
    for index, record in enumerate(_records(item)):
        if not active.proof_available:
            rows.append([0.0] * OBSERVED_CALL_PATH_FEATURE_DIM)
            continue
        containing = tuple(active.containing_node_ids.get(index, ()))
        path_containing = [nodes[node_id] for node_id in containing if node_id in nodes]
        on_path = bool(set(containing) & path_ids)
        on_direct = bool(set(containing) & direct_ids)
        lexical_callback = on_path and not on_direct
        in_entry = bool(set(containing) & entry_ids)
        hop_values = [active.path_hops[node_id] for node_id in containing if node_id in active.path_hops]
        hop = min(hop_values) if hop_values else 0
        unit = units.get(str(getattr(record, "file_path", "")))
        actual_line = (
            int(getattr(unit, "start_line", 1)) + int(getattr(record, "line_num", 1)) - 1
            if unit is not None
            else int(getattr(record, "line_num", 1))
        )
        boundary = any(
            int(getattr(node, "start_line", 0)) <= actual_line <= int(getattr(node, "end_line", -1))
            and actual_line in tuple(getattr(node, "boundary_lines", ()))
            for node in path_containing
        )
        rows.append([
            float(on_path),
            float(on_direct),
            float(lexical_callback),
            float(in_entry),
            min(float(hop) / 8.0, 1.0),
            float(boundary),
            proof,
            min(float(active.dynamic_uncertainty) / 8.0, 1.0),
        ])
    if not rows:
        raise ValueError("observed call path requires at least one source record")
    return torch.tensor(rows, dtype=torch.float32)


def append_observed_call_path_features(item: Any, features: Tensor) -> Tensor:
    """Append the path projection to an existing structural tensor."""

    if features.ndim != 2 or int(features.shape[0]) != len(_records(item)):
        raise ValueError("observed call path rows do not match source records")
    return torch.cat([
        features.float(),
        observed_call_path_features(item).to(device=features.device),
    ], dim=1)


__all__ = [
    "OBSERVED_CALL_PATH_FEATURE_DIM",
    "OBSERVED_CALL_PATH_FEATURE_NAMES",
    "ObservedCallPath",
    "append_observed_call_path_features",
    "build_observed_call_path",
    "observed_call_path_features",
]
