"""PG-466 source-span identity and cross-scope causal bridge.

This module is an evaluator-side diagnostic for the fixed source pairs used by
the local package laboratory.  It addresses two concrete PG-465 failures:

* a repair can be an insertion in the fixed file, so the vulnerable file has
  no AST node at the changed coordinate; and
* a changed validation helper can affect a write in its caller even though a
  same-scope CFG cannot connect the two functions.

Both source versions are parsed only to build bounded evidence.  The result
does not enter model context, does not add candidates, and does not infer a
vulnerability claim.  In particular, root annotations and fixed guard
markers are never used to construct the projection.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from app.cpg_engine.ast_dataflow import NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.effect_provenance_features import _actual_line, _units
from app.source_diff_causal_audit import (
    DiffAnchor,
    _candidate_indices,
    _nodes_at_line,
    _path_norm,
    _root_indices,
    _sha256_text,
    derive_diff_anchors,
)


_WRITE_NODES = frozenset({NodeType.ASSIGNMENT, NodeType.STATE_MUTATION})
_SOURCE_SUFFIXES = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"})
_MAX_NEAREST_DISTANCE = 3


def _point(node: Any, field: str) -> Tuple[int, int]:
    value = getattr(getattr(node, "ast_node", None), field, None)
    if value is None:
        return (int(getattr(node, "line_num", 0) or 0) - 1, 0)
    try:
        return (int(value[0]), int(value[1]))
    except (IndexError, TypeError, ValueError):
        return (int(getattr(node, "line_num", 0) or 0) - 1, 0)


def _span(node: Any) -> Tuple[int, int, int, int]:
    start_line, start_col = _point(node, "start_point")
    end_line, end_col = _point(node, "end_point")
    return (start_line + 1, start_col, end_line + 1, end_col)


def _span_key(source_sha256: str, node: Any) -> str:
    start_line, start_col, end_line, end_col = _span(node)
    return ":".join(
        (
            str(source_sha256),
            str(start_line),
            str(start_col),
            str(end_line),
            str(end_col),
            str(getattr(node, "scope_qualname", "")),
            str(getattr(node, "node_type", "")),
        )
    )


def _dedupe_nodes(nodes: Iterable[Any]) -> Tuple[Any, ...]:
    by_id: Dict[int, Any] = {}
    for node in nodes:
        try:
            by_id[int(getattr(node, "node_id", -1))] = node
        except (TypeError, ValueError):
            continue
    return tuple(
        sorted(
            by_id.values(),
            key=lambda node: (
                int(getattr(node, "line_num", 0) or 0),
                int(getattr(node, "node_id", -1)),
            ),
        )
    )


def _side_anchor_nodes(graph: Any, start: int, end: int) -> Tuple[Any, ...]:
    """Map a changed coordinate to native nodes without using a label.

    Exact line matches are preferred.  For fixed-side insertions, the changed
    code has no vulnerable-side node, so a small nearest-line fallback is used.
    Function definitions are not accepted merely because their full AST span
    contains an inserted line; this avoids turning an entire function into a
    false anchor.
    """

    start = max(1, int(start))
    end = max(start, int(end))
    changed_lines = set(range(start, end + 1))
    exact: List[Any] = []
    for line in sorted(changed_lines):
        exact.extend(_nodes_at_line(graph, line))
    exact_nodes = _dedupe_nodes(exact)
    if exact_nodes:
        return exact_nodes

    nearest: List[Tuple[int, int, Any]] = []
    for node in tuple(getattr(graph, "nodes", {}).values()):
        line = int(getattr(node, "line_num", 0) or 0)
        distance = min(abs(line - value) for value in changed_lines)
        if distance > _MAX_NEAREST_DISTANCE:
            continue
        if getattr(node, "node_type", None) == NodeType.FUNCTION_DEF:
            continue
        nearest.append((distance, int(getattr(node, "node_id", -1)), node))
    nearest.sort(key=lambda row: (row[0], row[1]))
    return _dedupe_nodes(row[2] for row in nearest[:8])


def _anchor_evidence(
    graph: Any,
    anchors: Sequence[DiffAnchor],
    *,
    side: str,
) -> Dict[int, Tuple[Any, ...]]:
    result: Dict[int, Tuple[Any, ...]] = {}
    for anchor in anchors:
        if side == "vulnerable":
            result[int(anchor.hunk_index)] = _side_anchor_nodes(
                graph, anchor.vulnerable_start, anchor.vulnerable_end
            )
        else:
            result[int(anchor.hunk_index)] = _side_anchor_nodes(
                graph, anchor.fixed_start, anchor.fixed_end
            )
    return result


def _function_lookup(graph: Any, key: str) -> Optional[Any]:
    function_nodes = dict(getattr(graph, "function_nodes", {}) or {})
    target_id = function_nodes.get(str(key))
    if target_id is None:
        target_id = function_nodes.get(str(key).rsplit(".", 1)[-1])
    if target_id is None:
        return None
    target = getattr(graph, "nodes", {}).get(int(target_id))
    if target is None or getattr(target, "node_type", None) != NodeType.FUNCTION_DEF:
        return None
    return target


def _call_target_signatures(graph: Any, node: Any) -> Set[str]:
    signatures: Set[str] = set()
    for call in tuple(getattr(node, "calls", ()) or ()):
        text = str(call)
        target = _function_lookup(graph, text)
        if target is None:
            continue
        scope = str(getattr(target, "scope_qualname", ""))
        if scope:
            signatures.add(scope)
            signatures.add(scope.rsplit(".", 1)[-1])
        signatures.add(text.rsplit(".", 1)[-1])
    return signatures


def _changed_function_signatures(
    graph: Any,
    evidence: Mapping[int, Sequence[Any]],
) -> Set[str]:
    signatures: Set[str] = set()
    function_nodes = dict(getattr(graph, "function_nodes", {}) or {})
    for nodes in evidence.values():
        for node in nodes:
            scope = str(getattr(node, "scope_qualname", ""))
            if scope:
                signatures.add(scope)
                signatures.add(scope.rsplit(".", 1)[-1])
            node_id = int(getattr(node, "node_id", -1))
            for name, target_id in function_nodes.items():
                if int(target_id) == node_id:
                    signatures.add(str(name))
                    signatures.add(str(name).rsplit(".", 1)[-1])
    return signatures


def _direct_relation(
    graph: Any,
    candidate: Any,
    evidence: Mapping[int, Sequence[Any]],
) -> Tuple[bool, bool, Optional[int], Optional[int]]:
    candidate_scope = str(getattr(candidate, "scope_qualname", ""))
    best: Optional[Tuple[int, int, int, int]] = None
    best_hunk: Optional[int] = None
    best_distance: Optional[int] = None
    for hunk_index, nodes in evidence.items():
        for anchor_node in nodes:
            if str(getattr(anchor_node, "scope_qualname", "")) != candidate_scope:
                continue
            anchor_id = int(getattr(anchor_node, "node_id", -1))
            candidate_id = int(getattr(candidate, "node_id", -1))
            reachable = bool(
                anchor_id == candidate_id
                or graph.is_reachable(anchor_id, candidate_id)
            )
            dominates = bool(graph.dominates(anchor_id, candidate_id))
            if not reachable and not dominates:
                continue
            distance = abs(
                int(getattr(candidate, "line_num", 0) or 0)
                - int(getattr(anchor_node, "line_num", 0) or 0)
            )
            key = (
                int(dominates),
                int(reachable),
                -distance,
                -int(hunk_index),
            )
            if best is None or key > best:
                best = key
                best_hunk = int(hunk_index)
                best_distance = distance
    return bool(best and best[1] > 0), bool(best and best[0] > 0), best_hunk, best_distance


def _cross_scope_relation(
    graph: Any,
    candidate: Any,
    changed_signatures: Set[str],
) -> Tuple[bool, Optional[int], Tuple[str, ...]]:
    """Find a bounded caller -> changed-helper relation.

    The call target is resolved from the native function table, not from a
    package name, root marker, fixed guard marker, or evaluator answer.
    """

    candidate_scope = str(getattr(candidate, "scope_qualname", ""))
    candidate_line = int(getattr(candidate, "line_num", 0) or 0)
    best: Optional[Tuple[int, int]] = None
    best_line: Optional[int] = None
    names: Set[str] = set()
    for node in tuple(getattr(graph, "nodes", {}).values()):
        if str(getattr(node, "scope_qualname", "")) != candidate_scope:
            continue
        targets = _call_target_signatures(graph, node)
        matched = sorted(targets.intersection(changed_signatures))
        if not matched:
            continue
        call_line = int(getattr(node, "line_num", 0) or 0)
        # A returned helper can only affect a later write in this conservative
        # projection.  This keeps a call in an unrelated suffix from linking
        # every earlier write in the function.
        if candidate_line < call_line:
            continue
        distance = candidate_line - call_line
        key = (-distance, -call_line)
        if best is None or key > best:
            best = key
            best_line = call_line
            names = set(matched)
    return bool(best), best_line, tuple(sorted(names))


def _write_role(node: Any, graph: Any) -> str:
    if getattr(node, "node_type", None) not in _WRITE_NODES:
        return "non_write"
    raw = str(getattr(node, "raw_code", "")).strip()
    if raw.endswith("= {};") or raw.endswith("= {}"):
        return "container_initialization"
    for guard_id, branch in tuple(getattr(node, "control_dependencies", ()) or ()):
        guard = getattr(graph, "nodes", {}).get(int(guard_id))
        fact = getattr(guard, "semantic_fact", {}) or {}
        for comparison in tuple(fact.get("comparisons", ()) or ()):
            expression = str(comparison.get("expression", ""))
            literal = str(comparison.get("literal", ""))
            if branch == "true" and (
                "length" in expression
                or "last" in expression.lower()
                or "end" in expression.lower()
                or "length" in literal
            ):
                return "loop_terminal_write"
    return "value_write"


def _candidate_descriptor(
    graph: Any,
    fixed_graph: Any,
    actual_line: int,
    index: int,
    vulnerable_evidence: Mapping[int, Sequence[Any]],
    fixed_evidence: Mapping[int, Sequence[Any]],
    changed_signatures: Set[str],
    source_sha256: str,
) -> Dict[str, Any]:
    nodes = _nodes_at_line(graph, int(actual_line))
    if not nodes:
        return {
            "index": int(index),
            "source_line": int(actual_line),
            "native_node_count": 0,
            "native_scope": "",
            "span_key": "",
            "native_node_type": "",
            "write_role": "missing",
            "diff_reachable": False,
            "diff_dominates": False,
            "cross_scope_relation": False,
            "cross_scope_call_line": None,
            "cross_scope_call_targets": [],
            "best_hunk": None,
            "best_line_distance": None,
            "score": -1.0,
        }

    rows: List[Dict[str, Any]] = []
    for node in nodes:
        direct_reachable, direct_dominates, hunk, distance = _direct_relation(
            graph, node, vulnerable_evidence
        )
        cross, call_line, call_targets = _cross_scope_relation(
            graph, node, changed_signatures
        )
        role = _write_role(node, graph)
        dynamic_write = bool(
            getattr(node, "node_type", None) in _WRITE_NODES
            and "[" in str(getattr(node, "raw_code", ""))
        )
        score = 0.0
        score += 7.0 * float(direct_dominates)
        score += 4.0 * float(direct_reachable)
        score += 4.0 * float(cross)
        score += 1.0 * float(role == "loop_terminal_write")
        score += 0.35 * float(dynamic_write)
        score -= 0.01 * float(distance or 0)
        rows.append(
            {
                "node": node,
                "direct_reachable": direct_reachable,
                "direct_dominates": direct_dominates,
                "cross_scope_relation": cross,
                "cross_scope_call_line": call_line,
                "cross_scope_call_targets": list(call_targets),
                "write_role": role,
                "dynamic_write": dynamic_write,
                "best_hunk": hunk,
                "best_line_distance": distance,
                "score": score,
            }
        )
    selected = max(
        rows,
        key=lambda row: (
            float(row["score"]),
            int(row["direct_dominates"]),
            int(row["cross_scope_relation"]),
            -int(row["best_line_distance"] or 10**6),
            -int(getattr(row["node"], "node_id", -1)),
        ),
    )
    node = selected["node"]
    return {
        "index": int(index),
        "source_line": int(actual_line),
        "native_node_count": len(nodes),
        "native_scope": str(getattr(node, "scope_qualname", "")),
        "span_key": _span_key(source_sha256, node),
        "span": {
            "start_line": _span(node)[0],
            "start_col": _span(node)[1],
            "end_line": _span(node)[2],
            "end_col": _span(node)[3],
        },
        "native_node_type": str(getattr(node, "node_type", "")),
        "write_role": str(selected["write_role"]),
        "dynamic_write": bool(selected["dynamic_write"]),
        "diff_reachable": bool(selected["direct_reachable"]),
        "diff_dominates": bool(selected["direct_dominates"]),
        "cross_scope_relation": bool(selected["cross_scope_relation"]),
        "cross_scope_call_line": selected["cross_scope_call_line"],
        "cross_scope_call_targets": selected["cross_scope_call_targets"],
        "best_hunk": selected["best_hunk"],
        "best_line_distance": selected["best_line_distance"],
        "score": round(float(selected["score"]), 6),
    }


def project_source_span_bridge(item: Any) -> Dict[str, Any]:
    """Build the PG-466 two-sided span/call-return projection for one case."""

    spec = item.case.spec
    version = str(item.case.version)
    source_path = spec.source_path(version).resolve()
    if source_path.suffix.lower() not in _SOURCE_SUFFIXES:
        raise ValueError(f"unsupported source suffix: {source_path}")
    source = spec.source_text(version)
    fixed = spec.source_text(spec.fixed_version)
    anchors = derive_diff_anchors(source, fixed)
    graph = JavaScriptCPGBuilder(
        source,
        file_path=str(source_path).replace("\\", "/"),
        language="typescript" if source_path.suffix.lower() in {".ts", ".tsx"} else "javascript",
        start_node_id=0,
    ).build()
    fixed_graph = JavaScriptCPGBuilder(
        fixed,
        file_path=str(source_path).replace("\\", "/"),
        language="typescript" if source_path.suffix.lower() in {".ts", ".tsx"} else "javascript",
        start_node_id=0,
    ).build()
    vulnerable_evidence = _anchor_evidence(graph, anchors, side="vulnerable")
    fixed_evidence = _anchor_evidence(fixed_graph, anchors, side="fixed")
    changed_signatures = _changed_function_signatures(graph, vulnerable_evidence)
    changed_signatures.update(_changed_function_signatures(fixed_graph, fixed_evidence))

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    root_path_norm = _path_norm(source_path)
    candidate_rows: List[Dict[str, Any]] = []
    for index in _candidate_indices(item):
        record = records[index]
        actual_line = int(_actual_line(item, record))
        record_path = ""
        for unit in _units(item):
            if str(getattr(unit, "model_path", "")) == str(getattr(record, "file_path", "")):
                record_path = str(getattr(unit, "actual_source_path", ""))
                break
        if record_path and _path_norm(record_path) != root_path_norm:
            descriptor = {
                "index": int(index),
                "source_line": actual_line,
                "native_node_count": 0,
                "native_scope": "",
                "span_key": "",
                "native_node_type": "",
                "write_role": "foreign_file",
                "diff_reachable": False,
                "diff_dominates": False,
                "cross_scope_relation": False,
                "cross_scope_call_line": None,
                "cross_scope_call_targets": [],
                "best_hunk": None,
                "best_line_distance": None,
                "score": 0.0,
            }
        else:
            descriptor = _candidate_descriptor(
                graph,
                fixed_graph,
                actual_line,
                index,
                vulnerable_evidence,
                fixed_evidence,
                changed_signatures,
                _sha256_text(source),
            )
        candidate_rows.append(descriptor)

    anchor_rows: List[Dict[str, Any]] = []
    for anchor in anchors:
        vuln_nodes = vulnerable_evidence.get(int(anchor.hunk_index), ())
        fixed_nodes = fixed_evidence.get(int(anchor.hunk_index), ())
        anchor_rows.append(
            {
                "hunk_index": int(anchor.hunk_index),
                "tag": str(anchor.tag),
                "vulnerable_start": int(anchor.vulnerable_start),
                "vulnerable_end": int(anchor.vulnerable_end),
                "fixed_start": int(anchor.fixed_start),
                "fixed_end": int(anchor.fixed_end),
                "vulnerable_native_count": len(vuln_nodes),
                "fixed_native_count": len(fixed_nodes),
                "mapped": bool(vuln_nodes or fixed_nodes),
                "mapping_side": (
                    "both" if vuln_nodes and fixed_nodes else "vulnerable" if vuln_nodes else "fixed" if fixed_nodes else "none"
                ),
                "vulnerable_scopes": sorted({str(getattr(node, "scope_qualname", "")) for node in vuln_nodes}),
                "fixed_scopes": sorted({str(getattr(node, "scope_qualname", "")) for node in fixed_nodes}),
            }
        )
    return {
        "source_sha256": _sha256_text(source),
        "fixed_source_sha256": _sha256_text(fixed),
        "source_line_count": len(source.splitlines()),
        "fixed_line_count": len(fixed.splitlines()),
        "native_node_count": len(getattr(graph, "nodes", {})),
        "fixed_native_node_count": len(getattr(fixed_graph, "nodes", {})),
        "native_function_count": len(getattr(graph, "function_nodes", {})),
        "fixed_function_count": len(getattr(fixed_graph, "function_nodes", {})),
        "diff_anchor_count": len(anchors),
        "diff_anchor_mapped_count": sum(int(bool(row["mapped"])) for row in anchor_rows),
        "diff_anchor_mapping_rate": sum(int(bool(row["mapped"])) for row in anchor_rows) / max(len(anchor_rows), 1),
        "changed_function_signature_count": len(changed_signatures),
        "anchors": anchor_rows,
        "candidates": candidate_rows,
        "projection_contract": {
            "two_sided_source_diff_coordinates": True,
            "fixed_side_used_only_for_evaluator_projection": True,
            "root_marker_used": False,
            "fixed_guard_marker_used": False,
            "labels_used": False,
            "runtime_answers_used": False,
            "candidate_pool_rows_added": 0,
            "candidate_pool_rows_removed": 0,
        },
    }


def rank_source_span_bridge_case(item: Any, projection: Mapping[str, Any]) -> Dict[str, Any]:
    candidates = [dict(row) for row in tuple(projection.get("candidates", ()) or ())]
    candidates.sort(
        key=lambda row: (
            -float(row.get("score", 0.0) or 0.0),
            int(row.get("source_line", 0) or 0),
            str(row.get("span_key", "")),
            int(row.get("index", 0) or 0),
        )
    )
    root_indices = _root_indices(item)
    root = root_indices[0] if len(root_indices) == 1 else None
    lookup = {int(row.get("index", -1)): row for row in candidates}
    root_row = lookup.get(int(root)) if root is not None else None
    relation_rows = [
        row
        for row in candidates
        if bool(row.get("diff_reachable"))
        or bool(row.get("diff_dominates"))
        or bool(row.get("cross_scope_relation"))
    ]
    relation_keys = {str(row.get("span_key", "")) for row in relation_rows}
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in candidates:
        grouped.setdefault(str(row.get("span_key", "")), []).append(row)
    grouped_rows = [
        {
            "span_key": key,
            "source_line": min(int(value.get("source_line", 0) or 0) for value in values),
            "native_scope": str(values[0].get("native_scope", "")),
            "record_count": len(values),
            "score": max(float(value.get("score", 0.0) or 0.0) for value in values),
            "related": any(
                bool(value.get("diff_reachable"))
                or bool(value.get("diff_dominates"))
                or bool(value.get("cross_scope_relation"))
                for value in values
            ),
            "indices": sorted(int(value.get("index", -1)) for value in values),
        }
        for key, values in grouped.items()
        if key
    ]
    grouped_rows.sort(
        key=lambda row: (
            -float(row.get("score", 0.0) or 0.0),
            int(row.get("source_line", 0) or 0),
            str(row.get("span_key", "")),
        )
    )
    root_group = None
    if root_row is not None:
        root_group = next(
            (row for row in grouped_rows if int(root) in row.get("indices", [])),
            None,
        )
    root_relation = bool(
        root_row
        and (
            root_row.get("diff_reachable")
            or root_row.get("diff_dominates")
            or root_row.get("cross_scope_relation")
        )
    )
    root_group_rank = (
        next((index + 1 for index, row in enumerate(grouped_rows) if row is root_group), 0)
        if root_group is not None
        else 0
    )
    return {
        "case_id": str(item.case.case_id),
        "package": str(item.case.spec.name),
        "candidate_count": len(candidates),
        "root_index": root,
        "root_in_candidate_pool": bool(root is not None and root in lookup),
        "root_in_causal_relation": root_relation,
        "root_top1": bool(root is not None and candidates and int(candidates[0].get("index", -1)) == int(root)),
        "root_top5": bool(root is not None and any(int(row.get("index", -1)) == int(root) for row in candidates[:5])),
        "root_rank": next((index + 1 for index, row in enumerate(candidates) if int(row.get("index", -1)) == int(root)), None),
        "relation_candidate_count": len(relation_rows),
        "relation_span_unique": len(relation_keys) == 1,
        "group_count": len(grouped_rows),
        "duplicate_record_count": len(candidates) - len(grouped_rows),
        "grouped_root_top1": bool(root_group is not None and root_group_rank == 1),
        "grouped_root_top5": bool(root_group is not None and root_group_rank <= 5),
        "grouped_root_rank": int(root_group_rank) if root_group is not None else None,
        "grouped_relation_span_count": sum(int(bool(row.get("related"))) for row in grouped_rows),
        "grouped_relation_unique": sum(int(bool(row.get("related"))) for row in grouped_rows) == 1,
        "root_descriptor": dict(root_row or {}),
        "ranked_candidates": candidates[:10],
        "ranked_spans": grouped_rows[:10],
        "diff_anchor_count": int(projection.get("diff_anchor_count", 0) or 0),
        "diff_anchor_mapping_rate": float(projection.get("diff_anchor_mapping_rate", 0.0) or 0.0),
    }


__all__ = [
    "project_source_span_bridge",
    "rank_source_span_bridge_case",
]
