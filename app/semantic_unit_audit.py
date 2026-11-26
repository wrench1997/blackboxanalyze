"""Evaluator-side semantic-unit diagnostics for source-local JS candidates.

The ranker currently supervises individual dynamic-write lines.  A nested
callback vulnerability can instead be a source-derived bundle: a computed
write whose RHS resolves to an effectful callee on the observed path.  This
module measures whether that distinction is present in the existing feature
block and whether candidate construction collapses it.  It never changes
model context and never reads evaluator answers while constructing a unit.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from app.effect_provenance_features import (
    _line_parts,
    _static_graph,
    _static_nodes_containing_line,
    _units,
)


SEMANTIC_SCORE_WEIGHTS: Mapping[str, float] = {
    "rhs_call_effect": 2.0,
    "rhs_call_on_observed_path": 3.0,
    "resolved_call_result": 2.0,
    "call_to_effectful_callee": 3.0,
    "call_to_observed_effectful_callee": 4.0,
    "callee_effect_proximity": 1.0,
    "dynamic_key_effect": 0.5,
    "observed_effect_path": 0.5,
    "guard_controls_effect": -0.25,
}


def _actual_source_path(item: Any, record: Any) -> str:
    for unit in _units(item):
        if str(getattr(unit, "model_path", "")) == str(getattr(record, "file_path", "")):
            return str(getattr(unit, "actual_source_path", "")).replace("\\", "/").casefold()
    return ""


def _innermost_node(item: Any, record: Any) -> Any:
    nodes = list(_static_nodes_containing_line(item, record))
    if not nodes:
        return None
    return min(
        nodes,
        key=lambda node: (
            int(getattr(node, "end_line", 0)) - int(getattr(node, "start_line", 0)),
            int(getattr(node, "node_id", -1)),
        ),
    )


def _callee_ids(item: Any, record: Any) -> Tuple[int, ...]:
    graph = _static_graph(item)
    node = _innermost_node(item, record)
    if graph is None or node is None:
        return ()
    _direct, _receiver, _key, calls = _line_parts(str(getattr(record, "raw_code", "")))
    names = {str(value).split(".")[-1] for value in calls}
    return tuple(
        sorted(
            int(target)
            for target in tuple(getattr(node, "direct_callees", ()) or ())
            if 0 <= int(target) < len(getattr(graph, "nodes", ()))
            and str(getattr(graph.nodes[int(target)], "name", "")) in names
        )
    )


def semantic_unit_descriptor(item: Any, index: int, effect_row: Sequence[float]) -> Tuple[Any, ...]:
    """Return a label-free, source-derived semantic-unit descriptor."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    record = records[int(index)]
    node = _innermost_node(item, record)
    callee_ids = _callee_ids(item, record)
    rhs_call = bool(float(effect_row[3]) > 0.5)
    callee_effect = bool(float(effect_row[13]) > 0.5)
    observed_callee = bool(float(effect_row[14]) > 0.5)
    if rhs_call and (callee_effect or observed_callee):
        kind = "write_to_effectful_callee"
    elif rhs_call:
        kind = "write_with_call"
    elif float(effect_row[1]) > 0.5:
        kind = "dynamic_write"
    elif float(effect_row[8]) > 0.5:
        kind = "effect_statement"
    else:
        kind = "other"
    return (
        _actual_source_path(item, record),
        int(getattr(node, "node_id", -1)) if node is not None else -1,
        kind,
        callee_ids,
    )


def semantic_unit_fingerprint(descriptor: Sequence[Any]) -> str:
    encoded = repr(tuple(descriptor)).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def semantic_unit_score(effect_row: Sequence[float]) -> float:
    """Score a row using a fixed, pre-registered causal-unit rubric.

    The weights are a diagnostic rubric, not fitted parameters.  They only
    test whether existing source-derived evidence can order a call-to-effect
    bundle above an ordinary dynamic write.
    """

    names = (
        "effect_candidate",
        "dynamic_key_effect",
        "dynamic_value_flow",
        "rhs_call_effect",
        "rhs_call_on_observed_path",
        "resolved_call_result",
        "dfg_key_source",
        "dfg_value_source",
        "effect_node",
        "guard_controls_effect",
        "unguarded_effect",
        "observed_effect_path",
        "nonconstant_effect",
        "call_to_effectful_callee",
        "call_to_observed_effectful_callee",
        "callee_effect_proximity",
    )
    return float(
        sum(
            float(SEMANTIC_SCORE_WEIGHTS.get(name, 0.0)) * float(effect_row[position])
            for position, name in enumerate(names)
        )
    )


def audit_semantic_units(items: Sequence[Any], effect_features_by_case: Mapping[str, Any]) -> Dict[str, Any]:
    """Audit positive cases; labels are consumed only for measurement."""

    rows: List[Dict[str, Any]] = []
    for item in items:
        if str(getattr(getattr(item, "case", None), "variant", "")) != "vulnerable_reachable":
            continue
        case_id = str(getattr(getattr(item, "case", None), "case_id", ""))
        features = effect_features_by_case[case_id]
        records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
        root_positions = [
            int(index)
            for index, value in enumerate(getattr(getattr(item, "base", None), "root_labels", ()))
            if float(value) > 0.5
        ]
        candidates = [
            int(index)
            for index, record in enumerate(records)
            if bool(getattr(record, "is_dependency", False))
            and bool(getattr(record, "property_write_candidate", False))
        ]
        if len(root_positions) != 1 or not candidates or root_positions[0] not in candidates:
            rows.append(
                {
                    "case_id": case_id,
                    "package": str(getattr(getattr(item, "case", None).spec, "name", "")),
                    "candidate_count": len(candidates),
                    "root_in_candidate_pool": bool(root_positions and root_positions[0] in candidates),
                    "semantic_audit_valid": False,
                }
            )
            continue
        root = root_positions[0]
        descriptors = {
            index: semantic_unit_descriptor(item, index, features[index].tolist())
            for index in candidates
        }
        scored = sorted(
            (
                semantic_unit_score(features[index].tolist()),
                str(getattr(records[index], "file_path", "")),
                int(getattr(records[index], "line_num", 0)),
                index,
            )
            for index in candidates
        )
        ranked = [index for _score, _path, _line, index in reversed(scored)]
        root_score = semantic_unit_score(features[root].tolist())
        negative_scores = [semantic_unit_score(features[index].tolist()) for index in candidates if index != root]
        root_descriptor = descriptors[root]
        collision_count = sum(int(descriptors[index] == root_descriptor) for index in candidates if index != root)
        rows.append(
            {
                "case_id": case_id,
                "package": str(getattr(getattr(item, "case", None).spec, "name", "")),
                "candidate_count": len(candidates),
                "root_in_candidate_pool": True,
                "semantic_audit_valid": True,
                "root_effect_evidence_sum": round(float(sum(float(value) for value in features[root].tolist())), 6),
                "root_semantic_score": round(root_score, 6),
                "root_negative_margin": round(root_score - max(negative_scores or [0.0]), 6),
                "semantic_root_top1": bool(ranked and ranked[0] == root),
                "semantic_root_top5": bool(root in ranked[:5]),
                "root_unit_collision_count": collision_count,
                "root_unit_unique": collision_count == 0,
                "root_unit_fingerprint": semantic_unit_fingerprint(root_descriptor),
            }
        )
    valid = [row for row in rows if row.get("semantic_audit_valid")]
    return {
        "scored_case_count": len(valid),
        "case_count": len(rows),
        "candidate_pool_recall": sum(int(row.get("root_in_candidate_pool", False)) for row in rows) / max(len(rows), 1),
        "semantic_score_root_top1": sum(int(row.get("semantic_root_top1", False)) for row in valid) / max(len(valid), 1),
        "semantic_score_root_top5": sum(int(row.get("semantic_root_top5", False)) for row in valid) / max(len(valid), 1),
        "root_unit_unique_rate": sum(int(row.get("root_unit_unique", False)) for row in valid) / max(len(valid), 1),
        "positive_margin_rate": sum(int(float(row.get("root_negative_margin", 0.0)) > 0.0) for row in valid) / max(len(valid), 1),
        "rows": rows,
        "rubric": dict(SEMANTIC_SCORE_WEIGHTS),
    }


__all__ = [
    "SEMANTIC_SCORE_WEIGHTS",
    "audit_semantic_units",
    "semantic_unit_descriptor",
    "semantic_unit_fingerprint",
    "semantic_unit_score",
]
