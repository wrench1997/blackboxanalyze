"""Label-free causal-region projection for JavaScript localization.

PG-460 repaired callback reachability, but the learner still receives one
line at a time.  This module tests a more faithful source unit: a lexical
function/callback region together with its resolved callback parents, direct
callees and source-derived effect evidence.  Region construction never reads
root labels, fixed guards, package advisories or runtime answers.  Those
values are accepted only by the outer evaluator to measure identifiability.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from app.effect_provenance_features import (
    _static_nodes_containing_line,
    _units,
)
from app.semantic_unit_audit import semantic_unit_score


def _record_path(item: Any, record: Any) -> str:
    for unit in _units(item):
        if str(getattr(unit, "model_path", "")) == str(getattr(record, "file_path", "")):
            return str(getattr(unit, "actual_source_path", "")).replace("\\", "/").casefold()
    return ""


def _innermost_static_node(item: Any, record: Any) -> Any:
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


def _reverse_callback_closure(graph: Any, node_id: int) -> Tuple[int, ...]:
    """Return bounded callback ancestors using only explicit callback edges."""

    reverse: Dict[int, List[int]] = defaultdict(list)
    for source, target in tuple(getattr(graph, "callback_edges", ()) or ()):
        reverse[int(target)].append(int(source))
    seen = set()
    queue: deque[int] = deque([int(node_id)])
    while queue and len(seen) < 8:
        current = queue.popleft()
        for parent in sorted(reverse.get(current, ())):
            if parent in seen:
                continue
            seen.add(parent)
            queue.append(parent)
    return tuple(sorted(seen))


def _callback_children(graph: Any, node_id: int) -> Tuple[int, ...]:
    return tuple(
        sorted(
            int(target)
            for source, target in tuple(getattr(graph, "callback_edges", ()) or ())
            if int(source) == int(node_id)
        )
    )


def _effect_kind(effect_row: Sequence[float]) -> str:
    if len(effect_row) >= 16 and float(effect_row[3]) > 0.5 and (
        float(effect_row[13]) > 0.5 or float(effect_row[14]) > 0.5
    ):
        return "write_to_effectful_callee"
    if len(effect_row) >= 4 and float(effect_row[3]) > 0.5:
        return "write_with_call"
    if len(effect_row) >= 2 and float(effect_row[1]) > 0.5:
        return "dynamic_write"
    if len(effect_row) >= 9 and float(effect_row[8]) > 0.5:
        return "effect_statement"
    return "other"


def causal_region_descriptor(item: Any, index: int, effect_row: Sequence[float]) -> Dict[str, Any]:
    """Build one source-derived descriptor without consulting any label."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    record = records[int(index)]
    graph = getattr(getattr(item, "base", None), "static_graph", None)
    node = _innermost_static_node(item, record)
    node_id = int(getattr(node, "node_id", -1)) if node is not None else -1
    callback_ancestors = _reverse_callback_closure(graph, node_id) if graph is not None and node_id >= 0 else ()
    callback_children = _callback_children(graph, node_id) if graph is not None and node_id >= 0 else ()
    direct_callees = tuple(sorted(int(value) for value in (getattr(node, "direct_callees", ()) or ()))) if node is not None else ()
    return {
        "source_path": _record_path(item, record),
        "region_node_id": node_id,
        "region_name": str(getattr(node, "name", "")) if node is not None else "",
        "region_depth": int(getattr(node, "depth", 0)) if node is not None else 0,
        "callback_ancestors": callback_ancestors,
        "callback_children": callback_children,
        "direct_callees": direct_callees,
        "entry_distance": getattr(node, "entry_distance", None) if node is not None else None,
        "boundary_distance": getattr(node, "boundary_distance", None) if node is not None else None,
        "reaches_boundary": bool(getattr(node, "reaches_boundary", False)) if node is not None else False,
        "effect_kind": _effect_kind(effect_row),
        "effect_score": round(float(semantic_unit_score(effect_row)), 6),
        "observed_effectful_callee": bool(len(effect_row) >= 15 and float(effect_row[14]) > 0.5),
        "effectful_callee": bool(len(effect_row) >= 14 and float(effect_row[13]) > 0.5),
    }


def project_causal_regions(item: Any, effect_features: Any) -> Dict[str, Any]:
    """Project candidates into lexical causal regions using source facts only."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    candidates = [
        int(index)
        for index, record in enumerate(records)
        if bool(getattr(record, "is_dependency", False))
        and bool(getattr(record, "property_write_candidate", False))
    ]
    descriptors = {
        index: causal_region_descriptor(item, index, effect_features[index].tolist())
        for index in candidates
    }
    groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for index, descriptor in descriptors.items():
        groups[(str(descriptor["source_path"]), int(descriptor["region_node_id"]))].append(index)
    regions: List[Dict[str, Any]] = []
    index_to_region: Dict[int, int] = {}
    for region_id, (key, indices) in enumerate(sorted(groups.items(), key=lambda pair: pair[0])):
        ordered = sorted(indices)
        for index in ordered:
            index_to_region[index] = region_id
        member_scores = [float(descriptors[index]["effect_score"]) for index in ordered]
        representative = descriptors[ordered[0]]
        regions.append({
            "region_id": region_id,
            "source_path": str(key[0]),
            "region_node_id": int(key[1]),
            "region_name": representative["region_name"],
            "candidate_indices": ordered,
            "candidate_count": len(ordered),
            "max_effect_score": round(max(member_scores or [0.0]), 6),
            "observed_effectful_callee": any(descriptors[index]["observed_effectful_callee"] for index in ordered),
            "effectful_callee": any(descriptors[index]["effectful_callee"] for index in ordered),
            "callback_ancestor_count": len(representative["callback_ancestors"]),
            "callback_child_count": len(representative["callback_children"]),
            "reaches_boundary": bool(representative["reaches_boundary"]),
        })
    return {
        "candidate_indices": candidates,
        "descriptors": descriptors,
        "regions": regions,
        "index_to_region": index_to_region,
    }


def audit_region_identifiability(items: Sequence[Any], effect_features_by_case: Mapping[str, Any]) -> Dict[str, Any]:
    """Measure region and line identifiability; labels are measurement-only."""

    rows: List[Dict[str, Any]] = []
    for item in items:
        if str(getattr(getattr(item, "case", None), "variant", "")) != "vulnerable_reachable":
            continue
        case = getattr(item, "case", None)
        case_id = str(getattr(case, "case_id", ""))
        features = effect_features_by_case[case_id]
        root_positions = [
            int(index)
            for index, value in enumerate(getattr(getattr(item, "base", None), "root_labels", ()).tolist())
            if float(value) > 0.5
        ]
        projection = project_causal_regions(item, features)
        candidates = projection["candidate_indices"]
        valid = len(root_positions) == 1 and root_positions[0] in candidates and bool(projection["regions"])
        if not valid:
            rows.append({
                "case_id": case_id,
                "package": str(getattr(getattr(case, "spec", None), "name", "")),
                "candidate_count": len(candidates),
                "region_count": len(projection["regions"]),
                "root_in_candidate_pool": bool(root_positions and root_positions[0] in candidates),
                "semantic_audit_valid": False,
            })
            continue
        root = root_positions[0]
        root_region_id = int(projection["index_to_region"][root])
        region_scores = [float(region["max_effect_score"]) for region in projection["regions"]]
        region_ranked = sorted(
            range(len(projection["regions"])),
            key=lambda region_id: (region_scores[region_id], -region_id),
            reverse=True,
        )
        root_region = projection["regions"][root_region_id]
        member_scores = {
            index: float(projection["descriptors"][index]["effect_score"])
            for index in root_region["candidate_indices"]
        }
        line_ranked = sorted(member_scores, key=lambda index: (member_scores[index], -index), reverse=True)
        rows.append({
            "case_id": case_id,
            "package": str(getattr(getattr(case, "spec", None), "name", "")),
            "candidate_count": len(candidates),
            "region_count": len(projection["regions"]),
            "root_in_candidate_pool": True,
            "semantic_audit_valid": True,
            "root_region_id": root_region_id,
            "root_region_candidate_count": int(root_region["candidate_count"]),
            "root_region_unique": int(root_region["candidate_count"]) == 1,
            "region_root_top1": bool(region_ranked and region_ranked[0] == root_region_id),
            "region_root_top5": bool(root_region_id in region_ranked[:5]),
            "line_root_top1_within_region": bool(line_ranked and line_ranked[0] == root),
            "line_root_top5_within_region": bool(root in line_ranked[:5]),
            "root_region_max_effect_score": round(float(root_region["max_effect_score"]), 6),
            "root_line_effect_score": round(float(member_scores[root]), 6),
            "root_region_descriptor": {
                key: value
                for key, value in root_region.items()
                if key not in {"candidate_indices"}
            },
            "regions": [
                {
                    key: value
                    for key, value in region.items()
                    if key not in {"candidate_indices"}
                }
                for region in projection["regions"]
            ],
        })
    valid_rows = [row for row in rows if row.get("semantic_audit_valid")]
    return {
        "case_count": len(rows),
        "scored_case_count": len(valid_rows),
        "candidate_pool_recall": sum(int(row.get("root_in_candidate_pool", False)) for row in rows) / max(len(rows), 1),
        "region_root_top1": sum(int(row.get("region_root_top1", False)) for row in valid_rows) / max(len(valid_rows), 1),
        "region_root_top5": sum(int(row.get("region_root_top5", False)) for row in valid_rows) / max(len(valid_rows), 1),
        "line_root_top1_within_region": sum(int(row.get("line_root_top1_within_region", False)) for row in valid_rows) / max(len(valid_rows), 1),
        "line_root_top5_within_region": sum(int(row.get("line_root_top5_within_region", False)) for row in valid_rows) / max(len(valid_rows), 1),
        "root_region_unique_rate": sum(int(row.get("root_region_unique", False)) for row in valid_rows) / max(len(valid_rows), 1),
        "callback_region_case_rate": sum(
            int(int(dict(row.get("root_region_descriptor") or {}).get("callback_ancestor_count", 0)) > 0)
            for row in valid_rows
        ) / max(len(valid_rows), 1),
        "rows": rows,
        "construction_contract": {
            "labels_used_to_construct_regions": False,
            "runtime_answer_used_to_construct_regions": False,
            "package_advisory_used_to_construct_regions": False,
            "region_key": "source_path + resolved innermost static function node",
            "callback_relation": "explicit static callback edge closure",
            "line_refinement": "fixed source-derived effect score within selected region",
        },
    }


__all__ = [
    "audit_region_identifiability",
    "causal_region_descriptor",
    "project_causal_regions",
]
