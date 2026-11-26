"""Evaluator-only source-diff causal-chain diagnostics for PG-465.

The pinned vulnerable/fixed package pair is useful for a narrow audit: it can
show whether a changed guard or effect is connected by a real CFG path to the
candidate write that the existing ledger calls the root.  It is *not* an
inference feature for production code.  This module therefore never returns
source text, package metadata, fixed markers, labels, or runtime answers to a
model and never creates a candidate that was absent from the prepared case.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from app.cpg_engine.ast_dataflow import NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.effect_provenance_features import _actual_line, _units


_WRITE_NODES = frozenset({NodeType.ASSIGNMENT, NodeType.STATE_MUTATION})
_SOURCE_SUFFIXES = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"})


@dataclass(frozen=True)
class DiffAnchor:
    """One changed hunk represented only by vulnerable-side coordinates."""

    hunk_index: int
    tag: str
    vulnerable_start: int
    vulnerable_end: int
    fixed_start: int
    fixed_end: int
    source_lines: Tuple[int, ...]


def derive_diff_anchors(vulnerable: str, fixed: str) -> Tuple[DiffAnchor, ...]:
    """Derive changed-hunk anchors without consulting any root annotation."""

    vulnerable_lines = str(vulnerable).splitlines()
    fixed_lines = str(fixed).splitlines()
    matcher = difflib.SequenceMatcher(
        a=vulnerable_lines,
        b=fixed_lines,
        autojunk=False,
    )
    anchors: List[DiffAnchor] = []
    for hunk_index, (tag, i1, i2, j1, j2) in enumerate(matcher.get_opcodes()):
        if tag == "equal":
            continue
        # An insertion has no vulnerable-side line.  The first following
        # line is a coordinate anchor, not a fabricated vulnerability line.
        anchor = max(1, int(i1) + 1)
        if vulnerable_lines:
            anchor = min(anchor, len(vulnerable_lines))
        source_lines = tuple(range(int(i1) + 1, int(i2) + 1)) or (anchor,)
        anchors.append(
            DiffAnchor(
                hunk_index=int(hunk_index),
                tag=str(tag),
                vulnerable_start=anchor,
                vulnerable_end=max(int(i2), anchor),
                fixed_start=max(1, int(j1) + 1),
                fixed_end=max(int(j2), int(j1) + 1),
                source_lines=source_lines,
            )
        )
    return tuple(anchors)


def _path_norm(value: Any) -> str:
    return str(value or "").replace("\\", "/").casefold()


def _candidate_indices(item: Any) -> Tuple[int, ...]:
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    return tuple(
        int(index)
        for index, record in enumerate(records)
        if bool(getattr(record, "is_dependency", False))
        and bool(getattr(record, "property_write_candidate", False))
    )


def _root_indices(item: Any) -> Tuple[int, ...]:
    labels = getattr(getattr(item, "base", None), "root_labels", None)
    if labels is None:
        return ()
    return tuple(int(index) for index, value in enumerate(labels.tolist()) if float(value) > 0.5)


def _nodes_at_line(graph: Any, line: int) -> Tuple[Any, ...]:
    return tuple(
        sorted(
            (
                node
                for node in tuple(getattr(graph, "nodes", {}).values())
                if int(getattr(node, "line_num", -1)) == int(line)
            ),
            key=lambda node: int(getattr(node, "node_id", -1)),
        )
    )


def _shortest_path_length(graph: Any, source_id: int, target_id: int) -> Optional[int]:
    path = graph.shortest_cfg_path(int(source_id), int(target_id))
    if not path:
        return None
    return max(0, len(path) - 1)


def _anchor_nodes(graph: Any, anchor: DiffAnchor, scope: str) -> Tuple[Any, ...]:
    result: Dict[int, Any] = {}
    # Use changed lines and the insertion coordinate, but never a root or a
    # fixed guard marker.  Scope matching prevents a changed helper from
    # being treated as a guard for a sibling function.
    lines = set(anchor.source_lines)
    lines.add(int(anchor.vulnerable_start))
    for line in sorted(lines):
        for node in _nodes_at_line(graph, line):
            if str(getattr(node, "scope_qualname", "")) == str(scope):
                result[int(getattr(node, "node_id", -1))] = node
    return tuple(result[key] for key in sorted(result))


def _candidate_descriptor(
    graph: Any,
    actual_line: int,
    index: int,
    anchors: Sequence[DiffAnchor],
) -> Dict[str, Any]:
    line = int(actual_line)
    nodes = _nodes_at_line(graph, line)
    if not nodes:
        return {
            "index": int(index),
            "source_line": line,
            "native_node_count": 0,
            "native_scope": "",
            "dynamic_write": False,
            "diff_reachable": False,
            "diff_dominates": False,
            "best_hunk": None,
            "best_path_length": None,
            "best_line_distance": None,
            "score": -1.0,
        }

    best: Optional[Tuple[int, int, int, int, bool, bool]] = None
    selected_node: Optional[Any] = None
    for node in nodes:
        scope = str(getattr(node, "scope_qualname", ""))
        for anchor in anchors:
            for anchor_node in _anchor_nodes(graph, anchor, scope):
                reachable = bool(
                    int(getattr(anchor_node, "node_id", -1)) == int(getattr(node, "node_id", -2))
                    or graph.is_reachable(
                        int(getattr(anchor_node, "node_id", -1)),
                        int(getattr(node, "node_id", -1)),
                    )
                )
                dominates = bool(
                    graph.dominates(
                        int(getattr(anchor_node, "node_id", -1)),
                        int(getattr(node, "node_id", -1)),
                    )
                )
                if not reachable and not dominates:
                    continue
                path_length = _shortest_path_length(
                    graph,
                    int(getattr(anchor_node, "node_id", -1)),
                    int(getattr(node, "node_id", -1)),
                )
                path_key = int(path_length if path_length is not None else 10**6)
                line_distance = min(
                    abs(int(line) - int(value)) for value in anchor.source_lines
                )
                key = (
                    int(bool(dominates)),
                    -path_key,
                    -int(line_distance),
                    -int(anchor.hunk_index),
                    reachable,
                    dominates,
                )
                if best is None or key > best:
                    best = key
                    selected_node = node

    node = selected_node or nodes[0]
    dynamic_write = bool(
        getattr(node, "node_type", None) in _WRITE_NODES
        and "[" in str(getattr(node, "raw_code", ""))
    )
    if best is None:
        return {
            "index": int(index),
            "source_line": line,
            "native_node_count": len(nodes),
            "native_scope": str(getattr(node, "scope_qualname", "")),
            "native_node_type": str(getattr(node, "node_type", "")),
            "dynamic_write": dynamic_write,
            "diff_reachable": False,
            "diff_dominates": False,
            "best_hunk": None,
            "best_path_length": None,
            "best_line_distance": None,
            "score": 0.20 if dynamic_write else 0.0,
        }
    # This is deliberately a small diagnostic score, not a production rule.
    # It rewards a real changed->candidate CFG relation and prefers the
    # shorter relation only as a deterministic tie-breaker.
    path_length = int(-best[1]) if best[1] < 0 else 0
    line_distance = int(-best[2])
    score = 5.0 * float(best[5]) + 3.0 * float(best[4])
    score += 0.20 * float(dynamic_write)
    score -= 0.02 * float(path_length) + 0.005 * float(line_distance)
    best_hunk = int(-best[3])
    return {
        "index": int(index),
        "source_line": line,
        "native_node_count": len(nodes),
        "native_scope": str(getattr(node, "scope_qualname", "")),
        "native_node_type": str(getattr(node, "node_type", "")),
        "dynamic_write": dynamic_write,
        "diff_reachable": bool(best[3]),
        "diff_dominates": bool(best[4]),
        "best_hunk": best_hunk,
        "best_path_length": path_length,
        "best_line_distance": line_distance,
        "score": round(float(score), 6),
    }

def project_source_diff_chain(item: Any) -> Dict[str, Any]:
    """Project version-diff anchors and CFG relations for one prepared case."""

    spec = item.case.spec
    version = str(item.case.version)
    source_path = Path(spec.source_path(version)).resolve()
    source = spec.source_text(version)
    fixed = spec.source_text(spec.fixed_version)
    anchors = derive_diff_anchors(source, fixed)
    if source_path.suffix.lower() not in _SOURCE_SUFFIXES:
        raise ValueError(f"unsupported source suffix: {source_path}")
    builder = JavaScriptCPGBuilder(
        source,
        file_path=str(source_path).replace("\\", "/"),
        language="typescript" if source_path.suffix.lower() in {".ts", ".tsx"} else "javascript",
        start_node_id=0,
    )
    graph = builder.build()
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
                "dynamic_write": False,
                "diff_reachable": False,
                "diff_dominates": False,
                "best_hunk": None,
                "best_path_length": None,
                "best_line_distance": None,
                "score": 0.0,
            }
        else:
            descriptor = _candidate_descriptor(graph, actual_line, index, anchors)
        candidate_rows.append(descriptor)
    anchor_mapped_count = sum(
        int(
            any(
                bool(_nodes_at_line(graph, line))
                for line in set(anchor.source_lines) | {int(anchor.vulnerable_start)}
            )
        )
        for anchor in anchors
    )
    return {
        "source_sha256": _sha256_text(source),
        "fixed_source_sha256": _sha256_text(fixed),
        "source_line_count": len(source.splitlines()),
        "fixed_line_count": len(fixed.splitlines()),
        "native_node_count": len(getattr(graph, "nodes", {})),
        "native_function_count": len(getattr(graph, "function_nodes", {})),
        "diff_anchor_count": len(anchors),
        "diff_anchor_mapped_count": int(anchor_mapped_count),
        "diff_anchor_mapping_rate": float(anchor_mapped_count / max(len(anchors), 1)),
        "anchors": [
            {
                "hunk_index": int(anchor.hunk_index),
                "tag": anchor.tag,
                "vulnerable_start": int(anchor.vulnerable_start),
                "vulnerable_end": int(anchor.vulnerable_end),
                "fixed_start": int(anchor.fixed_start),
                "fixed_end": int(anchor.fixed_end),
                "source_line_count": len(anchor.source_lines),
            }
            for anchor in anchors
        ],
        "candidates": candidate_rows,
    }


def _sha256_text(value: str) -> str:
    import hashlib

    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def rank_diff_chain_case(item: Any, projection: Mapping[str, Any]) -> Dict[str, Any]:
    """Evaluate root reachability only after the source-only projection exists."""

    candidates = [dict(row) for row in tuple(projection.get("candidates", ()) or ())]
    candidates.sort(
        key=lambda row: (
            -float(row.get("score", 0.0) or 0.0),
            int(row.get("source_line", 0) or 0),
            int(row.get("index", 0) or 0),
        )
    )
    root_indices = _root_indices(item)
    root = root_indices[0] if len(root_indices) == 1 else None
    lookup = {int(row["index"]): row for row in candidates}
    root_row = lookup.get(int(root)) if root is not None else None
    causal = [
        row
        for row in candidates
        if bool(row.get("diff_reachable")) or bool(row.get("diff_dominates"))
    ]
    root_causal = bool(root_row and (root_row.get("diff_reachable") or root_row.get("diff_dominates")))
    causal_indices = {int(row["index"]) for row in causal}
    # The generic preparation layer may emit more than one evidence record
    # for the same stable source span (for example, duplicate windows or
    # overlapping semantic passes).  A product that reports a source line
    # must collapse these records before judging line-level localization.
    # The grouping key is source-observable and label-free; root is used only
    # below to measure the group result.
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for row in candidates:
        key = (int(row.get("source_line", 0) or 0), str(row.get("native_scope", "")))
        groups.setdefault(key, []).append(row)
    grouped = [
        {
            "source_line": int(key[0]),
            "native_scope": str(key[1]),
            "record_count": len(values),
            "score": max(float(value.get("score", 0.0) or 0.0) for value in values),
            "diff_reachable": any(bool(value.get("diff_reachable")) for value in values),
            "diff_dominates": any(bool(value.get("diff_dominates")) for value in values),
            "indices": sorted(int(value.get("index", -1)) for value in values),
        }
        for key, values in groups.items()
    ]
    grouped.sort(
        key=lambda row: (
            -float(row.get("score", 0.0) or 0.0),
            int(row.get("source_line", 0) or 0),
            str(row.get("native_scope", "")),
        )
    )
    root_group = None
    if root_row is not None:
        root_group_key = (
            int(root_row.get("source_line", 0) or 0),
            str(root_row.get("native_scope", "")),
        )
        root_group = next((row for row in grouped if (int(row["source_line"]), str(row["native_scope"])) == root_group_key), None)
    grouped_causal = [
        row for row in grouped if bool(row.get("diff_reachable")) or bool(row.get("diff_dominates"))
    ]
    grouped_root_rank = (
        next(
            (index + 1 for index, row in enumerate(grouped) if row is root_group),
            0,
        )
        if root_group is not None
        else 0
    )
    valid = bool(root is not None and root in lookup and candidates)
    return {
        "case_id": str(item.case.case_id),
        "package": str(item.case.spec.name),
        "candidate_count": len(candidates),
        "root_index": root,
        "root_in_candidate_pool": bool(root is not None and root in lookup),
        "root_in_diff_causal_pool": root_causal,
        "root_diff_reachable": bool(root_row and root_row.get("diff_reachable")),
        "root_diff_dominates": bool(root_row and root_row.get("diff_dominates")),
        "causal_candidate_count": len(causal),
        "causal_candidate_unique": len(causal) == 1,
        "root_rank": int(next((index + 1 for index, row in enumerate(candidates) if int(row["index"]) == int(root)), 0)) if valid else None,
        "root_top1": bool(valid and candidates and int(candidates[0]["index"]) == int(root)),
        "root_top5": bool(valid and any(int(row["index"]) == int(root) for row in candidates[:5])),
        "group_count": len(grouped),
        "duplicate_record_count": len(candidates) - len(grouped),
        "grouped_root_top1": bool(root_group is not None and grouped_root_rank == 1),
        "grouped_root_top5": bool(root_group is not None and grouped_root_rank <= 5),
        "grouped_root_rank": int(grouped_root_rank) if root_group is not None else None,
        "grouped_causal_candidate_count": len(grouped_causal),
        "grouped_causal_candidate_unique": len(grouped_causal) == 1,
        "grouped_root_in_causal_pool": bool(root_group and (root_group.get("diff_reachable") or root_group.get("diff_dominates"))),
        "diff_anchor_count": int(projection.get("diff_anchor_count", 0) or 0),
        "native_node_count": int(projection.get("native_node_count", 0) or 0),
        "root_descriptor": dict(root_row or {}),
        "ranked_candidates": candidates[:10],
        "causal_candidate_indices": sorted(causal_indices),
    }


__all__ = [
    "DiffAnchor",
    "derive_diff_anchors",
    "project_source_diff_chain",
    "rank_diff_chain_case",
]
