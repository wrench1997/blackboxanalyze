"""Evaluator-side causal spans for source-localization audits.

The historical package ledger stores one ``root_marker`` line per defect.  A
version fix can, however, add a guard before several downstream writes.  A
single exact line is then an overly narrow supervision target: a model may
select the first causally relevant write while the ledger points at the last
effect write.  This module derives a bounded *causal span* from the pinned
vulnerable/fixed source pair and the fixed guard hunk.

The span is evaluator-side metadata.  It is never serialized into model
context and is not used to create payloads, contact targets, or make a
production vulnerability claim.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class RepairHunk:
    """One vulnerable/fixed line-alignment hunk around the repair marker."""

    vulnerable_start: int
    vulnerable_end: int
    fixed_start: int
    fixed_end: int
    tag: str


@dataclass(frozen=True)
class CausalSpanTarget:
    """A bounded evaluator-side span for one vulnerable source function."""

    package: str
    root_line: int
    repair_anchor_line: int
    span_start: int
    span_end: int
    fixed_guard_line: int
    repair_hunk: RepairHunk
    rationale: str

    def contains(self, line: int) -> bool:
        return int(self.span_start) <= int(line) <= int(self.span_end)


def _find_line(source: str, marker: str) -> Optional[int]:
    for number, line in enumerate(str(source).splitlines(), start=1):
        if str(marker) in line:
            return number
    return None


def _hunks(vulnerable: Sequence[str], fixed: Sequence[str]) -> Tuple[RepairHunk, ...]:
    result: List[RepairHunk] = []
    matcher = difflib.SequenceMatcher(
        a=list(vulnerable), b=list(fixed), autojunk=False
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        # For an insertion, use the first following vulnerable line as the
        # anchor.  This preserves the source line that the new guard now
        # dominates instead of inventing a line number.
        vulnerable_start = i1 + 1
        vulnerable_end = max(i2, i1 + 1)
        result.append(
            RepairHunk(
                vulnerable_start=vulnerable_start,
                vulnerable_end=vulnerable_end,
                fixed_start=j1 + 1,
                fixed_end=max(j2, j1 + 1),
                tag=str(tag),
            )
        )
    return tuple(result)


def derive_repair_span(spec: Any) -> CausalSpanTarget:
    """Derive a repair-to-effect span from one allowlisted package spec.

    Selection is based on the fixed guard marker and source diff alignment,
    never on a model prediction.  If the marker is absent, the exact root
    hunk is used as a conservative fallback and the rationale records that
    fact for audit review.
    """

    vulnerable = str(spec.source_text(spec.vulnerable_version))
    fixed = str(spec.source_text(spec.fixed_version))
    root_line = _find_line(vulnerable, spec.root_marker)
    if root_line is None:
        raise ValueError(f"root marker missing for {spec.name}")
    fixed_guard_line = _find_line(fixed, spec.fixed_guard_marker)
    all_hunks = _hunks(vulnerable.splitlines(), fixed.splitlines())
    if not all_hunks:
        exact = RepairHunk(root_line, root_line, root_line, root_line, "none")
        return CausalSpanTarget(
            package=str(spec.name),
            root_line=root_line,
            repair_anchor_line=root_line,
            span_start=root_line,
            span_end=root_line,
            fixed_guard_line=int(fixed_guard_line or root_line),
            repair_hunk=exact,
            rationale="no_source_diff; exact_root_only",
        )

    selected: Optional[RepairHunk] = None
    if fixed_guard_line is not None:
        selected = min(
            all_hunks,
            key=lambda hunk: min(
                abs(int(fixed_guard_line) - int(hunk.fixed_start)),
                abs(int(fixed_guard_line) - int(hunk.fixed_end)),
            ),
        )
    if selected is None:
        selected = min(
            all_hunks,
            key=lambda hunk: abs(int(root_line) - int(hunk.vulnerable_start)),
        )

    anchor = int(selected.vulnerable_start)
    span_start = min(anchor, int(root_line))
    span_end = max(anchor, int(root_line))
    rationale = "fixed_guard_diff_to_root_effect"
    if fixed_guard_line is None:
        rationale = "guard_marker_missing_nearest_repair_diff_to_root"
    return CausalSpanTarget(
        package=str(spec.name),
        root_line=int(root_line),
        repair_anchor_line=anchor,
        span_start=span_start,
        span_end=span_end,
        fixed_guard_line=int(fixed_guard_line or root_line),
        repair_hunk=selected,
        rationale=rationale,
    )


def actual_source_line(item: Any, record: Any) -> int:
    """Map a model-facing local record line back to its pinned source line."""

    units = tuple(getattr(getattr(getattr(item, "base", None), "base", None), "units", ()))
    for unit in units:
        if str(getattr(unit, "model_path", "")) == str(getattr(record, "file_path", "")):
            return int(getattr(unit, "start_line", 1)) + int(getattr(record, "line_num", 1)) - 1
    return int(getattr(record, "line_num", 1))


def causal_candidate_positions(item: Any, target: CausalSpanTarget) -> Tuple[int, ...]:
    """Return candidate records in the audited span, including the root."""

    records = tuple(getattr(item, "records", ()))
    root_path = str(getattr(item, "root_unit_path", ""))
    root_line = int(getattr(item, "root_local_line", -1))
    root_scope = ""
    root_index: Optional[int] = None
    for index, record in enumerate(records):
        if (
            str(getattr(record, "file_path", "")) == root_path
            and int(getattr(record, "line_num", -1)) == root_line
        ):
            root_index = index
            root_scope = str(getattr(record, "function_scope", ""))
            break

    positions: List[int] = []
    for index, record in enumerate(records):
        if not bool(getattr(record, "is_dependency", False)):
            continue
        if not bool(getattr(record, "property_write_candidate", False)):
            continue
        if root_path and str(getattr(record, "file_path", "")) != root_path:
            continue
        if root_scope and str(getattr(record, "function_scope", "")) != root_scope:
            continue
        if target.contains(actual_source_line(item, record)):
            positions.append(index)
    if root_index is not None and root_index not in positions:
        positions.append(root_index)
    return tuple(sorted(set(positions)))


__all__ = [
    "CausalSpanTarget",
    "RepairHunk",
    "actual_source_line",
    "causal_candidate_positions",
    "derive_repair_span",
]
