"""Source-pair alignment facts for offline causal localization experiments.

This module answers a narrow bookkeeping question: does the line currently
used as the vulnerable root coincide with the changed part of the pinned
vulnerable/fixed source pair, or is the security-relevant change a guard that
was inserted before an otherwise unchanged effect line?

The result is evaluator-side metadata only.  It is never serialized into
model context and it does not create an inference rule, a new output head, a
payload, or a vulnerability claim.
"""

from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CausalSpanAlignment:
    """Compact alignment record for one pinned source pair."""

    package: str
    root_marker_present_vulnerable: bool
    root_marker_present_fixed: bool
    vulnerable_root_line: Optional[int]
    fixed_effect_line: Optional[int]
    fixed_guard_line: Optional[int]
    vulnerable_guard_anchor_line: Optional[int]
    root_line_changed_in_pair: bool
    fixed_guard_in_changed_hunk: bool
    guard_precedes_fixed_effect: bool
    guard_to_effect_distance_fixed: Optional[int]
    label_alignment_class: str
    changed_vulnerable_line_count: int
    changed_fixed_line_count: int
    changed_hunks: Tuple[Tuple[int, int, int, int, str], ...]

    @property
    def causal_span_start_vulnerable(self) -> Optional[int]:
        values = [
            value
            for value in (
                self.vulnerable_guard_anchor_line,
                self.vulnerable_root_line,
            )
            if value is not None
        ]
        return min(values) if values else None

    @property
    def causal_span_end_vulnerable(self) -> Optional[int]:
        values = [
            value
            for value in (
                self.vulnerable_guard_anchor_line,
                self.vulnerable_root_line,
            )
            if value is not None
        ]
        return max(values) if values else None

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["changed_hunks"] = [list(row) for row in self.changed_hunks]
        result["causal_span_start_vulnerable"] = self.causal_span_start_vulnerable
        result["causal_span_end_vulnerable"] = self.causal_span_end_vulnerable
        return result


def _marker_line(lines: Sequence[str], marker: str) -> Optional[int]:
    needle = str(marker)
    for index, line in enumerate(lines, start=1):
        if needle in str(line):
            return int(index)
    return None


def _changed_lines(
    opcodes: Iterable[Tuple[str, int, int, int, int]],
) -> Tuple[List[int], List[int], List[Tuple[int, int, int, int, str]]]:
    vulnerable: List[int] = []
    fixed: List[int] = []
    hunks: List[Tuple[int, int, int, int, str]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        # difflib uses zero-based half-open ranges.  Empty ranges are kept in
        # the hunk record but do not invent a line in either source.
        vulnerable.extend(range(int(i1) + 1, int(i2) + 1))
        fixed.extend(range(int(j1) + 1, int(j2) + 1))
        hunks.append((int(i1) + 1, int(i2), int(j1) + 1, int(j2), str(tag)))
    return vulnerable, fixed, hunks


def _guard_hunk(
    opcodes: Sequence[Tuple[str, int, int, int, int]],
    fixed_guard_line: Optional[int],
) -> Tuple[bool, Optional[int]]:
    """Find the vulnerable-side anchor for a fixed-only guard insertion."""

    if fixed_guard_line is None:
        return False, None
    fixed_line = int(fixed_guard_line)
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        fixed_start = int(j1) + 1
        fixed_end = int(j2)
        if not fixed_start <= fixed_line <= fixed_end:
            continue
        # For an insertion, i1 == i2 and the anchor is the line immediately
        # after the insertion boundary.  For a replacement, use the first
        # replaced vulnerable line.  This is a coordinate, not a guessed
        # vulnerability label.
        return True, int(i1) + 1
    return False, None


def align_source_pair(spec: Any) -> CausalSpanAlignment:
    """Align one allowlisted ``PackageSpec`` without exposing source text."""

    vulnerable_lines = str(spec.source_text(spec.vulnerable_version)).splitlines()
    fixed_lines = str(spec.source_text(spec.fixed_version)).splitlines()
    root_vulnerable = _marker_line(vulnerable_lines, str(spec.root_marker))
    root_fixed = _marker_line(fixed_lines, str(spec.root_marker))
    fixed_guard = _marker_line(fixed_lines, str(spec.fixed_guard_marker))
    opcodes = difflib.SequenceMatcher(
        None,
        vulnerable_lines,
        fixed_lines,
        autojunk=False,
    ).get_opcodes()
    changed_vulnerable, changed_fixed, hunks = _changed_lines(opcodes)
    guard_changed, vulnerable_guard_anchor = _guard_hunk(opcodes, fixed_guard)
    root_changed = bool(root_vulnerable is not None and root_vulnerable in changed_vulnerable)
    guard_precedes_effect = bool(
        fixed_guard is not None
        and root_fixed is not None
        and int(fixed_guard) <= int(root_fixed)
    )
    distance = (
        abs(int(root_fixed) - int(fixed_guard))
        if fixed_guard is not None and root_fixed is not None
        else None
    )

    if not root_vulnerable:
        alignment_class = "root_marker_missing_or_unpaired"
    elif root_changed:
        alignment_class = "effect_line_changed"
    elif not root_fixed:
        alignment_class = "root_marker_missing_or_unpaired"
    elif guard_changed and guard_precedes_effect:
        alignment_class = "guard_added_before_unchanged_effect"
    elif fixed_guard is None:
        alignment_class = "no_fixed_guard_marker"
    elif guard_changed:
        alignment_class = "guard_change_not_before_effect"
    else:
        alignment_class = "unclassified_pair_delta"

    return CausalSpanAlignment(
        package=str(getattr(spec, "name", "")),
        root_marker_present_vulnerable=root_vulnerable is not None,
        root_marker_present_fixed=root_fixed is not None,
        vulnerable_root_line=root_vulnerable,
        fixed_effect_line=root_fixed,
        fixed_guard_line=fixed_guard,
        vulnerable_guard_anchor_line=vulnerable_guard_anchor,
        root_line_changed_in_pair=root_changed,
        fixed_guard_in_changed_hunk=guard_changed,
        guard_precedes_fixed_effect=guard_precedes_effect,
        guard_to_effect_distance_fixed=distance,
        label_alignment_class=alignment_class,
        changed_vulnerable_line_count=len(changed_vulnerable),
        changed_fixed_line_count=len(changed_fixed),
        changed_hunks=tuple(hunks),
    )


def audit_specs(specs: Sequence[Any]) -> Dict[str, Any]:
    """Return a compact source-pair alignment audit for the supplied specs."""

    rows = [align_source_pair(spec).to_dict() for spec in specs]
    classes: Dict[str, int] = {}
    for row in rows:
        key = str(row["label_alignment_class"])
        classes[key] = classes.get(key, 0) + 1
    guard_before = sum(
        int(bool(row["fixed_guard_in_changed_hunk"] and row["guard_precedes_fixed_effect"]))
        for row in rows
    )
    complete = sum(
        int(
            row["root_line_changed_in_pair"]
            or bool(
                row["fixed_guard_in_changed_hunk"]
                and row["guard_precedes_fixed_effect"]
            )
        )
        for row in rows
    )
    return {
        "spec_count": len(rows),
        "rows": rows,
        "label_alignment_class_counts": classes,
        "guard_before_effect_count": guard_before,
        "causal_alignment_complete_count": complete,
        "root_changed_count": sum(int(row["root_line_changed_in_pair"]) for row in rows),
        "root_unchanged_count": sum(
            int(
                row["root_marker_present_vulnerable"]
                and row["root_marker_present_fixed"]
                and not row["root_line_changed_in_pair"]
            )
            for row in rows
        ),
    }


__all__ = ["CausalSpanAlignment", "align_source_pair", "audit_specs"]
