"""Label-free source candidate grouping for PG-471.

The preparation pipeline may expose the same source assignment through more
than one complete-function slice.  Treating those duplicate rows as distinct
ranking alternatives creates a false learning problem: the model is asked to
choose one copy of an AST action over another copy of the same action.

This module creates a stable source identity from the native parser snapshot.
It never reads a root label, fixed marker, version, runtime answer, or
evaluator verdict.  Groups are evaluator/model-training structure only; no
candidate is added or removed and no post-inference safety rule is introduced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from app.interprocedural_provenance import _actual_line


@dataclass(frozen=True)
class SourceCandidateGroup:
    key: Tuple[Any, ...]
    indices: Tuple[int, ...]
    source_path: str
    assignment_node_id: int
    lexical_scope: str
    source_line: int

    @property
    def representative_index(self) -> int:
        return min(self.indices) if self.indices else -1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": [str(value) for value in self.key],
            "indices": [int(value) for value in self.indices],
            "source_path": self.source_path,
            "assignment_node_id": int(self.assignment_node_id),
            "lexical_scope": self.lexical_scope,
            "source_line": int(self.source_line),
        }


def _descriptor_for(
    descriptors: Mapping[int, Mapping[str, Any]] | None,
    index: int,
) -> Mapping[str, Any]:
    return (descriptors or {}).get(int(index), {})


def source_candidate_key(
    item: Any,
    index: int,
    *,
    descriptor: Mapping[str, Any] | None = None,
) -> Tuple[Any, ...]:
    """Return a deterministic source identity without using labels."""

    record = tuple(getattr(getattr(item, "base", None), "records", ()) or ())[int(index)]
    desc = descriptor or {}
    source_path = str(desc.get("source_path", "")).replace("\\", "/").casefold()
    assignment_node_id = int(desc.get("assignment_node_id", -1) or -1)
    if source_path and assignment_node_id >= 0:
        return ("ast_assignment", source_path, assignment_node_id)
    lexical_scope = str(desc.get("native_scope", desc.get("callee_scope", "")))
    source_line = int(desc.get("actual_line", _actual_line(item, record)) or 0)
    semantic_kind = str(desc.get("semantic_kind", "unknown"))
    return ("source_span", source_path, lexical_scope, source_line, semantic_kind)


def build_source_candidate_groups(
    item: Any,
    candidate_indices: Sequence[int],
    *,
    descriptors: Mapping[int, Mapping[str, Any]] | None = None,
) -> Tuple[SourceCandidateGroup, ...]:
    """Group existing candidates; never change the candidate pool."""

    grouped: Dict[Tuple[Any, ...], List[int]] = {}
    for index in candidate_indices:
        key = source_candidate_key(item, int(index), descriptor=_descriptor_for(descriptors, int(index)))
        grouped.setdefault(key, []).append(int(index))
    result: List[SourceCandidateGroup] = []
    for key, indices in grouped.items():
        desc = _descriptor_for(descriptors, min(indices))
        source_path = str(desc.get("source_path", ""))
        assignment_node_id = int(desc.get("assignment_node_id", -1) or -1)
        lexical_scope = str(desc.get("native_scope", desc.get("callee_scope", "")))
        record = tuple(getattr(getattr(item, "base", None), "records", ()) or ())[min(indices)]
        source_line = int(desc.get("actual_line", _actual_line(item, record)) or 0)
        result.append(
            SourceCandidateGroup(
                key=key,
                indices=tuple(sorted(indices)),
                source_path=source_path,
                assignment_node_id=assignment_node_id,
                lexical_scope=lexical_scope,
                source_line=source_line,
            )
        )
    return tuple(
        sorted(
            result,
            key=lambda group: (
                group.source_path,
                group.source_line,
                group.assignment_node_id,
                group.lexical_scope,
                group.representative_index,
            ),
        )
    )


def group_index_map(groups: Sequence[SourceCandidateGroup]) -> Dict[int, int]:
    return {
        int(index): int(group_index)
        for group_index, group in enumerate(groups)
        for index in group.indices
    }


__all__ = [
    "SourceCandidateGroup",
    "build_source_candidate_groups",
    "group_index_map",
    "source_candidate_key",
]
