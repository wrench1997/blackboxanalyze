"""Lossless evaluator-side identity for parser candidates.

The historical anonymous cache intentionally exposed only a compact
``(file, line, end_line, node_type)`` reference.  That is insufficient when a
JavaScript statement contains several AST/CPG nodes on the same line.  This
module adds a deterministic identity overlay built from parser coordinates;
it is never part of the model-facing tensor contract.

The overlay is deliberately strict.  It preserves candidate multiplicity and
requires the reference sequence for each file to agree with the parser's
source-order candidates.  It does not select an arbitrary node when a key is
ambiguous, and it returns an explicit mismatch instead of fabricating an
identity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Sequence

from app.real_cpg_window_projection import CandidateMeta


@dataclass(frozen=True)
class CandidateIdentity:
    """A stable, evaluator-side identity for one candidate occurrence."""

    candidate_index: int
    file: str
    line: int
    end_line: int
    node_type: str
    occurrence: int
    start_byte: int
    end_byte: int
    ast_type: str
    scope_digest: str
    identity_digest: str


def reference_key(reference: Sequence[Any]) -> tuple[str, int, int, str]:
    """Return the legacy display key without adding source text to a view."""

    if len(reference) < 4:
        raise ValueError("candidate reference shape drift")
    return (
        str(reference[0]).replace("\\", "/"),
        int(reference[1]),
        int(reference[2]),
        str(reference[3]),
    )


def candidate_key(candidate: CandidateMeta) -> tuple[str, int, int, str]:
    return (
        str(candidate.file).replace("\\", "/"),
        int(candidate.line),
        int(candidate.end_line),
        str(candidate.node_type),
    )


def _scope_digest(scope: str) -> str:
    return hashlib.sha256(str(scope or "").encode("utf-8")).hexdigest()


def _identity_digest(
    *,
    file: str,
    start_byte: int,
    end_byte: int,
    node_type: str,
    ast_type: str,
    scope_digest: str,
) -> str:
    payload = {
        "file": str(file).replace("\\", "/"),
        "start_byte": int(start_byte),
        "end_byte": int(end_byte),
        "node_type": str(node_type),
        "ast_type": str(ast_type),
        "scope_digest": str(scope_digest),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def align_candidate_references(
    references: Iterable[Sequence[Any]],
    candidates: Iterable[CandidateMeta],
) -> tuple[list[CandidateIdentity | None], dict[str, int | bool]]:
    """Align a reference sequence to parser candidates without ambiguity.

    Candidates are consumed independently per file.  This accommodates the
    historical package stream, whose windows may interleave files, while
    retaining the source-order occurrence within each file.  A legacy
    line/type reference may therefore occur more than once; each occurrence
    receives its own byte-span identity.  Any sequence/count/span drift is
    reported as ``identity_mismatch`` and leaves that row unknown.
    """

    by_file: dict[str, list[CandidateMeta]] = defaultdict(list)
    for candidate in candidates:
        by_file[str(candidate.file).replace("\\", "/")].append(candidate)
    cursors: dict[str, int] = defaultdict(int)
    occurrence_counts: dict[tuple[str, int, int, str], int] = defaultdict(int)
    rows: list[CandidateIdentity | None] = []
    mismatch_count = 0
    invalid_span_count = 0

    for index, reference in enumerate(references):
        key = reference_key(reference)
        file_candidates = by_file.get(key[0], [])
        cursor = int(cursors[key[0]])
        if cursor >= len(file_candidates):
            rows.append(None)
            mismatch_count += 1
            continue
        candidate = file_candidates[cursor]
        cursors[key[0]] = cursor + 1
        if candidate_key(candidate) != key:
            rows.append(None)
            mismatch_count += 1
            continue
        start_byte = int(candidate.start_byte)
        end_byte = int(candidate.end_byte)
        ast_type = str(candidate.ast_type or "")
        scope_digest = _scope_digest(candidate.scope_qualname)
        if start_byte < 0 or end_byte < start_byte or not ast_type:
            rows.append(None)
            invalid_span_count += 1
            continue
        occurrence = occurrence_counts[key]
        occurrence_counts[key] = occurrence + 1
        rows.append(
            CandidateIdentity(
                candidate_index=int(index),
                file=key[0],
                line=key[1],
                end_line=key[2],
                node_type=key[3],
                occurrence=int(occurrence),
                start_byte=start_byte,
                end_byte=end_byte,
                ast_type=ast_type,
                scope_digest=scope_digest,
                identity_digest=_identity_digest(
                    file=key[0],
                    start_byte=start_byte,
                    end_byte=end_byte,
                    node_type=key[3],
                    ast_type=ast_type,
                    scope_digest=scope_digest,
                ),
            )
        )

    consumed = {file: int(cursor) for file, cursor in cursors.items()}
    unconsumed_count = sum(max(0, len(by_file[file]) - consumed.get(file, 0)) for file in by_file)
    identities = [row.identity_digest for row in rows if row is not None]
    identity_collision_count = len(identities) - len(set(identities))
    stats: dict[str, int | bool] = {
        "reference_count": len(rows),
        "identity_bound_count": sum(row is not None for row in rows),
        "identity_mismatch_count": int(mismatch_count),
        "invalid_span_count": int(invalid_span_count),
        "unconsumed_candidate_count": int(unconsumed_count),
        "identity_collision_count": int(identity_collision_count),
        "multiplicity_preserved": bool(
            mismatch_count == 0
            and invalid_span_count == 0
            and unconsumed_count == 0
            and identity_collision_count == 0
        ),
    }
    return rows, stats


def identity_rows_for_json(rows: Iterable[CandidateIdentity | None]) -> list[dict[str, Any]]:
    """Serialize the overlay for evaluator/audit artifacts only."""

    result: list[dict[str, Any]] = []
    for row in rows:
        if row is None:
            result.append({"binding_status": "unknown"})
        else:
            result.append(
                {
                    "candidate_index": int(row.candidate_index),
                    "binding_status": "exact_identity",
                    "file": row.file,
                    "line": int(row.line),
                    "end_line": int(row.end_line),
                    "node_type": row.node_type,
                    "occurrence": int(row.occurrence),
                    "start_byte": int(row.start_byte),
                    "end_byte": int(row.end_byte),
                    "ast_type": row.ast_type,
                    "scope_digest": row.scope_digest,
                    "identity_digest": row.identity_digest,
                }
            )
    return result


__all__ = [
    "CandidateIdentity",
    "align_candidate_references",
    "candidate_key",
    "identity_rows_for_json",
    "reference_key",
]
