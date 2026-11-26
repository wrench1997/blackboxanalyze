"""Fail-closed minimal repair proposals for PG-429-HLLR.

The planner consumes only the model's candidate location and the vulnerable
source snapshot.  It produces an in-memory diff; it never reads the fixed
control, writes a repository file, or performs a network operation.  A typed
runtime regression is still required before a proposal is considered useful.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from app.logic_agent.hybrid_logic_agent import LogicCandidate


@dataclass(frozen=True)
class RepairProposal:
    language: str
    strategy: str
    file_path: str
    line_num: int
    original_line: str
    replacement_lines: Tuple[str, ...]
    patch_diff: str
    validation_contract: Tuple[str, ...]
    requires_human_review: bool = True

    @property
    def patch_sha256(self) -> str:
        return hashlib.sha256(self.patch_diff.encode("utf-8")).hexdigest()

    def to_dict(self, *, validated: Optional[bool] = None) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "language": self.language,
            "strategy": self.strategy,
            "file_path": self.file_path,
            "line_num": self.line_num,
            "original_line": self.original_line,
            "replacement_lines": list(self.replacement_lines),
            "patch_diff": self.patch_diff,
            "patch_sha256": self.patch_sha256,
            "validation_contract": list(self.validation_contract),
            "requires_human_review": self.requires_human_review,
        }
        if validated is not None:
            result["validated"] = bool(validated)
        return result


def _indent(line: str) -> str:
    return re.match(r"\s*", line).group(0) if line else ""


def _diff(path: str, before: Sequence[str], after: Sequence[str]) -> str:
    return "".join(
        difflib.unified_diff(
            list(before),
            list(after),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="\n",
        )
    )


def _state_replacement(language: str, original: str) -> Optional[Tuple[str, ...]]:
    prefix = _indent(original)
    if language == "python" and "order[\"state\"] = requested" in original:
        return (
            f'{prefix}allowed_next = {{"draft": {{"paid"}}, "paid": {{"shipped"}}}}\n',
            f'{prefix}if requested not in allowed_next.get(order["state"], set()):\n',
            f'{prefix}    raise ValueError("invalid_transition")\n',
            f'{prefix}order["state"] = requested\n',
        )
    if language == "javascript" and "record.state = requested" in original:
        return (
            f'{prefix}const allowedNext = {{draft: ["paid"], paid: ["shipped"]}};\n',
            f'{prefix}if (!allowedNext[record.state] || !allowedNext[record.state].includes(requested)) {{\n',
            f'{prefix}  throw new Error("invalid_transition");\n',
            f'{prefix}}}\n',
            f'{prefix}record.state = requested;\n',
        )
    return None


def _cache_replacement(language: str, original: str) -> Optional[Tuple[str, ...]]:
    prefix = _indent(original)
    if language == "python" and original.strip() == "cache_key = record_key":
        return (f"{prefix}cache_key = (user, record_key)\n",)
    if language == "javascript" and original.strip() == "const cacheKey = recordKey;":
        return (f"{prefix}const cacheKey = JSON.stringify([user, recordKey]);\n",)
    return None


class MinimalRepairPlanner:
    """Generate a conservative source diff from a learned candidate."""

    def propose(
        self,
        files: Mapping[str, str],
        candidate: LogicCandidate,
    ) -> Optional[RepairProposal]:
        if candidate.verdict != "candidate" or not candidate.library_call_observed:
            return None
        root = candidate.top_library_root_candidate
        if root is None or not root.file_path or root.line_num < 1:
            return None
        source = files.get(root.file_path)
        if source is None:
            return None
        before = source.splitlines(keepends=True)
        index = int(root.line_num) - 1
        if index >= len(before):
            return None
        original = before[index]
        consequence = candidate.consequence_class or candidate.observed_effect
        replacement: Optional[Tuple[str, ...]] = None
        strategy = ""
        contract: Tuple[str, ...] = ()
        if consequence == "state_transition":
            replacement = _state_replacement(candidate.language, original)
            strategy = "guard_state_transition_before_mutation"
            contract = (
                "invalid transition must not mutate state",
                "valid transition remains sendable to typed runtime",
            )
        elif consequence in {"cache_context", "cache_identity"}:
            replacement = _cache_replacement(candidate.language, original)
            strategy = "bind_cache_identity_to_principal_and_record"
            contract = (
                "same record key under different principals must not alias",
                "return shape and cache reuse remain stable",
            )
        if replacement is None:
            return None
        after = list(before)
        after[index:index + 1] = list(replacement)
        return RepairProposal(
            language=candidate.language,
            strategy=strategy,
            file_path=root.file_path,
            line_num=int(root.line_num),
            original_line=original.rstrip("\n"),
            replacement_lines=tuple(line.rstrip("\n") for line in replacement),
            patch_diff=_diff(root.file_path, before, after),
            validation_contract=contract,
        )


def apply_repair_proposal(files: Mapping[str, str], proposal: RepairProposal) -> Dict[str, str]:
    """Apply a proposal to an in-memory source map after exact-line checking."""
    source = files.get(proposal.file_path)
    if source is None:
        raise ValueError("repair target file is absent")
    lines = source.splitlines(keepends=True)
    index = int(proposal.line_num) - 1
    if index < 0 or index >= len(lines):
        raise ValueError("repair target line is out of range")
    if lines[index].rstrip("\n") != proposal.original_line:
        raise ValueError("repair target line changed after proposal")
    newline = "\n"
    replacement = [f"{line}{newline}" for line in proposal.replacement_lines]
    updated = dict(files)
    lines[index:index + 1] = replacement
    updated[proposal.file_path] = "".join(lines)
    return updated


__all__ = ["MinimalRepairPlanner", "RepairProposal", "apply_repair_proposal"]
