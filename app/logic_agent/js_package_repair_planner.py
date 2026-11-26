"""Bounded remediation plans for PG-430 JavaScript package candidates.

The planner deliberately emits a reviewable plan, not a patch to third-party
code.  A fixed source pair can validate the remediation shape, but it is not
copied into the package and no dependency is modified in-place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from app.logic_agent.hybrid_logic_agent import LogicCandidate


@dataclass(frozen=True)
class JSRepairPlan:
    package_name: str
    vulnerable_version: str
    root_source_file: str
    model_root_file: str
    model_root_line: int
    contract_family: str
    action: str
    reference_fixed_version: str
    fixed_guard_line: Optional[int]
    requires_human_review: bool = True
    applied: bool = False

    def to_dict(self, *, fixed_control_validated: bool) -> Dict[str, Any]:
        return {
            "package_name": self.package_name,
            "vulnerable_version": self.vulnerable_version,
            "root_source_file": self.root_source_file,
            "model_root_file": self.model_root_file,
            "model_root_line": self.model_root_line,
            "contract_family": self.contract_family,
            "action": self.action,
            "reference_fixed_version": self.reference_fixed_version,
            "fixed_guard_line": self.fixed_guard_line,
            "fixed_control_validated": bool(fixed_control_validated),
            "requires_human_review": self.requires_human_review,
            "applied": self.applied,
            "code_written": False,
        }


def propose_js_repair_plan(
    candidate: LogicCandidate,
    source_contract: Mapping[str, Any],
) -> Optional[JSRepairPlan]:
    """Create a remediation plan only for an observed, typed candidate."""

    if candidate.verdict != "candidate" or not candidate.library_call_observed:
        return None
    if str(source_contract.get("typed_verdict") or "") != "candidate_violation":
        return None
    top = candidate.top_library_root_candidate
    if top is None or int(top.line_num) <= 0 or top.file_path != "dependency/root.js":
        return None
    # A remediation plan must not be attached to a merely nearby line.  The
    # independent source contract supplies the evaluator-side reference line
    # for this post-hoc validation; it is never an input to the ranker.
    reference_line = source_contract.get("source_assignment_line")
    if reference_line is not None and int(top.line_num) != int(reference_line):
        return None
    return JSRepairPlan(
        package_name=str(source_contract.get("package_name") or ""),
        vulnerable_version=str(source_contract.get("package_version") or ""),
        root_source_file=str(source_contract.get("root_source_file") or ""),
        model_root_file=top.file_path,
        model_root_line=int(top.line_num),
        contract_family=str(source_contract.get("contract_family") or "prototype_boundary"),
        action="backport_reserved_key_boundary_or_upgrade_to_fixed_reference",
        reference_fixed_version=str(source_contract.get("fixed_reference_version") or ""),
        fixed_guard_line=(
            int(source_contract["boundary_guard_line"])
            if source_contract.get("boundary_guard_line") is not None
            else None
        ),
    )


__all__ = ["JSRepairPlan", "propose_js_repair_plan"]
