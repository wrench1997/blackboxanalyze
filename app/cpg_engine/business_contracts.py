"""Business Security Contracts Engine for Global CPG & BSIR.

Implements the four formal business contracts with strict four-valued verdicts:
- proved_safe
- proved_violation
- unknown
- not_applicable

Derives all verdicts exclusively from Graph Dominance Trees, DFG Provenance, and AST Structural Invariants.
Zero regex guessing allowed for safety proofs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from app.cpg_engine.business_security_ir import (
    BusinessOperationType,
    BusinessSecurityIRTransaction,
    CPGPathEdge,
    SourceSpan,
    WitnessStatus,
)
from app.cpg_engine.rule_registry import RuleRegistry


class ContractVerdict(str, Enum):
    PROVED_SAFE = "proved_safe"
    PROVED_VIOLATION = "proved_violation"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


@dataclass
class ContractEvaluationResult:
    contract_id: str
    rule_id: str
    verdict: ContractVerdict
    broken_invariant: Optional[str]
    witness_status: Dict[str, Any]
    cpg_path: List[int]
    cpg_path_edges: List[CPGPathEdge]
    source_spans: List[SourceSpan]
    framework_evidence: Dict[str, Any]
    explanation: str
    suggested_patch: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "rule_id": self.rule_id,
            "verdict": self.verdict.value,
            "broken_invariant": self.broken_invariant,
            "witness_status": self.witness_status,
            "cpg_path": self.cpg_path,
            "cpg_path_edges": [e.to_dict() for e in self.cpg_path_edges],
            "source_spans": [s.to_dict() for s in self.source_spans],
            "framework_evidence": self.framework_evidence,
            "explanation": self.explanation,
            "suggested_patch": self.suggested_patch,
        }


class BaseBusinessContract:
    contract_id: str = "SEC-CONTRACT-BASE"
    canonical_rule_id: str = "SEC-LOGIC-BASE"

    def evaluate(self, tx: BusinessSecurityIRTransaction) -> ContractEvaluationResult:
        raise NotImplementedError


# ── 1. Contract 1: Object/Tenant Authorization Binding Contract ───────────────

class ObjectTenantAuthzContract(BaseBusinessContract):
    contract_id: str = "SEC-CONTRACT-001"
    canonical_rule_id: str = "SEC-LOGIC-006"

    def evaluate(self, tx: BusinessSecurityIRTransaction) -> ContractEvaluationResult:
        rule_spec = RuleRegistry.get(self.contract_id) or RuleRegistry.get(self.canonical_rule_id)
        invariant = rule_spec.invariant_specification if rule_spec else "forall op in ResourceOps: ValidAuthzWitness(actor, tenant, op.resource)"

        witness = tx.authorization_witness
        if witness is None or witness.status == WitnessStatus.NOT_APPLICABLE:
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.NOT_APPLICABLE,
                broken_invariant=None,
                witness_status={"authorization_witness": "not_applicable"},
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation="Not Applicable: Transaction scope does not perform direct object lookup or tenant isolation.",
            )

        if witness.status == WitnessStatus.UNKNOWN:
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.UNKNOWN,
                broken_invariant=None,
                witness_status=witness.to_dict(),
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation=f"Unknown / Insufficient Evidence: {witness.explanation}",
            )

        # Proved Safe: Requires proven DFG binding to session principal and dominance
        if witness.status == WitnessStatus.PROVED_PRESENT and witness.tenant_bound_to_actor and witness.dominates_sink:
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.PROVED_SAFE,
                broken_invariant=None,
                witness_status=witness.to_dict(),
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation=f"Proved Safe: Resource access formally verified with tenant/owner authorization witness ({witness.mechanism}).",
            )

        # Proved Violation
        explanation = witness.explanation or "Proved Invariant Violation: Direct object lookup executed without binding to session caller or tenant scope."
        return ContractEvaluationResult(
            contract_id=self.contract_id,
            rule_id=self.canonical_rule_id,
            verdict=ContractVerdict.PROVED_VIOLATION,
            broken_invariant=invariant,
            witness_status=witness.to_dict(),
            cpg_path=tx.cpg_path,
            cpg_path_edges=tx.cpg_path_edges,
            source_spans=tx.source_spans,
            framework_evidence=tx.framework_metadata,
            explanation=f"Proved Invariant Violation: {explanation}",
            suggested_patch="Add tenant_id / owner session predicate to query: WHERE id = ? AND tenant_id = session.tenant_id",
        )


# ── 2. Contract 2: Workflow State Transition Contract ─────────────────────────

# Canonical Workflow State Machine Predecessor Matrix
VALID_STATE_PREDECESSORS: Dict[str, Set[str]] = {
    "PAID": {"CREATED", "PENDING", "UNPAID"},
    "PROCESSING": {"PAID"},
    "SHIPPED": {"PAID", "PROCESSING"},
    "DELIVERED": {"SHIPPED"},
    "REFUNDED": {"PAID", "PROCESSING", "SHIPPED"},
    "CANCELLED": {"CREATED", "PENDING", "UNPAID"},
    "CLOSED": {"DELIVERED", "REFUNDED", "CANCELLED"},
}


class WorkflowStateTransitionContract(BaseBusinessContract):
    contract_id: str = "SEC-CONTRACT-002"
    canonical_rule_id: str = "SEC-LOGIC-004"

    def evaluate(self, tx: BusinessSecurityIRTransaction) -> ContractEvaluationResult:
        rule_spec = RuleRegistry.get(self.contract_id) or RuleRegistry.get(self.canonical_rule_id)
        invariant = rule_spec.invariant_specification if rule_spec else "target_state == S_NEXT ==> current_state in valid_predecessors(S_NEXT)"

        combined_text = (
            " ".join(s.code_snippet for s in tx.source_spans)
            + " "
            + str(tx.framework_metadata.get("raw_source_code", ""))
        ).lower()
        if "external_workflow_engine" in combined_text or "opaque_state_manager" in combined_text:
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.UNKNOWN,
                broken_invariant=None,
                witness_status={"state_engine": "opaque_external"},
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation="Unknown: Workflow transition is delegated to an unresolvable external state engine.",
            )

        transitions = list(tx.post_state.get("transitions", []))
        if not transitions:
            state_effects = [e for e in tx.effects if e.effect_type == "STATE_ASSIGN"]
            if not state_effects:
                return ContractEvaluationResult(
                    contract_id=self.contract_id,
                    rule_id=self.canonical_rule_id,
                    verdict=ContractVerdict.NOT_APPLICABLE,
                    broken_invariant=None,
                    witness_status={"state_mutation": False},
                    cpg_path=tx.cpg_path,
                    cpg_path_edges=tx.cpg_path_edges,
                    source_spans=tx.source_spans,
                    framework_evidence=tx.framework_metadata,
                    explanation="Not Applicable: No workflow state machine mutation in this transaction scope.",
                )
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.UNKNOWN,
                broken_invariant=None,
                witness_status={"state_engine": "opaque_external"},
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation="Unknown / Insufficient Evidence: Workflow state transitions delegated to unresolvable external engine.",
            )

        for transition in transitions:
            if not transition.get("proof_supported", False):
                return ContractEvaluationResult(
                    contract_id=self.contract_id,
                    rule_id=self.canonical_rule_id,
                    verdict=ContractVerdict.UNKNOWN,
                    broken_invariant=None,
                    witness_status={"transition": transition},
                    cpg_path=tx.cpg_path,
                    cpg_path_edges=tx.cpg_path_edges,
                    source_spans=tx.source_spans,
                    framework_evidence=tx.framework_metadata,
                    explanation="Unknown: State transition adapter did not provide a complete structural proof.",
                )

            target_entity = transition.get("target_entity")
            guard_entity = transition.get("guard_entity")
            target_state_value = transition.get("target_state")
            guard_expected_value = transition.get("expected_value")
            target_state = str(target_state_value).upper() if isinstance(target_state_value, str) else ""
            guard_expected = str(guard_expected_value).upper() if isinstance(guard_expected_value, str) else ""
            guard_node_id = transition.get("guard_node_id")
            mutation_node_id = transition.get("mutation_node_id")

            if guard_entity and target_entity and guard_entity != target_entity:
                return ContractEvaluationResult(
                    contract_id=self.contract_id,
                    rule_id=self.canonical_rule_id,
                    verdict=ContractVerdict.PROVED_VIOLATION,
                    broken_invariant=invariant,
                    witness_status={"transition": transition},
                    cpg_path=tx.cpg_path,
                    cpg_path_edges=tx.cpg_path_edges,
                    source_spans=tx.source_spans,
                    framework_evidence=tx.framework_metadata,
                    explanation=f"Proved Invariant Violation: Guard checks '{guard_entity}' while mutation targets '{target_entity}'.",
                    suggested_patch=f"Assert {target_entity}.status against a valid predecessor before transitioning.",
                )

            if not target_state_value or not isinstance(target_state_value, str):
                return ContractEvaluationResult(
                    contract_id=self.contract_id,
                    rule_id=self.canonical_rule_id,
                    verdict=ContractVerdict.UNKNOWN,
                    broken_invariant=None,
                    witness_status={"transition": transition},
                    cpg_path=tx.cpg_path,
                    cpg_path_edges=tx.cpg_path_edges,
                    source_spans=tx.source_spans,
                    framework_evidence=tx.framework_metadata,
                    explanation="Unknown: Target state is dynamic or not a statically resolvable state value.",
                )

            if target_state not in VALID_STATE_PREDECESSORS:
                return ContractEvaluationResult(
                    contract_id=self.contract_id,
                    rule_id=self.canonical_rule_id,
                    verdict=ContractVerdict.UNKNOWN,
                    broken_invariant=None,
                    witness_status={"transition": transition},
                    cpg_path=tx.cpg_path,
                    cpg_path_edges=tx.cpg_path_edges,
                    source_spans=tx.source_spans,
                    framework_evidence=tx.framework_metadata,
                    explanation=f"Unknown: State machine has no registered topology for target state '{target_state}'.",
                )

            if not transition.get("guard_enforced") or not guard_expected:
                return ContractEvaluationResult(
                    contract_id=self.contract_id,
                    rule_id=self.canonical_rule_id,
                    verdict=ContractVerdict.PROVED_VIOLATION,
                    broken_invariant=invariant,
                    witness_status={"transition": transition},
                    cpg_path=tx.cpg_path,
                    cpg_path_edges=tx.cpg_path_edges,
                    source_spans=tx.source_spans,
                    framework_evidence=tx.framework_metadata,
                    explanation="Proved Invariant Violation: State mutation lacks a terminating or branch-local guard that enforces a concrete predecessor.",
                    suggested_patch="Add a dominating predecessor-state guard before the mutation.",
                )

            if guard_expected not in VALID_STATE_PREDECESSORS[target_state]:
                return ContractEvaluationResult(
                    contract_id=self.contract_id,
                    rule_id=self.canonical_rule_id,
                    verdict=ContractVerdict.PROVED_VIOLATION,
                    broken_invariant=invariant,
                    witness_status={"transition": transition, "valid_predecessors": sorted(VALID_STATE_PREDECESSORS[target_state])},
                    cpg_path=tx.cpg_path,
                    cpg_path_edges=tx.cpg_path_edges,
                    source_spans=tx.source_spans,
                    framework_evidence=tx.framework_metadata,
                    explanation=f"Proved Invariant Violation: Illegal state transition from '{guard_expected}' to '{target_state}'.",
                    suggested_patch=f"Ensure {target_state} is entered only from {sorted(VALID_STATE_PREDECESSORS[target_state])}.",
                )

            has_dominance = bool(transition.get("guard_dominates"))
            if not has_dominance and guard_node_id and mutation_node_id:
                has_dominance = any(
                    edge.source_node == guard_node_id
                    and edge.target_node == mutation_node_id
                    and edge.edge_type == "DOM"
                    for edge in tx.cpg_path_edges
                )
            if not has_dominance:
                return ContractEvaluationResult(
                    contract_id=self.contract_id,
                    rule_id=self.canonical_rule_id,
                    verdict=ContractVerdict.PROVED_VIOLATION,
                    broken_invariant=invariant,
                    witness_status={"transition": transition},
                    cpg_path=tx.cpg_path,
                    cpg_path_edges=tx.cpg_path_edges,
                    source_spans=tx.source_spans,
                    framework_evidence=tx.framework_metadata,
                    explanation="Proved Invariant Violation: Predecessor guard does not dominate the state mutation on the CFG.",
                    suggested_patch="Move the state assertion to a dominating branch or terminating rejection path.",
                )

        return ContractEvaluationResult(
            contract_id=self.contract_id,
            rule_id=self.canonical_rule_id,
            verdict=ContractVerdict.PROVED_SAFE,
            broken_invariant=None,
            witness_status={"transitions": transitions},
            cpg_path=tx.cpg_path,
            cpg_path_edges=tx.cpg_path_edges,
            source_spans=tx.source_spans,
            framework_evidence=tx.framework_metadata,
            explanation="Proved Safe: Every state assignment has a concrete valid predecessor guard with CFG dominance.",
        )

# ── 3. Contract 3: Amount / Inventory / Points Conservation Contract ──────────

class ConservationAndBoundsContract(BaseBusinessContract):
    contract_id: str = "SEC-CONTRACT-003"
    canonical_rule_id: str = "SEC-LOGIC-005"

    def evaluate(self, tx: BusinessSecurityIRTransaction) -> ContractEvaluationResult:
        rule_spec = RuleRegistry.get(self.contract_id) or RuleRegistry.get(self.canonical_rule_id)
        invariant = rule_spec.invariant_specification if rule_spec else "forall param in FinancialParams: param > 0 and Source(price) == ServerCatalog"

        witness = tx.numeric_bound_witness
        if witness is None or witness.status == WitnessStatus.NOT_APPLICABLE:
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.NOT_APPLICABLE,
                broken_invariant=None,
                witness_status={"numeric_bound_witness": "not_applicable"},
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation="Not Applicable: No financial, quantity, or pricing arithmetic in transaction scope.",
            )

        if witness.status == WitnessStatus.UNKNOWN:
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.UNKNOWN,
                broken_invariant=None,
                witness_status=witness.to_dict(),
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation=f"Unknown: {witness.explanation}",
            )

        # Proved Safe: Strict positive lower bound (> 0) + Server-authoritative price + CFG dominance
        if (
            witness.status == WitnessStatus.PROVED_PRESENT
            and witness.lower_bound_strictly_positive
            and witness.upper_bound_enforced
            and witness.price_source_is_server_authoritative
            and witness.dominates_arithmetic
        ):
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.PROVED_SAFE,
                broken_invariant=None,
                witness_status=witness.to_dict(),
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation="Proved Safe: Financial amount and quantity are strictly bounded (> 0) and authoritatively computed with CFG dominance.",
            )

        # Proved Violation
        return ContractEvaluationResult(
            contract_id=self.contract_id,
            rule_id=self.canonical_rule_id,
            verdict=ContractVerdict.PROVED_VIOLATION,
            broken_invariant=invariant,
            witness_status=witness.to_dict(),
            cpg_path=tx.cpg_path,
            cpg_path_edges=tx.cpg_path_edges,
            source_spans=tx.source_spans,
            framework_evidence=tx.framework_metadata,
            explanation=f"Proved Invariant Violation: {witness.explanation}",
            suggested_patch="Enforce strict positive assertion before calculation: if qty <= 0 or price <= 0: raise ValueError('Must be strictly positive')",
        )


# ── 4. Contract 4: Concurrency Atomicity & Idempotency Contract ───────────────

class ConcurrencyAtomicityContract(BaseBusinessContract):
    contract_id: str = "SEC-CONTRACT-004"
    canonical_rule_id: str = "SEC-LOGIC-003"

    def evaluate(self, tx: BusinessSecurityIRTransaction) -> ContractEvaluationResult:
        rule_spec = RuleRegistry.get(self.contract_id) or RuleRegistry.get(self.canonical_rule_id)
        invariant = rule_spec.invariant_specification if rule_spec else "forall op in HighValueMutations: ValidAtomicityWitness(op) or ValidIdempotencyWitness(op)"

        atom_witness = tx.atomicity_witness
        idemp_witness = tx.idempotency_witness

        if (
            (atom_witness is None or atom_witness.status == WitnessStatus.NOT_APPLICABLE)
            and (idemp_witness is None or idemp_witness.status == WitnessStatus.NOT_APPLICABLE)
        ):
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.NOT_APPLICABLE,
                broken_invariant=None,
                witness_status={"atomicity": "not_applicable"},
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation="Not Applicable: No shared mutable concurrent state in transaction scope.",
            )

        atomic_valid = bool(
            atom_witness
            and atom_witness.status == WitnessStatus.PROVED_PRESENT
            and atom_witness.dominates_critical_section
        )
        idempotency_valid = bool(
            idemp_witness
            and idemp_witness.status == WitnessStatus.PROVED_PRESENT
            and idemp_witness.dominates_mutation
            and idemp_witness.duplicate_branch_terminates
            and idemp_witness.registration_is_atomic
        )

        # The contract is a real disjunction: one valid mechanism is enough.
        if atomic_valid or idempotency_valid:
            mech = (
                atom_witness.mechanism
                if atomic_valid and atom_witness
                else idemp_witness.mechanism
                if idemp_witness
                else "unknown"
            )
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.PROVED_SAFE,
                broken_invariant=None,
                witness_status={
                    "atomicity_witness": atom_witness.to_dict() if atom_witness else None,
                    "idempotency_witness": idemp_witness.to_dict() if idemp_witness else None,
                },
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation=f"Proved Safe: Mutation protected by formal atomicity/idempotency witness ({mech}) with CFG dominance.",
            )

        # Do not turn an incomplete/opaque second mechanism into a violation
        # when the first mechanism is unknown.  This is important for dynamic
        # locks and external idempotency services.
        if (
            (atom_witness and atom_witness.status == WitnessStatus.UNKNOWN)
            or (idemp_witness and idemp_witness.status == WitnessStatus.UNKNOWN)
        ):
            explanation = (
                atom_witness.explanation
                if atom_witness and atom_witness.status == WitnessStatus.UNKNOWN
                else idemp_witness.explanation
                if idemp_witness
                else "Insufficient evidence regarding concurrency isolation."
            )
            return ContractEvaluationResult(
                contract_id=self.contract_id,
                rule_id=self.canonical_rule_id,
                verdict=ContractVerdict.UNKNOWN,
                broken_invariant=None,
                witness_status={
                    "atomicity_witness": atom_witness.to_dict() if atom_witness else None,
                    "idempotency_witness": idemp_witness.to_dict() if idemp_witness else None,
                },
                cpg_path=tx.cpg_path,
                cpg_path_edges=tx.cpg_path_edges,
                source_spans=tx.source_spans,
                framework_evidence=tx.framework_metadata,
                explanation=explanation,
            )

        # Both available mechanisms are explicitly absent or defective.
        return ContractEvaluationResult(
            contract_id=self.contract_id,
            rule_id=self.canonical_rule_id,
            verdict=ContractVerdict.PROVED_VIOLATION,
            broken_invariant=invariant,
            witness_status={
                "atomicity_witness": atom_witness.to_dict() if atom_witness else None,
                "idempotency_witness": idemp_witness.to_dict() if idemp_witness else None,
            },
            cpg_path=tx.cpg_path,
            cpg_path_edges=tx.cpg_path_edges,
            source_spans=tx.source_spans,
            framework_evidence=tx.framework_metadata,
            explanation="Proved Invariant Violation: No valid exclusive atomicity or idempotency witness covers the mutation.",
            suggested_patch="Enclose the mutation in a parsed exclusive transaction/lock or use an atomic idempotency registration.",
        )


# ── Business Contracts Solver ────────────────────────────────────────────────

class BusinessSecurityContractSolver:
    """Evaluates all registered business security contracts against BSIR transactions."""

    def __init__(self) -> None:
        self.contracts: List[BaseBusinessContract] = [
            ObjectTenantAuthzContract(),
            WorkflowStateTransitionContract(),
            ConservationAndBoundsContract(),
            ConcurrencyAtomicityContract(),
        ]

    def evaluate_transaction(self, tx: BusinessSecurityIRTransaction) -> List[ContractEvaluationResult]:
        results: List[ContractEvaluationResult] = []
        for contract in self.contracts:
            res = contract.evaluate(tx)
            results.append(res)
        return results

    def evaluate_transactions(self, txs: List[BusinessSecurityIRTransaction]) -> List[ContractEvaluationResult]:
        results: List[ContractEvaluationResult] = []
        for tx in txs:
            results.extend(self.evaluate_transaction(tx))
        return results
