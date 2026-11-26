"""Business Security Intermediate Representation (BSIR) for Global CPG.

Provides typed, domain-level intermediate representation of business operations,
capturing actors, tenants, resources, operations, pre/post states, authorization witnesses,
atomicity witnesses, idempotency witnesses, numeric bound witnesses, source spans, CFG dominance, and CPG edge paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


class BusinessOperationType(str, Enum):
    READ = "READ"
    WRITE = "WRITE"
    DELETE = "DELETE"
    TRANSFER = "TRANSFER"
    STATE_TRANSITION = "STATE_TRANSITION"
    REDEEM = "REDEEM"
    CHECKOUT = "CHECKOUT"
    WITHDRAW = "WITHDRAW"
    AUTHENTICATION = "AUTHENTICATION"
    UNKNOWN = "UNKNOWN"


class WitnessStatus(str, Enum):
    PROVED_PRESENT = "PROVED_PRESENT"
    PROVED_ABSENT = "PROVED_ABSENT"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class SourceSpan:
    file_path: str
    start_line: int
    end_line: int
    code_snippet: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "code_snippet": self.code_snippet,
        }


@dataclass
class CPGPathEdge:
    source_node: int
    target_node: int
    edge_type: str  # "CFG", "DFG", "CALL", "DOM"
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_node": self.source_node,
            "target_node": self.target_node,
            "edge_type": self.edge_type,
            "detail": self.detail,
        }


@dataclass
class AuthorizationWitness:
    status: WitnessStatus
    mechanism: str  # e.g., "session_tenant_dfg_binding", "post_fetch_owner_guard"
    actor_variable: Optional[str] = None
    tenant_variable: Optional[str] = None
    target_resource_id: Optional[str] = None
    role_only_bypass_detected: bool = False
    unscoped_lookup_detected: bool = False
    tenant_bound_to_actor: bool = False
    dominates_sink: bool = False
    evidence_nodes: List[int] = field(default_factory=list)
    dfg_path: List[int] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "mechanism": self.mechanism,
            "actor_variable": self.actor_variable,
            "tenant_variable": self.tenant_variable,
            "target_resource_id": self.target_resource_id,
            "role_only_bypass_detected": self.role_only_bypass_detected,
            "unscoped_lookup_detected": self.unscoped_lookup_detected,
            "tenant_bound_to_actor": self.tenant_bound_to_actor,
            "dominates_sink": self.dominates_sink,
            "evidence_nodes": self.evidence_nodes,
            "dfg_path": self.dfg_path,
            "explanation": self.explanation,
        }


@dataclass
class AtomicityWitness:
    status: WitnessStatus
    mechanism: str  # e.g., "dominating_with_lock", "pessimistic_row_lock", "gorm_tx_clause"
    lock_target: Optional[str] = None
    lock_node_id: Optional[int] = None
    mutation_node_id: Optional[int] = None
    dominates_critical_section: bool = False
    lock_released_before_mutation: bool = False
    evidence_nodes: List[int] = field(default_factory=list)
    release_node_id: Optional[int] = None
    protected_mutation_ids: List[int] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "mechanism": self.mechanism,
            "lock_target": self.lock_target,
            "lock_node_id": self.lock_node_id,
            "mutation_node_id": self.mutation_node_id,
            "dominates_critical_section": self.dominates_critical_section,
            "lock_released_before_mutation": self.lock_released_before_mutation,
            "evidence_nodes": self.evidence_nodes,
            "release_node_id": self.release_node_id,
            "protected_mutation_ids": self.protected_mutation_ids,
            "explanation": self.explanation,
        }


@dataclass
class IdempotencyWitness:
    status: WitnessStatus
    mechanism: str  # e.g., "query_branch_insert_dedup", "unique_key_constraint"
    key_variable: Optional[str] = None
    lookup_node_id: Optional[int] = None
    branch_node_id: Optional[int] = None
    mutation_node_id: Optional[int] = None
    has_lookup_and_branch: bool = False
    dominates_mutation: bool = False
    evidence_nodes: List[int] = field(default_factory=list)
    registration_node_id: Optional[int] = None
    duplicate_branch_terminates: bool = False
    registration_is_atomic: bool = False
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "mechanism": self.mechanism,
            "key_variable": self.key_variable,
            "lookup_node_id": self.lookup_node_id,
            "branch_node_id": self.branch_node_id,
            "mutation_node_id": self.mutation_node_id,
            "has_lookup_and_branch": self.has_lookup_and_branch,
            "dominates_mutation": self.dominates_mutation,
            "evidence_nodes": self.evidence_nodes,
            "registration_node_id": self.registration_node_id,
            "duplicate_branch_terminates": self.duplicate_branch_terminates,
            "registration_is_atomic": self.registration_is_atomic,
            "explanation": self.explanation,
        }


@dataclass
class NumericBoundWitness:
    status: WitnessStatus
    variable: str
    lower_bound_strictly_positive: bool  # strictly > 0 (NOT >= 0, NOT < 0)
    upper_bound_enforced: bool  # <= MAX_LIMIT
    price_source_is_server_authoritative: bool
    dominates_arithmetic: bool
    guard_node_id: Optional[int] = None
    arithmetic_node_id: Optional[int] = None
    evidence_nodes: List[int] = field(default_factory=list)
    checked_variables: List[str] = field(default_factory=list)
    missing_lower_bounds: List[str] = field(default_factory=list)
    missing_upper_bounds: List[str] = field(default_factory=list)
    untrusted_price_variables: List[str] = field(default_factory=list)
    source_provenance: Dict[str, str] = field(default_factory=dict)
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "variable": self.variable,
            "lower_bound_strictly_positive": self.lower_bound_strictly_positive,
            "upper_bound_enforced": self.upper_bound_enforced,
            "price_source_is_server_authoritative": self.price_source_is_server_authoritative,
            "dominates_arithmetic": self.dominates_arithmetic,
            "guard_node_id": self.guard_node_id,
            "arithmetic_node_id": self.arithmetic_node_id,
            "evidence_nodes": self.evidence_nodes,
            "checked_variables": self.checked_variables,
            "missing_lower_bounds": self.missing_lower_bounds,
            "missing_upper_bounds": self.missing_upper_bounds,
            "untrusted_price_variables": self.untrusted_price_variables,
            "source_provenance": self.source_provenance,
            "explanation": self.explanation,
        }


@dataclass
class BusinessEffect:
    effect_type: str  # e.g., "DB_MUTATE", "STATE_ASSIGN", "BALANCE_DEDUCT", "EXTERNAL_DISPATCH"
    target_entity: str
    target_field: str
    mutation_expression: str
    node_id: int
    line_number: int
    file_path: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "effect_type": self.effect_type,
            "target_entity": self.target_entity,
            "target_field": self.target_field,
            "mutation_expression": self.mutation_expression,
            "node_id": self.node_id,
            "line_number": self.line_number,
            "file_path": self.file_path,
        }


@dataclass
class BusinessSecurityIRTransaction:
    """Represents a single end-to-end business transaction extracted from CPG facts."""

    transaction_id: str
    entry_function: str
    entry_file: str
    scope_qualname: str
    operation: BusinessOperationType
    actor: Optional[str] = None
    tenant: Optional[str] = None
    resource: Optional[str] = None
    pre_state: Dict[str, Any] = field(default_factory=dict)
    post_state: Dict[str, Any] = field(default_factory=dict)
    authorization_witness: Optional[AuthorizationWitness] = None
    atomicity_witness: Optional[AtomicityWitness] = None
    idempotency_witness: Optional[IdempotencyWitness] = None
    numeric_bound_witness: Optional[NumericBoundWitness] = None
    effects: List[BusinessEffect] = field(default_factory=list)
    source_spans: List[SourceSpan] = field(default_factory=list)
    cpg_path_edges: List[CPGPathEdge] = field(default_factory=list)
    cpg_path: List[int] = field(default_factory=list)
    framework_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "entry_function": self.entry_function,
            "entry_file": self.entry_file,
            "scope_qualname": self.scope_qualname,
            "operation": self.operation.value,
            "actor": self.actor,
            "tenant": self.tenant,
            "resource": self.resource,
            "pre_state": self.pre_state,
            "post_state": self.post_state,
            "authorization_witness": self.authorization_witness.to_dict() if self.authorization_witness else None,
            "atomicity_witness": self.atomicity_witness.to_dict() if self.atomicity_witness else None,
            "idempotency_witness": self.idempotency_witness.to_dict() if self.idempotency_witness else None,
            "numeric_bound_witness": self.numeric_bound_witness.to_dict() if self.numeric_bound_witness else None,
            "effects": [e.to_dict() for e in self.effects],
            "source_spans": [s.to_dict() for s in self.source_spans],
            "cpg_path_edges": [e.to_dict() for e in self.cpg_path_edges],
            "cpg_path": self.cpg_path,
            "framework_metadata": self.framework_metadata,
        }
