"""Library Contract Intermediate Representation (IR) and Provenance Hierarchy.

Defines the contract schema and provenance classification for analyzing open-source
JavaScript/TypeScript library security invariants across 8 logic vulnerability classes:
1. Validation vs Use Inconsistency (LIB-CONTRACT-001 / LIB-LOGIC-001)
2. Security Options Precedence (LIB-CONTRACT-002 / LIB-LOGIC-002)
3. Multi-Entrypoint Inconsistency (LIB-CONTRACT-003 / LIB-LOGIC-003)
4. State Machine Lifecycle (LIB-CONTRACT-004 / LIB-LOGIC-004)
5. Async Timing & Duplicate Callback Execution (LIB-CONTRACT-005 / LIB-LOGIC-005)
6. Cache & Identity Confusion (LIB-CONTRACT-006 / LIB-LOGIC-006)
7. Numeric & Resource Bounds (LIB-CONTRACT-007 / LIB-LOGIC-007)
8. Object Merge & Prototype Semantics (LIB-CONTRACT-008 / LIB-LOGIC-008)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


class ContractProvenance(str, Enum):
    """Source tier for a security contract specification."""
    TYPESCRIPT_TYPE_ASSERTION = "typescript_type_assertion"
    TEST_ORACLE_FIXED_PAIR = "test_oracle_fixed_pair"
    JSDOC_DOCUMENTATION = "jsdoc_documentation"
    NAMING_HEURISTIC_DISCOVERY = "naming_heuristic_discovery"


class ProvenanceLevel(str, Enum):
    """Trustworthiness level for contract provenance."""
    HIGH = "high"       # TypeScript types, explicit asserts, fixed version pairs
    MEDIUM = "medium"   # JSDoc, README specifications
    LOW = "low"         # Naming heuristics (discovery only, cannot prove safe)


def get_provenance_level(prov: ContractProvenance) -> ProvenanceLevel:
    """Maps contract provenance to its authoritative trust level."""
    if prov in (ContractProvenance.TYPESCRIPT_TYPE_ASSERTION, ContractProvenance.TEST_ORACLE_FIXED_PAIR):
        return ProvenanceLevel.HIGH
    if prov == ContractProvenance.JSDOC_DOCUMENTATION:
        return ProvenanceLevel.MEDIUM
    return ProvenanceLevel.LOW


class LibraryContractCategory(str, Enum):
    """The 8 core logic vulnerability contract categories for open source JS libraries."""
    VALIDATION_VS_USE_DESYNC = "validation_vs_use_desync"
    SECURITY_OPTIONS_PRECEDENCE = "security_options_precedence"
    MULTI_ENTRYPOINT_INCONSISTENCY = "multi_entrypoint_inconsistency"
    STATE_MACHINE_LIFECYCLE = "state_machine_lifecycle"
    ASYNC_TIMING_DUPLICATE_EXECUTION = "async_timing_duplicate_execution"
    CACHE_IDENTITY_CONFUSION = "cache_identity_confusion"
    NUMERIC_RESOURCE_BOUNDS = "numeric_resource_bounds"
    OBJECT_MERGE_PROTOTYPE_SEMANTICS = "object_merge_prototype_semantics"


class LibraryContractVerdict(str, Enum):
    """Four-value verdict for library security contract evaluation."""
    PROVED_SAFE = "proved_safe"
    CANDIDATE_VIOLATION = "candidate_violation"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


# Mapping from category to canonical rule ID and contract ID
CATEGORY_TO_RULE_MAP: Dict[LibraryContractCategory, Tuple[str, str]] = {
    LibraryContractCategory.VALIDATION_VS_USE_DESYNC: ("LIB-CONTRACT-001", "LIB-LOGIC-001"),
    LibraryContractCategory.SECURITY_OPTIONS_PRECEDENCE: ("LIB-CONTRACT-002", "LIB-LOGIC-002"),
    LibraryContractCategory.MULTI_ENTRYPOINT_INCONSISTENCY: ("LIB-CONTRACT-003", "LIB-LOGIC-003"),
    LibraryContractCategory.STATE_MACHINE_LIFECYCLE: ("LIB-CONTRACT-004", "LIB-LOGIC-004"),
    LibraryContractCategory.ASYNC_TIMING_DUPLICATE_EXECUTION: ("LIB-CONTRACT-005", "LIB-LOGIC-005"),
    LibraryContractCategory.CACHE_IDENTITY_CONFUSION: ("LIB-CONTRACT-006", "LIB-LOGIC-006"),
    LibraryContractCategory.NUMERIC_RESOURCE_BOUNDS: ("LIB-CONTRACT-007", "LIB-LOGIC-007"),
    LibraryContractCategory.OBJECT_MERGE_PROTOTYPE_SEMANTICS: ("LIB-CONTRACT-008", "LIB-LOGIC-008"),
}


@dataclass
class LibraryContractIR:
    """Unified Intermediate Representation for open source library security contracts."""
    contract_id: str
    rule_id: str
    package_name: str
    public_entry: str
    entry_file: str
    category: LibraryContractCategory
    provenance: ContractProvenance
    input_schema: Dict[str, Any] = field(default_factory=dict)
    normalization_steps: List[Dict[str, Any]] = field(default_factory=list)
    validation_guards: List[Dict[str, Any]] = field(default_factory=list)
    security_options: Dict[str, Any] = field(default_factory=dict)
    state_before: Optional[str] = None
    state_after: Optional[str] = None
    side_effects: List[Dict[str, Any]] = field(default_factory=list)
    async_events: List[str] = field(default_factory=list)
    callback_count_expected: Optional[int] = None
    callback_invocations_detected: List[Dict[str, Any]] = field(default_factory=list)
    cache_identity: Optional[Dict[str, Any]] = None
    error_contract: Optional[Dict[str, Any]] = None
    cross_module_path: List[int] = field(default_factory=list)
    participating_files: List[str] = field(default_factory=list)
    has_dynamic_opaque_construct: bool = False
    dynamic_construct_details: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "rule_id": self.rule_id,
            "package_name": self.package_name,
            "public_entry": self.public_entry,
            "entry_file": self.entry_file,
            "category": self.category.value,
            "provenance": self.provenance.value,
            "provenance_level": get_provenance_level(self.provenance).value,
            "input_schema": self.input_schema,
            "normalization_steps": self.normalization_steps,
            "validation_guards": self.validation_guards,
            "security_options": self.security_options,
            "state_before": self.state_before,
            "state_after": self.state_after,
            "side_effects": self.side_effects,
            "async_events": self.async_events,
            "callback_count_expected": self.callback_count_expected,
            "callback_invocations_detected": self.callback_invocations_detected,
            "cache_identity": self.cache_identity,
            "error_contract": self.error_contract,
            "cross_module_path": self.cross_module_path,
            "participating_files": self.participating_files,
            "has_dynamic_opaque_construct": self.has_dynamic_opaque_construct,
            "dynamic_construct_details": self.dynamic_construct_details,
            "metadata": self.metadata,
        }


@dataclass
class LibraryContractEvaluationResult:
    """Formal static solver evaluation result for a library security contract."""
    contract_id: str
    rule_id: str
    category: LibraryContractCategory
    verdict: LibraryContractVerdict
    public_entry: str
    broken_invariant: Optional[str] = None
    provenance: ContractProvenance = ContractProvenance.NAMING_HEURISTIC_DISCOVERY
    provenance_level: ProvenanceLevel = ProvenanceLevel.LOW
    evidence_nodes: List[int] = field(default_factory=list)
    participating_files: List[str] = field(default_factory=list)
    explanation: str = ""
    suggested_patch: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "rule_id": self.rule_id,
            "category": self.category.value,
            "verdict": self.verdict.value,
            "public_entry": self.public_entry,
            "broken_invariant": self.broken_invariant,
            "provenance": self.provenance.value,
            "provenance_level": self.provenance_level.value,
            "evidence_nodes": self.evidence_nodes,
            "participating_files": self.participating_files,
            "explanation": self.explanation,
            "suggested_patch": self.suggested_patch,
        }
