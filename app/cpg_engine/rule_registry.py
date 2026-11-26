"""Canonical RuleSpec Registry for BlackBoxAnalyze.

Provides an audited, immutable, single-source-of-truth registry for all
formal logic flaw rules, framework semantic checkers, and business security contracts.
Enforces strict rule ID uniqueness, consistent categorization, and invariant specifications.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class RuleCategory(str, Enum):
    LOGIC = "LOGIC"
    FRAMEWORK = "FRAMEWORK"
    CONTRACT = "CONTRACT"


class RuleSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFORMATIONAL = "INFORMATIONAL"


@dataclass(frozen=True)
class RuleSpec:
    rule_id: str
    name: str
    category: RuleCategory
    severity: RuleSeverity
    cwe_id: Optional[str]
    description: str
    invariant_specification: str
    required_witnesses: Tuple[str, ...]
    remediation_pattern: str

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise ValueError("RuleSpec.rule_id cannot be empty")
        if not self.name:
            raise ValueError("RuleSpec.name cannot be empty")


class RuleRegistry:
    """Singleton-style central registry for all formal security rules and contracts."""

    _registry: Dict[str, RuleSpec] = {}

    @classmethod
    def register(cls, spec: RuleSpec) -> None:
        if spec.rule_id in cls._registry:
            existing = cls._registry[spec.rule_id]
            if existing != spec:
                raise ValueError(
                    f"Rule ID collision detected for '{spec.rule_id}'. "
                    f"Existing: '{existing.name}' vs New: '{spec.name}'. Rule IDs must be unique and immutable."
                )
            return
        cls._registry[spec.rule_id] = spec

    @classmethod
    def get(cls, rule_id: str) -> Optional[RuleSpec]:
        return cls._registry.get(rule_id)

    @classmethod
    def require(cls, rule_id: str) -> RuleSpec:
        spec = cls.get(rule_id)
        if spec is None:
            raise KeyError(f"Rule ID '{rule_id}' is not registered in RuleRegistry")
        return spec

    @classmethod
    def list_all(cls) -> List[RuleSpec]:
        return list(cls._registry.values())

    @classmethod
    def list_by_category(cls, category: RuleCategory) -> List[RuleSpec]:
        return [r for r in cls._registry.values() if r.category == category]

    @classmethod
    def clear(cls) -> None:
        """Testing utility to clear registry."""
        cls._registry.clear()

    @classmethod
    def initialize_default_rules(cls) -> None:
        """Initializes all canonical rules and contracts with zero ID conflicts."""
        # ── 1. Core Logic Vulnerability Rules (SEC-LOGIC-001 ~ 008) ──────────
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-001",
                name="Decode/Normalization Sequence Desync",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-172",
                description="Sanitization or keyword check occurs BEFORE decoding or character normalization.",
                invariant_specification="order(decode(x)) < order(sanitize(x))",
                required_witnesses=("decode_before_sanitize_witness",),
                remediation_pattern="Normalize and unescape all inputs prior to applying validation filters.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-002",
                name="Unanchored Path Prefix Match Traversal",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-22",
                description="Path validation uses unanchored prefix matching without resolving relative directory traversal sequences.",
                invariant_specification="forall path in targets: realpath(path).startswith(canonical_root)",
                required_witnesses=("path_canonicalization_witness",),
                remediation_pattern="Resolve paths using os.path.realpath() and check prefix against canonical root.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-003",
                name="Check-Then-Act TOCTOU Race Condition",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-367",
                description="Balance, quota, or status is verified and mutated without exclusive transaction row locks or mutexes.",
                invariant_specification="atomicity_scope(read(resource), mutate(resource)) == True",
                required_witnesses=("atomicity_witness",),
                remediation_pattern="Execute read-modify-write inside serializable transaction with SELECT FOR UPDATE or mutex.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-004",
                name="Workflow State Machine Transition Bypass",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-840",
                description="State transition permits terminal or privileged states without validating prerequisite workflow state.",
                invariant_specification="target_state == S_NEXT ==> current_state in valid_predecessors(S_NEXT)",
                required_witnesses=("pre_state_witness",),
                remediation_pattern="Assert current state matches expected prerequisite state prior to assigning new state.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-005",
                name="Unbounded / Negative Parameter Manipulation",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-1284",
                description="Financial, quantity, or balance calculation accepts non-positive or unbounded numeric values.",
                invariant_specification="forall amount in financial_ops: amount > 0 and amount <= MAX_LIMIT",
                required_witnesses=("numeric_bound_witness",),
                remediation_pattern="Enforce positive non-zero lower bound (amount > 0) at entry boundary.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-006",
                name="Insecure Direct Object Reference (IDOR) / Missing Tenant Scope",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-639",
                description="Object accessed or mutated by identifier without constraining query to caller tenant/user scope.",
                invariant_specification="forall resource in accessed_items: resource.owner == actor or resource.tenant == actor.tenant",
                required_witnesses=("authorization_witness",),
                remediation_pattern="Include caller session user/tenant ID in database query predicate.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-007",
                name="Non-Recursive Blacklist Stripping Bypass",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.MEDIUM,
                cwe_id="CWE-116",
                description="Single-pass string replacement or naive regex strip reconstructs forbidden tokens upon nested payloads.",
                invariant_specification="sanitize(nested(T)) does not yield T",
                required_witnesses=("recursive_or_whitelist_witness",),
                remediation_pattern="Use strict allowlist validation or recursive token elimination.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-008",
                name="Case-Sensitivity Desync Keyword Bypass",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.MEDIUM,
                cwe_id="CWE-178",
                description="Identifier or privilege comparison does not normalize character casing, allowing mixed-case bypass.",
                invariant_specification="compare(lower(input), lower(expected)) == True",
                required_witnesses=("case_normalization_witness",),
                remediation_pattern="Normalize string casing with .lower() or use case-insensitive regular expressions.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-009",
                name="Unsafe Object Deserialization",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-502",
                description="Deserialization of untrusted input performed without strict type allowlisting or safe parser isolation.",
                invariant_specification="forall obj in DeserializedInputs: IsAllowlistedType(obj.type)",
                required_witnesses=("type_allowlist_witness",),
                remediation_pattern="Avoid native language object deserialization on untrusted data; use strict JSON/Protobuf schemas.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-LOGIC-010",
                name="Unsanitized Direct Source-to-Sink Taint Flow",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-20",
                description="External user input flows directly into sensitive execution or query sinks without intermediate validation.",
                invariant_specification="forall sink in Sinks: ReachableFrom(Source) ==> HasSanitizer(Path(Source, sink))",
                required_witnesses=("sanitizer_witness",),
                remediation_pattern="Validate input against a strict whitelist before executing sink operation.",
            )
        )

        # ── 2. Framework Semantic Rules (SEC-FRAMEWORK-001 ~ 006) ────────────
        cls.register(
            RuleSpec(
                rule_id="SEC-FRAMEWORK-001",
                name="Spring @Transactional Self-Invocation Proxy Bypass",
                category=RuleCategory.FRAMEWORK,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-670",
                description="Internal method call via 'this' bypasses Spring AOP transactional proxy.",
                invariant_specification="callee in transactional_methods ==> caller_channel == proxy_bean",
                required_witnesses=("proxy_demarcation_witness",),
                remediation_pattern="Inject self-proxy bean (@Autowired SelfService self) or extract into separate service.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-FRAMEWORK-002",
                name="Spring @Transactional Missing Pessimistic Write Lock (TOCTOU)",
                category=RuleCategory.FRAMEWORK,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-367",
                description="Spring @Transactional method performs read-modify-write on shared financial/inventory entity without pessimistic row lock.",
                invariant_specification="has_tx(method) and is_concurrent_entity(E) ==> has_pessimistic_lock(query(E))",
                required_witnesses=("atomicity_witness",),
                remediation_pattern="Use repository.findByIdForUpdate(id) with @Lock(LockModeType.PESSIMISTIC_WRITE).",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-FRAMEWORK-003",
                name="Spring @Transactional on Non-Public Method",
                category=RuleCategory.FRAMEWORK,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-670",
                description="Non-public method annotated with @Transactional is ignored by Spring dynamic proxies.",
                invariant_specification="has_tx_annotation(M) ==> M.visibility == 'public'",
                required_witnesses=("public_visibility_witness",),
                remediation_pattern="Change method visibility to 'public' or configure AspectJ compile-time weaving.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-FRAMEWORK-004",
                name="GORM Transaction Global DB Handle Leak",
                category=RuleCategory.FRAMEWORK,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-670",
                description="Inside GORM db.Transaction closure, operations executed on global 'db' handle instead of 'tx' parameter.",
                invariant_specification="in_tx_closure(op) ==> op.target_handle == tx_context_param",
                required_witnesses=("tx_handle_binding_witness",),
                remediation_pattern="Replace all global db calls inside transaction closure with the closure parameter tx.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-FRAMEWORK-005",
                name="GORM Read-Modify-Write Missing Row Locking Clause",
                category=RuleCategory.FRAMEWORK,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-367",
                description="GORM queries financial or inventory record and updates it without clause.Locking{Strength: 'UPDATE'}.",
                invariant_specification="gorm_read(E) followed by gorm_update(E) ==> has_clause_locking(E)",
                required_witnesses=("atomicity_witness",),
                remediation_pattern="Add tx.Clauses(clause.Locking{Strength: 'UPDATE'}).First(&entity).",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-FRAMEWORK-006",
                name="Gin Handler In-Memory State Race Condition",
                category=RuleCategory.FRAMEWORK,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-362",
                description="Gin route handler mutates in-memory variables concurrently across goroutines without sync.Mutex.",
                invariant_specification="is_gin_handler(H) and in_memory_mutation(V) ==> has_mutex_lock(V)",
                required_witnesses=("atomicity_witness",),
                remediation_pattern="Protect in-memory shared mutations with sync.Mutex lock/unlock.",
            )
        )

        # ── 3. Business Security Contract Invariants (SEC-CONTRACT-001 ~ 004) ─
        cls.register(
            RuleSpec(
                rule_id="SEC-CONTRACT-001",
                name="Object/Tenant Authorization Binding Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-639",
                description="Formally proves that every resource access, mutation, or deletion binds the caller identity/tenant with the resource.",
                invariant_specification="forall op in ResourceOps: ValidAuthzWitness(actor, tenant, op.resource)",
                required_witnesses=("authorization_witness",),
                remediation_pattern="Bind resource query to session principal: WHERE id = ? AND tenant_id = ?.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-CONTRACT-002",
                name="Workflow State Transition Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-840",
                description="Formally proves valid state transition graph from -> to, prerequisite verification, and terminal state immutability.",
                invariant_specification="forall trans in StateTransitions: trans.from in ValidPredecessors(trans.to) and ValidPreStateWitness(trans)",
                required_witnesses=("pre_state_witness",),
                remediation_pattern="Assert item.status == VALID_PREDECESSOR before transitioning to target state.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-CONTRACT-003",
                name="Amount/Inventory/Points Conservation Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-1284",
                description="Formally proves strictly positive numeric lower bounds (>0), server-side authoritative pricing, and conservation.",
                invariant_specification="forall param in FinancialParams: param > 0 and Source(price) == ServerCatalog",
                required_witnesses=("numeric_bound_witness", "price_authority_witness"),
                remediation_pattern="Validate amount > 0 and compute pricing authoritatively on server.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="SEC-CONTRACT-004",
                name="Concurrency Atomicity & Idempotency Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-367",
                description="Formally proves that high-value mutations possess exclusive transaction locks, version CAS, or idempotency keys.",
                invariant_specification="forall op in HighValueMutations: ValidAtomicityWitness(op) or ValidIdempotencyWitness(op)",
                required_witnesses=("atomicity_witness", "idempotency_witness"),
                remediation_pattern="Wrap mutation in serializable transaction with row-level exclusive lock or idempotency check.",
            )
        )

        # ── 4. Open-Source JS/TS Library Logic Rules (LIB-LOGIC-001 ~ 008) ────
        cls.register(
            RuleSpec(
                rule_id="LIB-LOGIC-001",
                name="Validation vs Use Sequence Desync",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-172",
                description="Validation or boundary check occurs before normalization/decoding, allowing payload bypass.",
                invariant_specification="forall path in DataFlow: Validated(Normalized(input)) dominates SinkOperation",
                required_witnesses=("normalization_witness", "validation_guard_witness"),
                remediation_pattern="Normalize and decode input before applying security validation guards.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-LOGIC-002",
                name="Security Options Precedence Inversion",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-1188",
                description="Explicit caller security options (strict, safe, verify) are overridden by default fallbacks or nested spreading.",
                invariant_specification="caller_options.strict takes precedence over default_options.strict",
                required_witnesses=("options_precedence_witness",),
                remediation_pattern="Use nullish coalescing (options.strict ?? defaultOpts.strict) with user option priority.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-LOGIC-003",
                name="Multi-Entrypoint Security Validation Inconsistency",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-1025",
                description="Public exported companion entrypoints (e.g. parseAsync, stream) omit validation enforced in primary entrypoint.",
                invariant_specification="forall entry in PublicExports: EnforcesSharedValidationPipeline(entry)",
                required_witnesses=("multi_entrypoint_witness",),
                remediation_pattern="Route all exported synchronous and asynchronous entrypoints through a unified validator.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-LOGIC-004",
                name="State Machine Lifecycle Invariant Violation",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-840",
                description="Stateful library operations executed before initialization, after closure, or during broken error states.",
                invariant_specification="forall op in StatefulOps: PreconditionGuard(op.state) dominates op",
                required_witnesses=("state_lifecycle_witness",),
                remediation_pattern="Assert resource state (e.g. !this.closed && this.initialized) before executing operations.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-LOGIC-005",
                name="Async Timing & Duplicate Callback Invocation",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-362",
                description="Callback invoked multiple times across error and success control flow branches.",
                invariant_specification="count(CallbackInvocationsPerExecution) == 1",
                required_witnesses=("callback_count_witness",),
                remediation_pattern="Ensure return statement precedes error callback invocation: return cb(err);",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-LOGIC-006",
                name="Cache Key & Security Context Identity Confusion",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-524",
                description="Cache key derivation omits security options, credentials, or tenant identity.",
                invariant_specification="CacheKey(req) == Hash(req.url, req.auth_context, req.security_options)",
                required_witnesses=("cache_identity_witness",),
                remediation_pattern="Include caller authentication context and security flags into composite cache key hash.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-LOGIC-007",
                name="Numeric & Resource Boundary Violation",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-1284",
                description="Numeric length, offset, count, or quota missing strictly positive lower bound or allowing overflow.",
                invariant_specification="param > 0 and param <= MAX_LIMIT",
                required_witnesses=("numeric_bound_witness",),
                remediation_pattern="Enforce strictly positive lower bound (> 0) and finite upper bound on numeric parameters.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-LOGIC-008",
                name="Object Merge Prototype & Getter Semantics",
                category=RuleCategory.LOGIC,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-1321",
                description="Recursive object clone or merge copies keys without filtering __proto__ or constructor keys.",
                invariant_specification="forall key in MergedKeys: key not in {'__proto__', 'constructor', 'prototype'}",
                required_witnesses=("prototype_filter_witness",),
                remediation_pattern="Filter dangerous keys: if (k === '__proto__' || k === 'constructor') continue;",
            )
        )

        # ── 5. Open-Source JS/TS Library Security Contracts (LIB-CONTRACT-001 ~ 008)
        cls.register(
            RuleSpec(
                rule_id="LIB-CONTRACT-001",
                name="Library Validation vs Use Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-172",
                description="Formally proves that normalized/decoded inputs are validated before consumption by sinks.",
                invariant_specification="forall input in PublicAPI: Validated(Normalized(input))",
                required_witnesses=("validation_vs_use_witness",),
                remediation_pattern="Normalize first, then validate before sink consumption.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-CONTRACT-002",
                name="Library Security Options Precedence Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-1188",
                description="Formally proves that caller security configuration options cannot be overridden by defaults.",
                invariant_specification="options.strict taking precedence over default_opts.strict",
                required_witnesses=("options_precedence_witness",),
                remediation_pattern="Preserve caller options with explicit nullish coalescing.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-CONTRACT-003",
                name="Library Multi-Entrypoint Consistency Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-1025",
                description="Formally proves that all exported API variants enforce equivalent security validation.",
                invariant_specification="forall entrypoint in Exports: ValidatesEquivalently(entrypoint)",
                required_witnesses=("multi_entrypoint_witness",),
                remediation_pattern="Route all entrypoints through common validation core.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-CONTRACT-004",
                name="Library State Machine Lifecycle Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-840",
                description="Formally proves state preconditions dominate stateful mutations and prevent write-after-close.",
                invariant_specification="forall op in StateOps: op.precondition in ValidStates(op)",
                required_witnesses=("state_lifecycle_witness",),
                remediation_pattern="Guard operations against closed or uninitialized states.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-CONTRACT-005",
                name="Library Async Timing & Singularity Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-362",
                description="Formally proves callback invocation singularity (exactly once per invocation path).",
                invariant_specification="count(callbacks) == 1",
                required_witnesses=("callback_count_witness",),
                remediation_pattern="Use return statements on error callbacks.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-CONTRACT-006",
                name="Library Cache Identity Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.HIGH,
                cwe_id="CWE-524",
                description="Formally proves cache key includes complete security and identity parameters.",
                invariant_specification="CacheKey includes (url, auth, options)",
                required_witnesses=("cache_identity_witness",),
                remediation_pattern="Include security context in composite cache key.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-CONTRACT-007",
                name="Library Numeric Bounds Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-1284",
                description="Formally proves numeric parameters maintain strictly positive lower bounds and limits.",
                invariant_specification="param > 0 and param <= MAX",
                required_witnesses=("numeric_bound_witness",),
                remediation_pattern="Enforce strict positive bounds (> 0) on counts and lengths.",
            )
        )
        cls.register(
            RuleSpec(
                rule_id="LIB-CONTRACT-008",
                name="Library Object Merge Prototype Contract",
                category=RuleCategory.CONTRACT,
                severity=RuleSeverity.CRITICAL,
                cwe_id="CWE-1321",
                description="Formally proves recursive merge filters dangerous __proto__ and constructor keys.",
                invariant_specification="forall key in MergedKeys: key != '__proto__' and key != 'constructor'",
                required_witnesses=("prototype_filter_witness",),
                remediation_pattern="Filter __proto__ and constructor before recursive merge assignment.",
            )
        )


# Automatically initialize default rule specifications upon module load
RuleRegistry.initialize_default_rules()

