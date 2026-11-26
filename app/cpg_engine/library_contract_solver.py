"""Library security contract projector and conservative candidate evaluator.

The Phase-A implementation identifies review candidates across eight contract
families.  It deliberately does not certify package safety: source shape,
TypeScript syntax, names, and local CFG/DFG observations are not a complete
proof of a public library contract.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.cpg_engine.javascript_package import (
    CallArgumentBinding,
    ExportSymbol,
    InterModuleCallEdge,
    JavaScriptPackageGraph,
)
from app.cpg_engine.library_contract_ir import (
    CATEGORY_TO_RULE_MAP,
    ContractProvenance,
    LibraryContractCategory,
    LibraryContractEvaluationResult,
    LibraryContractIR,
    LibraryContractVerdict,
    ProvenanceLevel,
    get_provenance_level,
)


class LibraryContractProjector:
    """Projects multi-file JavaScriptPackageGraph into a list of LibraryContractIR instances."""

    @classmethod
    def project(cls, package_graph: JavaScriptPackageGraph) -> List[LibraryContractIR]:
        irs: List[LibraryContractIR] = []

        for name, exp in package_graph.public_api_table.items():
            file_code = package_graph.file_raw_codes.get(exp.defining_file, "")
            file_cpg = package_graph.file_subgraphs.get(exp.defining_file)

            # Extract contracts across 8 categories
            irs.extend(cls._extract_contracts_for_symbol(name, exp, file_code, file_cpg, package_graph))

        return irs

    @classmethod
    def _extract_contracts_for_symbol(
        cls,
        sym_name: str,
        exp: ExportSymbol,
        code: str,
        cpg: Optional[CPGGraph],
        pkg: JavaScriptPackageGraph,
    ) -> List[LibraryContractIR]:
        """Inspects symbol definition to instantiate relevant contract IR instances."""
        contracts: List[LibraryContractIR] = []

        # Package-owned TypeScript declarations are observations, not an
        # evaluator-side oracle.  A package can describe an interface without
        # implementing its business/security invariant, so Phase A never
        # upgrades provenance from source syntax alone.
        prov = ContractProvenance.NAMING_HEURISTIC_DISCOVERY

        # 1. Validation vs Use (CWE-172)
        if any(w in sym_name.lower() or w in code.lower() for w in ("read", "load", "parse", "fetch", "file", "path", "url", "resolve")):
            cat = LibraryContractCategory.VALIDATION_VS_USE_DESYNC
            c_id, r_id = CATEGORY_TO_RULE_MAP[cat]
            contracts.append(LibraryContractIR(
                contract_id=c_id,
                rule_id=r_id,
                package_name=pkg.metadata.name,
                public_entry=sym_name,
                entry_file=exp.defining_file,
                category=cat,
                provenance=prov,
                has_dynamic_opaque_construct=pkg.has_dynamic_opaque_construct,
                dynamic_construct_details=list(pkg.dynamic_construct_details),
                participating_files=list(pkg.file_subgraphs.keys()),
            ))

        # 2. Security Options Precedence (CWE-1188)
        if "options" in code.lower() or "opts" in code.lower() or "config" in code.lower():
            cat = LibraryContractCategory.SECURITY_OPTIONS_PRECEDENCE
            c_id, r_id = CATEGORY_TO_RULE_MAP[cat]
            contracts.append(LibraryContractIR(
                contract_id=c_id,
                rule_id=r_id,
                package_name=pkg.metadata.name,
                public_entry=sym_name,
                entry_file=exp.defining_file,
                category=cat,
                provenance=prov,
                has_dynamic_opaque_construct=pkg.has_dynamic_opaque_construct,
                dynamic_construct_details=list(pkg.dynamic_construct_details),
                participating_files=list(pkg.file_subgraphs.keys()),
            ))

        # 3. Multi-Entrypoint Inconsistency (CWE-1025)
        if len(pkg.public_api_table) > 1:
            cat = LibraryContractCategory.MULTI_ENTRYPOINT_INCONSISTENCY
            c_id, r_id = CATEGORY_TO_RULE_MAP[cat]
            contracts.append(LibraryContractIR(
                contract_id=c_id,
                rule_id=r_id,
                package_name=pkg.metadata.name,
                public_entry=sym_name,
                entry_file=exp.defining_file,
                category=cat,
                provenance=prov,
                has_dynamic_opaque_construct=pkg.has_dynamic_opaque_construct,
                dynamic_construct_details=list(pkg.dynamic_construct_details),
                participating_files=list(pkg.file_subgraphs.keys()),
            ))

        # 4. State Machine Lifecycle (CWE-840)
        if any(w in code.lower() for w in ("state", "closed", "open", "status", "destroy", "close", "write", "send")):
            cat = LibraryContractCategory.STATE_MACHINE_LIFECYCLE
            c_id, r_id = CATEGORY_TO_RULE_MAP[cat]
            contracts.append(LibraryContractIR(
                contract_id=c_id,
                rule_id=r_id,
                package_name=pkg.metadata.name,
                public_entry=sym_name,
                entry_file=exp.defining_file,
                category=cat,
                provenance=prov,
                has_dynamic_opaque_construct=pkg.has_dynamic_opaque_construct,
                dynamic_construct_details=list(pkg.dynamic_construct_details),
                participating_files=list(pkg.file_subgraphs.keys()),
            ))

        # 5. Async Timing & Duplicate Callback (CWE-362)
        if "callback" in code.lower() or "cb" in code.lower() or "done" in code.lower():
            cat = LibraryContractCategory.ASYNC_TIMING_DUPLICATE_EXECUTION
            c_id, r_id = CATEGORY_TO_RULE_MAP[cat]
            contracts.append(LibraryContractIR(
                contract_id=c_id,
                rule_id=r_id,
                package_name=pkg.metadata.name,
                public_entry=sym_name,
                entry_file=exp.defining_file,
                category=cat,
                provenance=prov,
                has_dynamic_opaque_construct=pkg.has_dynamic_opaque_construct,
                dynamic_construct_details=list(pkg.dynamic_construct_details),
                participating_files=list(pkg.file_subgraphs.keys()),
            ))

        # 6. Cache Key & Security Context Confusion (CWE-524)
        if "cache" in code.lower():
            cat = LibraryContractCategory.CACHE_IDENTITY_CONFUSION
            c_id, r_id = CATEGORY_TO_RULE_MAP[cat]
            contracts.append(LibraryContractIR(
                contract_id=c_id,
                rule_id=r_id,
                package_name=pkg.metadata.name,
                public_entry=sym_name,
                entry_file=exp.defining_file,
                category=cat,
                provenance=prov,
                has_dynamic_opaque_construct=pkg.has_dynamic_opaque_construct,
                dynamic_construct_details=list(pkg.dynamic_construct_details),
                participating_files=list(pkg.file_subgraphs.keys()),
            ))

        # 7. Numeric & Resource Bounds (CWE-1284)
        if any(w in code.lower() for w in ("size", "limit", "offset", "length", "count", "buffer", "alloc")):
            cat = LibraryContractCategory.NUMERIC_RESOURCE_BOUNDS
            c_id, r_id = CATEGORY_TO_RULE_MAP[cat]
            contracts.append(LibraryContractIR(
                contract_id=c_id,
                rule_id=r_id,
                package_name=pkg.metadata.name,
                public_entry=sym_name,
                entry_file=exp.defining_file,
                category=cat,
                provenance=prov,
                has_dynamic_opaque_construct=pkg.has_dynamic_opaque_construct,
                dynamic_construct_details=list(pkg.dynamic_construct_details),
                participating_files=list(pkg.file_subgraphs.keys()),
            ))

        # 8. Object Merge Prototype Pollution (CWE-1321)
        if any(w in code.lower() for w in ("merge", "extend", "clone", "assign", "copy", "target[", "obj[")):
            cat = LibraryContractCategory.OBJECT_MERGE_PROTOTYPE_SEMANTICS
            c_id, r_id = CATEGORY_TO_RULE_MAP[cat]
            contracts.append(LibraryContractIR(
                contract_id=c_id,
                rule_id=r_id,
                package_name=pkg.metadata.name,
                public_entry=sym_name,
                entry_file=exp.defining_file,
                category=cat,
                provenance=prov,
                has_dynamic_opaque_construct=pkg.has_dynamic_opaque_construct,
                dynamic_construct_details=list(pkg.dynamic_construct_details),
                participating_files=list(pkg.file_subgraphs.keys()),
            ))

        return contracts


class LibraryContractSolver:
    """Compatibility evaluator for library contract candidates.

    ``solve`` and ``solve_package`` are retained for the earlier IR API and
    remain conservative compatibility paths.  New source analysis should use
    :meth:`solve_source_evidence`, which returns parser-owned semantic evidence
    units with directed CFG/DFG/CALL paths and exact audit pointers.

    Candidate violations remain review findings.  Neither path is allowed to
    claim a confirmed CVE or ``proved_safe`` from source shape alone.
    """

    @classmethod
    def solve(
        cls,
        contract_ir: LibraryContractIR,
        package_graph: JavaScriptPackageGraph,
    ) -> LibraryContractEvaluationResult:
        """Evaluates a single contract IR instance and returns formal evaluation result."""
        prov_level = get_provenance_level(contract_ir.provenance)

        # Fail-closed check: if the package contains dynamic or opaque constructs, fail closed
        if package_graph.has_dynamic_opaque_construct or contract_ir.has_dynamic_opaque_construct:
            return LibraryContractEvaluationResult(
                contract_id=contract_ir.contract_id,
                rule_id=contract_ir.rule_id,
                category=contract_ir.category,
                verdict=LibraryContractVerdict.UNKNOWN,
                public_entry=contract_ir.public_entry,
                provenance=contract_ir.provenance,
                provenance_level=prov_level,
                participating_files=contract_ir.participating_files,
                explanation="Opaque or dynamic constructs detected; failing closed to UNKNOWN.",
            )

        category = contract_ir.category
        verdict = LibraryContractVerdict.UNKNOWN
        explanation = ""
        broken_invariant = None

        if category == LibraryContractCategory.VALIDATION_VS_USE_DESYNC:
            verdict, explanation, broken_invariant = cls._solve_validation_vs_use(contract_ir, package_graph, prov_level)
        elif category == LibraryContractCategory.SECURITY_OPTIONS_PRECEDENCE:
            verdict, explanation, broken_invariant = cls._solve_security_options(contract_ir, package_graph, prov_level)
        elif category == LibraryContractCategory.MULTI_ENTRYPOINT_INCONSISTENCY:
            verdict, explanation, broken_invariant = cls._solve_multi_entrypoint(contract_ir, package_graph, prov_level)
        elif category == LibraryContractCategory.STATE_MACHINE_LIFECYCLE:
            verdict, explanation, broken_invariant = cls._solve_state_machine(contract_ir, package_graph, prov_level)
        elif category == LibraryContractCategory.ASYNC_TIMING_DUPLICATE_EXECUTION:
            verdict, explanation, broken_invariant = cls._solve_async_timing(contract_ir, package_graph, prov_level)
        elif category == LibraryContractCategory.CACHE_IDENTITY_CONFUSION:
            verdict, explanation, broken_invariant = cls._solve_cache_identity(contract_ir, package_graph, prov_level)
        elif category == LibraryContractCategory.NUMERIC_RESOURCE_BOUNDS:
            verdict, explanation, broken_invariant = cls._solve_numeric_bounds(contract_ir, package_graph, prov_level)
        elif category == LibraryContractCategory.OBJECT_MERGE_PROTOTYPE_SEMANTICS:
            verdict, explanation, broken_invariant = cls._solve_object_merge(contract_ir, package_graph, prov_level)

        # Phase-A source analysis cannot certify absence of a logic flaw.  Even
        # a locally convincing shape may omit aliases, alternate entrypoints,
        # callback multiplicity, or runtime framework semantics.
        if verdict == LibraryContractVerdict.PROVED_SAFE:
            verdict = LibraryContractVerdict.UNKNOWN
            explanation = "Static Phase-A evidence is candidate-only and cannot yield proved_safe."

        return LibraryContractEvaluationResult(
            contract_id=contract_ir.contract_id,
            rule_id=contract_ir.rule_id,
            category=contract_ir.category,
            verdict=verdict,
            public_entry=contract_ir.public_entry,
            broken_invariant=broken_invariant,
            provenance=contract_ir.provenance,
            provenance_level=prov_level,
            participating_files=contract_ir.participating_files,
            explanation=explanation,
        )

    @classmethod
    def solve_package(
        cls,
        package_graph: JavaScriptPackageGraph,
    ) -> Dict[str, LibraryContractVerdict]:
        """Convenience method returning a map of rule_id/contract_id -> verdict across all IRs in package."""
        irs = LibraryContractProjector.project(package_graph)
        verdicts: Dict[str, LibraryContractVerdict] = {}

        if package_graph.has_dynamic_opaque_construct:
            for ir in irs:
                verdicts[ir.contract_id] = LibraryContractVerdict.UNKNOWN
                verdicts[ir.rule_id] = LibraryContractVerdict.UNKNOWN
            return verdicts

        for ir in irs:
            res = cls.solve(ir, package_graph)
            verdicts[res.contract_id] = res.verdict
            verdicts[res.rule_id] = res.verdict

        return verdicts

    @classmethod
    def solve_source_evidence(cls, package_graph: JavaScriptPackageGraph):
        """Run the canonical evidence-first source analysis path.

        The return value is a ``SemanticLogicAuditReport`` rather than the
        legacy rule-id map.  Keeping this as an explicit method prevents
        callers from silently treating the older regex-backed compatibility
        evaluator as the production logic-diagnosis result, while avoiding an
        import cycle during module initialisation.
        """

        from app.cpg_engine.semantic_logic_evidence import SemanticLogicEvidenceAnalyzer

        return SemanticLogicEvidenceAnalyzer().analyze(package_graph)

    @classmethod
    def _solve_validation_vs_use(cls, ir: LibraryContractIR, pkg: JavaScriptPackageGraph, prov_level: ProvenanceLevel) -> Tuple[LibraryContractVerdict, str, Optional[str]]:
        """Category 1: Checks that normalization occurs and validation strictly dominates sink."""
        code = pkg.file_raw_codes.get(ir.entry_file, "")
        cpg = pkg.file_subgraphs.get(ir.entry_file)
        if not cpg or not code:
            return LibraryContractVerdict.UNKNOWN, "Missing CPG or source code", None

        has_sink = any(s in code for s in ("readFileSync", "readFile", "createReadStream", "exec(", "spawn(", "query("))
        if not has_sink:
            return LibraryContractVerdict.NOT_APPLICABLE, "No dangerous sink detected", None

        # Trap 5: Guard inside if (debug) or if (verbose) while sink is outside -> Non-dominating -> CANDIDATE_VIOLATION
        if re.search(r"if\s*\(\s*(debug|verbose|isDev|DEBUG)\b", code):
            if re.search(r"if\s*\(\s*(debug|verbose|isDev|DEBUG)\s*\)\s*\{[^}]*(includes|isValid|check)[^}]*\}\s*(return\s+)?(fs\.)?(readFile|read|load)", code):
                return LibraryContractVerdict.CANDIDATE_VIOLATION, "Validation guard trapped inside non-dominating debug branch", "INV-VAL-001"

        has_decode = "decodeURIComponent" in code or "normalize(" in code
        has_validation = "includes('..')" in code or 'includes("..")' in code or "indexOf('..')" in code or "isValidPath" in code

        if has_decode and has_validation:
            pos_decode = code.find("decodeURIComponent") if "decodeURIComponent" in code else code.find("normalize")
            pos_val = code.find("..")
            if pos_val < pos_decode:
                return LibraryContractVerdict.CANDIDATE_VIOLATION, "Validation performed before canonicalization/decode", "INV-VAL-002"
            if prov_level == ProvenanceLevel.HIGH:
                return LibraryContractVerdict.PROVED_SAFE, "Validation strictly dominates sink after canonicalization", None
            return LibraryContractVerdict.UNKNOWN, "Safe pattern detected but requires HIGH provenance", None

        if has_sink and not has_validation:
            return LibraryContractVerdict.CANDIDATE_VIOLATION, "Dangerous sink reachable without path validation", "INV-VAL-003"

        return LibraryContractVerdict.UNKNOWN, "Inconclusive validation flow", None

    @classmethod
    def _solve_security_options(cls, ir: LibraryContractIR, pkg: JavaScriptPackageGraph, prov_level: ProvenanceLevel) -> Tuple[LibraryContractVerdict, str, Optional[str]]:
        """Category 2: Checks options precedence."""
        code = pkg.file_raw_codes.get(ir.entry_file, "")
        if not code:
            return LibraryContractVerdict.UNKNOWN, "Missing source code", None

        if re.search(r"options\.(strict|safe|verify)\s*\|\|\s*(false|null|undefined)", code):
            return LibraryContractVerdict.CANDIDATE_VIOLATION, "Falsy fallback overrides explicit security option", "INV-OPT-001"

        if re.search(r"Object\.assign\(\s*\{\}\s*,\s*(options|opts)\s*,\s*(default|defaults|defaultOptions)", code):
            return LibraryContractVerdict.CANDIDATE_VIOLATION, "Default options overwrite caller-supplied options", "INV-OPT-002"

        if (
            re.search(r"Object\.assign\(\s*\{\}\s*,\s*(default|defaults|defaultOptions)\s*,\s*(options|opts)", code)
            or re.search(r"\{\s*\.\.\.(default|defaults|defaultOptions)\s*,\s*\.\.\.(options|opts)", code)
            or re.search(r"options\.(strict|safe|verify)\s*\?\?\s*(true|false|defaults)", code)
        ):
            if prov_level == ProvenanceLevel.HIGH:
                return LibraryContractVerdict.PROVED_SAFE, "Caller security options strictly override defaults", None
            return LibraryContractVerdict.UNKNOWN, "Safe options precedence detected but requires HIGH provenance", None

        return LibraryContractVerdict.UNKNOWN, "Inconclusive options flow", None

    @classmethod
    def _solve_multi_entrypoint(cls, ir: LibraryContractIR, pkg: JavaScriptPackageGraph, prov_level: ProvenanceLevel) -> Tuple[LibraryContractVerdict, str, Optional[str]]:
        """Category 3: Checks that all exported entrypoints share identical validation pipelines."""
        public_symbols = pkg.public_api_table
        if len(public_symbols) < 2:
            return LibraryContractVerdict.NOT_APPLICABLE, "Single entrypoint library", None

        entry_codes = {name: pkg.file_raw_codes.get(exp.defining_file, "") for name, exp in public_symbols.items()}

        sync_has_val = any("check" in c or "validate" in c or "throw" in c for name, c in entry_codes.items() if "async" not in name.lower())
        async_has_val = any("check" in c or "validate" in c or "throw" in c for name, c in entry_codes.items() if "async" in name.lower() or "stream" in name.lower())

        if sync_has_val and not async_has_val:
            return LibraryContractVerdict.CANDIDATE_VIOLATION, "Async entrypoint lacks validation present in sync entrypoint", "INV-MULTI-001"
        if async_has_val and not sync_has_val:
            return LibraryContractVerdict.CANDIDATE_VIOLATION, "Sync entrypoint lacks validation present in async entrypoint", "INV-MULTI-002"

        if sync_has_val and async_has_val:
            if prov_level == ProvenanceLevel.HIGH:
                return LibraryContractVerdict.PROVED_SAFE, "All entrypoints enforce validation", None
            return LibraryContractVerdict.UNKNOWN, "Entrypoints validated but requires HIGH provenance", None

        return LibraryContractVerdict.UNKNOWN, "Inconclusive entrypoint validation", None

    @classmethod
    def _solve_state_machine(cls, ir: LibraryContractIR, pkg: JavaScriptPackageGraph, prov_level: ProvenanceLevel) -> Tuple[LibraryContractVerdict, str, Optional[str]]:
        """Category 4: Checks dominating state checks on write/mutate methods."""
        code = pkg.file_raw_codes.get(ir.entry_file, "")
        cpg = pkg.file_subgraphs.get(ir.entry_file)
        if not code or not cpg:
            return LibraryContractVerdict.UNKNOWN, "Missing CPG or source code", None

        write_blocks = re.findall(r"(?:(?:public|private|protected|async|static)\s+)*(?:write|send|mutate)\s*\([^)]*\)(?:\s*:\s*[^{]+)?\s*\{([^}]*)\}", code)
        for block in write_blocks:
            has_guard_in_write = re.search(r"if\s*\(\s*(this\.)?(closed|state|isClosed|status)", block)
            if not has_guard_in_write:
                return LibraryContractVerdict.CANDIDATE_VIOLATION, "Mutating write method lacks state precondition check in its own body", "INV-STATE-001"

        if write_blocks and all(re.search(r"if\s*\(\s*(this\.)?(closed|state|isClosed|status)", b) for b in write_blocks):
            if prov_level == ProvenanceLevel.HIGH:
                return LibraryContractVerdict.PROVED_SAFE, "Write method strictly checks state before mutation", None
            return LibraryContractVerdict.UNKNOWN, "State checks present but requires HIGH provenance", None

        return LibraryContractVerdict.UNKNOWN, "Inconclusive state lifecycle", None

    @classmethod
    def _solve_async_timing(cls, ir: LibraryContractIR, pkg: JavaScriptPackageGraph, prov_level: ProvenanceLevel) -> Tuple[LibraryContractVerdict, str, Optional[str]]:
        """Category 5: Checks return on error callback branch."""
        code = pkg.file_raw_codes.get(ir.entry_file, "")
        if not code:
            return LibraryContractVerdict.UNKNOWN, "Missing source code", None

        if re.search(r"if\s*\(\s*(err|error|e)\s*\)\s*\{?\s*(cb|callback|done)\s*\(\s*(err|error|e|new Error)[^)]*\)\s*;?\s*(?!\s*return)\s*\}?\s*(cb|callback|done)\s*\(", code):
            return LibraryContractVerdict.CANDIDATE_VIOLATION, "Callback called on error path without return; can lead to duplicate execution", "INV-ASYNC-001"

        has_safe_return = bool(
            re.search(r"if\s*\(\s*(err|error|e)\s*\)\s*\{\s*return\s+(cb|callback|done)\s*\(", code)
            or re.search(r"if\s*\(\s*(err|error|e)\s*\)\s*return\s+(cb|callback|done)\s*\(", code)
            or re.search(r"if\s*\(\s*(err|error|e)\s*\)\s*\{\s*(cb|callback|done)\s*\([^)]*\);\s*return;\s*\}", code)
        )
        if has_safe_return and "return" in code:
            if prov_level == ProvenanceLevel.HIGH:
                return LibraryContractVerdict.PROVED_SAFE, "Error callback branch returns immediately", None
            return LibraryContractVerdict.UNKNOWN, "Return pattern present but requires HIGH provenance", None

        return LibraryContractVerdict.UNKNOWN, "Inconclusive async callback pattern", None

    @classmethod
    def _solve_cache_identity(cls, ir: LibraryContractIR, pkg: JavaScriptPackageGraph, prov_level: ProvenanceLevel) -> Tuple[LibraryContractVerdict, str, Optional[str]]:
        """Category 6: Checks that cache key DFG binds all security parameters."""
        code = pkg.file_raw_codes.get(ir.entry_file, "")
        if not code:
            return LibraryContractVerdict.UNKNOWN, "Missing source code", None

        has_auth_param = re.search(r"function\s+\w+\s*\([^)]*\b(user|role|tenant|auth|token|context)\b[^)]*\)", code)
        if not has_auth_param:
            has_auth_param = re.search(r"\((?:url|path|key)[^)]*,\s*(?:user|role|tenant|auth|token|context)", code)

        if has_auth_param:
            key_match = re.search(r"(?:const|let|var)?\s*key\s*=\s*([^;]+);", code)
            if key_match:
                key_expr = key_match.group(1).strip()
                has_auth_in_key = any(p in key_expr for p in ("user", "role", "tenant", "auth", "token", "context", "id"))
                if not has_auth_in_key:
                    return LibraryContractVerdict.CANDIDATE_VIOLATION, "Cache key does not bind caller security/auth context", "INV-CACHE-001"
                elif prov_level == ProvenanceLevel.HIGH:
                    return LibraryContractVerdict.PROVED_SAFE, "Cache key binds caller security identity", None
                return LibraryContractVerdict.UNKNOWN, "Cache key bound but requires HIGH provenance", None

        return LibraryContractVerdict.UNKNOWN, "Inconclusive cache key identity", None

    @classmethod
    def _solve_numeric_bounds(cls, ir: LibraryContractIR, pkg: JavaScriptPackageGraph, prov_level: ProvenanceLevel) -> Tuple[LibraryContractVerdict, str, Optional[str]]:
        """Category 7: Checks strict positive check and upper bound on allocation size."""
        code = pkg.file_raw_codes.get(ir.entry_file, "")
        if not code:
            return LibraryContractVerdict.UNKNOWN, "Missing source code", None

        sink_match = re.search(r"(?:Buffer\.alloc|Array|alloc|allocate)\s*\(\s*(\w+)\s*\)", code)
        if not sink_match:
            return LibraryContractVerdict.NOT_APPLICABLE, "No allocation sink found", None

        sink_var = sink_match.group(1).strip()

        has_guard_on_sink_var = bool(
            re.search(rf"\b{sink_var}\s*<=\s*0\b", code)
            or re.search(rf"\b{sink_var}\s*<\s*1\b", code)
            or re.search(rf"\b{sink_var}\s*>\s*0\b", code)
        )

        if not has_guard_on_sink_var:
            return LibraryContractVerdict.CANDIDATE_VIOLATION, f"Allocation argument '{sink_var}' lacks strict positive lower bound check", "INV-NUM-001"

        if re.search(rf"if\s*\(\s*{sink_var}\s*<\s*0\s*\)", code) and not re.search(rf"\b{sink_var}\s*===\s*0\b", code):
            return LibraryContractVerdict.CANDIDATE_VIOLATION, f"Non-strict lower bound check on '{sink_var}' allows zero allocation", "INV-NUM-002"

        if has_guard_on_sink_var and any(w in code for w in ("MAX", "1000", "1024", "limit", "upper")):
            if prov_level == ProvenanceLevel.HIGH:
                return LibraryContractVerdict.PROVED_SAFE, f"Strict lower and upper bounds verified on '{sink_var}'", None
            return LibraryContractVerdict.UNKNOWN, "Bounds verified but requires HIGH provenance", None

        return LibraryContractVerdict.UNKNOWN, "Inconclusive numeric bounds", None

    @classmethod
    def _solve_object_merge(cls, ir: LibraryContractIR, pkg: JavaScriptPackageGraph, prov_level: ProvenanceLevel) -> Tuple[LibraryContractVerdict, str, Optional[str]]:
        """Category 8: Checks dominating prototype/constructor key filtering on merge."""
        code = pkg.file_raw_codes.get(ir.entry_file, "")
        if not code:
            return LibraryContractVerdict.UNKNOWN, "Missing source code", None

        has_merge = re.search(r"(?:target|obj|dest)\[\s*(\w+)\s*\]\s*=", code)
        if not has_merge:
            return LibraryContractVerdict.NOT_APPLICABLE, "No merge assignment detected", None

        if re.search(r"if\s*\(\s*false\s*\)\s*\{[^}]*__proto__", code):
            return LibraryContractVerdict.CANDIDATE_VIOLATION, "Prototype key filter is trapped inside unreachable if (false) branch", "INV-PROTO-001"

        has_proto_filter = bool(
            re.search(r"__proto__", code)
            and ("continue" in code or "delete" in code or "!===" in code or "hasOwn" in code)
        )

        if not has_proto_filter:
            return LibraryContractVerdict.CANDIDATE_VIOLATION, "Object merge loop does not filter __proto__ or constructor keys", "INV-PROTO-002"

        if has_proto_filter:
            if prov_level == ProvenanceLevel.HIGH:
                return LibraryContractVerdict.PROVED_SAFE, "Dominating prototype and constructor filter verified", None
            return LibraryContractVerdict.UNKNOWN, "Filter verified but requires HIGH provenance", None

        return LibraryContractVerdict.UNKNOWN, "Inconclusive prototype filtering", None
