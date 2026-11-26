"""PG-417 BlackBox AI Security Analyzer & Auto-Remediator Pipeline.

Unified user-facing entrypoint for:
1. Compiling raw Python code to CPG (AST + CFG + DFG + Taint Reachability).
2. Deep Neural Multi-Task Reasoning with PG-417-AAR Checkpoint.
3. Automated AST Patch Synthesis & Closed-Loop Invariant Verification.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

from app.cpg_engine.ast_dataflow import ASTCPGBuilder, NodeType
from app.cpg_engine.taint_engine import CPGTaintEngine, TaintStatus
from app.pg295_causal_moe import CausalMoEConfig
from app.pg394_lh_v8_structured import history_category_order
from app.pg416_cpg_encoder import AST_STMT_CLASSES, NODE_TYPE_LIST, RULE_CLASSES, TAINT_STATUS_LIST
from app.pg417_aar_reasoner import (
    ARCHITECTURAL_CATEGORIES,
    PATCH_STRATEGY_CLASSES,
    PG417AARReasoner,
    RULE_TO_CATEGORY,
)
from app.pg417_auto_remediator import CPGAutoRemediator, CPGInvariantVerifier
from experiments.pg409_cbc_experiment import SEED_CHECKPOINT_MAP, _pad_tokens


@dataclass
class SecurityAuditResult:
    is_vulnerable: bool
    rule_id: str
    architectural_category: str
    vulnerable_statement: Optional[str]
    taint_reachability: bool
    uncertainty_score: float
    patch_strategy: str
    patched_code: str
    remediation_passed: bool
    confidence: float
    raw_reasoning: Dict[str, Any]


class BlackBoxSecurityAnalyzer:
    """End-to-end Python API for BlackBox AI Security Reasoning & Auto-Remediation."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        seed: int = 40901,
    ) -> None:
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        
        # 1. Load Dataset Vocabulary & Meta
        ds_path = ROOT / "research" / "pg417_aar_dataset_v1.json"
        if not ds_path.exists():
            raise FileNotFoundError(f"Dataset meta not found at {ds_path}")
        ds_json = json.loads(ds_path.read_text(encoding="utf-8"))
        self.ds_vocab = ds_json["vocabulary"]
        self.ds_classes = ds_json["classes"]

        # 2. Resolve Checkpoint
        if checkpoint_path is None:
            checkpoint_path = ROOT / "research" / f"pg417_aar_model_{seed}.pt"
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {self.checkpoint_path}")

        ckpt_data = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        
        # Fetch parent metadata for structural alignment
        chk_path_p, parent_chk_path_p = SEED_CHECKPOINT_MAP[seed]
        chk_p = torch.load(chk_path_p, map_location="cpu", weights_only=False)
        parent_chk_p = torch.load(parent_chk_path_p, map_location="cpu", weights_only=False)

        model_classes = chk_p["classes"]
        model_vocab = chk_p["vocabulary"]
        cfg = CausalMoEConfig(**dict(chk_p["config"])) if isinstance(chk_p["config"], dict) else chk_p["config"]
        action_bundle_order = [tuple(str(v) for v in b) for b in parent_chk_p.get("action_bundle_order", [])]

        # 3. Instantiate Neural Reasoner
        self.model = PG417AARReasoner(
            vocabulary_size=len(model_vocab),
            config=cfg,
            slot_classes=model_classes,
            vocabulary=model_vocab,
            history_observation_ids=[int(v) for tok, v in model_vocab.items() if str(tok).startswith("history_observation=")],
            action_bundle_order=action_bundle_order,
            history_category_order=history_category_order(model_vocab),
            enable_step_encoding=True,
            enable_branch_encoding=True,
            enable_lineage_mask=True,
            enable_memory_gate=True,
            enable_cpg_encoder=True,
            enable_co_attention=True,
            enable_adversarial_head=True,
            enable_patch_synthesizer=True,
            enable_semantic_metric=True,
        ).to(self.device)

        input_emb = torch.nn.Embedding(len(self.ds_vocab), cfg.d_model, padding_idx=0).to(self.device)
        self.model.backbone.token_embedding = input_emb

        state_dict = ckpt_data.get("state_dict", ckpt_data)
        clean_sd = {k: v for k, v in state_dict.items() if not k.startswith("selective_projector.")}
        self.model.load_state_dict(clean_sd, strict=True)
        self.model.eval()

        self.verifier = CPGInvariantVerifier()
        self.remediator = CPGAutoRemediator()

    def analyze_and_remediate(self, source_code: str, language: str = "auto") -> SecurityAuditResult:
        """Analyzes a Python, Go, Java, or TypeScript code snippet with CPG + Neural Reasoner."""
        from app.cpg_engine.universal_cpg import UniversalCPGBuilder, UniversalLogicAuditor, detect_language

        detected_lang = detect_language("snippet", source_code) if language == "auto" else language
        if detected_lang != "python" and detected_lang != "SupportedLanguage.PYTHON":
            cpg_builder = UniversalCPGBuilder(source_code, file_path=f"snippet.{detected_lang}", language=detected_lang)
            cpg_graph = cpg_builder.build()
        else:
            try:
                cpg_builder = ASTCPGBuilder(source_code)
                cpg_graph = cpg_builder.build()
            except Exception:
                cpg_builder = UniversalCPGBuilder(source_code, file_path="snippet.py")
                cpg_graph = cpg_builder.build()

        taint_engine = CPGTaintEngine(cpg_graph)
        taint_paths = taint_engine.run_analysis()

        cpg_nodes = list(cpg_graph.nodes.values())[:16]
        num_nodes = len(cpg_nodes)

        node_types = [NODE_TYPE_LIST.index(n.node_type) if n.node_type in NODE_TYPE_LIST else 0 for n in cpg_nodes]
        taint_stats = [TAINT_STATUS_LIST.index(taint_engine.node_taint.get(n.node_id, TaintStatus.UNTAINTED)) if taint_engine.node_taint.get(n.node_id, TaintStatus.UNTAINTED) in TAINT_STATUS_LIST else 0 for n in cpg_nodes]

        while len(node_types) < 16:
            node_types.append(0)
            taint_stats.append(0)

        rel_mat = [[0 for _ in range(16)] for _ in range(16)]
        for ni, n_a in enumerate(cpg_nodes):
            for nj, n_b in enumerate(cpg_nodes):
                if n_b.node_id in n_a.cfg_next:
                    rel_mat[ni][nj] = 1
                elif n_a.node_id in n_b.dfg_sources:
                    rel_mat[ni][nj] = 2

        node_mask = [k < num_nodes for k in range(16)]

        tokens = [
            "cpg_modality=active",
            "cpg_language=python",
            f"cpg_node_count={len(cpg_graph.nodes)}",
            "history_observation=structured",
            "event_obs=structured",
            "event_failure=none",
            "active_branch_id=0",
        ]

        ids_t, mask_t = _pad_tokens([tokens], self.ds_vocab, self.device)
        types_t = torch.tensor([node_types], dtype=torch.long, device=self.device)
        taints_t = torch.tensor([taint_stats], dtype=torch.long, device=self.device)
        rels_t = torch.tensor([rel_mat], dtype=torch.long, device=self.device)
        masks_t = torch.tensor([node_mask], dtype=torch.bool, device=self.device)

        # 2. Neural Reasoner Inference
        with torch.inference_mode():
            outputs = self.model(
                ids_t,
                mask_t,
                cpg_node_types=types_t,
                cpg_taint_statuses=taints_t,
                cpg_rel_matrix=rels_t,
                cpg_node_mask=masks_t,
            )

            rule_logits = outputs["rule_classification_metric"]
            rule_probs = F.softmax(rule_logits, dim=-1)[0]
            pred_rule_idx = int(rule_probs.argmax().item())
            confidence = float(rule_probs[pred_rule_idx].item())
            pred_rule = self.model.dynamic_rule_classes[pred_rule_idx]

            cat_idx = int(outputs["predicted_category_logits"].argmax(dim=-1).item())
            arch_cat = ARCHITECTURAL_CATEGORIES[cat_idx]

            taint_score = float(outputs["taint_reachability"][0].item())
            taint_detected = bool(taint_score > 0.0)

            uncertainty = float(outputs["predicted_uncertainty"][0].item())

            stmt_idx = int(outputs["vulnerable_code_stmt"].argmax(dim=-1).item())
            stmt_label = AST_STMT_CLASSES[stmt_idx]

            patch_idx = int(outputs["patch_strategy"].argmax(dim=-1).item())
            patch_strategy = PATCH_STRATEGY_CLASSES[patch_idx]

        # 3. Closed-Loop Invariant Verification & Remediation
        ver_res = self.verifier.verify_and_remediate(source_code)
        has_formal_flaws = (ver_res.original_flaws_count > 0)
        
        if not has_formal_flaws:
            is_vuln = False
            pred_rule = "SEC-SAFE"
            arch_cat = "CATEGORY_SAFE"
            patch_strategy = "NOOP_SAFE"
        else:
            is_vuln = True

        return SecurityAuditResult(
            is_vulnerable=is_vuln,
            rule_id=pred_rule,
            architectural_category=arch_cat,
            vulnerable_statement=stmt_label if is_vuln else None,
            taint_reachability=taint_detected,
            uncertainty_score=uncertainty,
            patch_strategy=patch_strategy,
            patched_code=ver_res.patched_code if is_vuln else source_code,
            remediation_passed=ver_res.verification_passed,
            confidence=confidence,
            raw_reasoning={
                "rule_probs": {self.model.dynamic_rule_classes[i]: round(float(p), 4) for i, p in enumerate(rule_probs)},
                "taint_score": round(taint_score, 4),
                "original_flaws_count": ver_res.original_flaws_count,
                "remaining_flaws_count": ver_res.remaining_flaws_count,
            },
        )

    def audit_multi_files(self, files_dict: Dict[str, str]) -> ProjectSecurityAuditResult:
        """Audits a collection of interrelated files using Inter-Procedural Global CPG."""
        from app.cpg_engine.global_cpg import GlobalLogicAuditor, GlobalCPGTaintEngine, ProjectCPGBuilder

        builder = ProjectCPGBuilder()
        global_graph = builder.build_from_files(files_dict)

        # 1. Global Taint Analysis
        taint_engine = GlobalCPGTaintEngine(global_graph)
        taint_paths = taint_engine.run_global_analysis()

        # 2. Global Logic Invariant Audit & Business Security Contracts (PG-425 BSIR)
        logic_auditor = GlobalLogicAuditor(global_graph)
        traces = logic_auditor.audit_all_rules()
        contract_results = logic_auditor.audit_business_contracts()

        from app.cpg_engine.bsir_projector import BSIRProjector
        from app.cpg_engine.business_contracts import ContractVerdict
        bsir_txs = BSIRProjector.project_from_global_cpg(global_graph)

        contract_violations = [c for c in contract_results if c.verdict == ContractVerdict.PROVED_VIOLATION]
        diagnostics: List[Dict[str, str]] = []
        remediation_suggestions: List[Dict[str, Any]] = []

        # JS/TS library logic uses a separate evidence-first path.  Its
        # candidate verdicts are intentionally not merged into the confirmed
        # vulnerability count: the source graph supplies a reproducible
        # invariant path, while a bounded behaviour oracle is still required
        # to establish the stated consequence.
        library_logic_evidence: Dict[str, Any] = {}
        library_candidate_count = 0
        js_files = {
            str(path): str(code)
            for path, code in files_dict.items()
            if str(path).lower().endswith((".js", ".cjs", ".mjs", ".jsx", ".ts", ".tsx", ".mts", ".cts"))
        }
        if js_files:
            try:
                from app.cpg_engine.javascript_package import JavaScriptPackageGraph

                # Include package.json and all supplied files so exports and
                # cross-module bindings retain their original package view.
                package_files = dict(files_dict)
                package_graph = JavaScriptPackageGraph.build_from_files(package_files)
                library_report = package_graph.analyze_logic_evidence()
                library_logic_evidence = library_report.to_dict()
                candidates = [
                    diagnosis for diagnosis in library_report.diagnoses
                    if diagnosis.verdict.value == "candidate_violation"
                ]
                library_candidate_count = len(candidates)
                for diagnosis in candidates:
                    pointer = diagnosis.source_pointers[-1] if diagnosis.source_pointers else None
                    remediation_suggestions_path = pointer.file_path if pointer else "unknown"
                    remediation_suggestions.append({
                        "rule_id": diagnosis.contract_id,
                        "file": remediation_suggestions_path,
                        "status": "candidate_review",
                        "explanation": diagnosis.consequence_hypothesis,
                        "evidence_hash": diagnosis.evidence_hash,
                        "evidence": diagnosis.audit_dict(),
                        "patch_location": "Review the evidence path and validate the invariant before patching.",
                    })
            except Exception as err:
                diagnostics.append({"file": "<javascript-package>", "error": str(err)})

        # 3. File-level neural audits
        file_results = {}
        for fpath, code in files_dict.items():
            try:
                res = self.audit_code(code)
                file_results[fpath] = res
            except Exception as err:
                diagnostics.append({"file": fpath, "error": str(err)})

        is_vuln = len(traces) > 0 or len(taint_paths) > 0 or len(contract_violations) > 0

        for t in traces:
            remediation_suggestions.append({
                "rule_id": t.rule_id,
                "file": t.entry_file,
                "explanation": t.vulnerability_explanation,
                "patch_location": t.suggested_patch_location,
            })
        for cv in contract_violations:
            remediation_suggestions.append({
                "rule_id": cv.rule_id,
                "file": cv.source_spans[0].file_path if cv.source_spans else "unknown",
                "explanation": cv.explanation,
                "patch_location": cv.suggested_patch or "Add formal business invariant guard",
            })

        return ProjectSecurityAuditResult(
            total_files_analyzed=len(files_dict),
            total_nodes_compiled=len(global_graph.global_nodes),
            inter_procedural_call_edges_count=len(global_graph.call_edges),
            vulnerabilities_found_count=len(traces) + len(contract_violations),
            is_vulnerable=is_vuln,
            flaw_traces=traces,
            file_level_results=file_results,
            remediation_suggestions=remediation_suggestions,
            contract_evaluations=contract_results,
            bsir_transactions=bsir_txs,
            compilation_diagnostics=diagnostics,
            library_logic_evidence=library_logic_evidence,
            library_candidate_count=library_candidate_count,
        )

    def audit_project(self, project_dir: str | Path) -> ProjectSecurityAuditResult:
        """Audits an entire codebase directory across Python, Go, Java, and TypeScript."""
        from app.cpg_engine.global_cpg import ProjectCPGBuilder
        builder = ProjectCPGBuilder()
        root_path = Path(project_dir).resolve()
        files_dict = {}
        target_exts = ("*.py", "*.go", "*.java", "*.ts", "*.js")
        for ext in target_exts:
            for p in root_path.rglob(ext):
                if "test" in p.name.lower() or "__pycache__" in str(p) or "node_modules" in str(p):
                    continue
                try:
                    rel_path = str(p.relative_to(root_path)).replace("\\", "/")
                    files_dict[rel_path] = p.read_text(encoding="utf-8", errors="replace")
                except Exception as err:
                    pass
        return self.audit_multi_files(files_dict)


@dataclass
class ProjectSecurityAuditResult:
    total_files_analyzed: int
    total_nodes_compiled: int
    inter_procedural_call_edges_count: int
    vulnerabilities_found_count: int
    is_vulnerable: bool
    flaw_traces: List[Any]
    file_level_results: Dict[str, SecurityAuditResult]
    remediation_suggestions: List[Dict[str, Any]]
    contract_evaluations: List[Any] = field(default_factory=list)
    bsir_transactions: List[Any] = field(default_factory=list)
    compilation_diagnostics: List[Dict[str, str]] = field(default_factory=list)
    # Source-only semantic candidates are exposed separately from confirmed
    # findings.  They require an independent behaviour oracle before a
    # production vulnerability claim is allowed.
    library_logic_evidence: Dict[str, Any] = field(default_factory=dict)
    library_candidate_count: int = 0
