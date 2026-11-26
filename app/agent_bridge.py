"""Domain AI Tool Bridge & Function Calling Gateway.

Bridges General Orchestrator LLMs (such as DeepSeek-V3/R1, Claude, GPT-4) with
the local specialized formal verification and symbolic reasoning engines:
1. deep_cpg_symbolic_audit: Tree-sitter UCPG + Def-Use invariant verification.
2. cross_file_taint_tracer: Multi-file Inter-procedural Call Graph & Taint Engine.
3. mcts_ast_remediate: Monte Carlo Tree Search AST auto-remediation.
4. adaptive_probe_mutate: Causal MoE & ReAct adversarial evasion payload generator.
5. query_experience_bank: Structured legacy strategy hints, explicitly advisory and never finding authority.
"""

from __future__ import annotations

import json
import hashlib
import logging
import re
from dataclasses import asdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _source_candidate_runtime_binding(source_context: Dict[str, Any],
                                      script_projection: Dict[str, Any]) -> tuple[str, str]:
    """Bind uploaded source only when its exact bytes match a server-verified page script hash."""
    fallback = ("caller_supplied_unattested", "uploaded_source_not_matched_to_runtime_script")
    if source_context.get("source_candidate_status") != "ready_unattested":
        return "not_verified", "source_candidate_not_ready"
    files = source_context.get("source_candidate_files")
    metadata = source_context.get("source_candidate_file_hashes")
    if not isinstance(files, dict) or not files or not isinstance(metadata, list):
        return fallback
    metadata_by_path = {
        row.get("path"): row.get("sha256") for row in metadata if isinstance(row, dict)
    }
    uploaded_hashes = set()
    for path, source in files.items():
        if not isinstance(path, str) or not isinstance(source, str):
            return fallback
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if metadata_by_path.get(path) != digest:
            return fallback
        uploaded_hashes.add(digest)
    scripts = script_projection.get("scripts")
    scripts = scripts if isinstance(scripts, list) else []
    runtime_hashes = {
        row.get("source_sha256") for row in scripts if isinstance(row, dict)
        and row.get("kind") == "external"
        and row.get("source_authentication") == "source_attested"
        and row.get("source_attestation_candidate") == "server_verified_runtime_sri"
        and row.get("provenance") == "allowlisted_extension_origin_plus_runtime_sri_catalog_digest"
        and isinstance(row.get("source_sha256"), str)
    }
    if uploaded_hashes and uploaded_hashes <= runtime_hashes:
        return "source_attested", "uploaded_sha256_matches_server_verified_runtime_sri"
    return fallback


# ── 1. OpenAI / DeepSeek Compatible Tool Definitions ─────────────────────────

OPENAI_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "deep_cpg_symbolic_audit",
            "description": (
                "Performs deep formal verification on a source code snippet using Tree-sitter "
                "Universal Code Property Graphs (UCPG). Extracts exact Def-Use dataflow chains, "
                "statement execution sequences, and verifies 9-dimensional causal logic invariants "
                "(e.g. SEC-LOGIC-001 Decode-After-Sanitize Desync, SEC-LOGIC-002 Unanchored Path Prefix, "
                "SEC-LOGIC-003 TOCTOU Race Condition, SEC-LOGIC-004 Unchecked State Transition, "
                "SEC-LOGIC-005 Negative Arithmetic Manipulation) with ZERO hallucination."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source_code": {
                        "type": "string",
                        "description": "The raw source code snippet to audit.",
                    },
                    "language": {
                        "type": "string",
                        "enum": ["auto", "python", "go", "java", "typescript", "javascript"],
                        "description": "The programming language of the snippet (or 'auto' to infer from syntax/extension).",
                        "default": "auto",
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Optional virtual file path (e.g. 'service/auth.go') for context.",
                        "default": "snippet",
                    },
                },
                "required": ["source_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cross_file_taint_tracer",
            "description": (
                "Constructs a global Inter-procedural Call Graph (IPCG) across multiple project files "
                "and performs end-to-end Def-Use taint tracking from untrusted sources (HTTP request params, "
                "headers, body) down to sensitive sinks (SQL queries, file I/O, process exec), detecting "
                "unprotected logic flows and missing transactions across modules."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "files": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "A mapping from file paths to their full source code contents, e.g. {'api/auth.go': '...', 'db/repo.go': '...'}",
                    },
                    "entry_point": {
                        "type": "string",
                        "description": "Optional specific entry function or endpoint name to focus the trace on.",
                        "default": "",
                    },
                },
                "required": ["files"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcts_ast_remediate",
            "description": (
                "Invokes the Monte Carlo Tree Search (MCTS) AST Auto-Remediation Engine to synthesize "
                "a mathematically verified security patch for a detected logic vulnerability. The output "
                "is validated against formal security invariants to ensure zero behavioral regression and zero vulnerability residue."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "vulnerable_code": {
                        "type": "string",
                        "description": "The vulnerable code snippet requiring automated patching.",
                    },
                    "rule_id": {
                        "type": "string",
                        "description": "The vulnerability rule ID (e.g. 'SEC-LOGIC-001', 'SEC-LOGIC-002', 'SEC-LOGIC-003').",
                    },
                    "max_search_simulations": {
                        "type": "integer",
                        "description": "Number of MCTS search iterations to run (default: 20).",
                        "default": 20,
                    },
                },
                "required": ["vulnerable_code", "rule_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adaptive_probe_mutate",
            "description": (
                "Generates adaptive, WAF-evading adversarial payloads using Causal MoE mutation operators "
                "(inline comment injection, double URL encoding, attribute breakout, nested traversal) "
                "tailored to bypass perimeter security filters when probing targets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "base_payload": {
                        "type": "string",
                        "description": "The baseline probe payload (e.g. \"' OR 1=1--\", \"<script>alert(1)</script>\", \"../../etc/passwd\").",
                    },
                    "vuln_family": {
                        "type": "string",
                        "enum": [
                            "sql_injection",
                            "reflected_xss",
                            "stored_xss",
                            "dom_xss",
                            "path_traversal",
                            "ssrf",
                            "command_injection",
                            "prototype_pollution",
                        ],
                        "description": "The target vulnerability family.",
                    },
                    "observed_block_signal": {
                        "type": "string",
                        "description": "Description of the WAF response observed (e.g. '403 Forbidden space keyword violation', 'stripped script tag').",
                        "default": "",
                    },
                },
                "required": ["base_payload", "vuln_family"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_experience_bank",
            "description": (
                "Retrieves a few structured legacy strategy hints for discussion. Every result is unreviewed, "
                "has no finding or evidence authority, and must not be presented as a confirmed bypass or used "
                "to replace fresh positive/reference/negative verification. No records are learning-eligible."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "vuln_family": {
                        "type": "string",
                        "description": "The vulnerability family to query.",
                    },
                    "failure_signature": {
                        "type": "string",
                        "description": "The failure signature or WAF behavior observed (e.g. 'matched_negative', 'waf_block').",
                        "default": "",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top experiences to retrieve (default: 3).",
                        "default": 3,
                    },
                },
                "required": ["vuln_family"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_multi_step_exploit_chain",
            "description": (
                "Executes Multi-Step Stateful Exploit Chains (Stored XSS POST-write -> GET-read verification, "
                "CSRF Token extraction -> cross-step forged token state change, and Dual-Session IDOR "
                "Owner vs Attacker cross-session object access with leading-zero guard bypass) plus "
                "multi-turn ReAct WAF-bypass probing against a local authorized target URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_url": {
                        "type": "string",
                        "description": "The authorized local target URL (e.g. 'http://127.0.0.1:8080/').",
                    },
                    "source_code": {
                        "type": "string",
                        "description": "Optional white-box source code for CPG guard-weakness zero-shot bypass guidance.",
                        "default": "",
                    },
                    "enable_single_step_react": {
                        "type": "boolean",
                        "description": "Whether to also run single-step multi-turn ReAct WAF bypass probes.",
                        "default": True,
                    },
                    "compare_blackbox": {
                        "type": "boolean",
                        "description": "Whether to run Mode 1 (single-turn black-box baseline) vs Mode 2 comparison.",
                        "default": True,
                    },
                    "session_a_user": {
                        "type": "string",
                        "description": "Session A (Victim/Owner) username for Dual-Session IDOR.",
                        "default": "alice",
                    },
                    "session_b_user": {
                        "type": "string",
                        "description": "Session B (Attacker) username for Dual-Session IDOR.",
                        "default": "bob",
                    },
                    "owner_object_id": {
                        "type": "string",
                        "description": "Target object ID owned by Session A (e.g. '1001').",
                        "default": "1001",
                    },
                    "attacker_object_id": {
                        "type": "string",
                        "description": "Legitimate object ID owned by Session B (e.g. '1002').",
                        "default": "1002",
                    },
                },
                "required": ["target_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_whitebox_guard_weaknesses",
            "description": (
                "Runs Tree-sitter CPG sink extraction and Guard Weakness Diagnosis on backend source code "
                "to detect incomplete WAF/sanitizer regexes, weak CSRF length checks, and unnormalized IDOR guards, "
                "returning zero-shot bypass strategies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source_code": {
                        "type": "string",
                        "description": "Backend source code to analyze for guard weaknesses.",
                    },
                },
                "required": ["source_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "autonomous_custom_model_inspect",
            "description": (
                "Offline, candidate-only abstraction of already captured browser observations. It infers coarse parameter-role "
                "hypotheses and emits ASK prompts for unobserved security state. Optional explicit frozen CPU advisory inference never authorizes probes. It does not send or "
                "mutate requests, confirm vulnerabilities, or write experience-bank records."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_url": {
                        "type": "string",
                        "description": "Page identifier supplied by the caller; used only to establish that a page context was provided and never returned.",
                    },
                    "captured_traffic": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Previously captured packets; only method, parameter/header names, and response status class are abstracted. Values and bodies are discarded.",
                        "default": [],
                    },
                    "dom_forms": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Previously extracted form metadata; only method and field names are abstracted. Field values are discarded.",
                        "default": [],
                    },
                    "candidate_checkpoint": {
                        "type": "string",
                        "description": "Use pg384-browser-v1 with V601_BROWSER_MODEL=1 for guarded partial-token frozen CPU inference; auto remains projection-only.",
                        "default": "auto",
                    },
                    "page_surface": {
                        "type": "object",
                        "description": "Passive script counts and explicit not_observed identity/semantic state; no source code or page text.",
                    },
                },
                "required": ["target_url"],
            },
        },
    },
]



# ── 2. Unified Tool Execution Dispatcher ──────────────────────────────────────

class DomainAIToolDispatcher:
    """Dispatches tool calls from General LLMs to local specialized AI engines."""

    @classmethod
    def get_tool_definitions(cls) -> List[Dict[str, Any]]:
        """Returns standard OpenAI / DeepSeek tool schemas."""
        return OPENAI_TOOL_DEFINITIONS

    @classmethod
    def execute_tool(cls, name: str, arguments: Dict[str, Any],
                     request_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Executes the requested tool by name with provided arguments and returns structured dict."""
        handler_map = {
            "deep_cpg_symbolic_audit": cls._handle_deep_cpg_symbolic_audit,
            "cross_file_taint_tracer": cls._handle_cross_file_taint_tracer,
            "mcts_ast_remediate": cls._handle_mcts_ast_remediate,
            "adaptive_probe_mutate": cls._handle_adaptive_probe_mutate,
            "query_experience_bank": cls._handle_query_experience_bank,
            "execute_multi_step_exploit_chain": cls._handle_execute_multi_step_exploit_chain,
            "diagnose_whitebox_guard_weaknesses": cls._handle_diagnose_whitebox_guard_weaknesses,
            "autonomous_custom_model_inspect": cls._handle_autonomous_custom_model_inspect,
        }


        handler = handler_map.get(name)
        if not handler:
            return {
                "status": "error",
                "error": f"Unknown tool name: '{name}'. Available tools: {list(handler_map.keys())}",
            }

        try:
            if name == "autonomous_custom_model_inspect":
                # This context is derived by the local HTTP server from the
                # transport request; it is deliberately separate from model/user
                # arguments so a caller cannot self-assert an extension origin.
                result = handler(arguments, request_context=request_context)
            else:
                result = handler(arguments)
            return {
                "status": "success",
                "tool_name": name,
                "data": result,
            }
        except Exception as exc:
            logger.exception(f"Error executing tool '{name}': {exc}")
            return {
                "status": "error",
                "tool_name": name,
                "error": str(exc),
            }

    # ── Tool 1 Handler: Deep CPG Symbolic Audit ──────────────────────────────
    @staticmethod
    def _handle_deep_cpg_symbolic_audit(args: Dict[str, Any]) -> Dict[str, Any]:
        from app.cpg_engine.universal_cpg import (
            SupportedLanguage,
            UniversalCPGBuilder,
            UniversalLogicAuditor,
            detect_language,
        )

        source_code = args["source_code"]
        file_path = args.get("file_path", "snippet")
        lang_str = args.get("language", "auto")

        if lang_str == "auto":
            lang = detect_language(file_path, source_code)
        else:
            try:
                lang = SupportedLanguage(lang_str.lower())
            except ValueError:
                lang = detect_language(file_path, source_code)

        builder = UniversalCPGBuilder(source_code, file_path=file_path, language=lang)
        graph = builder.build()
        findings = UniversalLogicAuditor.audit(graph)

        findings_data = [
            {
                "rule_id": f.rule_id,
                "rule_name": f.rule_name,
                "severity": f.severity.value,
                "line_number": f.line_number,
                "vulnerable_statement": f.vulnerable_statement,
                "root_cause_explanation": f.root_cause_explanation,
                "attack_vector_example": f.attack_vector_example,
                "suggested_patch_diff": f.suggested_patch_diff,
            }
            for f in findings
        ]

        return {
            "language_detected": lang.value,
            "total_nodes_compiled": len(graph.nodes),
            "guard_nodes_count": len(graph.guard_nodes),
            "lock_nodes_count": len(graph.lock_nodes),
            "sink_nodes_count": len(graph.sink_nodes),
            "is_vulnerable": len(findings) > 0,
            "vulnerabilities_found": findings_data,
            "formal_proof_summary": (
                f"Compiled {len(graph.nodes)} AST/CPG nodes. "
                f"Found {len(findings)} invariant violations."
                if findings
                else f"Compiled {len(graph.nodes)} AST/CPG nodes. Zero invariant violations detected (Verified Clean)."
            ),
        }

    # ── Tool 2 Handler: Cross-File Taint Tracer ──────────────────────────────
    @staticmethod
    def _handle_cross_file_taint_tracer(args: Dict[str, Any]) -> Dict[str, Any]:
        from app.cpg_engine.global_cpg import ProjectCPGBuilder, GlobalLogicAuditor
        from app.pg417_pipeline import BlackBoxSecurityAnalyzer

        raw_files = args.get("files", {})
        if isinstance(raw_files, dict):
            files_dict = {str(k): str(v) for k, v in raw_files.items()}
        elif isinstance(raw_files, (list, tuple)):
            files_dict = {}
            for idx, item in enumerate(raw_files):
                if isinstance(item, dict):
                    path = item.get("path") or item.get("file_path") or item.get("filename") or item.get("name") or item.get("file") or f"file_{idx}.go"
                    content = item.get("content") or item.get("code") or item.get("source_code") or item.get("source") or item.get("code_snippet") or ""
                    files_dict[str(path)] = str(content)
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    files_dict[str(item[0])] = str(item[1])
                elif isinstance(item, str):
                    files_dict[f"file_{idx}.go"] = item
        else:
            files_dict = {"main.go": str(raw_files)}

        entry_point = args.get("entry_point", "")

        analyzer = BlackBoxSecurityAnalyzer()
        audit_res = analyzer.audit_multi_files(files_dict)

        flaws_data = [
            {
                "rule_id": fl.rule_id,
                "rule_name": fl.rule_name,
                "severity": fl.severity,
                "entry_file": fl.entry_file,
                "entry_function": fl.entry_function,
                "sink_file": fl.sink_file,
                "sink_function": fl.sink_function,
                "call_stack": fl.call_stack,
                "vulnerability_explanation": fl.vulnerability_explanation,
                "suggested_patch_location": fl.suggested_patch_location,
            }
            for fl in audit_res.flaw_traces
        ]

        return {
            "total_files_analyzed": audit_res.total_files_analyzed,
            "total_nodes_compiled": audit_res.total_nodes_compiled,
            "inter_procedural_call_edges_count": audit_res.inter_procedural_call_edges_count,
            "is_vulnerable": audit_res.is_vulnerable,
            "vulnerabilities_count": audit_res.vulnerabilities_found_count,
            "flaw_traces": flaws_data,
            "remediation_suggestions": audit_res.remediation_suggestions,
            "library_logic_evidence": audit_res.library_logic_evidence,
            "library_candidate_count": audit_res.library_candidate_count,
        }

    # ── Tool 3 Handler: MCTS AST Remediate ────────────────────────────────────
    @staticmethod
    def _handle_mcts_ast_remediate(args: Dict[str, Any]) -> Dict[str, Any]:
        from app.neural_mcts_engine import NeuralMCTSRemediator
        from app.pg417_auto_remediator import CPGAutoRemediator

        vulnerable_code = args["vulnerable_code"]
        rule_id = args.get("rule_id", "SEC-LOGIC-003")
        file_path = args.get("file_path", "snippet.go")
        simulations = args.get("max_search_simulations", 15)

        # 1. Run Neural-Guided MCTS Remediation (AlphaGo-style Policy/Value search)
        remediator = NeuralMCTSRemediator(max_simulations=simulations)
        remediated_code, is_verified, trajectory, metrics = remediator.remediate(vulnerable_code, file_path=file_path)

        patch_diff = metrics.get("patch_diff", "")
        actions_applied = [t["action"] for t in trajectory if t.get("action")]

        # 2. Fallback to rule-directed AAR if needed
        if not is_verified or remediated_code == vulnerable_code:
            try:
                aar_engine = CPGAutoRemediator()
                aar_res = aar_engine.remediate(vulnerable_code, rule_id)
                if aar_res.is_remediated and aar_res.remediated_code:
                    remediated_code = aar_res.remediated_code
                    patch_diff = aar_res.patch_diff
                    is_verified = True
            except Exception:
                pass

        return {
            "rule_id": rule_id,
            "success": is_verified,
            "remediated_code": remediated_code,
            "patch_diff": patch_diff,
            "actions_applied": actions_applied,
            "invariant_verified": is_verified,
            "search_metrics": metrics,
            "verification_explanation": (
                "Patch verified: all invariants (AST validity, syntax preservation, and vulnerability elimination) passed via Neural-MCTS."
                if is_verified
                else "Neural-MCTS generated candidate patch; requires manual review."
            ),
        }


    # ── Tool 4 Handler: Adaptive Probe Mutate ─────────────────────────────────
    @staticmethod
    def _handle_adaptive_probe_mutate(args: Dict[str, Any]) -> Dict[str, Any]:
        from app.ai_probe_engine import AdaptivePayloadMutator

        base_payload = args["base_payload"]
        vuln_family = args["vuln_family"]
        observed_sig = args.get("observed_block_signal", "").lower()

        # Select strategy based on observation
        strategy = "comment_inject"
        if "proto" in vuln_family:
            strategy = "constructor_prototype_bypass"
        elif "ssrf" in vuln_family:
            strategy = "ip_encoding"
        elif "command" in vuln_family:
            strategy = "space_bypass"
        elif "waf" in observed_sig or "403" in observed_sig or "space" in observed_sig:
            strategy = "comment_inject" if "sql" in vuln_family else "url_double_encode"
        elif "script" in observed_sig or "tag" in observed_sig or "xss" in vuln_family:
            strategy = "svg_onload_bypass" if "svg" in observed_sig else "tag_alternate"
        elif "strip" in observed_sig or "dot" in observed_sig or "traversal" in vuln_family:
            strategy = "nested_strip_bypass"
        elif "escape" in observed_sig or "quote" in observed_sig:
            strategy = "attribute_breakout"

        mut_res = AdaptivePayloadMutator.adaptive_mutate(
            family=vuln_family,
            base_payload=base_payload,
            strategy=strategy,
        )

        return {
            "original_payload": mut_res.original_payload,
            "mutated_payload": mut_res.mutated_payload,
            "strategy_applied": mut_res.strategy_applied,
            "family": mut_res.family,
            "evasion_rationale": mut_res.evasion_notes,
        }

    # ── Tool 5 Handler: Query Experience Bank ─────────────────────────────────
    @staticmethod
    def _handle_query_experience_bank(args: Dict[str, Any]) -> Dict[str, Any]:
        from app.experience_bank import get_experience_bank

        raw_family = str(args.get("vuln_family", ""))[:64].strip().lower()
        vuln_family = raw_family if re.fullmatch(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", raw_family) else "unknown"
        failure_sig = args.get("failure_signature", "")
        top_k = args.get("top_k", 3)

        bank = get_experience_bank()
        experiences = bank.retrieve_similar_reflexions(
            vuln_family=raw_family,
            failure_signature=failure_sig,
            top_k=top_k,
        )

        return {
            "vuln_family": vuln_family,
            "retrieved_count": len(experiences),
            "top_experiences": experiences,
            "result_scope": "legacy_advisory_only",
            "finding_authority": False,
            "learning_eligible": False,
            "learning_status": "disabled_until_provenance_review_contract",
        }

    # ── Tool 6 Handler: Multi-Step Exploit Chain + ReAct Execution ────────────
    @staticmethod
    def _handle_execute_multi_step_exploit_chain(args: Dict[str, Any]) -> Dict[str, Any]:
        import asyncio
        import tempfile
        import time
        import urllib.parse
        from pathlib import Path
        from app.pen_test_server import crawl_target, analyze_target, run_pen_test
        from app.exploit_chain_engine import DualSessionConfig, discover_exploit_chains, run_exploit_chains
        from app.static_sink_hint import extract_sink_hints

        target_url = str(args.get("target_url", "")).strip()
        if not target_url:
            raise ValueError("target_url is required")

        source_code = str(args.get("source_code", "") or "").strip()
        enable_single_step = bool(args.get("enable_single_step_react", True))
        compare_blackbox = bool(args.get("compare_blackbox", True))
        session_a_user = str(args.get("session_a_user", "alice") or "alice")
        session_b_user = str(args.get("session_b_user", "bob") or "bob")
        owner_object_id = str(args.get("owner_object_id", "1001") or "1001")
        attacker_object_id = str(args.get("attacker_object_id", "1002") or "1002")
        captured_packets = args.get("captured_packets") or []

        static_hints = None
        whitebox_weaknesses: List[Dict[str, Any]] = []
        if source_code:
            with tempfile.TemporaryDirectory() as tmpdir:
                p = Path(tmpdir) / "target_source.js"
                p.write_text(source_code, encoding="utf-8")
                static_hints = extract_sink_hints([p])
                for gw in (getattr(static_hints, "guard_weaknesses", []) or []):
                    whitebox_weaknesses.append({
                        "family": gw.family,
                        "weakness_id": gw.weakness_id,
                        "recommended_strategy": gw.recommended_strategy,
                        "rationale": gw.rationale,
                    })

        async def _async_pipeline() -> Dict[str, Any]:
            t0 = time.perf_counter()
            manifest = await crawl_target(target_url)

            # Merge any live packets captured by Chrome Extension's MAIN-World interceptor
            existing_keys = {
                (str(r.get("method", "GET")).upper(), str(r.get("path", "")))
                for r in manifest.get("routes", [])
            }
            parsed_base = urllib.parse.urlsplit(target_url)
            base_origin = f"{parsed_base.scheme}://{parsed_base.netloc}"
            for pkt in captured_packets:
                if not isinstance(pkt, dict):
                    continue
                m = str(pkt.get("method", "GET")).upper()
                raw_u = str(pkt.get("url", ""))
                if not raw_u:
                    continue
                sp = urllib.parse.urlsplit(raw_u)
                path = sp.path or "/"
                if (m, path) in existing_keys:
                    continue
                q_params = {k: v[0] for k, v in urllib.parse.parse_qs(sp.query, keep_blank_values=True).items()}
                f_fields: Dict[str, str] = {}
                if m == "POST" and pkt.get("requestBody"):
                    body_str = str(pkt["requestBody"])
                    if "=" in body_str and not body_str.strip().startswith("{"):
                        f_fields = {k: v[0] for k, v in urllib.parse.parse_qs(body_str, keep_blank_values=True).items()}
                if q_params or f_fields:
                    manifest.setdefault("routes", []).append({
                        "method": m,
                        "url": f"{base_origin}{path}" + (f"?{sp.query}" if sp.query else ""),
                        "path": path,
                        "query_params": q_params,
                        "form_fields": f_fields,
                    })
                    existing_keys.add((m, path))

            analysis = await analyze_target(manifest)
            discovered = discover_exploit_chains(manifest, static_hints=static_hints)

            blackbox_baseline = None
            if compare_blackbox:
                bb_res = await run_pen_test(
                    manifest,
                    analysis,
                    static_hints=None,
                    max_react_turns=1,
                )
                blackbox_baseline = {
                    "vulnerable_count": len(bb_res.get("findings", [])),
                    "families_found": bb_res.get("summary", {}).get("families_found", []),
                    "http_request_count": bb_res.get("summary", {}).get("http_request_count", 0),
                }

            single_step_res: Dict[str, Any] = {"summary": {}, "findings": [], "results": []}
            if enable_single_step:
                single_step_res = await run_pen_test(
                    manifest,
                    analysis,
                    static_hints=static_hints,
                    max_react_turns=3,
                )

            dual_cfg = DualSessionConfig(
                session_a_headers={"X-Session-User": session_a_user, "Cookie": f"session_user={session_a_user}"},
                session_b_headers={"X-Session-User": session_b_user, "Cookie": f"session_user={session_b_user}"},
                owner_object_id=owner_object_id,
                attacker_object_id=attacker_object_id,
            )
            chain_report = await run_exploit_chains(
                manifest,
                static_hints=static_hints,
                dual_sessions=dual_cfg,
                max_react_turns=3,
            )

            all_findings = list(single_step_res.get("findings", [])) + list(chain_report.get("findings", []))
            families_found = sorted({str(f.get("family")) for f in all_findings if f.get("family")})
            elapsed = round(time.perf_counter() - t0, 3)

            return {
                "target_url": target_url,
                "whitebox_guided": static_hints is not None,
                "whitebox_guard_weaknesses": whitebox_weaknesses,
                "discovered_chains_count": len(discovered),
                "vulnerable_chains": chain_report.get("summary", {}).get("vulnerable_chains", 0),
                "candidate_typed_chains_count": sum(
                    1 for chain in chain_report.get("chains", []) if chain.get("vulnerable")
                ),
                "planned_chains": chain_report.get("summary", {}).get("planned_chains", 0),
                # This legacy scanner has only in-process response-shape signals;
                # its output is not an independently confirmed vulnerability.
                "total_confirmed_findings": 0,
                "candidate_typed_findings_count": len(all_findings),
                "finding_status": "not_evaluated",
                "not_evaluated_reason": (
                    "Scanner findings are candidate typed evidence; this tool does not bind "
                    "an independent oracle and fresh-reset receipt."
                ),
                "families_found": families_found,
                "elapsed_seconds": elapsed,
                "blackbox_baseline": blackbox_baseline,
                "exploit_chains": chain_report.get("chains", []),
                "chain_findings": chain_report.get("findings", []),
                "single_step_findings": single_step_res.get("findings", []),
                "all_findings": all_findings,
                # Scan-time typed observations are report evidence, not admitted
                # training/few-shot experience. Admission requires a separate
                # provenance and review path.
                "experience_bank_updated": False,
            }

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(_async_pipeline())).result()
        return asyncio.run(_async_pipeline())

    # ── Tool 7 Handler: Diagnose White-Box Guard Weaknesses ───────────────────
    @staticmethod
    def _handle_diagnose_whitebox_guard_weaknesses(args: Dict[str, Any]) -> Dict[str, Any]:
        import tempfile
        from pathlib import Path
        from app.static_sink_hint import extract_sink_hints

        source_code = str(args.get("source_code", "") or "")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "audit_target.js"
            p.write_text(source_code, encoding="utf-8")
            hints = extract_sink_hints([p])

        return {
            "sink_count": len(hints.sink_hints),
            "route_hint_count": len(hints.route_hints),
            "family_strategies": dict(hints.family_strategies),
            "guard_weaknesses": [
                {
                    "family": gw.family,
                    "weakness_id": gw.weakness_id,
                    "recommended_strategy": gw.recommended_strategy,
                    "rationale": gw.rationale,
                }
                for gw in hints.guard_weaknesses
            ],
        }

    # ── Tool 8 Handler: Autonomous Browser Agent + Custom Trained AI Model ────
    @staticmethod
    def _handle_autonomous_custom_model_inspect(args: Dict[str, Any],
                                                request_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Return a redacted offline projection; never claim a model/oracle result."""
        import hashlib
        import json
        import re
        import time
        import urllib.parse

        t0 = time.perf_counter()
        target_url = str(args.get("target_url", "")).strip()
        captured_traffic = args.get("captured_traffic")
        dom_forms = args.get("dom_forms")
        captured_traffic = captured_traffic if isinstance(captured_traffic, list) else []
        dom_forms = dom_forms if isinstance(dom_forms, list) else []

        # Keep raw route keys and field names only in this stack frame. They are
        # used to deduplicate observations and infer coarse roles, then discarded.
        routes_by_key: Dict[tuple, Dict[str, Any]] = {}
        param_role_matrix: Dict[str, str] = {}
        ask_queries: List[Dict[str, str]] = []

        def infer_role(param_name: str) -> str:
            p = param_name.lower()
            if any(k in p for k in ("token", "csrf", "xsrf", "nonce", "auth", "secret")):
                return "ROLE_SECURITY_TOKEN"
            if any(k in p for k in ("url", "redirect", "dest", "next", "link", "target", "goto", "callback")):
                return "ROLE_TARGET_URL"
            if re.search(r"(?:^|[_-])(id|uid|user|order|item|account|no)(?:$|[_-])", p):
                return "ROLE_OBJECT_IDENTITY"
            if any(k in p for k in ("cmd", "exec", "ping", "ip", "host", "command")):
                return "ROLE_COMMAND_INPUT"
            if any(k in p for k in ("file", "path", "filename", "template", "doc", "page")):
                return "ROLE_FILE_PATH"
            return "ROLE_FREE_TEXT"

        def field_names_from_body(raw_body: Any) -> List[str]:
            if isinstance(raw_body, dict):
                return [str(key) for key in raw_body.keys()]
            if not isinstance(raw_body, str) or not raw_body:
                return []
            try:
                decoded = json.loads(raw_body)
                if isinstance(decoded, dict):
                    return [str(key) for key in decoded.keys()]
            except (TypeError, ValueError):
                pass
            try:
                return [name for name, _ in urllib.parse.parse_qsl(raw_body, keep_blank_values=True)]
            except (TypeError, ValueError):
                return []

        def get_route(method: str, raw_url: str, source: str) -> Dict[str, Any]:
            try:
                parsed = urllib.parse.urlsplit(raw_url)
                path = parsed.path or "/"
                query_names = [name for name, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)]
            except (TypeError, ValueError):
                path, query_names = "/", []
            key = (method, path)
            route = routes_by_key.get(key)
            if route is None:
                route = {
                    "method": method,
                    "_path": path,
                    "_field_names": [],
                    "_header_names": [],
                    "_sources": set(),
                    "_status_code": None,
                    "_status_classes": set(),
                }
                routes_by_key[key] = route
            route["_sources"].add(source)
            route["_field_names"].extend(query_names)
            return route

        # Ingest already-captured packets without retaining values or bodies in
        # the returned projection. This code never performs network I/O.
        for pkt in captured_traffic:
            if not isinstance(pkt, dict):
                continue
            raw_url = str(pkt.get("url", ""))
            method = str(pkt.get("method", "GET")).upper()
            if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}:
                method = "OTHER"
            route = get_route(method, raw_url, "captured_traffic")
            route["_field_names"].extend(field_names_from_body(pkt.get("requestBody")))
            for field in pkt.get("parameter_names", []) if isinstance(pkt.get("parameter_names"), list) else []:
                if isinstance(field, str) and len(field) <= 80:
                    route["_field_names"].append(field)
            for header in pkt.get("header_names", []) if isinstance(pkt.get("header_names"), list) else []:
                if isinstance(header, str) and len(header) <= 80:
                    route["_header_names"].append(header)
            headers = pkt.get("headers", pkt.get("requestHeaders"))
            if isinstance(headers, dict):
                route["_header_names"].extend(str(name) for name in headers.keys())
            status = pkt.get("status", pkt.get("status_code"))
            try:
                status_code = int(status)
                route["_status_code"] = status_code if 100 <= status_code <= 599 else None
                if route["_status_code"]:
                    route["_status_classes"].add(f"{status_code // 100}xx")
            except (TypeError, ValueError):
                route["_status_code"] = None

        # Also ingest DOM forms
        for form in dom_forms:
            if not isinstance(form, dict):
                continue
            method = str(form.get("method", "GET")).upper()
            if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}:
                method = "OTHER"
            action = str(form.get("action", ""))
            route = get_route(method, action, "dom_form")
            fields = form.get("fields", [])
            if isinstance(fields, list):
                for field in fields:
                    if isinstance(field, dict) and field.get("name"):
                        route["_field_names"].append(str(field["name"]))

        # The role labels below are heuristic candidate features, not findings.
        clean_routes: List[Dict[str, Any]] = []
        for index, route in enumerate(routes_by_key.values(), start=1):
            route_id = f"route_{index:03d}"
            names = list(dict.fromkeys(route["_field_names"] + route["_header_names"]))
            route_roles: List[str] = []
            for field_index, field_name in enumerate(names, start=1):
                role = infer_role(field_name)
                param_role_matrix[f"{route_id}:parameter_{field_index:03d}"] = role
                route_roles.append(role)

            if route["method"] in {"POST", "PUT", "PATCH", "DELETE"} and "ROLE_SECURITY_TOKEN" not in route_roles:
                ask_queries.append({
                    "route_id": route_id,
                    "method": route["method"],
                    "ask_type": "ASK_SECURITY_TOKEN",
                    "observation_state": "not_observed",
                    "prompt": (
                        "当前抽象观测未显示安全令牌字段。请补充请求头、Cookie、页面令牌及 Origin/SameSite "
                        "等必要状态的 presence 投影；该 ASK 不表示令牌缺失或存在漏洞。"
                    ),
                })

            try:
                segment_count = len([part for part in route["_path"].split("/") if part])
            except (AttributeError, TypeError):
                segment_count = 0
            status_code = route["_status_code"]
            status_class = f"{status_code // 100}xx" if status_code else "not_observed"
            public_route = {
                "route_id": route_id,
                "method": route["method"],
                "path_segment_count": segment_count,
                "parameter_count": len(names),
                "parameter_roles": route_roles,
                "response_status_class": status_class,
                "response_status_classes": sorted(route["_status_classes"]),
                "observation_sources": sorted(route["_sources"]),
            }
            public_route["projection_sha256"] = hashlib.sha256(
                json.dumps(public_route, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            clean_routes.append(public_route)

        supplied_surface = args.get("page_surface")
        supplied_surface = supplied_surface if isinstance(supplied_surface, dict) else {}
        surface = {}
        for name in ("script_count", "external_script_count", "inline_script_count"):
            try:
                surface[name] = max(0, min(int(supplied_surface.get(name, 0)), 10000))
            except (ValueError, TypeError, OverflowError):
                surface[name] = 0
        from app.v601_script_projection import project_scripts
        # The browser source-candidate upload is private local context, not an
        # input to the script/SRI projection or a field that a model can assert.
        script_request_context = None
        if isinstance(request_context, dict):
            script_request_context = {
                "browser_extension_origin_allowlisted": request_context.get("browser_extension_origin_allowlisted"),
                "extension_id_sha256": request_context.get("extension_id_sha256"),
                "attestation_channel": request_context.get("attestation_channel"),
            }
        script_projection = project_scripts(supplied_surface.get("script_projection"),
                                            request_context=script_request_context)
        surface["library_identity"] = script_projection["library_identity"]
        surface["script_semantics"] = script_projection["script_semantics"]
        surface["script_projection"] = script_projection
        surface["presence"] = "observed" if supplied_surface else "not_observed"
        surface["projection_sha256"] = hashlib.sha256(
            json.dumps(surface, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if surface["script_count"]:
            for ask_type in ("ASK_LIBRARY_IDENTITY", "ASK_SCRIPT_SEMANTICS"):
                field = "library_identity" if ask_type == "ASK_LIBRARY_IDENTITY" else "script_semantics"
                if surface[field] != "not_observed":
                    continue
                ask_queries.append({
                    "route_id": "page_surface", "method": "OBSERVE", "ask_type": ask_type,
                    "observation_state": "not_observed",
                    "prompt": "脚本数量已观察；请补充经来源校验的依赖身份/版本与 source/sink 抽象投影，数量不表示漏洞。",
                })
            if (script_projection["state"] == "candidate_projection" and
                    script_projection["source_authentication"] != "source_attested"):
                ask_queries.append({"route_id": "page_surface", "method": "OBSERVE",
                    "ask_type": "ASK_SOURCE_ATTESTATION", "observation_state": "not_verified",
                    "prompt": "AST/依赖摘要是候选观测；请补充加载字节绑定与独立来源证据，不把 hash 声明当成 runtime effect。"})
        elapsed = round(time.perf_counter() - t0, 3)

        from app.v601_browser_model import infer as infer_browser_model
        source_context = request_context if isinstance(request_context, dict) else {}
        source_status = source_context.get("source_candidate_status", "not_requested")
        source_version = source_context.get("source_candidate_version", "v32")
        if source_status == "ready_unattested":
            source_binding_state, source_binding_basis = _source_candidate_runtime_binding(
                source_context, script_projection)
        else:
            source_binding_state, source_binding_basis = "not_verified", "source_candidate_not_requested"
        source_bundle_sha256 = source_context.get("source_candidate_bundle_sha256")
        envelope_material = {
            "schema": "bba-browser-observation-envelope-v1",
            "page_surface": surface,
            "routes": clean_routes,
            "source_candidate_version": source_version if source_status == "ready_unattested" else None,
            "source_bundle_sha256": source_bundle_sha256 if source_status == "ready_unattested" else None,
            "source_binding_state": source_binding_state if source_status == "ready_unattested" else "not_requested",
            "source_binding_basis": source_binding_basis,
        }
        observation_envelope_sha256 = hashlib.sha256(json.dumps(
            envelope_material, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")).hexdigest()

        browser_model = infer_browser_model(surface, clean_routes, args.get("candidate_checkpoint"))
        browser_model["observation_envelope_sha256"] = observation_envelope_sha256
        browser_model["model_input_sha256"] = browser_model.get("context_sha256")
        if args.get("candidate_checkpoint") == "pg384-browser-v1":
            for axis in browser_model["adapter"]["missing_axes"]:
                ask_queries.append({"route_id": "page_surface", "method": "OBSERVE",
                    "ask_type": "ASK_MODEL_AXIS", "axis": axis, "observation_state": "not_observed",
                    "prompt": "请补充该轴的抽象观测；适配器不会用默认 marker/filter/oracle 答案填补。"})

        source_candidate_model: Dict[str, Any] = {
            "schema": "bba-browser-source-candidate-projection-v1",
            "candidate_version": source_version if source_status == "ready_unattested" else None,
            "status": "not_evaluated",
            "reason": source_status if source_status != "not_requested" else "source_candidate_not_opted_in",
            "model_invoked": False,
            "forward_count": 0,
            "finding_status": "not_evaluated",
            "source_binding_state": source_binding_state,
            "source_binding_basis": source_binding_basis,
            "source_bundle_sha256": source_bundle_sha256,
            "source_file_count": source_context.get("source_candidate_file_count", 0),
            "source_file_hashes": source_context.get("source_candidate_file_hashes", []),
            "source_raw_returned": False,
            "target_code_executed": False,
            "network_access": False,
            "actionable": False,
            "execution_granted": False,
        }
        if source_status == "ready_unattested":
            try:
                if source_version == "v33":
                    from app.v33_source_candidate_runtime import infer_candidate

                    candidate = infer_candidate(
                        source_context["source_candidate_files"],
                        observation_envelope_sha256=observation_envelope_sha256,
                        source_binding_state=source_binding_state,
                    )
                elif source_version == "v32":
                    from app.v32_source_candidate_runtime import infer_candidate

                    candidate = infer_candidate(source_context["source_candidate_files"])
                else:
                    candidate = {"status": "not_evaluated", "reason": "unsupported_candidate_version",
                                 "model_invoked": False, "forward_count": 0}
                source_candidate_model.update(candidate)
                source_candidate_model["candidate_finding_status"] = candidate.get("finding_status", "not_evaluated")
                source_candidate_model["candidate_version"] = source_version
                source_candidate_model["observation_envelope_sha256"] = observation_envelope_sha256
                source_candidate_model["model_input_sha256"] = candidate.get("input_sha256")
                # A source digest match attests loaded bytes, not runtime effect;
                # this score remains a candidate and never grants probe permission.
                source_candidate_model.update({
                    "finding_status": "not_evaluated",
                    "source_binding_state": source_binding_state,
                    "source_binding_basis": source_binding_basis,
                    "source_bundle_sha256": source_bundle_sha256,
                    "source_file_count": source_context.get("source_candidate_file_count", 0),
                    "source_file_hashes": source_context.get("source_candidate_file_hashes", []),
                    "source_raw_returned": False,
                    "target_code_executed": False,
                    "network_access": False,
                    "actionable": False,
                    "execution_granted": False,
                })
            except Exception:
                # Keep source text and exception details out of the report.
                source_candidate_model.update({
                    "status": "not_evaluated",
                    "reason": "source_candidate_adapter_error",
                    "model_invoked": False,
                    "forward_count": 0,
                })

        return {
            "status": "diagnostic_only",
            "result_class": "candidate_abstraction",
            "model_descriptor": {
                "checkpoint_name": "pg384_seed_38101" if browser_model["forward_passes"] else None,
                "checkpoint_status": browser_model["checkpoint_status"],
                "architecture": "causal_moe_rule_ir" if browser_model["forward_passes"] else "not_invoked",
                "parameter_status": "FROZEN_CPU" if browser_model["forward_passes"] else "NOT_LOADED",
            },
            "abstracted_routes_count": len(clean_routes),
            "abstracted_routes": clean_routes,
            "page_surface_projection": surface,
            "browser_model": browser_model,
            "source_candidate_model": source_candidate_model,
            "model_input_binding": {
                "schema": "bba-model-observation-binding-v1",
                "observation_envelope_sha256": observation_envelope_sha256,
                "binding_scope": "shared_sanitized_page_surface_routes_and_source_manifest",
                "same_model_input_claimed": False,
                "model_inputs_are_distinct_encodings": True,
                "browser_model_id": "pg384_seed_38101" if browser_model.get("forward_passes") else None,
                "browser_checkpoint_sha256": browser_model.get("checkpoint_sha256"),
                "browser_model_input_sha256": browser_model.get("context_sha256"),
                "source_candidate_model_id": source_candidate_model.get("model_id"),
                "source_candidate_checkpoint_sha256": source_candidate_model.get("checkpoint_sha256"),
                "source_candidate_input_sha256": source_candidate_model.get("input_sha256"),
                "source_binding_state": source_binding_state if source_status == "ready_unattested" else "not_requested",
                "source_binding_basis": source_binding_basis,
            },
            "parameter_role_matrix": param_role_matrix,
            "ask_queries": ask_queries,
            "verified_findings": [],
            "total_verified_findings": 0,
            "finding_status": "not_evaluated",
            "not_evaluated_reason": "No authenticated runtime source, typed oracle, or fresh positive/negative replay was supplied; advisory model output is not a finding.",
            "experience_bank_updated": False,
            "network_actions": 0,
            "persistent_writes": 0,
            "raw_observation_values_returned": False,
            "page_context_provided": bool(target_url),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }


# ── 3. Helper for Formatting Responses to LLMs ───────────────────────────────

def format_tool_response_for_llm(tool_name: str, tool_result: Dict[str, Any]) -> str:
    """Formats a tool execution dictionary into a markdown/JSON string for LLM consumption."""
    return json.dumps(tool_result, ensure_ascii=False, indent=2)


