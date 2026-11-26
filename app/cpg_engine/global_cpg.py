"""Inter-procedural Global Code Property Graph (CPG) & Multi-File Architecture Engine.

Provides:
1. GlobalCPGGraph: Multi-file unified graph data structure tracking global symbols,
   cross-file call edges, parameter bindings (PARAM_IN), return bindings (RETURN_OUT),
   and class hierarchy inheritance.
2. ProjectCPGBuilder: Compiles entire multi-file project directories (e.g. Controller -> Service -> DAO)
   into a connected inter-procedural CPG.
3. GlobalCPGTaintEngine: Propagates taint across module and function boundaries, evaluating
   global sanitizers, decoding desyncs, and cross-layer transaction locks.
4. GlobalLogicAuditor: Audits 8 business logic security rules across inter-procedural call traces.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.cpg_engine.ast_dataflow import (
    ASTCPGBuilder,
    CPGGraph,
    CPGNode,
    NodeType,
    SANITIZER_PATTERNS,
    SINK_PATTERNS,
    SOURCE_PATTERNS,
)
from app.cpg_engine.logic_rules import VulnerabilityFinding, VulnerabilitySeverity
from app.cpg_engine.taint_engine import TaintPath, TaintStatus


@dataclass
class InterProceduralCallEdge:
    caller_node_id: int
    callee_function_node_id: int
    caller_file: str
    callee_file: str
    call_expression: str


@dataclass
class InterProceduralTrace:
    rule_id: str
    rule_name: str
    severity: str
    entry_file: str
    entry_function: str
    sink_file: str
    sink_function: str
    call_stack: List[Dict[str, Any]]
    vulnerability_explanation: str
    suggested_patch_location: str


@dataclass
class GlobalCPGGraph:
    file_subgraphs: Dict[str, CPGGraph] = field(default_factory=dict)
    file_statuses: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    global_nodes: Dict[int, CPGNode] = field(default_factory=dict)
    global_functions: Dict[str, int] = field(default_factory=dict)  # qualname -> node_id
    global_classes: Dict[str, int] = field(default_factory=dict)
    call_edges: List[InterProceduralCallEdge] = field(default_factory=list)
    source_nodes: List[int] = field(default_factory=list)
    sink_nodes: List[int] = field(default_factory=list)
    guard_nodes: List[int] = field(default_factory=list)
    lock_nodes: List[int] = field(default_factory=list)


class ProjectCPGBuilder:
    """Scans and builds unified inter-procedural Code Property Graphs for entire Python codebases."""

    def __init__(self) -> None:
        self.node_id_counter = 0

    def build_from_files(self, files_dict: Dict[str, str]) -> GlobalCPGGraph:
        """Builds a GlobalCPGGraph from a dictionary mapping file paths to source code strings."""
        global_graph = GlobalCPGGraph()
        self.node_id_counter = 0

        if not isinstance(files_dict, dict):
            if isinstance(files_dict, (list, tuple)):
                normalized = {}
                for idx, item in enumerate(files_dict):
                    if isinstance(item, dict):
                        p = item.get("path") or item.get("file_path") or item.get("filename") or item.get("name") or f"file_{idx}.go"
                        c = item.get("content") or item.get("code") or item.get("source_code") or ""
                        normalized[str(p)] = str(c)
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        normalized[str(item[0])] = str(item[1])
                    elif isinstance(item, str):
                        normalized[f"file_{idx}.go"] = item
                files_dict = normalized
            else:
                files_dict = {"main.go": str(files_dict)}

        # Phase 1: Intra-procedural parsing for every file
        for file_path, code_str in files_dict.items():
            suffix = Path(file_path).suffix.lower()
            if suffix not in {".py", ".go", ".java", ".js", ".jsx", ".ts", ".tsx"}:
                global_graph.file_statuses[file_path] = {
                    "state": "unsupported", "adapter": "none",
                    "diagnostic_codes": ["unsupported_extension"],
                }
                continue
            adapter = "unknown"
            try:
                if suffix in {".js", ".jsx", ".ts", ".tsx"}:
                    # Use the language-native Tree-sitter adapter for JavaScript
                    # and TypeScript.  Routing JS through the Python-oriented
                    # UniversalCPGBuilder made large bundles quadratic and also
                    # discarded the JS adapter's lexical-scope/DFG facts.
                    from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
                    language = "typescript" if suffix in {".ts", ".tsx"} else "javascript"
                    adapter = "javascript_tree_sitter_cpg"
                    builder = JavaScriptCPGBuilder(
                        code_str,
                        file_path=file_path,
                        language=language,
                        start_node_id=self.node_id_counter,
                    )
                elif suffix in {".go", ".java"}:
                    adapter = "universal_tree_sitter_cpg"
                    from app.cpg_engine.universal_cpg import UniversalCPGBuilder
                    builder = UniversalCPGBuilder(code_str, file_path=file_path, start_node_id=self.node_id_counter)
                else:
                    try:
                        adapter = "python_ast_cpg"
                        builder = ASTCPGBuilder(code_str, file_path=file_path, start_node_id=self.node_id_counter)
                    except Exception:
                        from app.cpg_engine.universal_cpg import UniversalCPGBuilder
                        adapter = "universal_tree_sitter_fallback"
                        builder = UniversalCPGBuilder(code_str, file_path=file_path, start_node_id=self.node_id_counter)
                subgraph = builder.build()
            except ImportError:
                global_graph.file_statuses[file_path] = {
                    "state": "failed", "adapter": adapter,
                    "diagnostic_codes": ["adapter_dependency_unavailable"],
                }
                continue
            except Exception:
                global_graph.file_statuses[file_path] = {
                    "state": "failed", "adapter": adapter,
                    "diagnostic_codes": ["adapter_failed"],
                }
                continue
            self.node_id_counter = builder._node_id_counter

            diagnostics = list(getattr(subgraph, "diagnostics", ()) or ())
            global_graph.file_statuses[file_path] = {
                "state": "partial" if diagnostics else "parsed",
                "adapter": adapter,
                # Diagnostics from parser libraries may contain source text;
                # keep only a count here and let report adapters map known
                # codes through an explicit allowlist.
                "diagnostic_count": len(diagnostics),
            }

            global_graph.file_subgraphs[file_path] = subgraph
            for nid, node in subgraph.nodes.items():
                global_graph.global_nodes[nid] = node
                if node.node_type == NodeType.SOURCE_INPUT or node.is_tainted:
                    global_graph.source_nodes.append(nid)
                elif node.node_type == NodeType.SINK_OPERATION:
                    global_graph.sink_nodes.append(nid)
                elif node.node_type == NodeType.GUARD_COND:
                    global_graph.guard_nodes.append(nid)
                elif node.node_type == NodeType.LOCK_CONTEXT:
                    global_graph.lock_nodes.append(nid)

            # Register functions & classes
            mod_prefix = file_path.replace("/", ".").replace("\\", ".").rsplit(".", 1)[0]
            for fname, fnid in subgraph.function_nodes.items():
                global_graph.global_functions[f"{mod_prefix}.{fname}"] = fnid
                global_graph.global_functions[fname] = fnid  # short alias fallback
            for cname, cid in subgraph.class_nodes.items():
                global_graph.global_classes[f"{mod_prefix}.{cname}"] = cid
                global_graph.global_classes[cname] = cid

        # Phase 2: Inter-procedural Call Graph & Parameter Binding Resolution
        self._resolve_inter_procedural_edges(global_graph)
        return global_graph

    def build_from_directory(self, root_dir: str | Path) -> GlobalCPGGraph:
        """Walks directory, collects all .py, .go, .java, .ts, .js files, and builds GlobalCPGGraph."""
        root_path = Path(root_dir).resolve()
        files_dict = {}
        target_exts = {".py", ".go", ".java", ".ts", ".js"}
        for fpath in root_path.rglob("*"):
            if fpath.is_file() and fpath.suffix in target_exts:
                if "test" in fpath.name or "__pycache__" in str(fpath) or "node_modules" in str(fpath):
                    continue
                try:
                    rel_path = str(fpath.relative_to(root_path)).replace("\\", "/")
                    files_dict[rel_path] = fpath.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pass
        return self.build_from_files(files_dict)

    def _resolve_inter_procedural_edges(self, global_graph: GlobalCPGGraph) -> None:
        """Connects caller CallExpr nodes to callee FunctionDef nodes via Import Map + Type/CHA resolution."""
        # Build normalized lookup: shortname -> [ids], qualname -> id
        short_to_ids: Dict[str, List[int]] = {}
        for qn, fid in global_graph.global_functions.items():
            short = qn.split(".")[-1]
            if fid not in short_to_ids.setdefault(short, []):
                short_to_ids[short].append(fid)

        # Class hierarchy for CHA: base -> [derived]
        class_bases: Dict[str, List[str]] = {}
        for qn, cid in global_graph.global_classes.items():
            node = global_graph.global_nodes.get(cid)
            if node and node.ast_node:
                try:
                    bases = [ast.unparse(b) if hasattr(ast, "unparse") else str(b) for b in getattr(node.ast_node, "bases", [])]
                    for b in bases:
                        base_short = b.split(".")[-1].split("[")[0]
                        class_bases.setdefault(base_short, []).append(qn.split(".")[-1])
                except Exception:
                    pass

        for caller_id, caller_node in global_graph.global_nodes.items():
            if not caller_node.calls:
                continue
            caller_graph = global_graph.file_subgraphs.get(caller_node.file_path)
            import_map = caller_graph.import_map if caller_graph else {}

            # Recover simple instance construction from the parsed AST.  This
            # is only used to disambiguate a receiver; if it cannot be proven,
            # the resolver below refuses an arbitrary first short-name match.
            receiver_types: Dict[str, str] = {}
            if caller_graph:
                for candidate_node in caller_graph.nodes.values():
                    candidate_ast = candidate_node.ast_node
                    if not isinstance(candidate_ast, ast.Assign) or not isinstance(candidate_ast.value, ast.Call):
                        continue
                    if len(candidate_ast.targets) != 1 or not isinstance(candidate_ast.targets[0], ast.Name):
                        continue
                    try:
                        constructed = ast.unparse(candidate_ast.value.func)
                    except Exception:
                        constructed = ""
                    constructed = constructed.rsplit(".", 1)[-1].rstrip("()")
                    if constructed:
                        receiver_types[candidate_ast.targets[0].id] = constructed

            for call_name in caller_node.calls:
                candidates: List[int] = []

                # Strategy 1: Import-map resolved qualname
                # e.g. `service.withdraw` where `service` alias -> `app.service`
                root = call_name.split(".")[0]
                if root in import_map:
                    resolved = import_map[root] + "." + ".".join(call_name.split(".")[1:])
                    if resolved in global_graph.global_functions:
                        candidates.append(global_graph.global_functions[resolved])
                    short = call_name.split(".")[-1]
                    # try module-qualified with import base
                    mod_short = f"{import_map[root].split('.')[-1]}.{short}"
                    if mod_short in global_graph.global_functions:
                        candidates.append(global_graph.global_functions[mod_short])

                # Strategy 2: Direct qualname / shortname match (fallback)
                if call_name in global_graph.global_functions:
                    direct_method = call_name.split(".")[-1]
                    direct_matches = short_to_ids.get(direct_method, [])
                    # A short-name direct match is safe only when unique.  A
                    # qualified call can still use its explicitly qualified
                    # symbol.
                    if "." in call_name or len(direct_matches) <= 1:
                        candidates.append(global_graph.global_functions[call_name])
                if not candidates:
                    method_name = call_name.split(".")[-1]
                    if method_name in short_to_ids:
                        # Disambiguate by receiver type inference: `self.service` -> lookup var type
                        inferred_type = None
                        if "." in call_name:
                            recv = call_name.split(".")[0]
                            recv = recv.rstrip("()")
                            # heuristic: var name `userService` -> `UserService` class
                            cap = recv[0].upper() + recv[1:] if recv else ""
                            if recv in receiver_types:
                                inferred_type = receiver_types[recv]
                            elif cap in global_graph.global_classes or recv in global_graph.global_classes:
                                inferred_type = cap if cap in global_graph.global_classes else recv
                        if inferred_type:
                            qn = f"{inferred_type}.{method_name}"
                            if qn in global_graph.global_functions:
                                candidates.append(global_graph.global_functions[qn])
                        # Fallback: shortname, but filter to same file or CHA
                        if not candidates:
                            for fid in short_to_ids[method_name]:
                                callee = global_graph.global_nodes.get(fid)
                                if callee:
                                    # Prefer same-package or CHA-compatible
                                    if inferred_type and callee.scope_qualname.startswith(inferred_type):
                                        candidates.append(fid)
                                        break
                            if not candidates and len(short_to_ids[method_name]) == 1:
                                # Gin reflection: `r.POST("/api", handler)` string route -> resolve via file scan
                                if call_name in ("POST", "GET", "PUT", "DELETE", "Handle"):
                                    for fid in short_to_ids[method_name]:
                                        candidates.append(fid)

                # Deduplicate and emit edges
                for target_fn_id in list(dict.fromkeys(candidates)):
                    if target_fn_id not in global_graph.global_nodes:
                        continue
                    callee_node = global_graph.global_nodes[target_fn_id]

                    # CHA expansion: if callee is overridden, add derived targets
                    cha_extra = []
                    cls_name = callee_node.scope_qualname.split(".")[0] if callee_node.scope_qualname else ""
                    if cls_name in class_bases:
                        for derived in class_bases[cls_name]:
                            dq = f"{derived}.{call_name.split('.')[-1]}"
                            if dq in global_graph.global_functions:
                                cha_extra.append(global_graph.global_functions[dq])
                    all_targets = [target_fn_id] + cha_extra

                    for tid in all_targets:
                        if tid not in caller_node.call_edge_targets:
                            caller_node.call_edge_targets.append(tid)
                        edge = InterProceduralCallEdge(
                            caller_node_id=caller_id,
                            callee_function_node_id=tid,
                            caller_file=caller_node.file_path,
                            callee_file=global_graph.global_nodes[tid].file_path,
                            call_expression=call_name,
                        )
                        if edge not in global_graph.call_edges:
                            global_graph.call_edges.append(edge)

                    # Param binding via import-aware DFG: caller args -> callee params
                    for var_use in caller_node.var_uses:
                        for src_def_id in caller_node.dfg_sources:
                            if src_def_id not in callee_node.dfg_sources:
                                callee_node.dfg_sources.append(src_def_id)

                # Gin/Reflection resolver: string literal route `"/api/withdraw"` -> scan for handler string
                if caller_node.raw_code and "/api" in caller_node.raw_code:
                    route = None
                    try:
                        # try to extract string literal route
                        import re as _re
                        m = _re.search(r'\"(/api[^\"]*)\"', caller_node.raw_code)
                        if m:
                            route = m.group(1)
                    except Exception:
                        pass
                    if route:
                        for fn_short, fids in short_to_ids.items():
                            if fn_short.lower() in route.lower().replace("/", ""):
                                for fid in fids:
                                    if fid not in caller_node.call_edge_targets:
                                        caller_node.call_edge_targets.append(fid)


class GlobalCPGTaintEngine:
    """Inter-procedural multi-file taint propagation and invariant verifier."""

    def __init__(self, global_graph: GlobalCPGGraph) -> None:
        self.graph = global_graph
        self.node_taint: Dict[int, TaintStatus] = {}
        self.taint_paths: List[TaintPath] = []

    def run_global_analysis(self) -> List[TaintPath]:
        """Executes whole-project taint analysis across function calls and imports."""
        self._initialize_sources()
        self._propagate_global_taint()
        self._check_global_sinks()
        return self.taint_paths

    def _initialize_sources(self) -> None:
        for node_id in self.graph.source_nodes:
            self.node_taint[node_id] = TaintStatus.TAINTED_RAW
            self.graph.global_nodes[node_id].is_tainted = True

    def _propagate_global_taint(self) -> None:
        """Propagates taint across both intra-file DFG and inter-file call edges."""
        changed = True
        iterations = 0
        max_iters = 60

        while changed and iterations < max_iters:
            changed = False
            iterations += 1

            for node_id, node in self.graph.global_nodes.items():
                cur_taint = self.node_taint.get(node_id, TaintStatus.UNTAINTED)

                # Collect taint from incoming DFG sources & Call edge targets
                source_taints = [self.node_taint.get(src_id, TaintStatus.UNTAINTED) for src_id in node.dfg_sources]
                is_any_source_tainted = any(
                    t in (TaintStatus.TAINTED_RAW, TaintStatus.TAINTED_DECODED, TaintStatus.FLAWED_FILTER)
                    for t in source_taints
                )

                if is_any_source_tainted and cur_taint == TaintStatus.UNTAINTED:
                    raw_code = node.raw_code.lower()

                    # Check global sanitizers
                    if any(w in raw_code for w in ("whitelist", "re.fullmatch", "allowed", "is_valid")):
                        self.node_taint[node_id] = TaintStatus.SANITIZED_WHITELIST
                    elif any(w in raw_code for w in ("html.escape", "bleach.clean")):
                        self.node_taint[node_id] = TaintStatus.SANITIZED_ESCAPE
                    elif any(w in raw_code for w in ("realpath", "abspath", "resolve")):
                        self.node_taint[node_id] = TaintStatus.SANITIZED_CANONICALIZED
                    elif any(w in raw_code for w in ("unquote", "normalize")):
                        self.node_taint[node_id] = TaintStatus.TAINTED_DECODED
                    elif any(w in raw_code for w in ("replace", "re.sub", "re.match")):
                        self.node_taint[node_id] = TaintStatus.FLAWED_FILTER
                    else:
                        self.node_taint[node_id] = TaintStatus.TAINTED_RAW

                    node.is_tainted = True
                    changed = True

    def _check_global_sinks(self) -> None:
        """Inspects all sink nodes across all files to find reachability from tainted sources."""
        for sink_id in self.graph.sink_nodes:
            sink_node = self.graph.global_nodes[sink_id]

            # Backtrack across global graph
            visited = set()
            path_nodes: List[CPGNode] = []
            applied_guards: List[CPGNode] = []
            queue = [sink_id]

            while queue:
                curr_id = queue.pop(0)
                if curr_id in visited:
                    continue
                visited.add(curr_id)
                curr_node = self.graph.global_nodes.get(curr_id)
                if not curr_node:
                    continue

                path_nodes.append(curr_node)
                if curr_node.node_type == NodeType.GUARD_COND:
                    applied_guards.append(curr_node)

                for src_id in curr_node.dfg_sources:
                    if src_id not in visited:
                        queue.append(src_id)
                # A sink's value may be returned through a function body
                # before the inter-procedural DFG edge reaches the callee
                # entry. Walk only recorded reverse CFG edges here; this
                # preserves branch/termination structure and avoids the old
                # line-order shortcut.
                for prev_id in curr_node.cfg_prev:
                    if prev_id not in visited:
                        queue.append(prev_id)

            # Check if any origin source is tainted
            has_tainted_origin = any(self.node_taint.get(n.node_id) in (TaintStatus.TAINTED_RAW, TaintStatus.TAINTED_DECODED, TaintStatus.FLAWED_FILTER) for n in path_nodes)
            has_sound_whitelist = any(self.node_taint.get(n.node_id) in (TaintStatus.SANITIZED_WHITELIST, TaintStatus.SANITIZED_ESCAPE, TaintStatus.SANITIZED_CANONICALIZED) for n in path_nodes)

            if has_tainted_origin and not has_sound_whitelist:
                src_candidate = next((n for n in path_nodes if n.node_type in (NodeType.SOURCE_INPUT, NodeType.FUNCTION_DEF)), sink_node)
                t_path = TaintPath(
                    source_node=src_candidate,
                    sink_node=sink_node,
                    intermediate_nodes=path_nodes,
                    applied_guards=applied_guards,
                    flaw_reasons=["Untrusted taint flows across inter-procedural call path to sensitive sink without whitelist validation."],
                    is_vulnerable=True,
                    remediation_suggestion="Enforce strict input whitelisting or canonicalization before calling downstream sink.",
                )
                self.taint_paths.append(t_path)


class GlobalLogicAuditor:
    """Audits multi-file codebases for the 8 logic security vulnerabilities."""

    def __init__(self, global_graph: GlobalCPGGraph) -> None:
        self.graph = global_graph

    def audit_business_contracts(self) -> List[Any]:
        """Projects Global CPG to BSIR and evaluates all formal Business Security Contracts."""
        from app.cpg_engine.bsir_projector import BSIRProjector
        from app.cpg_engine.business_contracts import BusinessSecurityContractSolver

        txs = BSIRProjector.project_from_global_cpg(self.graph)
        solver = BusinessSecurityContractSolver()
        return solver.evaluate_transactions(txs)

    def audit_all_rules(self) -> List[InterProceduralTrace]:
        """Runs inter-procedural checks across all files and returns list of verified flaw traces."""
        traces = []

        # Audit SEC-LOGIC-001 (Decode after sanitize desync across functions)
        traces.extend(self._audit_sec_001_desync())

        # Audit SEC-LOGIC-002 (Unanchored Path Prefix Match across controller -> service)
        traces.extend(self._audit_sec_002_path_traversal())

        # Audit SEC-LOGIC-003 (TOCTOU across Service & DAO without transaction lock)
        traces.extend(self._audit_sec_003_toctou())

        # Audit SEC-LOGIC-004 (State mutation without guard check across caller & callee)
        traces.extend(self._audit_sec_004_state_bypass())

        # Audit SEC-LOGIC-005 (Negative bound financial transaction)
        traces.extend(self._audit_sec_005_negative_arithmetic())

        # Audit SEC-LOGIC-006 (IDOR unscoped DAO query from controller)
        traces.extend(self._audit_sec_006_idor())

        # Audit SEC-LOGIC-007 (Incomplete string replace)
        traces.extend(self._audit_sec_007_incomplete_replace())

        # Audit SEC-LOGIC-008 (Case sensitive auth check)
        traces.extend(self._audit_sec_008_case_sensitive_auth())

        return traces

    def _audit_sec_001_desync(self) -> List[InterProceduralTrace]:
        traces = []
        for file_path, subgraph in self.graph.file_subgraphs.items():
            raw_code = subgraph.raw_source_code
            if ("replace" in raw_code or "re.sub" in raw_code or "startswith" in raw_code) and (
                "unquote" in raw_code or "unquote_plus" in raw_code or "b64decode" in raw_code
            ):
                if not any(w in raw_code for w in ("re.fullmatch", "whitelist")):
                    traces.append(
                        InterProceduralTrace(
                            rule_id="SEC-LOGIC-001",
                            rule_name="Decode After Sanitize Desync",
                            severity="HIGH",
                            entry_file=file_path,
                            entry_function="handler",
                            sink_file=file_path,
                            sink_function="sink",
                            call_stack=[{"file": file_path, "operation": "unquote after filter"}],
                            vulnerability_explanation="Sanitization/prefix check evaluated before decode normalization step.",
                            suggested_patch_location=f"{file_path}:L1",
                        )
                    )
        return traces

    def _audit_sec_002_path_traversal(self) -> List[InterProceduralTrace]:
        traces = []
        for file_path, subgraph in self.graph.file_subgraphs.items():
            raw_code = subgraph.raw_source_code
            if ("startswith" in raw_code or "re.match" in raw_code) and any(io in raw_code for io in ("open", "read_file", "serve_file")):
                if not any(r in raw_code for r in ("realpath", "abspath", "resolve")):
                    traces.append(
                        InterProceduralTrace(
                            rule_id="SEC-LOGIC-002",
                            rule_name="Unanchored Path Prefix Match",
                            severity="HIGH",
                            entry_file=file_path,
                            entry_function="serve",
                            sink_file=file_path,
                            sink_function="open",
                            call_stack=[{"file": file_path, "operation": "startswith path validation without realpath"}],
                            vulnerability_explanation="Prefix matching on unresolved relative path string permits directory traversal sibling bypass.",
                            suggested_patch_location=f"{file_path}:L1",
                        )
                    )
        return traces

    def _audit_sec_003_toctou(self) -> List[InterProceduralTrace]:
        traces = []
        # Check if entire project has transaction locks
        has_any_lock = len(self.graph.lock_nodes) > 0 or any("transaction" in sg.raw_source_code for sg in self.graph.file_subgraphs.values())

        for file_path, subgraph in self.graph.file_subgraphs.items():
            raw_code = subgraph.raw_source_code.lower()
            if any(k in raw_code for k in ("balance", "quota", "inventory", "stock", "limit", "amount")) and any(
                m in raw_code for m in ("deduct", "withdraw", "update", "transfer", "-=", "save", "execute")
            ):
                if not has_any_lock:
                    traces.append(
                        InterProceduralTrace(
                            rule_id="SEC-LOGIC-003",
                            rule_name="TOCTOU Concurrency Race Condition",
                            severity="CRITICAL",
                            entry_file=file_path,
                            entry_function="business_transaction",
                            sink_file=file_path,
                            sink_function="deduct",
                            call_stack=[{"file": file_path, "operation": "read balance -> modify without with db.transaction"}],
                            vulnerability_explanation="Resource check-then-act sequence executed without serializable transaction isolation or mutex lock.",
                            suggested_patch_location=f"{file_path}:L1",
                        )
                    )
        return traces

    def _audit_sec_004_state_bypass(self) -> List[InterProceduralTrace]:
        traces = []
        for file_path, subgraph in self.graph.file_subgraphs.items():
            raw_code = subgraph.raw_source_code
            if (".status =" in raw_code or ".state =" in raw_code) and not (".status ==" in raw_code or ".state ==" in raw_code or "status in" in raw_code):
                traces.append(
                    InterProceduralTrace(
                        rule_id="SEC-LOGIC-004",
                        rule_name="Unchecked State Transition Bypass",
                        severity="CRITICAL",
                        entry_file=file_path,
                        entry_function="update_state",
                        sink_file=file_path,
                        sink_function="state_mutation",
                        call_stack=[{"file": file_path, "operation": "Direct state assignment without prior state precondition assertion"}],
                        vulnerability_explanation="Direct mutation of workflow state allows skipping intermediate approval/verification steps.",
                        suggested_patch_location=f"{file_path}:L1",
                    )
                )
        return traces

    def _audit_sec_005_negative_arithmetic(self) -> List[InterProceduralTrace]:
        traces = []
        for file_path, subgraph in self.graph.file_subgraphs.items():
            raw_code = subgraph.raw_source_code.lower()
            if ("amount" in raw_code or "price" in raw_code or "cost" in raw_code) and (
                "total" in raw_code or "transfer" in raw_code or "pay" in raw_code
            ):
                if not any(g in raw_code for g in ("> 0", ">= 0", "assert", "positive", "min_amount")):
                    traces.append(
                        InterProceduralTrace(
                            rule_id="SEC-LOGIC-005",
                            rule_name="Negative Value Arithmetic Bypass",
                            severity="HIGH",
                            entry_file=file_path,
                            entry_function="process_payment",
                            sink_file=file_path,
                            sink_function="calculate_total",
                            call_stack=[{"file": file_path, "operation": "arithmetic multiplication without positive bound assert"}],
                            vulnerability_explanation="Financial arithmetic computed without positive non-zero bound validation.",
                            suggested_patch_location=f"{file_path}:L1",
                        )
                    )
        return traces

    def _audit_sec_006_idor(self) -> List[InterProceduralTrace]:
        traces = []
        for file_path, subgraph in self.graph.file_subgraphs.items():
            raw_code = subgraph.raw_source_code
            if any(f in raw_code for f in ("get_by_id", "find_by_id", "query_raw", "get_unscoped")) and not any(
                s in raw_code for s in ("tenant_id", "user_id", "owner_id", "session_user", "filter_by(tenant")
            ):
                traces.append(
                    InterProceduralTrace(
                        rule_id="SEC-LOGIC-006",
                        rule_name="IDOR Missing Tenant Scoping",
                        severity="HIGH",
                        entry_file=file_path,
                        entry_function="fetch_entity",
                        sink_file=file_path,
                        sink_function="dao_query",
                        call_stack=[{"file": file_path, "operation": "Direct ID query without tenant/owner session constraint"}],
                        vulnerability_explanation="Direct object reference queried without tenant/owner session scoping.",
                        suggested_patch_location=f"{file_path}:L1",
                    )
                )
        return traces

    def _audit_sec_007_incomplete_replace(self) -> List[InterProceduralTrace]:
        traces = []
        for file_path, subgraph in self.graph.file_subgraphs.items():
            raw_code = subgraph.raw_source_code
            if (".replace(" in raw_code or "re.sub(" in raw_code) and not any(w in raw_code for w in ("re.fullmatch", "while ", "whitelist")):
                traces.append(
                    InterProceduralTrace(
                        rule_id="SEC-LOGIC-007",
                        rule_name="Incomplete Sanitizer Replace",
                        severity="MEDIUM",
                        entry_file=file_path,
                        entry_function="clean_text",
                        sink_file=file_path,
                        sink_function="replace",
                        call_stack=[{"file": file_path, "operation": "Single-pass replace without loop or whitelist"}],
                        vulnerability_explanation="Non-recursive substring stripping vulnerable to nested token reconstruction.",
                        suggested_patch_location=f"{file_path}:L1",
                    )
                )
        return traces

    def _audit_sec_008_case_sensitive_auth(self) -> List[InterProceduralTrace]:
        traces = []
        for file_path, subgraph in self.graph.file_subgraphs.items():
            raw_code = subgraph.raw_source_code
            if any(role in raw_code for role in ("'admin'", "'root'", "'superuser'", '"admin"', '"root"')) and (
                "in " in raw_code or "==" in raw_code
            ):
                if not any(c in raw_code for c in (".lower()", ".casefold()", "re.I", "re.IGNORECASE")):
                    traces.append(
                        InterProceduralTrace(
                            rule_id="SEC-LOGIC-008",
                            rule_name="Case-Sensitive Identifier Authorization Bypass",
                            severity="HIGH",
                            entry_file=file_path,
                            entry_function="check_auth",
                            sink_file=file_path,
                            sink_function="role_comparison",
                            call_stack=[{"file": file_path, "operation": "Exact string equality check on role identifier without normalization"}],
                            vulnerability_explanation="Authorization check compares role identifier without case-folding.",
                            suggested_patch_location=f"{file_path}:L1",
                        )
                    )
        return traces
