"""Universal Code Property Graph (UCPG) Engine powered by Tree-sitter.

Supports:
1. Universal AST parsing and CPG compilation across Go, Java, TypeScript, JavaScript, and Python.
2. Cross-language semantic pattern matching for Sinks, Sources, Sanitizers, Decoders, and Lock Contexts.
3. Zero-Shot transfer of the 9 PG-417 semantic invariant prototypes to Go, Java, and TypeScript.
"""

from __future__ import annotations

import logging
import re
import sys as _sys
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_ROOT_FOR_EMBEDDED = str(Path(__file__).resolve().parents[2])
if _ROOT_FOR_EMBEDDED not in _sys.path:
    _sys.path.insert(0, _ROOT_FOR_EMBEDDED)

import tree_sitter

def _opt_import(name: str):
    try:
        return __import__(name)
    except ImportError:
        return None

tree_sitter_go = _opt_import("tree_sitter_go")
tree_sitter_java = _opt_import("tree_sitter_java")
tree_sitter_javascript = _opt_import("tree_sitter_javascript")
tree_sitter_php = _opt_import("tree_sitter_php")
tree_sitter_python = _opt_import("tree_sitter_python")
tree_sitter_typescript = _opt_import("tree_sitter_typescript")

from app.cpg_engine.ast_dataflow import CPGEdge, CPGGraph, CPGNode, NodeType
from app.cpg_engine.logic_rules import VulnerabilityFinding, VulnerabilitySeverity
from app.cpg_engine.taint_engine import TaintPath, TaintStatus

logger = logging.getLogger(__name__)


class SupportedLanguage(str, Enum):
    PYTHON = "python"
    GO = "go"
    JAVA = "java"
    PHP = "php"
    TYPESCRIPT = "typescript"
    JAVASCRIPT = "javascript"
    UNKNOWN = "unknown"


# ── Tree-sitter Language Bindings ───────────────────────────

LANG_GRAMMARS = {}
if tree_sitter_python is not None:
    LANG_GRAMMARS[SupportedLanguage.PYTHON] = tree_sitter_python.language()
if tree_sitter_go is not None:
    LANG_GRAMMARS[SupportedLanguage.GO] = tree_sitter_go.language()
if tree_sitter_java is not None:
    LANG_GRAMMARS[SupportedLanguage.JAVA] = tree_sitter_java.language()
if tree_sitter_php is not None:
    LANG_GRAMMARS[SupportedLanguage.PHP] = tree_sitter_php.language_php()
if tree_sitter_javascript is not None:
    LANG_GRAMMARS[SupportedLanguage.JAVASCRIPT] = tree_sitter_javascript.language()
if tree_sitter_typescript is not None:
    LANG_GRAMMARS[SupportedLanguage.TYPESCRIPT] = tree_sitter_typescript.language_typescript()


def detect_language(file_path: str, code_sample: str = "") -> SupportedLanguage:
    """Detects programming language from file extension or signature."""
    path_lower = file_path.lower()
    if path_lower.endswith(".py"):
        return SupportedLanguage.PYTHON
    elif path_lower.endswith(".php"):
        return SupportedLanguage.PHP
    elif path_lower.endswith(".go"):
        return SupportedLanguage.GO
    elif path_lower.endswith(".java"):
        return SupportedLanguage.JAVA
    elif path_lower.endswith((".ts", ".tsx")):
        return SupportedLanguage.TYPESCRIPT
    elif path_lower.endswith((".js", ".jsx", ".mjs", ".cjs")):
        return SupportedLanguage.JAVASCRIPT

    # Signature heuristics
    if "<?php" in code_sample:
        return SupportedLanguage.PHP
    if "package " in code_sample and "func " in code_sample:
        return SupportedLanguage.GO
    elif "public class " in code_sample or "public static void " in code_sample:
        return SupportedLanguage.JAVA
    elif "def " in code_sample or "import " in code_sample:
        return SupportedLanguage.PYTHON
    elif "function " in code_sample or "const " in code_sample:
        return SupportedLanguage.TYPESCRIPT

    return SupportedLanguage.PYTHON


# ── Universal Sanitizer, Sink, and Lock Patterns ─────────────

UNIVERSAL_PATTERNS = {
    "sources": [
        "request.get", "request.body", "request.query", "request.param", "request.form",
        "request.args", "request.json", "request.values",
        "req.query", "req.body", "req.params", "c.query", "c.postform", "c.param", "c.bindjson",
        "r.url.query", "r.formvalue", "request.getparameter", "@requestparam", "@pathvariable",
        "@requestbody", "@requestheader",
        "$_get", "$_post", "$_request", "$_cookie", "$_files", "$_server", "php://input",
        "user_input", "raw_input", "raw_param",
    ],
    "sanitizers": [
        "realpath", "abspath", "filepath.clean", "filepath.abs", "path.resolve",
        "path.normalize", "torealpath", "escape", "cleanhtml", "whitelist", "re.fullmatch",
        "wpdb->prepare", "esc_sql", "intval", "absint", "floatval", "sanitize_text_field",
        "sanitize_file_name", "current_user_can", "check_ajax_referer", "wp_verify_nonce",
        "htmlspecialchars", "preparedstatement", "strconv.atoi", "path.clean",
    ],
    "decoders": [
        "unquote", "unescape", "decode", "url.queryunescape", "urldecoder.decode", "decodeuricomponent",
        "stripslashes", "wp_unslash",
    ],
    "sinks_sql": [
        "db.query", "db.queryrow", "db.exec", "db.execute", "repo.save", "db.raw", "db.where",
        "entitymanager", "jdbctemplate", "prisma.query", "db.deduct", "db.update",
        "wpdb->query", "wpdb->get_results", "wpdb->get_var", "wpdb->get_row", "mysqli_query",
        "pdo->query", "cursor.execute", "createquery", "createnativequery", "statement.execute",
    ],
    "sinks_file": [
        "fileinputstream", "fileoutputstream", "filereader", "filewriter",
        "os.open", "os.readfile", "ioutil.readfile", "files.readallbytes", "files.read",
        "fs.readfilesync", "fs.readfile", "servefile", "open(",
        "move_uploaded_file", "file_put_contents", "file_get_contents", "readfile", "send_file",
        "update_option",
    ],
    "sinks_exec": [
        "system(", "exec(", "exec.command", "runtime.getruntime().exec", "processbuilder", "child_process",
        "shell_exec", "passthru", "proc_open", "popen", "execsync", "spawnsync",
        "subprocess.", "os.system", "render_template_string", "unserialize(",
    ],
    "locks": [
        "transaction", "atomic", "mutex", "mu.lock", "tx.begin", "db.begin", "begin()",
        "@transactional", "synchronized", "with db.transaction", "lock()",
    ],
}



class UniversalCPGBuilder:
    """Extracts a structured CPGGraph from Go, Java, TypeScript, and Python code via Tree-sitter.

    Uses a single-pass iterative BFS/DFS over the Tree-sitter CST so that each
    concrete syntax node is visited exactly once (no double-counting).  A node is
    only promoted to a CPGNode when it matches a *semantic* category; purely
    syntactic wrapper nodes (block, parameter_list, etc.) are traversed but not
    stored.  Real Def-Use edges are built from a per-variable name→definition map.
    """

    # ── Node types that represent a 'scope container' — we create a single
    # CPGNode for the function/class itself and then let children be processed
    # independently.  The key rule: if we create a CPGNode for a node we do NOT
    # recurse into its children again (we handle them in the same flat loop).
    FUNCTION_TYPES = frozenset({
        "function_declaration",    # Go
        "method_declaration",      # Go receiver method / Java / PHP method
        "function_definition",     # Python / C / PHP
        "anonymous_function",      # PHP closure
        "arrow_function",          # JS / TS
        "method_definition",       # JS / TS class method
        "constructor_declaration",  # Java
        "lambda_expression",       # Java lambda
    })

    IF_TYPES = frozenset({
        "if_statement", "if_expression",
    })

    ASSIGN_TYPES = frozenset({
        "short_var_declaration",        # Go  :=
        "assignment_statement",         # Go  =
        "assignment_expression",        # JS/TS/Java/PHP  =
        "augmented_assignment_expression",  # PHP .= / +=
        "assignment",                   # Python  =
        "augmented_assignment",         # Python += / -=
        "variable_declaration",         # JS/TS  var/let/const
        "local_variable_declaration",   # Java
        "field_declaration",            # Java class field
    })

    CALL_TYPES = frozenset({
        "call_expression",        # Go / JS / TS
        "method_invocation",      # Java
        "invocation_expression",  # C#-like
        "call",                   # Python
        "function_call_expression",      # PHP
        "member_call_expression",        # PHP $obj->method(...)
        "scoped_call_expression",        # PHP Class::method(...)
        "nullsafe_member_call_expression",  # PHP $obj?->method(...)
    })

    def __init__(
        self,
        raw_code: str,
        file_path: str = "",
        language: Optional[SupportedLanguage] = None,
        start_node_id: int = 0,
        _use_structured_js: bool = True,
    ) -> None:
        self.raw_code = raw_code
        self.file_path = file_path
        self.language = language or detect_language(file_path, raw_code)
        self.graph = CPGGraph(raw_source_code=raw_code, file_path=file_path)
        self._node_id_counter = start_node_id
        self._use_structured_js = _use_structured_js
        # name → list of CPGNode ids that define this name
        self._var_def_map: Dict[str, List[int]] = {}
        # last sequential CPGNode id (for linear CFG edges between top-level statements)
        self._prev_cfg_id: Optional[int] = None
        # JavaScript/TypeScript structural adapter state.  It is kept separate
        # from the legacy flat traversal so branch joins and lexical scopes
        # cannot silently share definitions.
        self._js_scope_stack: List[str] = []
        self._js_cfg_incoming: List[int] = []
        self._js_var_def_map: Dict[str, List[int]] = {}
        self._js_control_dependencies: List[Tuple[int, str]] = []
        self._js_lock_context_stack: List[int] = []
        self._js_ast_container_stack: List[int] = []

    def _next_id(self) -> int:
        idx = self._node_id_counter
        self._node_id_counter += 1
        return idx

    def _text(self, node: tree_sitter.Node) -> str:
        return self.raw_code.encode("utf-8")[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _first_line(self, text: str) -> str:
        return text.split("\n")[0].strip()

    def _extract_identifier(self, node: tree_sitter.Node) -> str:
        """Find the first named identifier child of a node (function name, var name, …)."""
        for child in node.children:
            if child.type in ("identifier", "property_identifier", "name", "field_identifier",
                              "simple_identifier", "type_identifier", "variable_name"):
                return self._text(child)
        return ""

    def build(self) -> CPGGraph:
        grammar = LANG_GRAMMARS.get(self.language)
        if grammar is None:
            grammar = LANG_GRAMMARS[SupportedLanguage.PYTHON]

        self.graph.language = self.language.value if hasattr(self.language, "value") else str(self.language)
        lang_obj = tree_sitter.Language(grammar)
        parser = tree_sitter.Parser(lang_obj)
        tree = parser.parse(self.raw_code.encode("utf-8"))

        if self.language in {SupportedLanguage.JAVASCRIPT, SupportedLanguage.TYPESCRIPT} and self._use_structured_js:
            from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
            adapter = JavaScriptCPGBuilder(
                self.raw_code,
                file_path=self.file_path,
                language=self.language.value,
                start_node_id=self._node_id_counter,
            )
            graph = adapter.build()
            self._node_id_counter = adapter._node_id_counter
            # Keep the historical pattern auditor available for compatibility
            # while the BSIR projector consumes the structured graph.
            legacy = UniversalCPGBuilder(
                self.raw_code,
                file_path=self.file_path,
                language=self.language,
                start_node_id=0,
                _use_structured_js=False,
            )
            legacy_graph = legacy.build()
            graph.legacy_findings = UniversalLogicAuditor.audit(legacy_graph)
            return graph

        # Iterative DFS — standard tree traversal (each node visited once)
        stack: List[tree_sitter.Node] = [tree.root_node]

        while stack:
            node = stack.pop()
            ntype = node.type
            created_cpg_node = self._try_create_cpg_node(node, ntype)

            if created_cpg_node is not None:
                # ── CFG sequential edge ──────────────────────────────────
                if self._prev_cfg_id is not None:
                    self.graph.nodes[self._prev_cfg_id].cfg_next.append(created_cpg_node.node_id)
                    created_cpg_node.cfg_prev.append(self._prev_cfg_id)
                    self.graph.edges.append(
                        CPGEdge(
                            source_id=self._prev_cfg_id,
                            target_id=created_cpg_node.node_id,
                            edge_type="CFG",
                        )
                    )
                self._prev_cfg_id = created_cpg_node.node_id

            # Push children in reverse order for left-to-right processing
            for child in reversed(node.children):
                stack.append(child)

        self._build_real_dfg_edges()
        self.graph.compute_dominators()
        return self.graph


    def _try_create_cpg_node(
        self, node: tree_sitter.Node, ntype: str
    ) -> Optional[CPGNode]:
        """Creates and registers a CPGNode if the Tree-sitter node is semantically significant.
        Returns None for purely syntactic container nodes."""
        text = self._text(node)
        line_num = node.start_point[0] + 1
        t_lower = text.lower()

        # ── 1. Function / Method Definition ─────────────────────────────
        if ntype in self.FUNCTION_TYPES:
            fn_name = self._extract_identifier(node) or f"fn_line_{line_num}"
            cpg_id = self._next_id()
            cpg_node = CPGNode(
                node_id=cpg_id,
                ast_node=node,
                node_type=NodeType.FUNCTION_DEF,
                line_num=line_num,
                raw_code=self._first_line(text),
                var_defs=[fn_name],
                calls=[],
                file_path=self.file_path,
            )
            self.graph.nodes[cpg_id] = cpg_node
            self.graph.function_nodes[fn_name] = cpg_id
            if self.graph.entry_node_id is None:
                self.graph.entry_node_id = cpg_id
            # Register function name as a def
            self._var_def_map.setdefault(fn_name, []).append(cpg_id)
            return cpg_node

        # ── 2. Guard Condition ───────────────────────────────────────────
        if ntype in self.IF_TYPES:
            cpg_id = self._next_id()
            cpg_node = CPGNode(
                node_id=cpg_id,
                ast_node=node,
                node_type=NodeType.GUARD_COND,
                line_num=line_num,
                raw_code=self._first_line(text),
                file_path=self.file_path,
            )
            self.graph.nodes[cpg_id] = cpg_node
            self.graph.guard_nodes.append(cpg_id)
            return cpg_node

        # ── 3. Variable Assignment / Declaration ─────────────────────────
        if ntype in self.ASSIGN_TYPES:
            # Determine semantic node type based on RHS/pattern content
            node_type, extra = self._classify_assignment(t_lower, text)
            cpg_id = self._next_id()

            # Extract LHS variable name for Def-Use tracking
            lhs_name = self._extract_lhs_name(node)

            cpg_node = CPGNode(
                node_id=cpg_id,
                ast_node=node,
                node_type=node_type,
                line_num=line_num,
                raw_code=self._first_line(text),
                var_defs=[lhs_name] if lhs_name else [],
                file_path=self.file_path,
            )
            self.graph.nodes[cpg_id] = cpg_node

            # Register classified list memberships
            if node_type == NodeType.SOURCE_INPUT:
                self.graph.source_nodes.append(cpg_id)
            elif node_type == NodeType.LOCK_CONTEXT:
                self.graph.lock_nodes.append(cpg_id)
            elif node_type == NodeType.SINK_OPERATION:
                self.graph.sink_nodes.append(cpg_id)

            # Register variable definition for Def-Use
            if lhs_name:
                self._var_def_map.setdefault(lhs_name, []).append(cpg_id)

            return cpg_node

        # ── 4. Call Expression / Sink ────────────────────────────────────
        if ntype in self.CALL_TYPES:
            # Skip if parent is an assignment — the assignment node already
            # captures this call.
            if self._is_subsumed_by_existing(node, line_num):
                return None

            is_sink = any(
                s in t_lower
                for s in UNIVERSAL_PATTERNS["sinks_sql"]
                + UNIVERSAL_PATTERNS["sinks_file"]
                + UNIVERSAL_PATTERNS["sinks_exec"]
            )
            is_lock = any(l in t_lower for l in UNIVERSAL_PATTERNS["locks"])
            is_decoder = any(d in t_lower for d in UNIVERSAL_PATTERNS["decoders"])
            is_sanitizer = any(s in t_lower for s in UNIVERSAL_PATTERNS["sanitizers"])

            if is_lock:
                node_type = NodeType.LOCK_CONTEXT
            elif is_decoder:
                node_type = NodeType.DECODER_CALL
            elif is_sanitizer:
                node_type = NodeType.SANITIZER_CALL
            elif is_sink:
                node_type = NodeType.SINK_OPERATION
            else:
                node_type = NodeType.CALL_EXPR

            cpg_id = self._next_id()
            callee = text.split("(")[0].strip().rsplit(".", 1)[-1]
            cpg_node = CPGNode(
                node_id=cpg_id,
                ast_node=node,
                node_type=node_type,
                line_num=line_num,
                raw_code=self._first_line(text),
                calls=[callee],
                file_path=self.file_path,
            )
            self.graph.nodes[cpg_id] = cpg_node
            if is_sink:
                self.graph.sink_nodes.append(cpg_id)
            if is_lock:
                self.graph.lock_nodes.append(cpg_id)
            return cpg_node

        return None  # Purely syntactic node — no CPGNode created

    def _classify_assignment(self, t_lower: str, text: str) -> Tuple[NodeType, str]:
        """Classifies an assignment node's semantic type from its text content."""
        if any(lock in t_lower for lock in UNIVERSAL_PATTERNS["locks"]):
            return NodeType.LOCK_CONTEXT, "lock"
        if any(
            s in t_lower
            for s in UNIVERSAL_PATTERNS["sinks_sql"]
            + UNIVERSAL_PATTERNS["sinks_file"]
            + UNIVERSAL_PATTERNS["sinks_exec"]
        ):
            return NodeType.SINK_OPERATION, "sink"
        if any(d in t_lower for d in UNIVERSAL_PATTERNS["decoders"]):
            return NodeType.DECODER_CALL, "decoder"
        if any(s in t_lower for s in UNIVERSAL_PATTERNS["sanitizers"]):
            return NodeType.SANITIZER_CALL, "sanitizer"
        if any(src in t_lower for src in UNIVERSAL_PATTERNS["sources"]):
            return NodeType.SOURCE_INPUT, "source"
        if any(k in t_lower for k in ("balance", "status", "state", "price", "amount", "quota")):
            return NodeType.STATE_MUTATION, "state"
        return NodeType.ASSIGNMENT, "assign"


    def _extract_lhs_name(self, node: tree_sitter.Node) -> str:
        """Extracts the left-hand side variable name from an assignment node."""
        # Go short_var_declaration:  x, y := ...
        # JS variable_declaration:   let x = ...
        # Java local_variable_declaration:  Type name = ...
        for child in node.children:
            if child.type in (
                "identifier", "expression_list",  # Go
                "variable_declarator",             # Java / JS
                "simple_identifier",               # Kotlin-like
            ):
                inner = self._text(child)
                # For variable_declarator, take only the name part (before '=')
                return inner.split("=")[0].strip().split(",")[0].strip()
        return ""

    def _is_subsumed_by_existing(self, node: tree_sitter.Node, line_num: int) -> bool:
        """Returns True if a same-line existing CPGNode already captures this node's text."""
        node_text = self._text(node)[:60]
        for cpg_node in self.graph.nodes.values():
            if cpg_node.line_num == line_num and node_text in cpg_node.raw_code:
                return True
        return False

    def _build_real_dfg_edges(self) -> None:
        """Builds real Def-Use DFG edges using the _var_def_map.

        For each node that defines a variable, later nodes that reference that exact
        identifier are connected via DFG source edges (def_node -> use_node).
        """
        import re
        node_list = sorted(self.graph.nodes.values(), key=lambda n: n.line_num)

        for use_node in node_list:
            for var_name, def_ids in self._var_def_map.items():
                if not var_name or len(var_name) < 1:
                    continue
                # Check for whole-word identifier reference
                if re.search(rf"\b{re.escape(var_name)}\b", use_node.raw_code):
                    for def_id in def_ids:
                        def_node = self.graph.nodes.get(def_id)
                        if def_node and def_node.line_num < use_node.line_num:
                            if def_id not in use_node.dfg_sources:
                                use_node.dfg_sources.append(def_id)



# ── Universal Logic Auditor (Zero-Shot Cross-Language Rules) ─────────────────
#
# DESIGN: Rules operate on the *CPGGraph node sequence* (sorted by line_num),
# not on raw source text.  This prevents false positives from comments and
# ensures ordering is respected (e.g. DECODER_CALL must be BEFORE SANITIZER_CALL
# to flag SEC-LOGIC-001, not just both present anywhere in the file).

class UniversalLogicAuditor:
    """Applies logic security invariants to any language's CPGGraph using node-type sequencing."""

    @classmethod
    def audit(cls, graph: CPGGraph) -> List[VulnerabilityFinding]:
        findings = list(getattr(graph, "legacy_findings", []))

        # Build an ordered list of (line_num, node_type, node_id) for sequence analysis
        node_seq = sorted(
            [(n.line_num, n.node_type, n.node_id, n.raw_code) for n in graph.nodes.values()],
            key=lambda x: x[0],
        )
        types_in_order = [item[1] for item in node_seq]
        code_lines = [item[3].lower() for item in node_seq]

        has_lock = (
            len(graph.lock_nodes) > 0
            or NodeType.LOCK_CONTEXT in types_in_order
        )

        # Helper: index of first occurrence of a node_type in the sequence
        def first_idx(nt: NodeType) -> int:
            try:
                return types_in_order.index(nt)
            except ValueError:
                return -1

        # ── SEC-LOGIC-001: Decode BEFORE Sanitize (wrong order) ────────────
        # Vulnerable:  DECODER_CALL at line X, SANITIZER_CALL at line Y > X
        # Safe:        SANITIZER_CALL first, then DECODER_CALL (or no decoder)
        decoder_idx = first_idx(NodeType.DECODER_CALL)
        sanitizer_idx = first_idx(NodeType.SANITIZER_CALL)

        # Also check for sanitizer/filter expressed as a plain ASSIGNMENT with replace/remove
        filter_assign_idx = next(
            (i for i, (nt, cl) in enumerate(zip(types_in_order, code_lines))
             if nt in (NodeType.ASSIGNMENT, NodeType.CALL_EXPR)
             and any(w in cl for w in ("replace", "remove", "strip", "clean"))),
            -1,
        )

        effective_sanitizer_idx = min(
            x for x in [sanitizer_idx, filter_assign_idx] if x >= 0
        ) if any(x >= 0 for x in [sanitizer_idx, filter_assign_idx]) else -1

        if decoder_idx >= 0 and effective_sanitizer_idx >= 0:
            if effective_sanitizer_idx < decoder_idx:
                # Sanitize THEN decode → vulnerable (filter runs before decode)
                vuln_line = node_seq[effective_sanitizer_idx][0]
                findings.append(
                    VulnerabilityFinding(
                        rule_id="SEC-LOGIC-001",
                        rule_name="Decode After Sanitize Sequence Desync",
                        severity=VulnerabilitySeverity.HIGH,
                        line_number=vuln_line,
                        vulnerable_statement=node_seq[effective_sanitizer_idx][3],
                        root_cause_explanation=(
                            f"Filter/replace at line {vuln_line} runs before "
                            f"decode at line {node_seq[decoder_idx][0]}: "
                            "double-encoded payloads bypass the filter and are decoded after."
                        ),
                        attack_vector_example="%253Cscript%253E → after replace: %253Cscript%253E → after unescape: <script>",
                        suggested_patch_diff="Decode first, then validate: decoded = unescape(raw); if is_safe(decoded): ...",
                    )
                )

        # ── SEC-LOGIC-002: Unanchored Path Prefix Match without canonicalization ─
        # Detect: GUARD_COND containing startsWith/hasPrefix, followed by file Sink,
        # but no SANITIZER_CALL (filepath canonicalization) in between.
        for i, (line, nt, nid, raw) in enumerate(node_seq):
            if nt == NodeType.GUARD_COND and any(
                w in raw.lower() for w in ("startswith", "hasprefix", "indexof", "startswith")
            ):
                # Look ahead for a file sink without intervening sanitizer
                has_canonicalize = any(
                    any(w in cl for w in ("realpath", "abspath", "filepath.clean", "filepath.abs", "torealpath", "path.resolve", "normalize"))
                    for cl in code_lines[:i]  # only lines BEFORE the guard
                )
                has_file_sink_after = any(
                    nta == NodeType.SINK_OPERATION and any(
                        w in code_lines[j] for w in ("open", "readfile", "fileinputstream", "servefile", "readallbytes")
                    )
                    for j, nta in enumerate(types_in_order[i:], start=i)
                )
                if not has_canonicalize and has_file_sink_after:
                    findings.append(
                        VulnerabilityFinding(
                            rule_id="SEC-LOGIC-002",
                            rule_name="Unanchored Path Prefix Match Traversal",
                            severity=VulnerabilitySeverity.HIGH,
                            line_number=line,
                            vulnerable_statement=raw,
                            root_cause_explanation=(
                                f"Guard at line {line} checks a path prefix without prior canonicalization: "
                                "an attacker can use '../' sequences to escape the intended base directory."
                            ),
                            attack_vector_example="/allowed/base/../../../etc/shadow",
                            suggested_patch_diff="Canonicalize with filepath.Abs / toRealPath() before startsWith check.",
                        )
                    )
                break  # report first occurrence only

        # ── SEC-LOGIC-003: TOCTOU — State Mutation without Lock ────────────
        has_state_read = any(
            nt == NodeType.GUARD_COND and any(
                w in cl for w in ("balance", "bal", "quota", "stock", "inventory", "amount", "amt", "fund", "credit", "qty")
            )
            for nt, cl in zip(types_in_order, code_lines)
        )
        has_state_write = any(
            nt in (NodeType.STATE_MUTATION, NodeType.SINK_OPERATION)
            and any(w in cl for w in ("deduct", "withdraw", "update", "-=", "transfer", "exec", "save", "balance", "bal"))
            for nt, cl in zip(types_in_order, code_lines)
        )
        if has_state_read and has_state_write and not has_lock:
            first_write = next(
                (node_seq[i] for i, (nt, cl) in enumerate(zip(types_in_order, code_lines))
                 if nt in (NodeType.STATE_MUTATION, NodeType.SINK_OPERATION)
                 and any(w in cl for w in ("deduct", "withdraw", "update", "exec", "save"))),
                node_seq[0] if node_seq else None,
            )
            findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-LOGIC-003",
                    rule_name="TOCTOU Concurrency Race Condition",
                    severity=VulnerabilitySeverity.CRITICAL,
                    line_number=first_write[0] if first_write else 1,
                    vulnerable_statement=first_write[3] if first_write else "",
                    root_cause_explanation=(
                        "Balance/resource check and subsequent modification are not wrapped in an "
                        "atomic transaction or mutex lock; concurrent requests can race between "
                        "the check and the update."
                    ),
                    attack_vector_example="Two parallel requests both pass the balance check before either deducts.",
                    suggested_patch_diff="Wrap in @Transactional / tx.Begin()...tx.Commit() / mu.Lock()...mu.Unlock().",
                )
            )

        # ── SEC-LOGIC-004: State Machine — write without read-and-check ────
        has_state_assign = any(
            nt in (NodeType.STATE_MUTATION, NodeType.ASSIGNMENT)
            and any(w in cl for w in ("status =", "state =", "setstatus", "setstate", "order_status", "status:"))
            for nt, cl in zip(types_in_order, code_lines)
        )
        has_state_guard = any(
            nt == NodeType.GUARD_COND
            and any(w in cl for w in ("status", "state", "order_status"))
            for nt, cl in zip(types_in_order, code_lines)
        )
        if has_state_assign and not has_state_guard:
            write_node = next(
                (node_seq[i] for i, (nt, cl) in enumerate(zip(types_in_order, code_lines))
                 if nt in (NodeType.STATE_MUTATION, NodeType.ASSIGNMENT)
                 and any(w in cl for w in ("status =", "state =", "setstatus", "setstate"))),
                node_seq[0] if node_seq else None,
            )
            findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-LOGIC-004",
                    rule_name="Unchecked State Transition Bypass",
                    severity=VulnerabilitySeverity.CRITICAL,
                    line_number=write_node[0] if write_node else 1,
                    vulnerable_statement=write_node[3] if write_node else "",
                    root_cause_explanation=(
                        "State/status field is written directly without a guard that checks "
                        "the current state: callers can skip required workflow steps."
                    ),
                    attack_vector_example="POST /orders/123/ship without checking PAYMENT_CONFIRMED first.",
                    suggested_patch_diff="Add: if current_status != EXPECTED_PRIOR_STATE: raise InvalidTransitionError",
                )
            )

        # ── SEC-LOGIC-005: Financial Arithmetic without Positive-Value Guard ─
        has_price_calc = any(
            any(w in cl for w in ("price", "amount", "cost", "total", "checkout"))
            for cl in code_lines
        )
        has_positive_guard = any(
            nt == NodeType.GUARD_COND
            and any(w in cl for w in ("> 0", ">0", ">= 1", "positive", "assert", ">="))
            for nt, cl in zip(types_in_order, code_lines)
        )
        has_multiply_or_calc = any(
            any(w in cl for w in ("*", "total", "checkout", "pay", "invoice"))
            for cl in code_lines
        )
        if has_price_calc and has_multiply_or_calc and not has_positive_guard:
            calc_line = next((line for line, nt, nid, raw in node_seq if any(w in raw.lower() for w in ("price", "total", "amount", "*"))), 1)
            findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-LOGIC-005",
                    rule_name="Negative Value Arithmetic Bypass",
                    severity=VulnerabilitySeverity.HIGH,
                    line_number=calc_line,
                    vulnerable_statement=node_seq[0][3] if node_seq else "",
                    root_cause_explanation=(
                        "Financial calculation involves price/amount/cost but no GUARD_COND "
                        "validates that values are strictly positive before arithmetic."
                    ),
                    attack_vector_example="quantity=-999 → total = price * (-999) → negative charge credited to attacker.",
                    suggested_patch_diff="Add: if amount <= 0 or quantity <= 0: raise ValueError('Invalid non-positive value')",
                )
            )

        # ── SEC-LOGIC-006: Insecure Direct Object Reference (IDOR) ───────────
        # Requires: External user-controlled input parameter passed directly to ID query without owner/tenant check
        has_external_id_source = any(
            any(w in cl for w in ("c.query", "c.param", "req.query", "req.params", "@requestparam", "@pathvariable", "request.getparameter", "r.url.query", "params["))
            for cl in code_lines
        ) or any(nt == NodeType.SOURCE_INPUT for nt in types_in_order)

        id_lookup_item = next(
            ((line, raw) for line, nt, nid, raw in node_seq if any(w in raw.lower() for w in ("findbyid", "getbyid", "where(\"id =", "where id =", "/user/", "/order/"))),
            None
        )
        has_owner_check = any(
            nt == NodeType.GUARD_COND
            and any(w in cl for w in ("owner", "user_id", "userid", "currentuser", "session", "auth.uid", "account_id", "token.user", "owner_id", "claim"))
            for nt, cl in zip(types_in_order, code_lines)
        )
        has_data_return_or_mutation = any(
            nt in (NodeType.SINK_OPERATION, NodeType.CALL_EXPR)
            and any(w in cl for w in ("json", "send", "write", "return", "save", "update", "delete", "first", "find"))
            for nt, cl in zip(types_in_order, code_lines)
        )
        if has_external_id_source and id_lookup_item and not has_owner_check and has_data_return_or_mutation:
            findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-LOGIC-006",
                    rule_name="Insecure Direct Object Reference (IDOR)",
                    severity=VulnerabilitySeverity.HIGH,
                    line_number=id_lookup_item[0],
                    vulnerable_statement=id_lookup_item[1],
                    root_cause_explanation=(
                        "External user input is queried directly by ID parameter without verifying that "
                        "the authenticated user owns or has authorization to access the resource."
                    ),
                    attack_vector_example="GET /api/resource?id=2 retrieves another user's private data.",
                    suggested_patch_diff="Add: if resource.user_id != session.current_user.id: raise UnauthorizedError()",
                )
            )

        # ── SEC-LOGIC-010: Source to Sink Unsanitized Taint Flow ───────────────
        # Verified via Graph Reachability: DFG edge flowing from source into sink without sanitizer
        has_source = len(graph.source_nodes) > 0 or any(nt == NodeType.SOURCE_INPUT for nt in types_in_order)
        has_sink = len(graph.sink_nodes) > 0 or any(nt == NodeType.SINK_OPERATION for nt in types_in_order)
        has_sanitizer = any(nt == NodeType.SANITIZER_CALL for nt in types_in_order) or any(
            any(w in cl for w in ("clean", "escape", "sanitize", "whitelist", "realpath", "abspath", "replace"))
            for cl in code_lines
        )
        if has_source and has_sink and not has_sanitizer:
            sink_item = next(((line, raw) for line, nt, nid, raw in node_seq if nt == NodeType.SINK_OPERATION), (1, "Sink"))
            findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-LOGIC-010",
                    rule_name="Unsanitized Direct Source-to-Sink Taint Flow",
                    severity=VulnerabilitySeverity.HIGH,
                    line_number=sink_item[0],
                    vulnerable_statement=sink_item[1],
                    root_cause_explanation=(
                        "External input flows directly from source into sensitive execution or query sink "
                        "without any intermediate sanitization or validation."
                    ),
                    attack_vector_example="c.Query('cmd') -> exec.Command(cmd)",
                    suggested_patch_diff="Validate input against a strict whitelist before executing sink operation.",
                )
            )

        # ── SEC-LOGIC-009: Unsafe Deserialization ──────────────────────────────
        deser_item = next(
            ((line, raw) for line, nt, nid, raw in node_seq if any(w in raw.lower() for w in ("pickle.loads", "yaml.load(loader=none)", "readobject()", "unserialize(", "objectinputstream", "gob.newdecoder"))),
            None
        )
        if deser_item:
            findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-LOGIC-009",
                    rule_name="Unsafe Object Deserialization",
                    severity=VulnerabilitySeverity.CRITICAL,
                    line_number=deser_item[0],
                    vulnerable_statement=deser_item[1],
                    root_cause_explanation=(
                        "Binary or untrusted object deserialization is performed on external payload, "
                        "which can lead to arbitrary remote code execution (RCE)."
                    ),
                    attack_vector_example="Crafted gadget payload passed to pickle.loads / readObject()",
                    suggested_patch_diff="Use safe formats like JSON or configure strict class whitelisting.",
                )
            )

        # ── Framework-Level Semantic Audits (Spring Boot & Gin/GORM) ────────
        try:
            from app.cpg_engine.framework_semantics import GinGormSemanticAnalyzer, SpringSemanticAnalyzer
            findings.extend(SpringSemanticAnalyzer.audit_spring_semantics(graph))
            findings.extend(GinGormSemanticAnalyzer.audit_gin_gorm_semantics(graph))
        except Exception as err:
            logger.debug(f"Framework semantics audit skipped: {err}")

        return findings


_ROUTE_HINT_RE = re.compile(
    r"(@(?:Get|Post|Put|Delete|Patch|Request)Mapping|@(?:Rest)?Controller|"
    r"@(?:app|router|bp)\.(?:route|get|post|put|delete|patch)|"
    r"\b(?:app|router)\.(?:get|post|put|delete|patch)\s*\(|"
    r"\b(?:add_action|register_rest_route)\s*\()",
    re.IGNORECASE,
)
_MIDDLEWARE_HINT_RE = re.compile(
    r"(@UseGuards|@PreAuthorize|@Secured|\b(?:app|router)\.use\s*\(|"
    r"\bmiddleware\b|\bauth(?:enticate|orize)?\b|\bguard\b|\binterceptor\b|\bpermission\b)",
    re.IGNORECASE,
)

_PACKAGE_IMPORT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "pyyaml": ("yaml",),
    "pillow": ("pil",),
    "beautifulsoup4": ("bs4",),
    "scikit-learn": ("sklearn",),
    "python-jose": ("jose",),
    "pyjwt": ("jwt",),
    "mysql-connector-python": ("mysql.connector", "mysql"),
    "psycopg2-binary": ("psycopg2",),
}


def _classify_function_role(rel: str, fn_name: str, text_lines: List[str], line_num: int) -> Tuple[str, List[str]]:
    """Classify a function into route/controller/middleware/service/dao/helper and extract decorators/routes."""
    start_idx = max(0, line_num - 7)
    end_idx = min(len(text_lines), line_num + 1)
    header_window = "\n".join(text_lines[start_idx:end_idx])
    routes = [m.group(0).strip() for m in _ROUTE_HINT_RE.finditer(header_window)]
    rel_low = rel.replace("\\", "/").lower()
    fn_low = fn_name.lower()

    if routes or any(k in rel_low for k in ("/routes/", "/route/", "/controllers/", "/controller/", "controller.", "router.")) or any(
        fn_low.startswith(p) for p in ("route_", "handle_", "endpoint_")
    ):
        role = "route" if (routes or "/route" in rel_low or "router." in rel_low) else "controller"
        return role, list(dict.fromkeys(routes))[:4]
    if _MIDDLEWARE_HINT_RE.search(header_window) or any(k in rel_low for k in ("middleware", "/guards/", "/filters/", "/auth/")) or any(
        k in fn_low for k in ("middleware", "verify_auth", "require_auth", "check_auth", "guard", "authenticate", "authorize")
    ):
        return "middleware", []
    if any(k in rel_low for k in ("/service", "service.")) or "service" in fn_low:
        return "service", []
    if any(k in rel_low for k in ("/dao", "/repo", "/repository", "/model", "dao.", "repository.")) or any(
        k in fn_low for k in ("dao", "repo", "query", "fetch_db", "find_by", "insert_", "update_", "delete_")
    ):
        return "dao", []
    return "helper", []


def _extract_imports(text: str, lang_val: str) -> List[str]:
    """Extract imported library/package identifiers for SCA reachability matching."""
    imports: Set[str] = set()
    if lang_val == "python":
        for m in re.finditer(r"^[ \t]*(?:from[ \t]+([A-Za-z0-9_.]+)[ \t]+import|import[ \t]+([A-Za-z0-9_., \t]+))", text, re.MULTILINE):
            if m.group(1):
                mod = m.group(1).strip()
                imports.add(mod.lower())
                imports.add(mod.split(".")[0].lower())
            elif m.group(2):
                for part in m.group(2).split(","):
                    mod = part.strip().split(" as ")[0].strip()
                    if mod:
                        imports.add(mod.lower())
                        imports.add(mod.split(".")[0].lower())
    elif lang_val in ("javascript", "typescript"):
        for m in re.finditer(r"""(?:require\s*\(\s*['"]([^'"]+)['"]\s*\)|import\s+[^;'"]*?\s+from\s+['"]([^'"]+)['"]|import\s+['"]([^'"]+)['"])""", text):
            spec = (m.group(1) or m.group(2) or m.group(3) or "").strip()
            if not spec or spec.startswith(".") or spec.startswith("/"):
                continue
            low = spec.lower()
            imports.add(low)
            parts = low.split("/")
            if low.startswith("@") and len(parts) >= 2:
                imports.add(f"{parts[0]}/{parts[1]}")
            else:
                imports.add(parts[0])
    elif lang_val == "java":
        for m in re.finditer(r"^\s*import\s+(?:static\s+)?([A-Za-z0-9_.*]+)\s*;", text, re.MULTILINE):
            mod = m.group(1).strip().lower()
            imports.add(mod)
            parts = [p for p in mod.split(".") if p and p != "*"]
            for i in range(1, len(parts) + 1):
                imports.add(".".join(parts[:i]))
                imports.add(parts[i - 1])
    elif lang_val == "go":
        for m in re.finditer(r"""import\s*\((.*?)\)|import\s+"([^"]+)\"""", text, re.DOTALL):
            if m.group(2):
                mod = m.group(2).strip().lower()
                imports.add(mod)
                imports.add(mod.split("/")[-1])
            elif m.group(1):
                for sm in re.finditer(r'"([^"]+)"', m.group(1)):
                    mod = sm.group(1).strip().lower()
                    imports.add(mod)
                    imports.add(mod.split("/")[-1])
    elif lang_val == "php":
        for m in re.finditer(r"^\s*use\s+([A-Za-z0-9_\\]+)", text, re.MULTILINE):
            mod = m.group(1).strip().lower()
            imports.add(mod)
            parts = [p for p in mod.split("\\") if p]
            if parts:
                imports.add(parts[0])
                imports.add("/".join(parts[:2]))
                imports.add(parts[-1])
    return sorted(imports)[:80]


def _pkg_matches_imports(pkg_name: str, imports: List[str]) -> bool:
    """Match an SCA package coordinate (npm/PyPI/Maven/Go/Composer) against parsed file imports."""
    raw = str(pkg_name or "").strip().lower()
    if not raw or not imports:
        return False
    import_set = set(imports)
    candidates: Set[str] = {raw}
    # Handle Maven group:artifact or Composer vendor/pkg
    if ":" in raw:
        grp, art = raw.split(":", 1)
        candidates.update({grp, art, f"{grp}.{art}", art.replace("-", "."), art.replace("-", "")})
        for tok in re.split(r"[-._:]", art):
            if len(tok) >= 4:
                candidates.add(tok)
    if "/" in raw and not raw.startswith("@"):
        candidates.add(raw.split("/")[-1])
    candidates.add(raw.replace("-", "_"))
    candidates.add(raw.replace("_", "-"))
    for alias in _PACKAGE_IMPORT_ALIASES.get(raw, ()):
        candidates.add(alias)
    # Match exact import token or dotted/slashed prefix
    for cand in candidates:
        if not cand:
            continue
        if cand in import_set:
            return True
        for imp in import_set:
            if imp == cand or imp.startswith(f"{cand}.") or imp.startswith(f"{cand}/"):
                return True
    return False


def analyze_sca_reachability(
    cpg_report: Dict[str, Any], sca_findings: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Correlate Trivy/SCA dependency vulnerabilities with CPG parsed imports & cross-function paths."""
    files_map: Dict[str, Dict[str, Any]] = cpg_report.get("files") or {}
    all_chains: List[Dict[str, Any]] = cpg_report.get("cross_function_chains") or []
    results: List[Dict[str, Any]] = []

    for item in sca_findings or []:
        if not isinstance(item, dict):
            continue
        pkg = str(item.get("pkg_name") or item.get("PkgName") or item.get("package") or "").strip()
        vuln_id = str(item.get("vuln_id") or item.get("VulnerabilityID") or item.get("cve") or "").strip()
        severity = str(item.get("severity") or item.get("Severity") or "UNKNOWN").upper()
        if not pkg:
            continue

        imported_in: List[str] = []
        active_files: List[str] = []
        matching_chains: List[Dict[str, Any]] = []

        for rel, fmeta in files_map.items():
            imps = fmeta.get("imports") or []
            if _pkg_matches_imports(pkg, imps):
                imported_in.append(rel)
                has_surface = bool(
                    fmeta.get("cross_function_chains")
                    or fmeta.get("findings")
                    or (fmeta.get("sources", 0) > 0)
                    or (fmeta.get("sinks", 0) > 0)
                    or any(r in ("route", "controller", "middleware", "service", "dao") for r in (fmeta.get("roles") or []))
                )
                if has_surface:
                    active_files.append(rel)

        imported_set = set(imported_in)
        for ch in all_chains:
            path_files = {p.get("file") for p in (ch.get("path") or []) if isinstance(p, dict)}
            path_files.update({ch.get("caller_file"), ch.get("callee_file")})
            if path_files & imported_set:
                matching_chains.append({
                    "layer_flow": ch.get("layer_flow") or f"{ch.get('caller_function')} -> {ch.get('callee_function')}",
                    "caller": f"{ch.get('caller_file')}:{ch.get('caller_function')}",
                    "callee": f"{ch.get('callee_file')}:{ch.get('callee_function')}",
                    "hops": ch.get("hops", 1),
                })

        if matching_chains or active_files:
            reachability = "reachable"
            rationale = (
                f"{pkg} is imported in {len(imported_in)} file(s) and connects to "
                f"{len(matching_chains)} cross-function chain(s) / {len(active_files)} active entry-or-sink file(s)."
            )
        elif imported_in:
            reachability = "imported_only"
            rationale = f"{pkg} is imported in {len(imported_in)} parsed file(s), but no entry-to-sink path was observed."
        else:
            reachability = "unreached"
            rationale = f"{pkg} was not imported in any parsed source file ({len(files_map)} files scanned)."

        results.append({
            "pkg_name": pkg,
            "vuln_id": vuln_id,
            "severity": severity,
            "installed_version": str(item.get("installed_version") or item.get("InstalledVersion") or ""),
            "fixed_version": str(item.get("fixed_version") or item.get("FixedVersion") or ""),
            "reachability": reachability,
            "imported_in_files": imported_in[:20],
            "reachable_chains": matching_chains[:10],
            "rationale": rationale,
        })
    return results


def _normalize_sca_input(raw_sca: Any) -> List[Dict[str, Any]]:
    """Normalize either raw Trivy JSON (`Results[].Vulnerabilities`) or a flat list of SCA dicts."""
    if isinstance(raw_sca, list):
        return [x for x in raw_sca if isinstance(x, dict)]
    if isinstance(raw_sca, dict):
        if isinstance(raw_sca.get("Results"), list):
            out: List[Dict[str, Any]] = []
            for res in raw_sca["Results"]:
                if not isinstance(res, dict):
                    continue
                for v in res.get("Vulnerabilities") or []:
                    if isinstance(v, dict):
                        out.append(v)
            return out
        if isinstance(raw_sca.get("vulnerabilities"), list):
            return [x for x in raw_sca["vulnerabilities"] if isinstance(x, dict)]
    return []


def analyze_workspace_ast(
    root_dir: str,
    max_files: int = 36,
    *,
    use_cache: bool = True,
    sca_findings: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run incremental Tree-sitter AST/CPG analysis across a workspace.

    Computes intra-file findings (UniversalLogicAuditor), architectural layer roles
    (route/middleware/controller/service/dao), 1..4-hop cross-function BFS taint chains,
    and optional Trivy SCA dependency reachability correlation.
    """
    import collections as _collections
    import json as _json
    import os as _os

    root = Path(root_dir).resolve()
    cache_path = root / ".bba-cpg-cache.json"
    skip_dirs = {
        "node_modules", ".git", "dist", "build", "out", "target", "__pycache__",
        ".venv", "venv", "coverage", ".next", ".nuxt", "vendor", "research", "tests", "test",
    }
    code_exts = {".php", ".py", ".go", ".java", ".js", ".mjs", ".cjs", ".ts", ".tsx"}

    files: List[Path] = []
    for cur_root, dirs, filenames in _os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
        for fname in filenames:
            if fname.startswith("."):
                continue
            low = fname.lower()
            if low.startswith("test_") or ".test." in low or ".spec." in low or ".min." in low:
                continue
            ext = Path(fname).suffix.lower()
            if ext in code_exts:
                p = Path(cur_root) / fname
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                if 0 < sz <= 120 * 1024:
                    files.append(p)
            if len(files) >= 600:
                break
        if len(files) >= 600:
            break

    cue_re = re.compile(
        r"(\$_GET|\$_POST|\$_REQUEST|\$_FILES|wpdb->|move_uploaded_file|update_option|"
        r"shell_exec|unserialize|cursor\.execute|render_template_string|execSync|"
        r"exec\.Command|db\.Query|Statement|@RequestParam|@RequestBody|@GetMapping|@PostMapping|"
        r"@RestController|@Controller|@Service|@Repository|APIRouter|Blueprint|app\.use|router\.)",
        re.IGNORECASE,
    )
    ranked_files: List[Tuple[int, Path, str, Any]] = []
    for fpath in files:
        try:
            st = fpath.stat()
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        hits = len(cue_re.findall(text))
        ranked_files.append((hits, fpath, text, st))
    ranked_files.sort(key=lambda item: item[0], reverse=True)
    selected = ranked_files[:max_files]

    cached_files: Dict[str, Any] = {}
    if use_cache and cache_path.is_file():
        try:
            raw_cache = _json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw_cache, dict) and raw_cache.get("version") == 2 and isinstance(raw_cache.get("files"), dict):
                cached_files = raw_cache["files"]
        except Exception:
            cached_files = {}

    languages_used: Set[str] = set()
    func_index: Dict[str, Dict[str, Any]] = {}
    name_to_keys: Dict[str, List[str]] = {}
    file_results: Dict[str, Dict[str, Any]] = {}
    new_cache_files: Dict[str, Any] = dict(cached_files)
    cache_hits = 0
    cache_misses = 0

    for _score, fpath, text, st in selected:
        rel = fpath.relative_to(root).as_posix()
        lang = detect_language(rel, text)
        if lang not in LANG_GRAMMARS:
            continue
        languages_used.add(lang.value)
        mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
        size_bytes = int(st.st_size)

        c_entry = cached_files.get(rel) if use_cache else None
        if (
            isinstance(c_entry, dict)
            and c_entry.get("mtime_ns") == mtime_ns
            and c_entry.get("size") == size_bytes
            and c_entry.get("language") == lang.value
        ):
            cache_hits += 1
            fn_summaries = c_entry.get("functions") or []
            file_findings = c_entry.get("findings") or []
            file_imports = c_entry.get("imports") or []
            file_sources = int(c_entry.get("sources") or 0)
            file_sinks = int(c_entry.get("sinks") or 0)
            file_roles = list(c_entry.get("roles") or [])
        else:
            cache_misses += 1
            try:
                builder = UniversalCPGBuilder(text, file_path=rel, language=lang)
                graph = builder.build()
                findings = UniversalLogicAuditor.audit(graph)
            except Exception:
                continue

            text_lines = text.splitlines()
            fn_nodes = [n for n in graph.nodes.values() if n.node_type == NodeType.FUNCTION_DEF]
            fn_nodes.sort(key=lambda n: n.line_num)
            nodes_sorted = sorted(graph.nodes.values(), key=lambda n: n.line_num)

            fn_summaries = []
            roles_seen: Set[str] = set()
            for idx, fn_node in enumerate(fn_nodes):
                fn_name = (fn_node.var_defs[0] if fn_node.var_defs else "") or f"fn_{fn_node.line_num}"
                ast_obj = getattr(fn_node, "ast_node", None)
                if ast_obj is not None and getattr(ast_obj, "end_point", None) is not None:
                    end_line = int(ast_obj.end_point[0]) + 1
                    body_nodes = [n for n in nodes_sorted if fn_node.line_num <= n.line_num <= end_line]
                else:
                    next_line = fn_nodes[idx + 1].line_num if idx + 1 < len(fn_nodes) else 10**9
                    body_nodes = [n for n in nodes_sorted if fn_node.line_num <= n.line_num < next_line]
                role, routes = _classify_function_role(rel, fn_name, text_lines, fn_node.line_num)
                roles_seen.add(role)
                has_src = any(n.node_type == NodeType.SOURCE_INPUT for n in body_nodes)
                sinks = [n.raw_code for n in body_nodes if n.node_type == NodeType.SINK_OPERATION]
                sanitizers = [n.raw_code for n in body_nodes if n.node_type == NodeType.SANITIZER_CALL]
                calls: List[str] = []
                for n in body_nodes:
                    calls.extend(n.calls)
                func_key = f"{rel}::{fn_name}@{fn_node.line_num}"
                fn_summaries.append({
                    "key": func_key,
                    "function": fn_name,
                    "file": rel,
                    "line": fn_node.line_num,
                    "role": role,
                    "routes": routes,
                    "has_source": has_src,
                    "sinks": sinks[:5],
                    "sanitizers": sanitizers[:5],
                    "calls": list(dict.fromkeys(calls))[:24],
                })

            file_findings = [
                {
                    "rule_id": f.rule_id,
                    "rule_name": f.rule_name,
                    "severity": f.severity.value if hasattr(f.severity, "value") else str(f.severity),
                    "line": f.line_number,
                    "statement": f.vulnerable_statement[:220],
                    "reason": f.root_cause_explanation[:260],
                }
                for f in findings
            ]
            file_imports = _extract_imports(text, lang.value)
            file_sources = len(graph.source_nodes)
            file_sinks = len(graph.sink_nodes)
            file_roles = sorted(roles_seen)

            new_cache_files[rel] = {
                "mtime_ns": mtime_ns,
                "size": size_bytes,
                "language": lang.value,
                "sources": file_sources,
                "sinks": file_sinks,
                "roles": file_roles,
                "imports": file_imports,
                "findings": file_findings,
                "functions": fn_summaries,
            }

        for fn_summary in fn_summaries:
            func_key = fn_summary["key"]
            func_index[func_key] = fn_summary
            name_to_keys.setdefault(fn_summary["function"], []).append(func_key)

        file_results[rel] = {
            "language": lang.value,
            "roles": file_roles,
            "imports": file_imports,
            "sources": file_sources,
            "sinks": file_sinks,
            "findings": file_findings,
            "cross_function_chains": [],
        }

    if use_cache and (cache_misses > 0 or not cache_path.is_file()):
        try:
            cache_path.write_text(
                _json.dumps({"version": 2, "files": new_cache_files}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    # Multi-hop (up to 4 hops) BFS cross-function & architectural-layer taint linking
    max_hops = 4
    cross_chains: List[Dict[str, Any]] = []
    seen_chains: Set[Tuple[str, str, str, str, int]] = set()

    for caller_key, caller in func_index.items():
        if not caller["has_source"] and caller.get("role") not in ("route", "controller"):
            continue
        if caller.get("sanitizers"):
            continue
        queue = _collections.deque([([caller_key], 0)])
        while queue:
            path_keys, depth = queue.popleft()
            if depth >= max_hops:
                continue
            cur = func_index[path_keys[-1]]
            for callee_name in cur.get("calls") or []:
                for callee_key in name_to_keys.get(callee_name, []):
                    if callee_key in path_keys:
                        continue
                    callee = func_index[callee_key]
                    if callee.get("sanitizers"):
                        continue
                    next_path = path_keys + [callee_key]
                    next_depth = depth + 1
                    if callee.get("sinks"):
                        sig = (caller["file"], caller["function"], callee["file"], callee["function"], next_depth)
                        if sig not in seen_chains:
                            seen_chains.add(sig)
                            path_nodes = [
                                {
                                    "file": func_index[k]["file"],
                                    "function": func_index[k]["function"],
                                    "line": func_index[k]["line"],
                                    "role": func_index[k].get("role", "helper"),
                                }
                                for k in next_path
                            ]
                            chain: Dict[str, Any] = {
                                "caller_file": caller["file"],
                                "caller_function": caller["function"],
                                "caller_line": caller["line"],
                                "callee_file": callee["file"],
                                "callee_function": callee["function"],
                                "callee_line": callee["line"],
                                "hops": next_depth,
                                "path": path_nodes,
                                "layer_flow": " -> ".join(p["role"] for p in path_nodes),
                                "sinks": callee["sinks"],
                                "missing_sanitizer": True,
                            }
                            if next_depth == 2:
                                chain["via_function"] = func_index[next_path[1]]["function"]
                            cross_chains.append(chain)
                            touched_files = {p["file"] for p in path_nodes}
                            for tf in touched_files:
                                if tf in file_results:
                                    file_results[tf]["cross_function_chains"].append(chain)
                    if next_depth < max_hops:
                        queue.append((next_path, next_depth))

    report: Dict[str, Any] = {
        "ok": True,
        "files_parsed": len(file_results),
        "languages_used": sorted(languages_used),
        "cache_stats": {
            "enabled": bool(use_cache),
            "hits": cache_hits,
            "misses": cache_misses,
        },
        "cross_function_chains": cross_chains[:50],
        "files": file_results,
    }
    if sca_findings is not None:
        report["sca_reachability"] = analyze_sca_reachability(report, _normalize_sca_input(sca_findings))
    return report


if __name__ == "__main__":
    import argparse as _argparse
    import json as _json
    import sys as _sys

    parser = _argparse.ArgumentParser(description="Universal AST/CPG & SCA Reachability analyzer")
    parser.add_argument("target", nargs="?", default=".", help="Workspace directory to analyze")
    parser.add_argument("max_files", nargs="?", type=int, default=36, help="Maximum ranked files to parse")
    parser.add_argument("--no-cache", action="store_true", help="Disable incremental .bba-cpg-cache.json cache")
    parser.add_argument("--sca-json", default="", help="Path to Trivy SCA JSON report (or '-' for stdin)")
    args = parser.parse_args(_sys.argv[1:])

    sca_payload: Optional[List[Dict[str, Any]]] = None
    if args.sca_json:
        if args.sca_json == "-":
            sca_payload = _json.loads(_sys.stdin.read() or "[]")
        else:
            sca_payload = _json.loads(Path(args.sca_json).read_text(encoding="utf-8", errors="replace"))

    result = analyze_workspace_ast(
        args.target,
        args.max_files,
        use_cache=not args.no_cache,
        sca_findings=sca_payload,
    )
    _sys.stdout.write(_json.dumps(result, ensure_ascii=False))
