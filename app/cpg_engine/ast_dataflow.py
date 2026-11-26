"""AST Dataflow & Code Property Graph (CPG) Core with Branching CFG & Dominator Tree.

Provides graph-theoretic representations:
- Branching Control Flow Graphs (CFG) with exact branch merging and early-exit handling
- Dominator Tree computation (Dominates(d, n) <==> d in Dom(n))
- Def-Use Chains & DFG Dataflow Graphs with variable provenance
- Lexical function scope isolation via AST parent hierarchy and scope qualnames
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple



class NodeType(str, Enum):
    FUNCTION_DEF = "FunctionDef"
    CLASS_DEF = "ClassDef"
    PARAMETER = "Parameter"
    ASSIGNMENT = "Assignment"
    GUARD_COND = "GuardCond"
    CALL_EXPR = "CallExpr"
    RETURN_VAL = "ReturnVal"
    RAISE_STMT = "RaiseStmt"
    STATE_MUTATION = "StateMutation"
    SANITIZER_CALL = "SanitizerCall"
    DECODER_CALL = "DecoderCall"
    SOURCE_INPUT = "SourceInput"
    SINK_OPERATION = "SinkOperation"
    LOCK_CONTEXT = "LockContext"
    TRY_CONTEXT = "TryContext"
    IMPORT_STMT = "ImportStmt"
    LOOP_STMT = "LoopStmt"
    BREAK_STMT = "BreakStmt"
    CONTINUE_STMT = "ContinueStmt"


@dataclass
class CPGNode:
    node_id: int
    ast_node: ast.AST
    node_type: NodeType
    line_num: int
    raw_code: str
    var_defs: List[str] = field(default_factory=list)
    var_uses: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    parent_id: Optional[int] = None
    cfg_next: List[int] = field(default_factory=list)
    cfg_prev: List[int] = field(default_factory=list)
    dfg_sources: List[int] = field(default_factory=list)
    is_tainted: bool = False
    taint_origin: Optional[str] = None
    sanitizers_applied: List[str] = field(default_factory=list)
    decoders_applied: List[str] = field(default_factory=list)
    file_path: str = ""
    scope_qualname: str = ""
    call_edge_targets: List[int] = field(default_factory=list)
    param_in_edges: List[Tuple[int, int]] = field(default_factory=list)
    return_out_edges: List[int] = field(default_factory=list)
    # Structural proof metadata. ``parent_id`` remains the innermost lock
    # context for backwards compatibility; these fields retain the complete
    # lexical/control context needed by the R3 semantic proof layer.
    ast_parent_id: Optional[int] = None
    control_dependencies: List[Tuple[int, str]] = field(default_factory=list)
    lock_context_ids: List[int] = field(default_factory=list)
    # Language-adapter facts are observations from the parsed syntax/graph.
    # They are never sufficient for a proof by themselves; the BSIR projector
    # must still validate control-flow and data-flow relationships.
    semantic_fact: Dict[str, Any] = field(default_factory=dict)
    # Exact parser coordinates are kept alongside the historical line number
    # so source analysis can distinguish two statements on one line and can
    # join nodes across function slices without relying on line ordering.
    end_line: int = 0
    start_byte: int = -1
    end_byte: int = -1
    ast_type: str = ""
    scope_id: str = ""


@dataclass
class CPGEdge:
    source_id: int
    target_id: int
    edge_type: str  # "CFG", "DFG", "CALL", "DOM"
    variable: Optional[str] = None


@dataclass
class CPGGraph:
    nodes: Dict[int, CPGNode] = field(default_factory=dict)
    edges: List[CPGEdge] = field(default_factory=list)
    entry_node_id: Optional[int] = None
    function_nodes: Dict[str, int] = field(default_factory=dict)
    class_nodes: Dict[str, int] = field(default_factory=dict)
    source_nodes: List[int] = field(default_factory=list)
    sink_nodes: List[int] = field(default_factory=list)
    guard_nodes: List[int] = field(default_factory=list)
    lock_nodes: List[int] = field(default_factory=list)
    import_map: Dict[str, str] = field(default_factory=dict)
    file_path: str = ""
    raw_source_code: str = ""
    language: str = "python"
    dom_tree: Dict[int, Set[int]] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)
    legacy_findings: List[Any] = field(default_factory=list)
    # Native JavaScript/TypeScript resolution tables.  The generic builder
    # leaves these empty; the structured adapter fills them when it can prove
    # a unique lexical relation.
    function_parameters: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    function_returns: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    effective_function_returns: Optional[Dict[str, Tuple[int, ...]]] = None
    effective_function_throws: Optional[Dict[str, Tuple[int, ...]]] = None
    function_overloads: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    # The historical ``dom_tree`` field stores a complete Dom(n) set for
    # small graphs.  Materialising one set per node is quadratic in the size
    # of a large JavaScript bundle, so large graphs keep the mathematically
    # equivalent immediate-dominator forest and DFS intervals below.
    _dominator_idom: Dict[int, Optional[int]] = field(default_factory=dict, repr=False)
    _dominator_tin: Dict[int, int] = field(default_factory=dict, repr=False)
    _dominator_tout: Dict[int, int] = field(default_factory=dict, repr=False)
    _dominators_computed: bool = field(default=False, repr=False)

    # Complete Dom(n) sets are useful for compatibility/debugging, but are
    # deliberately bounded.  The tree representation is exact for larger
    # graphs and is what ``dominates`` uses there.
    _DOM_SET_MATERIALIZE_LIMIT = 2048

    def compute_dominators(self) -> None:
        """Compute exact CFG dominance without quadratic set expansion.

        For small graphs this preserves the legacy ``dom_tree[n] == Dom(n)``
        representation.  For large graphs it computes the same relation as
        an immediate-dominator forest using the Lengauer--Tarjan algorithm
        and stores DFS intervals for O(1) dominance queries.  Disconnected
        CFG components are rooted at a synthetic entry, so no node from one
        function can dominate a sibling component.
        """
        if not self.nodes:
            self.dom_tree = {}
            self._dominator_idom = {}
            self._dominator_tin = {}
            self._dominator_tout = {}
            self._dominators_computed = True
            return

        node_ids = list(self.nodes.keys())
        index = {node_id: position for position, node_id in enumerate(node_ids)}
        count = len(node_ids)
        synthetic = count

        # Build a consistent CFG view from both adjacency directions.  The
        # builder normally fills both; taking their union makes the proof
        # index robust to hand-built test graphs and imported CPGs.
        predecessors: List[Set[int]] = [set() for _ in range(count + 1)]
        successors: List[Set[int]] = [set() for _ in range(count + 1)]
        for source_id, node in self.nodes.items():
            source = index[source_id]
            for target_id in node.cfg_next:
                target = index.get(target_id)
                if target is not None:
                    successors[source].add(target)
                    predecessors[target].add(source)
            for predecessor_id in node.cfg_prev:
                predecessor = index.get(predecessor_id)
                if predecessor is not None:
                    predecessors[source].add(predecessor)
                    successors[predecessor].add(source)

        entry_id = self.entry_node_id if self.entry_node_id in index else node_ids[0]
        entry = index[entry_id]
        roots = [position for position in range(count) if not predecessors[position]]
        synthetic_successors = list(dict.fromkeys([entry, *roots]))
        successors[synthetic].update(synthetic_successors)
        for position in synthetic_successors:
            predecessors[position].add(synthetic)

        # Iterative DFS numbering avoids Python recursion depth failures on
        # generated/minified bundles.
        dfs_number = [-1] * (count + 1)
        vertex: List[Optional[int]] = [None] * (count + 2)
        parent: List[Optional[int]] = [None] * (count + 1)
        dfs_predecessors: List[List[int]] = [[] for _ in range(count + 1)]
        dfs_count = 0

        def assign(vertex_id: int) -> None:
            nonlocal dfs_count
            dfs_count += 1
            dfs_number[vertex_id] = dfs_count
            vertex[dfs_count] = vertex_id

        def visit(start: int) -> None:
            if dfs_number[start] != -1:
                return
            assign(start)
            stack: List[Tuple[int, Any]] = [(start, iter(successors[start]))]
            while stack:
                current, children = stack[-1]
                try:
                    target = next(children)
                except StopIteration:
                    stack.pop()
                    continue
                dfs_predecessors[target].append(current)
                if dfs_number[target] == -1:
                    parent[target] = current
                    assign(target)
                    stack.append((target, iter(successors[target])))

        visit(synthetic)
        # A malformed/imported graph can contain a closed component with no
        # zero-indegree root.  Give it a synthetic-root edge instead of
        # dropping it from the proof relation.
        for position in range(count):
            if dfs_number[position] == -1:
                parent[position] = synthetic
                predecessors[position].add(synthetic)
                successors[synthetic].add(position)
                dfs_predecessors[position].append(synthetic)
                visit(position)

        semi = [0] * (count + 1)
        label = list(range(count + 1))
        ancestor: List[Optional[int]] = [None] * (count + 1)
        idom: List[Optional[int]] = [None] * (count + 1)
        bucket: List[List[int]] = [[] for _ in range(count + 1)]
        for position in range(count + 1):
            if dfs_number[position] > 0:
                semi[position] = dfs_number[position]

        def compress(vertex_id: int) -> None:
            # Iterative path compression avoids recursion failures on a
            # long, minified straight-line CFG.
            path: List[int] = []
            current = vertex_id
            while ancestor[current] is not None and ancestor[ancestor[current]] is not None:
                path.append(current)
                current = ancestor[current]  # type: ignore[assignment]
            for current in reversed(path):
                parent_id = ancestor[current]
                if parent_id is None:
                    continue
                if semi[label[parent_id]] < semi[label[current]]:
                    label[current] = label[parent_id]
                ancestor[current] = ancestor[parent_id]

        def evaluate(vertex_id: int) -> int:
            if ancestor[vertex_id] is None:
                return label[vertex_id]
            compress(vertex_id)
            return label[vertex_id]

        def link(parent_id: int, child_id: int) -> None:
            ancestor[child_id] = parent_id

        for order in range(dfs_count, 1, -1):
            vertex_id = vertex[order]
            if vertex_id is None:
                continue
            for predecessor in dfs_predecessors[vertex_id]:
                candidate = evaluate(predecessor)
                if semi[candidate] < semi[vertex_id]:
                    semi[vertex_id] = semi[candidate]
            semi_vertex = vertex[semi[vertex_id]]
            if semi_vertex is not None:
                bucket[semi_vertex].append(vertex_id)
            parent_id = parent[vertex_id]
            if parent_id is None:
                continue
            link(parent_id, vertex_id)
            pending = list(bucket[parent_id])
            bucket[parent_id].clear()
            for pending_id in pending:
                candidate = evaluate(pending_id)
                idom[pending_id] = (candidate if semi[candidate] < semi[pending_id] else parent_id)

        for order in range(2, dfs_count + 1):
            vertex_id = vertex[order]
            if vertex_id is None:
                continue
            semi_vertex = vertex[semi[vertex_id]]
            if idom[vertex_id] != semi_vertex and idom[vertex_id] is not None:
                idom[vertex_id] = idom[idom[vertex_id]]

        idom_by_node: Dict[int, Optional[int]] = {}
        for position, node_id in enumerate(node_ids):
            parent_position = idom[position]
            idom_by_node[node_id] = (
                None if parent_position is None or parent_position == synthetic
                else node_ids[parent_position]
            )

        self._dominator_idom = idom_by_node
        self._dominator_tin = {}
        self._dominator_tout = {}
        children: Dict[Optional[int], List[int]] = {}
        for node_id, parent_id in idom_by_node.items():
            children.setdefault(parent_id, []).append(node_id)
        clock = 0
        for root in children.get(None, []):
            stack: List[Tuple[int, bool]] = [(root, False)]
            while stack:
                current, closing = stack.pop()
                if not closing:
                    clock += 1
                    self._dominator_tin[current] = clock
                    stack.append((current, True))
                    for child in reversed(children.get(current, [])):
                        stack.append((child, False))
                else:
                    clock += 1
                    self._dominator_tout[current] = clock

        if count <= self._DOM_SET_MATERIALIZE_LIMIT:
            dom: Dict[int, Set[int]] = {}
            for node_id in node_ids:
                current: Optional[int] = node_id
                values: Set[int] = set()
                while current is not None and current not in values:
                    values.add(current)
                    current = idom_by_node.get(current)
                dom[node_id] = values
            self.dom_tree = dom
        else:
            # Do not allocate O(N^2) Python sets for a bundle-sized graph.
            # ``dominates`` uses the exact tree intervals above.
            self.dom_tree = {}
        self._dominators_computed = True

    def dominates(self, dom_candidate_id: int, target_id: int) -> bool:
        """Returns True iff dom_candidate_id strictly dominates target_id in the CFG."""
        if not self._dominators_computed:
            self.compute_dominators()
        if self.dom_tree:
            if target_id not in self.dom_tree:
                return False
            return dom_candidate_id in self.dom_tree[target_id]
        if dom_candidate_id not in self._dominator_tin or target_id not in self._dominator_tin:
            return False
        return (self._dominator_tin[dom_candidate_id] <= self._dominator_tin[target_id]
                and self._dominator_tout[target_id] <= self._dominator_tout[dom_candidate_id])

    def is_reachable(self, src_id: int, dst_id: int) -> bool:
        """Checks if dst_id is reachable from src_id via CFG paths."""
        visited = set()
        queue = [src_id]
        while queue:
            curr = queue.pop(0)
            if curr == dst_id:
                return True
            if curr in visited:
                continue
            visited.add(curr)
            curr_node = self.nodes.get(curr)
            if curr_node:
                queue.extend(curr_node.cfg_next)
        return False

    def shortest_cfg_path(self, src_id: int, dst_id: int, allowed_nodes: Optional[Set[int]] = None) -> List[int]:
        """Returns one real CFG path; never fabricates adjacency."""
        if src_id not in self.nodes or dst_id not in self.nodes:
            return []
        allowed = allowed_nodes if allowed_nodes is not None else set(self.nodes)
        if src_id not in allowed or dst_id not in allowed:
            return []
        queue: List[Tuple[int, List[int]]] = [(src_id, [src_id])]
        visited: Set[int] = set()
        while queue:
            current, path = queue.pop(0)
            if current == dst_id:
                return path
            if current in visited:
                continue
            visited.add(current)
            for nxt in self.nodes[current].cfg_next:
                if nxt in allowed and nxt not in visited:
                    queue.append((nxt, path + [nxt]))
        return []

    def postdominates(
        self,
        post_candidate_id: int,
        target_id: int,
        allowed_nodes: Optional[Set[int]] = None,
    ) -> bool:
        """Returns whether every CFG exit path from target crosses candidate.

        The calculation is deliberately scoped by the caller so disconnected
        functions cannot contaminate one another.
        """
        allowed = set(allowed_nodes) if allowed_nodes is not None else set(self.nodes)
        if post_candidate_id not in allowed or target_id not in allowed:
            return False
        succs = {
            nid: {nxt for nxt in self.nodes[nid].cfg_next if nxt in allowed}
            for nid in allowed
        }
        exits = {nid for nid, next_ids in succs.items() if not next_ids}
        if not exits:
            return False
        postdom: Dict[int, Set[int]] = {
            nid: ({nid} if nid in exits else set(allowed))
            for nid in allowed
        }
        changed = True
        while changed:
            changed = False
            for nid in allowed - exits:
                next_ids = succs[nid]
                if not next_ids:
                    new_set = {nid}
                else:
                    new_set = {nid} | set.intersection(*(postdom[nxt] for nxt in next_ids))
                if new_set != postdom[nid]:
                    postdom[nid] = new_set
                    changed = True
        return post_candidate_id in postdom.get(target_id, set())


# Known Source API patterns (Sources of untrusted input)
SOURCE_PATTERNS = {
    "request.args.get",
    "request.args",
    "request.get_json",
    "request.form.get",
    "request.form",
    "request.values.get",
    "request.values",
    "request.headers.get",
    "request.headers",
    "request.cookies.get",
    "request.json",
    "request.data",
    "query.get",
    "values.get",
    "raw_input",
    "raw_param",
    "raw_text",
    "user_input",
    "input_val",
}

# Known Sanitizer / Normalizer / Escaping patterns
SANITIZER_PATTERNS = {
    "html.escape": "html_entity_escape",
    "markupsafe.escape": "html_entity_escape",
    "urllib.parse.quote": "url_encode",
    "urllib.parse.quote_plus": "url_encode",
    "urllib.parse.unquote": "url_decode_decoder",
    "urllib.parse.unquote_plus": "url_decode_decoder",
    "base64.b64decode": "base64_decode_decoder",
    "re.sub": "regex_strip",
    "str.replace": "string_replace",
    "sanitize": "custom_sanitizer",
    "clean": "custom_sanitizer",
    "escape": "custom_sanitizer",
    "validate": "custom_validator",
    "check": "custom_checker",
    "int": "type_cast_integer",
    "float": "type_cast_float",
    "os.path.abspath": "path_canonicalization",
    "os.path.realpath": "path_canonicalization",
    "pathlib.Path.resolve": "path_canonicalization",
    "filepath.abs": "path_canonicalization",
    "filepath.clean": "path_canonicalization",
}

# Sinks (Sensitive execution / persistence operations)
SINK_PATTERNS = {
    "eval",
    "exec",
    "os.system",
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_output",
    "sqlite3.connect",
    "cursor.execute",
    "db.query",
    "db.execute",
    "db.exec",
    "db.fetch_object",
    "db.assign_role",
    "db.execute_operation",
    "assign_role",
    "execute_operation",
    "db.save",
    "db.create",
    "db.update",
    "db.delete",
    "repository.save",
    "repository.findbyid",
    "open",
    "send_file",
    "render_template",
    "redirect",
    "requests.get",
    "requests.post",
    "http.get",
    "http.post",
}


class ASTCPGBuilder(ast.NodeVisitor):
    """Parses Python source code into a Code Property Graph with branching CFG & dominator tree."""

    def __init__(self, source_code: str, file_path: str = "main.py", start_node_id: int = 0) -> None:
        self.source_code = source_code
        self.file_path = file_path
        self.graph = CPGGraph(file_path=file_path, raw_source_code=source_code)
        self._current_id = start_node_id
        self._node_id_counter = start_node_id
        self._var_def_map: Dict[str, List[int]] = {}
        self._scope_stack: List[str] = []
        self._cfg_incoming: List[int] = []
        self._active_lock_context_stack: List[int] = []
        self._control_dependency_stack: List[Tuple[int, str]] = []
        self._ast_container_stack: List[int] = []
        self._loop_stack: List[Dict[str, Any]] = []
        self._function_registry: Dict[str, List[int]] = {}
        self._function_param_nodes: Dict[str, List[int]] = {}
        self._function_return_nodes: Dict[str, List[int]] = {}
        self._call_sites: List[int] = []
        self._line_byte_offsets: List[int] = [0]
        offset = 0
        for line in self.source_code.splitlines(keepends=True):
            offset += len(line.encode("utf-8"))
            self._line_byte_offsets.append(offset)

    def _next_id(self) -> int:
        self._current_id += 1
        self._node_id_counter = self._current_id
        return self._current_id

    @property
    def current_scope(self) -> str:
        return ".".join(self._scope_stack)

    def _add_node_with_incoming_cfg(
        self,
        ast_node: ast.AST,
        node_type: NodeType,
        line_num: int,
        raw_code: str,
        var_defs: Optional[List[str]] = None,
        var_uses: Optional[List[str]] = None,
        calls: Optional[List[str]] = None,
        semantic_fact: Optional[Dict[str, Any]] = None,
    ) -> int:
        nid = self._next_id()
        defs = var_defs or []
        uses = var_uses or []
        cls_list = calls or []

        parent_lock_id = self._active_lock_context_stack[-1] if self._active_lock_context_stack else None
        ast_parent_id = self._ast_container_stack[-1] if self._ast_container_stack else None
        end_line, start_byte, end_byte = self._byte_span(ast_node)

        cpg_node = CPGNode(
            node_id=nid,
            ast_node=ast_node,
            node_type=node_type,
            line_num=line_num,
            raw_code=raw_code,
            var_defs=defs,
            var_uses=uses,
            calls=cls_list,
            parent_id=parent_lock_id,
            file_path=self.file_path,
            scope_qualname=self.current_scope,
            ast_parent_id=ast_parent_id,
            control_dependencies=list(self._control_dependency_stack),
            lock_context_ids=list(self._active_lock_context_stack),
            semantic_fact=dict(semantic_fact or {}),
            end_line=end_line,
            start_byte=start_byte,
            end_byte=end_byte,
            ast_type=type(ast_node).__name__,
            scope_id=self.current_scope,
        )
        self.graph.nodes[nid] = cpg_node

        # Link incoming CFG edges
        for inc_id in self._cfg_incoming:
            if inc_id in self.graph.nodes:
                if nid not in self.graph.nodes[inc_id].cfg_next:
                    self.graph.nodes[inc_id].cfg_next.append(nid)
                if inc_id not in cpg_node.cfg_prev:
                    cpg_node.cfg_prev.append(inc_id)
                if not any(
                    edge.source_id == inc_id
                    and edge.target_id == nid
                    and edge.edge_type == "CFG"
                    for edge in self.graph.edges
                ):
                    self.graph.edges.append(CPGEdge(source_id=inc_id, target_id=nid, edge_type="CFG"))

        # Link DFG dataflow from defs to uses
        for u in uses:
            if u in self._var_def_map:
                for def_id in self._var_def_map[u]:
                    if def_id not in cpg_node.dfg_sources:
                        cpg_node.dfg_sources.append(def_id)
                    if not any(
                        edge.source_id == def_id
                        and edge.target_id == nid
                        and edge.edge_type == "DFG"
                        and edge.variable == u
                        for edge in self.graph.edges
                    ):
                        self.graph.edges.append(CPGEdge(source_id=def_id, target_id=nid, edge_type="DFG", variable=u))

        for d in defs:
            self._var_def_map.setdefault(d, []).append(nid)

        self._cfg_incoming = [nid]
        if calls:
            self._call_sites.append(nid)
        if node_type == NodeType.RETURN_VAL and self.current_scope:
            self._function_return_nodes.setdefault(self.current_scope, []).append(nid)
        return nid

    def _get_raw_line(self, node: ast.AST) -> str:
        if hasattr(ast, "unparse"):
            try:
                return ast.unparse(node)
            except Exception:
                pass
        line = getattr(node, "lineno", 1)
        lines = self.source_code.splitlines()
        if 0 <= line - 1 < len(lines):
            return lines[line - 1].strip()
        return "<ast_node>"

    def _byte_span(self, node: ast.AST) -> Tuple[int, int, int]:
        """Return ``(end_line, start_byte, end_byte)`` from AST offsets."""

        start_line = int(getattr(node, "lineno", 1) or 1)
        end_line = int(getattr(node, "end_lineno", start_line) or start_line)
        start_col = int(getattr(node, "col_offset", 0) or 0)
        end_col = int(getattr(node, "end_col_offset", start_col) or start_col)
        if start_line <= len(self._line_byte_offsets) - 1:
            start_byte = self._line_byte_offsets[start_line - 1] + start_col
        else:
            start_byte = -1
        if end_line <= len(self._line_byte_offsets) - 1:
            end_byte = self._line_byte_offsets[end_line - 1] + end_col
        else:
            end_byte = -1
        return end_line, start_byte, end_byte

    def _extract_names(self, node: Optional[ast.AST]) -> Set[str]:
        names = set()
        if node is None:
            return names
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                names.add(child.id)
            elif isinstance(child, ast.Attribute):
                names.add(child.attr)
                if isinstance(child.value, ast.Name):
                    names.add(f"{child.value.id}.{child.attr}")
        return names

    def _extract_calls(self, node: Optional[ast.AST]) -> List[str]:
        calls = []
        if node is None:
            return calls
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                call_str = ast.unparse(child.func) if hasattr(ast, "unparse") else ""
                if call_str:
                    calls.append(call_str)
        return calls

    def _expression_shape(self, node: Optional[ast.AST]) -> str:
        if node is None:
            return "none"
        if isinstance(node, ast.Call):
            return "call"
        if isinstance(node, (ast.Dict, ast.Set)):
            return "object"
        if isinstance(node, (ast.List, ast.Tuple)):
            return "array"
        if isinstance(node, ast.Constant):
            return "literal"
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp)):
            return "computed"
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            return "reference"
        return type(node).__name__

    def _assignment_fact(
        self,
        left: Optional[ast.AST],
        right: Optional[ast.AST],
        *,
        augmented: bool = False,
    ) -> Dict[str, Any]:
        """Describe assignment shape and flow roles without a security verdict."""

        fact: Dict[str, Any] = {
            "assignment_present": bool(left is not None),
            "lhs_kind": type(left).__name__ if left is not None else "",
            "rhs_kind": self._expression_shape(right),
            "rhs_call_count": len(self._extract_calls(right)),
            "lhs_identifier_count": len(self._extract_names(left)),
            "rhs_identifier_count": len(self._extract_names(right)),
        }
        if isinstance(left, ast.Subscript):
            key = left.slice
            receiver = left.value
            literal_key = isinstance(key, ast.Constant)
            fact.update(
                {
                    "kind": "computed_write",
                    "write_kind": "computed_property",
                    "computed_lhs": True,
                    "dynamic_key": not literal_key,
                    "key_kind": type(key).__name__,
                    "receiver_kind": type(receiver).__name__,
                    "key_identifier_count": len(self._extract_names(key)),
                    "receiver_identifier_count": len(self._extract_names(receiver)),
                    "value_identifier_count": len(self._extract_names(right)),
                }
            )
        elif isinstance(left, ast.Attribute):
            fact.update(
                {
                    "kind": "property_write",
                    "write_kind": "member_property",
                    "computed_lhs": False,
                    "dynamic_key": False,
                    "receiver_kind": type(left.value).__name__,
                    "receiver_identifier_count": len(self._extract_names(left.value)),
                    "value_identifier_count": len(self._extract_names(right)),
                }
            )
        else:
            fact["kind"] = "variable_write"
        comparisons = self._comparison_facts(right)
        if comparisons:
            # Preserve the comparison on the definition so a boolean alias
            # can be resolved by visit_If through the same-scope DFG.
            fact["comparison_facts"] = comparisons
        if augmented:
            fact["augmented"] = True
        return fact

    def _comparison_facts(self, node: Optional[ast.AST]) -> List[Dict[str, str]]:
        result: List[Dict[str, str]] = []
        operator_names = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
            ast.Is: "is",
            ast.IsNot: "is not",
            ast.In: "in",
            ast.NotIn: "not in",
        }
        for current in ast.walk(node) if node is not None else ():
            if not isinstance(current, ast.Compare) or not current.ops:
                continue
            try:
                operator = operator_names.get(type(current.ops[0]), "")
                left = ast.unparse(current.left)
                right = ast.unparse(current.comparators[0])
            except Exception:
                continue
            if not operator:
                # Preserve an unknown comparator for audit without guessing
                # its safety polarity downstream.
                operator = f"<{type(current.ops[0]).__name__}>"
            result.append({"expression": left, "operator": operator, "literal": right.strip("'\"")})
        return result

    def _terminal_statement(self, node: Optional[ast.AST]) -> bool:
        if node is None:
            return False
        if isinstance(node, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return True
        if isinstance(node, ast.If):
            return bool(node.body and node.orelse) and self._terminal_statement(node.body[-1]) and self._terminal_statement(node.orelse[-1])
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            return bool(body) and self._terminal_statement(body[-1])
        return False

    def _add_relation_edge(
        self,
        source_id: int,
        target_id: int,
        edge_type: str,
        variable: Optional[str] = None,
    ) -> None:
        """Add an interprocedural relation without duplicating graph facts."""

        if source_id not in self.graph.nodes or target_id not in self.graph.nodes:
            return
        if any(
            edge.source_id == source_id
            and edge.target_id == target_id
            and edge.edge_type == edge_type
            and edge.variable == variable
            for edge in self.graph.edges
        ):
            return
        self.graph.edges.append(CPGEdge(source_id, target_id, edge_type, variable))

    def _function_target_candidates(
        self,
        call_name: str,
        owner_scope: str,
    ) -> Tuple[Tuple[int, ...], str]:
        """Resolve a Python call by lexical scope and fail closed on ties."""

        text = str(call_name or "").strip()
        leaf = text.rsplit(".", 1)[-1]
        registered = tuple(dict.fromkeys(self._function_registry.get(leaf, ())))
        if not leaf or not registered:
            return (), "unresolved"
        owner_parts = [part for part in str(owner_scope).split(".") if part]
        for prefix_len in range(len(owner_parts), -1, -1):
            prefix = owner_parts[:prefix_len]
            wanted = ".".join(prefix + [leaf]) if prefix else leaf
            matches = tuple(
                function_id
                for function_id in registered
                if str(getattr(self.graph.nodes.get(function_id), "scope_qualname", "")) == wanted
            )
            if matches:
                if len(matches) == 1:
                    return matches, "resolved"
                return matches, "ambiguous"
        explicit = tuple(
            function_id
            for function_id in registered
            if str(getattr(self.graph.nodes.get(function_id), "scope_qualname", "")) == text
        )
        if explicit:
            return (explicit, "resolved") if len(explicit) == 1 else (explicit, "ambiguous")
        if len(registered) == 1:
            candidate_scope = str(
                getattr(self.graph.nodes.get(registered[0]), "scope_qualname", "")
            )
            if "." not in candidate_scope:
                return registered, "resolved"
            parent_scope = candidate_scope.rsplit(".", 1)[0]
            if str(owner_scope) == parent_scope or str(owner_scope).startswith(parent_scope + "."):
                return registered, "resolved"
            return registered, "unresolved"
        top_level = tuple(
            function_id
            for function_id in registered
            if "." not in str(getattr(self.graph.nodes.get(function_id), "scope_qualname", ""))
        )
        if len(top_level) == 1:
            return top_level, "resolved"
        return registered, "ambiguous"

    def _argument_source_ids(
        self,
        caller: CPGNode,
        argument: Optional[ast.AST],
    ) -> Tuple[int, ...]:
        if argument is None:
            return ()
        names = self._extract_names(argument)
        if not names:
            return ()
        result: List[int] = []
        for edge in self.graph.edges:
            if edge.edge_type != "DFG" or edge.target_id != caller.node_id:
                continue
            if edge.variable in names and edge.source_id not in result:
                result.append(edge.source_id)
        return tuple(result)

    def _resolve_call_edges(self) -> None:
        """Materialize local CALL/PARAM_IN/RETURN and parameter DFG edges."""

        for caller_id in tuple(dict.fromkeys(self._call_sites)):
            caller = self.graph.nodes.get(caller_id)
            if caller is None or caller.node_type == NodeType.FUNCTION_DEF:
                continue
            call_nodes = [node for node in ast.walk(caller.ast_node) if isinstance(node, ast.Call)]
            if not call_nodes:
                continue
            resolved_count = 0
            ambiguous_count = 0
            unresolved_count = 0
            parameter_binding_count = 0
            return_binding_count = 0
            target_ids: List[int] = []
            records: List[Dict[str, Any]] = []
            for call in call_nodes:
                try:
                    call_name = ast.unparse(call.func) if hasattr(ast, "unparse") else ""
                except Exception:
                    call_name = ""
                targets, resolution = self._function_target_candidates(call_name, caller.scope_qualname)
                if resolution == "resolved":
                    resolved_count += 1
                elif resolution == "ambiguous":
                    ambiguous_count += 1
                else:
                    unresolved_count += 1
                if resolution != "resolved":
                    records.append({"name": call_name, "resolution": resolution, "target_count": len(targets)})
                    continue
                target_id = targets[0]
                target = self.graph.nodes.get(target_id)
                if target is None:
                    unresolved_count += 1
                    continue
                if target_id not in caller.call_edge_targets:
                    caller.call_edge_targets.append(target_id)
                self._add_relation_edge(caller_id, target_id, "CALL", call_name)
                if target_id not in target_ids:
                    target_ids.append(target_id)
                target_scope = str(target.scope_qualname)
                param_ids = tuple(self._function_param_nodes.get(target_scope, ()))
                arguments = list(call.args) + list(call.keywords)
                if len(arguments) != len(param_ids):
                    caller.semantic_fact["call_arity_mismatch"] = True
                for position, argument in enumerate(arguments[: len(param_ids)]):
                    parameter = self.graph.nodes.get(param_ids[position])
                    if parameter is None:
                        continue
                    parameter_name = parameter.var_defs[0] if parameter.var_defs else f"param_{position}"
                    self._add_relation_edge(caller_id, parameter.node_id, "PARAM_IN", parameter_name)
                    binding = (caller_id, position)
                    if binding not in parameter.param_in_edges:
                        parameter.param_in_edges.append(binding)
                    parameter_binding_count += 1
                    for source_id in self._argument_source_ids(caller, argument):
                        if source_id not in parameter.dfg_sources:
                            parameter.dfg_sources.append(source_id)
                        self._add_relation_edge(source_id, parameter.node_id, "DFG", parameter_name)
                return_ids = tuple(self._function_return_nodes.get(target_scope, ()))
                for return_id in return_ids:
                    return_node = self.graph.nodes.get(return_id)
                    if return_node is None:
                        continue
                    self._add_relation_edge(return_id, caller_id, "RETURN", "return")
                    if caller_id not in return_node.return_out_edges:
                        return_node.return_out_edges.append(caller_id)
                    return_binding_count += 1
                records.append(
                    {
                        "name": call_name,
                        "resolution": "resolved",
                        "target_count": 1,
                        "argument_count": len(arguments),
                        "parameter_count": len(param_ids),
                        "return_count": len(return_ids),
                    }
                )
            caller.semantic_fact.update(
                {
                    "resolved_call_count": int(resolved_count),
                    "ambiguous_call_count": int(ambiguous_count),
                    "unresolved_call_count": int(unresolved_count),
                    "resolved_call_target_ids": tuple(target_ids),
                    "parameter_binding_count": int(parameter_binding_count),
                    "return_binding_count": int(return_binding_count),
                    "call_resolution_records": tuple(tuple(sorted(row.items())) for row in records),
                }
            )
        self.graph.function_parameters = {
            scope: tuple(ids) for scope, ids in self._function_param_nodes.items()
        }
        self.graph.function_returns = {
            scope: tuple(ids) for scope, ids in self._function_return_nodes.items()
        }
        self.graph.function_overloads = {
            name: tuple(dict.fromkeys(ids)) for name, ids in self._function_registry.items()
        }

    def build(self) -> CPGGraph:
        try:
            tree = ast.parse(self.source_code)
            self.visit(tree)
            self.graph.compute_dominators()
            self._resolve_call_edges()
        except Exception as err:
            self.graph.diagnostics.append(f"{type(err).__name__}: {err}")
        return self.graph

    # -------------------------------------------------------------
    # Function & Class Visitors with Scope Stacks
    # -------------------------------------------------------------
    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        self._visit_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        self._visit_function(node, is_async=True)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool) -> None:
        params = [arg.arg for arg in node.args.args]
        prefix = "async def" if is_async else "def"
        raw_sig = f"{prefix} {node.name}({', '.join(params)})"
        qualname = f"{self.current_scope}.{node.name}" if self.current_scope else node.name

        # A function symbol is defined in the enclosing lexical scope. Function
        # parameters are emitted as dedicated nodes inside the new scope so DFG
        # origins cannot leak between sibling or nested functions.
        saved_incoming = list(self._cfg_incoming)
        self._cfg_incoming = []
        fn_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.FUNCTION_DEF,
            line_num=node.lineno,
            raw_code=raw_sig,
            var_defs=[node.name],
            var_uses=[],
            calls=[node.name],
        )

        self.graph.nodes[fn_id].scope_qualname = qualname
        self.graph.nodes[fn_id].scope_id = qualname
        self.graph.function_nodes[node.name] = fn_id
        self.graph.function_nodes[qualname] = fn_id
        self._function_registry.setdefault(node.name, []).append(fn_id)
        self._function_param_nodes.setdefault(qualname, [])
        self._function_return_nodes.setdefault(qualname, [])

        if self.graph.entry_node_id is None:
            self.graph.entry_node_id = fn_id

        # Enter isolated function scope and DFG namespace.
        saved_defs = self._var_def_map
        saved_locks = list(self._active_lock_context_stack)
        saved_controls = list(self._control_dependency_stack)
        saved_containers = list(self._ast_container_stack)
        saved_loops = list(self._loop_stack)
        self._scope_stack.append(node.name)
        self._cfg_incoming = [fn_id]
        # A nested function may close over definitions from its lexical
        # parent, but sibling/top-level functions must start with a clean
        # namespace so their DFGs cannot contaminate one another.
        self._var_def_map = (
            {key: list(value) for key, value in saved_defs.items()}
            if saved_defs and self.current_scope.rsplit(".", 1)[0]
            else {}
        )
        self._active_lock_context_stack = []
        self._control_dependency_stack = []
        self._ast_container_stack = [fn_id]
        self._loop_stack = []

        parameter_nodes = list(node.args.posonlyargs) + list(node.args.args)
        if node.args.vararg is not None:
            parameter_nodes.append(node.args.vararg)
        parameter_nodes.extend(node.args.kwonlyargs)
        if node.args.kwarg is not None:
            parameter_nodes.append(node.args.kwarg)
        for position, arg in enumerate(parameter_nodes):
            param_id = self._add_node_with_incoming_cfg(
                ast_node=arg,
                node_type=NodeType.PARAMETER,
                line_num=getattr(arg, "lineno", node.lineno),
                raw_code=f"parameter {arg.arg}",
                var_defs=[arg.arg],
                semantic_fact={
                    "kind": "parameter",
                    "function_scope": qualname,
                    "position": int(position),
                },
            )
            self._function_param_nodes[qualname].append(param_id)
            if any(src in arg.arg.lower() for src in ("input", "raw", "req", "param", "val", "user", "file", "path")):
                self.graph.nodes[param_id].is_tainted = True
                self.graph.nodes[param_id].taint_origin = arg.arg
                self.graph.source_nodes.append(param_id)

        for stmt in node.body:
            self.visit(stmt)

        self._scope_stack.pop()
        self._cfg_incoming = saved_incoming
        self._var_def_map = saved_defs
        self._active_lock_context_stack = saved_locks
        self._control_dependency_stack = saved_controls
        self._ast_container_stack = saved_containers
        self._loop_stack = saved_loops
        # A function body is a separate lexical CFG component.  Restore the
        # enclosing frontier instead of leaving the function entry as the
        # predecessor of the next sibling declaration; otherwise backward
        # causal paths can cross unrelated function bodies.
        self._cfg_incoming = saved_incoming

    def visit_ClassDef(self, node: ast.ClassDef) -> Any:
        cls_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.CLASS_DEF,
            line_num=node.lineno,
            raw_code=f"class {node.name}",
            var_defs=[node.name],
        )
        self.graph.class_nodes[node.name] = cls_id

        self._scope_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def visit_Import(self, node: ast.Import) -> Any:
        for alias in node.names:
            self.graph.import_map[alias.asname or alias.name] = alias.name
        self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.IMPORT_STMT,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
        )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> Any:
        mod = node.module or ""
        for alias in node.names:
            full_target = f"{mod}.{alias.name}" if mod else alias.name
            self.graph.import_map[alias.asname or alias.name] = full_target
        self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.IMPORT_STMT,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
        )

    # -------------------------------------------------------------
    # Context Blocks: With (Transaction/Lock Context), Try, Loops
    # -------------------------------------------------------------
    def visit_With(self, node: ast.With) -> Any:
        self._visit_with_block(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> Any:
        self._visit_with_block(node)

    def _visit_with_block(self, node: ast.With | ast.AsyncWith) -> None:
        calls = []
        is_lock = False
        raw = self._get_raw_line(node)

        for item in node.items:
            calls.extend(self._extract_calls(item.context_expr))
            context_str = ast.unparse(item.context_expr) if hasattr(ast, "unparse") else ""
            normalized = context_str.lower().replace(" ", "")
            root = normalized.split("(", 1)[0]
            exact_lock_names = {
                "lock", "mutex", "transaction", "atomic", "semaphore",
                "db.transaction", "session.begin", "transaction.atomic",
            }
            if root in exact_lock_names or root.endswith((".lock", ".transaction", ".atomic", ".begin")):
                is_lock = True

        with_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.LOCK_CONTEXT if is_lock else NodeType.CALL_EXPR,
            line_num=node.lineno,
            raw_code=raw,
            calls=calls,
            semantic_fact={
                "kind": "lock_context" if is_lock else "with_context",
                "context_count": len(node.items),
                "lock_proven": bool(is_lock),
            },
        )
        if is_lock:
            self.graph.lock_nodes.append(with_id)
            self._active_lock_context_stack.append(with_id)

        self._ast_container_stack.append(with_id)

        for stmt in node.body:
            self.visit(stmt)

        self._ast_container_stack.pop()

        if is_lock:
            self._active_lock_context_stack.pop()

    def visit_Try(self, node: ast.Try) -> Any:
        try_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.TRY_CONTEXT,
            line_num=node.lineno,
            raw_code="try:",
            semantic_fact={
                "kind": "try_context",
                "handler_count": len(node.handlers),
                "has_else": bool(node.orelse),
                "has_finally": bool(node.finalbody),
            },
        )
        self._cfg_incoming = [try_id]
        self._control_dependency_stack.append((try_id, "try"))
        self._ast_container_stack.append(try_id)
        for stmt in node.body:
            self.visit(stmt)
        body_exits = list(self._cfg_incoming)
        self._ast_container_stack.pop()
        self._control_dependency_stack.pop()

        normal_exits = body_exits
        if node.orelse and body_exits:
            self._cfg_incoming = body_exits
            self._control_dependency_stack.append((try_id, "else"))
            self._ast_container_stack.append(try_id)
            for stmt in node.orelse:
                self.visit(stmt)
            normal_exits = list(self._cfg_incoming)
            self._ast_container_stack.pop()
            self._control_dependency_stack.pop()

        handler_exits: List[int] = []
        for handler in node.handlers:
            self._cfg_incoming = [try_id]
            self._control_dependency_stack.append((try_id, "except"))
            self._ast_container_stack.append(try_id)
            for stmt in handler.body:
                self.visit(stmt)
            handler_exits.extend(self._cfg_incoming)
            self._ast_container_stack.pop()
            self._control_dependency_stack.pop()

        merged_exits = normal_exits + handler_exits
        if node.finalbody:
            self._cfg_incoming = merged_exits or [try_id]
            self._control_dependency_stack.append((try_id, "finally"))
            self._ast_container_stack.append(try_id)
            for stmt in node.finalbody:
                self.visit(stmt)
            merged_exits = list(self._cfg_incoming)
            self._ast_container_stack.pop()
            self._control_dependency_stack.pop()
        self._cfg_incoming = merged_exits

    def visit_For(self, node: ast.For) -> Any:
        self._visit_loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> Any:
        self._visit_loop(node)

    def visit_While(self, node: ast.While) -> Any:
        self._visit_loop(node)

    def _visit_loop(self, node: ast.For | ast.AsyncFor | ast.While) -> None:
        raw = self._get_raw_line(node)
        iterable = node.iter if isinstance(node, (ast.For, ast.AsyncFor)) else node.test
        loop_uses = list(self._extract_names(iterable))
        loop_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.LOOP_STMT,
            line_num=node.lineno,
            raw_code=raw,
            var_uses=loop_uses,
            calls=self._extract_calls(iterable),
            semantic_fact={
                "kind": "loop",
                "loop_type": type(node).__name__,
                "condition_present": bool(iterable is not None),
            },
        )
        context: Dict[str, Any] = {"id": loop_id, "breaks": []}
        self._loop_stack.append(context)
        self._cfg_incoming = [loop_id]
        if isinstance(node, (ast.For, ast.AsyncFor)):
            target_names = sorted(self._extract_names(node.target))
            if target_names:
                binding_id = self._add_node_with_incoming_cfg(
                    ast_node=node.target,
                    node_type=NodeType.ASSIGNMENT,
                    line_num=getattr(node.target, "lineno", node.lineno),
                    raw_code=self._get_raw_line(node.target),
                    var_defs=target_names,
                    var_uses=loop_uses,
                    semantic_fact={
                        "kind": "loop_binding",
                        "target_names": tuple(target_names),
                    },
                )
                self._cfg_incoming = [binding_id]
        self._control_dependency_stack.append((loop_id, "body"))
        self._ast_container_stack.append(loop_id)
        for stmt in node.body:
            self.visit(stmt)
        self._ast_container_stack.pop()
        self._control_dependency_stack.pop()
        # Loop back edge
        for inc in self._cfg_incoming:
            if inc in self.graph.nodes:
                if loop_id not in self.graph.nodes[inc].cfg_next:
                    self.graph.nodes[inc].cfg_next.append(loop_id)
                if inc not in self.graph.nodes[loop_id].cfg_prev:
                    self.graph.nodes[loop_id].cfg_prev.append(inc)
                if not any(
                    edge.source_id == inc
                    and edge.target_id == loop_id
                    and edge.edge_type == "CFG"
                    for edge in self.graph.edges
                ):
                    self.graph.edges.append(CPGEdge(inc, loop_id, "CFG"))
        exits: List[int]
        if getattr(node, "orelse", None):
            self._cfg_incoming = [loop_id]
            self._control_dependency_stack.append((loop_id, "normal"))
            self._ast_container_stack.append(loop_id)
            for stmt in node.orelse:
                self.visit(stmt)
            normal_exits = list(self._cfg_incoming)
            self._ast_container_stack.pop()
            self._control_dependency_stack.pop()
            exits = normal_exits + [int(value) for value in context["breaks"]]
        else:
            exits = [loop_id] + [int(value) for value in context["breaks"]]
        self._loop_stack.pop()
        self._cfg_incoming = exits

    def visit_Break(self, node: ast.Break) -> Any:
        break_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.BREAK_STMT,
            line_num=node.lineno,
            raw_code="break",
            semantic_fact={"kind": "loop_break"},
        )
        if self._loop_stack:
            self._loop_stack[-1].setdefault("breaks", []).append(break_id)
        self._cfg_incoming = []

    def visit_Continue(self, node: ast.Continue) -> Any:
        continue_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.CONTINUE_STMT,
            line_num=node.lineno,
            raw_code="continue",
            semantic_fact={"kind": "loop_continue"},
        )
        if self._loop_stack:
            loop_id = int(self._loop_stack[-1]["id"])
            if loop_id not in self.graph.nodes[continue_id].cfg_next:
                self.graph.nodes[continue_id].cfg_next.append(loop_id)
            if continue_id not in self.graph.nodes[loop_id].cfg_prev:
                self.graph.nodes[loop_id].cfg_prev.append(continue_id)
            if not any(
                edge.source_id == continue_id
                and edge.target_id == loop_id
                and edge.edge_type == "CFG"
                for edge in self.graph.edges
            ):
                self.graph.edges.append(CPGEdge(continue_id, loop_id, "CFG"))
        self._cfg_incoming = []

    # -------------------------------------------------------------
    # Assignments, Conditions, Calls, Returns, Raises
    # -------------------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> Any:
        targets = [ast.unparse(t) if hasattr(ast, "unparse") else str(t) for t in node.targets]
        uses = list(self._extract_names(node.value))
        calls = self._extract_calls(node.value)

        node_type = NodeType.ASSIGNMENT
        for call in calls:
            for pat, stype in SANITIZER_PATTERNS.items():
                if pat in call:
                    node_type = NodeType.DECODER_CALL if "decoding" in stype else NodeType.SANITIZER_CALL
            for pat in SOURCE_PATTERNS:
                if pat in call:
                    node_type = NodeType.SOURCE_INPUT

        if any("status" in t.lower() or "state" in t.lower() for t in targets):
            node_type = NodeType.STATE_MUTATION

        assign_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=node_type,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
            var_defs=targets,
            var_uses=uses,
            calls=calls,
            semantic_fact={
                **self._assignment_fact(node.targets[0] if node.targets else None, node.value),
                "target_count": len(targets),
            },
        )
        if node_type == NodeType.SOURCE_INPUT:
            self.graph.source_nodes.append(assign_id)

    def visit_AugAssign(self, node: ast.AugAssign) -> Any:
        target_name = ast.unparse(node.target) if hasattr(ast, "unparse") else str(node.target)
        uses = list(self._extract_names(node.value)) + [target_name]
        calls = self._extract_calls(node.value)

        node_type = NodeType.ASSIGNMENT
        if any("status" in target_name.lower() or "state" in target_name.lower() for target_name in [target_name]):
            node_type = NodeType.STATE_MUTATION

        self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=node_type,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
            var_defs=[target_name],
            var_uses=uses,
            calls=calls,
            semantic_fact=self._assignment_fact(node.target, node.value, augmented=True),
        )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
        target_name = ast.unparse(node.target) if hasattr(ast, "unparse") else str(node.target)
        uses = list(self._extract_names(node.value)) if node.value else []
        calls = self._extract_calls(node.value) if node.value else []

        self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.ASSIGNMENT,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
            var_defs=[target_name],
            var_uses=uses,
            calls=calls,
            semantic_fact=self._assignment_fact(node.target, node.value),
        )

    def visit_If(self, node: ast.If) -> Any:
        uses = list(self._extract_names(node.test))
        calls = self._extract_calls(node.test)
        comparisons = self._comparison_facts(node.test)
        predicate_sources: List[int] = []
        # Resolve a boolean alias only through one unambiguous definition in
        # the current lexical scope.  This keeps the fact DFG-backed and
        # fail-closed for reassignments or cross-scope captures.
        for name in sorted(set(uses)):
            definitions = list(self._var_def_map.get(name, []))
            if len(definitions) != 1:
                continue
            definition = self.graph.nodes.get(definitions[0])
            if definition is None or definition.scope_qualname != self.current_scope:
                continue
            alias_comparisons = (definition.semantic_fact or {}).get("comparison_facts") or []
            if alias_comparisons:
                comparisons.extend(alias_comparisons)
                predicate_sources.append(int(definition.node_id))

        guard_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.GUARD_COND,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
            var_uses=uses,
            calls=calls,
            semantic_fact={
                "kind": "guard",
                "guard_uses": sorted(set(uses)),
                "comparisons": comparisons,
                "predicate_source_node_ids": predicate_sources,
                "terminates": bool(node.body and self._terminal_statement(node.body[-1])),
                "has_alternative": bool(node.orelse),
            },
        )
        self.graph.guard_nodes.append(guard_id)

        # True branch
        self._cfg_incoming = [guard_id]
        self._control_dependency_stack.append((guard_id, "true"))
        self._ast_container_stack.append(guard_id)
        for stmt in node.body:
            self.visit(stmt)
        self._ast_container_stack.pop()
        self._control_dependency_stack.pop()
        body_exits = list(self._cfg_incoming)

        # False branch
        self._cfg_incoming = [guard_id]
        if node.orelse:
            self._control_dependency_stack.append((guard_id, "false"))
            self._ast_container_stack.append(guard_id)
            for stmt in node.orelse:
                self.visit(stmt)
            self._ast_container_stack.pop()
            self._control_dependency_stack.pop()
            else_exits = list(self._cfg_incoming)
        else:
            else_exits = [guard_id]

        # Merge outgoing control flow
        self._cfg_incoming = body_exits + else_exits

    def visit_Expr(self, node: ast.Expr) -> Any:
        uses = list(self._extract_names(node.value))
        calls = self._extract_calls(node.value)

        node_type = NodeType.CALL_EXPR
        for call in calls:
            for pat in SINK_PATTERNS:
                if pat in call:
                    node_type = NodeType.SINK_OPERATION

        expr_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=node_type,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
            var_uses=uses,
            calls=calls,
            semantic_fact={
                "call_site": bool(calls),
                "call_count": len(calls),
                "call_names_observed": tuple(calls),
            },
        )
        if node_type == NodeType.SINK_OPERATION:
            self.graph.sink_nodes.append(expr_id)

    def visit_Return(self, node: ast.Return) -> Any:
        uses = list(self._extract_names(node.value)) if node.value else []
        calls = self._extract_calls(node.value) if node.value else []

        node_type = NodeType.RETURN_VAL
        for call in calls:
            for pat in SINK_PATTERNS:
                if pat in call:
                    node_type = NodeType.SINK_OPERATION

        ret_id = self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=node_type,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
            var_uses=uses,
            calls=calls,
            semantic_fact={
                "call_site": bool(calls),
                "call_count": len(calls),
                "call_names_observed": tuple(calls),
            },
        )
        if self.current_scope and ret_id not in self._function_return_nodes.setdefault(self.current_scope, []):
            self._function_return_nodes[self.current_scope].append(ret_id)
        if node_type == NodeType.SINK_OPERATION:
            self.graph.sink_nodes.append(ret_id)

        # Terminal exit node in CFG
        self._cfg_incoming = []

    def visit_Raise(self, node: ast.Raise) -> Any:
        uses = list(self._extract_names(node.exc)) if node.exc else []
        calls = self._extract_calls(node.exc) if node.exc else []

        self._add_node_with_incoming_cfg(
            ast_node=node,
            node_type=NodeType.RAISE_STMT,
            line_num=node.lineno,
            raw_code=self._get_raw_line(node),
            var_uses=uses,
            calls=calls,
        )
        # Terminal exit node in CFG
        self._cfg_incoming = []
