"""Graph-backed projection from CPG nodes to the business-security IR.

The projector is deliberately conservative. Names and call shapes are used to
find candidate operations, but a safe witness is emitted only when the
corresponding AST, CFG, and DFG relationships can be demonstrated. Missing or
unsupported evidence is represented as UNKNOWN rather than guessed safe.

The active proof adapters are Python and JavaScript/TypeScript. Other
languages remain visible to the broader CPG pipeline, but this business
contract layer fails closed for them.
"""

from __future__ import annotations

import ast
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.cpg_engine.business_security_ir import (
    AuthorizationWitness,
    AtomicityWitness,
    BusinessEffect,
    BusinessOperationType,
    BusinessSecurityIRTransaction,
    CPGPathEdge,
    IdempotencyWitness,
    NumericBoundWitness,
    SourceSpan,
    WitnessStatus,
)


SUPPORTED_PROOF_LANGUAGES = {"python", "javascript", "typescript"}

_ACTOR_NAMES = {
    "session_user",
    "current_user",
    "authenticated_user",
    "principal",
    "caller",
    "auth_user",
    "request_user",
    "ctx.user",
    "context.user",
}
_LOOKUP_METHODS = {
    "fetch_object", "get_object", "find_object", "find_by_id", "findbyid",
    "find_unique", "findunique", "find_first", "findfirst", "find_one",
    "findone", "get_by_id", "getbyid", "read_entry", "load_resource",
    "fetch_resource", "fetch_document", "get_document",
}
_BANNER_METHODS = {"fetch_banner", "get_banner", "read_banner"}
_ATOMIC_REGISTRATION_METHODS = {
    "put_if_absent", "putifabsent", "setnx", "insert_unique", "insertunique",
    "register_once", "registeronce", "reserve_key", "reservekey",
    "claim_once", "claimonce", "create_unique", "createunique",
}
_IDEMPOTENCY_LOOKUP_METHODS = {
    "get_by_idempotency_key", "find_by_idempotency_key",
    "findbyidempotencykey", "exists", "has_key", "haskey", "seen",
    "lookup_key", "lookupkey",
}
_MUTATION_METHODS = {
    "save", "update", "delete", "create", "deduct", "deduct_balance",
    "deductbalance", "increment", "decrement", "set_status", "setstate",
    "execute", "exec",
}
_SERVER_PRICE_WORDS = {
    "catalog", "price", "pricing", "inventory", "product", "database",
    "db", "repo", "repository",
}


def _unparse(node: Optional[ast.AST]) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _call_name(node: ast.AST) -> str:
    if not isinstance(node, ast.Call):
        return ""
    return _unparse(node.func)


def _call_root_and_method(call: ast.Call) -> Tuple[str, str]:
    name = _call_name(call)
    if not name:
        return "", ""
    parts = name.split(".")
    return ".".join(parts[:-1]), parts[-1].lower()


def _root_name(node: Optional[ast.AST]) -> str:
    current = node
    while isinstance(current, ast.Attribute):
        current = current.value
    return current.id if isinstance(current, ast.Name) else ""


def _attribute_key(node: Optional[ast.AST]) -> Tuple[str, str]:
    if not isinstance(node, ast.Attribute):
        return "", ""
    return _root_name(node), node.attr


def _literal_string(node: Optional[ast.AST]) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _literal_number(node: Optional[ast.AST]) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    return None


def _expr_names(node: Optional[ast.AST]) -> Set[str]:
    names: Set[str] = set()
    if node is None:
        return names
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.Attribute):
            text = _unparse(child)
            if text:
                names.add(text)
    return names


def _iter_calls(node: Optional[ast.AST]) -> Iterable[ast.Call]:
    if node is None:
        return
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            yield child


def _node_ast(node: CPGNode) -> Optional[ast.AST]:
    return node.ast_node if isinstance(node.ast_node, ast.AST) else None


def _block_always_terminates(statements: Sequence[ast.stmt]) -> bool:
    if not statements:
        return False
    for stmt in statements:
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return True
        if isinstance(stmt, ast.If):
            if stmt.orelse and _block_always_terminates(stmt.body) and _block_always_terminates(stmt.orelse):
                return True
    return False


def _compare_atoms(test: Optional[ast.AST]) -> List[Tuple[str, str, str, Optional[float], str]]:
    """Flatten boolean comparisons to expression, operator, literal, number, text."""
    atoms: List[Tuple[str, str, str, Optional[float], str]] = []
    if test is None:
        return atoms
    if isinstance(test, ast.BoolOp):
        for value in test.values:
            atoms.extend(_compare_atoms(value))
        return atoms
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        for expr, op, literal, number, text in _compare_atoms(test.operand):
            inverse = {
                "Eq": "NotEq", "NotEq": "Eq", "Lt": "GtE", "LtE": "Gt",
                "Gt": "LtE", "GtE": "Lt",
            }.get(op, "not_" + op)
            atoms.append((expr, inverse, literal, number, text))
        return atoms
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return atoms
    left = _unparse(test.left)
    right = _unparse(test.comparators[0])
    op = type(test.ops[0]).__name__
    literal = _literal_string(test.comparators[0])
    if literal is None:
        literal = right
    atoms.append((left, op, literal, _literal_number(test.comparators[0]), _unparse(test)))
    return atoms


def _state_atom_for_entity(test: Optional[ast.AST], entity: Tuple[str, str], branch: str) -> Optional[str]:
    candidate = entity[0] + "." + entity[1] if entity[0] else ""
    for expr, op, literal, _number, _text in _compare_atoms(test):
        if expr != candidate:
            continue
        if op == "Eq" and branch == "true":
            return literal
        if op == "NotEq" and branch == "false":
            return literal
    return None


def _numeric_condition_flags(
    test: Optional[ast.AST],
    variable: str,
    branch: str,
    rejecting_branch: bool,
) -> Tuple[bool, bool]:
    lower = False
    upper = False
    for expr, op, _literal, number, _text in _compare_atoms(test):
        if expr != variable and not expr.endswith("." + variable):
            continue
        if rejecting_branch:
            if branch != "false":
                continue
            if op == "LtE" and number is not None and number <= 0:
                lower = True
            elif op == "Lt" and number is not None and number <= 1:
                lower = True
            elif op in {"Gt", "GtE"} and number is not None:
                upper = True
        elif branch == "true":
            if op == "Gt" and number is not None and number >= 0:
                lower = True
            elif op == "GtE" and number is not None and number >= 1:
                lower = True
            elif op == "LtE" and number is not None:
                upper = True
        else:
            if op == "LtE" and number is not None and number <= 0:
                lower = True
            elif op == "Lt" and number is not None and number <= 1:
                lower = True
            elif op in {"Gt", "GtE"} and number is not None:
                upper = True
    return lower, upper


class BSIRProjector:
    """Projects each lexical function scope into one business transaction."""

    @classmethod
    def project_from_cpg(cls, graph: CPGGraph, file_path: Optional[str] = None) -> List[BusinessSecurityIRTransaction]:
        graph.compute_dominators()
        path = file_path or graph.file_path
        language = str(getattr(graph, "language", "python")).lower()
        if language not in SUPPORTED_PROOF_LANGUAGES:
            return cls._project_unsupported(graph, path, language)
        entries: List[Tuple[str, int]] = []
        for node in graph.nodes.values():
            if node.node_type == NodeType.FUNCTION_DEF:
                scope = node.scope_qualname or node.raw_code
                if (scope, node.node_id) not in entries:
                    entries.append((scope, node.node_id))
        if not entries:
            entries = [("", graph.entry_node_id or next(iter(graph.nodes), 0))]
        result: List[BusinessSecurityIRTransaction] = []
        for scope, entry_id in entries:
            if language == "python":
                result.append(cls._project_python_scope(graph, scope, entry_id, path))
            else:
                result.append(cls._project_javascript_scope(graph, scope, entry_id, path))
        return result

    @classmethod
    def project_from_global_cpg(cls, global_graph: Any) -> List[BusinessSecurityIRTransaction]:
        return CrossFileBSIRComposer.compose(global_graph)

    @classmethod
    def project(cls, graph: CPGGraph, file_path: Optional[str] = None) -> List[BusinessSecurityIRTransaction]:
        return cls.project_from_cpg(graph, file_path=file_path)

    @classmethod
    def _project_unsupported(cls, graph: CPGGraph, file_path: str, language: str) -> List[BusinessSecurityIRTransaction]:
        entries = [n for n in graph.nodes.values() if n.node_type == NodeType.FUNCTION_DEF]
        if not entries:
            entries = [CPGNode(0, ast.Pass(), NodeType.FUNCTION_DEF, 1, "<module>", scope_qualname="")]
        result: List[BusinessSecurityIRTransaction] = []
        for entry in entries:
            scope = entry.scope_qualname or entry.raw_code
            unknown = "Proof adapter unavailable for language; no safe conclusion emitted."
            result.append(BusinessSecurityIRTransaction(
                transaction_id=f"{file_path}:{scope or 'module'}",
                entry_function=scope.split(".")[-1] if scope else "<module>",
                entry_file=file_path,
                scope_qualname=scope,
                operation=BusinessOperationType.UNKNOWN,
                authorization_witness=AuthorizationWitness(WitnessStatus.UNKNOWN, "unsupported_language", explanation=unknown),
                atomicity_witness=AtomicityWitness(WitnessStatus.UNKNOWN, "unsupported_language", explanation=unknown),
                idempotency_witness=IdempotencyWitness(WitnessStatus.UNKNOWN, "unsupported_language", explanation=unknown),
                numeric_bound_witness=NumericBoundWitness(WitnessStatus.UNKNOWN, "unknown", False, False, False, False, explanation=unknown),
                framework_metadata={"language": language, "proof_adapter": "unsupported", "proof_status": "unknown"},
            ))
        return result

    @classmethod
    def _scope_nodes(cls, graph: CPGGraph, scope: str) -> List[CPGNode]:
        return sorted(
            [n for n in graph.nodes.values() if n.scope_qualname == scope],
            key=lambda n: (n.line_num, n.node_id),
        )

    @classmethod
    def _span(cls, node: CPGNode, file_path: str) -> SourceSpan:
        return SourceSpan(file_path, node.line_num, node.line_num, node.raw_code)

    @classmethod
    def _path_edges(
        cls, graph: CPGGraph, entry_id: int, target_ids: Sequence[int], scope_ids: Set[int]
    ) -> Tuple[List[int], List[CPGPathEdge]]:
        target = next((nid for nid in target_ids if nid in scope_ids), None)
        if target is None:
            return [], []
        path = graph.shortest_cfg_path(entry_id, target, allowed_nodes=scope_ids)
        if not path:
            return [], []
        path_set = set(path)
        edge_map = {(e.source_id, e.target_id, e.edge_type): e for e in graph.edges}
        result: List[CPGPathEdge] = []
        for source, target_id in zip(path, path[1:]):
            if (source, target_id, "CFG") in edge_map:
                result.append(CPGPathEdge(source, target_id, "CFG", "real CFG edge"))
        for edge in graph.edges:
            if edge.source_id in path_set and edge.target_id in path_set and edge.edge_type in {"DFG", "DOM"}:
                result.append(CPGPathEdge(edge.source_id, edge.target_id, edge.edge_type, "computed graph relation"))
        return path, result

    @classmethod
    def _base_transaction(
        cls, graph: CPGGraph, scope: str, entry_id: int, file_path: str,
        operation: BusinessOperationType, effects: List[BusinessEffect],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BusinessSecurityIRTransaction:
        nodes = cls._scope_nodes(graph, scope)
        scope_ids = {n.node_id for n in nodes}
        path, path_edges = cls._path_edges(graph, entry_id, [e.node_id for e in effects] or [n.node_id for n in nodes], scope_ids)
        spans = [cls._span(graph.nodes[nid], file_path) for nid in path if nid in graph.nodes]
        if not spans and nodes:
            spans = [cls._span(nodes[0], file_path)]
        name = scope.split(".")[-1] if scope else "<module>"
        return BusinessSecurityIRTransaction(
            transaction_id=f"{file_path}:{scope or 'module'}",
            entry_function=name,
            entry_file=file_path,
            scope_qualname=scope,
            operation=operation,
            effects=effects,
            source_spans=spans,
            cpg_path=path,
            cpg_path_edges=path_edges,
            framework_metadata={
                "language": getattr(graph, "language", "python"),
                "proof_model": "cfg_dfg_ast_v3",
                "diagnostics": list(getattr(graph, "diagnostics", [])),
                "raw_source_code": graph.raw_source_code,
                **(metadata or {}),
            },
        )

    @classmethod
    def _project_python_scope(cls, graph: CPGGraph, scope: str, entry_id: int, file_path: str) -> BusinessSecurityIRTransaction:
        nodes = cls._scope_nodes(graph, scope)
        effects = cls._python_effects(nodes, file_path)
        tx = cls._base_transaction(graph, scope, entry_id, file_path, cls._operation_for_effects(effects, nodes), effects)
        tx.authorization_witness = cls._python_auth(graph, nodes)
        tx.atomicity_witness = cls._python_atomicity(graph, nodes)
        tx.idempotency_witness = cls._python_idempotency(graph, nodes)
        tx.numeric_bound_witness = cls._python_numeric(graph, nodes)
        tx.pre_state, tx.post_state = cls._python_states(graph, nodes)
        tx.resource = effects[0].target_entity if effects else None
        tx.actor, tx.tenant = cls._actor_tenant(tx.authorization_witness)
        return tx

    @classmethod
    def _python_effects(cls, nodes: List[CPGNode], file_path: str) -> List[BusinessEffect]:
        effects: List[BusinessEffect] = []
        for node in nodes:
            anode = _node_ast(node)
            if isinstance(anode, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                target = anode.target if isinstance(anode, (ast.AnnAssign, ast.AugAssign)) else (anode.targets[0] if anode.targets else None)
                text = _unparse(target)
                attr = target.attr if isinstance(target, ast.Attribute) else ""
                effect_type = ""
                if attr in {"status", "state"}:
                    effect_type = "STATE_ASSIGN"
                elif attr in {"balance", "quota", "points", "stock", "inventory"} or isinstance(anode, ast.AugAssign):
                    effect_type = "BALANCE_DEDUCT" if attr == "balance" else "NUMERIC_MUTATION"
                if effect_type:
                    effects.append(BusinessEffect(
                        effect_type, _root_name(target) or text, attr or text,
                        _unparse(anode.value), node.node_id, node.line_num, file_path,
                    ))
            if isinstance(anode, ast.Expr):
                for call in _iter_calls(anode.value):
                    root, method = _call_root_and_method(call)
                    if method in _MUTATION_METHODS and method not in {"execute", "exec"}:
                        effects.append(BusinessEffect(
                            "DB_MUTATE", root or "database", method, _unparse(call),
                            node.node_id, node.line_num, file_path,
                        ))
        return effects

    @classmethod
    def _operation_for_effects(cls, effects: List[BusinessEffect], nodes: List[CPGNode]) -> BusinessOperationType:
        if any(e.effect_type in {"BALANCE_DEDUCT", "NUMERIC_MUTATION"} for e in effects):
            return BusinessOperationType.WITHDRAW
        if any(e.effect_type == "STATE_ASSIGN" for e in effects):
            return BusinessOperationType.STATE_TRANSITION
        if any(e.effect_type == "DB_MUTATE" for e in effects):
            return BusinessOperationType.WRITE
        if any(n.node_type in {NodeType.SINK_OPERATION, NodeType.CALL_EXPR} for n in nodes):
            return BusinessOperationType.READ
        return BusinessOperationType.UNKNOWN

    @staticmethod
    def _actor_tenant(witness: Optional[AuthorizationWitness]) -> Tuple[Optional[str], Optional[str]]:
        return (witness.actor_variable, witness.tenant_variable) if witness else (None, None)

    @classmethod
    def _python_auth(cls, graph: CPGGraph, nodes: List[CPGNode]) -> AuthorizationWitness:
        lookups: List[Tuple[CPGNode, ast.Call]] = []
        opaque = False
        for node in nodes:
            anode = _node_ast(node)
            values: List[Optional[ast.AST]] = []
            if isinstance(anode, ast.Assign):
                values.append(anode.value)
            elif isinstance(anode, ast.AnnAssign):
                values.append(anode.value)
            elif isinstance(anode, ast.AugAssign):
                values.append(anode.value)
            elif isinstance(anode, ast.Expr):
                values.append(anode.value)
            elif isinstance(anode, ast.Return):
                values.append(anode.value)
            for value in values:
                for call in _iter_calls(value):
                    root, method = _call_root_and_method(call)
                    if method in {"read_entry", "authorize", "check_access"} and root.startswith("external_"):
                        opaque = True
                        continue
                    if method in {"fetch_banner", "get_banner", "read_banner"}:
                        continue
                    if method in _LOOKUP_METHODS or any(word in method for word in ("object", "document", "resource")):
                        lookups.append((node, call))
        if not lookups:
            if opaque:
                return AuthorizationWitness(WitnessStatus.UNKNOWN, "opaque_external_authorization", explanation="Authorization delegated to an external or unresolvable service.")
            return AuthorizationWitness(WitnessStatus.NOT_APPLICABLE, "no_object_lookup")
        node, call = lookups[0]
        tenant_expr: Optional[ast.AST] = None
        for keyword in call.keywords:
            if keyword.arg in {"tenant_id", "tenant", "owner_id", "owner"}:
                tenant_expr = keyword.value
                break
        actor = _root_name(tenant_expr)
        trusted = actor.lower() in {"session_user", "current_user", "authenticated_user", "principal", "caller", "auth_user", "request_user"}
        attr = _attribute_key(tenant_expr)[1]
        bound = bool(tenant_expr is not None and trusted and attr in {"tenant_id", "tenant"})
        if tenant_expr is None:
            return AuthorizationWitness(WitnessStatus.PROVED_ABSENT, "unscoped_object_lookup", target_resource_id=_unparse(call.args[0]) if call.args else None, unscoped_lookup_detected=True, evidence_nodes=[node.node_id], explanation="Direct object lookup has no tenant or owner predicate.")
        if not bound:
            return AuthorizationWitness(WitnessStatus.PROVED_ABSENT, "untrusted_tenant_binding", actor_variable=actor or None, tenant_variable=_unparse(tenant_expr), target_resource_id=_unparse(call.args[0]) if call.args else None, unscoped_lookup_detected=True, evidence_nodes=[node.node_id], explanation="Tenant predicate is not structurally bound to a trusted session/principal parameter.")
        dfg = cls._dfg_path_to_parameter(graph, node, actor, nodes)
        sinks = [n.node_id for n in nodes if n.node_type in {NodeType.RETURN_VAL, NodeType.SINK_OPERATION} and n.node_id != node.node_id]
        dominates = all(graph.dominates(node.node_id, sink) for sink in sinks) if sinks else True
        if dfg and dominates:
            return AuthorizationWitness(WitnessStatus.PROVED_PRESENT, "session_tenant_dfg_binding", actor_variable=actor, tenant_variable=_unparse(tenant_expr), target_resource_id=_unparse(call.args[0]) if call.args else None, tenant_bound_to_actor=True, dominates_sink=True, evidence_nodes=[node.node_id], dfg_path=dfg, explanation="Tenant expression is sourced from a trusted session/principal parameter and dominates the object result use.")
        return AuthorizationWitness(WitnessStatus.PROVED_ABSENT, "missing_actor_dfg_binding", actor_variable=actor, tenant_variable=_unparse(tenant_expr), tenant_bound_to_actor=False, dominates_sink=dominates, evidence_nodes=[node.node_id], dfg_path=dfg, explanation="The tenant-shaped argument lacks a proven trusted-actor DFG path.")

    @classmethod
    def _dfg_path_to_parameter(cls, graph: CPGGraph, target: CPGNode, variable: str, nodes: List[CPGNode]) -> List[int]:
        starts = [n.node_id for n in nodes if n.node_type == NodeType.PARAMETER and n.var_defs and n.var_defs[0] == variable]
        if not starts:
            return []
        scope_ids = {n.node_id for n in nodes}
        reverse: Dict[int, List[int]] = {}
        for edge in graph.edges:
            if edge.edge_type == "DFG" and edge.source_id in scope_ids and edge.target_id in scope_ids:
                reverse.setdefault(edge.target_id, []).append(edge.source_id)
        queue: deque[Tuple[int, List[int]]] = deque([(target.node_id, [target.node_id])])
        visited: Set[int] = set()
        while queue:
            current, path = queue.popleft()
            if current in starts:
                return list(reversed(path))
            if current in visited:
                continue
            visited.add(current)
            queue.extend((prev, path + [prev]) for prev in reverse.get(current, []))
        return []

    @classmethod
    def _python_states(cls, graph: CPGGraph, nodes: List[CPGNode]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        transitions: List[Dict[str, Any]] = []
        for node in nodes:
            anode = _node_ast(node)
            if isinstance(anode, ast.Assign) and anode.targets:
                target, value = anode.targets[0], anode.value
            elif isinstance(anode, (ast.AnnAssign, ast.AugAssign)):
                target, value = anode.target, anode.value
            else:
                continue
            entity = _attribute_key(target)
            if entity[1] not in {"status", "state"}:
                continue
            target_state = _literal_string(value)
            guard_entity = ""
            expected: Optional[str] = None
            guard_id: Optional[int] = None
            enforced = False
            guard_truth = ""
            guard_dominates = False
            for gid, branch in node.control_dependencies:
                guard = graph.nodes.get(gid)
                gast = _node_ast(guard) if guard else None
                if isinstance(gast, ast.If):
                    candidate = cls._state_atom(gast.test, entity, branch)
                    if candidate is not None:
                        guard_entity = entity[0]
                        expected, guard_id, enforced, guard_truth = candidate[1], gid, True, branch
                        guard_dominates = graph.dominates(gid, node.node_id)
                        break
            if not enforced:
                for guard in nodes:
                    gast = _node_ast(guard)
                    if guard.node_type != NodeType.GUARD_COND or not isinstance(gast, ast.If):
                        continue
                    if guard.line_num >= node.line_num or not graph.dominates(guard.node_id, node.node_id):
                        continue
                    if not any(expr == entity[0] + "." + entity[1] for expr, _op, _lit, _num, _text in _compare_atoms(gast.test)):
                        continue
                    if not _block_always_terminates(gast.body):
                        continue
                    candidate = cls._state_atom(gast.test, entity, "false")
                    guard_entity, expected, guard_id = entity[0], candidate[1] if candidate else None, guard.node_id
                    guard_truth = "false_after_terminating_true"
                    enforced = candidate is not None
                    guard_dominates = graph.dominates(guard.node_id, node.node_id)
                    break
            transitions.append({
                "target_entity": entity[0] or _unparse(target),
                "target_state": target_state,
                "guard_entity": guard_entity or None,
                "expected_value": expected,
                "guard_node_id": guard_id,
                "mutation_node_id": node.node_id,
                "guard_enforced": enforced,
                "guard_truth": guard_truth,
                "guard_dominates": guard_dominates,
                "proof_supported": True,
            })
        if not transitions:
            return {}, {}
        first = transitions[0]
        return (
            {"transitions": transitions, "guard_entity": first.get("guard_entity"), "expected_value": first.get("expected_value"), "guard_node_id": first.get("guard_node_id")},
            {"transitions": transitions, "target_entity": first.get("target_entity"), "target_state": first.get("target_state"), "mutation_node_id": first.get("mutation_node_id")},
        )

    @staticmethod
    def _state_atom(test: Optional[ast.AST], entity: Tuple[str, str], branch: str) -> Optional[Tuple[str, str, bool, str]]:
        candidate = entity[0] + "." + entity[1] if entity[0] else ""
        for expr, op, literal, _number, _text in _compare_atoms(test):
            if expr != candidate:
                continue
            if op == "Eq" and branch == "true":
                return candidate, literal, True, branch
            if op == "NotEq" and branch == "false":
                return candidate, literal, True, branch
        return None

    @classmethod
    def _python_numeric(cls, graph: CPGGraph, nodes: List[CPGNode]) -> NumericBoundWitness:
        arithmetic: List[Tuple[CPGNode, Set[str]]] = []
        opaque = False
        for node in nodes:
            anode = _node_ast(node)
            if isinstance(anode, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return)):
                value = anode.value
                if isinstance(value, ast.BinOp) or isinstance(anode, ast.AugAssign):
                    names = {x for x in _expr_names(value) if cls._numeric_name(x)}
                    if names:
                        arithmetic.append((node, names))
            for call in _iter_calls(anode):
                _root, method = _call_root_and_method(call)
                if any(word in method for word in ("price", "pricing", "rate", "discount")) and method not in {"get_price", "get_catalog_price"}:
                    opaque = True
        if not arithmetic:
            if opaque:
                return NumericBoundWitness(WitnessStatus.UNKNOWN, "unknown", False, False, False, False, explanation="Financial value is delegated to an opaque external pricing/rate operation.")
            return NumericBoundWitness(WitnessStatus.NOT_APPLICABLE, "none", False, False, False, False)
        arithmetic_node, variables = arithmetic[0]
        provenance = {var: cls._python_provenance(var, nodes) for var in variables}
        price_vars = [var for var in variables if "price" in var.lower()]
        untrusted_price = [var for var in price_vars if provenance.get(var) != "server"]
        user_vars = [var for var, source in provenance.items() if source in {"user", "user_or_unknown", "unknown"}]
        flags: Dict[str, Tuple[bool, bool, Optional[int]]] = {var: (False, False, None) for var in user_vars}
        for guard in nodes:
            if guard.node_type != NodeType.GUARD_COND:
                continue
            gast = _node_ast(guard)
            if not isinstance(gast, ast.If):
                continue
            rejecting = _block_always_terminates(gast.body)
            branch = "false" if rejecting else "true"
            for var in list(flags):
                lower, upper = _numeric_condition_flags(gast.test, var, branch, rejecting)
                if graph.dominates(guard.node_id, arithmetic_node.node_id):
                    old_lower, old_upper, old_id = flags[var]
                    flags[var] = old_lower or lower, old_upper or upper, old_id or (guard.node_id if lower or upper else None)
        missing_lower = [var for var, value in flags.items() if not value[0]]
        missing_upper = [var for var, value in flags.items() if not value[1]]
        lower_ok = not missing_lower
        upper_ok = not missing_upper
        price_ok = not untrusted_price
        dominates = any(value[2] is not None for value in flags.values()) if flags else False
        status = WitnessStatus.PROVED_PRESENT if lower_ok and upper_ok and price_ok and dominates else WitnessStatus.PROVED_ABSENT
        guard_id = next((value[2] for value in flags.values() if value[2] is not None), None)
        return NumericBoundWitness(
            status,
            next(iter(variables), "unknown"),
            lower_ok,
            upper_ok,
            price_ok,
            dominates,
            guard_node_id=guard_id,
            arithmetic_node_id=arithmetic_node.node_id,
            evidence_nodes=[arithmetic_node.node_id] + ([guard_id] if guard_id else []),
            checked_variables=sorted(variables),
            missing_lower_bounds=sorted(missing_lower),
            missing_upper_bounds=sorted(missing_upper),
            untrusted_price_variables=sorted(untrusted_price),
            source_provenance=provenance,
            explanation="Numeric proof is complete." if status == WitnessStatus.PROVED_PRESENT else "Numeric proof failed: missing strict lower/upper bound, non-dominating guard, or untrusted price provenance.",
        )

    @staticmethod
    def _numeric_name(name: str) -> bool:
        return any(word in name.lower() for word in ("price", "amount", "qty", "quantity", "count", "fee", "total", "balance", "stock", "points", "rate"))

    @classmethod
    def _python_provenance(cls, variable: str, nodes: List[CPGNode]) -> str:
        root = variable.split(".", 1)[0]
        if root.lower() in {"request", "req", "raw", "input", "user_input"}:
            return "user"
        if any(n.node_type == NodeType.PARAMETER and n.var_defs and n.var_defs[0] == root for n in nodes):
            return "user_or_unknown"
        for node in nodes:
            anode = _node_ast(node)
            if not isinstance(anode, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                continue
            defs = [_unparse(t) for t in anode.targets] if isinstance(anode, ast.Assign) else [_unparse(anode.target)]
            if variable not in defs and root not in defs:
                continue
            for call in _iter_calls(anode.value):
                name = _call_name(call).lower()
                if any(word in name for word in _SERVER_PRICE_WORDS) and any(word in name for word in ("get", "find", "fetch", "load", "price", "catalog", "query")):
                    return "server"
            if isinstance(anode.value, ast.Constant):
                return "constant"
        if "." in variable and any(n.node_type == NodeType.PARAMETER and n.var_defs and n.var_defs[0] == root for n in nodes):
            return "user"
        return "unknown"

    @classmethod
    def _python_atomicity(cls, graph: CPGGraph, nodes: List[CPGNode]) -> AtomicityWitness:
        mutations = [n for n in nodes if any(e.effect_type in {"BALANCE_DEDUCT", "NUMERIC_MUTATION", "DB_MUTATE"} for e in cls._python_effects([n], graph.file_path))]
        if not mutations:
            return AtomicityWitness(WitnessStatus.NOT_APPLICABLE, "no_shared_mutation")
        protected = [n for n in mutations if n.lock_context_ids and all(graph.dominates(lock_id, n.node_id) for lock_id in n.lock_context_ids)]
        if len(protected) == len(mutations):
            lock_id = protected[0].lock_context_ids[-1]
            lock = graph.nodes.get(lock_id)
            return AtomicityWitness(WitnessStatus.PROVED_PRESENT, "dominating_with_lock", lock_target=lock.raw_code if lock else None, lock_node_id=lock_id, mutation_node_id=mutations[0].node_id, dominates_critical_section=True, evidence_nodes=[lock_id] + [n.node_id for n in mutations], protected_mutation_ids=[n.node_id for n in mutations], explanation="Every shared mutation is lexically inside the same parsed lock/transaction context.")
        scope_ids = {n.node_id for n in nodes}
        acquires: Dict[str, CPGNode] = {}
        releases: Dict[str, CPGNode] = {}
        for node in nodes:
            for call in _iter_calls(_node_ast(node)):
                name = _call_name(call)
                method = name.rsplit(".", 1)[-1].lower() if name else ""
                receiver = name.rsplit(".", 1)[0] if "." in name else ""
                if method in {"acquire", "lock"}:
                    acquires[receiver] = node
                elif method in {"release", "unlock"}:
                    releases[receiver] = node
        for receiver, acquire in acquires.items():
            release = releases.get(receiver)
            if release and all(graph.dominates(acquire.node_id, n.node_id) and graph.postdominates(release.node_id, n.node_id, allowed_nodes=scope_ids) for n in mutations):
                return AtomicityWitness(WitnessStatus.PROVED_PRESENT, "explicit_acquire_release", lock_target=receiver, lock_node_id=acquire.node_id, release_node_id=release.node_id, mutation_node_id=mutations[0].node_id, dominates_critical_section=True, evidence_nodes=[acquire.node_id, release.node_id] + [n.node_id for n in mutations], protected_mutation_ids=[n.node_id for n in mutations], explanation="Explicit acquire/release calls enclose every mutation on the real CFG.")
        return AtomicityWitness(WitnessStatus.PROVED_ABSENT, "mutation_outside_exclusive_region", mutation_node_id=mutations[0].node_id, lock_released_before_mutation=bool(acquires or releases), evidence_nodes=[n.node_id for n in mutations], explanation="Shared mutation is not dominated by a real lock/transaction region that remains active through the mutation.")

    @classmethod
    def _python_idempotency(cls, graph: CPGGraph, nodes: List[CPGNode]) -> IdempotencyWitness:
        mutations = [n for n in nodes if any(e.effect_type in {"BALANCE_DEDUCT", "NUMERIC_MUTATION", "DB_MUTATE"} for e in cls._python_effects([n], graph.file_path))]
        if not mutations:
            return IdempotencyWitness(WitnessStatus.NOT_APPLICABLE, "no_shared_mutation")
        params = {n.var_defs[0] for n in nodes if n.node_type == NodeType.PARAMETER and n.var_defs}
        key = next((p for p in params if any(x in p.lower() for x in ("idempot", "request_key", "nonce", "dedup"))), None)
        lookup = registration = branch = None
        duplicate_terminates = False
        for node in nodes:
            anode = _node_ast(node)
            for call in _iter_calls(anode):
                _root, method = _call_root_and_method(call)
                if method in _IDEMPOTENCY_LOOKUP_METHODS and (key is None or key in _expr_names(call)):
                    lookup = lookup or node
                if method in _ATOMIC_REGISTRATION_METHODS and (key is None or key in _expr_names(call)):
                    registration = registration or node
            if isinstance(anode, ast.If) and (key is None or key in _expr_names(anode.test)):
                branch = branch or node
                duplicate_terminates = _block_always_terminates(anode.body)
        if key and lookup and branch and registration and duplicate_terminates:
            dominates = all(graph.dominates(registration.node_id, n.node_id) for n in mutations)
            if dominates:
                return IdempotencyWitness(WitnessStatus.PROVED_PRESENT, "query_branch_atomic_registration", key_variable=key, lookup_node_id=lookup.node_id, branch_node_id=branch.node_id, mutation_node_id=mutations[0].node_id, has_lookup_and_branch=True, dominates_mutation=True, evidence_nodes=[lookup.node_id, branch.node_id, registration.node_id] + [n.node_id for n in mutations], registration_node_id=registration.node_id, duplicate_branch_terminates=True, registration_is_atomic=True, explanation="Idempotency lookup, terminating duplicate branch, and atomic registration dominate the mutation.")
        if key or lookup or registration or branch:
            return IdempotencyWitness(WitnessStatus.PROVED_ABSENT, "incomplete_idempotency_protocol", key_variable=key, lookup_node_id=lookup.node_id if lookup else None, branch_node_id=branch.node_id if branch else None, mutation_node_id=mutations[0].node_id, has_lookup_and_branch=bool(lookup and branch), dominates_mutation=bool(registration and all(graph.dominates(registration.node_id, n.node_id) for n in mutations)), evidence_nodes=[n.node_id for n in (lookup, branch, registration) if n], registration_node_id=registration.node_id if registration else None, duplicate_branch_terminates=duplicate_terminates, explanation="Idempotency-shaped code lacks a complete terminating duplicate path and atomic registration.")
        return IdempotencyWitness(WitnessStatus.NOT_APPLICABLE, "no_idempotency_key")

    @classmethod
    def _project_javascript_scope(cls, graph: CPGGraph, scope: str, entry_id: int, file_path: str) -> BusinessSecurityIRTransaction:
        nodes = cls._scope_nodes(graph, scope)
        effects: List[BusinessEffect] = []
        for node in nodes:
            fact = getattr(node, "semantic_fact", {}) or {}
            if fact.get("effect_type"):
                effects.append(BusinessEffect(str(fact["effect_type"]), str(fact.get("target_entity", "unknown")), str(fact.get("target_field", "")), node.raw_code, node.node_id, node.line_num, file_path))
        tx = cls._base_transaction(graph, scope, entry_id, file_path, cls._operation_for_effects(effects, nodes), effects, {"proof_adapter": "javascript_structural"})
        tx.authorization_witness = cls._javascript_auth(graph, nodes)
        tx.atomicity_witness = cls._javascript_atomicity(graph, nodes)
        tx.idempotency_witness = cls._javascript_idempotency(graph, nodes)
        tx.numeric_bound_witness = cls._javascript_numeric(graph, nodes)
        tx.pre_state, tx.post_state = cls._javascript_states(nodes)
        tx.resource = effects[0].target_entity if effects else None
        tx.actor, tx.tenant = cls._actor_tenant(tx.authorization_witness)
        return tx

    @classmethod
    def _javascript_auth(cls, graph: CPGGraph, nodes: List[CPGNode]) -> AuthorizationWitness:
        candidates = [n for n in nodes if (getattr(n, "semantic_fact", {}) or {}).get("kind") == "object_lookup"]
        if not candidates:
            return AuthorizationWitness(WitnessStatus.NOT_APPLICABLE, "no_object_lookup")
        node, fact = candidates[0], candidates[0].semantic_fact
        if fact.get("opaque"):
            return AuthorizationWitness(WitnessStatus.UNKNOWN, "opaque_external_authorization", explanation="JavaScript authorization source is opaque.")
        actor = str(fact.get("actor_root") or "")
        tenant = str(fact.get("tenant_expression") or "")
        normalized_actor = actor.lower().replace("_", "")
        trusted = normalized_actor in {"sessionuser", "currentuser", "authenticateduser", "principal", "caller", "authuser", "requestuser", "ctx", "context"}
        dfg = cls._generic_dfg_path_to_parameter(graph, node, actor, nodes)
        safe = bool(tenant and fact.get("tenant_bound") and trusted and dfg and fact.get("guard_dominates", True))
        return AuthorizationWitness(WitnessStatus.PROVED_PRESENT if safe else WitnessStatus.PROVED_ABSENT, "session_tenant_dfg_binding" if safe else "untrusted_tenant_binding", actor_variable=actor or None, tenant_variable=tenant or None, tenant_bound_to_actor=safe, dominates_sink=bool(fact.get("guard_dominates", False)), evidence_nodes=[node.node_id], dfg_path=dfg, explanation="JavaScript tenant binding is structurally traced through the CPG." if safe else "JavaScript tenant binding lacks trusted actor DFG proof.")

    @classmethod
    def _generic_dfg_path_to_parameter(cls, graph: CPGGraph, target: CPGNode, variable: str, nodes: List[CPGNode]) -> List[int]:
        roots = {variable, variable.split(".", 1)[0]}
        starts = [n.node_id for n in nodes if n.node_type == NodeType.PARAMETER and n.var_defs and n.var_defs[0] in roots]
        if not starts:
            return []
        scope_ids = {n.node_id for n in nodes}
        reverse: Dict[int, List[int]] = {}
        for edge in graph.edges:
            if edge.edge_type == "DFG" and edge.source_id in scope_ids and edge.target_id in scope_ids:
                reverse.setdefault(edge.target_id, []).append(edge.source_id)
        queue: deque[Tuple[int, List[int]]] = deque([(target.node_id, [target.node_id])])
        visited: Set[int] = set()
        while queue:
            current, path = queue.popleft()
            if current in starts:
                return list(reversed(path))
            if current in visited:
                continue
            visited.add(current)
            queue.extend((prev, path + [prev]) for prev in reverse.get(current, []))
        return []

    @classmethod
    def _javascript_atomicity(cls, graph: CPGGraph, nodes: List[CPGNode]) -> AtomicityWitness:
        mutations = [n for n in nodes if (n.semantic_fact or {}).get("effect_type") in {"BALANCE_DEDUCT", "NUMERIC_MUTATION", "DB_MUTATE"}]
        if not mutations:
            return AtomicityWitness(WitnessStatus.NOT_APPLICABLE, "no_shared_mutation")
        valid = [n for n in mutations if (n.semantic_fact or {}).get("lock_context_proven")]
        if len(valid) == len(mutations):
            lock_id = (valid[0].semantic_fact or {}).get("lock_node_id")
            return AtomicityWitness(WitnessStatus.PROVED_PRESENT, "transaction_callback_or_exclusive_lock", lock_node_id=lock_id, mutation_node_id=mutations[0].node_id, dominates_critical_section=True, protected_mutation_ids=[n.node_id for n in mutations], evidence_nodes=[n.node_id for n in mutations] + ([lock_id] if lock_id else []), explanation="Every JavaScript mutation is inside the parsed transaction/lock callback.")
        return AtomicityWitness(WitnessStatus.PROVED_ABSENT, "mutation_outside_exclusive_region", mutation_node_id=mutations[0].node_id, evidence_nodes=[n.node_id for n in mutations], explanation="JavaScript mutation is not proven to be inside an exclusive transaction callback.")

    @classmethod
    def _javascript_idempotency(cls, graph: CPGGraph, nodes: List[CPGNode]) -> IdempotencyWitness:
        mutations = [n for n in nodes if (n.semantic_fact or {}).get("effect_type") in {"BALANCE_DEDUCT", "NUMERIC_MUTATION", "DB_MUTATE"}]
        if not mutations:
            return IdempotencyWitness(WitnessStatus.NOT_APPLICABLE, "no_shared_mutation")
        fact = next((n.semantic_fact for n in nodes if (n.semantic_fact or {}).get("kind") == "idempotency"), {})
        if fact.get("complete") and all(graph.dominates(fact["registration_node_id"], n.node_id) for n in mutations):
            return IdempotencyWitness(WitnessStatus.PROVED_PRESENT, "query_branch_atomic_registration", key_variable=fact.get("key_variable"), lookup_node_id=fact.get("lookup_node_id"), branch_node_id=fact.get("branch_node_id"), registration_node_id=fact.get("registration_node_id"), mutation_node_id=mutations[0].node_id, has_lookup_and_branch=True, dominates_mutation=True, duplicate_branch_terminates=True, registration_is_atomic=True, evidence_nodes=[x for x in (fact.get("lookup_node_id"), fact.get("branch_node_id"), fact.get("registration_node_id")) if x], explanation="JavaScript idempotency protocol is structurally complete and dominates mutations.")
        return IdempotencyWitness(WitnessStatus.PROVED_ABSENT, "incomplete_idempotency_protocol", mutation_node_id=mutations[0].node_id, explanation="No complete JavaScript idempotency registration proof.")

    @classmethod
    def _javascript_numeric(cls, graph: CPGGraph, nodes: List[CPGNode]) -> NumericBoundWitness:
        facts = [n.semantic_fact for n in nodes if (n.semantic_fact or {}).get("kind") == "numeric_arithmetic"]
        if not facts:
            return NumericBoundWitness(WitnessStatus.NOT_APPLICABLE, "none", False, False, False, False)
        fact = facts[0]
        safe = bool(fact.get("lower_bound") and fact.get("upper_bound") and fact.get("server_price") and fact.get("dominates"))
        return NumericBoundWitness(WitnessStatus.PROVED_PRESENT if safe else WitnessStatus.PROVED_ABSENT, str(fact.get("variable", "unknown")), bool(fact.get("lower_bound")), bool(fact.get("upper_bound")), bool(fact.get("server_price")), bool(fact.get("dominates")), guard_node_id=fact.get("guard_node_id"), arithmetic_node_id=fact.get("arithmetic_node_id"), evidence_nodes=[x for x in (fact.get("guard_node_id"), fact.get("arithmetic_node_id")) if x], checked_variables=list(fact.get("checked_variables", [])), missing_lower_bounds=list(fact.get("missing_lower_bounds", [])), missing_upper_bounds=list(fact.get("missing_upper_bounds", [])), untrusted_price_variables=list(fact.get("untrusted_price_variables", [])), source_provenance=dict(fact.get("source_provenance", {})), explanation="JavaScript numeric proof is complete." if safe else "JavaScript numeric proof is incomplete.")

    @staticmethod
    def _javascript_states(nodes: List[CPGNode]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        transitions = [n.semantic_fact for n in nodes if (n.semantic_fact or {}).get("kind") == "state_transition"]
        if not transitions:
            return {}, {}
        first = transitions[0]
        return {"transitions": transitions, **first}, {"transitions": transitions, **first}


class CrossFileBSIRComposer:
    """Composes cross-file call chains in a GlobalCPGGraph into unified BSIR transactions."""

    @classmethod
    def compose(cls, global_graph: Any) -> List[BusinessSecurityIRTransaction]:
        # 1. Project base intra-procedural transactions
        intra_txs: List[BusinessSecurityIRTransaction] = []
        scope_to_tx: Dict[Tuple[str, str], BusinessSecurityIRTransaction] = {}
        for path, subgraph in getattr(global_graph, "file_subgraphs", {}).items():
            tx_list = BSIRProjector.project_from_cpg(subgraph, file_path=path)
            intra_txs.extend(tx_list)
            for tx in tx_list:
                scope_to_tx[(tx.entry_file, tx.scope_qualname)] = tx

        # 2. Extract valid inter-procedural call edges
        call_edges = getattr(global_graph, "call_edges", [])
        global_nodes = getattr(global_graph, "global_nodes", {})
        if not call_edges or not global_nodes:
            return intra_txs

        call_adj: Dict[Tuple[str, str], List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]]] = {}
        in_degree: Dict[Tuple[str, str], int] = {}
        for scope_key in scope_to_tx:
            in_degree.setdefault(scope_key, 0)
            call_adj.setdefault(scope_key, [])

        for edge in call_edges:
            if edge.caller_file == edge.callee_file and edge.caller_node_id == edge.callee_function_node_id:
                continue
            caller_node = global_nodes.get(edge.caller_node_id)
            callee_node = global_nodes.get(edge.callee_function_node_id)
            if not caller_node or not callee_node:
                continue
            caller_scope = (caller_node.file_path, caller_node.scope_qualname)
            callee_scope = (callee_node.file_path, callee_node.scope_qualname)
            if caller_scope == callee_scope:
                continue

            call_adj.setdefault(caller_scope, []).append((caller_node, callee_scope, callee_node, edge.call_expression))
            in_degree[callee_scope] = in_degree.get(callee_scope, 0) + 1

        has_cross_edges = any(len(edges) > 0 for edges in call_adj.values())
        if not has_cross_edges:
            return intra_txs

        # 3. Identify entry points (in_degree == 0, or roots with outgoing calls)
        entry_scopes: List[Tuple[str, str]] = []
        for scope, indeg in in_degree.items():
            if indeg == 0:
                entry_scopes.append(scope)

        if not entry_scopes:
            entry_scopes = list(scope_to_tx.keys())

        # 4. Compose end-to-end transactions for each entry scope
        composed_txs: List[BusinessSecurityIRTransaction] = []
        visited_scopes_global: Set[Tuple[str, str]] = set()

        for entry_scope in entry_scopes:
            entry_tx = scope_to_tx.get(entry_scope)
            if not entry_tx:
                continue
            outgoing = call_adj.get(entry_scope, [])
            if not outgoing:
                composed_txs.append(entry_tx)
                visited_scopes_global.add(entry_scope)
                continue

            # Trace reachable call chain via BFS
            call_tree_nodes: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]] = []
            visited_in_chain: Set[Tuple[str, str]] = {entry_scope}
            queue = list(outgoing)
            while queue:
                item = queue.pop(0)
                caller_n, callee_s, callee_n, expr = item
                call_tree_nodes.append(item)
                visited_in_chain.add(callee_s)
                visited_scopes_global.add(callee_s)
                for next_edge in call_adj.get(callee_s, []):
                    if next_edge[1] not in visited_in_chain:
                        queue.append(next_edge)

            visited_scopes_global.add(entry_scope)

            merged_tx = cls._compose_chain(global_graph, entry_tx, call_tree_nodes, scope_to_tx)
            composed_txs.append(merged_tx)

        for scope_key, tx in scope_to_tx.items():
            if scope_key not in visited_scopes_global:
                composed_txs.append(tx)

        return composed_txs

    @classmethod
    def _compose_chain(
        cls,
        global_graph: Any,
        entry_tx: BusinessSecurityIRTransaction,
        call_tree_edges: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]],
        scope_to_tx: Dict[Tuple[str, str], BusinessSecurityIRTransaction],
    ) -> BusinessSecurityIRTransaction:
        chain_txs = [entry_tx]
        for _, callee_s, _, _ in call_tree_edges:
            ctx = scope_to_tx.get(callee_s)
            if ctx and ctx not in chain_txs:
                chain_txs.append(ctx)

        all_effects: List[BusinessEffect] = []
        for tx in chain_txs:
            all_effects.extend(tx.effects)

        if any(e.effect_type in {"BALANCE_DEDUCT", "NUMERIC_MUTATION"} for e in all_effects):
            comp_op = BusinessOperationType.WITHDRAW
        elif any(e.effect_type == "STATE_ASSIGN" for e in all_effects):
            comp_op = BusinessOperationType.STATE_TRANSITION
        elif any(e.effect_type == "DB_MUTATE" for e in all_effects):
            comp_op = BusinessOperationType.WRITE
        elif any(tx.operation == BusinessOperationType.READ for tx in chain_txs):
            comp_op = BusinessOperationType.READ
        else:
            comp_op = entry_tx.operation

        all_spans: List[SourceSpan] = []
        for tx in chain_txs:
            for s in tx.source_spans:
                if s not in all_spans:
                    all_spans.append(s)

        all_cpg_path: List[int] = list(entry_tx.cpg_path)
        all_path_edges: List[CPGPathEdge] = list(entry_tx.cpg_path_edges)

        for caller_n, callee_s, callee_n, call_expr in call_tree_edges:
            all_path_edges.append(CPGPathEdge(
                source_node=caller_n.node_id,
                target_node=callee_n.node_id,
                edge_type="CALL",
                detail=f"cross_file_call: {call_expr}",
            ))
            ctx = scope_to_tx.get(callee_s)
            if ctx:
                for nid in ctx.cpg_path:
                    if nid not in all_cpg_path:
                        all_cpg_path.append(nid)
                for edge in ctx.cpg_path_edges:
                    if edge not in all_path_edges:
                        all_path_edges.append(edge)

        atom_witness = cls._compose_atomicity(global_graph, entry_tx, call_tree_edges, chain_txs, all_effects)
        idemp_witness = cls._compose_idempotency(entry_tx, chain_txs)
        auth_witness = cls._compose_authz(global_graph, entry_tx, call_tree_edges, chain_txs)
        pre_state, post_state = cls._compose_states(global_graph, entry_tx, call_tree_edges, chain_txs, all_effects)
        num_witness = cls._compose_numeric(global_graph, entry_tx, call_tree_edges, chain_txs, all_effects)

        target_resource = all_effects[0].target_entity if all_effects else entry_tx.resource
        actor, tenant = (auth_witness.actor_variable, auth_witness.tenant_variable) if auth_witness else (None, None)

        last_file = chain_txs[-1].entry_file if chain_txs else entry_tx.entry_file
        last_scope = chain_txs[-1].scope_qualname if chain_txs else entry_tx.scope_qualname

        return BusinessSecurityIRTransaction(
            transaction_id=f"cross:{entry_tx.entry_file}:{entry_tx.scope_qualname}->{last_file}:{last_scope}",
            entry_function=entry_tx.entry_function,
            entry_file=entry_tx.entry_file,
            scope_qualname=entry_tx.scope_qualname,
            operation=comp_op,
            actor=actor,
            tenant=tenant,
            resource=target_resource,
            pre_state=pre_state,
            post_state=post_state,
            authorization_witness=auth_witness,
            atomicity_witness=atom_witness,
            idempotency_witness=idemp_witness,
            numeric_bound_witness=num_witness,
            effects=all_effects,
            source_spans=all_spans,
            cpg_path=all_cpg_path,
            cpg_path_edges=all_path_edges,
            framework_metadata={
                "cross_file": True,
                "call_depth": len(chain_txs) - 1,
                "call_chain": [f"{tx.entry_file}:{tx.scope_qualname}" for tx in chain_txs],
                "language": entry_tx.framework_metadata.get("language", "python"),
                "proof_model": "cross_file_cfg_dfg_dominance_v3",
            },
        )

    @staticmethod
    def _function_parameters(function_node: CPGNode) -> List[str]:
        """Return Python function parameters in call-binding order.

        Cross-file proof is currently enabled only for the Python adapter.  A
        missing or non-Python AST is deliberately represented by an empty list
        instead of guessing a positional mapping.
        """
        anode = _node_ast(function_node)
        if not isinstance(anode, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return []
        args = anode.args
        if args.vararg is not None or args.kwarg is not None:
            return []
        params = list(getattr(args, "posonlyargs", [])) + list(args.args) + list(args.kwonlyargs)
        return [arg.arg for arg in params]

    @staticmethod
    def _call_ast(caller_node: CPGNode, call_expression: str) -> Optional[ast.Call]:
        """Find the parsed call represented by an inter-procedural edge."""
        anode = _node_ast(caller_node)
        if anode is None:
            return None
        expected = (call_expression or "").replace(" ", "")
        expected_method = expected.rsplit(".", 1)[-1].split("(", 1)[0]
        candidates = [child for child in ast.walk(anode) if isinstance(child, ast.Call)]
        exact = []
        for call in candidates:
            name = _call_name(call).replace(" ", "")
            if name == expected:
                exact.append(call)
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            return None
        method_matches = []
        for call in candidates:
            name = _call_name(call).replace(" ", "")
            if name.rsplit(".", 1)[-1].split("(", 1)[0] == expected_method and call.args:
                method_matches.append(call)
        if len(method_matches) == 1:
            return method_matches[0]
        return None

    @classmethod
    def _edge_parameter_bindings(
        cls,
        caller_node: CPGNode,
        callee_node: CPGNode,
        call_expression: str,
    ) -> Dict[str, str]:
        """Map callee parameters to actual caller expressions.

        The old composer inferred trust from names at the entry point.  This
        helper makes the missing inter-procedural fact explicit: if the call or
        function signature cannot be parsed, no binding is returned and a safe
        cross-file proof is not allowed.
        """
        call = cls._call_ast(caller_node, call_expression)
        params = cls._function_parameters(callee_node)
        if call is None or not params or len(call.args) > len(params):
            return {}
        if any(keyword.arg is None for keyword in call.keywords):
            return {}

        # Bound methods receive no explicit ``self``/``cls`` argument in a
        # Python call expression.
        if params and params[0] in {"self", "cls"} and "." in (callee_node.scope_qualname or ""):
            params = params[1:]

        result: Dict[str, str] = {}
        for index, argument in enumerate(call.args):
            if index >= len(params):
                break
            result[params[index]] = _unparse(argument)
        for keyword in call.keywords:
            if keyword.arg and keyword.arg in params:
                result[keyword.arg] = _unparse(keyword.value)
        return result

    @staticmethod
    def _translate_expression(expression: str, bindings: Dict[str, str]) -> str:
        """Translate a root variable through one lexical call boundary."""
        if not expression:
            return ""
        if expression in bindings:
            return bindings[expression]
        root, separator, suffix = expression.partition(".")
        if root in bindings:
            return bindings[root] + (separator + suffix if separator else "")
        return expression

    @classmethod
    def _scope_bindings(
        cls,
        global_graph: Any,
        entry_scope: Tuple[str, str],
        entry_tx: BusinessSecurityIRTransaction,
        call_tree_edges: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]],
    ) -> Dict[Tuple[str, str], Dict[str, str]]:
        """Build parameter bindings from an entry scope through the call tree."""
        bindings: Dict[Tuple[str, str], Dict[str, str]] = {entry_scope: {}}
        ambiguous_scopes: Set[Tuple[str, str]] = set()
        entry_graph = getattr(global_graph, "file_subgraphs", {}).get(entry_tx.entry_file)
        if entry_graph is not None:
            entry_id = entry_graph.function_nodes.get(entry_scope[1])
            entry_function = entry_graph.nodes.get(entry_id) if entry_id is not None else None
            if entry_function is not None:
                bindings[entry_scope] = {
                    parameter: parameter
                    for parameter in cls._function_parameters(entry_function)
                }

        for caller_node, callee_scope, callee_node, call_expression in call_tree_edges:
            if callee_scope in ambiguous_scopes:
                continue
            caller_scope = (caller_node.file_path, caller_node.scope_qualname)
            parent_bindings = bindings.get(caller_scope, {})
            edge_bindings = cls._edge_parameter_bindings(caller_node, callee_node, call_expression)
            if not edge_bindings:
                continue
            translated = {
                parameter: cls._translate_expression(argument, parent_bindings)
                for parameter, argument in edge_bindings.items()
            }
            if callee_scope in bindings and bindings[callee_scope] != translated:
                # Multiple reachable callers with different arguments cannot
                # share one sound entry-to-callee provenance map.
                bindings[callee_scope] = {}
                ambiguous_scopes.add(callee_scope)
            else:
                bindings[callee_scope] = translated
        return bindings

    @classmethod
    def _scope_parent_edges(
        cls,
        call_tree_edges: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]],
    ) -> Dict[Tuple[str, str], Optional[Tuple[Tuple[str, str], CPGNode, CPGNode, str]]]:
        """Return one deterministic parent edge for each reachable callee."""
        result: Dict[Tuple[str, str], Optional[Tuple[Tuple[str, str], CPGNode, CPGNode, str]]] = {}
        for caller_node, callee_scope, callee_node, call_expression in call_tree_edges:
            candidate = ((caller_node.file_path, caller_node.scope_qualname), caller_node, callee_node, call_expression)
            if callee_scope not in result:
                result[callee_scope] = candidate
            elif result[callee_scope] != candidate:
                # A shared callee is reachable through multiple callers.  A
                # single chosen parent could turn one safe path into a false
                # project-wide proof, so mark the binding ambiguous.
                result[callee_scope] = None
        return result

    @classmethod
    def _translate_to_ancestor(
        cls,
        expression: str,
        source_scope: Tuple[str, str],
        ancestor_scope: Tuple[str, str],
        parent_edges: Dict[Tuple[str, str], Optional[Tuple[Tuple[str, str], CPGNode, CPGNode, str]]],
    ) -> Optional[Tuple[str, CPGNode]]:
        """Translate a callee expression to an ancestor and return its call node."""
        current_scope = source_scope
        current_expression = expression
        last_call_node: Optional[CPGNode] = None
        visited: Set[Tuple[str, str]] = set()
        while current_scope != ancestor_scope:
            if current_scope in visited or current_scope not in parent_edges or parent_edges[current_scope] is None:
                return None
            visited.add(current_scope)
            parent_scope, caller_node, callee_node, call_expression = parent_edges[current_scope]  # type: ignore[misc]
            edge_bindings = cls._edge_parameter_bindings(caller_node, callee_node, call_expression)
            if not edge_bindings:
                return None
            current_expression = cls._translate_expression(current_expression, edge_bindings)
            current_scope = parent_scope
            last_call_node = caller_node
        return current_expression, last_call_node

    @staticmethod
    def _entry_parameter_names(entry_tx: BusinessSecurityIRTransaction, call_tree_edges: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]]) -> Set[str]:
        """Extract entry parameters from the function definition represented by the call tree."""
        for caller_node, _callee_scope, _callee_node, _call_expression in call_tree_edges:
            if caller_node.file_path != entry_tx.entry_file or caller_node.scope_qualname != entry_tx.scope_qualname:
                continue
            anode = _node_ast(caller_node)
            if isinstance(anode, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return {arg.arg for arg in anode.args.args}
        return set()

    @staticmethod
    def _state_guard_for_call(
        graph: CPGGraph,
        target_expression: str,
        target_field: str,
        call_node: CPGNode,
    ) -> Optional[Tuple[int, str]]:
        """Find a structural, enforcing state guard that dominates a call."""
        root = target_expression
        if not root or not target_field:
            return None
        entity = (root, target_field)
        for guard_id in graph.guard_nodes:
            guard = graph.nodes.get(guard_id)
            if not guard or not graph.dominates(guard_id, call_node.node_id):
                continue
            gast = _node_ast(guard)
            if not isinstance(gast, ast.If):
                continue
            for dependency_id, branch in call_node.control_dependencies:
                if dependency_id != guard_id:
                    continue
                atom = BSIRProjector._state_atom(gast.test, entity, branch)
                if atom is not None:
                    return guard_id, atom[1]
            if _block_always_terminates(gast.body):
                atom = BSIRProjector._state_atom(gast.test, entity, "false")
                if atom is not None:
                    return guard_id, atom[1]
            if gast.orelse and _block_always_terminates(gast.orelse):
                atom = BSIRProjector._state_atom(gast.test, entity, "true")
                if atom is not None:
                    return guard_id, atom[1]
        return None

    @staticmethod
    def _numeric_guard_for_call(
        graph: CPGGraph,
        variable: str,
        call_node: CPGNode,
    ) -> Tuple[bool, bool, List[int]]:
        """Find strict rejecting bounds for the exact call argument variable."""
        lower = False
        upper = False
        evidence: List[int] = []
        if not variable:
            return lower, upper, evidence
        for guard_id in graph.guard_nodes:
            guard = graph.nodes.get(guard_id)
            gast = _node_ast(guard) if guard else None
            if not guard or not isinstance(gast, ast.If) or not graph.dominates(guard_id, call_node.node_id):
                continue
            if not _block_always_terminates(gast.body):
                continue
            l_ok, u_ok = _numeric_condition_flags(gast.test, variable, "false", True)
            if l_ok or u_ok:
                lower = lower or l_ok
                upper = upper or u_ok
                evidence.append(guard_id)
        return lower, upper, evidence

    @classmethod
    def _compose_atomicity(
        cls,
        global_graph: Any,
        entry_tx: BusinessSecurityIRTransaction,
        call_tree_edges: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]],
        chain_txs: List[BusinessSecurityIRTransaction],
        all_effects: List[BusinessEffect],
    ) -> AtomicityWitness:
        has_mutation = any(e.effect_type in {"BALANCE_DEDUCT", "NUMERIC_MUTATION", "DB_MUTATE"} for e in all_effects)
        if not has_mutation:
            return AtomicityWitness(WitnessStatus.NOT_APPLICABLE, "none", False, False)

        caller_graph = global_graph.file_subgraphs.get(entry_tx.entry_file)
        root_edges = [
            item for item in call_tree_edges
            if item[0].file_path == entry_tx.entry_file
            and item[0].scope_qualname == entry_tx.scope_qualname
        ]

        # A caller lock is evidence for the entire synchronous call tree only
        # when every root-level call that can reach a mutation is lexically
        # inside a real parsed lock context.  Looking only at the first call
        # allowed a later unlocked call to be hidden by an earlier safe call.
        covered_root_edges: List[Tuple[CPGNode, int]] = []
        if caller_graph and root_edges:
            for caller_node, _callee_scope, _callee_node, _call_expression in root_edges:
                lock_ids = [
                    lock_id for lock_id in caller_node.lock_context_ids
                    if lock_id in caller_graph.nodes and caller_graph.dominates(lock_id, caller_node.node_id)
                ]
                if lock_ids:
                    covered_root_edges.append((caller_node, lock_ids[-1]))

        if root_edges and len(covered_root_edges) == len(root_edges):
            lock_ids = list(dict.fromkeys(lock_id for _node, lock_id in covered_root_edges))
            mut_nid = all_effects[0].node_id if all_effects else None
            mut_ids = [e.node_id for e in all_effects]
            return AtomicityWitness(
                status=WitnessStatus.PROVED_PRESENT,
                mechanism="cross_file_enclosing_lock",
                dominates_critical_section=True,
                lock_node_id=lock_ids[0] if lock_ids else None,
                mutation_node_id=mut_nid,
                protected_mutation_ids=mut_ids,
                evidence_nodes=lock_ids + [node.node_id for node, _lock_id in covered_root_edges] + ([mut_nid] if mut_nid else []),
                explanation="Every root cross-file call reaching a mutation is enclosed by a real caller lock context."
            )

        # A downstream transaction can independently protect every mutation.
        mutation_txs = [
            tx for tx in chain_txs
            if any(e.effect_type in {"BALANCE_DEDUCT", "NUMERIC_MUTATION", "DB_MUTATE"} for e in tx.effects)
        ]
        if mutation_txs and all(
            tx.atomicity_witness
            and tx.atomicity_witness.status == WitnessStatus.PROVED_PRESENT
            and tx.atomicity_witness.dominates_critical_section
            for tx in mutation_txs
        ):
            return mutation_txs[0].atomicity_witness

        released_lock = bool(
            caller_graph
            and caller_graph.lock_nodes
            and root_edges
            and len(covered_root_edges) < len(root_edges)
        )
        return AtomicityWitness(
            status=WitnessStatus.PROVED_ABSENT,
            mechanism="lock_released_before_call" if released_lock else "unlocked_mutation",
            lock_released_before_mutation=released_lock,
            dominates_critical_section=False,
            mutation_node_id=all_effects[0].node_id if all_effects else None,
            protected_mutation_ids=[],
            explanation=(
                "At least one root cross-file call reaching a mutation is outside the caller lock context."
                if root_edges and len(covered_root_edges) < len(root_edges)
                else "No transaction lock or mutex covers every cross-file mutation path."
            ),
        )

    @classmethod
    def _compose_idempotency(
        cls,
        entry_tx: BusinessSecurityIRTransaction,
        chain_txs: List[BusinessSecurityIRTransaction],
    ) -> IdempotencyWitness:
        for tx in chain_txs:
            if tx.idempotency_witness and tx.idempotency_witness.status == WitnessStatus.PROVED_PRESENT and tx.idempotency_witness.dominates_mutation:
                return tx.idempotency_witness
        return entry_tx.idempotency_witness or IdempotencyWitness(WitnessStatus.NOT_APPLICABLE, "none", False, False, False)

    @classmethod
    def _compose_authz(
        cls,
        global_graph: Any,
        entry_tx: BusinessSecurityIRTransaction,
        call_tree_edges: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]],
        chain_txs: List[BusinessSecurityIRTransaction],
    ) -> AuthorizationWitness:
        callee_with_auth = [tx for tx in chain_txs if tx.authorization_witness and tx.authorization_witness.status != WitnessStatus.NOT_APPLICABLE]
        if not callee_with_auth:
            return AuthorizationWitness(WitnessStatus.NOT_APPLICABLE, "none", False, False)

        sink_tx = callee_with_auth[-1]
        sink_witness = sink_tx.authorization_witness
        if not sink_witness:
            return AuthorizationWitness(WitnessStatus.NOT_APPLICABLE, "none", False, False)

        if sink_witness.status == WitnessStatus.UNKNOWN:
            return AuthorizationWitness(
                status=WitnessStatus.UNKNOWN,
                mechanism="opaque_cross_file_authorization",
                tenant_variable=sink_witness.tenant_variable,
                explanation="The downstream authorization witness is opaque; no cross-file safe conclusion is emitted.",
            )

        if sink_witness.mechanism in {"unscoped_direct_lookup", "unscoped_object_lookup"} or not sink_witness.tenant_variable:
            return AuthorizationWitness(
                status=WitnessStatus.PROVED_ABSENT,
                mechanism="unscoped_direct_lookup",
                actor_variable=None,
                tenant_variable=None,
                tenant_bound_to_actor=False,
                dominates_sink=False,
                unscoped_lookup_detected=True,
                explanation="Direct object lookup executed downstream without caller or callee tenant binding."
            )

        entry_scope = (entry_tx.entry_file, entry_tx.scope_qualname)
        bindings = cls._scope_bindings(global_graph, entry_scope, entry_tx, call_tree_edges)
        sink_scope = (sink_tx.entry_file, sink_tx.scope_qualname)
        sink_binding = bindings.get(sink_scope, {})
        effective_tenant = cls._translate_expression(sink_witness.tenant_variable, sink_binding)
        effective_root = effective_tenant.split(".", 1)[0] if effective_tenant else ""
        trusted_roots = {
            parameter for parameter in bindings.get(entry_scope, {})
            if parameter in _ACTOR_NAMES
        }

        # If the downstream witness already refers to a local trusted actor,
        # still require a complete call mapping when it is not the entry scope.
        if sink_scope != entry_scope and not sink_binding:
            return AuthorizationWitness(
                status=WitnessStatus.UNKNOWN,
                mechanism="missing_cross_file_parameter_binding",
                tenant_variable=sink_witness.tenant_variable,
                tenant_bound_to_actor=False,
                dominates_sink=False,
                explanation="The parsed call/signature boundary did not yield a parameter binding for the downstream tenant predicate.",
            )

        if (
            effective_root in trusted_roots
            and effective_tenant.rsplit(".", 1)[-1] in {"tenant_id", "tenant"}
            and bool(sink_witness.evidence_nodes)
        ):
            return AuthorizationWitness(
                status=WitnessStatus.PROVED_PRESENT,
                mechanism="cross_file_session_tenant_dfg_binding",
                tenant_bound_to_actor=True,
                dominates_sink=True,
                actor_variable=effective_root,
                tenant_variable=sink_witness.tenant_variable,
                target_resource_id=sink_witness.target_resource_id or entry_tx.resource,
                evidence_nodes=sink_witness.evidence_nodes + [item[0].node_id for item in call_tree_edges],
                dfg_path=sink_witness.dfg_path,
                explanation="Cross-file tenant authorization verified: caller session principal passed through call chain to resource query predicate."
            )

        # A resolvable non-trusted argument is a proved authorization failure;
        # an unresolvable mapping remains UNKNOWN rather than being guessed.
        if effective_tenant and (effective_root not in trusted_roots or effective_tenant == sink_witness.tenant_variable):
            return AuthorizationWitness(
                status=WitnessStatus.PROVED_ABSENT,
                mechanism="untrusted_cross_file_tenant_binding",
                actor_variable=effective_root or None,
                tenant_variable=effective_tenant,
                tenant_bound_to_actor=False,
                dominates_sink=False,
                unscoped_lookup_detected=True,
                evidence_nodes=sink_witness.evidence_nodes + [item[0].node_id for item in call_tree_edges],
                explanation="Cross-file tenant predicate is not bound to a trusted entry-point session parameter.",
            )

        return AuthorizationWitness(
            status=WitnessStatus.UNKNOWN,
            mechanism="missing_cross_file_actor_dfg_binding",
            actor_variable=None,
            tenant_variable=sink_witness.tenant_variable,
            tenant_bound_to_actor=False,
            dominates_sink=False,
            explanation="Cross-file tenant dataflow could not be proven from parsed argument bindings.",
        )

    @classmethod
    def _compose_states(
        cls,
        global_graph: Any,
        entry_tx: BusinessSecurityIRTransaction,
        call_tree_edges: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]],
        chain_txs: List[BusinessSecurityIRTransaction],
        all_effects: List[BusinessEffect],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        from app.cpg_engine.business_contracts import VALID_STATE_PREDECESSORS

        state_txs = [
            tx for tx in chain_txs
            if any(effect.effect_type == "STATE_ASSIGN" for effect in tx.effects)
        ]
        if not state_txs:
            return {}, {}

        parent_edges = cls._scope_parent_edges(call_tree_edges)
        composed_transitions: List[Dict[str, Any]] = []

        for state_tx in state_txs:
            local_transitions = list(state_tx.post_state.get("transitions", []))
            if not local_transitions:
                # This should only occur for an incomplete adapter.  Preserve
                # the mutation as an UNKNOWN-capable transition rather than
                # inventing a target state from source text.
                local_transitions = [{
                    "proof_supported": False,
                    "target_entity": next(
                        (effect.target_entity for effect in state_tx.effects if effect.effect_type == "STATE_ASSIGN"),
                        "order",
                    ),
                    "target_state": None,
                    "mutation_node_id": next(
                        (effect.node_id for effect in state_tx.effects if effect.effect_type == "STATE_ASSIGN"),
                        None,
                    ),
                }]

            for local_transition in local_transitions:
                target_entity = local_transition.get("target_entity") or "order"
                target_state = local_transition.get("target_state")
                mutation_node_id = local_transition.get("mutation_node_id")
                state_effect = next(
                    (
                        effect for effect in state_tx.effects
                        if effect.effect_type == "STATE_ASSIGN"
                        and (mutation_node_id is None or effect.node_id == mutation_node_id)
                    ),
                    None,
                )
                target_field = state_effect.target_field if state_effect else "status"
                guard_expected = local_transition.get("expected_value")
                guard_node_id = local_transition.get("guard_node_id")
                guard_enforced = bool(local_transition.get("guard_enforced"))
                guard_dominates = bool(local_transition.get("guard_dominates"))

                # If the local function has no guard, walk actual CALL edges
                # upward and match a parsed guard against the translated object
                # argument.  Raw state words in an unrelated guard are never
                # sufficient.
                current_scope = (state_tx.entry_file, state_tx.scope_qualname)
                translated_entity = target_entity
                visited: Set[Tuple[str, str]] = set()
                while not guard_enforced and current_scope in parent_edges:
                    if current_scope in visited:
                        break
                    visited.add(current_scope)
                    parent_edge = parent_edges.get(current_scope)
                    if parent_edge is None:
                        break
                    parent_scope, caller_node, callee_node, call_expression = parent_edge
                    edge_bindings = cls._edge_parameter_bindings(caller_node, callee_node, call_expression)
                    if not edge_bindings:
                        break
                    translated_entity = cls._translate_expression(translated_entity, edge_bindings)
                    caller_graph = global_graph.file_subgraphs.get(parent_scope[0])
                    if caller_graph:
                        guard = cls._state_guard_for_call(caller_graph, translated_entity, target_field, caller_node)
                        if guard:
                            guard_node_id, guard_expected = guard
                            guard_enforced = True
                            guard_dominates = True
                            break
                    current_scope = parent_scope

                composed_transitions.append({
                    "proof_supported": bool(local_transition.get("proof_supported", True)),
                    "target_entity": target_entity,
                    "guard_entity": target_entity,
                    "target_state": target_state,
                    "expected_value": guard_expected,
                    "guard_enforced": guard_enforced,
                    "guard_dominates": guard_dominates,
                    "guard_node_id": guard_node_id,
                    "mutation_node_id": mutation_node_id,
                    "is_valid_transition": bool(
                        guard_expected
                        and target_state in VALID_STATE_PREDECESSORS
                        and guard_expected in VALID_STATE_PREDECESSORS[target_state]
                    ),
                })

        first = composed_transitions[0]
        pre = {
            "guard_entity": first.get("guard_entity"),
            "expected_value": first.get("expected_value"),
            "guard_node_id": first.get("guard_node_id"),
            "operator": "Eq",
            "dominates": bool(first.get("guard_dominates")),
        }
        post = {
            "target_entity": first.get("target_entity"),
            "target_state": first.get("target_state"),
            "mutation_node_id": first.get("mutation_node_id"),
            "transitions": composed_transitions,
        }
        return pre, post

    @classmethod
    def _compose_numeric(
        cls,
        global_graph: Any,
        entry_tx: BusinessSecurityIRTransaction,
        call_tree_edges: List[Tuple[CPGNode, Tuple[str, str], CPGNode, str]],
        chain_txs: List[BusinessSecurityIRTransaction],
        all_effects: List[BusinessEffect],
    ) -> NumericBoundWitness:
        has_num = any(e.effect_type in {"BALANCE_DEDUCT", "NUMERIC_MUTATION"} for e in all_effects)
        if not has_num:
            return NumericBoundWitness(WitnessStatus.NOT_APPLICABLE, "none", False, False, False, False)

        parent_edges = cls._scope_parent_edges(call_tree_edges)
        numeric_txs = [
            tx for tx in chain_txs
            if tx.numeric_bound_witness
            and tx.numeric_bound_witness.status != WitnessStatus.NOT_APPLICABLE
        ]
        if not numeric_txs:
            return NumericBoundWitness(
                WitnessStatus.UNKNOWN,
                "unknown",
                False,
                False,
                False,
                False,
                explanation="Numeric mutation exists but no supported downstream numeric witness is available.",
            )

        checked_vars: List[str] = []
        guard_nids: List[int] = []
        bounds: Dict[str, Dict[str, bool]] = {}
        price_ok = True
        unknown_source = False

        for tx in numeric_txs:
            witness = tx.numeric_bound_witness
            if witness is None:
                continue
            variables = list(witness.checked_variables or ([witness.variable] if witness.variable != "unknown" else []))
            checked_vars.extend(variables)
            for variable in variables:
                state = bounds.setdefault(variable, {"lower": False, "upper": False, "dominates": False})
                if witness.lower_bound_strictly_positive and variable not in witness.missing_lower_bounds:
                    state["lower"] = True
                if witness.upper_bound_enforced and variable not in witness.missing_upper_bounds:
                    state["upper"] = True
                if witness.dominates_arithmetic:
                    state["dominates"] = True
            guard_nids.extend(witness.evidence_nodes)
            if not witness.price_source_is_server_authoritative or witness.untrusted_price_variables:
                price_ok = False
            if witness.status == WitnessStatus.UNKNOWN:
                unknown_source = True

            # A caller-side bound may protect a downstream arithmetic value,
            # but only when the parsed call argument names the same variable and
            # the rejecting branch structurally dominates that call.
            current_scope = (tx.entry_file, tx.scope_qualname)
            visited: Set[Tuple[str, str]] = set()
            while current_scope in parent_edges and current_scope not in visited:
                visited.add(current_scope)
                parent_edge = parent_edges.get(current_scope)
                if parent_edge is None:
                    break
                parent_scope, caller_node, callee_node, call_expression = parent_edge
                edge_bindings = cls._edge_parameter_bindings(caller_node, callee_node, call_expression)
                if not edge_bindings:
                    break
                caller_graph = global_graph.file_subgraphs.get(parent_scope[0])
                if caller_graph:
                    for variable in variables:
                        translated_variable = cls._translate_expression(variable, edge_bindings)
                        lower, upper, evidence = cls._numeric_guard_for_call(caller_graph, translated_variable, caller_node)
                        state = bounds.setdefault(variable, {"lower": False, "upper": False, "dominates": False})
                        state["lower"] = state["lower"] or lower
                        state["upper"] = state["upper"] or upper
                        if evidence:
                            state["dominates"] = True
                            guard_nids.extend(evidence)
                current_scope = parent_scope

        checked_vars = list(dict.fromkeys(checked_vars or ["amount"]))
        for variable in checked_vars:
            bounds.setdefault(variable, {"lower": False, "upper": False, "dominates": False})
        missing_lower = [variable for variable in checked_vars if not bounds[variable]["lower"]]
        missing_upper = [variable for variable in checked_vars if not bounds[variable]["upper"]]
        dominance_ok = all(bounds[variable]["dominates"] for variable in checked_vars)
        lower_bound = not missing_lower
        upper_bound = not missing_upper
        safe = lower_bound and upper_bound and price_ok and dominance_ok and not unknown_source
        status = WitnessStatus.PROVED_PRESENT if safe else WitnessStatus.PROVED_ABSENT
        return NumericBoundWitness(
            status=status,
            variable=checked_vars[0],
            lower_bound_strictly_positive=lower_bound,
            upper_bound_enforced=upper_bound,
            price_source_is_server_authoritative=price_ok,
            dominates_arithmetic=dominance_ok,
            guard_node_id=guard_nids[0] if guard_nids else None,
            arithmetic_node_id=all_effects[0].node_id if all_effects else None,
            evidence_nodes=list(dict.fromkeys(guard_nids + ([all_effects[0].node_id] if all_effects else []))),
            checked_variables=checked_vars,
            missing_lower_bounds=missing_lower,
            missing_upper_bounds=missing_upper,
            untrusted_price_variables=[
                variable
                for tx in numeric_txs
                if tx.numeric_bound_witness
                for variable in tx.numeric_bound_witness.untrusted_price_variables
            ],
            source_provenance={
                variable: source
                for tx in numeric_txs
                if tx.numeric_bound_witness
                for variable, source in tx.numeric_bound_witness.source_provenance.items()
            },
            explanation="Cross-file numeric bounds verified from parsed rejecting guards and downstream arithmetic witness." if safe else "Missing strict positive lower bound, finite upper bound, server price provenance, or graph dominance across call chain."
        )
