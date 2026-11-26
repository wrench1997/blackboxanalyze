"""Source-grounded, bounded path and coverage evidence for repository analysis.

The legacy global taint engine is still useful as a candidate generator, but
its reverse traversal is not an ordered proof path. This module reconstructs
paths only from directed CPG DFG/parameter/return relations. JavaScript and
TypeScript cross-file bindings come from the package adapter; Python bindings
are added only for uniquely imported functions/classes and simple, resolved
argument expressions. Unsupported and ambiguous cases remain incomplete.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

from app.cpg_engine.ast_dataflow import NodeType, SINK_PATTERNS

MAX_EVIDENCE_PATHS = 32
MAX_PATH_HOPS = 24
_EXACT_ADAPTERS = frozenset({
    "python_ast_cpg", "javascript_tree_sitter_cpg", "javascript_package_cpg",
})
_EDGE_TYPES = frozenset({"DFG", "PARAM_IN", "RETURN"})


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _call_name(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _python_imported_target(caller_graph, call: ast.Call, caller_node, global_graph) -> tuple[int | None, str]:
    """Resolve only a unique imported function or imported-class instance method."""
    func = call.func
    if isinstance(func, ast.Name):
        imported = caller_graph.import_map.get(func.id)
        target_id = global_graph.global_functions.get(imported) if imported else None
        return target_id, "direct_import" if target_id is not None else "unresolved_import"

    if not isinstance(func, ast.Attribute):
        return None, "unsupported_call_shape"
    if isinstance(func.value, ast.Name):
        # Module-qualified imports (``import package.module as alias``).
        module_import = caller_graph.import_map.get(func.value.id)
        if module_import:
            target_id = global_graph.global_functions.get(module_import + "." + func.attr)
            if target_id is not None:
                return target_id, "module_import"

        receiver = func.value.id
        reaching = [edge.source_id for edge in caller_graph.edges
            if edge.edge_type == "DFG" and edge.target_id == caller_node.node_id
            and edge.variable == receiver]
        if len(set(reaching)) != 1:
            return None, "receiver_definition_ambiguous"
        definition = caller_graph.nodes.get(reaching[0])
        value = getattr(definition, "ast_node", None)
        if definition is None or not isinstance(value, (ast.Assign, ast.AnnAssign)):
            return None, "receiver_not_static_imported_instance"
        targets = value.targets if isinstance(value, ast.Assign) else [value.target]
        if not any(isinstance(target, ast.Name) and target.id == receiver for target in targets):
            return None, "receiver_not_static_imported_instance"
        constructor = value.value
        if not isinstance(constructor, ast.Call):
            return None, "receiver_not_static_imported_instance"
        constructor_name = constructor.func
        imported = None
        if isinstance(constructor_name, ast.Name):
            imported = caller_graph.import_map.get(constructor_name.id)
        elif isinstance(constructor_name, ast.Attribute) and isinstance(constructor_name.value, ast.Name):
            base = caller_graph.import_map.get(constructor_name.value.id)
            if base:
                imported = base + "." + constructor_name.attr
        if not imported:
            return None, "receiver_class_import_unresolved"
        target_id = global_graph.global_functions.get(imported + "." + func.attr)
        return target_id, "imported_instance_method" if target_id is not None else "method_target_unresolved"
    return None, "unsupported_call_shape"


def _python_cross_file_relations(global_graph) -> tuple[list[dict], list[dict]]:
    relations: list[dict] = []
    audits: list[dict] = []
    for call_edge in global_graph.call_edges:
        if call_edge.caller_file == call_edge.callee_file:
            continue
        caller_graph = global_graph.file_subgraphs.get(call_edge.caller_file)
        callee_graph = global_graph.file_subgraphs.get(call_edge.callee_file)
        if (caller_graph is None or callee_graph is None or
                getattr(caller_graph, "language", "") != "python" or
                getattr(callee_graph, "language", "") != "python"):
            continue
        caller_node = global_graph.global_nodes.get(call_edge.caller_node_id)
        callee_node = global_graph.global_nodes.get(call_edge.callee_function_node_id)
        status, reason = "incomplete", "callsite_or_target_missing"
        bound_count = 0
        return_count = 0
        local_relations: list[dict] = []
        if (caller_graph is not None and callee_graph is not None and caller_node is not None and
                callee_node is not None and isinstance(caller_node.ast_node, ast.AST)):
            call_nodes = [node for node in ast.walk(caller_node.ast_node)
                          if isinstance(node, ast.Call) and _call_name(node.func) == call_edge.call_expression]
            if len(call_nodes) == 1:
                call = call_nodes[0]
                exact_target, resolution = _python_imported_target(caller_graph, call, caller_node, global_graph)
                if exact_target == call_edge.callee_function_node_id:
                    target_ast = callee_node.ast_node
                    if isinstance(target_ast, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        params = (list(target_ast.args.posonlyargs) + list(target_ast.args.args) +
                            ([target_ast.args.vararg] if target_ast.args.vararg else []) +
                            list(target_ast.args.kwonlyargs) +
                            ([target_ast.args.kwarg] if target_ast.args.kwarg else []))
                        param_ids = list(callee_graph.function_parameters.get(callee_node.scope_qualname, ()))
                        if len(params) != len(param_ids):
                            reason = "parameter_inventory_mismatch"
                        else:
                            offset = int(isinstance(call.func, ast.Attribute) and bool(params) and
                                params[0].arg in {"self", "cls"})
                            param_index = {param.arg: index for index, param in enumerate(params)}
                            assigned: dict[int, ast.AST] = {}
                            ambiguous = False
                            for index, argument in enumerate(call.args):
                                if isinstance(argument, ast.Starred):
                                    ambiguous = True
                                    break
                                target_index = index + offset
                                if target_index >= len(params) or target_index in assigned:
                                    ambiguous = True
                                    break
                                assigned[target_index] = argument
                            for keyword in call.keywords:
                                if keyword.arg is None or keyword.arg not in param_index:
                                    ambiguous = True
                                    break
                                target_index = param_index[keyword.arg]
                                if target_index in assigned:
                                    ambiguous = True
                                    break
                                assigned[target_index] = keyword.value
                            if ambiguous:
                                reason = "starred_or_ambiguous_arguments"
                            else:
                                for target_index, argument in sorted(assigned.items()):
                                    if isinstance(argument, ast.Constant):
                                        continue
                                    if not isinstance(argument, ast.Name):
                                        reason = "non_identifier_argument_not_proven"
                                        continue
                                    source_ids = sorted({edge.source_id for edge in caller_graph.edges
                                        if edge.edge_type == "DFG" and edge.target_id == caller_node.node_id
                                        and edge.variable == argument.id})
                                    if not source_ids:
                                        reason = "argument_definition_not_found"
                                        continue
                                    for source_id in source_ids:
                                        local_relations.append({
                                            "source_file": call_edge.caller_file, "source_node_id": source_id,
                                            "target_file": call_edge.callee_file, "target_node_id": param_ids[target_index],
                                            "relation": "PARAM_IN", "binding": argument.id + "->" + params[target_index].arg,
                                        })
                                        bound_count += 1
                                if not reason.startswith(("non_identifier", "argument_definition")):
                                    reason = "exact_argument_binding"
                                    status = "parsed"
                                # A return link is exact only when the call's value is consumed by its
                                # containing assignment/return statement and the target has a value return.
                                if isinstance(caller_node.ast_node, (ast.Assign, ast.AnnAssign, ast.Return)):
                                    for return_id in callee_graph.function_returns.get(callee_node.scope_qualname, ()):
                                        return_node = callee_graph.nodes.get(return_id)
                                        ret_ast = getattr(return_node, "ast_node", None)
                                        if isinstance(ret_ast, ast.Return) and ret_ast.value is not None:
                                            local_relations.append({
                                                "source_file": call_edge.callee_file, "source_node_id": return_id,
                                                "target_file": call_edge.caller_file, "target_node_id": caller_node.node_id,
                                                "relation": "RETURN", "binding": "return",
                                            })
                                            return_count += 1
                else:
                    reason = resolution if exact_target is None else "resolved_target_mismatch"
            else:
                reason = "callsite_not_unique"
        if status == "parsed":
            relations.extend(local_relations)
        audits.append({
            "caller_file": call_edge.caller_file, "caller_node_id": call_edge.caller_node_id,
            "callee_file": call_edge.callee_file, "callee_node_id": call_edge.callee_function_node_id,
            "state": status, "reason": reason, "parameter_edges": bound_count,
            "return_edges": return_count,
        })
    return relations, audits


def _parser_state(path: str, source: str, subgraph, graph_status: Mapping[str, Any]) -> tuple[str, list[str]]:
    suffix = Path(path).suffix.lower()
    codes: list[str] = []
    if suffix == ".py":
        try:
            ast.parse(source)
        except SyntaxError:
            return "failed", ["python_syntax_error"]
    if graph_status.get("state") in {"failed", "unsupported"}:
        return str(graph_status["state"]), list(graph_status.get("diagnostic_codes", []))
    try:
        if suffix in {".js", ".jsx", ".ts", ".tsx"}:
            # The parser's public build status is represented by diagnostics;
            # the package adapter already parsed this bounded file.
            subgraph_errors = list(getattr(subgraph, "diagnostics", ()) or ())
            if "javascript_syntax_error" in subgraph_errors:
                return "failed", ["javascript_syntax_error"]
            if "javascript_ast_depth_limit" in subgraph_errors:
                codes.append("javascript_ast_depth_limit")
        elif suffix != ".py":
            from app.cpg_engine.universal_cpg import LANG_GRAMMARS, detect_language
            import tree_sitter
            language = detect_language(path)
            parser = tree_sitter.Parser(tree_sitter.Language(LANG_GRAMMARS[language]))
            if parser.parse(source.encode("utf-8")).root_node.has_error:
                return "failed", ["tree_sitter_syntax_error"]
    except SyntaxError:
        return "failed", ["python_syntax_error"]
    except Exception:
        return "partial", ["parser_status_unavailable"]
    if codes or graph_status.get("state") == "partial":
        if not codes and int(graph_status.get("diagnostic_count", 0)):
            codes.append("cpg_adapter_diagnostic")
        return "partial", sorted(set(codes))
    return "parsed", []


def _sink_nodes(subgraph) -> list[int]:
    known = set(subgraph.sink_nodes)
    patterns = {item.lower() for item in SINK_PATTERNS}
    for node_id, node in subgraph.nodes.items():
        if node.node_type in {NodeType.SINK_OPERATION, NodeType.STATE_MUTATION}:
            known.add(node_id)
            continue
        if any(str(call).strip().lower() in patterns for call in getattr(node, "calls", ())):
            known.add(node_id)
    return sorted(known)


def _node_meta(task_id: str, selection_sha256: str, file_hashes: Mapping[str, str], file_path: str, node) -> dict:
    file_ref = _sha([task_id, selection_sha256, file_path, file_hashes[file_path]])
    return {
        "file_ref": file_ref,
        "file_path": file_path,
        "line": int(node.line_num),
        "end_line": int(node.end_line or node.line_num),
        "start_byte": int(node.start_byte),
        "end_byte": int(node.end_byte),
        "node_type": str(getattr(node.node_type, "value", node.node_type)),
        "ast_type": str(getattr(node, "ast_type", "") or type(node.ast_node).__name__),
        "scope_depth": len([part for part in str(getattr(node, "scope_qualname", "")).split(".") if part]),
    }


def _guard_structure(guard, path_node_ids: set[int]) -> dict:
    """Expose bounded syntax/DFG facts without judging whether a guard is protective."""
    fact = getattr(guard, "semantic_fact", {}) or {}
    if not isinstance(fact, Mapping):
        fact = {}
    comparisons = fact.get("comparisons") or fact.get("comparison_facts") or []
    if comparisons:
        predicate_shape = "comparison"
    elif getattr(guard, "calls", ()):
        predicate_shape = "call_predicate"
    elif fact.get("guard_uses"):
        predicate_shape = "identifier_or_truthiness"
    else:
        predicate_shape = "constant_or_other"

    allowed_operators = {"==", "!=", "===", "!==", "<", "<=", ">", ">=", "is", "is not", "in", "not in"}
    operators = sorted({(row.get("operator") if isinstance(row.get("operator"), str) and
                         row.get("operator") in allowed_operators else "other")
                        for row in comparisons if isinstance(row, Mapping)})
    dependency_ids = set()
    for value in getattr(guard, "dfg_sources", ()) or ():
        if type(value) is int and value >= 0:
            dependency_ids.add(value)
    for value in fact.get("predicate_source_node_ids", ()) or ():
        if type(value) is int and value >= 0:
            dependency_ids.add(value)
    if dependency_ids & path_node_ids:
        path_definition_relation = "shared_path_definition"
    elif dependency_ids or (fact.get("kind") == "guard" and not fact.get("guard_uses")):
        path_definition_relation = "no_shared_path_definition"
    else:
        path_definition_relation = "unknown"
    return {
        "predicate_shape": predicate_shape,
        "comparison_operators": operators,
        "path_definition_relation": path_definition_relation,
    }


def collect_repository_evidence(binding: Mapping[str, Any], selected: Mapping[str, str], global_graph,
        legacy_paths: list[Any]) -> dict[str, Any]:
    """Return bounded file inventory and exact/incomplete source-to-sink evidence."""
    task_id = binding["task_id"]
    selection_sha256 = binding["selection_sha256"]
    file_hashes = {row["path"]: row["sha256"] for row in binding["files"]}
    ordered_files = dict(sorted(selected.items()))
    js_files = {path: source for path, source in ordered_files.items()
                if Path(path).suffix.lower() in {".js", ".jsx", ".ts", ".tsx"}}
    js_package = None
    js_package_error = False
    if js_files:
        try:
            from app.cpg_engine.javascript_package import JavaScriptPackageGraph
            js_package = JavaScriptPackageGraph.build_from_files(js_files, enable_ts_compiler=False)
        except Exception:
            js_package_error = True

    graph_by_file = {}
    adapter_by_file = {}
    coverage = []
    for path, source in ordered_files.items():
        if path in js_files and js_package is not None:
            subgraph = js_package.file_subgraphs.get(path)
            adapter = "javascript_package_cpg"
            status = global_graph.file_statuses.get(path, {})
            if subgraph is None:
                parser_state, diagnostic_codes = "failed", ["package_graph_missing_file"]
            else:
                parser_state, diagnostic_codes = _parser_state(path, source, subgraph, status)
            if js_package_error:
                parser_state, diagnostic_codes = "failed", ["javascript_package_worker_failed"]
        else:
            subgraph = global_graph.file_subgraphs.get(path)
            status = global_graph.file_statuses.get(path, {})
            adapter = str(status.get("adapter", "unknown"))
            if subgraph is None:
                parser_state = str(status.get("state", "failed"))
                diagnostic_codes = list(status.get("diagnostic_codes", ["file_graph_missing"]))
            else:
                parser_state, diagnostic_codes = _parser_state(path, source, subgraph, status)
            if path in js_files and js_package_error and subgraph is not None:
                parser_state = "partial"
                diagnostic_codes = sorted(set(diagnostic_codes + ["javascript_package_worker_failed"]))
        if subgraph is not None:
            graph_by_file[path] = subgraph
        adapter_by_file[path] = adapter
        node_counts = Counter(str(getattr(node.node_type, "value", node.node_type)) for node in subgraph.nodes.values()) if subgraph else Counter()
        edge_counts = Counter(str(edge.edge_type) for edge in subgraph.edges) if subgraph else Counter()
        call_facts = [getattr(node, "semantic_fact", {}) or {} for node in subgraph.nodes.values()] if subgraph else []
        unresolved_calls = sum(int(fact.get("unresolved_call_count", 0)) for fact in call_facts
                               if type(fact.get("unresolved_call_count", 0)) is int)
        ambiguous_calls = sum(int(fact.get("ambiguous_call_count", 0)) for fact in call_facts
                              if type(fact.get("ambiguous_call_count", 0)) is int)
        coverage.append({
            "file_path": path, "file_sha256": file_hashes[path],
            "language": Path(path).suffix.lower().lstrip("."), "adapter": adapter,
            "state": parser_state, "diagnostic_codes": sorted(set(diagnostic_codes)),
            "bytes": len(source.encode("utf-8")),
            "line_count": len(source.splitlines()),
            "node_count": sum(node_counts.values()), "node_type_counts": dict(sorted(node_counts.items())),
            "edge_count": sum(edge_counts.values()), "edge_type_counts": dict(sorted(edge_counts.items())),
            "source_count": len(getattr(subgraph, "source_nodes", ())) if subgraph else 0,
            "sink_count": len(_sink_nodes(subgraph)) if subgraph else 0,
            "guard_count": len(getattr(subgraph, "guard_nodes", ())) if subgraph else 0,
            "unresolved_call_count": unresolved_calls, "ambiguous_call_count": ambiguous_calls,
            "source_sink_catalog": "heuristic_pattern_catalog",
        })

    # Directed value-flow edges only. CFG/guard facts are kept as separate
    # evidence so a control predecessor cannot masquerade as dataflow.
    adjacency: dict[tuple[str, int], list[tuple[tuple[str, int], str, str | None]]] = defaultdict(list)
    def add_edge(source_file: str, source_id: int, target_file: str, target_id: int, relation: str, binding_name: str | None = None):
        if relation not in _EDGE_TYPES or source_file not in graph_by_file or target_file not in graph_by_file:
            return
        if source_id not in graph_by_file[source_file].nodes or target_id not in graph_by_file[target_file].nodes:
            return
        adjacency[(source_file, source_id)].append(((target_file, target_id), relation, binding_name))

    for file_path, subgraph in graph_by_file.items():
        for edge in subgraph.edges:
            if edge.edge_type in _EDGE_TYPES:
                add_edge(file_path, edge.source_id, file_path, edge.target_id, edge.edge_type, edge.variable)

    cross_file_call_audits: list[dict] = []
    if js_package is not None:
        for edge in js_package.inter_module_call_edges:
            if edge.has_arity_or_binding_ambiguity:
                cross_file_call_audits.append({"caller_file": edge.caller_file, "callee_file": edge.callee_file,
                    "caller_node_id": edge.caller_node_id, "callee_node_id": edge.callee_function_node_id,
                    "state": "incomplete", "reason": "argument_or_arity_ambiguous", "parameter_edges": 0,
                    "return_edges": 0})
                continue
            parameter_edges = 0
            for binding_row in edge.argument_bindings:
                if binding_row.callee_param_node_id is None or binding_row.is_rest or binding_row.is_destructured:
                    continue
                for source_id in binding_row.source_node_ids:
                    add_edge(edge.caller_file, source_id, edge.callee_file,
                             binding_row.callee_param_node_id, "PARAM_IN", binding_row.callee_param_name)
                    parameter_edges += 1
            return_edges = 0
            for return_id in edge.return_source_node_ids:
                if edge.return_target_node_id is not None:
                    add_edge(edge.callee_file, return_id, edge.caller_file,
                             edge.return_target_node_id, "RETURN", "return")
                    return_edges += 1
            cross_file_call_audits.append({"caller_file": edge.caller_file, "callee_file": edge.callee_file,
                "caller_node_id": edge.caller_node_id, "callee_node_id": edge.callee_function_node_id,
                "state": "parsed", "reason": "package_adapter_binding", "parameter_edges": parameter_edges,
                "return_edges": return_edges})
    python_relations, python_call_audits = _python_cross_file_relations(global_graph)
    for row in python_relations:
        add_edge(row["source_file"], row["source_node_id"], row["target_file"],
                 row["target_node_id"], row["relation"], row["binding"])
    cross_file_call_audits.extend(python_call_audits)

    exact_paths: list[dict] = []
    source_keys: list[tuple[str, int]] = []
    sink_keys: list[tuple[str, int]] = []
    for file_path, subgraph in graph_by_file.items():
        source_keys.extend((file_path, int(node_id)) for node_id in subgraph.source_nodes if node_id in subgraph.nodes)
        sink_keys.extend((file_path, node_id) for node_id in _sink_nodes(subgraph) if node_id in subgraph.nodes)
    source_keys = sorted(set(source_keys))
    sink_keys = sorted(set(sink_keys))

    path_search_truncated = False
    def find_path(start: tuple[str, int], target: tuple[str, int]):
        queue = deque([(start, [start], [])])
        visited = {start}
        truncated = False
        while queue:
            current, nodes, edges = queue.popleft()
            if current == target:
                return nodes, edges, truncated
            if len(edges) >= MAX_PATH_HOPS:
                truncated = truncated or bool(adjacency.get(current))
                continue
            for next_node, relation, binding_name in sorted(adjacency.get(current, []),
                    key=lambda row: (row[0][0], row[0][1], row[1])):
                if next_node in visited:
                    continue
                next_nodes = nodes + [next_node]
                next_edges = edges + [(current, next_node, relation, binding_name)]
                if next_node == target:
                    return next_nodes, next_edges, truncated
                visited.add(next_node)
                queue.append((next_node, next_nodes, next_edges))
        return [], [], truncated

    pair_budget = 2048
    pairs_seen = 0
    paths_omitted = 0
    for source_key in source_keys:
        for sink_key in sink_keys:
            pairs_seen += 1
            if pairs_seen > pair_budget:
                paths_omitted += len(source_keys) * len(sink_keys) - pair_budget
                break
            if source_key == sink_key:
                continue
            path_nodes, path_edges, truncated = find_path(source_key, sink_key)
            path_search_truncated = path_search_truncated or truncated
            if not path_nodes:
                continue
            path_records = []
            missing = []
            for index, (file_path, node_id) in enumerate(path_nodes):
                node = graph_by_file[file_path].nodes[node_id]
                meta = _node_meta(task_id, selection_sha256, file_hashes, file_path, node)
                if meta["start_byte"] < 0 or meta["end_byte"] < meta["start_byte"]:
                    missing.append("source_span_missing")
                if adapter_by_file.get(file_path) not in _EXACT_ADAPTERS:
                    missing.append("adapter_semantics_not_validated")
                if next((item["state"] for item in coverage if item["file_path"] == file_path), "failed") != "parsed":
                    missing.append("parser_or_cpg_incomplete_in_path")
                path_records.append({"index": index, **meta})
            relations = []
            for index, (source_node, target_node, relation, binding_name) in enumerate(path_edges):
                relations.append({"source_index": index, "target_index": index + 1,
                    "relation": relation,
                    "binding_sha256": hashlib.sha256(binding_name.encode("utf-8")).hexdigest() if binding_name else None})
            guard_relations = []
            path_node_ids_by_file = defaultdict(set)
            for path_file, path_node_id in path_nodes:
                path_node_ids_by_file[path_file].add(path_node_id)
            for path_index, (file_path, node_id) in enumerate(path_nodes):
                node = graph_by_file[file_path].nodes[node_id]
                for guard_id, branch in getattr(node, "control_dependencies", ()):
                    guard = graph_by_file[file_path].nodes.get(int(guard_id))
                    if guard is not None:
                        guard_relations.append({"guard": _node_meta(task_id, selection_sha256, file_hashes, file_path, guard),
                            "relation": "control_dependency",
                            "branch": str(branch) if str(branch) in {"true", "false"} else "unknown",
                            "controls_path_node_index": path_index,
                            "assessment": "not_evaluated",
                            **_guard_structure(guard, path_node_ids_by_file[file_path])})
                subgraph = graph_by_file[file_path]
                for guard_id in getattr(subgraph, "guard_nodes", ()):
                    if guard_id == node_id or not subgraph.dominates(int(guard_id), int(node_id)):
                        continue
                    guard = subgraph.nodes.get(int(guard_id))
                    if guard is not None:
                        guard_relations.append({"guard": _node_meta(task_id, selection_sha256, file_hashes, file_path, guard),
                            "relation": "cfg_dominates", "branch": "unknown",
                            "controls_path_node_index": path_index,
                            "assessment": "not_evaluated",
                            **_guard_structure(guard, path_node_ids_by_file[file_path])})
            if len(guard_relations) > 128:
                guard_relations = guard_relations[:128]
                missing.append("guard_relations_truncated")
            unique_missing = sorted(set(missing))
            state = "complete" if not unique_missing else "incomplete"
            path_body = {"selection_sha256": selection_sha256, "nodes": path_records,
                "relations": relations, "guard_relations": guard_relations, "state": state,
                "missing_evidence": unique_missing}
            exact_paths.append({
                "source_file": source_key[0], "source_line": int(graph_by_file[source_key[0]].nodes[source_key[1]].line_num),
                "sink_file": sink_key[0], "sink_line": int(graph_by_file[sink_key[0]].nodes[sink_key[1]].line_num),
                "classification": "static_candidate", "evidence_kind": "ordered_cpg_path", "evidence_state": state,
                "evidence_hash": _sha(path_body), "path_nodes": path_records,
                "ordered_relations": relations, "guard_coverage": "not_semantically_evaluated",
                "guard_relations": guard_relations, "missing_evidence": unique_missing,
            })
        if pairs_seen > pair_budget:
            break

    # Keep legacy-engine candidates that do not match a directed path, but
    # retain only their endpoints and label the missing ordering explicitly.
    incomplete_hints = []
    exact_sink_positions = {(row["sink_file"], row["sink_line"]) for row in exact_paths}
    for item in legacy_paths:
        source, sink = item.source_node, item.sink_node
        if (sink.file_path, int(sink.line_num)) in exact_sink_positions:
            continue
        source_file = source.file_path if source.file_path in file_hashes else ""
        sink_file = sink.file_path if sink.file_path in file_hashes else ""
        if not source_file or not sink_file:
            continue
        hint_body = {"selection_sha256": selection_sha256, "source_file": source_file,
            "source_line": int(source.line_num), "sink_file": sink_file,
            "sink_line": int(sink.line_num), "state": "incomplete",
            "missing_evidence": ["legacy_reverse_trace_has_no_ordered_relation_path"]}
        incomplete_hints.append({"source_file": source_file, "source_line": int(source.line_num),
            "sink_file": sink_file, "sink_line": int(sink.line_num), "classification": "static_candidate",
            "evidence_kind": "legacy_reverse_hint", "evidence_state": "incomplete", "evidence_hash": _sha(hint_body),
            "path_nodes": [], "ordered_relations": [], "guard_coverage": "not_evaluated",
            "guard_relations": [],
            "missing_evidence": ["legacy_reverse_trace_has_no_ordered_relation_path"]})

    all_paths = sorted(exact_paths + incomplete_hints,
        key=lambda row: (row["source_file"], row["source_line"], row["sink_file"], row["sink_line"], row["evidence_hash"]))
    kept_paths = all_paths[:MAX_EVIDENCE_PATHS]
    path_omitted = max(paths_omitted, len(all_paths) - len(kept_paths))
    cross_file_call_audits.sort(key=lambda row: (row["caller_file"], row["caller_node_id"],
        row["callee_file"], row["callee_node_id"], row["state"], row["reason"]))
    emitted_cross_file_calls = cross_file_call_audits[:200]
    incomplete_cross_file_calls = sum(row["state"] != "parsed" for row in cross_file_call_audits)
    coverage_report = {
        "schema": "bba-repository-analysis-coverage-v1", "state": "partial",
        "files_total": len(coverage),
        "files_parsed": sum(item["state"] == "parsed" for item in coverage),
        "files_partial": sum(item["state"] == "partial" for item in coverage),
        "files_failed": sum(item["state"] == "failed" for item in coverage),
        "files_unsupported": sum(item["state"] == "unsupported" for item in coverage),
        "source_sink_catalog": "heuristic_pattern_catalog_not_exhaustive",
        "path_semantics": "directed_dfg_param_return_edges_only",
        "guard_semantics": "predicate_shape_and_path_definition_overlap_reported_mitigation_not_evaluated",
        "cross_file_bindings": "exact_for_supported_import_bindings_only",
        "cross_file_calls_incomplete": incomplete_cross_file_calls,
        "cross_file_calls_omitted": max(0, len(cross_file_call_audits) - len(emitted_cross_file_calls)),
        "evidence_paths_omitted": path_omitted,
        "path_hop_limit": MAX_PATH_HOPS,
        "path_search_truncated": path_search_truncated,
        "pair_search_truncated": pairs_seen > pair_budget,
    }
    return {
        "coverage": coverage_report,
        "file_coverage": coverage,
        "cross_file_call_bindings": emitted_cross_file_calls,
        "taint_paths": kept_paths,
        "taint_paths_omitted": path_omitted,
        "evidence_path_count": len(exact_paths),
        "complete_path_count": sum(row["evidence_state"] == "complete" for row in exact_paths),
        "incomplete_path_count": sum(row["evidence_state"] == "incomplete" for row in exact_paths),
        "incomplete_hint_count": len(incomplete_hints),
    }

