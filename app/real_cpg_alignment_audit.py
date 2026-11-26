"""Parser-owned alignment facts for the PG-554 preflight.

This module compares Tree-sitter syntax spans with the native JavaScript CPG
without using a CVE label, changed-line annotation, package name, or runtime
oracle as a model feature.  It answers a narrower engineering question:
whether the graph preserves three facts needed by later reasoning layers:
loop back-edges, local interprocedural bindings, and module boundaries.

The output is bounded metadata and hashes only.  Source text and evaluator
answers stay outside the report's model-facing projection.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import tree_sitter
import tree_sitter_javascript
import tree_sitter_typescript

from app.cpg_engine.ast_dataflow import CPGGraph, NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder


ALLOWED_EXTENSIONS = frozenset({".js", ".cjs", ".mjs"})
MAX_FILE_BYTES = 250_000
MAX_FILES = 400

LOOP_TYPES = frozenset(
    {
        "for_statement",
        "for_in_statement",
        "for_of_statement",
        "while_statement",
        "do_statement",
    }
)
FUNCTION_TYPES = frozenset(
    {
        "function_declaration",
        "function_expression",
        "arrow_function",
        "method_definition",
        "generator_function_declaration",
    }
)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _parser_for(path: Path) -> tuple[tree_sitter.Parser, str]:
    suffix = path.suffix.lower()
    if suffix in {".ts", ".tsx"}:
        language = "typescript"
        grammar = tree_sitter_typescript.language_tsx() if suffix == ".tsx" else tree_sitter_typescript.language_typescript()
    else:
        language = "javascript"
        grammar = tree_sitter_javascript.language()
    return tree_sitter.Parser(tree_sitter.Language(grammar)), language


def _walk(root: tree_sitter.Node) -> Iterable[tree_sitter.Node]:
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.named_children))


def _text(source: bytes, node: tree_sitter.Node) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _field(node: tree_sitter.Node, name: str) -> Optional[tree_sitter.Node]:
    try:
        return node.child_by_field_name(name)
    except Exception:
        return None


def _call_name(source: bytes, node: tree_sitter.Node) -> str:
    function = _field(node, "function")
    return _text(source, function or node).split("(", 1)[0].strip()


def _same_span(node: Any, syntax: tree_sitter.Node) -> bool:
    return int(getattr(node, "start_byte", -1)) == int(syntax.start_byte) and int(getattr(node, "end_byte", -1)) == int(syntax.end_byte)


def _contains_span(node: Any, syntax: tree_sitter.Node) -> bool:
    return int(getattr(node, "start_byte", -1)) <= int(syntax.start_byte) and int(getattr(node, "end_byte", -1)) >= int(syntax.end_byte)


def _ast_terminal(node: Optional[tree_sitter.Node]) -> bool:
    """Conservative syntax test for a body with no normal continuation."""

    if node is None:
        return False
    if node.type in {"return_statement", "throw_statement", "break_statement"}:
        return True
    if node.type in {"statement_block", "program"}:
        children = list(node.named_children)
        return bool(children) and _ast_terminal(children[-1])
    if node.type == "if_statement":
        return _ast_terminal(_field(node, "consequence")) and _ast_terminal(_field(node, "alternative"))
    return False


def _module_syntax(source: bytes, root: tree_sitter.Node) -> list[tuple[str, tree_sitter.Node]]:
    result: list[tuple[str, tree_sitter.Node]] = []
    for node in _walk(root):
        if node.type == "import_statement":
            result.append(("esm_import", node))
            continue
        if node.type == "export_statement":
            result.append(("esm_export", node))
            continue
        if node.type == "call_expression" and _call_name(source, node) == "require":
            arguments = _field(node, "arguments")
            children = list(arguments.named_children) if arguments is not None else []
            form = "commonjs_require_static" if len(children) == 1 and children[0].type in {
                "string", "template_string"
            } else "commonjs_require_dynamic"
            result.append((form, node))
            continue
        if node.type != "assignment_expression":
            continue
        expression = _text(source, node).strip()
        lowered = expression.lower()
        if lowered.startswith("module.exports") or lowered.startswith("exports."):
            result.append(("commonjs_export", node))
        elif "module.exports" in lowered or "exports." in lowered:
            result.append(("commonjs_export_nested", node))
    return result


def _loop_alignment(graph: CPGGraph, root: tree_sitter.Node) -> dict[str, Any]:
    syntax_loops = [node for node in _walk(root) if node.type in LOOP_TYPES]
    cpg_loops = [node for node in graph.nodes.values() if node.node_type == NodeType.LOOP_STMT]
    matched: list[int] = []
    expected_backedge_loops: list[int] = []
    backedge_by_loop: dict[int, int] = {}
    cfg_edges = [edge for edge in graph.edges if edge.edge_type == "CFG"]
    for syntax in syntax_loops:
        match = next((node for node in cpg_loops if _same_span(node, syntax)), None)
        if match is None:
            continue
        matched.append(int(match.node_id))
        body = _field(syntax, "body")
        if not _ast_terminal(body):
            expected_backedge_loops.append(int(match.node_id))
        backedge_by_loop[int(match.node_id)] = sum(
            1
            for edge in cfg_edges
            if int(edge.target_id) == int(match.node_id)
            and int(getattr(graph.nodes.get(edge.source_id), "start_byte", -1)) > int(match.start_byte)
        )
    loop_count = len(syntax_loops)
    matched_count = len(matched)
    backedge_count = sum(
        int(backedge_by_loop.get(loop_id, 0) > 0)
        for loop_id in expected_backedge_loops
    )
    return {
        "syntax_loop_count": loop_count,
        "cpg_loop_count": len(cpg_loops),
        "exact_loop_span_match_count": matched_count,
        "loop_span_match_rate": matched_count / loop_count if loop_count else 1.0,
        "backedge_expected_loop_count": len(expected_backedge_loops),
        "loops_with_real_cfg_backedge": backedge_count,
        "cfg_backedge_coverage": backedge_count / len(expected_backedge_loops) if expected_backedge_loops else 1.0,
        "backedge_source_counts": {str(key): int(value) for key, value in sorted(backedge_by_loop.items())},
    }


def _function_binding_name(source: bytes, node: tree_sitter.Node) -> str:
    name = _field(node, "name")
    if name is not None:
        value = _text(source, name).strip()
        if value:
            return value
    parent = getattr(node, "parent", None)
    if parent is not None and parent.type == "variable_declarator":
        declared = _field(parent, "name")
        if declared is not None:
            value = _text(source, declared).strip()
            if value and value.isidentifier():
                return value
    return ""


def _interprocedural_alignment(graph: CPGGraph, source: bytes, root: tree_sitter.Node) -> dict[str, Any]:
    """Check local CALL edges and their parameter/return contracts."""

    call_edges = []
    for edge in graph.edges:
        if edge.edge_type != "CALL":
            continue
        caller_node = graph.nodes.get(edge.source_id)
        target = graph.nodes.get(edge.target_id)
        if caller_node is None or target is None or target.node_type != NodeType.FUNCTION_DEF:
            continue
        # Embedded function values receive a structural CALL relation too.
        # They are module/object construction facts, not invocation sites.
        if not caller_node.calls and not (caller_node.semantic_fact or {}).get("call_site"):
            continue
        call_edges.append(edge)

    named_functions = {
        _function_binding_name(source, node)
        for node in _walk(root)
        if node.type in FUNCTION_TYPES and _function_binding_name(source, node)
    }
    named_calls = [
        node
        for node in _walk(root)
        if node.type == "call_expression" and _call_name(source, node) in named_functions
    ]
    named_call_bindings: list[tuple[tree_sitter.Node, Any]] = []
    for syntax_call in named_calls:
        for edge in call_edges:
            caller = graph.nodes.get(edge.source_id)
            callee = graph.nodes.get(edge.target_id)
            if caller is None or callee is None:
                continue
            if not _contains_span(caller, syntax_call):
                continue
            if str(callee.scope_qualname).rsplit(".", 1)[-1] != _call_name(source, syntax_call):
                continue
            named_call_bindings.append((syntax_call, edge))
            break

    parameter_edges = [edge for edge in graph.edges if edge.edge_type == "PARAM_IN"]
    return_edges = [edge for edge in graph.edges if edge.edge_type == "RETURN"]
    parameter_complete = 0
    return_complete = 0
    contract_complete = 0
    for edge in call_edges:
        target = graph.nodes[edge.target_id]
        scope = str(target.scope_qualname)
        parameter_ids = set(int(value) for value in graph.function_parameters.get(scope, ()))
        return_ids = set(int(value) for value in graph.function_returns.get(scope, ()))
        bound_parameters = {
            int(item.target_id)
            for item in parameter_edges
            if int(item.source_id) == int(edge.source_id)
        }
        bound_returns = {
            int(item.source_id)
            for item in return_edges
            if int(item.target_id) == int(edge.source_id)
        }
        param_ok = parameter_ids.issubset(bound_parameters)
        return_ok = not return_ids or return_ids.issubset(bound_returns)
        parameter_complete += int(param_ok)
        return_complete += int(return_ok)
        contract_complete += int(param_ok and return_ok)
    count = len(call_edges)
    named_parameter_complete = 0
    named_return_complete = 0
    named_contract_complete = 0
    for _, edge in named_call_bindings:
        target = graph.nodes[edge.target_id]
        scope = str(target.scope_qualname)
        parameter_ids = set(int(value) for value in graph.function_parameters.get(scope, ()))
        return_ids = set(int(value) for value in graph.function_returns.get(scope, ()))
        bound_parameters = {int(item.target_id) for item in parameter_edges if int(item.source_id) == int(edge.source_id)}
        bound_returns = {int(item.source_id) for item in return_edges if int(item.target_id) == int(edge.source_id)}
        param_ok = parameter_ids.issubset(bound_parameters)
        return_ok = not return_ids or return_ids.issubset(bound_returns)
        named_parameter_complete += int(param_ok)
        named_return_complete += int(return_ok)
        named_contract_complete += int(param_ok and return_ok)
    named_count = len(named_calls)
    named_bound_count = len(named_call_bindings)
    return {
        "local_call_edge_count": count,
        "param_in_edge_count": len(parameter_edges),
        "return_edge_count": len(return_edges),
        "call_parameter_contract_rate": parameter_complete / count if count else 1.0,
        "call_return_contract_rate": return_complete / count if count else 1.0,
        "call_contract_complete_rate": contract_complete / count if count else 1.0,
        "named_syntax_local_call_count": named_count,
        "named_syntax_local_call_bound_count": named_bound_count,
        "named_call_binding_rate": named_bound_count / named_count if named_count else 1.0,
        "named_call_parameter_contract_rate": named_parameter_complete / named_bound_count if named_bound_count else 1.0,
        "named_call_return_contract_rate": named_return_complete / named_bound_count if named_bound_count else 1.0,
        "named_call_contract_complete_rate": named_contract_complete / named_bound_count if named_bound_count else 1.0,
        "function_definition_count": sum(node.node_type == NodeType.FUNCTION_DEF for node in graph.nodes.values()),
    }


def _module_alignment(graph: CPGGraph, source: bytes, root: tree_sitter.Node) -> dict[str, Any]:
    syntax = _module_syntax(source, root)
    facts = [
        (node, (node.semantic_fact or {}).get("module_export_form"), (node.semantic_fact or {}).get("module_import_form"))
        for node in graph.nodes.values()
        if (node.semantic_fact or {}).get("module_boundary")
    ]
    exact_matches = 0
    matched_by_form: dict[str, int] = defaultdict(int)
    for form, syntax_node in syntax:
        match = None
        for cpg_node, export_form, import_form in facts:
            matches_export = form.startswith("commonjs_export") and export_form in {"commonjs", "commonjs_nested"}
            matches_esm_export = form == "esm_export" and export_form == "esm"
            matches_import = form.startswith("commonjs_require") and import_form and "commonjs_require" in import_form
            matches_esm_import = form == "esm_import" and import_form == "esm"
            if (matches_export or matches_esm_export or matches_import or matches_esm_import) and (
                _same_span(cpg_node, syntax_node) or _contains_span(cpg_node, syntax_node)
            ):
                match = cpg_node
                break
        if match is not None:
            exact_matches += 1
            matched_by_form[form] += 1
    import_count = sum(form.endswith("import") or form.startswith("commonjs_require") for form, _ in syntax)
    export_count = sum(form.endswith("export") or form.startswith("commonjs_export") for form, _ in syntax)
    return {
        "syntax_boundary_count": len(syntax),
        "syntax_import_count": import_count,
        "syntax_export_count": export_count,
        "cpg_module_boundary_node_count": len(facts),
        "exact_or_containing_boundary_match_count": exact_matches,
        "boundary_alignment_rate": exact_matches / len(syntax) if syntax else 1.0,
        "matched_by_form": dict(sorted(matched_by_form.items())),
        "cpg_export_fact_count": sum(bool(export_form) for _, export_form, _ in facts),
        "cpg_import_fact_count": sum(bool(import_form) for _, _, import_form in facts),
    }


def audit_file(path: Path, relative_path: str = "") -> dict[str, Any]:
    """Audit one bounded local JavaScript file and return metadata only."""

    rel = relative_path or path.name
    try:
        size = int(path.stat().st_size)
    except OSError:
        return {"status": "error", "relative_path": rel, "reason": "stat_failed"}
    if size > MAX_FILE_BYTES:
        return {"status": "capacity_blocked", "relative_path": rel, "bytes": size, "reason": "file_too_large"}
    try:
        source = path.read_bytes()
    except OSError:
        return {"status": "error", "relative_path": rel, "bytes": size, "reason": "read_failed"}
    parser, language = _parser_for(path)
    tree = parser.parse(source)
    try:
        graph = JavaScriptCPGBuilder(
            source.decode("utf-8", errors="replace"),
            file_path=rel,
            language=language,
        ).build()
    except Exception as exc:
        return {
            "status": "error",
            "relative_path": rel,
            "bytes": size,
            "source_sha256": _sha256_bytes(source),
            "reason": "cpg_build_failed",
            "error_type": type(exc).__name__,
        }
    loops = _loop_alignment(graph, tree.root_node)
    interproc = _interprocedural_alignment(graph, source, tree.root_node)
    modules = _module_alignment(graph, source, tree.root_node)
    syntax_error = bool(tree.root_node.has_error)
    return {
        "status": "completed_with_syntax_error" if syntax_error else "completed",
        "relative_path": rel,
        "bytes": size,
        "source_sha256": _sha256_bytes(source),
        "language": language,
        "syntax_error": syntax_error,
        "graph_node_count": len(graph.nodes),
        "graph_edge_count": len(graph.edges),
        "loop_alignment": loops,
        "interprocedural_alignment": interproc,
        "module_alignment": modules,
        "diagnostic_count": len(graph.diagnostics),
    }


def audit_tree(tree: Path, *, max_files: int = MAX_FILES) -> dict[str, Any]:
    """Audit all bounded source files in a local extracted package tree."""

    if not tree.is_dir():
        return {"status": "error", "reason": "tree_missing", "file_count": 0, "files": []}
    candidates = [
        path
        for path in sorted(tree.rglob("*"))
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in ALLOWED_EXTENSIONS
        and "node_modules" not in path.parts
        and not path.name.endswith((".min.js", ".min.cjs", ".min.mjs"))
    ]
    skipped = max(0, len(candidates) - max(1, int(max_files)))
    rows = [
        audit_file(path, path.relative_to(tree).as_posix())
        for path in candidates[: max(1, int(max_files))]
    ]
    counts = {
        "discovered": len(candidates),
        "considered": len(rows),
        "skipped_file_limit": skipped,
        "completed": sum(row.get("status", "").startswith("completed") for row in rows),
        "capacity_blocked": sum(row.get("status") == "capacity_blocked" for row in rows),
        "errors": sum(row.get("status") == "error" for row in rows),
        "syntax_error_files": sum(bool(row.get("syntax_error")) for row in rows),
    }
    loop_rows = [row.get("loop_alignment", {}) for row in rows if row.get("status", "").startswith("completed")]
    call_rows = [row.get("interprocedural_alignment", {}) for row in rows if row.get("status", "").startswith("completed")]
    module_rows = [row.get("module_alignment", {}) for row in rows if row.get("status", "").startswith("completed")]

    def weighted_rate(items: Sequence[Mapping[str, Any]], numerator: str, denominator: str) -> float:
        den = sum(int(item.get(denominator, 0) or 0) for item in items)
        num = sum(int(item.get(numerator, 0) or 0) for item in items)
        return num / den if den else 1.0

    summary = {
        "loop_syntax_count": sum(int(item.get("syntax_loop_count", 0) or 0) for item in loop_rows),
        "loop_cpg_count": sum(int(item.get("exact_loop_span_match_count", 0) or 0) for item in loop_rows),
        "loop_backedge_expected_count": sum(int(item.get("backedge_expected_loop_count", 0) or 0) for item in loop_rows),
        "loop_span_alignment_rate": weighted_rate(loop_rows, "exact_loop_span_match_count", "syntax_loop_count"),
        "loop_backedge_coverage": weighted_rate(loop_rows, "loops_with_real_cfg_backedge", "backedge_expected_loop_count"),
        "call_parameter_contract_rate": sum(float(item.get("call_parameter_contract_rate", 1.0)) for item in call_rows) / len(call_rows) if call_rows else 1.0,
        "call_return_contract_rate": sum(float(item.get("call_return_contract_rate", 1.0)) for item in call_rows) / len(call_rows) if call_rows else 1.0,
        "call_contract_complete_rate": sum(float(item.get("call_contract_complete_rate", 1.0)) for item in call_rows) / len(call_rows) if call_rows else 1.0,
        "named_local_call_count": sum(int(item.get("named_syntax_local_call_count", 0) or 0) for item in call_rows),
        "named_call_binding_rate_mean": sum(float(item.get("named_call_binding_rate", 1.0)) for item in call_rows) / len(call_rows) if call_rows else 1.0,
        "named_call_contract_complete_rate_mean": sum(float(item.get("named_call_contract_complete_rate", 1.0)) for item in call_rows) / len(call_rows) if call_rows else 1.0,
        "module_syntax_count": sum(int(item.get("syntax_boundary_count", 0) or 0) for item in module_rows),
        "module_boundary_alignment_rate": weighted_rate(module_rows, "exact_or_containing_boundary_match_count", "syntax_boundary_count"),
        "module_boundary_syntax_count": sum(int(item.get("syntax_boundary_count", 0) or 0) for item in module_rows),
        "local_call_edge_count": sum(int(item.get("local_call_edge_count", 0) or 0) for item in call_rows),
    }
    body = {"status": "completed", "counts": counts, "summary": summary, "files": rows}
    body["content_sha256"] = _digest(body)
    return body


__all__ = ["ALLOWED_EXTENSIONS", "MAX_FILE_BYTES", "MAX_FILES", "audit_file", "audit_tree"]
