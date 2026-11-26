"""One-shot, read-only AST/CFG/DFG/CPG diagnostics for JavaScript/TypeScript.

This module is deliberately an inspection tool, not a scanner or an
execution harness.  It parses source with Tree-sitter and the existing CPG
adapters, then returns bounded, deterministic evidence for a human reviewer.
The anonymous model projection is kept separate from the human audit view and
never invokes a model or stores source text.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import tree_sitter
import tree_sitter_javascript
import tree_sitter_typescript

from app.abstract_logic_input import AbstractSyntax
from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.cpg_engine.javascript_package import JavaScriptPackageGraph
from app.cpg_engine.semantic_logic_evidence import SemanticLogicEvidenceAnalyzer
from app.anonymous_logic_projection import (
    RepresentationError,
    build_compact_logic_graph,
    build_logic_graph,
)


DIAGNOSTIC_SCHEMA = "pg584-cpg-diagnostic-v1"
SUPPORTED_EXTENSIONS = (".js", ".cjs", ".mjs", ".jsx", ".ts", ".cts", ".mts", ".tsx")
MAX_FILES = 64
MAX_TOTAL_SOURCE_BYTES = 8 * 1024 * 1024
MAX_FILE_SOURCE_BYTES = 4 * 1024 * 1024
MAX_AST_NODES = 120_000
MAX_SOURCE_PREVIEW_LINES = 8_000
_FORBIDDEN_MODEL_FIELDS = (
    "cve",
    "payload",
    "evaluator",
    "oracle",
    "raw_response",
    "response_body",
    "url",
)


class DiagnosticError(ValueError):
    """Raised when the diagnostic contract cannot be fulfilled safely."""


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    """Convert parser facts to bounded JSON without serialising AST objects."""

    if depth > 5:
        return "<depth_limited>"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth=depth + 1) for item in value[:128]]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_safe(item, depth=depth + 1) for item in value), key=str)[:128]
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item, depth=depth + 1)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))[:128]
        }
    return str(value)


def normalize_source_path(path: str) -> str:
    """Accept only a relative upload path; reject traversal and drive paths."""

    value = str(path or "").replace("\\", "/").strip()
    if not value or value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        raise DiagnosticError("invalid_relative_source_path")
    pieces = [piece for piece in PurePosixPath(value).parts if piece not in ("", ".")]
    if not pieces or any(piece == ".." for piece in pieces):
        raise DiagnosticError("path_traversal_or_empty_source_path")
    normalised = "/".join(pieces)
    if normalised.lower() != "package.json" and not normalised.lower().endswith(SUPPORTED_EXTENSIONS):
        raise DiagnosticError(f"unsupported_source_extension:{normalised}")
    return normalised


def normalize_source_files(files: Mapping[str, str]) -> Dict[str, str]:
    """Validate and deterministically normalise a source map."""

    if not files or len(files) > MAX_FILES:
        raise DiagnosticError("file_count_out_of_bounds")
    result: Dict[str, str] = {}
    total = 0
    for raw_path, source in files.items():
        path = normalize_source_path(str(raw_path))
        if path in result:
            raise DiagnosticError(f"duplicate_source_path:{path}")
        if not isinstance(source, str):
            raise DiagnosticError(f"source_is_not_text:{path}")
        size = len(source.encode("utf-8"))
        if size > MAX_FILE_SOURCE_BYTES:
            raise DiagnosticError(f"file_source_capacity_exceeded:{path}")
        total += size
        if total > MAX_TOTAL_SOURCE_BYTES:
            raise DiagnosticError("total_source_capacity_exceeded")
        result[path] = source
    return dict(sorted(result.items()))


def _language_for_path(path: str) -> str:
    return "typescript" if path.lower().endswith((".ts", ".tsx", ".cts", ".mts")) else "javascript"


def _parser_for(language: str) -> tree_sitter.Parser:
    grammar = (
        tree_sitter_typescript.language_typescript()
        if language == "typescript"
        else tree_sitter_javascript.language()
    )
    return tree_sitter.Parser(tree_sitter.Language(grammar))


def _span(node: Any) -> Dict[str, int]:
    start_point = getattr(node, "start_point", (0, 0))
    end_point = getattr(node, "end_point", start_point)
    return {
        "start_line": int(start_point[0]) + 1,
        "end_line": int(end_point[0]) + 1,
        # Tree-sitter columns are byte columns for the UTF-8 input.
        "start_column_byte": int(start_point[1]),
        "end_column_byte": int(end_point[1]),
        "start_byte": int(getattr(node, "start_byte", -1)),
        "end_byte": int(getattr(node, "end_byte", -1)),
    }


def _source_line_preview(source: str, line_number: int) -> str:
    lines = source.splitlines()
    if 1 <= line_number <= len(lines):
        return lines[line_number - 1]
    return ""


def _ast_snapshot(source: str, language: str, *, include_source: bool) -> Dict[str, Any]:
    """Return a concrete Tree-sitter AST snapshot with exact parent links."""

    parser = _parser_for(language)
    tree = parser.parse(source.encode("utf-8"))
    root = tree.root_node
    rows: List[Dict[str, Any]] = []
    stack: List[Tuple[Any, Optional[int], int]] = [(root, None, 0)]
    error_nodes = 0
    missing_nodes = 0
    covered_lines: set[int] = set()
    while stack:
        node, parent_id, depth = stack.pop()
        if len(rows) >= MAX_AST_NODES:
            raise DiagnosticError("ast_node_capacity_exceeded")
        ast_id = len(rows)
        span = _span(node)
        for line in range(span["start_line"], span["end_line"] + 1):
            covered_lines.add(line)
        is_error = bool(getattr(node, "type", "") == "ERROR")
        is_missing = bool(getattr(node, "is_missing", False))
        error_nodes += int(is_error)
        missing_nodes += int(is_missing)
        row: Dict[str, Any] = {
            "ast_id": ast_id,
            "type": str(getattr(node, "type", "")),
            "named": bool(getattr(node, "is_named", False)),
            "parent_ast_id": parent_id,
            "depth": depth,
            "span": span,
            "has_error": bool(getattr(node, "has_error", False)),
            "is_error_node": is_error,
            "is_missing": is_missing,
            "child_count": len(getattr(node, "children", ()) or ()),
        }
        if include_source:
            row["line_preview"] = _source_line_preview(source, span["start_line"])
        rows.append(row)
        children = list(getattr(node, "children", ()) or ())
        for child in reversed(children):
            stack.append((child, ast_id, depth + 1))

    line_count = len(source.splitlines())
    return {
        "available": True,
        "root_type": str(getattr(root, "type", "")),
        "root_has_error": bool(getattr(root, "has_error", False)),
        "node_count": len(rows),
        "error_node_count": error_nodes,
        "missing_node_count": missing_nodes,
        "covered_line_count": len(covered_lines),
        "line_count": line_count,
        "nodes": rows,
    }


def _node_span_row(node: CPGNode, source: str, *, include_source: bool) -> Dict[str, Any]:
    ast_node = getattr(node, "ast_node", None)
    span = _span(ast_node) if ast_node is not None else {
        "start_line": int(node.line_num),
        "end_line": int(node.end_line or node.line_num),
        "start_column_byte": 0,
        "end_column_byte": 0,
        "start_byte": int(node.start_byte),
        "end_byte": int(node.end_byte),
    }
    result: Dict[str, Any] = {
        "node_id": int(node.node_id),
        "kind": str(getattr(node.node_type, "value", node.node_type)),
        "ast_type": str(node.ast_type or getattr(ast_node, "type", "")),
        "span": span,
        "scope": str(node.scope_qualname or node.scope_id or ""),
        "parent_id": node.parent_id,
        "ast_parent_id": node.ast_parent_id,
        # These are graph sets represented as lists on CPGNode.  Canonicalise
        # them at the audit boundary so repeated runs produce the same JSON
        # and evidence hash even when an upstream resolver visits a set in a
        # different order.
        "definitions": sorted(str(value) for value in node.var_defs),
        "uses": sorted(str(value) for value in node.var_uses),
        "calls": sorted(str(value) for value in node.calls),
        "cfg_next": sorted(int(value) for value in node.cfg_next),
        "cfg_prev": sorted(int(value) for value in node.cfg_prev),
        "dfg_sources": sorted(int(value) for value in node.dfg_sources),
        "call_edge_targets": sorted(int(value) for value in node.call_edge_targets),
        "param_in_edges": _json_safe(
            sorted(node.param_in_edges, key=lambda value: repr(value))
        ),
        "return_out_edges": sorted(int(value) for value in node.return_out_edges),
        "control_dependencies": _json_safe(
            sorted(node.control_dependencies, key=lambda value: repr(value))
        ),
        "lock_context_ids": sorted(int(value) for value in node.lock_context_ids),
        "semantic_fact": _json_safe(node.semantic_fact),
    }
    if include_source:
        result["line_preview"] = _source_line_preview(source, int(node.line_num))
    return result


def _edge_row(
    source_id: int,
    target_id: int,
    relation: str,
    variable: Optional[str],
    nodes: Mapping[int, CPGNode],
) -> Dict[str, Any]:
    target = nodes.get(target_id)
    branch = None
    if target is not None:
        for guard_id, branch_name in target.control_dependencies:
            if int(guard_id) == int(source_id):
                branch = str(branch_name)
                break
    return {
        "source_id": int(source_id),
        "target_id": int(target_id),
        "relation": str(relation),
        "variable": variable,
        "branch": branch,
        "source_line": int(nodes[source_id].line_num) if source_id in nodes else None,
        "target_line": int(target.line_num) if target is not None else None,
    }


def _graph_snapshot(graph: CPGGraph, source: str, *, include_source: bool) -> Dict[str, Any]:
    nodes = {int(node_id): node for node_id, node in graph.nodes.items()}
    node_rows = [
        _node_span_row(node, source, include_source=include_source)
        for _, node in sorted(nodes.items())
    ]
    edge_rows = [
        _edge_row(edge.source_id, edge.target_id, edge.edge_type, edge.variable, nodes)
        for edge in sorted(
            graph.edges,
            key=lambda item: (int(item.source_id), int(item.target_id), str(item.edge_type), str(item.variable or "")),
        )
    ]
    cfg_edges = [edge for edge in edge_rows if edge["relation"] == "CFG"]
    dfg_edges = [edge for edge in edge_rows if edge["relation"] == "DFG"]
    call_edges = [edge for edge in edge_rows if edge["relation"] in {"CALL", "PARAM_IN", "RETURN"}]
    unresolved_uses: List[Dict[str, Any]] = []
    incoming_variables: Dict[int, set[str]] = {}
    for edge in dfg_edges:
        if edge["variable"]:
            incoming_variables.setdefault(int(edge["target_id"]), set()).add(str(edge["variable"]))
    for node in nodes.values():
        for variable in node.var_uses:
            if variable not in incoming_variables.get(int(node.node_id), set()):
                unresolved_uses.append({"node_id": int(node.node_id), "variable": variable, "line": int(node.line_num)})
    idom = getattr(graph, "_dominator_idom", {}) or {}
    exit_nodes = [int(node.node_id) for node in nodes.values() if not node.cfg_next]
    return {
        "available": True,
        "node_count": len(node_rows),
        "edge_count": len(edge_rows),
        "entry_node_id": graph.entry_node_id,
        "exit_node_ids": sorted(exit_nodes),
        "function_count": len(graph.function_nodes),
        "syntactic_return_nodes": {scope: list(ids) for scope, ids in graph.function_returns.items()},
        "effective_return_nodes": (None if graph.effective_function_returns is None else
                                   {scope: list(ids) for scope, ids in graph.effective_function_returns.items()}),
        "guard_node_ids": list(graph.guard_nodes),
        "sink_node_ids": list(graph.sink_nodes),
        "source_node_ids": list(graph.source_nodes),
        "diagnostics": list(graph.diagnostics),
        "dominator": {
            "computed": bool(getattr(graph, "_dominators_computed", False)),
            "materialized_set_count": len(graph.dom_tree),
            "immediate_dominator": {str(key): value for key, value in sorted(idom.items())},
        },
        "nodes": node_rows,
        "edges": edge_rows,
        "cfg": {
            "node_count": len(node_rows),
            "edge_count": len(cfg_edges),
            "edges": cfg_edges,
            **_local_reachability(graph),
        },
        "dfg": {
            "node_count": len(node_rows),
            "edge_count": len(dfg_edges),
            "edges": dfg_edges,
            "unresolved_use_count": len(unresolved_uses),
            "unresolved_uses": unresolved_uses[:256],
        },
        "call_relations": {
            "edge_count": len(call_edges),
            "edges": call_edges,
        },
    }


def _local_reachability(graph: CPGGraph) -> Dict[str, Any]:
    # Each function is analyzed assuming it is called. This is not a public
    # API reachability verdict. Do not connect independent function bodies.
    entries = {n.node_id for n in graph.nodes.values() if n.node_type == NodeType.FUNCTION_DEF}
    module_nodes = [n for n in graph.nodes.values() if not n.scope_qualname]
    if module_nodes:
        entries.add(min(module_nodes, key=lambda n: n.node_id).node_id)
    seen: set[int] = set()
    queue = list(entries)
    while queue:
        node_id = queue.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        node = graph.nodes.get(node_id)
        if node is not None:
            queue.extend(int(item) for item in node.cfg_next)
    unreachable = sorted(set(graph.nodes) - seen)
    return {"reachability_scope": "intraprocedural_all_function_entries",
            "public_api_reachability_evaluated": False,
            "entry_node_ids": sorted(entries),
            "unreachable_node_count": len(unreachable),
            "unreachable_node_ids": unreachable}


def _unreachable_count(graph: CPGGraph) -> int:
    return _local_reachability(graph)["unreachable_node_count"]


def _all_cpg_edges(package: JavaScriptPackageGraph) -> List[Dict[str, Any]]:
    nodes = SemanticLogicEvidenceAnalyzer._all_nodes(package)
    rows: List[Dict[str, Any]] = []
    for edge in SemanticLogicEvidenceAnalyzer._all_edges(package):
        rows.append(_edge_row(edge.source_node_id, edge.target_node_id, edge.relation, edge.variable, nodes))
    return rows


def _package_snapshot(package: JavaScriptPackageGraph, cpg_edges: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    imports = [item for values in package.imports_by_file.values() for item in values]
    unresolved_imports = [
        {"file": file_path, "specifier": item.source_module_specifier, "line": item.line_num}
        for file_path, values in package.imports_by_file.items()
        for item in values
        if not item.resolved_file
    ]
    relation_counts = Counter(str(edge.get("relation")) for edge in cpg_edges)
    return {
        "metadata": {
            "name": package.metadata.name,
            "version": package.metadata.version,
            "entry_files": list(package.metadata.entry_files),
            "main": package.metadata.main,
            "module": package.metadata.module,
            "exports_count": len(package.metadata.exports),
        },
        "file_count": len(package.file_subgraphs),
        "public_api_count": len(package.public_api_table),
        "public_api": [
            {
                "name": name,
                "defining_file": symbol.defining_file,
                "defining_node_id": symbol.defining_node_id,
                "is_function": symbol.is_function,
                "is_class": symbol.is_class,
            }
            for name, symbol in sorted(package.public_api_table.items())
        ],
        "import_count": len(imports),
        "resolved_import_count": sum(int(item.resolved_file is not None) for item in imports),
        "unresolved_imports": unresolved_imports[:256],
        "unresolved_dependency_count": len(package.unresolved_dependencies),
        "inter_module_call_count": len(package.inter_module_call_edges),
        "cross_module_dfg_count": len(package.cross_module_dfg_edges),
        "dynamic_opaque": bool(package.has_dynamic_opaque_construct),
        "dynamic_construct_details": list(package.dynamic_construct_details)[:256],
        "relation_counts": dict(sorted(relation_counts.items())),
        "edges": list(cpg_edges),
    }


def _coverage(source: str, ast_layer: Mapping[str, Any], graph: Optional[CPGGraph]) -> Dict[str, Any]:
    lines = source.splitlines()
    nonempty = {index for index, value in enumerate(lines, start=1) if value.strip()}
    ast_lines: set[int] = set()
    for row in ast_layer.get("nodes", ()):
        span = row.get("span", {})
        ast_lines.update(range(int(span.get("start_line", 0)), int(span.get("end_line", 0)) + 1))
    cpg_lines: set[int] = set()
    if graph is not None:
        for node in graph.nodes.values():
            cpg_lines.update(range(int(node.line_num), int(node.end_line or node.line_num) + 1))
    return {
        "nonempty_line_count": len(nonempty),
        "ast_covered_line_count": len(nonempty & ast_lines),
        "ast_uncovered_nonempty_lines": sorted(nonempty - ast_lines)[:256],
        "cpg_covered_line_count": len(nonempty & cpg_lines),
        "cpg_uncovered_nonempty_lines": sorted(nonempty - cpg_lines)[:256],
        "cpg_coverage_ratio": (len(nonempty & cpg_lines) / len(nonempty)) if nonempty else 1.0,
    }


def _anonymous_projection(files: Mapping[str, str], *, projection: str = "span") -> Dict[str, Any]:
    """Build only the model-facing anonymous representation summary."""

    try:
        builder = build_compact_logic_graph if projection == "owned_tokens" else build_logic_graph
        graph = builder(files, contract="", allow_unowned=projection == "owned_tokens")
    except (RepresentationError, ValueError, TypeError) as exc:
        return {
            "available": False,
            "model_invoked": False,
            "reason": str(exc),
            "schema": "anonymous-logic-syntax-unavailable",
        }
    tokens = [token for text in graph.texts for token in text.decode("ascii", errors="replace").split()]
    leaked = [token for token in tokens if any(term in token.lower() for term in _FORBIDDEN_MODEL_FIELDS)]
    return {
        "available": True,
        "model_invoked": False,
        "schema": (
            "pg584-logic-pairs-v5-compact-lexical-control"
            if projection == "owned_tokens"
            else "pg584-logic-pairs-v4-lexical-control"
        ),
        "projection": projection,
        "node_count": len(graph.texts),
        "edge_count": len(graph.edges),
        "scope_count": len(set(graph.scopes)),
        "token_count": len(tokens),
        "token_byte_count": sum(len(text) for text in graph.texts),
        "token_preview": tokens[:120],
        "forbidden_model_field_token_count": len(leaked),
        "forbidden_model_field_tokens": leaked[:32],
        "source_hash_count": len(graph.source_hashes),
        "raw_source_in_projection": False,
        "package_identity_in_projection": False,
        "answer_in_projection": False,
        "projection_stats": dict(graph.projection_stats),
    }


def _diagnoses(
    files: Mapping[str, str],
    ast_layers: Mapping[str, Mapping[str, Any]],
    graphs: Mapping[str, CPGGraph],
    package: Optional[JavaScriptPackageGraph],
    projection: Mapping[str, Any],
    compact_projection: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    parse_errors = sum(int(layer.get("error_node_count", 0)) for layer in ast_layers.values())
    missing_nodes = sum(int(layer.get("missing_node_count", 0)) for layer in ast_layers.values())
    if parse_errors or missing_nodes:
        results.append({
            "severity": "high",
            "category": "ast_parser_loss",
            "title": "AST 中存在错误或缺失节点",
            "evidence_refs": [f"ast:{path}:error_node_count={layer.get('error_node_count', 0)}" for path, layer in ast_layers.items() if layer.get("error_node_count")],
            "explanation": "后续 CFG/DFG/CPG 只能建立在不完整语法树上；先修复解析错误，不把下游 UNKNOWN 当成模型能力失败。",
        })
    for path, graph in graphs.items():
        cfg_edges = [edge for edge in graph.edges if edge.edge_type == "CFG"]
        dfg_edges = [edge for edge in graph.edges if edge.edge_type == "DFG"]
        unresolved = sum(
            1
            for node in graph.nodes.values()
            for variable in node.var_uses
            if not any(edge.target_id == node.node_id and edge.variable == variable for edge in dfg_edges)
        )
        if graph.nodes and not cfg_edges and len(graph.nodes) > 1:
            results.append({
                "severity": "high",
                "category": "cfg_connectivity_loss",
                "title": "CPG 节点存在，但 CFG 没有形成有向连线",
                "evidence_refs": [f"cpg:{path}:node_count={len(graph.nodes)}", f"cfg:{path}:edge_count=0"],
                "explanation": "模型无法从孤立节点恢复分支、返回和副作用顺序；检查语句访问器与函数作用域切换。",
            })
        if unresolved:
            results.append({
                "severity": "medium",
                "category": "dfg_binding_gap",
                "title": "部分变量使用没有可追溯的 DFG 来源",
                "evidence_refs": [f"dfg:{path}:unresolved_use_count={unresolved}"],
                "explanation": "这可能是外部全局、属性解构、别名或真实数据流缺失；需要查看 unresolved_uses，而不是依据变量名猜测。",
            })
        calls = [node for node in graph.nodes.values() if node.calls]
        unresolved_calls = [node for node in calls if not node.call_edge_targets]
        if unresolved_calls:
            results.append({
                "severity": "medium",
                "category": "cpg_call_resolution_gap",
                "title": "存在调用事实，但没有唯一的静态目标",
                "evidence_refs": [f"cpg:{path}:unresolved_call_nodes={len(unresolved_calls)}"],
                "explanation": "跨函数证据会在这里断开；动态分发、成员调用或外部依赖应保持 UNKNOWN，不应硬绑定到同名函数。",
            })
    if package is not None:
        if package.unresolved_dependencies or package.dynamic_construct_details:
            results.append({
                "severity": "medium",
                "category": "package_resolution_gap",
                "title": "包级调用/导入图存在未解析或不透明语义",
                "evidence_refs": [
                    f"package:unresolved_dependencies={len(package.unresolved_dependencies)}",
                    f"package:dynamic_opaque={int(bool(package.dynamic_construct_details))}",
                ],
                "explanation": "跨文件根因只能标记为 UNKNOWN，不能用入口文件或函数名替代真实调用链。",
            })
    if not projection.get("available", False):
        results.append({
            "severity": "medium",
            "category": "anonymous_projection_blocked",
            "title": "匿名模型投影被容量、解析或不透明语义阻断",
            "evidence_refs": [f"projection:reason={projection.get('reason', 'unknown')}"],
            "explanation": "这表示输入契约没有满足，不表示模型判断错误；先解决可观测性和表示完整性。",
        })
    if projection.get("available") and compact_projection.get("available"):
        source_bytes = sum(len(value.encode("utf-8")) for value in files.values())
        legacy_bytes = int(projection.get("token_byte_count", 0))
        compact_bytes = int(compact_projection.get("token_byte_count", 0))
        inflation = legacy_bytes / max(1, source_bytes)
        if inflation >= 8.0 and compact_bytes < legacy_bytes:
            results.append({
                "severity": "high",
                "category": "projection_token_inflation",
                "title": "匿名投影重复展开了大量 AST 子树",
                "evidence_refs": [
                    f"projection:legacy_bytes={legacy_bytes}",
                    f"projection:compact_bytes={compact_bytes}",
                    f"projection:source_bytes={source_bytes}",
                    f"projection:inflation_ratio={inflation:.3f}",
                ],
                "explanation": "同一源码终端被多个祖先节点重复编码，会先耗尽长上下文并稀释 CFG/DFG 因果信号；应把 compact 投影作为独立消融，不把压缩结果冒充能力提升。",
            })
        ownership_gap = int(
            (compact_projection.get("projection_stats") or {}).get("unowned_terminal_count", 0)
        )
        if ownership_gap:
            results.append({
                "severity": "high",
                "category": "compact_projection_ownership_gap",
                "title": "部分匿名语法终端没有归属到 CPG 节点",
                "evidence_refs": [f"projection:unowned_terminal_count={ownership_gap}"],
                "explanation": "压缩投影不会静默丢弃这些事实；先修复 AST/CPG 覆盖或保留 UNKNOWN，再进行模型训练。",
            })
    if projection.get("forbidden_model_field_token_count", 0):
        results.append({
            "severity": "critical",
            "category": "projection_firewall_violation",
            "title": "匿名投影 token 中出现禁用字段词",
            "evidence_refs": [f"projection:forbidden_token_count={projection.get('forbidden_model_field_token_count')}"],
            "explanation": "停止训练或推理，检查匿名化实现；诊断报告只应保留结构 token，不应泄露答案或目标身份。",
        })
    if not results:
        results.append({
            "severity": "info",
            "category": "no_structural_gap_detected",
            "title": "当前样本未发现明显结构缺口",
            "evidence_refs": ["ast/cfg/dfg/cpg:basic_checks_passed"],
            "explanation": "这不是漏洞结论，也不是模型能力结论；还需要行为证据和独立评测。",
        })
    return results


def analyze_files(files: Mapping[str, str], *, include_source: bool = False) -> Dict[str, Any]:
    """Analyze JS/TS source without executing it or contacting any service."""

    normalized = normalize_source_files(files)
    ast_layers: Dict[str, Dict[str, Any]] = {}
    for path, source in normalized.items():
        if path.lower() == "package.json":
            # package.json is package metadata, not executable JavaScript.  It
            # is consumed by the package resolver but must not become fake
            # AST/CFG/DFG evidence.
            ast_layers[path] = {
                "available": False,
                "reason": "package_metadata_not_executable_source",
                "root_type": "",
                "root_has_error": False,
                "node_count": 0,
                "error_node_count": 0,
                "missing_node_count": 0,
                "covered_line_count": 0,
                "line_count": len(source.splitlines()),
                "nodes": [],
            }
        else:
            ast_layers[path] = _ast_snapshot(source, _language_for_path(path), include_source=include_source)

    package: Optional[JavaScriptPackageGraph] = None
    package_error = ""
    try:
        package = JavaScriptPackageGraph.build_from_files(dict(normalized))
    except Exception as exc:  # keep the human diagnostic useful if one adapter fails
        package_error = f"{type(exc).__name__}: {exc}"

    graphs: Dict[str, CPGGraph] = {}
    graph_errors: Dict[str, str] = {}
    if package is not None:
        graphs.update(package.file_subgraphs)
    else:
        # Fallback still parses each file independently; no cross-file claim is made.
        next_id = 0
        for path, source in normalized.items():
            try:
                graph = JavaScriptCPGBuilder(
                    source,
                    file_path=path,
                    language=_language_for_path(path),
                    start_node_id=next_id,
                ).build()
                graphs[path] = graph
                next_id += len(graph.nodes) + 10
            except Exception as exc:
                graph_errors[path] = f"{type(exc).__name__}: {exc}"

    file_rows: List[Dict[str, Any]] = []
    for path, source in normalized.items():
        graph = graphs.get(path)
        row: Dict[str, Any] = {
            "path": path,
            "language": _language_for_path(path),
            "bytes": len(source.encode("utf-8")),
            "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "line_count": len(source.splitlines()),
            "ast": ast_layers[path],
            "coverage": _coverage(source, ast_layers[path], graph),
        }
        if graph is not None:
            row["cpg"] = _graph_snapshot(graph, source, include_source=include_source)
        else:
            row["cpg"] = {"available": False, "reason": graph_errors.get(path, package_error or "unavailable")}
        if include_source:
            lines = source.splitlines()
            row["source_lines"] = [
                {"line": index, "text": value}
                for index, value in enumerate(lines[:MAX_SOURCE_PREVIEW_LINES], start=1)
            ]
            row["source_preview_truncated"] = len(lines) > MAX_SOURCE_PREVIEW_LINES
        file_rows.append(row)

    cpg_edges = _all_cpg_edges(package) if package is not None else [
        edge
        for path, graph in graphs.items()
        for edge in _graph_snapshot(graph, normalized[path], include_source=False)["edges"]
    ]
    all_nodes = sum(len(graph.nodes) for graph in graphs.values())
    projection = _anonymous_projection(normalized)
    compact_projection = _anonymous_projection(normalized, projection="owned_tokens")
    diagnosis = _diagnoses(normalized, ast_layers, graphs, package, projection, compact_projection)
    ast_error_count = sum(int(layer.get("error_node_count", 0)) for layer in ast_layers.values())
    cpg_edge_counts = Counter(str(edge.get("relation")) for edge in cpg_edges)
    return {
        "schema": DIAGNOSTIC_SCHEMA,
        "mode": "read_only_static_diagnostic",
        "model_invoked": False,
        "code_executed": False,
        "network_access": False,
        # The API response is held by the browser for the human audit view;
        # this endpoint never writes source to a report, database, or cache.
        "raw_source_returned_to_human": bool(include_source),
        "raw_source_persisted": False,
        "human_audit_view": bool(include_source),
        "input": {
            "file_count": len(normalized),
            "total_bytes": sum(len(source.encode("utf-8")) for source in normalized.values()),
            "files": [
                {"path": path, "bytes": len(source.encode("utf-8")), "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
                for path, source in normalized.items()
            ],
        },
        "summary": {
            "file_count": len(normalized),
            "ast_node_count": sum(int(layer.get("node_count", 0)) for layer in ast_layers.values()),
            "ast_error_node_count": ast_error_count,
            "cpg_node_count": all_nodes,
            "cpg_edge_count": len(cpg_edges),
            "cpg_relation_counts": dict(sorted(cpg_edge_counts.items())),
            "diagnosis_count": len(diagnosis),
            "anonymous_legacy_token_count": projection.get("token_count", 0),
            "anonymous_legacy_token_byte_count": projection.get("token_byte_count", 0),
            "anonymous_compact_token_count": compact_projection.get("token_count", 0),
            "anonymous_compact_token_byte_count": compact_projection.get("token_byte_count", 0),
        },
        "files": file_rows,
        "package": _package_snapshot(package, cpg_edges) if package is not None else {
            "available": False,
            "reason": package_error or "package_graph_unavailable",
            "cross_file_claim_allowed": False,
        },
        "anonymous_projection": projection,
        "anonymous_projection_compact": compact_projection,
        "diagnosis": diagnosis,
        "audit_contract": {
            "no_execution": True,
            "no_network": True,
            "no_model_invocation": True,
            "model_context_contains_source": False,
            "model_context_contains_package_identity": False,
            "model_context_contains_answer": False,
            "capacity_overflow_is_explicit": True,
            "vulnerability_claim_allowed": False,
        },
    }


__all__ = [
    "DIAGNOSTIC_SCHEMA",
    "DiagnosticError",
    "analyze_files",
    "normalize_source_files",
    "normalize_source_path",
]
