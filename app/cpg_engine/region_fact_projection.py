"""Scope-preserving, bounded candidate facts for large JavaScript files.

This module is an evaluator-side companion to the anonymous high-granularity
projection.  It builds the same source-mapped regions used by the capacity
projector, extracts facts before releasing each region graph, and returns only
facts whose exact byte/AST/scope identity is requested by the caller.  It is
intended to repair the PG-578 window/scope mismatch; it is not a vulnerability
verdict and never executes package code or writes raw source.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import tree_sitter
import tree_sitter_javascript

from app.cpg_candidate_identity import _identity_digest, _scope_digest
from app.cpg_engine.high_granularity_projection import (
    ParsedGraph,
    _line_starts,
    _scope,
    extract_node_facts,
)
from app.cpg_engine.ast_dataflow import NodeType
from app.real_cpg_capacity_projection import (
    FUNCTION_TYPES,
    REGION_BYTES,
    MAX_SOURCE_BYTES,
    _build_region,
    _is_relevant_candidate,
    _line_at,
    _region_specs,
)
from app.real_cpg_window_projection import CandidateMeta


def _candidate_identity(candidate: CandidateMeta) -> str:
    return _identity_digest(
        file=str(candidate.file).replace("\\", "/"),
        start_byte=int(candidate.start_byte),
        end_byte=int(candidate.end_byte),
        node_type=str(candidate.node_type),
        ast_type=str(candidate.ast_type),
        scope_digest=_scope_digest(str(candidate.scope_qualname)),
    )


def _function_spans(root: tree_sitter.Node) -> set[tuple[int, int]]:
    spans: set[tuple[int, int]] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if str(node.type) in FUNCTION_TYPES:
            spans.add((int(node.start_byte), int(node.end_byte)))
        stack.extend(node.named_children)
    return spans


def _scope_contract(graph: Any, spec_kind: str) -> frozenset[str]:
    """Mark scopes whose local lexical identity is known for this region.

    A function chunk has a repeated, parser-valid header and therefore has a
    stable *local* scope name even though relations across chunks remain
    unknown.  This is deliberately different from claiming whole-function
    CFG/DFG completeness.
    """

    if str(spec_kind) in {"whole_file", "function", "function_chunk", "wrapped_function_expression", "wrapped_arrow_function", "wrapped_method_definition"}:
        return frozenset(_scope(node) for node in graph.nodes.values() if _scope(node))
    return frozenset()


def project_file_region_candidate_facts(
    path: Path,
    tree: Path,
    *,
    target_identity_digests: Iterable[str] | None = None,
    region_bytes: int = REGION_BYTES,
    max_source_bytes: int = MAX_SOURCE_BYTES,
) -> tuple[dict[str, dict[str, Any]], dict[str, int | str | bool]]:
    """Extract exact anonymous facts using the capacity region boundaries.

    ``target_identity_digests`` is an evaluator-side filter.  The returned
    mapping is keyed by identity digest and contains only the anonymous fact
    vector plus bounded parser status.  If omitted, all relevant candidates
    are returned; callers processing large files should provide the target
    set to keep memory bounded.
    """

    if path.is_symlink() or path.suffix.lower() not in {".js", ".cjs", ".mjs", ".jsx"}:
        raise ValueError("file is outside the JavaScript source allowlist")
    source = path.read_bytes()
    if len(source) > int(max_source_bytes):
        raise OverflowError("source_file_capacity_exceeded")
    relative = str(path.relative_to(tree)).replace("\\", "/")
    wanted = {str(value) for value in target_identity_digests} if target_identity_digests is not None else None
    parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
    syntax = parser.parse(source)
    starts = _line_starts(source)
    specs, region_stats = _region_specs(source, syntax.root_node, max(1024, int(region_bytes)))
    if len(source) <= int(region_bytes):
        # Keep this branch identical to the canonical high-granularity parser
        # so small-file and large-file facts are comparable.
        from app.real_cpg_capacity_projection import _exact_region

        specs = [_exact_region(source, 0, len(source), "whole_file")]
    function_spans = _function_spans(syntax.root_node)
    results: dict[str, dict[str, Any]] = {}
    region_failures = 0
    candidate_count = 0
    selected_count = 0
    nodes_seen = 0
    next_node_id = 0
    for spec in specs:
        built = _build_region(source, relative, spec, next_node_id, starts)
        if built.graph is None:
            region_failures += 1
            continue
        graph = built.graph
        next_node_id = max(next_node_id, max(graph.nodes, default=next_node_id - 1) + 1)
        nodes_seen += len(graph.nodes)
        complete_scopes = _scope_contract(graph, str(spec.kind))
        parsed = ParsedGraph(
            graph=graph,
            stats={"region_kind": str(spec.kind)},
            complete_scopes=complete_scopes,
        )
        facts = extract_node_facts(parsed)
        ordered = sorted(
            graph.nodes.values(),
            key=lambda item: (int(item.start_byte), int(item.end_byte), int(item.node_id)),
        )
        for event_index, node in enumerate(ordered):
            if not _is_relevant_candidate(node):
                continue
            candidate_count += 1
            candidate = CandidateMeta(
                file=relative,
                line=int(node.line_num),
                end_line=int(node.end_line),
                node_type=str(node.node_type.value),
                scope_depth=max(0, len([part for part in _scope(node).split(".") if part and part != "<module>"])),
                event_index=int(event_index),
                node_id=int(node.node_id),
                start_byte=int(getattr(node, "start_byte", -1)),
                end_byte=int(getattr(node, "end_byte", -1)),
                ast_type=str(getattr(node, "ast_type", "")),
                scope_qualname=str(getattr(node, "scope_qualname", "") or getattr(node, "scope_id", "")),
            )
            identity = _candidate_identity(candidate)
            if wanted is not None and identity not in wanted:
                continue
            fact = facts.get(int(node.node_id))
            if not isinstance(fact, Mapping):
                continue
            selected_count += 1
            payload = {
                "identity_digest": identity,
                "start_byte": int(candidate.start_byte),
                "end_byte": int(candidate.end_byte),
                "ast_type": str(candidate.ast_type),
                "scope_digest": _scope_digest(str(candidate.scope_qualname)),
                "fact": dict(fact),
            }
            previous = results.get(identity)
            if previous is not None and previous.get("fact") != payload["fact"]:
                # The same identity appeared in two overlapping regions with
                # different local facts; do not choose one silently.
                previous["fact_conflict"] = True
                payload["fact_conflict"] = True
            results[identity] = payload
        del ordered
        del facts
        del parsed
        del graph
        del built

    return results, {
        **region_stats,
        "status": "region_facts_parsed" if region_failures == 0 else "region_facts_partially_parsed",
        "regions_discovered": len(specs),
        "regions_built": len(specs) - region_failures,
        "region_failures": region_failures,
        "source_bytes": len(source),
        "source_sha256": __import__("hashlib").sha256(source).hexdigest(),
        "nodes_seen": nodes_seen,
        "candidate_count": candidate_count,
        "selected_count": selected_count,
        "target_filter": wanted is not None,
        "function_span_count": len(function_spans),
    }


__all__ = ["project_file_region_candidate_facts"]
