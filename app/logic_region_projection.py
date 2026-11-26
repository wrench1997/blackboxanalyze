"""Label-free function regions for learned logic triage (PG-474).

Construct regions from package-entry source, never from an expected root or a
version diff. Evaluator labels may subsequently select a region. Identifiers
are alpha-normalized, grammar tokens retain order, and CFG/DFG relations are
serialized explicitly. No risk verdict is inferred by this projector.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import tree_sitter
import tree_sitter_javascript

from app.cpg_engine.ast_dataflow import NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder

GRAMMAR = tree_sitter.Language(tree_sitter_javascript.language())
SPECIAL = ('PAD', 'BEGIN', 'END', 'NODE', 'EFFECT', 'CONDITION', 'OTHER', 'MASK',
           'FUNCTION_VALUE', 'STRING', 'NUMBER', 'REL_DFG', 'REL_CFG',
           'REL_CONTROL_TRUE', 'REL_CONTROL_FALSE', 'REL_CONTROL_OTHER', 'CALLEE',
           'VAR_REF', 'PROP_REF', 'ID_END')
INTRINSICS = ('__proto__', 'prototype', 'constructor', 'defineProperty',
              'defineProperties', 'getPrototypeOf', 'setPrototypeOf',
              'hasOwnProperty', 'getOwnPropertyDescriptor', 'isPrototypeOf',
              'Object', 'Reflect', 'Array', 'Boolean', 'Number', 'String',
              'create', 'assign', 'freeze', 'seal', 'keys', 'entries')
TOKENS = tuple(dict.fromkeys([
    *SPECIAL,
    *('AST:' + GRAMMAR.node_kind_for_id(i) for i in range(GRAMMAR.node_kind_count)),
    *('CPG:' + n.value for n in NodeType),
    *('BUILTIN:' + x for x in INTRINSICS),
    *('ID_DIGIT:' + str(i) for i in range(10)),
    *('DIST:' + str(i) for i in range(-32, 33)),
]))
VOCAB = {s: i for i, s in enumerate(TOKENS)}
VOCAB_SHA256 = hashlib.sha256(json.dumps(TOKENS).encode()).hexdigest()
FUNCTION_TYPES = {'function_expression', 'function_declaration', 'arrow_function',
                  'method_definition', 'generator_function_declaration'}
FEATURE_NAMES = ('nodes', 'effects', 'parameters', 'returns', 'guards', 'loops',
                 'dfg_edges', 'cfg_edges', 'control_edges', 'terminating_guards',
                 'resolved_calls', 'unresolved_calls', 'comparisons',
                 'relation_density', 'callee_nodes', 'exception_nodes')


def field(node: Any, name: str) -> Any:
    return node.child_by_field_name(name) if node is not None else None


def effect_node(node: Any) -> bool:
    """Recognize a write/call syntax shape, without calling it vulnerable."""
    ast_node = node.ast_node
    if ast_node is None:
        return False
    left = field(ast_node, 'left')
    if ast_node.type in {'assignment_expression', 'augmented_assignment_expression'}:
        return left is not None and left.type in {'subscript_expression', 'member_expression'}
    return any(str(c).rsplit('.', 1)[-1] in {'defineProperty', 'defineProperties', 'assign'}
               for c in node.calls)


class RegionTokenizer:
    def __init__(self, source_bytes: bytes) -> None:
        self.source_bytes = source_bytes
        self.variables: Dict[str, int] = {}
        self.properties: Dict[str, int] = {}

    def text(self, node: Any) -> str:
        return self.source_bytes[node.start_byte:node.end_byte].decode('utf-8')

    def symbol(self, value: str, prop: bool = False) -> List[str]:
        if value in INTRINSICS:
            return ['BUILTIN:' + value]
        table = self.properties if prop else self.variables
        if value not in table:
            table[value] = len(table)
        # Compositional decimal IDs retain distinct symbols in large closures.
        # The fixed grammar vocabulary never grows from train/dev/holdout data.
        return [('PROP_REF' if prop else 'VAR_REF'),
                *('ID_DIGIT:' + digit for digit in str(table[value])), 'ID_END']

    def expression(self, root: Any) -> List[str]:
        if root is None:
            return []
        output: List[str] = []
        stack = [root]
        while stack:
            node = stack.pop()
            kind = node.type
            if kind in {'comment', 'hash_bang_line'}:
                continue
            if kind in FUNCTION_TYPES:
                output.append('FUNCTION_VALUE')
                continue
            if kind in {'identifier', 'shorthand_property_identifier_pattern'}:
                output.extend(self.symbol(self.text(node)))
                continue
            if kind in {'property_identifier', 'private_property_identifier'}:
                output.extend(self.symbol(self.text(node), prop=True))
                continue
            if kind in {'string', 'template_string'}:
                literal = self.text(node).strip('"\'`')
                output.append('BUILTIN:' + literal if literal in INTRINSICS else 'STRING')
                continue
            if kind == 'number':
                output.append('NUMBER')
                continue
            token = 'AST:' + kind
            if token not in VOCAB:
                raise ValueError('unregistered grammar token: ' + kind)
            output.append(token)
            stack.extend(reversed(node.children))
        return output

    def node_tokens(self, node: Any) -> List[str]:
        root = node.ast_node
        if node.node_type == NodeType.GUARD_COND:
            root = field(root, 'condition')
        elif node.node_type == NodeType.LOOP_STMT:
            root = field(root, 'condition') or field(root, 'right')
        elif node.node_type in {NodeType.TRY_CONTEXT, NodeType.CLASS_DEF}:
            root = None
        return self.expression(root)


@dataclass(frozen=True)
class LogicRegion:
    region_id: str
    scope: str
    start_line: int
    end_line: int
    source_sha256: str
    own_node_ids: Tuple[int, ...]
    evidence_node_ids: Tuple[int, ...]
    effect_node_ids: Tuple[int, ...]
    own_statement_lines: Tuple[int, ...]
    views: Dict[str, Dict[str, Any]]

    def model_view(self, view: str) -> Dict[str, Any]:
        # Deliberately excludes all IDs, source paths, spans and labels.
        value = self.views[view]
        return {'token_ids': list(value['token_ids']), 'features': list(value['features'])}


def _view(graph: Any, nodes: Sequence[Any], effects: set, own_ids: set,
          source: bytes, *, mask_conditions: bool = False) -> Dict[str, Any]:
    tokenizer = RegionTokenizer(source)
    positions = {node.node_id: i for i, node in enumerate(nodes)}
    incoming = defaultdict(list)
    for edge in graph.edges:
        if edge.source_id in positions and edge.target_id in positions and edge.edge_type in {'DFG', 'CFG'}:
            incoming[edge.target_id].append(edge)
    tokens = ['BEGIN']
    for node in nodes:
        is_guard = node.node_type == NodeType.GUARD_COND
        tokens.extend(['NODE', 'CPG:' + node.node_type.value])
        tokens.append('EFFECT' if node.node_id in effects else 'CONDITION' if is_guard else 'OTHER')
        if node.node_id not in own_ids:
            tokens.append('CALLEE')
        syntax = tokenizer.node_tokens(node)
        tokens.extend(['MASK'] * len(syntax) if mask_conditions and is_guard else syntax)
        for edge in sorted(incoming[node.node_id], key=lambda e: (positions[e.source_id], e.edge_type)):
            distance = max(-32, min(32, positions[edge.source_id] - positions[node.node_id]))
            tokens.extend(['REL_' + edge.edge_type, 'DIST:' + str(distance)])
        for guard_id, branch in node.control_dependencies:
            if guard_id in positions:
                branch = branch.upper() if branch in {'true', 'false'} else 'OTHER'
                tokens.extend(['REL_CONTROL_' + branch,
                               'DIST:' + str(max(-32, min(32, positions[guard_id] - positions[node.node_id])))])
    tokens.append('END')
    guards = [n for n in nodes if n.node_type == NodeType.GUARD_COND]
    edges = [e for es in incoming.values() for e in es]
    counts = [len(nodes), sum(n.node_id in effects for n in nodes),
              sum(n.node_type == NodeType.PARAMETER for n in nodes),
              sum(n.node_type == NodeType.RETURN_VAL for n in nodes), len(guards),
              sum(n.node_type == NodeType.LOOP_STMT for n in nodes),
              sum(e.edge_type == 'DFG' for e in edges), sum(e.edge_type == 'CFG' for e in edges),
              sum(g in positions for n in nodes for g, _ in n.control_dependencies),
              sum(bool(n.semantic_fact.get('terminates')) for n in guards),
              sum(int(n.semantic_fact.get('resolved_call_count', 0)) for n in nodes),
              sum(int(n.semantic_fact.get('unresolved_call_count', 0)) for n in nodes),
              sum(len(n.semantic_fact.get('comparisons', [])) for n in guards),
              len(edges) / max(1, len(nodes)), sum(n.node_id not in own_ids for n in nodes),
              sum(n.node_type == NodeType.TRY_CONTEXT for n in nodes)]
    if mask_conditions:
        counts[9] = counts[12] = 0
    return {'token_ids': [VOCAB[t] for t in tokens],
            'features': [math.log1p(float(x)) / 8 for x in counts],
            'token_count': len(tokens), 'node_count': len(nodes),
            'dfg_edge_count': counts[6], 'control_edge_count': counts[8]}


def project_regions(source: str, *, file_path: str = '') -> Tuple[List[LogicRegion], Dict[str, Any]]:
    """All locally effect-owning regions; no evaluator metadata is accepted."""
    graph = JavaScriptCPGBuilder(source, file_path=file_path).build()
    return project_regions_from_graph(source, graph, file_path=file_path)


def project_regions_from_graph(source: str, graph: Any, *, file_path: str = '') -> Tuple[List[LogicRegion], Dict[str, Any]]:
    """Project regions from an already-built, source-matching CPG.

    Keeping this separate from :func:`project_regions` prevents detailed
    trace extraction from parsing a large bundle twice.  The caller owns the
    graph construction; this function still verifies parser diagnostics and
    never accepts evaluator labels or expected root locations.
    """
    if graph.diagnostics:
        raise ValueError('CPG source diagnostics: ' + repr(graph.diagnostics))
    source_bytes = source.encode('utf-8')
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    scopes = defaultdict(list)
    functions = defaultdict(list)
    for node in graph.nodes.values():
        if node.node_type == NodeType.FUNCTION_DEF:
            functions[node.scope_qualname].append(node)
        elif node.start_byte >= 0:
            scopes[node.scope_qualname].append(node)
    direct = {n.node_id for nodes in scopes.values() for n in nodes if effect_node(n)}
    effect_scopes = {n.scope_qualname for n in graph.nodes.values() if n.node_id in direct}
    call_targets = defaultdict(set)
    executable_calls = []
    for nodes in scopes.values():
        for node in nodes:
            right = field(node.ast_node, 'value') or field(node.ast_node, 'right')
            if right is not None and right.type in FUNCTION_TYPES:
                continue
            for target_id in node.call_edge_targets:
                target = graph.nodes.get(target_id)
                if target is not None:
                    call_targets[node.scope_qualname].add(target.scope_qualname)
                    executable_calls.append((node, target.scope_qualname))
    # Least fixed point: a helper chain is effectful only if it eventually
    # reaches a syntactic write. A call-only recursive cycle is not evidence.
    while True:
        expanded = effect_scopes | {scope for scope, callees in call_targets.items()
                                    if callees & effect_scopes}
        if expanded == effect_scopes:
            break
        effect_scopes = expanded
    effects = set(direct)
    targets = defaultdict(set)
    for node, target_scope in executable_calls:
        if target_scope in effect_scopes:
            targets[node.scope_qualname].add(target_scope)
            effects.add(node.node_id)
    result = []
    for scope, own in sorted(scopes.items()):
        if not any(n.node_id in effects for n in own):
            continue
        own.sort(key=lambda n: (n.start_byte, n.node_id))
        own_ids = {n.node_id for n in own}
        evidence = list(own)
        for target_scope in sorted(targets[scope] - {scope}):
            evidence.extend(sorted(scopes[target_scope], key=lambda n: (n.start_byte, n.node_id)))
        evidence = list({n.node_id: n for n in evidence}.values())
        span = functions.get(scope)
        start = min(n.line_num for n in span or own)
        end = max(n.end_line for n in span or own)
        region_id = hashlib.sha256(f'{source_hash}:{scope}:{start}:{end}'.encode()).hexdigest()
        result.append(LogicRegion(
            region_id, scope, start, end, source_hash,
            tuple(n.node_id for n in own), tuple(n.node_id for n in evidence),
            tuple(n.node_id for n in own if n.node_id in effects),
            tuple(sorted({n.line_num for n in own})),
            {'effect': _view(graph, [n for n in own if n.node_id in effects], effects, own_ids, source_bytes),
             'region': _view(graph, evidence, effects, own_ids, source_bytes),
             'masked_guard': _view(graph, evidence, effects, own_ids, source_bytes, mask_conditions=True)}))
    return result, {'node_count': len(graph.nodes), 'edge_count': len(graph.edges),
                    'region_count': len(result), 'parser_diagnostics': len(graph.diagnostics),
                    'source_sha256': source_hash,
                    'max_region_tokens': max((r.views['region']['token_count'] for r in result), default=0)}


def pages(ids: Sequence[int], size: int = 2048, overlap: int = 128) -> List[List[int]]:
    """Cover every token with bounded overlapping pages; never truncate."""
    if not ids or size <= 0 or not 0 <= overlap < size:
        raise ValueError('invalid page contract')
    output = []
    start = 0
    while start < len(ids):
        output.append(list(ids[start:start + size]))
        if start + size >= len(ids):
            break
        start += size - overlap
    return output
