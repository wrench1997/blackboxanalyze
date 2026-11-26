"""PG-483: a separately versioned, literal-preserving dependency view.

Keep the frozen PG478 node/edge/candidate definitions. Source lexemes are UTF-8
bytes, never evaluated or normalized by Python. Repeated lexemes use exact
references; their first occurrence contains the bytes, not merely a hash/ID.
Template substitutions are traversed (including lexical variable bindings).
This repairs specific information loss, not JavaScript soundness or capability.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math

from app.cpg_engine.ast_dataflow import NodeType
from app.dependency_complete_regions import (
    TOKENS as PARENT_TOKENS, RELATIONS, ScopedTokenizer, DependencyRegion,
    number_tokens, reference_tokens,
)
from app.js_lexical_dependencies import DependencyGraph, syntax_root
from app.logic_region_projection import FUNCTION_TYPES, project_regions, pages, effect_node

LITERAL_KINDS = ('number', 'string', 'regex', 'template_fragment', 'property')
TOKENS = (*PARENT_TOKENS, 'LITERAL_DEF', 'LITERAL_REF', 'LITERAL_END',
          *('LITERAL_KIND:' + k for k in LITERAL_KINDS),
          *('LITERAL_REF:' + str(i) for i in range(256)),
          *('BYTE:' + str(i) for i in range(256)))
VOCAB = {t: i for i, t in enumerate(TOKENS)}
VOCAB_SHA256 = hashlib.sha256(json.dumps(TOKENS).encode()).hexdigest()


class LiteralTokenizer(ScopedTokenizer):
    def __init__(self, dependency):
        super().__init__(dependency)
        self.literals = {}
        self.occurrences = []
        self.inline_byte_count = 0

    def literal(self, kind, node):
        raw = self.text(node).encode('utf8')
        identity = (kind, raw)
        result = []
        if identity not in self.literals:
            index = len(self.literals)
            self.literals[identity] = index
            result = [*number_tokens('LITERAL_DEF', index), 'LITERAL_KIND:' + kind,
                      *('BYTE:' + str(b) for b in raw), 'LITERAL_END']
        index = self.literals[identity]
        self.inline_byte_count += len(raw)
        self.occurrences.append((kind, node.start_byte, node.end_byte, raw))
        reference = ['LITERAL_REF:' + str(index)] if index < 256 else number_tokens('LITERAL_REF', index)
        return [*result, *reference]

    def expression(self, root):
        result = []
        stack = [root] if root is not None else []
        while stack:
            node = stack.pop()
            kind = node.type
            if kind in {'comment', 'hash_bang_line'}:
                continue
            if kind in FUNCTION_TYPES:
                result.append('FUNCTION_VALUE')
                continue
            if kind == 'identifier':
                result.extend(self.identifier(node))
                continue
            if kind in {'shorthand_property_identifier', 'shorthand_property_identifier_pattern'}:
                result.extend(self.identifier(node))
                result.extend(self.literal('property', node))
                continue
            if kind in {'property_identifier', 'private_property_identifier'}:
                result.extend(self.identifier(node, True))
                result.extend(self.literal('property', node))
                continue
            if kind in {'number', 'string', 'regex'}:
                # Keep the exact lexeme, including radix, escapes and flags.
                result.extend(self.literal(kind, node))
                continue
            token = 'AST:' + kind
            if token not in VOCAB:
                raise ValueError('unknown grammar token ' + kind)
            result.append(token)
            if kind in {'string_fragment', 'escape_sequence'}:
                result.extend(self.literal('template_fragment', node))
            else:
                # In particular, do NOT collapse a template_string: ${...}
                # includes ordinary AST nodes and resolved lexical references.
                stack.extend(reversed(node.children))
        return result


def decode_literals(token_ids):
    """Strict independent decoder for the in-band literal dictionary/references."""
    tokens = [TOKENS[i] for i in token_ids]
    definitions = {}
    references = []
    i = 0
    while i < len(tokens):
        marker = tokens[i]
        i += 1
        if marker.startswith('LITERAL_REF:'):
            index = int(marker.split(':', 1)[1])
            if index not in definitions:
                raise ValueError('undefined literal reference')
            references.append(definitions[index])
            continue
        if marker not in {'LITERAL_DEF', 'LITERAL_REF'}:
            continue
        digits = []
        while i < len(tokens) and tokens[i].startswith('ID_DIGIT:'):
            digits.append(tokens[i].split(':', 1)[1]); i += 1
        if not digits or i == len(tokens) or tokens[i] != 'ID_END':
            raise ValueError('invalid literal reference')
        i += 1
        index = int(''.join(digits))
        if marker == 'LITERAL_REF':
            if index not in definitions:
                raise ValueError('undefined literal reference')
            references.append(definitions[index])
            continue
        if index != len(definitions) or i == len(tokens) or not tokens[i].startswith('LITERAL_KIND:'):
            raise ValueError('invalid literal definition')
        kind = tokens[i].split(':', 1)[1]; i += 1
        raw = bytearray()
        while i < len(tokens) and tokens[i].startswith('BYTE:'):
            raw.append(int(tokens[i].split(':', 1)[1])); i += 1
        if i == len(tokens) or tokens[i] != 'LITERAL_END':
            raise ValueError('unterminated literal definition')
        i += 1
        definitions[index] = (kind, bytes(raw))
    return definitions, references


def encode_evidence(dependency, node_ids, own_ids, max_pages=64):
    nodes = [dependency.nodes[i] for i in node_ids]
    positions = {n.node_id: i for i, n in enumerate(nodes)}
    owners = {}
    tokenizer = LiteralTokenizer(dependency)
    incoming = defaultdict(list)
    included_relations = []
    for a, b, relation, slot in dependency.relations:
        if a in positions and b in positions:
            incoming[b].append((a, relation, slot))
            included_relations.append((a, b, relation, slot))
    effects = {n.node_id for n in nodes if effect_node(n) and n.node_type != NodeType.FUNCTION_DEF}
    tokens = ['BEGIN']; last_owner = object()
    for node in nodes:
        owner = dependency.owners[node.node_id]
        if owner not in owners:
            owners[owner] = len(owners)
        tokens.extend(['NODE', 'CPG:' + node.node_type.value])
        if owner != last_owner:
            tokens.extend(number_tokens('SCOPE_REF', owners[owner])); last_owner = owner
        tokens.append('EFFECT' if node.node_id in effects else
                      'CONDITION' if node.node_type == NodeType.GUARD_COND else 'OTHER')
        if node.node_id not in own_ids:
            tokens.append('CALLEE')
        tokens.extend(['FUNCTION_VALUE'] if node.node_type == NodeType.FUNCTION_DEF else
                      tokenizer.expression(syntax_root(node)))
        for source, relation, slot in sorted(incoming[node.node_id], key=lambda r: (positions[r[0]], r[1], r[2])):
            tokens.append('REL_' + relation)
            tokens.extend(reference_tokens(positions[source], positions[node.node_id]))
            if slot >= 0:
                tokens.extend(number_tokens('ARG_SLOT', slot))
        for guard, branch in node.control_dependencies:
            if guard in positions:
                tokens.append('REL_CONTROL_' + (branch.upper() if branch in {'true', 'false'} else 'OTHER'))
                tokens.extend(reference_tokens(positions[guard], positions[node.node_id]))
        if dependency.unknown.get(node.node_id):
            tokens.append('UNRESOLVED_DEPENDENCY')
    tokens.append('END')
    counts = [len(nodes), len(effects), sum(n.node_type == NodeType.PARAMETER for n in nodes),
              sum(n.node_type == NodeType.RETURN_VAL for n in nodes), sum(n.node_type == NodeType.GUARD_COND for n in nodes),
              sum(n.node_type == NodeType.LOOP_STMT for n in nodes),
              sum(r[2] == 'DFG' for r in included_relations), sum(r[2] == 'CFG' for r in included_relations),
              sum(g in positions for n in nodes for g, _ in n.control_dependencies),
              sum(n.node_type == NodeType.GUARD_COND and bool(n.semantic_fact.get('terminates')) for n in nodes),
              sum(r[2] in {'CALL', 'CALLBACK_CALL'} for r in included_relations),
              sum(len(dependency.unknown.get(n.node_id, ())) for n in nodes),
              sum(len(n.semantic_fact.get('comparisons', ())) for n in nodes if n.node_type == NodeType.GUARD_COND),
              len(included_relations) / max(1, len(nodes)), sum(n.node_id not in own_ids for n in nodes),
              sum(n.node_type == NodeType.TRY_CONTEXT for n in nodes)]
    ids = [VOCAB[t] for t in tokens]
    page_count = len(pages(ids))
    if page_count > max_pages:
        raise ValueError(f'explicit token capacity exceeded: {len(ids)} tokens; no truncation')
    definitions, refs = decode_literals(ids)
    expected = [(kind, raw) for kind, _, _, raw in tokenizer.occurrences]
    if refs != expected:
        raise ValueError('literal roundtrip failed')
    if any(dependency.lexical.raw[a:b] != raw for _, a, b, raw in tokenizer.occurrences):
        raise ValueError('literal source span mismatch')
    view = dict(token_ids=ids, features=[math.log1p(float(x)) / 8 for x in counts])
    info = dict(token_count=len(ids), node_count=len(nodes), page_count=page_count,
                relation_counts={name: sum(r[2] == name for r in included_relations) for name in RELATIONS},
                unknown_dependency_count=sum(len(dependency.unknown.get(n.node_id, ())) for n in nodes),
                included_scopes=sorted({n.scope_qualname for n in nodes}), scope_identity_count=len(owners),
                literal_occurrences=len(refs), literal_definitions=len(definitions),
                literal_unique_bytes=sum(len(raw) for _, raw in definitions.values()),
                literal_inline_bytes=tokenizer.inline_byte_count, literal_roundtrip=True)
    return view, info


def project_literal_regions(source, *, file_path='', max_nodes=20000, max_pages=64):
    base, _ = project_regions(source, file_path=file_path)
    dependency = DependencyGraph(source, file_path)
    regions = []
    for region in base:
        own = set(region.own_node_ids)
        included = dependency.closure(own, max_nodes=max_nodes)
        owner = dependency.owners[next(iter(own))] if own else None
        included.update(dependency.by_owner.get(owner, ()))
        included = dependency.closure(included, max_nodes=max_nodes)
        order = sorted(included, key=lambda i: (i not in own, dependency.nodes[i].start_byte,
                                               dependency.nodes[i].end_byte, dependency.nodes[i].node_type.value, i))
        view, info = encode_evidence(dependency, order, own, max_pages)
        regions.append(DependencyRegion(region.region_id, region.scope, region.start_line, region.end_line,
                                        tuple(order), info, view))
    return regions, dict(region_count=len(regions), source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         vocab_sha256=VOCAB_SHA256, parser_diagnostics=0,
                         max_tokens=max((r.evidence['token_count'] for r in regions), default=0),
                         candidate_identity_unchanged=[r.region_id for r in regions] == [r.region_id for r in base])
