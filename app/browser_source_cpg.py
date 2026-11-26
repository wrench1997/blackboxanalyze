"""Browser-delivered JS -> existing anonymous CPG input, without a verdict.

Each script is projected separately. We do not invent import/global bindings
between independently parsed browser scripts. Raw source and audit pointers
are never part of the model-input object or persistent summary.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json

PROFILE = 'anonymous_owned_token_class_initializer_v2_decl_groups'
MAX_CPG_NODES = 8192
MAX_CPG_NODE_TEXT_BYTES = 4 * 1024 * 1024
# Match the independently enforced BrowserSourceCapture/analysis worker cap.
# The old 128-KiB CPG-only limit made ordinary delivered libraries disappear
# from the graph even though their source and syntax receipts were complete.
MAX_CPG_SOURCE_BYTES = 1_048_576


def _add_lexical_declaration_groups(graph, source: str) -> int:
    """Represent const/let/var at a parent node linked to its declarators.

    The source CPG omits lexical-declaration wrapper nodes, leaving a top-level
    declaration keyword outside every CPG span. Add a typed group node rather
    than attaching the keyword to an arbitrary expression. This is a new,
    unregistered diagnostic profile, not an existing model contract.
    """
    from .anonymous_logic_projection import RELATIONS
    import tree_sitter
    import tree_sitter_javascript

    parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
    raw = source.encode('utf-8')
    tree = parser.parse(raw)
    if tree.root_node.has_error:
        return 0

    node_index_by_span = {}
    for index, pointer in enumerate(graph.pointers):
        if pointer.get('ast_type') == 'variable_declarator':
            node_index_by_span[(pointer.get('start_byte'), pointer.get('end_byte'))] = index

    unowned_spans = {
        (item.get('start_byte'), item.get('end_byte'))
        for item in graph.projection_stats.get('unowned_terminal_preview', [])
    }
    assigned_unowned = set()
    declaration_kinds = {'const': 'CONST', 'let': 'LET', 'var': 'VAR'}
    group_count = 0
    eligible_group_count = 0
    omitted_group_count = 0
    node_text_bytes = int(graph.projection_stats.get('node_text_byte_count', 0))
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.named_children))
        if node.type not in {'lexical_declaration', 'variable_declaration'}:
            continue
        kind_node = next((child for child in node.children
            if child.type in declaration_kinds), None)
        if kind_node is None:
            continue
        kind = raw[kind_node.start_byte:kind_node.end_byte].decode('ascii', errors='ignore')
        if kind not in declaration_kinds:
            continue
        declarators = [child for child in node.named_children
            if child.type == 'variable_declarator']
        child_indices = [node_index_by_span.get((child.start_byte, child.end_byte))
            for child in declarators]
        if not declarators or any(index is None for index in child_indices):
            continue
        scopes = {graph.scopes[index] for index in child_indices}
        if len(scopes) != 1:
            continue

        count_bucket = str(len(declarators)) if len(declarators) <= 3 else '4_PLUS'
        group_tokens = ['NT_LexicalDeclaration', 'AT_' + node.type,
            'DECLARATION_KIND_' + declaration_kinds[kind],
            'DECLARATOR_COUNT_' + count_bucket]
        separators = [child for child in node.children if child.type == ',']
        if separators:
            group_tokens.append('DECLARATOR_SEPARATOR_PRESENT')
        group_text = ' '.join(group_tokens).encode('ascii')
        eligible_group_count += 1
        if len(graph.texts) >= MAX_CPG_NODES or (
                node_text_bytes + len(group_text) > MAX_CPG_NODE_TEXT_BYTES):
            omitted_group_count += 1
            continue

        group_index = len(graph.texts)
        start, end = node.start_byte, node.end_byte
        graph.texts.append(group_text)
        node_text_bytes += len(group_text)
        graph.scopes.append(next(iter(scopes)))
        graph.pointers.append({
            'node_id': -1 - group_count, 'file_path': 'observed.js',
            'start_line': raw[:start].count(b'\n') + 1,
            'end_line': raw[:end].count(b'\n') + 1,
            'start_byte': start, 'end_byte': end,
            'ast_type': node.type, 'scope_qualname': '',
        })
        ast_parent = RELATIONS.index('AST_PARENT')
        graph.edges.extend((group_index, child_index, ast_parent, -1)
            for child_index in child_indices)
        kind_span = (kind_node.start_byte, kind_node.end_byte)
        if kind_span in unowned_spans:
            assigned_unowned.add(kind_span)
        assigned_unowned.update((child.start_byte, child.end_byte)
            for child in separators
            if (child.start_byte, child.end_byte) in unowned_spans)
        group_count += 1

    if assigned_unowned:
        stats = graph.projection_stats
        stats['owned_terminal_count'] = int(stats.get('owned_terminal_count', 0)) + len(assigned_unowned)
        stats['unowned_terminal_count'] = max(0,
            int(stats.get('unowned_terminal_count', 0)) - len(assigned_unowned))
        stats['unowned_terminal_preview'] = [item for item in stats.get('unowned_terminal_preview', [])
            if (item.get('start_byte'), item.get('end_byte')) not in assigned_unowned]
    graph.projection_stats['lexical_declaration_group_count'] = group_count
    graph.projection_stats['lexical_declaration_group_omitted_count'] = omitted_group_count
    graph.projection_stats['lexical_declaration_group_eligible_count'] = eligible_group_count
    graph.projection_stats['node_text_byte_count'] = node_text_bytes
    graph.projection_stats['node_count'] = len(graph.texts)
    graph.projection_stats['semantic_completeness'] = (
        not graph.projection_stats.get('opaque_semantics_unknown')
        and graph.projection_stats.get('unsupported_relation_count', 0) == 0
        and graph.projection_stats.get('structural_only_node_count', 0) == 0
        and graph.projection_stats.get('unowned_terminal_count', 0) == 0)
    return group_count


def project_script(raw, *, include_gap_locations=False):
    from .anonymous_logic_projection import build_logic_graph, RELATIONS, RepresentationError
    source = raw.decode('utf-8')
    try:
        graph = build_logic_graph({'observed.js': source}, projection='owned_tokens',
            syntax_profile='class_initializer_v1', allow_unowned=True,
            opaque_policy='mark_unknown', max_source_bytes=MAX_CPG_SOURCE_BYTES,
            max_nodes=MAX_CPG_NODES, max_node_bytes=MAX_CPG_NODE_TEXT_BYTES)
    except RepresentationError as error:
        # Parser/capacity rejection is explicit, not a replacement rule score.
        code = str(error)
        allowed = {'source_capacity_exceeded', 'empty_or_node_capacity_exceeded',
            'parser_diagnostics', 'ast_depth_limit', 'invalid_parser_span', 'unsupported_abstract_source',
            'node_text_capacity_exceeded', 'dangling_graph_edge'}
        return {'summary': {'profile': PROFILE, 'status': 'unavailable',
            'reason': code if code in allowed else 'representation_rejected',
            'model_binding': 'not_registered'}, 'model_input': None}
    _add_lexical_declaration_groups(graph, source)
    model_input = {'texts': [text.hex() for text in graph.texts],
        'edges': graph.edges, 'scopes': graph.scopes, 'guards': graph.guard_node_indices}
    encoded = json.dumps(model_input, sort_keys=True, separators=(',', ':')).encode()
    stats = graph.projection_stats
    gaps = []
    if stats.get('opaque_semantics_unknown'): gaps.append('opaque_semantics')
    if graph.unmodeled_edges: gaps.append('unmodeled_relations')
    if stats.get('structural_only_node_count'): gaps.append('unobserved_lexical_regions')
    source_terminals = int(stats.get('source_terminal_count', 0))
    owned_terminals = int(stats.get('owned_terminal_count', 0))
    unowned_terminals = int(stats.get('unowned_terminal_count', 0))
    lexical_coverage = ('complete' if source_terminals == owned_terminals
        and unowned_terminals == 0 else 'partial')
    if lexical_coverage != 'complete': gaps.append('unowned_lexical_regions')
    if stats.get('lexical_declaration_group_omitted_count'):
        gaps.append('lexical_declaration_group_capacity')
    summary = {'profile': PROFILE, 'status': 'projected', 'node_count': len(graph.texts),
        'edge_count': len(graph.edges), 'guard_node_count': len(graph.guard_node_indices),
        'lexical_declaration_group_count': graph.projection_stats.get('lexical_declaration_group_count', 0),
        'lexical_declaration_group_omitted_count': graph.projection_stats.get('lexical_declaration_group_omitted_count', 0),
        'lexical_coverage': lexical_coverage,
        'source_terminal_count': source_terminals, 'owned_terminal_count': owned_terminals,
        'unowned_terminal_count': unowned_terminals,
        'relation_counts': dict(sorted(Counter(RELATIONS[e[2]] for e in graph.edges).items())),
        'unmodeled_relation_counts': dict(sorted(Counter(e[2] for e in graph.unmodeled_edges).items())),
        'known_gaps': gaps, 'cross_script_binding': 'not_evaluated',
        'guard_semantics': 'legacy_ordering_heuristic_not_proof',
        'model_input_sha256': hashlib.sha256(encoded).hexdigest(),
        'model_binding': 'not_registered'}
    if include_gap_locations:
        # Audit-only byte coordinates help locate anonymous grammar terminals
        # that the CPG cannot yet assign. Never include source spellings here;
        # normal browser/model receipts keep this diagnostic disabled.
        summary['unowned_terminal_preview'] = [
            {'start_byte': int(item['start_byte']), 'end_byte': int(item['end_byte'])}
            for item in stats.get('unowned_terminal_preview', [])[:16]
        ]
    return {'summary': summary, 'model_input': model_input}
