"""Minimal source-aligned data-flow overlay for direct return assignments.

The historical aligned graph already has AST, lexical, call and return edges,
but a direct ``const decision = helper(...)`` assignment was only connected
through AST parent/child hops.  This overlay adds the existing DFG relation
between the initializer value and its binding.  It does not infer a return
type, invoke dynamic code, or classify a vulnerability.
"""
from __future__ import annotations

from app.aligned_source_graph import RELATION_IDS
from app.js_lexical_dependencies import LexicalIndex
from app.logic_region_projection import field


def _walk(node):
    yield node
    for child in node.named_children:
        yield from _walk(child)


def add_direct_return_bindings(projected):
    """Return a copy with only proven direct initializer->binding DFG edges."""
    source = projected.get('source')
    if not isinstance(source, str):
        raise ValueError('source is required for return-binding projection')
    result = dict(projected)
    view = dict(projected['view'])
    edges = {tuple(edge) for edge in view['edges']}
    lexical = LexicalIndex(source)
    # The aligned projection records all named and unnamed nodes in `nodes`;
    # construct its exact byte/type identity rather than relying on array order.
    aligned_by_key = {(node['start_byte'], node['end_byte'], node['type']): index
                      for index, node in enumerate(projected['nodes'])}
    added = []
    for node in _walk(lexical.tree.root_node):
        if node.type != 'variable_declarator':
            continue
        name = field(node, 'name')
        value = field(node, 'value')
        if (name is None or value is None or name.type != 'identifier'
                or value.type != 'call_expression'):
            continue
        left = aligned_by_key.get((value.start_byte, value.end_byte, value.type))
        right = aligned_by_key.get((name.start_byte, name.end_byte, name.type))
        if left is None or right is None or left == right:
            continue
        relation = RELATION_IDS['DFG']
        for edge in ((left, right, relation, -1), (right, left, relation, -1)):
            if edge not in edges:
                edges.add(edge); added.append(edge)
    view['edges'] = [list(edge) for edge in sorted(edges)]
    result['view'] = view
    result['return_binding_overlay'] = dict(added_edge_count=len(added), edges_added=[list(edge) for edge in added])
    return result


def overlay_edge_delta(before, after):
    old = {tuple(edge) for edge in before['view']['edges']}
    new = {tuple(edge) for edge in after['view']['edges']}
    return sorted(new-old), sorted(old-new)
