"""Isolated input version: preserve v1 plus conservative dynamic-call evidence.

Absence of detected computed callees never proves complete resolution. File-wide
uncertainty is deliberately not attributed to a particular function or event.
"""
from .audit_entry_graph import build_entry_graph as build_v1
from .audit_entry_bindings import dynamic_binding_audit

PROFILE = 'source_scope_entry_v2'


def build_entry_graph(files, *, max_nodes=2048, opaque_policy='reject'):
    graph = build_v1(files, max_nodes=max_nodes, opaque_policy=opaque_policy)
    audits = [dynamic_binding_audit(source) for source in files.values()]
    computed = sum(a['computed_callee_calls'] for a in audits)
    aliased = sum(a['dynamic_alias_callee_calls'] for a in audits)
    binding = 'unresolved_observed' if computed or aliased else 'unresolved_not_observed'
    suffix = (' dynamic_binding=' + binding +
              ' call_resolution=not_proved binding_scope=file_union'
              ' shadowing_resolution=not_proved').encode('ascii')
    start = graph.projection_stats['original_node_count']
    for i in range(start, len(graph.texts)):
        graph.texts[i] += suffix
    # Distinguish the original-prefix ledger from actual augmented graph totals.
    graph.projection_stats.update(
        entry_profile=PROFILE, dynamic_binding_audit=audits,
        dynamic_binding_axis_encoded=True, entry_resolution_proved=False,
        augmented_node_count=len(graph.texts), augmented_edge_count=len(graph.edges),
        augmented_node_text_byte_count=sum(map(len, graph.texts)))
    return graph
