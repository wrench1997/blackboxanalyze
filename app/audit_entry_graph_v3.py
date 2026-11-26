"""Append registration observations to v2 contracts, preserving original graph.
No CALL/CFG edge is fabricated: registration is not immediate execution.
"""
from .audit_entry_graph_v2 import build_entry_graph as build_v2
from .audit_event_registration import registration_observations

PROFILE = 'source_scope_entry_v3'


def build_entry_graph(files, *, max_nodes=2048, opaque_policy='reject'):
    graph = build_v2(files, max_nodes=max_nodes, opaque_policy=opaque_policy)
    n = graph.projection_stats['original_node_count']
    counts = {scope: 0 for scope in set(graph.scopes[:n])}
    unresolved = 0; ledger = []
    for path, source in files.items():
        for observation in registration_observations(source):
            span = observation['target_span']
            matches = [i for i in range(n) if span is not None and graph.pointers[i]['file_path'] == path
                       and graph.pointers[i]['start_byte'] == span[0]
                       and graph.pointers[i]['ast_type'] == observation['target_ast']]
            scope = graph.scopes[matches[0]] if len(matches) == 1 else None
            if scope is None: unresolved += 1
            else: counts[scope] += 1
            ledger.append({'callback_shape': observation['callback_shape'],
                           'binding': 'syntactic_candidate' if scope is not None else 'unresolved',
                           'target_scope': scope, 'runtime_dispatch': 'not_observed',
                           'receiver_identity': 'not_proved'})
    for i in range(n, len(graph.texts)):
        count = counts[graph.scopes[i]]
        amount = 'zero' if count == 0 else 'one' if count == 1 else 'many'
        graph.texts[i] += (' event_registration=' + ('observed' if count else 'not_observed')
                           + ' event_registration_count=' + amount
                           + ' event_binding=' + ('syntactic_candidate' if count else 'not_observed')
                           + ' unresolved_registration_file=' + ('observed' if unresolved else 'not_observed')
                           + ' event_dispatch=not_observed receiver_identity=not_proved').encode('ascii')
    graph.projection_stats.update(entry_profile=PROFILE, event_registration_axis_encoded=True,
                                  event_registration_audit=ledger,
                                  event_registration_unresolved=unresolved,
                                  event_dispatch_proved=False,
                                  augmented_node_text_byte_count=sum(map(len, graph.texts)))
    return graph
