"""Isolated source binding occurrence ABI, no frozen/default model activation."""
from .audit_entry_graph_v5 import build_entry_graph as v5
from .audit_entry_binding_overlay import binding_overlay
PROFILE='source_scope_entry_v6'


def build_entry_graph(files,*,max_nodes=2048,opaque_policy='reject',max_occurrences=16384):
    graph=v5(files,max_nodes=max_nodes,opaque_policy=opaque_policy)
    overlay,spans=binding_overlay(files,graph,max_occurrences=max_occurrences)
    graph.projection_stats.update(entry_profile=PROFILE,source_occurrence_binding_axis_encoded=True,
                                  source_binding_overlay=overlay,source_binding_spans_audit=spans,
                                  source_binding_model_trained=False,source_binding_runtime_proved=False)
    return graph
