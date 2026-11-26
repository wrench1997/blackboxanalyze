"""Append source-bound member coordinates; preserve v3 graph and text prefixes."""
from .audit_entry_graph_v3 import build_entry_graph as build_v3
from .audit_member_coordinates import member_observations,ONTOLOGY_VERSION

PROFILE='source_scope_entry_v4'


def build_entry_graph(files,*,max_nodes=2048,opaque_policy='reject'):
    graph=build_v3(files,max_nodes=max_nodes,opaque_policy=opaque_policy)
    n=graph.projection_stats['original_node_count'];bound={i:[] for i in range(n)};ledger=[]
    for path,source in files.items():
        for item in member_observations(source):
            a,b=item.pop('span')
            choices=[i for i in range(n) if graph.pointers[i]['file_path']==path and graph.pointers[i]['start_byte']<=a and graph.pointers[i]['end_byte']>=b]
            if not choices:raise ValueError('member_coordinate_unbound_source_span')
            i=min(choices,key=lambda j:(graph.pointers[j]['end_byte']-graph.pointers[j]['start_byte'],j))
            ordinal=len(bound[i]);bound[i].append(item)
            ledger.append(dict(item,node_id=i,member_ordinal=ordinal,provenance='source_ast'))
    for i in range(n):
        for ordinal,item in enumerate(bound[i]):
            graph.texts[i]+=(' member_coordinate='+str(ordinal)+' '+ ' '.join(k+'='+v for k,v in item.items())).encode('ascii')
    for i in range(n,len(graph.texts)):
        graph.texts[i]+=b' member_ontology=public_member_axes_v1 receiver_resolution=not_proved member_effect=not_proved'
    graph.projection_stats.update(entry_profile=PROFILE,member_coordinate_axis_encoded=True,
        member_ontology_version=ONTOLOGY_VERSION,member_coordinate_audit=ledger,
        member_observation_count=len(ledger),receiver_resolution_proved=False,source_effect_proved=False,
        augmented_node_text_byte_count=sum(map(len,graph.texts)))
    return graph
