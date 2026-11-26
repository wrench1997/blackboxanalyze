"""Versioned source-CALL/DFG observability, not runtime reachability or truth.

All original nodes/edges are preserved. No unobserved function is dropped or
marked safe. This representation is isolated from default frozen model inputs.
"""
from .anonymous_logic_projection import build_logic_graph,RELATIONS,RepresentationError

PROFILE='source_scope_entry_v1'


def build_entry_graph(files,*,max_nodes=2048,opaque_policy='reject'):
    graph=build_logic_graph(files,projection='span',allow_unowned=True,
        syntax_profile='class_initializer_v1',opaque_policy=opaque_policy,max_nodes=max_nodes)
    original_nodes=len(graph.texts);original_edges=len(graph.edges)
    scopes=sorted(set(graph.scopes))
    if original_nodes+len(scopes)>max_nodes:
        raise RepresentationError('entry_coordinate_capacity_no_truncation')
    metadata=[]
    def bucket(n):return 'zero' if n==0 else 'one' if n==1 else 'two' if n==2 else 'few' if n<=5 else 'many'
    for scope in scopes:
        members={i for i,s in enumerate(graph.scopes[:original_nodes]) if s==scope}
        incoming=[e for e in graph.edges[:original_edges] if e[0] not in members and e[1] in members]
        calls=sum(e[2]==RELATIONS.index('CALL') for e in incoming)
        param=sum(e[2]==RELATIONS.index('PARAM_IN') for e in incoming)
        data=sum(e[2]==RELATIONS.index('DFG') for e in incoming)
        top=all(graph.pointers[i]['scope_qualname']=='' for i in members)
        opaque=graph.projection_stats['opaque_semantics_unknown']
        state='opaque_entry_unknown' if opaque else 'module_toplevel' if top else 'call_edge_observed' if calls else 'entry_not_observed'
        # These are graph facts only. CALL may represent callback registration;
        # observing it does not mean any user event has executed the function.
        text=('task:scope_entry_v1 entry_state='+state+' incoming_call='+bucket(calls)+
              ' incoming_parameter='+bucket(param)+' incoming_data='+bucket(data)+
              ' external_entry=unknown runtime_execution=not_observed').encode('ascii')
        index=len(graph.texts);graph.texts.append(text);graph.scopes.append(scope)
        graph.pointers.append({'node_id':-1,'file_path':'<entry_contract>','start_line':0,'end_line':0,
            'start_byte':0,'end_byte':0,'ast_type':'scope_entry_contract','scope_qualname':'<entry_contract>'})
        graph.edges.extend((index,i,RELATIONS.index('CONTRACT'),-1) for i in sorted(members))
        metadata.append({'scope':scope,'state':state,'members':len(members),'CALL':calls,'PARAM_IN':param,'DFG':data})
    graph.projection_stats.update(entry_profile=PROFILE,original_node_count=original_nodes,
        original_edge_count=original_edges,entry_nodes=len(scopes),entry_audit=metadata,
        entry_scope_filter_applied=False,entry_proves_runtime_reachability=False,
        entry_model_trained=False)
    return graph
