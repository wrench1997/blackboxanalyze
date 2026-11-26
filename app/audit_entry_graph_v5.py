"""Append lexical receiver provenance to v4 without fabricating execution edges."""
from .audit_entry_graph_v4 import build_entry_graph as v4
from .audit_receiver_bindings import receiver_bindings
PROFILE='source_scope_entry_v5'


def build_entry_graph(files,*,max_nodes=2048,opaque_policy='reject'):
    g=v4(files,max_nodes=max_nodes,opaque_policy=opaque_policy);n=g.projection_stats['original_node_count'];ledger=[]
    def owner(path,span):
        a,b=span;choices=[i for i in range(n) if g.pointers[i]['file_path']==path and g.pointers[i]['start_byte']<=a and g.pointers[i]['end_byte']>=b]
        if not choices:raise ValueError('receiver_binding_unowned_span')
        return min(choices,key=lambda i:(g.pointers[i]['end_byte']-g.pointers[i]['start_byte'],i))
    counts={i:0 for i in range(n)}
    for path,source in files.items():
        for item in receiver_bindings(source):
            i=owner(path,item.pop('span'));anchor=item.pop('anchor_span')
            item['receiver_anchor_node']='node_'+str(owner(path,anchor)) if anchor is not None else 'not_observed'
            ordinal=counts[i];counts[i]+=1
            g.texts[i]+=(' receiver_coordinate='+str(ordinal)+' '+' '.join(k+'='+v for k,v in item.items())).encode('ascii')
            ledger.append(dict(item,node_id=i,member_ordinal=ordinal,provenance='source_lexical_ast'))
    g.projection_stats.update(entry_profile=PROFILE,receiver_binding_axis_encoded=True,receiver_binding_audit=ledger,
        receiver_identity_proved=False,runtime_effect_proved=False,augmented_node_text_byte_count=sum(map(len,g.texts)))
    return g
