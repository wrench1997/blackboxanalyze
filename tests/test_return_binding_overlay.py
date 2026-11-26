import pytest
from app.aligned_source_graph import project_aligned_region, RELATION_IDS
from app.return_binding_overlay import add_direct_return_bindings, overlay_edge_delta


class BytesTokenizer:
    unk_token_id=256
    byte_decoder={chr(i):i for i in range(256)}
    def encode(self,text,**kwargs): return list(text.encode())
    def convert_ids_to_tokens(self,ids): return [chr(i) for i in ids]


def test_only_direct_initializer_dataflow_is_added_and_existing_edges_preserved():
    source="function check(k){return k !== '__proto__';} function region(dst,key,other,v){const decision=check(other);if(decision===true){dst[key]=v;}}"
    before=project_aligned_region(source,BytesTokenizer(),scope='region')
    after=add_direct_return_bindings(dict(source=source,**before))
    added,removed=overlay_edge_delta(before,after)
    assert removed == []
    assert added and all(edge[2] == RELATION_IDS['DFG'] for edge in added)
    assert len(added) == 2
    texts=source.encode()
    pairs={(source.encode()[before['nodes'][a]['start_byte']:before['nodes'][a]['end_byte']].decode(),
            source.encode()[before['nodes'][b]['start_byte']:before['nodes'][b]['end_byte']].decode())
           for a,b,k,_ in added}
    assert ('check(other)','decision') in pairs or ('decision','check(other)') in pairs


def test_overlay_does_not_change_source_nodes_or_model_visible_nonedge_fields():
    source="function region(dst,key,other,v){const x=1; if(x===1){dst[key]=v;}}"
    before=project_aligned_region(source,BytesTokenizer(),scope='region')
    after=add_direct_return_bindings(dict(source=source,**before))
    assert before['source_sha256'] == after['source_sha256']
    assert before['token_ids'] == after['token_ids']
    assert before['nodes'] == after['nodes']
    assert before['view']['node_token_ranges'] == after['view']['node_token_ranges']
    assert before['view']['node_types'] == after['view']['node_types']
    assert before['view']['own_mask'] == after['view']['own_mask']
    added, removed = overlay_edge_delta(before, after)
    assert added == []
    assert removed == []


@pytest.mark.parametrize('source', [
    "function region(dst,key,other,v){let x; x=other; if(x){dst[key]=v;}}",
    "function region(dst,key,other,v){const {x}=other; if(x){dst[key]=v;}}",
])
def test_non_direct_or_destructured_assignment_is_not_fabricated(source):
    before=project_aligned_region(source,BytesTokenizer(),scope='region')
    after=add_direct_return_bindings(dict(source=source,**before))
    added,_=overlay_edge_delta(before,after)
    assert all(source.encode()[before['nodes'][a]['start_byte']:before['nodes'][a]['end_byte']].decode() != 'other'
               or source.encode()[before['nodes'][b]['start_byte']:before['nodes'][b]['end_byte']].decode() != 'x'
               for a,b,_,_ in added)
