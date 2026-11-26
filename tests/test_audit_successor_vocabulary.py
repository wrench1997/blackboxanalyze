import pytest
from app.pg331_web_tokenizer import build_vocabulary,encode_strict

def test_append_preserves_every_legacy_id():
    base={'[PAD]':0,'[UNK]':1,'z_old':2}
    first=build_vocabulary([{'context_tokens':['a_new']}],base_vocabulary=base)
    assert all(first[t]==i for t,i in base.items())
    second=build_vocabulary([{'context_tokens':['0_new']}],base_vocabulary=first)
    assert all(second[t]==i for t,i in first.items())
    assert second['0_new']>=len(first) and base=={'[PAD]':0,'[UNK]':1,'z_old':2}

@pytest.mark.parametrize('vocab',[{'a':1},{'a':0,'b':0},{'a':True},{'a':-1},{'':0}])
def test_invalid_ids_rejected(vocab):
    with pytest.raises(ValueError,match='contiguous'):build_vocabulary([],base_vocabulary=vocab)

def test_build_without_base_remains_deterministic():
    assert build_vocabulary([{'context_tokens':['x','z']}])==build_vocabulary([{'context_tokens':['z','x']}])

def test_no_unknown_mapping_or_truncation():
    vocab={'[PAD]':0,'[UNK]':1,'a':2}
    assert encode_strict(['a']*354,vocab,max_length=768)==[2]*354
    with pytest.raises(ValueError,match='capacity'):encode_strict(['a']*354,vocab,max_length=128)
    with pytest.raises(ValueError,match='vocabulary'):encode_strict(['unseen'],vocab,max_length=768)
    with pytest.raises(ValueError,match='capacity'):encode_strict(['a']*705,vocab,max_length=768)

def test_target_tokens_not_automatically_added():
    vocab=build_vocabulary([{'context_tokens':['abstract'],'target_tokens':['verdict=answer']}])
    assert 'verdict=answer' not in vocab

def test_checkpoint_expansion_preserves_rows_and_tie():
    import torch
    from app.audit_successor_checkpoint import expand_state
    token=torch.arange(6,dtype=torch.float32).reshape(3,2)
    state={'backbone.token_embedding.weight':token,'backbone.lm_head.weight':token,
        'backbone.position_embedding.weight':torch.ones(4,2),'untouched':torch.tensor([7.])}
    kwargs=dict(max_length=8,seed=20261010,initializer_range=.02)
    new=expand_state(state,{'a':0,'b':1,'c':2},{'a':0,'b':1,'c':2,'d':3},**kwargs)
    assert torch.equal(new['backbone.token_embedding.weight'][:3],token)
    assert new['backbone.token_embedding.weight'].data_ptr()==new['backbone.lm_head.weight'].data_ptr()
    assert torch.equal(new['backbone.position_embedding.weight'][:4],state['backbone.position_embedding.weight'])
    assert new['untouched'] is state['untouched'] and state['backbone.position_embedding.weight'].shape[0]==4
    repeat=expand_state(state,{'a':0,'b':1,'c':2},{'a':0,'b':1,'c':2,'d':3},**kwargs)
    assert torch.equal(new['backbone.token_embedding.weight'],repeat['backbone.token_embedding.weight'])
    with pytest.raises(ValueError,match='token_id'):
        expand_state(state,{'a':0,'b':1,'c':2},{'a':1,'b':0,'c':2},**kwargs)
