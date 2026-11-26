import torch
from app.audit_axis_composed_model import AxisAwareComposedModel,EARLY_SLOTS
from app.audit_policy_supervision import AXES
from app.pg295_causal_moe import CausalMoEConfig
from scripts.run_pg375_composed_rule_ir_candidate import SLOTS

def fixture():
    torch.manual_seed(2)
    vocab={t:i for i,t in enumerate([t for a in AXES for t in (f'runtime_{a}_state=observed',f'runtime_{a}_value=unknown')])}
    config=CausalMoEConfig(d_model=8,n_heads=2,n_layers=1,experts=2,expert_hidden=16,top_k=1,dropout=0,max_length=64)
    model=AxisAwareComposedModel(vocabulary=vocab,config=config,slot_classes={s:{'a':0,'b':1} for s in SLOTS},slot_decoder_layers=1)
    return model.eval(),torch.arange(26).reshape(1,26)

def test_neural_early_predictions_feed_later_decoder():
    model,ids=fixture();seen=[]
    handle=model.previous_value_embedding.register_forward_pre_hook(lambda module,args:seen.append(int(args[0][0])))
    with torch.no_grad():
        for index,s in enumerate(EARLY_SLOTS):
            h=model.axis_early_heads.heads[s];h.weight.zero_();h.bias.copy_(torch.tensor([0.,3.]) if index!=1 else torch.tensor([3.,0.]))
            model.slot_heads[s].weight.zero_();model.slot_heads[s].bias.copy_(torch.tensor([9.,0.]))
        out=model(ids,torch.ones_like(ids,dtype=torch.bool))
    assert [int(out['composition'][s].argmax()) for s in EARLY_SLOTS]==[1,0,1]
    assert seen[78:82]==[0,2,1,2]
    assert set(out['composition'])==set(SLOTS)
    handle.remove()

def test_early_decisions_do_not_read_teacher_answers():
    model,ids=fixture();mask=torch.ones_like(ids,dtype=torch.bool)
    with torch.no_grad():
        a=model(ids,mask,teacher_slot_labels=torch.zeros(1,13,dtype=torch.long))
        b=model(ids,mask,teacher_slot_labels=torch.ones(1,13,dtype=torch.long))
    assert all(torch.equal(a['composition'][s],b['composition'][s]) for s in EARLY_SLOTS)

def test_readout_gradients_and_original_parameter_shapes():
    model,ids=fixture();mask=torch.ones_like(ids,dtype=torch.bool)
    out=model(ids,mask,teacher_slot_labels=torch.zeros(1,13,dtype=torch.long))
    loss=sum(torch.nn.functional.cross_entropy(out['composition'][s],torch.tensor([1])) for s in EARLY_SLOTS)
    loss.backward()
    assert all(model.axis_early_heads.heads[s].weight.grad.abs().sum()>0 for s in EARLY_SLOTS)
    assert model.backbone.config.max_length==64
