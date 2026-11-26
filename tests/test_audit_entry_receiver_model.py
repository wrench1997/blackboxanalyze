import copy
import pytest
import torch
from app.audit_entry_receiver_model import EntryReceiverCoordinatesLogicModel
from app.audit_entry_event_model import EntryEventCoordinatesLogicModel
from app.audit_entry_graph_v5 import build_entry_graph


def test_same_parameters_new_abi_only_and_no_missing_axis_fallback():
    torch.set_num_threads(2);cfg=dict(d_model=16,n_encoder_layers=1,n_heads=2,window=64,microbatch=32,dropout=0)
    torch.manual_seed(7);old=EntryEventCoordinatesLogicModel(**cfg).eval()
    new=EntryReceiverCoordinatesLogicModel(**cfg).eval();new.load_state_dict(old.state_dict(),strict=True)
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items())
    g=build_entry_graph({'a.js':'const field=make();const alias=field;alias.value;'})
    with torch.inference_mode():
        with pytest.raises(ValueError,match='input_version_mismatch'):old(g)
        out=new(g);assert out['input_profile']=='source_scope_entry_v5' and torch.isfinite(out['logic_logit'])
        for axis in ['member_coordinate_axis_encoded','receiver_binding_axis_encoded']:
            bad=copy.deepcopy(g);bad.projection_stats[axis]=False
            with pytest.raises(ValueError,match='input_version_mismatch'):new(bad)
        with pytest.raises(ValueError,match='no_oracle_argument'):new(g,is_vulnerable=True)
