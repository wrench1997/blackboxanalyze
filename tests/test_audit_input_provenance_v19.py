from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/website_hybrid_plan_execution_v1/input_provenance_v19"))
from source_provenance import ledger_belief
from long_context import extend_positions
import torch
from types import SimpleNamespace
from torch import nn

def test_ledger_independent_of_source():
 a,p=ledger_belief([{'sequence':1,'type':'task_created'}],1)
 assert a['state']=='observed' and p['numeric_calibrated_prior_inferred'] is False

def test_missing_ledger_rejected():
 import pytest
 with pytest.raises(ValueError):ledger_belief([],1)

def test_noninitial_ledger_not_assumed_empty():
 a,p=ledger_belief([{'sequence':1,'type':'model_forward_receipts'}],1)
 assert a is None and not p['no_belief_updates']

def test_position_prefix_preserved_and_untrained():
 config=SimpleNamespace(max_length=4,initializer_range=.02)
 m=SimpleNamespace(config=config,backbone=SimpleNamespace(config=config,position_embedding=nn.Embedding(4,8)))
 old=m.backbone.position_embedding.weight.detach().clone();r=extend_positions(m,8)
 assert torch.equal(old,m.backbone.position_embedding.weight[:4])
 assert m.backbone.position_embedding(torch.tensor([7])).shape==(1,8)
 assert not r['trusted_preflight_eligible'] and not r['new_position_rows_trained']
