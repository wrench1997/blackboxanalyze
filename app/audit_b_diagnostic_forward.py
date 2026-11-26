"""Pinned B-only real forward; diagnostic receipt cannot authorize dispatch."""
from pathlib import Path
import math,hashlib
from .audit_runtime_contract import digest,_signature
from .audit_candidate_registry import PROFILES
from .audit_model_worker import file_sha


class BDiagnosticForward:
    def __init__(self):
        import torch
        from .logic_pair_model import LogicPairModelV5
        root=Path(__file__).resolve().parents[1]
        self.pin=PROFILES['axis_uncertainty_pilot_v1']['B']
        assert file_sha(root/self.pin[1])==self.pin[2]
        saved=torch.load(root/self.pin[1],weights_only=True,map_location='cpu',mmap=True)
        config=dict(saved['config']);assert config.pop('version')=='v5'
        torch.set_num_threads(2)
        self.model=LogicPairModelV5(**config);self.model.load_state_dict(saved['state_dict'],strict=True);self.model.eval()
        self.count=0
        def count(*args):self.count+=1
        self.model.register_forward_hook(count)

    def forward(self,script):
        import torch
        from .anonymous_logic_projection import build_logic_graph
        graph=build_logic_graph({'input.js':script},projection='span',allow_unowned=True,syntax_profile='class_initializer_v1')
        if graph.unmodeled_edges:raise ValueError('unrepresented_relation')
        abstract={'texts':[t.hex() for t in graph.texts],'edges':graph.edges,'scopes':graph.scopes,'guards':graph.guard_node_indices}
        graph.pointers=[];graph.source_hashes={};before=self.count
        with torch.inference_mode():out=self.model(graph,is_vulnerable=False)
        score=float(out['logic_logit'].sigmoid())
        assert self.count==before+1 and math.isfinite(score)
        body={'kind':'B_diagnostic_forward','slot':'B','model_id':self.pin[0],'checkpoint_sha256':self.pin[2],
              'source_sha256':hashlib.sha256(script.encode()).hexdigest(),'input_sha256':digest(abstract),
              'forward_count':1,'cumulative_forward_count':self.count,'score':score,'training_steps':0,
              'device':'cpu','execution_authorized':False,'calibrated':False}
        return {'body':body,'signature':_signature(body)}
