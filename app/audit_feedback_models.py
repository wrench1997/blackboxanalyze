"""Actual post-probe candidate forwards, strictly diagnostic and non-dispatchable."""
from pathlib import Path
import time,hashlib
from .audit_runtime_contract import digest,_signature,verify_signed
from .audit_candidate_compatibility import compatibility
from .audit_model_worker import file_sha

ROOT=Path(__file__).resolve().parents[1]
PROFILE='axis_feedback_coordinates_v1'
PINS={'A':('bba-A-feedback-coordinates-v1','research/website_hybrid_plan_execution_v1/model_feedback_v1/candidate.pt','33cafe29c7edeb4b8865b046070722fa72b425cebc56948d57615c361dfa2c5d'),
 'B':('bba-B-class-initializer-pilot-v1','research/website_hybrid_b_pilot_v1/candidate.pt','f3091a7e05786937dbda7cc3878567f94fb3252d359cef38a17637d8edeb639a')}

class FeedbackModelPair:
    def __init__(self):
        import torch
        from .audit_axis_composed_model import AxisAwareComposedModel
        from .pg295_causal_moe import CausalMoEConfig
        from .logic_pair_model import LogicPairModelV5
        torch.set_num_threads(2)
        for _,path,pin in PINS.values():
            if file_sha(ROOT/path)!=pin:raise ValueError('feedback_checkpoint_pin_mismatch')
        a=torch.load(ROOT/PINS['A'][1],map_location='cpu',weights_only=True,mmap=True)
        b=torch.load(ROOT/PINS['B'][1],map_location='cpu',weights_only=True,mmap=True)
        if a['schema']!='bba-A-feedback-coordinates-v1':raise ValueError('feedback_checkpoint_schema')
        self.saved=a
        with torch.device('meta'):
            self.a=AxisAwareComposedModel(vocabulary=a['vocabulary'],config=CausalMoEConfig(**a['config']),slot_classes=a['slot_classes'],slot_decoder_layers=a.get('slot_decoder_layers',2),slot_decoder_heads=a.get('slot_decoder_heads',8))
        self.a.load_state_dict(a['model_state'],strict=True,assign=True);self.a.eval()
        config=dict(b['config']);assert config.pop('version')=='v5'
        self.b=LogicPairModelV5(**config);self.b.load_state_dict(b['state_dict'],strict=True);self.b.eval()
        self.count={'A':0,'B':0}
        def hook(slot):
            def increment(*args):self.count[slot]+=1
            return increment
        self.a.register_forward_hook(hook('A'));self.b.register_forward_hook(hook('B'))
        self.implementation={p:file_sha(ROOT/p) for p in ('app/audit_feedback_models.py','app/audit_feedback_input.py',
            'app/audit_abstract_planner.py','app/audit_axis_composed_model.py','app/audit_axis_readout.py',
            'app/anonymous_logic_projection.py','app/abstract_logic_input.py','app/logic_pair_model.py')}

    def forward(self,script,capture):
        import torch
        from .anonymous_logic_projection import build_logic_graph
        from .audit_web_observation import encode_successor
        if not verify_signed(capture.get('receipt'),'model_feedback_observation'):
            raise ValueError('untrusted_model_feedback_capture')
        observed=capture['receipt']['body'];record=capture['input']
        if (observed['expires_at']<=time.time() or hashlib.sha256(script.encode()).hexdigest()!=observed['source_sha256'] or
            observed['input_sha256']!=record['input_sha256'] or observed['core_axes_sha256']!=digest(record['core_axes']) or
            observed['observation_sha256']!=digest(record['observations'])):
            raise ValueError('feedback_capture_scope_or_integrity')
        if encode_successor(record['observations'],record['core_axes'])!=record:raise ValueError('noncanonical_feedback_input')
        gate=compatibility(record,self.saved['vocabulary'],self.saved['config']['max_length'])
        if not gate['forward_allowed']:raise ValueError('feedback_input_incompatible')
        graph=build_logic_graph({'input.js':script},projection='span',allow_unowned=True,syntax_profile='class_initializer_v1')
        if graph.unmodeled_edges:raise ValueError('feedback_unrepresented_graph')
        graph_hash=digest({'texts':[x.hex() for x in graph.texts],'edges':graph.edges,'scopes':graph.scopes,'guards':graph.guard_node_indices})
        graph.pointers=[];graph.source_hashes={};before=dict(self.count)
        ids=torch.tensor([[self.saved['vocabulary'][t] for t in record['context_tokens']]])
        with torch.inference_mode():
            a=self.a(ids,torch.ones_like(ids,dtype=torch.bool));b=self.b(graph,is_vulnerable=False)
        if any(self.count[s]!=before[s]+1 for s in ('A','B')):raise ValueError('feedback_forward_count')
        if not torch.isfinite(b['logic_logit']).all() or not all(torch.isfinite(v).all() for v in a['composition'].values()):raise ValueError('feedback_nonfinite_forward')
        slots={s:{i:v for v,i in self.saved['slot_classes'][s].items()}[int(logits.argmax())] for s,logits in a['composition'].items()}
        outputs={'A':{'advisory_slots':slots,'effective_action':slots['next_action'],'actionable':False},
            'B':{'structural_score':float(b['logic_logit'].sigmoid()),'actionable':False}}
        receipts=[]
        for slot in ('A','B'):
            identity,path,pin=PINS[slot]
            body=dict(kind='feedback_model_forward',slot=slot,model_profile=PROFILE,model_id=identity,
                checkpoint_sha256=pin,task_id=observed['task_id'],revision=observed['revision'],
                source_sha256=observed['source_sha256'],session_id=observed['session_id'],
                capture_receipt_sha256=digest(observed),execution_sha256=observed['execution_sha256'],
                input_sha256=record['input_sha256'] if slot=='A' else graph_hash,
                feedback_conditioned=slot=='A',input_contract='whole_web_plus_committed_feedback' if slot=='A' else 'structural_graph_only_no_feedback_conditioning',
                forward_count=1,cumulative_forward_count=self.count[slot],device='cpu',training_steps=0,
                output=outputs[slot],output_sha256=digest(outputs[slot]),implementation_sha256=self.implementation,
                expires_at=observed['expires_at'],strict_state_dict=True,execution_authorized=False,
                untrained_feedback_embedding_rows=self.saved['feedback_coordinate_metadata']['new_embedding_rows'] if slot=='A' else 0)
            receipts.append({'body':body,'signature':_signature(body)})
        body=dict(kind='feedback_model_pair',task_id=observed['task_id'],revision=observed['revision'],
            capture=capture,receipts=receipts,compatibility=gate,expires_at=observed['expires_at'],
            actual_forward_count=2,execution_authorized=False,model_repair_gate='not_evaluated')
        return {'body':body,'signature':_signature(body)}
