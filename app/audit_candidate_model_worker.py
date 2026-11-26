"""Pinned candidate JSON-lines worker; real whole-input forward, no network."""
import os,sys,json,hashlib
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from app.audit_model_worker import file_sha,sha
from app.audit_candidate_registry import PROFILE,PROFILES,CODE_FILES,SCHEMAS
from app.audit_model_registry import role_of

def main():
 global PROFILE
 PROFILE=sys.argv[1] if len(sys.argv)>1 else PROFILE
 if PROFILE not in PROFILES:raise ValueError('unknown_model_profile')
 PINS=PROFILES[PROFILE]
 import torch
 from app.audit_axis_composed_model import AxisAwareComposedModel
 from app.pg295_causal_moe import CausalMoEConfig
 from app.audit_candidate_compatibility import compatibility
 from app.logic_pair_model import LogicPairModelV5
 from app.anonymous_logic_projection import build_logic_graph
 torch.set_num_threads(2)
 for _,path,pin in PINS.values():
  if file_sha(ROOT/path)!=pin:raise ValueError('candidate_checkpoint_pin_mismatch')
 a=torch.load(ROOT/PINS['A'][1],weights_only=True,map_location='cpu',mmap=True)
 b=torch.load(ROOT/PINS['B'][1],weights_only=True,map_location='cpu',mmap=True)
 expected_schema=SCHEMAS[PROFILE]
 if a['schema']!=expected_schema or b['repair_metadata']['syntax_profile']!='class_initializer_v1':raise ValueError('candidate_schema_mismatch')
 with torch.device('meta'):
  model_a=AxisAwareComposedModel(vocabulary=a['vocabulary'],config=CausalMoEConfig(**a['config']),slot_classes=a['slot_classes'],slot_decoder_layers=a.get('slot_decoder_layers',2),slot_decoder_heads=a.get('slot_decoder_heads',8))
 model_a.load_state_dict(a['model_state'],strict=True,assign=True);model_a.eval()
 cfg=dict(b['config']);assert cfg.pop('version')=='v5'
 model_b=LogicPairModelV5(**cfg);model_b.load_state_dict(b['state_dict'],strict=True);model_b.eval()
 counts={'A':0,'B':0}
 def hook(slot):
  def count(*_):counts[slot]+=1
  return count
 model_a.register_forward_hook(hook('A'));model_b.register_forward_hook(hook('B'))
 implementation={p:file_sha(ROOT/p) for p in CODE_FILES}
 for line in sys.stdin:
  try:
   req=json.loads(line);record=req['successor_record'];script=req['script']
   gate=compatibility(record,a['vocabulary'],a['config']['max_length'])
   if not gate['forward_allowed']:raise ValueError('candidate_input_incompatible')
   graph=build_logic_graph({'input.js':script},projection='span',allow_unowned=True,syntax_profile='class_initializer_v1')
   if graph.unmodeled_edges:raise ValueError('unrepresented_relation')
   graph_input={'texts':[t.hex() for t in graph.texts],'edges':graph.edges,'scopes':graph.scopes,'guards':graph.guard_node_indices}
   graph.pointers=[];graph.source_hashes={};before=dict(counts)
   ids=torch.tensor([[a['vocabulary'][t] for t in record['context_tokens']]])
   with torch.inference_mode():
    oa=model_a(ids,torch.ones_like(ids,dtype=torch.bool));ob=model_b(graph,is_vulnerable=False)
   if any(counts[s]!=before[s]+1 for s in counts) or not torch.isfinite(ob['logic_logit']).all() or not all(torch.isfinite(v).all() for v in oa['composition'].values()):raise ValueError('invalid_candidate_forward')
   slots={s:{i:v for v,i in a['slot_classes'][s].items()}[int(logits.argmax())] for s,logits in oa['composition'].items()}
   outputs={'A':{'effective_action':slots['next_action'],'missing_axes':record['core_missing_axes'],'advisory_slots':slots,'actionable':False},
     'B':{'score':float(ob['logic_logit'].sigmoid()),'finding_status':'candidate_only','actionable':False}}
   receipts=[]
   for slot in ('A','B'):
    mid,path,pin=PINS[slot]
    receipts.append({'slot':slot,'model_profile':PROFILE,'model_id':mid,'checkpoint_sha256':pin,
      'head_role':role_of(mid) or 'unknown_head_role',
      'source_sha256':hashlib.sha256(script.encode()).hexdigest(),'request_nonce':req['nonce'],
      'input_sha256':record['input_sha256'] if slot=='A' else sha(graph_input),
      'input_contract':record['schema'] if slot=='A' else 'pg588-class-initializer-v1',
      'input_completeness':('complete_core_observation' if not record['core_missing_axes'] else 'explicit_missing_core_observation') if slot=='A' else 'single_graph_structural_projection',
      'input_shape':{'tokens':len(record['context_tokens']),'missing_axes':record['core_missing_axes']} if slot=='A' else {'nodes':len(graph.texts),'edges':len(graph.edges),'unmodeled_edges':0},
      'successor_compatibility':{'input_sha256':record['input_sha256'],'token_count':gate['token_count'],'unknown_token_count':0,'capacity_fits':True,'forwarded_to_legacy_model':False,'successor_model_binding':mid} if slot=='A' else None,
      'architecture_class':'AxisAwareComposedModel' if slot=='A' else 'LogicPairModelV5','model_config':a['config'] if slot=='A' else b['config'],
      'parameter_count':sum(p.numel() for p in (model_a if slot=='A' else model_b).parameters()),'strict_state_dict':True,'weights_only':True,
      'forward_count':1,'cumulative_forward_count':counts[slot],'device':'cpu','training':False,'promotion_allowed':False,
      'untrained_AST_embedding_rows':a['grammar_coordinate_metadata']['new_embedding_rows'] if slot=='A' else 0,
      'untrained_uncertainty_embedding_rows':a.get('uncertainty_coordinate_metadata',{}).get('new_embedding_rows',0) if slot=='A' else 0,
      'untrained_feedback_embedding_rows':a.get('feedback_coordinate_metadata',{}).get('new_embedding_rows',0) if slot=='A' else 0,
      'untrained_collector_embedding_rows':a.get('collector_coordinate_metadata',{}).get('cumulative_new_embedding_rows',a.get('collector_coordinate_metadata',{}).get('new_embedding_rows',0)) if slot=='A' else 0,
      'implementation_sha256':implementation,'output':outputs[slot],'output_sha256':sha(outputs[slot])})
   print(json.dumps({'status':'passed','receipts':receipts}),flush=True)
  except Exception as error:
   print(json.dumps({'status':'failed','error_type':type(error).__name__,'error_code':str(error) if isinstance(error,ValueError) else 'candidate_worker_failure'}),flush=True)
if __name__=='__main__':main()
