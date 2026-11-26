"""Isolated CPU-only, pinned two-model forward worker. JSON lines on stdin."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
PINS = {
    'A': ('pg384-browser-v1', 'artifacts/pg384-binding-composition-a800/pg375_seed_38101.pt',
          '8fa769c3dbc91c1a803733ac56e038847e29f5477655c7e6d5077cb7ab879b4d'),
    'B': ('pg588-v5-single-graph', 'research/pg588_checkpoint_final.pt',
          '3c7137dd8eee9dd42fb602534f3be2c9f0eb445eb156185818dfdb770c17adb6'),
}

def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',', ':')).encode()).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main():
    import torch
    from app import v601_browser_model as browser
    from app.logic_pair_model import LogicPairModelV5
    from app.anonymous_logic_projection import build_logic_graph
    from app.audit_model_registry import role_of
    torch.set_num_threads(2)
    for _, path, pin in PINS.values():
        if file_sha(ROOT/path)!=pin: raise ValueError('checkpoint_pin_mismatch')
    os.environ['V601_BROWSER_MODEL']='1'
    model_a, vocabulary_a, _, max_length_a = browser._load()
    saved=torch.load(ROOT/PINS['B'][1],map_location='cpu',weights_only=True,mmap=True)
    if saved['schema']!='pg588-logic-pairs-v5-zero-oracle': raise ValueError('model_b_schema_mismatch')
    config=dict(saved['config'])
    if config.pop('version')!='v5': raise ValueError('model_b_version_mismatch')
    model_b=LogicPairModelV5(**config)
    model_b.load_state_dict(saved['state_dict'],strict=True); model_b.eval()
    counts={'A':0,'B':0}
    def hook(slot):
        def count(*_): counts[slot]+=1
        return count
    model_a.register_forward_hook(hook('A'));model_b.register_forward_hook(hook('B'))
    implementation={n:file_sha(ROOT/n) for n in ['app/v601_browser_model.py',
        'app/logic_pair_model.py','app/anonymous_logic_projection.py','app/audit_model_worker.py']}
    for line in sys.stdin:
        try:
            request=json.loads(line)
            successor=request.get('successor_tokens')
            compatibility=None
            if successor is not None:
                if not isinstance(successor,list) or not all(isinstance(t,str) for t in successor):
                    raise ValueError('invalid_successor_tokens')
                compatibility={'input_sha256':sha(successor),'token_count':len(successor),
                    'legacy_max_length':max_length_a,'capacity_fits':len(successor)<=max_length_a,
                    'unknown_token_count':sum(t not in vocabulary_a for t in successor),
                    'forwarded_to_legacy_model':False,'successor_model_binding':'pending_new_checkpoint'}
            before=dict(counts)
            out_a=browser.infer(request['surface'],request['routes'],'pg384-browser-v1')
            if out_a['forward_passes']!=1 or counts['A']-before['A']!=1:
                raise ValueError('model_a_no_verified_forward')
            graph=build_logic_graph({'input.js':request['script']},projection='span',allow_unowned=True)
            if graph.unmodeled_edges: raise ValueError('unrepresented_relation')
            graph_input={'texts':[x.hex() for x in graph.texts], 'edges':graph.edges,
                         'scopes':graph.scopes, 'guards':graph.guard_node_indices}
            # Coordinates/identity/source bytes stay outside the model object.
            graph.pointers=[];graph.source_hashes={}
            with torch.inference_mode():
                out_b=model_b(graph,is_vulnerable=False)
            if counts['B']-before['B']!=1 or not torch.isfinite(out_b['logic_logit']).all():
                raise ValueError('model_b_invalid_forward')
            outputs={'A':{'effective_action':'ask','missing_axes':out_a['adapter']['missing_axes'],
                          'advisory_slots':out_a['advisory_slots'], 'actionable':False},
                     'B':{'score':float(torch.sigmoid(out_b['logic_logit']).item()),
                          'finding_status':'candidate_only','actionable':False}}
            receipts=[]
            for slot in ['A','B']:
                model_id,path,pin=PINS[slot]
                receipts.append(dict(slot=slot,model_id=model_id,checkpoint_sha256=pin,
                    head_role=role_of(model_id) or 'unknown_head_role',
                    model_profile='legacy_v1',
                    successor_compatibility=compatibility if slot=='A' else None,
                    architecture_class=('ComposedRuleIRModel' if slot=='A' else 'LogicPairModelV5'),
                    parameter_count=sum(p.numel() for p in (model_a if slot=='A' else model_b).parameters()),
                    strict_state_dict=True,weights_only=True,
                    model_config=(model_a.config.__dict__ if slot=='A' and hasattr(model_a,'config')
                                  and hasattr(model_a.config,'__dict__') else model_b.config if slot=='B' else {}),
                    input_contract=('bba-pg384-browser-adapter-v3' if slot=='A' else saved['schema']),
                    input_sha256=sha(out_a['adapter']['tokens'] if slot=='A' else graph_input),
                    input_completeness=('partial_missing_axes' if slot=='A' else 'single_graph_structural_projection'),
                    input_shape=({'tokens':len(out_a['adapter']['tokens']),
                        'missing_axes':out_a['adapter']['missing_axes']} if slot=='A' else
                        {'nodes':len(graph.texts),'edges':len(graph.edges),'unmodeled_edges':len(graph.unmodeled_edges)}),
                    source_sha256=hashlib.sha256(request['script'].encode()).hexdigest(),
                    forward_count=1,cumulative_forward_count=counts[slot],
                    request_nonce=request['nonce'],device='cpu',training=False,
                    implementation_sha256=implementation,output=outputs[slot],output_sha256=sha(outputs[slot])))
            print(json.dumps({'status':'passed','receipts':receipts}),flush=True)
        except Exception as e:
            print(json.dumps({'status':'failed','error_type':type(e).__name__,
                'error_code':str(e) if isinstance(e,ValueError) else 'model_worker_failure'}),flush=True)

if __name__=='__main__': main()
