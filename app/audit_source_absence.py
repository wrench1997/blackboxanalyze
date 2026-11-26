"""Measured source/ledger absence in a closed frontend scope, not WAF or calibration.
Never generalizes an absence assertion to unreviewed source or implicit runtime.
"""
import hashlib
PROFILE='closed_frontend_source_v1'

def source_absence(script):
 from pathlib import Path
 import json
 path=Path(__file__).resolve().parents[1]/'research/website_hybrid_a_axes_v1/reviewed_frontend_sources.json'
 if hashlib.sha256(path.read_bytes()).hexdigest()!='d82bc1e8a91bc474d229aab344f309c17113eaa60da2106118001a2744f04632':raise ValueError('closed_source_manifest_changed')
 allowed=set(json.loads(path.read_text(encoding='utf-8'))['source_hashes'])
 sha=hashlib.sha256(script.encode()).hexdigest()
 manifest_sha=hashlib.sha256(path.read_bytes()).hexdigest()
 if sha not in allowed:return {'profile':PROFILE,'status':'unknown_source','source_sha256':sha,'reviewed_manifest_sha256':manifest_sha}
 import tree_sitter,tree_sitter_javascript
 raw=script.encode();tree=tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language())).parse(raw)
 if tree.root_node.has_error:raise ValueError('source_parse_error')
 encoders={b'encodeURIComponent',b'decodeURIComponent',b'encodeURI',b'decodeURI',b'btoa',b'atob'}
 filters={b'replace',b'replaceAll',b'filter',b'trim',b'toLowerCase',b'toUpperCase',b'normalize'}
 counts={'encoding_calls':0,'filter_transform_calls':0,'call_nodes':0,'named_nodes':0};stack=[tree.root_node]
 while stack:
  n=stack.pop();stack.extend(n.named_children);counts['named_nodes']+=1
  if n.type!='call_expression':continue
  counts['call_nodes']+=1;fn=n.child_by_field_name('function')
  if fn is None:raise ValueError('call_function_missing')
  key=fn.child_by_field_name('property') if fn.type=='member_expression' else fn
  value=raw[key.start_byte:key.end_byte] if key is not None else b''
  counts['encoding_calls']+=value in encoders;counts['filter_transform_calls']+=value in filters
 from .audit_js_request_declarations import fetch_declarations
 declarations=fetch_declarations(script)
 request_projection=None
 if declarations['fetch_count']:
  rows=declarations['fetch_declarations']
  if (len(rows)!=1 or declarations['fetch_method']!='POST' or
      declarations['fetch_target_shape']!='path_like' or
      declarations['fetch_path_sha256']!=hashlib.sha256(b'/echo').hexdigest() or
      rows[0].get('declaration_state')!='explicit_method_candidate' or
      rows[0].get('content_type_class')!='json' or rows[0].get('body_encoding')!='json_utf8'):
   return {'profile':PROFILE,'status':'unknown_request_encoding','scope':'frontend_script_only',
    'source_sha256':sha,'reviewed_manifest_sha256':manifest_sha,'counts':counts,
    'request_declaration_count':declarations['fetch_count'],'WAF_absence_inferred':False,
    'identity_for_all_inputs_proved':False}
  request_projection={'declaration_count':1,'method':'post','target_shape':'path_like',
   'path_sha256':declarations['fetch_path_sha256'],'content_type_class':'json',
   'body_encoding':'json_utf8','runtime_fetch_proved':False,'model_send_permission':False}
 # The reviewed cohort has no custom encoding/filter transformations. If a
 # reviewed source changes, this guard refuses an inference rather than guessing.
 if counts['encoding_calls'] or counts['filter_transform_calls']:raise ValueError('closed_source_absence_contract_changed')
 return {'profile':PROFILE,'status':'measured_closed_source_absence','scope':'frontend_script_only',
  'source_sha256':sha,'reviewed_manifest_sha256':manifest_sha,'counts':counts,
  'request_encoding_projection':request_projection,
  'WAF_absence_inferred':False,'identity_for_all_inputs_proved':False}

def measured_axes(script,events,revision):
 proof=source_absence(script)
 if proof['status']!='measured_closed_source_absence':return {},proof
 if len(events)!=revision or [r['sequence'] for r in events]!=list(range(1,revision+1)):
  raise ValueError('ledger_snapshot_incomplete')
 def observed(value,provenance):return {'state':'observed','value':value,'provenance':provenance}
 core={
  'encoding_observed':observed(
   proof['request_encoding_projection']['body_encoding'] if proof.get('request_encoding_projection') else 'no_frontend_encoding_call',
   'closed_script_fetch_json_declaration' if proof.get('request_encoding_projection') else 'closed_script_ast_call_inventory'),
  'filter_class':observed('none_in_closed_frontend_source','closed_script_ast_transform_inventory'),
  'filter_state':observed('no_frontend_filter_declared','closed_script_ast_transform_inventory')}
 initial=all(r['type'] in {'task_created','task_control','preflight_worker_claimed','preflight_worker_expired'} for r in events)
 if initial:core['belief_state']=observed('ledger_no_belief_updates','complete_committed_event_snapshot')
 proof['ledger_snapshot']={'revision':revision,'event_count':len(events),'no_belief_updates':initial}
 proof['numeric_calibrated_prior_inferred']=False
 return core,proof
