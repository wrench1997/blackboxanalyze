"""Source-grounded browser baseline capture and versioned successor input.

No payload, oracle answer, concrete URL/identifier or response body is emitted.
This is collection/representation, not a verdict or a trained new model.
"""
import hashlib
import math
import time
from urllib.parse import urlsplit,parse_qsl
from .audit_runtime_contract import digest,_signature,verify_signed
from .pg331_web_tokenizer import _ontology,tokenize_web_observation

DOM_CAPTURE=r"""() => {
 const shape = s => !s ? 'empty' : /^[a-z]+$/i.test(s) ? 'alpha' : /^[a-z0-9_-]+$/i.test(s) ? 'word_mixed' : 'mixed';
 const known = new Set(['id','class','type','name','role','aria-label','href','src','method','action','value','integrity']);
 const all = [...document.querySelectorAll('*')];
 const elements = all.slice(0,256).map(e => {
   let depth=0; for(let p=e.parentElement;p;p=p.parentElement)depth++;
   const direct = ['SCRIPT','STYLE'].includes(e.tagName) ? '' : [...e.childNodes].filter(n=>n.nodeType===3).map(n=>n.textContent).join('');
   return {tag:e.tagName.toLowerCase(),depth,sibling_count:e.parentElement?e.parentElement.children.length:1,
     role:['button','textbox','form','navigation','main'].includes(e.getAttribute('role'))?e.getAttribute('role'):'not_observed',
     id_shape:shape(e.id),class_shape:shape(e.className||''),text_shape:shape(direct),text_length:direct.length,
     attribute_presence:[...e.attributes].map(a=>a.name).filter(n=>known.has(n))};
 });
 return {elements,total_elements:all.length,doctype:document.doctype?'html':'not_observed',
   html_lang:document.documentElement.lang?'present':'empty',head_count:document.querySelectorAll('head').length,
   meta_count:document.querySelectorAll('meta').length,style_count:document.querySelectorAll('style').length,
   script_count:document.scripts.length,title_shape:shape(document.title),
   link_count:document.querySelectorAll('a[href]').length,form_count:document.forms.length,
   input_count:document.querySelectorAll('input,textarea,select').length};
}"""

SUCCESSOR_INPUT_SCHEMA = 'bba-whole-web-successor-input-v3'

def javascript_projection(script):
    from .audit_ast_topology import project_topology
    import tree_sitter,tree_sitter_javascript
    raw=script.encode();tree=tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language())).parse(raw)
    if tree.root_node.has_error:raise ValueError('javascript_parse_error')
    stack=[tree.root_node];nodes=0;properties=set();calls=0;listeners=0
    while stack:
        n=stack.pop();nodes+=1;stack.extend(n.children)
        if n.type=='member_expression':
            prop=n.child_by_field_name('property')
            if prop is not None:properties.add(raw[prop.start_byte:prop.end_byte].decode())
        if n.type=='call_expression':
            calls+=1
            function=n.child_by_field_name('function')
            if function is not None and function.type=='member_expression':
                prop=function.child_by_field_name('property')
                if prop is not None and raw[prop.start_byte:prop.end_byte]==b'addEventListener':listeners+=1
    # Syntax categories only; property spelling is never retained in context.
    sinks=[]
    if 'innerHTML' in properties:sinks.append('dom_markup_member')
    if 'textContent' in properties:sinks.append('dom_text_member')
    return {'ast_node_count':nodes,
        'syntax_shape':'parsed_ast','sink_category':sinks[0] if len(sinks)==1 else 'mixed' if sinks else 'not_observed',
        'event_handler_count':listeners,
        'event_handler_kinds':['listener_registration'] if 'addEventListener' in properties else [],
        'call_count':calls,'ordered_ast':project_topology(script)}

def encode_successor(observation,core):
    required={'method','surface_context','surface_family','parameter_role','encoding_observed',
        'filter_state','filter_class','surface_syntax_observed','surface_shape_observed',
        'response_shape_observed','history_action','belief_state','step_budget'}
    if set(core)!=required:raise ValueError('core_axis_inventory_mismatch')
    base=tokenize_web_observation(observation)
    if base['loss_report']['raw_fields_omitted']:raise ValueError('raw_or_evaluator_fields_rejected')
    ontology=_ontology()
    adapter_values=dict(ontology.get('adapter_token_inventory') or {})
    bounded_ranges=dict(ontology.get('bounded_token_ranges') or {})
    extension=['runtime_schema=web_observation_v2']
    missing=[]
    for name in sorted(required):
        row=core[name]
        if (not isinstance(row,dict) or set(row)!={'state','value','provenance'} or
            row['state'] not in {'observed','not_observed','unknown'} or
            not isinstance(row['provenance'],str) or not row['provenance'] or len(row['provenance'])>80 or
            any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in row['provenance'])):
            raise ValueError('invalid_core_axis')
        if row['state']!='observed':missing.append(name)
        value=str(row['value'])
        if not value or len(value)>64 or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in value):
            raise ValueError('invalid_abstract_value')
        value_key=f'runtime_{name}_value'
        if name=='step_budget':
            limits=bounded_ranges.get(value_key)
            if row['state']!='observed':
                if value!=row['state']:
                    raise ValueError('runtime_state_value_mismatch')
            elif (not isinstance(limits,dict) or type(limits.get('minimum')) is not int or
                  type(limits.get('maximum')) is not int or not value.isdecimal() or
                  str(int(value))!=value or not limits['minimum']<=int(value)<=limits['maximum']):
                raise ValueError('runtime_value_outside_declared_inventory')
        else:
            allowed=adapter_values.get(value_key)
            if not isinstance(allowed,list) or value not in allowed:
                raise ValueError('runtime_value_outside_declared_inventory')
        # A partial measurement is distinct from no observation, but cannot
        # certify a known role. Only ontology-declared pairs may express this;
        # all other axes retain the existing strict state/value contract.
        constrained_state=ontology.get('runtime_value_state_constraints',{}).get(value_key,{}).get(value)
        if (constrained_state is not None and row['state']!=constrained_state or
            constrained_state is None and (
                row['state'] in {'not_observed','unknown'} and value!=row['state'] or
                row['state']=='observed' and value in {'not_observed','unknown'})):
            raise ValueError('runtime_state_value_mismatch')
        extension.extend([f'runtime_{name}_state='+row['state'],f'runtime_{name}_value='+value])
    tokens=base['context_tokens']+['runtime_extension=begin']+extension+['runtime_extension=end']
    js=observation.get('javascript_surface',{})
    if 'ordered_ast' in js:
        from .audit_ast_topology import topology_tokens
        tokens+=topology_tokens(js['ordered_ast'])
    return {'schema':SUCCESSOR_INPUT_SCHEMA,'context_tokens':tokens,
        'input_sha256':digest(tokens),'core_missing_axes':missing,'observations':observation,'core_axes':core,
        'pg331_loss_report':base['loss_report'],'required_window':len(tokens)+64,
        'recommended_candidate_window':math.ceil((len(tokens)+64)/256)*256,
        'training_eligible':False,'promotion_allowed':False}

def collect_baseline(browser,target,store,task_id,*,observer_profile='legacy_v1'):
    if observer_profile not in {'legacy_v1','closed_frontend_source_v1'}:raise ValueError('unknown_observer_profile')
    if not target.verify():raise ValueError('target_attestation_required')
    task=store.get(task_id)
    if task['status']!='preflight' or task['target_origin']!=target.origin:raise ValueError('baseline_task_scope')
    context=browser.new_context(service_workers='block');errors=[];blocked=[]
    try:
        allowed={target.origin+'/',target.origin+'/app.js'}
        # The CVE range serves its vulnerable library as an ordinary web-visible script, so the
        # baseline must let that one request through.  Every other profile keeps the two-entry
        # allowlist it has always had.
        if getattr(target,'fixture_profile',None)=='cve_range_lodash_v1':
            allowed.add(target.origin+'/lodash.js')
        def route(r):
            if r.request.url in allowed:r.continue_()
            else:blocked.append(True);r.abort()
        context.route('**/*',route)
        page=context.new_page();page.on('pageerror',lambda _:errors.append(True))
        response=page.goto(target.origin+'/',wait_until='networkidle',timeout=30000)
        if response is None or response.status!=200 or errors or blocked:raise ValueError('baseline_transport_or_script_failure')
        dom=page.evaluate(DOM_CAPTURE)
        if dom['total_elements']>256:raise ValueError('document_capacity_exceeded_no_truncation')
        script_response=context.request.get(target.origin+'/app.js')
        script_bytes=script_response.body()
        script_sha=hashlib.sha256(script_bytes).hexdigest()
        if script_response.status!=200 or script_sha!=target.script_sha256:raise ValueError('observed_script_hash_mismatch')
        if len(script_bytes)>32768:raise ValueError('script_capacity_exceeded')
        js=javascript_projection(script_bytes.decode('utf-8'));js['script_count']=dom['script_count']
        # No auth/cookie/header values, URL literals or response bodies survive.
        request={'method':response.request.method,'placement':'query','query_count':len(parse_qsl(urlsplit(response.url).query)),
            'body_shape':'empty','parameters':[]}
        headers=response.headers
        content=headers.get('content-type','').lower()
        response_view={'status_class':str(response.status//100)+'xx',
            'content_type_class':'html' if 'text/html' in content else 'other',
            'body_length':len(response.body()),'body_shape':'document_markup' if 'text/html' in content else 'unknown',
            'connection_outcome':'received'}
        actions=store.action_list(task_id)
        observation={'document_structure':{k:v for k,v in dom.items() if k not in {'link_count','form_count','input_count'}},
            'navigation':{'link_count':dom['link_count'],'form_count':dom['form_count']},
            'request_transport':request,'response_transport':response_view,'javascript_surface':js,
            'failure_feedback':{'failure_class':'no_errors_observed_in_baseline','failure_stage':'baseline'},
            'belief_and_replay':{'history_action':'none' if not actions else 'prior_action_recorded',
                'history_length':len(actions),'step_budget':task['config']['max_actions']-len(actions),
                'process_step':'baseline'}}
        def observed(value,provenance):return {'state':'observed','value':str(value),'provenance':provenance}
        def missing():return {'state':'not_observed','value':'not_observed','provenance':'no_measurement'}
        core={'method':observed(response.request.method.lower(),'browser_http_response_request'),
            'surface_context':observed('html_document','browser_content_type_and_dom'),
            'surface_family':observed('document_markup','browser_dom_structure'),
            'parameter_role':observed('dom_input','browser_dom_controls') if dom['input_count'] else missing(),
            'encoding_observed':missing(),'filter_class':missing(),'filter_state':missing(),
            'surface_syntax_observed':observed('parsed_ast','hash_matched_script_parser'),
            'surface_shape_observed':observed('form_document' if dom['form_count'] else 'document','browser_dom'),
            'response_shape_observed':observed(response_view['body_shape'],'browser_http_metadata'),
            'history_action':observed('none' if not actions else 'prior_action_recorded','persistent_action_ledger'),
            'belief_state':{'state':'unknown','value':'unknown','provenance':'no_calibrated_prior'},
            'step_budget':observed(task['config']['max_actions']-len(actions),'persistent_task_budget')}
        axis_measurement=None
        if observer_profile=='closed_frontend_source_v1':
            from .audit_source_absence import measured_axes
            if task['revision']>500:raise ValueError('ledger_capacity_exceeded')
            ledger=[r for r in store.event_list(task_id,limit=500) if r['sequence']<=task['revision']]
            measured,axis_measurement=measured_axes(script_bytes.decode('utf-8'),ledger,task['revision'])
            core.update(measured)
        encoded=encode_successor(observation,core)
        captured_at=time.time()
        body={'kind':'web_baseline_observation','task_id':task_id,'revision':task['revision'],
            'origin':target.origin,'session_id':target.session_id,'source_sha256':script_sha,
            'input_sha256':encoded['input_sha256'],'observation_sha256':digest(observation),
            'requests_blocked':len(blocked),'page_errors':len(errors),
            'issued_at':captured_at,'expires_at':captured_at+300}
        body['core_axes_sha256']=digest(core)
        if axis_measurement is not None:
            body['observer_profile']=observer_profile
            body['axis_measurement']=axis_measurement
        return {'input':encoded,'receipt':{'body':body,'signature':_signature(body)}}
    finally:context.close()

def _visible_capture_material(browser_capture,target,store,task_id,*,expected_status):
    """Bind one complete Electron BrowserView capture to its recorded main response."""
    import uuid
    from .browser_source_analysis import analyze_capture
    from .http_history_projection import validate_request_shape,validate_response_shape
    from .audit_local_fixture import LocalFixture
    if not isinstance(browser_capture,dict):raise ValueError('visible_capture_required')
    if type(target) is not LocalFixture or not target.verify_identity():
        raise ValueError('target_attestation_required')
    task=store.get(task_id)
    if task['status']!=expected_status or task['target_origin']!=target.origin:
        raise ValueError('baseline_task_scope')
    analysis=analyze_capture(browser_capture,target.origin)
    capture_id=analysis['capture_id']
    try:uuid.UUID(capture_id)
    except (ValueError,TypeError,AttributeError):raise ValueError('invalid_visible_capture_id') from None
    if (analysis['coverage']!='parsed_main_frame_scripts' or analysis['omitted_script_count']!=0 or
        browser_capture.get('document_structure') is None or browser_capture.get('navigation') is None or
        browser_capture.get('page_path')!='/'):
        raise ValueError('visible_capture_incomplete')
    scripts=browser_capture.get('scripts')
    if not isinstance(scripts,list):raise ValueError('visible_capture_script_missing')
    page_scripts=[row for row in scripts if isinstance(row,dict) and row.get('path')=='/app.js']
    if len(page_scripts)!=1:raise ValueError('visible_capture_script_ambiguous')
    script=page_scripts[0].get('source')
    if not isinstance(script,str) or hashlib.sha256(script.encode('utf-8')).hexdigest()!=target.script_sha256:
        raise ValueError('visible_capture_source_hash_mismatch')

    events=store.event_list(task_id,limit=500)
    if len(events)>=500:raise ValueError('visible_capture_event_window_exceeded')
    source_rows=[row['payload'] for row in events if row['type']=='browser_source_analysis' and
        isinstance(row.get('payload'),dict) and row['payload'].get('capture_id')==capture_id]
    if (len(source_rows)!=1 or source_rows[0].get('origin')!=target.origin or
        source_rows[0].get('page_path')!=browser_capture['page_path'] or
        source_rows[0].get('input_sha256')!=analysis['input_sha256'] or
        source_rows[0].get('coverage')!='parsed_main_frame_scripts'):
        raise ValueError('visible_capture_not_persisted_for_task')

    observations={}
    for row in events:
        if row['type']!='browser_observation_batch' or not isinstance(row.get('payload'),dict):continue
        for observation in row['payload'].get('observations',[]):
            if isinstance(observation,dict) and isinstance(observation.get('observation_id'),str):
                if observation['observation_id'] in observations:
                    raise ValueError('visible_capture_observation_id_ambiguous')
                observations[observation['observation_id']]=observation
    bindings=[binding for row in events if row['type']=='browser_response_page_binding_batch' and
        isinstance(row.get('payload'),dict) for binding in row['payload'].get('bindings',[])
        if isinstance(binding,dict) and binding.get('response_page_capture_id')==capture_id]
    if len(bindings)!=1:raise ValueError('visible_capture_response_binding_missing_or_ambiguous')
    response=observations.get(bindings[0].get('observation_id'))
    if (not isinstance(response,dict) or response.get('resource_type')!='mainFrame' or
        response.get('path')!=browser_capture['page_path'] or response.get('method')!='GET' or
        type(response.get('status')) is not int or response['status']!=200):
        raise ValueError('visible_capture_main_response_mismatch')
    try:
        response_shape=validate_response_shape(response.get('response_shape'))
        request_shape=validate_request_shape(response.get('request_shape')) if 'request_shape' in response else None
    except (TypeError,ValueError):
        raise ValueError('visible_capture_http_shape_invalid') from None
    if (response_shape['state']!='observed' or response_shape['content_type_class']!='html' or
        response_shape['redirect_count']!=0):
        raise ValueError('visible_capture_document_response_required')
    return {'task':task,'analysis':analysis,'capture_id':capture_id,'script':script,
        'response':response,'response_shape':response_shape,'request_shape':request_shape,
        'events':events}

def validate_visible_capture(browser_capture,target,store,task_id,*,expected_status='created'):
    """Fail-closed gate used before changing task state to preflight."""
    _visible_capture_material(browser_capture,target,store,task_id,expected_status=expected_status)
    return True

def collect_visible_baseline(browser_capture,target,store,task_id,*,observer_profile='closed_frontend_source_v1'):
    """Create a signed preflight baseline only from the bound visible task page."""
    if observer_profile not in {'legacy_v1','closed_frontend_source_v1'}:
        raise ValueError('unknown_observer_profile')
    material=_visible_capture_material(browser_capture,target,store,task_id,expected_status='preflight')
    task=material['task'];response=material['response']
    dom=browser_capture['dom'];document=browser_capture['document_structure'];navigation=browser_capture['navigation']
    request_shape=material['request_shape'];response_shape=material['response_shape'];script=material['script']
    action_rows=store.action_list(task_id)
    request={'method':response['method'],'placement':'query',
        'query_count':len(response.get('query_keys',[])),
        'body_shape':request_shape.get('body_shape','not_observed') if request_shape else 'not_observed',
        'parameters':[]}
    response_view={'status_class':str(response['status']//100)+'xx',
        'content_type_class':response_shape['content_type_class'],'body_shape':'document_markup',
        'connection_outcome':'received','redirect_hop_count':response_shape['redirect_count']}
    javascript=javascript_projection(script);javascript['script_count']=dom['script_element_count']
    observation={'document_structure':document,'navigation':navigation,
        'request_transport':request,'response_transport':response_view,
        'javascript_surface':javascript,
        'failure_feedback':{'failure_class':'not_observed','failure_stage':'baseline'},
        'belief_and_replay':{'history_action':'none' if not action_rows else 'prior_action_recorded',
            'history_length':len(action_rows),'step_budget':task['config']['max_actions']-len(action_rows),
            'process_step':'baseline'}}
    def observed(value,provenance):return {'state':'observed','value':str(value),'provenance':provenance}
    def missing():return {'state':'not_observed','value':'not_observed','provenance':'no_measurement'}
    input_count=sum(1 for item in document['elements'] if item.get('tag') in {'input','textarea','select'})
    has_named_input=any(isinstance(item,dict) and item.get('tag')=='input' and
        'name' in item.get('attribute_presence',[]) for item in document.get('elements',[]))
    fixture_profile=getattr(target,'fixture_profile',None)
    post_fixture=fixture_profile=='http_post_matched_suite_v1'
    dom_post_fixture=fixture_profile=='dom_post_matched_suite_v1'
    active_sql_post_fixture=fixture_profile=='active_probe_sql_post_v1'
    if active_sql_post_fixture:
        forms=browser_capture.get('navigation',{}).get('form_inventory')
        if (not isinstance(forms,list) or len(forms)!=1 or
                not isinstance(forms[0],dict) or
                forms[0].get('method_class')!='post' or
                forms[0].get('action_relation')!='same_origin' or
                forms[0].get('enctype_class')!='urlencoded' or
                type(forms[0].get('control_count')) is not int or forms[0]['control_count']<1 or
                type(forms[0].get('submit_count')) is not int or forms[0]['submit_count']!=1 or
                forms[0].get('submitter_override_counts')!={'formaction':0,'formmethod':0,'formenctype':0}):
            raise ValueError('visible_capture_sql_post_form_contract_missing')
    core={'method':observed('post' if active_sql_post_fixture else response['method'].lower(),
            'browser_dom_form_method' if active_sql_post_fixture else 'browser_http_response_request'),
        'surface_context':observed('html_document','browser_content_type_and_dom'),
        'surface_family':observed('document_markup','browser_dom_structure'),
        'parameter_role':observed('named_field' if post_fixture and has_named_input else 'dom_input',
            'browser_dom_named_form_control' if post_fixture and has_named_input else 'browser_dom_controls') if input_count else missing(),
        'encoding_observed':missing(),'filter_class':missing(),'filter_state':missing(),
        'surface_syntax_observed':observed('parsed_ast','hash_matched_visible_script_parser'),
        'surface_shape_observed':observed('form_document' if dom['form_count'] else 'document','browser_dom'),
        'response_shape_observed':observed('document_markup','browser_http_metadata'),
        'history_action':observed('none' if not action_rows else 'prior_action_recorded','persistent_action_ledger'),
        'belief_state':{'state':'unknown','value':'unknown','provenance':'no_calibrated_prior'},
        'step_budget':observed(task['config']['max_actions']-len(action_rows),'persistent_task_budget')}
    axis_measurement=None
    if observer_profile=='closed_frontend_source_v1':
        from .audit_source_absence import measured_axes
        if len(material['events'])>=500:raise ValueError('ledger_capacity_exceeded')
        measured,axis_measurement=measured_axes(script,material['events'],task['revision'])
        core.update(measured)
    encoded=encode_successor(observation,core)
    captured_at=time.time()
    body={'kind':'web_baseline_observation','task_id':task_id,'revision':task['revision'],
        'origin':target.origin,'session_id':target.session_id,'source_sha256':target.script_sha256,
        'input_sha256':encoded['input_sha256'],'observation_sha256':digest(observation),
        'core_axes_sha256':digest(core),'issued_at':captured_at,'expires_at':captured_at+300,
        'capture_surface':'electron_visible_browserview','visible_capture_id':material['capture_id'],
        'response_observation_id':response['observation_id'],
        'response_projection_sha256':digest(response_view),'observer_profile':observer_profile,
        'fixture_profile':target.attestation.get('fixture_profile')}
    if post_fixture or dom_post_fixture:
        from .audit_js_request_declarations import fetch_declarations
        declaration=fetch_declarations(script)
        path_sha=hashlib.sha256(b'/echo').hexdigest()
        if (declaration.get('fetch_count')!=1 or declaration.get('fetch_method')!='POST' or
                declaration.get('fetch_target_shape')!='path_like' or
                declaration.get('fetch_path_sha256')!=path_sha or
                declaration['fetch_declarations'][0].get('declaration_state')!='explicit_method_candidate'):
            raise ValueError('visible_capture_post_source_binding_missing')
        if dom_post_fixture:
            row=declaration['fetch_declarations'][0]
            if row.get('content_type_class')!='json' or row.get('body_encoding')!='json_utf8':
                raise ValueError('visible_capture_dom_post_encoding_unobserved')
            body['source_admission']={'schema':'bba-dom-post-source-admission-v1',
                'intended_transport':'dom_post_json','source_sha256':target.script_sha256,
                'path_sha256':path_sha,'declaration_count':1,'encoding_class':'json_utf8',
                'runtime_fetch_proved':False,'model_send_permission':False}
        else:
            body['source_admission']={'schema':'bba-source-post-admission-v1',
                'intended_transport':'http_post_json','source_sha256':target.script_sha256,
                'path_sha256':path_sha,'declaration_count':1,
                'runtime_fetch_proved':False,'model_send_permission':False}
    if axis_measurement is not None:body['axis_measurement']=axis_measurement
    return {'input':encoded,'receipt':{'body':body,'signature':_signature(body)}}

def verify_baseline(capture,script,task_id=None):
    if not isinstance(capture,dict) or not verify_signed(capture.get('receipt'),'web_baseline_observation'):return False
    try:return _verify_baseline_fields(capture,script,task_id)
    except (KeyError,TypeError,ValueError,OverflowError):return False

def _verify_baseline_fields(capture,script,task_id):
    body=capture['receipt']['body'];record=capture['input']
    now=time.time()
    if not (isinstance(body['issued_at'],(int,float)) and isinstance(body['expires_at'],(int,float))
        and now-300<=body['issued_at']<=now and now<body['expires_at']<=body['issued_at']+300):return False
    rebuilt=encode_successor(record['observations'],record['core_axes'])
    if 'core_axes_sha256' in body and body['core_axes_sha256']!=digest(record['core_axes']):return False
    if body.get('observer_profile')=='closed_frontend_source_v1':
        from .audit_source_absence import source_absence
        proof=body['axis_measurement'];recomputed=source_absence(script)
        if any(proof.get(k)!=v for k,v in recomputed.items()):return False
        if recomputed['status']=='measured_closed_source_absence':
            request_projection=recomputed.get('request_encoding_projection')
            expected={'encoding_observed':request_projection['body_encoding'] if request_projection else 'no_frontend_encoding_call',
                'filter_class':'none_in_closed_frontend_source',
                'filter_state':'no_frontend_filter_declared'}
            for axis,value in expected.items():
                if record['core_axes'][axis]['state']!='observed' or record['core_axes'][axis]['value']!=value:return False
        else:
            if any(record['core_axes'][axis]['state']=='observed' for axis in ['encoding_observed','filter_class','filter_state']):return False
    if body.get('fixture_profile')=='active_probe_sql_post_v1':
        forms=record.get('observations',{}).get('navigation',{}).get('form_inventory')
        method=record.get('core_axes',{}).get('method')
        if (not isinstance(forms,list) or len(forms)!=1 or not isinstance(forms[0],dict) or
                forms[0].get('method_class')!='post' or
                forms[0].get('action_relation')!='same_origin' or
                forms[0].get('enctype_class')!='urlencoded' or
                type(forms[0].get('control_count')) is not int or forms[0]['control_count']<1 or
                type(forms[0].get('submit_count')) is not int or forms[0]['submit_count']!=1 or
                forms[0].get('submitter_override_counts')!={'formaction':0,'formmethod':0,'formenctype':0} or
                method!={'state':'observed','value':'post','provenance':'browser_dom_form_method'}):
            return False
    if body.get('fixture_profile') in {'http_post_matched_suite_v1','dom_post_matched_suite_v1'}:
        from .audit_js_request_declarations import fetch_declarations
        source=fetch_declarations(script)
        path_sha=hashlib.sha256(b'/echo').hexdigest()
        admission=body.get('source_admission')
        source_hash=hashlib.sha256(script.encode()).hexdigest()
        if (source.get('fetch_count')!=1 or source.get('fetch_method')!='POST' or
                source.get('fetch_target_shape')!='path_like' or source.get('fetch_path_sha256')!=path_sha or
                not isinstance(admission,dict)):return False
        if body.get('fixture_profile')=='dom_post_matched_suite_v1':
            row=source.get('fetch_declarations',[{}])[0]
            expected={'schema':'bba-dom-post-source-admission-v1','intended_transport':'dom_post_json',
                'source_sha256':source_hash,'path_sha256':path_sha,'declaration_count':1,
                'encoding_class':'json_utf8','runtime_fetch_proved':False,'model_send_permission':False}
            if (row.get('content_type_class')!='json' or row.get('body_encoding')!='json_utf8' or
                    admission!=expected):return False
        else:
            expected={'schema':'bba-source-post-admission-v1','intended_transport':'http_post_json',
                'source_sha256':source_hash,'path_sha256':path_sha,'declaration_count':1,
                'runtime_fetch_proved':False,'model_send_permission':False}
            if admission!=expected:return False
    elif body.get('source_admission') is not None:
        return False
    if body.get('capture_surface')=='electron_visible_browserview':
        import uuid
        try:
            uuid.UUID(body['visible_capture_id']);uuid.UUID(body['response_observation_id'])
        except (KeyError,TypeError,ValueError,AttributeError):return False
        if body.get('response_projection_sha256')!=digest(record['observations'].get('response_transport')):
            return False
    return (body['input_sha256']==digest(record['context_tokens']) and
        rebuilt==record and
        body['observation_sha256']==digest(record['observations']) and
        body['source_sha256']==hashlib.sha256(script.encode()).hexdigest() and
        (task_id is None or body['task_id']==task_id))
