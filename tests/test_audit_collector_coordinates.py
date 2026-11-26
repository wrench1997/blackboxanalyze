from app.audit_collector_coordinates import (
    declared_collector_inventory, COUNT_KEYS, COUNT_VALUES, _runtime_adapter_fields,
    _validate_closed_source_contract,
)
from app.pg331_web_tokenizer import (
    TOKEN_ENUM_DOMAINS, _enum_token, _ontology, _token, declared_field_output_values,
    tokenize_web_observation,
)


def test_declared_counts_cover_every_bucket_not_sampled():
    tokens,contract=declared_collector_inventory();tokens=set(tokens)
    assert not contract['sample_programs_used'] and not contract['heldout_rows_used']
    for key in COUNT_KEYS:
        assert all(key+'='+v in tokens for v in COUNT_VALUES)
    assert all('chunk_digest=b'+f'{i:02x}' in tokens for i in range(256))


def test_production_browser_enum_outputs_are_reserved_and_audited():
    tokens, contract = declared_collector_inventory()
    tokens = set(tokens)
    declared = contract['source_emitted_enum_contract']
    assert contract['complete'] is True
    assert contract['errors'] == []
    assert set(declared) == {
        'navigation_event',
        'response_connection_outcome',
        'browser_http_history_field_observation_scope',
    }
    output_prefixes = {
        'navigation_event': ('navigation_field_navigation_event',),
        'response_connection_outcome': (
            'response_connection_outcome', 'response_transport_field_connection_outcome'),
        'browser_http_history_field_observation_scope': (
            'browser_http_history_field_observation_scope',),
    }
    for domain, values in declared.items():
        assert set(values) <= TOKEN_ENUM_DOMAINS[domain]
        for prefix in output_prefixes[domain]:
            assert all(f'{prefix}={value}' in tokens for value in values)


def test_source_emitted_enum_domain_mismatch_blocks_inventory_completeness(monkeypatch):
    monkeypatch.setitem(
        TOKEN_ENUM_DOMAINS,
        'response_connection_outcome',
        TOKEN_ENUM_DOMAINS['response_connection_outcome'] - {'received'},
    )
    _, contract = declared_collector_inventory()
    assert contract['complete'] is False
    assert 'source_emitted_enum_domain_mismatch:response_connection_outcome:received' in contract['errors']


def test_runtime_adapter_inventory_covers_encoder_state_and_value_contracts():
    ontology = _ontology()
    assert _runtime_adapter_fields() == {
        'method', 'surface_context', 'surface_family', 'parameter_role', 'encoding_observed',
        'filter_state', 'filter_class', 'surface_syntax_observed', 'surface_shape_observed',
        'response_shape_observed', 'history_action', 'belief_state', 'step_budget',
    }
    assert _validate_closed_source_contract(ontology) == []
    assert 'runtime_step_budget_state=observed' in set(declared_collector_inventory()[0])


def test_runtime_adapter_missing_step_state_blocks_emitter_completeness():
    ontology = _ontology()
    del ontology['adapter_token_inventory']['runtime_step_budget_state']
    errors = _validate_closed_source_contract(ontology)
    assert 'runtime_adapter_state_domain_incomplete:step_budget' in errors


def test_all_ontology_fields_have_explicit_unknown_and_missing():
    tokens,_=declared_collector_inventory();tokens=set(tokens)
    for axis,spec in _ontology()['axes'].items():
        for field in spec['fields']:
            assert axis+'_field_'+field+'=unknown' in tokens
            assert axis+'_field_'+field+'=not_observed' in tokens


def test_declaration_matrix_projects_every_js_count_and_sink_domain():
    inventory,_=declared_collector_inventory();inventory=set(inventory)
    for count in (None,0,1,2,3,5,6,1024):
        for sink in ('dom_markup_member','dom_text_member','mixed','not_observed'):
            tokens=tokenize_web_observation({'javascript_surface':{
                'event_handler_count':count,'sink_category':sink}})['context_tokens']
            assert set(tokens)<=inventory


def test_open_enum_is_not_silently_replaced_or_claimed_complete():
    inventory,contract=declared_collector_inventory()
    record=tokenize_web_observation({'javascript_surface':{'sink_category':'new_semantic_domain'}})
    assert 'js_sink_category=unknown' in record['context_tokens']
    assert 'js_sink_category=new_semantic_domain' not in record['context_tokens']
    assert 'js_sink_category=unknown' in inventory
    assert record['loss_report']['training_eligible'] is False
    assert any(loss['kind']=='unsupported_enum_category' for loss in record['loss_report']['losses'])
    assert contract['complete'] is True
    assert contract['open_enum_callsites']==0


def test_source_owned_grammar_covers_every_enum_and_declared_field_output():
    inventory,contract=declared_collector_inventory();inventory=set(inventory)
    assert contract['complete'] is True, contract['errors']
    for key,values in TOKEN_ENUM_DOMAINS.items():
        for value in values:
            assert _enum_token(key,value,[]) in inventory, (key,value)
    for axis,spec in _ontology()['axes'].items():
        for field in spec['fields']:
            prefix=f'{axis}_field_{field}'
            for value in declared_field_output_values(axis,field):
                assert _token(prefix,value) in inventory, (axis,field,value)
            for state in ('observed','absent','not_observed','unknown'):
                assert f'{prefix}={state}' in inventory


def test_source_owned_inventory_covers_full_representative_page_and_ast():
    from scripts.audit_pg331_model_capacity import _representative_observation
    from app.audit_ast_topology import project_topology,topology_tokens
    inventory,_=declared_collector_inventory();inventory=set(inventory)
    page=tokenize_web_observation(_representative_observation())
    assert set(page['context_tokens'])<=inventory
    ast=topology_tokens(project_topology('const x={read(){return function(){return 1;};}};'))
    assert set(ast)<=inventory


def test_source_owned_inventory_covers_browser_http_and_action_event_grammars():
    inventory,_=declared_collector_inventory();inventory=set(inventory)
    observation={
        'browser_http_history':{'events':[{
            'method':'POST','resource_type':'document','status_class':'2xx',
            'page_binding':'current_source_capture','response_page_binding':'current_source_capture',
            'form_submission_binding':'matched_unique','query_key_count':1,'omitted_query_key_count':0,
            'response_state':'observed','content_type_class':'html','declared_length_bucket':'256_1023',
            'redirect_count':1,'redirect_statuses':[302],'query_key_shapes':['alpha'],
            'request_shape':{'state':'observed','media_type_class':'urlencoded','body_shape':'urlencoded_pairs',
                'item_count_bucket':'1','body_length_bucket':'0_255','encoding_chain':'form_urlencoded',
                'parameter_projection_state':'observed'},
        }]},
        'browser_action_history':{'state':'observed','action_count':1,'included_count':1,
            'truncated':False,'window_truncated':False,'events':[{
                'event_type':'submit','target_tag':'form','semantic_role':'form','control_type':'not_applicable',
                'control_state':'not_applicable','form_method':'post','form_control_count':2,
                'form_required_count':1,'same_origin_form':'yes','input_kind':'not_applicable',
                'page_binding':'current_source_capture',
            }]},
    }
    tokens=tokenize_web_observation(observation)['context_tokens']
    assert set(tokens)<=inventory


def test_budget_range_bound_to_actual_task_declaration():
    from app.audit_collector_coordinates import task_budget_bounds
    assert task_budget_bounds()==(1,500)
    inventory,contract=declared_collector_inventory()
    assert contract['remaining_budget_range']==[0,500]
    for key in ('belief_step_budget','belief_and_replay_field_step_budget','runtime_step_budget_value'):
        assert all(key+'='+str(i) in inventory for i in range(501))
