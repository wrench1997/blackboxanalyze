import json
import uuid

import pytest

from app.audit_candidate_compatibility import compatibility
from app.browser_source_analysis import analyze_capture
from app.browser_source_successor import build_successor, build_successor_from_analysis
from app.http_history_projection import project_http_history


def capture():
    return {'capture_id': str(uuid.uuid4()), 'origin': 'http://127.0.0.1:19793',
        'page_path': '/', 'dom': {'element_count': 8, 'form_count': 1, 'control_count': 2,
            'link_count': 3, 'script_element_count': 1, 'inline_event_handler_count': 0},
        'scripts': [{'path': '/app.js', 'source': 'function show(x){ node.textContent=x; }'}],
        'omitted_script_count': 0,
        'script_dom_binding': {'schema':'bba-script-dom-binding-v1',
            'state':'matched_by_url_and_source_fingerprint','dom_script_element_count':1,
            'inspected_script_count':1,'executable_script_count':1,'inert_script_count':0,
            'inventory_truncated_count':0,'source_unavailable_count':0,'runtime_script_count':1,
            'matched_inline_count':0,'matched_external_count':1,'unmatched_dom_count':0,
            'unmatched_runtime_count':0}}


def test_browser_successor_preserves_measured_counts_and_marks_gaps_explicit():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    task = {'config': {'max_actions': 12}}
    result = build_successor(body, analysis, task, action_count=2)
    record = result['record']
    tokens = set(record['context_tokens'])

    assert record['schema'] == 'bba-whole-web-successor-input-v3'
    assert 'runtime_schema=web_observation_v2' in tokens
    assert 'runtime_schema=web_observation_v1' not in tokens
    assert record['core_missing_axes'] == ['belief_state', 'encoding_observed', 'filter_class',
        'filter_state', 'method', 'parameter_role', 'response_shape_observed']
    assert 'document_presence=observed' in tokens
    assert 'dom_element_count=many' in tokens
    assert 'doc_doctype=not_observed' in tokens
    assert 'navigation_presence=observed' in tokens
    assert 'nav_link_count=few' in tokens
    assert 'request_transport_presence=not_observed' in tokens
    assert 'response_transport_presence=not_observed' in tokens
    assert f"js_ast_node_count={'two' if analysis['scripts'][0]['ast_node_count'] == 2 else 'few' if analysis['scripts'][0]['ast_node_count'] <= 5 else 'many'}" in tokens
    assert record['observations']['javascript_surface']['captured_script_count'] == 1
    assert record['observations']['javascript_surface']['omitted_script_count'] == 0
    assert record['observations']['javascript_surface']['source_coverage_class'] == 'complete'
    assert record['observations']['javascript_surface']['cpg_coverage_class'] in {'complete', 'partial'}
    assert 'javascript_surface_field_source_coverage_class=complete' in tokens
    assert 'javascript_surface_field_omitted_script_count=zero' in tokens
    assert record['training_eligible'] is False and record['promotion_allowed'] is False
    assert record['pg331_loss_report']['training_eligible'] is False
    rendered = json.dumps(result)
    assert 'node.textContent' not in rendered and '/app.js' not in rendered
    assert result['source_attestation'] == 'client_observation_only'
    assert 'http_history_presence=not_observed' in tokens


def test_bound_browser_javascript_projection_reaches_model_input_without_raw_source():
    body = capture()
    source = "const q = location.search; node.innerHTML = q;"
    body['scripts'][0]['source'] = source
    analysis = analyze_capture(body, body['origin'])

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0)['record']
    javascript = record['observations']['javascript_surface']
    tokens = set(record['context_tokens'])

    assert javascript['sink_category'] == 'dom_markup_write'
    assert javascript['source_category'] == 'input'
    assert javascript['fetch_count'] == 0
    assert javascript['fetch_method'] == 'absent'
    assert javascript['dynamic_code_presence'] == 'absent'
    assert javascript['source_coverage_class'] == 'complete'
    assert 'js_sink_category=dom_markup_write' in tokens
    assert 'javascript_surface_field_sink_category=dom_markup_write' in tokens
    assert 'js_source_category=input' in tokens
    assert 'js_fetch_count=zero' in tokens
    serialized = json.dumps(record)
    assert body['capture_id'] not in serialized
    assert '/app.js' not in serialized
    assert source not in serialized


def test_bound_javascript_inventory_projects_methods_shapes_and_storage_without_literals():
    body = capture()
    source = (
        "const q=location.search; const value=document.querySelector('#q').value; "
        "window.localStorage.getItem('private-key'); fetch('/api/read?private=marker',{method:'POST'}); "
        "const xhr=new XMLHttpRequest(); xhr.open('PUT','/api/write?private=marker'); "
        "node.innerHTML=q;"
    )
    body['scripts'][0]['source'] = source
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0)['record']
    javascript = record['observations']['javascript_surface']
    tokens = set(record['context_tokens'])

    assert javascript['source_category'] == 'dom_or_location_input'
    assert javascript['fetch_count'] == 1
    assert javascript['fetch_method'] == 'post'
    assert javascript['fetch_target_shape'] == 'path_like'
    assert javascript['xhr_count'] == 1
    assert javascript['xhr_method'] == 'put'
    assert javascript['xhr_target_shape'] == 'path_like'
    assert javascript['storage_api_presence'] == 'present'
    assert 'js_fetch_method=post' in tokens
    assert 'js_xhr_method=put' in tokens
    serialized = json.dumps(record)
    for private in ('private-key', 'private=marker', '/api/read', '/api/write'):
        assert private not in serialized
    assert source not in serialized


def test_partial_script_coverage_does_not_turn_unseen_api_patterns_into_absence():
    body = capture()
    body['dom']['inline_event_handler_count'] = 1
    body['scripts'][0]['source'] = 'const q=location.search;'
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0)['record']
    javascript = record['observations']['javascript_surface']

    assert javascript['source_category'] == 'input'
    assert javascript['source_coverage_class'] == 'partial'
    assert javascript['fetch_count'] is None
    assert javascript['fetch_method'] == 'unknown'
    assert javascript['dynamic_code_presence'] == 'unknown'
    assert javascript['storage_api_presence'] == 'unknown'


def test_browser_action_history_reaches_input_without_changing_probe_budget_or_leaking_values():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    history = {
        'state': 'observed', 'action_count': 2, 'included_count': 2,
        'truncated': False, 'window_truncated': False,
        'events': [
            {'event_type': 'click', 'target_tag': 'input', 'semantic_role': 'textbox',
             'control_type': 'text', 'control_state': 'empty', 'form_method': 'post',
             'form_control_count': 1, 'form_required_count': 1, 'same_origin_form': 'yes',
             'input_kind': 'not_applicable', 'page_binding': 'current_source_capture'},
            {'event_type': 'input', 'target_tag': 'input', 'semantic_role': 'textbox',
             'control_type': 'text', 'control_state': 'nonempty', 'form_method': 'post',
             'form_control_count': 1, 'form_required_count': 1, 'same_origin_form': 'yes',
             'input_kind': 'insert', 'page_binding': 'current_source_capture'},
        ],
    }
    result = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, browser_actions=history)
    record = result['record']
    tokens = set(record['context_tokens'])

    assert result['input_contract'] == 'bba-desktop-browser-source-successor-v7'
    assert 'browser_action_history_presence=observed' in tokens
    assert 'browser_action_history_field_state=observed' in tokens
    assert 'browser_action_history_field_event_type=click' in tokens
    assert 'browser_action_history_field_event_type=input' in tokens
    assert 'browser_action_history_field_input_kind=insert' in tokens
    assert 'browser_action_history_field_page_binding=current_source_capture' in tokens
    assert record['observations']['belief_and_replay']['history_length'] == 0
    assert record['observations']['belief_and_replay']['step_budget'] == 12
    assert record['core_axes']['history_action']['value'] == 'none'
    serialized = json.dumps(record)
    assert 'action_id' not in serialized and 'private-form-value' not in serialized


def test_no_static_surface_match_is_not_reported_as_no_sink():
    body = capture()
    body['scripts'][0]['source'] = 'const value = window.location.href;'
    analysis = analyze_capture(body, body['origin'])

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0)['record']
    javascript = record['observations']['javascript_surface']

    assert javascript['source_coverage_class'] == 'complete'
    assert javascript['sink_category'] == 'unknown'
    assert 'js_sink_category=unknown' in record['context_tokens']


def test_inline_handler_prevents_false_empty_javascript_observation():
    body = capture()
    body['dom']['script_element_count'] = 0
    body['dom']['inline_event_handler_count'] = 1
    body['scripts'] = []
    body.pop('script_dom_binding')
    analysis = analyze_capture(body, body['origin'])

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0)['record']
    javascript = record['observations']['javascript_surface']

    assert javascript['source_coverage_class'] == 'partial'
    assert javascript['event_handler_count'] == 1
    assert javascript['syntax_shape'] == 'not_observed'
    assert record['core_axes']['surface_syntax_observed']['state'] == 'not_observed'
    assert record['core_axes']['surface_syntax_observed']['value'] == 'not_observed'
    assert 'javascript_surface_field_source_coverage_class=partial' in record['context_tokens']
    assert 'js_syntax_shape=not_observed' in record['context_tokens']


def test_javascript_uri_prevents_false_empty_javascript_observation():
    body = capture()
    body['dom']['script_element_count'] = 0
    body['scripts'] = []
    body.pop('script_dom_binding')
    body['navigation'] = {
        'link_count': 1,
        'path_segment_count': 0,
        'path_segment_shape': [],
        'query_key_count': 0,
        'query_key_shape': [],
        'form_action_shape': 'empty',
        'navigation_event': 'page_load',
        'links': [{
            'method': 'GET',
            'scheme_class': 'javascript',
            'target_shape': 'empty',
            'same_origin': True,
            'query_present': False,
            'fragment_present': False,
            'path_segment_count': 0,
            'path_segment_shape': [],
            'query_key_count': 0,
            'query_key_shape': [],
        }],
    }
    analysis = analyze_capture(body, body['origin'])

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0)['record']
    javascript = record['observations']['javascript_surface']

    assert javascript['source_coverage_class'] == 'partial'
    assert javascript['sink_category'] == 'unknown'
    assert javascript['syntax_shape'] == 'not_observed'
    assert record['core_axes']['surface_syntax_observed']['state'] == 'not_observed'


def test_candidate_compatibility_blocks_missing_vocabulary_without_replacement():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0)['record']
    vocabulary = {token: index for index, token in enumerate(dict.fromkeys(record['context_tokens']))}
    unknown = 'runtime_extension=unseen'
    vocabulary[unknown] = len(vocabulary)
    record['context_tokens'].append(unknown)
    # A noncanonical input is rejected before any mapping/truncation can hide it.
    import pytest
    with pytest.raises(ValueError, match='not_canonical'):
        compatibility(record, vocabulary, 1024)


def test_new_http_axis_is_oov_against_legacy_model_vocab_and_stays_blocked():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    history = project_http_history([{
        'type': 'browser_observation_batch',
        'payload': {'observations': [{
            'method': 'GET', 'path': '/api/orders', 'query_keys': ['q'],
            'resource_type': 'xhr', 'status': 200,
            'response_shape': {
                'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                'content_type_class': 'json', 'declared_length_bucket': '256-1023',
                'redirect_count': 0, 'redirect_statuses': [],
            },
        }]},
    }])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)['record']
    legacy_tokens = list(dict.fromkeys(token for token in record['context_tokens']
        if not token.startswith('browser_http_history_') and not token.startswith('http_event_')))
    legacy_vocabulary = {token: index for index, token in enumerate(legacy_tokens)}
    gate = compatibility(record, legacy_vocabulary, 4096)
    assert gate['forward_allowed'] is False
    assert 'out_of_vocabulary' in gate['blocked_reasons']
    assert gate['unknown_token_count'] > 0
    assert gate['vocabulary_fitted'] is False
    assert gate['truncated'] is False and gate['unknown_replacement'] is False


def test_partial_script_bundle_does_not_claim_complete_syntax_observation():
    body = capture()
    body['omitted_script_count'] = 1
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0)['record']
    assert record['core_axes']['surface_syntax_observed']['state'] == 'not_observed'
    assert record['observations']['javascript_surface']['syntax_shape'] == 'partial_parsed_ast'
    assert record['observations']['javascript_surface']['ast_node_count'] == analysis['scripts'][0]['ast_node_count']
    assert record['observations']['javascript_surface']['captured_script_count'] == 1
    assert record['observations']['javascript_surface']['omitted_script_count'] == 1
    assert record['observations']['javascript_surface']['source_coverage_class'] == 'partial'
    assert 'javascript_surface_field_source_coverage_class=partial' in record['context_tokens']
    assert 'javascript_surface_field_omitted_script_count=one' in record['context_tokens']
    assert 'js_syntax_shape=partial_parsed_ast' in record['context_tokens']


def test_model_input_coverage_requires_dom_to_runtime_source_binding():
    body=capture()
    body['script_dom_binding'].update(state='partial',runtime_script_count=2,
        unmatched_runtime_count=1,unmatched_runtime_reason_counts={
            'source_url_marker_excluded':0,'script_url_missing':0,
            'script_url_out_of_scope_or_unsupported':1,'source_count_limit':0,
            'source_capacity_limit':0,'source_fetch_failed':0,'captured_without_unique_dom_match':0})
    body['script_dom_binding']['script_url_missing_metadata_counts']={
        'script_language':{'javascript':0,'other':0,'unknown':0},
        'module_class':{'module':0,'non_module':0,'unknown':0},
        'live_edit':{'yes':0,'no':0,'unknown':0},
        'embedder_name':{'present':0,'absent':0,'unknown':0},
        'source_map':{'present':0,'absent':0,'unknown':0},
        'parse_trigger_stack':{'present':0,'absent':0,'unknown':0},
        'script_length':{'zero':0,'short':0,'medium':0,'long':0,'unknown':0},
        'trigger_parent_context':{'same_frame_default':0,'same_frame_non_default':0,'other_frame':0,
            'frame_unknown':0,'not_in_capture':0,'no_stack':0,'unknown':0},
        'trigger_parent_url_state':{'in_scope':0,'url_missing':0,'out_of_scope_or_unsupported':0,
            'not_applicable':0,'unknown':0}}
    analysis=analyze_capture(body,body['origin'])
    record=build_successor(body,analysis,{'config':{'max_actions':12}},action_count=0)['record']
    assert len(body['scripts'])==body['dom']['script_element_count']==1
    assert record['observations']['javascript_surface']['source_coverage_class']=='partial'
    assert 'javascript_surface_field_source_coverage_class=partial' in record['context_tokens']

    legacy=capture();legacy.pop('script_dom_binding')
    legacy_analysis=analyze_capture(legacy,legacy['origin'])
    legacy_record=build_successor(legacy,legacy_analysis,{'config':{'max_actions':12}},action_count=0)['record']
    assert legacy_record['observations']['javascript_surface']['source_coverage_class']=='partial'

    mismatched={**analysis,'script_dom_binding':{
        **analysis['script_dom_binding'],'matched_external_count':0}}
    with pytest.raises(ValueError,match='script_binding_mismatch'):
        build_successor(body,mismatched,{'config':{'max_actions':12}},action_count=0)


def test_failed_script_does_not_erase_successful_script_facts_or_become_zero_ast():
    body = capture()
    body.pop('script_dom_binding')
    body['dom']['script_element_count'] = 2
    body['scripts'].append({'path': '/invalid.js', 'source': 'function {'})
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0)['record']
    assert record['core_axes']['surface_syntax_observed']['state'] == 'not_observed'
    assert record['observations']['javascript_surface']['syntax_shape'] == 'partial_parsed_ast'
    assert record['observations']['javascript_surface']['ast_node_count'] == analysis['scripts'][0]['ast_node_count']
    assert record['observations']['javascript_surface']['parse_failure_count'] == 1

    body['scripts'] = body['scripts'][1:]
    body['dom']['script_element_count'] = 1
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0)['record']
    assert record['observations']['javascript_surface']['syntax_shape'] == 'not_observed'
    assert record['observations']['javascript_surface']['ast_node_count'] == 'not_observed'


def test_unavailable_cpg_is_explicit_without_exporting_diagnostic_reason():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    analysis['scripts'][0]['cpg'] = {
        'status': 'unavailable', 'reason': 'node_text_capacity_exceeded',
        'model_binding': 'not_registered'}
    record = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0)['record']
    surface = record['observations']['javascript_surface']
    assert surface['cpg_unavailable_count'] == 1
    assert surface['cpg_coverage_class'] == 'unavailable'
    assert 'javascript_surface_field_cpg_coverage_class=unavailable' in record['context_tokens']
    rendered = json.dumps(record)
    assert 'node_text_capacity_exceeded' not in rendered
    assert '/app.js' not in rendered


def test_no_script_elements_are_observed_as_empty_not_missing():
    body = capture()
    body['dom']['script_element_count'] = 0
    body['scripts'] = []
    body['script_dom_binding'] = {'schema':'bba-script-dom-binding-v1',
        'state':'matched_by_url_and_source_fingerprint','dom_script_element_count':0,
        'inspected_script_count':0,'executable_script_count':0,'inert_script_count':0,
        'inventory_truncated_count':0,'source_unavailable_count':0,'runtime_script_count':0,
        'matched_inline_count':0,'matched_external_count':0,'unmatched_dom_count':0,
        'unmatched_runtime_count':0}
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0)['record']
    assert record['core_axes']['surface_syntax_observed'] == {
        'state': 'observed', 'value': 'empty', 'provenance': 'observed_no_script_elements'}
    assert record['observations']['javascript_surface']['syntax_shape'] == 'empty'
    assert record['observations']['javascript_surface']['ast_node_count'] == 0
    assert record['observations']['javascript_surface']['source_coverage_class'] == 'no_script_elements'
    assert record['observations']['javascript_surface']['cpg_coverage_class'] == 'not_applicable'


def test_successor_uses_complete_redacted_dom_and_navigation_projection():
    body = capture()
    element = {'tag': 'div', 'depth': 2, 'sibling_count': 4, 'role': 'not_observed',
        'aria_role': 'not_observed', 'id_shape': 'word_mixed', 'class_shape': 'alpha',
        'text_shape': 'mixed', 'text_length': 12, 'attribute_presence': ['class', 'id']}
    body['document_structure'] = {
        'doctype': 'html', 'html_lang': 'present', 'title_shape': 'word_mixed',
        'head_count': 1, 'meta_count': 3, 'style_count': 1, 'script_count': 1,
        'section_count': 1, 'section_order': ['main'], 'repeated_element_count': 4,
        'elements': [dict(element) for _ in range(body['dom']['element_count'])]
    }
    link = {'method': 'GET', 'target_shape': 'path_like', 'same_origin': True,
        'query_present': True, 'fragment_present': False, 'path_segment_count': 2,
        'path_segment_shape': ['alpha', 'word_mixed'], 'query_key_count': 1,
        'query_key_shape': ['alpha']}
    body['navigation'] = {'link_count': body['dom']['link_count'], 'path_segment_count': 1,
        'path_segment_shape': ['alpha'], 'query_key_count': 0, 'query_key_shape': [],
        'form_action_shape': 'path_like', 'navigation_event': 'page_load',
        'links': [dict(link) for _ in range(body['dom']['link_count'])]}

    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0)['record']
    tokens = set(record['context_tokens'])
    assert 'dom_tag=div' in tokens
    assert 'aria_role=not_observed' in tokens
    assert 'body_section_tag=main' in tokens
    assert 'link_query_present=present' in tokens
    assert 'link_path_segment_shape=alpha' in tokens
    assert 'page_path_segment_shape=alpha' in tokens
    assert not any(row.get('axis') in {'document_structure', 'navigation'} for row in record['pg331_loss_report']['losses'])
    assert '/admin' not in json.dumps(record)


def test_successor_carries_same_task_http_shapes_without_linking_them_to_source():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    history = project_http_history([{
        'type': 'browser_observation_batch',
        'payload': {'observations': [{
            'method': 'GET', 'path': '/api/orders/12345678901234567890',
            'query_keys': ['email', 'page', 'access_token'], 'resource_type': 'xhr',
            'status': 200,
            'response_shape': {
                'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                'content_type_class': 'json', 'declared_length_bucket': '1024-4095',
                'redirect_count': 2, 'redirect_statuses': [302, 307],
            },
        }]},
    }])
    result = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)
    record = result['record']
    tokens = record['context_tokens']
    http = record['observations']['browser_http_history']

    assert result['input_contract'] == 'bba-desktop-browser-source-successor-v7'
    assert http['observation_scope'] == 'same_task_unbound'
    assert http['events'][0]['method'] == 'GET'
    assert http['events'][0]['resource_type'] == 'xhr'
    assert http['events'][0]['status_class'] == '2xx'
    assert http['events'][0]['query_key_shapes'] == ['alpha', 'alpha']
    assert http['events'][0]['omitted_query_key_count'] == 1
    assert http['events'][0]['content_type_class'] == 'json'
    assert http['events'][0]['declared_length_bucket'] == '1024_4095'
    assert http['events'][0]['redirect_statuses'] == [302, 307]
    assert 'browser_http_history_field_observation_scope=same_task_unbound' in tokens
    assert 'browser_http_history_field_page_binding=same_task_unbound' in tokens
    assert 'browser_http_history_field_method=get' in tokens
    assert 'browser_http_history_field_resource_type=xhr' in tokens
    assert 'browser_http_history_field_status_class=2xx' in tokens
    assert 'browser_http_history_field_declared_length_bucket=1024_4095' in tokens
    assert 'browser_http_history_field_redirect_status_code=302' in tokens
    assert 'browser_http_history_field_redirect_status_code=307' in tokens
    assert 'browser_http_history_field_window_truncated=unknown' in tokens
    assert http['window_truncated'] is None
    # The browser source contract deliberately preserves the missing direct
    # source-response relation even though task history is now available.
    assert record['core_axes']['response_shape_observed']['state'] == 'not_observed'
    rendered = json.dumps(record)
    for private in ('/api/orders', '12345678901234567890', 'email', 'access_token',
                    'application/json', '1024-4095', '"page"'):
        assert private not in rendered


def test_successor_exposes_exact_page_capture_binding_without_calling_it_script_flow():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    other_capture_id = str(uuid.uuid4())
    history = project_http_history([{
        'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']},
    }, {
        'type': 'browser_source_analysis', 'payload': {'capture_id': other_capture_id},
    }, {
        'type': 'browser_observation_batch',
        'payload': {'observations': [
            {'method': 'GET', 'path': '/api/current', 'query_keys': [],
                'resource_type': 'fetch', 'status': 200, 'page_capture_id': body['capture_id']},
            {'method': 'GET', 'path': '/api/other', 'query_keys': [],
                'resource_type': 'xhr', 'status': 200, 'page_capture_id': other_capture_id},
            {'method': 'GET', 'path': '/api/unbound', 'query_keys': [],
                'resource_type': 'xhr', 'status': 200},
        ]},
    }])
    result = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)
    record = result['record']
    http = record['observations']['browser_http_history']
    assert http['observation_scope'] == 'same_task_with_page_bindings'
    assert [event['page_binding'] for event in http['events']] == [
        'current_source_capture', 'other_source_capture', 'same_task_unbound']
    tokens = set(record['context_tokens'])
    assert 'browser_http_history_field_page_binding=current_source_capture' in tokens
    assert 'browser_http_history_field_page_binding=other_source_capture' in tokens
    assert 'browser_http_history_field_page_binding=same_task_unbound' in tokens
    serialized = json.dumps(record)
    assert body['capture_id'] not in serialized and other_capture_id not in serialized
    assert 'SCRIPT_INITIATED' not in serialized and 'script_to_request_flow' not in serialized
    assert record['core_axes']['response_shape_observed']['state'] == 'not_observed'


def test_response_page_binding_connects_post_document_response_to_current_successor():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    analysis['navigation'] = {
        'link_count': 0, 'path_segment_count': 0, 'query_key_count': 0,
        'form_action_shape': 'empty', 'navigation_event': 'form_submit_result',
        'links': [], 'path_segment_shape': [], 'query_key_shape': [],
    }
    request_page_capture_id = str(uuid.uuid4())
    history = project_http_history([
        {'type': 'browser_source_analysis', 'payload': {'capture_id': request_page_capture_id}},
        {'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']}},
        {'type': 'browser_observation_batch', 'payload': {'observations': [{
            'method': 'POST', 'path': '/profile', 'query_keys': ['searchTerm', 'access_token'],
            'resource_type': 'document', 'status': 200,
            'page_capture_id': request_page_capture_id,
            'response_page_capture_id': body['capture_id'],
            'response_shape': {
                'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                'content_type_class': 'html', 'declared_length_bucket': '1024-4095',
                'redirect_count': 0, 'redirect_statuses': [],
            },
        }]}},
    ])

    result = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)
    record = result['record']
    event = record['observations']['browser_http_history']['events'][0]

    assert result['input_contract'] == 'bba-desktop-browser-source-successor-v7'
    assert event['method'] == 'POST'
    assert event['resource_type'] == 'document'
    assert event['page_binding'] == 'other_source_capture'
    assert event['response_page_binding'] == 'current_source_capture'
    assert record['core_axes']['method'] == {
        'state': 'observed', 'value': 'post',
        'provenance': 'same_task_response_page_bound_document_request',
    }
    assert record['core_axes']['response_shape_observed'] == {
        'state': 'observed', 'value': 'document_markup',
        'provenance': 'same_task_response_page_bound_http_body_shape',
    }
    assert 'browser_http_history_field_response_page_binding=current_source_capture' in record['context_tokens']
    request = record['observations']['request_transport']
    response = record['observations']['response_transport']
    assert request['method'] == 'POST'
    assert request['placement'] == 'unknown'
    assert request['query_count'] == 2
    assert request['form_count'] is None and request['content_length'] is None
    assert request['csrf_presence_class'] == 'unknown'
    assert response['status_class'] == '2xx'
    assert response['content_type_class'] == 'html'
    assert response['body_shape'] == 'document_markup'
    assert response['body_length'] is None
    assert response['redirect_hop_count'] == 0
    assert response['connection_outcome'] == 'received'
    assert record['observations']['failure_feedback'] is None
    assert 'failure_feedback_presence=not_observed' in record['context_tokens']
    assert 'navigation_field_navigation_event=form_submit_result' in record['context_tokens']
    assert 'response_connection_outcome=received' in record['context_tokens']
    assert 'response_transport_field_connection_outcome=received' in record['context_tokens']
    assert 'browser_http_history_field_observation_scope=same_task_with_page_bindings' in record['context_tokens']
    unsupported_runtime_fields = {
        'navigation_event', 'response_connection_outcome', 'connection_outcome',
        'browser_http_history_field_observation_scope',
    }
    assert not any(loss.get('kind') == 'unsupported_enum_category' and
        loss.get('field') in unsupported_runtime_fields
        for loss in record['pg331_loss_report']['losses'])
    assert {'axis': 'failure_feedback', 'kind': 'not_observed'} in record['pg331_loss_report']['losses']
    assert 'request_query_count=two' in record['context_tokens']
    assert 'request_placement=unknown' in record['context_tokens']
    assert 'response_content_type_class=html' in record['context_tokens']
    serialized = json.dumps(record)
    assert request_page_capture_id not in serialized and body['capture_id'] not in serialized


def test_form_submit_relation_reaches_model_context_without_internal_ids():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    request_capture_id = str(uuid.uuid4())
    observation_id = str(uuid.uuid4())
    action_id = str(uuid.uuid4())
    history = project_http_history([
        {'type': 'browser_source_analysis', 'payload': {'capture_id': request_capture_id}},
        {'type': 'browser_action_batch', 'payload': {'records': [{
            'action_id': action_id, 'event_type': 'submit', 'form_method': 'post',
            'same_origin_form': 'yes', 'page_capture_id': request_capture_id,
        }]}},
        {'type': 'browser_observation_batch', 'payload': {'observations': [{
            'observation_id': observation_id, 'method': 'POST', 'path': '/submit',
            'query_keys': [], 'resource_type': 'mainFrame', 'status': 200,
            'page_capture_id': request_capture_id,
        }]}},
        {'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']}},
        {'type': 'browser_response_page_binding_batch', 'payload': {'bindings': [{
            'observation_id': observation_id, 'response_page_capture_id': body['capture_id'],
            'form_submission_state': 'matched_unique', 'form_submission_action_id': action_id,
            'request_page_capture_id': request_capture_id,
        }]}},
    ])

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)['record']
    event = record['observations']['browser_http_history']['events'][0]
    assert event['form_submission_binding'] == 'matched_unique'
    assert 'browser_http_history_field_form_submission_binding=matched_unique' in record['context_tokens']
    serialized = json.dumps(record)
    for internal_id in (request_capture_id, body['capture_id'], observation_id, action_id):
        assert internal_id not in serialized
    for private in ('/profile', 'searchTerm', 'access_token'):
        assert private not in serialized
    assert 'request_transport_presence=observed' in record['context_tokens']
    assert 'response_transport_presence=observed' in record['context_tokens']


def test_current_post_request_shape_carries_observed_parameter_and_encoding_roles():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    request_shape = {
        'schema': 'bba-http-request-shape-v2', 'state': 'observed',
        'media_type_class': 'urlencoded', 'body_shape': 'urlencoded_pairs',
        'item_count_bucket': '2-3', 'body_length_bucket': '0-255',
        'encoding_chain': 'form_urlencoded', 'charset_class': 'unknown',
        'parameter_projection_state': 'observed', 'parameters_truncated': False,
        'parameters': [
            {'placement': 'body', 'role': 'contact_hint', 'name_shape': 'alpha',
                'value_type': 'mixed', 'presence': 'present', 'order': 1},
            {'placement': 'body', 'role': 'record_identifier_hint', 'name_shape': 'word_mixed',
                'value_type': 'numeric', 'presence': 'present', 'order': 2},
        ],
    }
    history = project_http_history([
        {'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']}},
        {'type': 'browser_observation_batch', 'payload': {'observations': [{
            'method': 'POST', 'path': '/profile', 'query_keys': ['mode'],
            'resource_type': 'document', 'status': 200,
            'page_capture_id': body['capture_id'],
            'response_page_capture_id': body['capture_id'],
            'request_shape': request_shape,
            'response_shape': {
                'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                'content_type_class': 'html', 'declared_length_bucket': '256-1023',
                'redirect_count': 0, 'redirect_statuses': [],
            },
        }]}}],
    )

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)['record']
    request = record['observations']['request_transport']
    tokens = set(record['context_tokens'])
    assert request['method'] == 'POST'
    assert request['placement'] == 'mixed'
    assert request['content_type_class'] == 'urlencoded'
    assert request['body_shape'] == 'urlencoded_pairs'
    assert request['form_count'] is None and request['content_length'] is None
    assert request['encoding_chain'] == 'form_urlencoded'
    assert request['parameter_projection_state'] == 'observed'
    assert [item['role'] for item in request['parameters']] == ['contact_hint', 'record_identifier_hint']
    assert record['core_axes']['parameter_role']['state'] == 'observed'
    assert record['core_axes']['parameter_role']['value'] == 'mixed'
    assert record['core_axes']['encoding_observed']['value'] == 'form_urlencoded'
    assert 'http_event_request_shape_state=observed' in tokens
    assert 'http_event_request_media_type_class=urlencoded' in tokens
    assert 'http_event_request_body_shape=urlencoded_pairs' in tokens
    assert 'param_role=contact_hint' in tokens
    assert 'param_placement=body' in tokens
    assert 'http_event_request_item_count_bucket=2_3' in tokens
    assert 'http_event_request_body_length_bucket=0_255' in tokens
    assert 'http_event_transport_error_class=not_observed' in tokens
    assert record['observations']['failure_feedback'] is None
    serialized = json.dumps(record)
    for private in ('/profile', 'private-value', 'raw_body'):
        assert private not in serialized
    assert '"mode"' not in serialized


def test_generic_transport_error_class_is_visible_without_becoming_probe_failure_feedback():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    history = project_http_history([
        {'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']}},
        {'type': 'browser_observation_batch', 'payload': {'observations': [{
            'method': 'POST', 'path': '/unavailable', 'query_keys': [],
            'resource_type': 'fetch', 'status': 'net::ERR_NAME_NOT_RESOLVED',
            'transport_error_class': 'name_resolution',
            'page_capture_id': body['capture_id'],
        }]}}],
    )

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)['record']
    tokens = set(record['context_tokens'])
    assert 'browser_http_history_field_status_class=transport' in tokens
    assert 'browser_http_history_field_transport_error_class=name_resolution' in tokens
    assert 'http_event_transport_error_class=name_resolution' in tokens
    assert record['observations']['failure_feedback'] is None
    assert 'failure_feedback_presence=not_observed' in tokens


def test_http_history_aggregate_preserves_a_transport_error_among_normal_events():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    history = project_http_history([
        {'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']}},
        {'type': 'browser_observation_batch', 'payload': {'observations': [
            {
                'method': 'GET', 'path': '/ok', 'query_keys': [],
                'resource_type': 'document', 'status': 200,
                'response_page_capture_id': body['capture_id'],
            },
            {
                'method': 'POST', 'path': '/unavailable', 'query_keys': [],
                'resource_type': 'fetch', 'status': 'net::ERR_CONNECTION_RESET',
                'transport_error_class': 'connection',
                'page_capture_id': body['capture_id'],
            },
        ]}}],
    )

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)['record']
    tokens = set(record['context_tokens'])
    assert 'browser_http_history_field_transport_error_class=mixed' in tokens
    assert 'http_event_transport_error_class=connection' in tokens
    assert record['observations']['failure_feedback'] is None


def test_application_5xx_is_a_received_response_not_a_transport_failure():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    history = project_http_history([
        {'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']}},
        {'type': 'browser_observation_batch', 'payload': {'observations': [{
            'method': 'GET', 'path': '/search', 'query_keys': ['q'],
            'resource_type': 'document', 'status': 503,
            'response_page_capture_id': body['capture_id'],
            'response_shape': {
                'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                'content_type_class': 'text', 'declared_length_bucket': '256-1023',
                'redirect_count': 0, 'redirect_statuses': [],
            },
        }]}}],
    )

    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, http_history=history)['record']
    response = record['observations']['response_transport']
    assert response['status_class'] == '5xx'
    assert response['connection_outcome'] == 'received'
    assert record['observations']['failure_feedback'] is None
    assert 'failure_feedback_presence=not_observed' in record['context_tokens']


def test_get_query_placement_requires_observed_query_keys():
    for query_keys, expected_count, expected_placement in (
            ([], 0, 'unknown'), (['q', 'access_token'], 2, 'query')):
        body = capture()
        analysis = analyze_capture(body, body['origin'])
        history = project_http_history([
            {'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']}},
            {'type': 'browser_observation_batch', 'payload': {'observations': [{
                'method': 'GET', 'path': '/search', 'query_keys': query_keys,
                'resource_type': 'document', 'status': 200,
                'response_page_capture_id': body['capture_id'],
                'response_shape': {
                    'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                    'content_type_class': 'html', 'declared_length_bucket': '256-1023',
                    'redirect_count': 0, 'redirect_statuses': [],
                },
            }]}}],
        )

        record = build_successor(body, analysis, {'config': {'max_actions': 12}},
            action_count=0, http_history=history)['record']
        request = record['observations']['request_transport']
        assert request['method'] == 'GET'
        assert request['query_count'] == expected_count
        assert request['placement'] == expected_placement
        assert 'access_token' not in json.dumps(record)


def test_persisted_successor_preserves_partial_parameter_projection_as_missing_role():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    history = project_http_history([
        {'type': 'browser_source_analysis', 'payload': {'capture_id': body['capture_id']}},
        {'type': 'browser_observation_batch', 'payload': {'observations': [{
            'method': 'POST', 'path': '/private-submit', 'query_keys': [],
            'resource_type': 'document', 'status': 200,
            'response_page_capture_id': body['capture_id'],
            'request_shape': {
                'schema': 'bba-http-request-shape-v2', 'state': 'observed',
                'media_type_class': 'urlencoded', 'body_shape': 'urlencoded_pairs',
                'item_count_bucket': '2-3', 'body_length_bucket': '0-255',
                'encoding_chain': 'form_urlencoded', 'parameter_projection_state': 'partial',
                'charset_class': 'unknown', 'parameters_truncated': True, 'parameters': [],
            },
            'response_shape': {
                'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                'content_type_class': 'html', 'declared_length_bucket': '256-1023',
                'redirect_count': 0, 'redirect_statuses': [],
            },
        }]}}],
    )
    task = {'target_origin': body['origin'], 'config': {'max_actions': 12}}
    live = build_successor(body, analysis, task, action_count=0, http_history=history)['record']
    persisted = build_successor_from_analysis(analysis, task, action_count=0, http_history=history)['record']
    assert persisted == live
    assert persisted['observations']['request_transport']['parameter_projection_state'] == 'partial'
    assert persisted['core_axes']['parameter_role'] == {
        'state': 'unknown', 'value': 'partial',
        'provenance': 'same_task_page_bound_http_parameter_shape_partial',
    }
    assert 'runtime_parameter_role_value=partial' in persisted['context_tokens']
    assert 'parameter_role' in persisted['core_missing_axes']
    assert persisted['training_eligible'] is False and persisted['promotion_allowed'] is False
    assert '/private-submit' not in json.dumps(persisted)


def test_persisted_analysis_builds_same_safe_successor_without_raw_script_capture():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    task = {'target_origin': body['origin'], 'config': {'max_actions': 12}}

    live = build_successor(body, analysis, task, action_count=0)['record']
    persisted = build_successor_from_analysis(analysis, task, action_count=0)['record']

    assert persisted['context_tokens'] == live['context_tokens']
    assert persisted['input_sha256'] == live['input_sha256']
    assert body['scripts'][0]['source'] not in json.dumps(persisted)
    with pytest.raises(ValueError, match='browser_js_origin_mismatch'):
        build_successor_from_analysis(analysis, {**task, 'target_origin': 'http://127.0.0.1:9999'},
            action_count=0)


def test_empty_history_distinguishes_complete_window_from_missing_or_truncated_window():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    base = {
        'state': 'not_observed', 'observation_count': 0, 'included_count': 0,
        'truncated': False, 'recent_observations': [],
    }

    complete = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0,
        http_history={**base, 'window_truncated': False})['record']
    assert complete['observations']['browser_http_history']['observation_scope'] == 'no_task_http_events'
    assert 'browser_http_history_field_window_truncated=false' in complete['context_tokens']

    truncated = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0,
        http_history={**base, 'window_truncated': True})['record']
    assert truncated['observations']['browser_http_history']['observation_scope'] == 'not_observed'
    assert 'browser_http_history_field_window_truncated=true' in truncated['context_tokens']
    assert 'browser_http_history_field_observation_scope=not_observed' in truncated['context_tokens']

    legacy = build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0,
        http_history=base)['record']
    assert legacy['observations']['browser_http_history']['observation_scope'] == 'not_observed'
    assert 'browser_http_history_field_window_truncated=unknown' in legacy['context_tokens']


def test_http_history_contract_rejects_bad_scope_or_response_shape():
    body = capture()
    analysis = analyze_capture(body, body['origin'])
    history = project_http_history([{
        'type': 'browser_observation_batch',
        'payload': {'observations': [{
            'method': 'GET', 'path': '/api', 'query_keys': [],
            'resource_type': 'fetch', 'status': 200,
            'response_shape': {
                'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                'content_type_class': 'json', 'declared_length_bucket': '1024-4095',
                'redirect_count': 0, 'redirect_statuses': [],
            },
        }]},
    }])
    history['scope'] = 'current_page_bound'
    with pytest.raises(ValueError, match='invalid_http_history_projection'):
        build_successor(body, analysis, {'config': {'max_actions': 12}}, action_count=0,
            http_history=history)
