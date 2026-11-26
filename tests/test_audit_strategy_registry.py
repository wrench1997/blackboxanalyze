from app.audit_strategy_registry import (
    ACTIVE_SQL_GET_RESPONSE_SHAPE, ACTIVE_SQL_POST_RESPONSE_SHAPE,
    ACTIVE_SQL_GET_BOOLEAN_SHAPE, ACTIVE_SQL_GET_QUOTE_BOUNDARY,
    ACTIVE_SQL_POST_BOOLEAN_SHAPE, ACTIVE_SQL_POST_QUOTE_BOUNDARY,
    DOM_FORM_DIALOG, DOM_FORM_SAFE_CONTROL, PROTOTYPE_OBJECT_EFFECT,
    SOURCE_POST_DIALOG, is_registered_strategy_list,
    active_sql_strategies_for_profile, strategies_for_baseline,
    strategies_for_feedback, strategies_for_source_admission,
)


def capture(*, profile='closed_frontend_source_v1', form_count=1,
            role_state='observed', role_value='dom_input'):
    surface_value='form_document' if form_count else 'document'
    return {
        'receipt': {'body': {'observer_profile': profile}},
        'input': {
            # Match the real visible-capture projection: form shape is a
            # signed core axis; navigation carries links/path, not form_count.
            'observations': {'navigation': {'link_count': 0}},
            'core_axes': {
                'parameter_role': {'state': role_state, 'value': role_value},
                'surface_shape_observed': {'state': 'observed', 'value': surface_value},
            },
        },
    }


def test_baseline_strategy_requires_captured_dom_form_and_observed_role():
    assert strategies_for_baseline(capture()) == [DOM_FORM_DIALOG]
    assert strategies_for_baseline(capture(form_count=0)) == []
    assert strategies_for_baseline(capture(role_state='not_observed')) == []
    assert strategies_for_baseline(capture(profile='legacy_v1')) == []
    assert strategies_for_baseline({'receipt': None, 'input': []}) == []


def test_prototype_strategy_is_exclusive_to_observed_fixed_profile():
    value=capture()
    body=value['receipt']['body']
    body.update(observer_profile='closed_frontend_source_v1',
        fixture_profile='prototype_matched_suite_v1',source_sha256='p'*64)
    value['input']['core_axes']['method']={'state':'observed','value':'get'}
    assert strategies_for_baseline(value)==[PROTOTYPE_OBJECT_EFFECT]
    value['receipt']['body']['fixture_profile']='dom_matched_suite_v1'
    assert strategies_for_baseline(value)==[DOM_FORM_DIALOG]
    value['receipt']['body']['fixture_profile']='prototype_matched_suite_v1'
    value['input']['core_axes']['parameter_role']['state']='not_observed'
    assert strategies_for_baseline(value)==[]
    value['input']['core_axes']['parameter_role']['state']='observed'
    value['input']['core_axes']['surface_shape_observed']['value']='document'
    assert strategies_for_baseline(value)==[]


def test_source_adapter_menu_is_bound_to_admitted_transport():
    assert strategies_for_source_admission({'intended_transport': 'dom_get'}) == [DOM_FORM_DIALOG]
    assert strategies_for_source_admission({'intended_transport': 'http_post_json'}) == [SOURCE_POST_DIALOG]
    assert strategies_for_source_admission({'intended_transport': 'arbitrary'}) == []


def test_http_post_strategy_requires_signed_source_and_named_request_field():
    import hashlib
    source='a'*64
    admission={'schema':'bba-source-post-admission-v1','intended_transport':'http_post_json',
        'source_sha256':source,'path_sha256':hashlib.sha256(b'/echo').hexdigest(),
        'declaration_count':1,'runtime_fetch_proved':False,'model_send_permission':False}
    value=capture(role_value='named_field')
    value['receipt']['body'].update(fixture_profile='http_post_matched_suite_v1',
        source_sha256=source,source_admission=admission)
    assert strategies_for_baseline(value)==[SOURCE_POST_DIALOG]
    value['receipt']['body']['source_admission']['path_sha256']='0'*64
    assert strategies_for_baseline(value)==[]
    value['receipt']['body']['source_admission']['path_sha256']=admission['path_sha256']
    value['input']['core_axes']['parameter_role']['value']='dom_input'
    assert strategies_for_baseline(value)==[]

def test_dom_post_strategy_requires_source_bound_json_fetch_and_observed_dom_axes():
    import hashlib
    source='b'*64
    admission={'schema':'bba-dom-post-source-admission-v1','intended_transport':'dom_post_json',
        'source_sha256':source,'path_sha256':hashlib.sha256(b'/echo').hexdigest(),
        'declaration_count':1,'encoding_class':'json_utf8',
        'runtime_fetch_proved':False,'model_send_permission':False}
    value=capture()
    value['receipt']['body'].update(fixture_profile='dom_post_matched_suite_v1',
        source_sha256=source,source_admission=admission)
    value['input']['core_axes'].update({
        'encoding_observed':{'state':'observed','value':'json_utf8'},
        'filter_class':{'state':'observed','value':'none_in_closed_frontend_source'},
        'filter_state':{'state':'observed','value':'no_frontend_filter_declared'},
    })
    assert strategies_for_baseline(value)==[DOM_FORM_DIALOG]
    value['receipt']['body']['source_admission']['model_send_permission']=True
    assert strategies_for_baseline(value)==[]


def test_active_sql_get_strategy_is_restricted_to_complete_matched_fixture_observation():
    value=capture(role_value='dom_input')
    body=value['receipt']['body']
    body.update(fixture_profile='active_probe_sql_get_v1',source_sha256='a'*64)
    value['input']['core_axes']['method']={'state':'observed','value':'get'}
    value['input']['observations']['request_transport']={'method':'GET','query_count':0}
    assert strategies_for_baseline(value)==active_sql_strategies_for_profile('active_probe_sql_get_v1')
    value['input']['observations']['request_transport']['method']='POST'
    assert strategies_for_baseline(value)==[]
    value['input']['observations']['request_transport']['method']='GET'
    value['receipt']['body']['fixture_profile']='dom_matched_suite_v1'
    assert strategies_for_baseline(value)==[DOM_FORM_DIALOG]


def test_active_sql_post_strategy_requires_observed_same_origin_post_form():
    value=capture(role_value='dom_input')
    body=value['receipt']['body']
    body.update(fixture_profile='active_probe_sql_post_v1',source_sha256='b'*64)
    value['input']['core_axes']['method']={
        'state':'observed','value':'post','provenance':'browser_dom_form_method'}
    value['input']['observations']['request_transport']={'method':'GET','query_count':0}
    value['input']['observations']['navigation']['form_inventory']=[{
        'method_class':'post','action_relation':'same_origin','enctype_class':'urlencoded',
        'control_count':2,'submit_count':1,
        'submitter_override_counts':{'formaction':0,'formmethod':0,'formenctype':0}}]
    assert strategies_for_baseline(value)==active_sql_strategies_for_profile('active_probe_sql_post_v1')
    value['input']['observations']['navigation']['form_inventory'][0]['action_relation']='cross_origin'
    assert strategies_for_baseline(value)==[]
    value['input']['observations']['navigation']['form_inventory'][0]['action_relation']='same_origin'
    value['input']['core_axes']['method']['value']='get'
    assert strategies_for_baseline(value)==[]


def test_registered_strategy_list_rejects_unregistered_and_malformed_bindings():
    assert is_registered_strategy_list([])
    assert is_registered_strategy_list([DOM_FORM_DIALOG])
    assert is_registered_strategy_list([SOURCE_POST_DIALOG])
    assert is_registered_strategy_list([DOM_FORM_SAFE_CONTROL])
    assert is_registered_strategy_list([PROTOTYPE_OBJECT_EFFECT])
    assert is_registered_strategy_list([ACTIVE_SQL_GET_RESPONSE_SHAPE])
    assert is_registered_strategy_list([ACTIVE_SQL_POST_RESPONSE_SHAPE])
    assert is_registered_strategy_list([ACTIVE_SQL_GET_BOOLEAN_SHAPE,ACTIVE_SQL_GET_QUOTE_BOUNDARY])
    assert is_registered_strategy_list([ACTIVE_SQL_POST_BOOLEAN_SHAPE,ACTIVE_SQL_POST_QUOTE_BOUNDARY])
    assert not is_registered_strategy_list([{'transport_ref': 'http_delete'}])
    assert not is_registered_strategy_list([{'transport_ref': []}])


def test_feedback_menu_offers_only_the_matched_safe_control_after_dom_candidate():
    value=capture()
    value['receipt']['body']['fixture_profile']='dom_matched_suite_v1'
    parent={'plan':{'rule_ir':dict(DOM_FORM_DIALOG)}}
    assert strategies_for_feedback(value,parent)==[DOM_FORM_SAFE_CONTROL]
    assert strategies_for_feedback(capture(),parent)==[]
    assert strategies_for_feedback(value,{'plan':{'rule_ir':dict(SOURCE_POST_DIALOG)}})==[]


def test_sql_baseline_offers_two_variants_and_feedback_offers_only_other_variant():
    get_capture=capture()
    get_capture['receipt']['body'].update(fixture_profile='active_probe_sql_get_v1',source_sha256='a'*64)
    get_capture['input']['core_axes']['method']={'state':'observed','value':'get'}
    get_capture['input']['observations']['request_transport']={'method':'GET','query_count':0}
    assert strategies_for_baseline(get_capture)==[
        ACTIVE_SQL_GET_BOOLEAN_SHAPE,ACTIVE_SQL_GET_QUOTE_BOUNDARY]
    parent={'fixture_profile':'active_probe_sql_get_v1',
        'available_strategies':[
            dict(ACTIVE_SQL_GET_BOOLEAN_SHAPE),dict(ACTIVE_SQL_GET_QUOTE_BOUNDARY)],
        'plan':{'rule_ir':dict(ACTIVE_SQL_GET_BOOLEAN_SHAPE)}}
    assert strategies_for_feedback(get_capture,parent)==[ACTIVE_SQL_GET_QUOTE_BOUNDARY]

    post_capture=capture()
    post_capture['receipt']['body'].update(fixture_profile='active_probe_sql_post_v1',source_sha256='b'*64)
    post_capture['input']['core_axes']['method']={
        'state':'observed','value':'post','provenance':'browser_dom_form_method'}
    post_capture['input']['observations']['request_transport']={'method':'GET','query_count':0}
    post_capture['input']['observations']['navigation']['form_inventory']=[{
        'method_class':'post','action_relation':'same_origin','enctype_class':'urlencoded',
        'control_count':2,'submit_count':1,
        'submitter_override_counts':{'formaction':0,'formmethod':0,'formenctype':0}}]
    assert strategies_for_baseline(post_capture)==[
        ACTIVE_SQL_POST_BOOLEAN_SHAPE,ACTIVE_SQL_POST_QUOTE_BOUNDARY]
    legacy_parent={'fixture_profile':'active_probe_sql_post_v1',
        'available_strategies':[dict(ACTIVE_SQL_POST_RESPONSE_SHAPE)],
        'plan':{'rule_ir':dict(ACTIVE_SQL_POST_RESPONSE_SHAPE)}}
    assert strategies_for_feedback(post_capture,legacy_parent)==[
        ACTIVE_SQL_POST_BOOLEAN_SHAPE,ACTIVE_SQL_POST_QUOTE_BOUNDARY]
