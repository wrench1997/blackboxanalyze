import pytest

from app.audit_fixture_profiles import (
    ACTIVE_PROBE_SQL_GET_PROFILE,
    ACTIVE_PROBE_SQL_POST_PROFILE,
    PROTOTYPE_MATCHED_SUITE_PROFILE,
    allowed_browser_requests,
    active_probe_sql_get_request_allowed,
    active_probe_sql_post_request_allowed,
    is_active_probe_sql_get_profile,
    is_active_probe_sql_post_profile,
    is_prototype_matched_suite_profile,
    matched_suite_role_sequence,
    valid_prototype_baseline,
    valid_prototype_effect,
)


def test_active_probe_profile_accepts_only_bounded_sql_get_routes():
    origin = 'http://127.0.0.1:18761'
    assert is_active_probe_sql_get_profile(ACTIVE_PROBE_SQL_GET_PROFILE)
    for path in ('/', '/app.js', '/missing', '/health', '/reset'):
        assert active_probe_sql_get_request_allowed('GET', origin + path)
    for query in ('1', 'sift-lab-0123456789', '1 OR 1=1', "'"):
        from urllib.parse import quote
        assert active_probe_sql_get_request_allowed(
            'GET', origin + '/vuln/sql-search?q=' + quote(query, safe=''))
        assert active_probe_sql_get_request_allowed(
            'GET', origin + '/clean/sql-search?q=' + quote(query, safe=''))


def test_active_probe_profile_rejects_method_route_and_query_expansion():
    origin = 'http://127.0.0.1:18761'
    denied = (
        ('POST', origin + '/vuln/sql-search?q=1'),
        ('GET', origin + '/vuln/sql-search'),
        ('GET', origin + '/vuln/sql-search?q=baseline'),
        ('GET', origin + '/vuln/sql-search?q=baseline&next=/'),
        ('GET', origin + '/vuln/sql-search?q=baseline&q=1'),
        ('GET', origin + '/vuln/other?q=baseline'),
        ('GET', origin + '/clean/sql-search?q=1%20OR%201%3D2'),
        ('GET', origin + '/reset?anything=1'),
        ('GET', 'https://example.com/vuln/sql-search?q=baseline'),
    )
    assert all(not active_probe_sql_get_request_allowed(method, url)
        for method, url in denied)


def test_active_probe_post_profile_is_exact_loopback_form_contract():
    from urllib.parse import urlencode
    origin='http://127.0.0.1:18761'
    headers={'content-type':'application/x-www-form-urlencoded'}
    assert is_active_probe_sql_post_profile(ACTIVE_PROBE_SQL_POST_PROFILE)
    for path in ('/','/app.js','/missing','/health','/reset'):
        assert active_probe_sql_post_request_allowed('GET',origin+path,{},b'')
    for route in ('/vuln/sql-search','/clean/sql-search'):
        for value in ('1','sift-lab-0123456789','1 OR 1=1',"'"):
            assert active_probe_sql_post_request_allowed('POST',origin+route,headers,
                urlencode({'q':value}).encode('ascii'))
    denied=(
        ('POST',origin+'/vuln/sql-search?q=baseline',headers,b'q=baseline'),
        ('POST',origin+'/vuln/sql-search',{'content-type':'application/json'},b'{"q":"baseline"}'),
        ('POST',origin+'/vuln/sql-search',headers,b'q=baseline&next=x'),
        ('POST',origin+'/vuln/sql-search',headers,b'q=baseline&q=1'),
        ('POST',origin+'/clean/other',headers,b'q=baseline'),
        ('POST','https://example.com/vuln/sql-search',headers,b'q=baseline'),
        ('GET',origin+'/vuln/sql-search',{},b''),
    )
    assert all(not active_probe_sql_post_request_allowed(method,url,row_headers,body)
        for method,url,row_headers,body in denied)


def test_prototype_matched_profile_has_fixed_requests_roles_and_typed_baseline():
    assert is_prototype_matched_suite_profile(PROTOTYPE_MATCHED_SUITE_PROFILE)
    assert allowed_browser_requests(PROTOTYPE_MATCHED_SUITE_PROFILE)==[
        {'method':'GET','path':'/'},{'method':'GET','path':'/app.js'},
        {'method':'GET','path':'/missing'}]
    assert matched_suite_role_sequence(PROTOTYPE_MATCHED_SUITE_PROFILE)==(
        'prototype_submit_candidate','prototype_submit_hard_negative',
        'prototype_submit_candidate','prototype_submit_reference',
        'prototype_submit_reference','prototype_submit_hard_negative','observe_only')
    clean={'state':'observed','object_prototype_changed':False,'canary_inherited':False,
        'canary_own_property':False,'global_prototype_unchanged':True}
    changed={'state':'observed','object_prototype_changed':True,'canary_inherited':True,
        'canary_own_property':False,'global_prototype_unchanged':True}
    assert valid_prototype_baseline(clean)
    assert valid_prototype_effect(changed)
    assert not valid_prototype_baseline(changed)
    assert not valid_prototype_effect({**changed,'raw':'payload'})
    assert not valid_prototype_effect({'state':'not_observed','object_prototype_changed':None,
        'canary_inherited':None,'canary_own_property':None,
        'global_prototype_unchanged':None})
    assert valid_prototype_effect({'state':'not_observed','object_prototype_changed':None,
        'canary_inherited':None,'canary_own_property':None,
        'global_prototype_unchanged':None},allow_not_observed=True)


def test_prototype_adapter_emits_only_fixed_task_role_specs():
    from types import SimpleNamespace
    from app.audit_local_adapter import PrototypeEffectBrowserAdapter
    target=SimpleNamespace(origin='http://127.0.0.1:18761',
        fixture_profile=PROTOTYPE_MATCHED_SUITE_PROFILE,
        attestation={'fixture_profile':PROTOTYPE_MATCHED_SUITE_PROFILE})
    adapter=PrototypeEffectBrowserAdapter()
    assert adapter.specification(target,control='candidate')['role_ref']=='prototype_submit_candidate'
    assert adapter.specification(target,control='reference')['role_ref']=='prototype_submit_reference'
    assert adapter.specification(target,control='negative')['role_ref']=='prototype_submit_hard_negative'
    ask=adapter.specification(target,ask=True)
    assert ask['role_ref']=='observe_only'
    assert ask['input_hash']!=adapter.specification(target,control='candidate')['input_hash']
    with pytest.raises(ValueError,match='prototype_fixture_required'):
        adapter.specification(SimpleNamespace(fixture_profile='dom_matched_suite_v1',
            attestation={'fixture_profile':'dom_matched_suite_v1'},origin=target.origin))
