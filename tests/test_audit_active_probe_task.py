import asyncio
import time
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(('fixture_profile','strategy','variant','transport_name'), [
    ('active_probe_sql_get_v1', 'get_boolean', 'boolean_shape',
        'task_bound_browser_get_transport'),
    ('active_probe_sql_get_v1', 'get_quote', 'quote_boundary',
        'task_bound_browser_get_transport'),
    ('active_probe_sql_post_v1', 'post_boolean', 'boolean_shape',
        'task_bound_browser_sql_post_transport'),
    ('active_probe_sql_post_v1', 'post_quote', 'quote_boundary',
        'task_bound_browser_sql_post_transport'),
])
def test_signed_sql_strategy_selects_its_bounded_scanner_variant(
        monkeypatch, fixture_profile, strategy, variant, transport_name):
    from app.audit_active_probe_task import run_task_bound_sql_active_probe
    from app.audit_runtime_contract import _signature
    from app.audit_strategy_registry import (ACTIVE_SQL_GET_BOOLEAN_SHAPE,
        ACTIVE_SQL_GET_QUOTE_BOUNDARY, ACTIVE_SQL_POST_BOOLEAN_SHAPE,
        ACTIVE_SQL_POST_QUOTE_BOUNDARY)

    strategies={
        'get_boolean':ACTIVE_SQL_GET_BOOLEAN_SHAPE,
        'get_quote':ACTIVE_SQL_GET_QUOTE_BOUNDARY,
        'post_boolean':ACTIVE_SQL_POST_BOOLEAN_SHAPE,
        'post_quote':ACTIVE_SQL_POST_QUOTE_BOUNDARY,
    }
    task_id='11111111-1111-4111-8111-111111111111'
    origin='http://127.0.0.1:19793'
    target=SimpleNamespace(origin=origin,attestation={'fixture_profile':fixture_profile})
    grant_body={'kind':'local_preflight','task_id':task_id}
    grant={'body':grant_body,'signature':_signature(grant_body)}
    selected=dict(strategies[strategy])
    body={'kind':'abstract_planner','task_id':task_id,
        'plan':{'action':'ASSEMBLE','rule_ir':selected},
        'execution_authorized':False,'missing_axes':[],
        'expires_at':time.time()+120}
    plan_receipt={'body':body,'signature':_signature(body)}
    transport=SimpleNamespace(request_count=0)
    scanner_calls=[]

    import app.audit_browser_http_transport as browser_transport
    monkeypatch.setattr(browser_transport,transport_name,
        lambda **kwargs: transport)

    async def scan(url, **kwargs):
        scanner_calls.append((url,kwargs))
        return {'schema_version':'sift-lab-active-scan-v1',
            'target':{'origin':origin},'probe_families':['sql_injection'],
            'safety':{},
            'task_browser_execution':{
                'required_for_confirmation':True,
                'confirmed_role_receipt_joins':0,
                'task_browser_receipt_join_failures':0}}

    monkeypatch.setattr('app.lab_active_probe.run_active_lab_scan',scan)
    result=asyncio.run(run_task_bound_sql_active_probe(
        store=object(),broker=object(),task_id=task_id,grant=grant,target=target,
        operator_confirmed=True,plan_receipt=plan_receipt,
        strategy_variant=variant))

    assert len(scanner_calls)==1
    url,kwargs=scanner_calls[0]
    assert url==origin+'/'
    assert kwargs['probe_variant']==variant
    assert kwargs['families']==('sql_injection',)
    assert kwargs['http_transport'] is transport
    assert kwargs['require_task_browser_execution_receipts'] is True
    assert result['task_browser_execution']['scope']==fixture_profile


def test_sql_strategy_variant_mismatch_is_rejected_before_transport(monkeypatch):
    from app.audit_active_probe_task import run_task_bound_sql_active_probe
    from app.audit_runtime_contract import _signature
    from app.audit_strategy_registry import ACTIVE_SQL_GET_QUOTE_BOUNDARY

    task_id='22222222-2222-4222-8222-222222222222'
    target=SimpleNamespace(origin='http://127.0.0.1:19793',
        attestation={'fixture_profile':'active_probe_sql_get_v1'})
    body={'kind':'abstract_planner','task_id':task_id,
        'plan':{'action':'ASSEMBLE','rule_ir':dict(ACTIVE_SQL_GET_QUOTE_BOUNDARY)},
        'execution_authorized':False,'missing_axes':[],
        'expires_at':time.time()+120}
    plan_receipt={'body':body,'signature':_signature(body)}
    grant_body={'kind':'local_preflight','task_id':task_id}
    grant={'body':grant_body,'signature':_signature(grant_body)}
    called=[]
    monkeypatch.setattr('app.audit_browser_http_transport.task_bound_browser_get_transport',
        lambda **_kwargs: called.append('transport'))

    with pytest.raises(ValueError,match='active_probe_plan_variant_mismatch'):
        asyncio.run(run_task_bound_sql_active_probe(
            store=object(),broker=object(),task_id=task_id,
            grant=grant,target=target,
            operator_confirmed=True,plan_receipt=plan_receipt,
            strategy_variant='boolean_shape'))
    assert called==[]
