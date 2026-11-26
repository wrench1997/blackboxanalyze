import pytest
from app.audit_higher_order_sources_v8 import protocol,fixture_source,describe
from app import audit_higher_order_train_fixture as fixture

def test_cohort_shape_and_current_read():
 p=protocol();assert p['counts']=={'train':24,'test':18} and len({c['source_sha256'] for c in p['cases']})==42
 assert 'get checked()' in fixture_source('function_factory_capture_v10:object_checked_string')
 assert 'return read;' in fixture_source('function_factory_capture_v10:dom_value')
 assert describe('class_retained_supplier_v10:dom_value')[2]=='test'
@pytest.mark.parametrize('ref',['object_callback_closure_v8:dom_value','double_return_factory_v10:dom_value'])
def test_consumed_and_newheldout_not_allowed(monkeypatch,ref):
 calls=[];monkeypatch.setattr(fixture,'docker',lambda *args:calls.append(args));monkeypatch.setenv('BBA_HIGHER_ORDER_SOURCE_EVAL','1')
 with pytest.raises(ValueError):fixture.HigherOrderTrainFixture(entry_v5_case_ref=ref)
 assert calls==[]
def test_explicit_flag_before_docker(monkeypatch):
 calls=[];monkeypatch.setattr(fixture,'docker',lambda *args:calls.append(args));monkeypatch.delenv('BBA_HIGHER_ORDER_SOURCE_EVAL',raising=False)
 with pytest.raises(ValueError,match='explicit_higher_order_source_eval_required'):fixture.HigherOrderTrainFixture(entry_v5_case_ref='function_factory_capture_v10:dom_value')
 assert calls==[]
