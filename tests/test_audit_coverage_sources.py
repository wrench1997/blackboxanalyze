import pytest
from app.audit_coverage_sources_v7 import protocol,fixture_source,case_source
from app import audit_coverage_train_fixture as fixture

def test_counts_and_string_read_occurs_at_submit():
    p=protocol();assert p['counts']=={'train':30,'test':18} and len(p['cases'])==48
    source=fixture_source('factory_owned_class_lane_v8:object_checked_string')
    assert 'get checked(){return input.value;}' in source
    assert len({r['source_sha256'] for r in p['cases']})==48

def test_heldout_and_unknown_ref_rejected_before_docker(monkeypatch):
    monkeypatch.setenv('BBA_COVERAGE_SOURCE_EVAL','1')
    monkeypatch.setattr(fixture,'docker',lambda *args:pytest.fail('unadmitted case touched Docker'))
    for ref in ['class_inheritance_slot_v8:dom_value','nested_controller_class_v7:vulnerable']:
        with pytest.raises(ValueError):fixture.CoverageTrainFixture(entry_v5_case_ref=ref)

def test_explicit_flag_required(monkeypatch):
    monkeypatch.delenv('BBA_COVERAGE_SOURCE_EVAL',raising=False)
    monkeypatch.setattr(fixture,'docker',lambda *args:pytest.fail('missing flag touched Docker'))
    with pytest.raises(ValueError,match='explicit_coverage_source_eval_required'):fixture.CoverageTrainFixture(entry_v5_case_ref='factory_owned_class_lane_v8:dom_value')
