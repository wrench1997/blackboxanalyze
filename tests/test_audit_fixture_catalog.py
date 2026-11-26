import pytest
from app.audit_fixture_catalog import case_source,protocol
from app.audit_local_fixture import LocalFixture
from app.audit_web_observation import javascript_projection

def test_frozen_split_and_unique_source_groups():
    p=protocol();assert len(p['cases'])==6 and p['expected_fresh_targets']==21
    assert len({r['source_sha256'] for r in p['cases']})==6
    assert p['groups']=={'direct_v1':'train','delegate_v1':'calibration','class_v1':'test'}
    assert not p['training_allowed'] and not p['promotion_allowed']
    for group in p['groups']:
        assert javascript_projection(case_source(group+':markup'))['sink_category']=='dom_markup_member'
        assert javascript_projection(case_source(group+':text'))['sink_category']=='dom_text_member'

@pytest.mark.parametrize('ref',['https://other','arbitrary:markup','direct_v1:payload',None,42])
def test_unknown_source_rejected(ref):
    with pytest.raises(ValueError,match='fixture_case'):case_source(ref)

def test_constructor_rejects_before_docker(monkeypatch):
    monkeypatch.setattr('app.audit_local_fixture.docker',lambda *_:pytest.fail('must not contact Docker'))
    with pytest.raises(ValueError,match='fixture_case'):LocalFixture(case_ref='bad:markup')
    with pytest.raises(ValueError,match='ambiguous'):LocalFixture(guarded=True,case_ref='direct_v1:text')
