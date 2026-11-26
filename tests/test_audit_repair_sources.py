import pytest
from app.audit_repair_sources import protocol,case_source
from app.audit_fixture_catalog import protocol as old_protocol
from app.audit_local_fixture import LocalFixture
from app.anonymous_logic_projection import build_logic_graph

def test_preregistered_unique_disjoint_source_groups():
 p=protocol();old=old_protocol()
 assert p['fresh_targets']==28 and len(p['cases'])==8
 assert len({r['source_sha256'] for r in p['cases']})==8
 assert not set(r['source_sha256'] for r in p['cases']) & set(r['source_sha256'] for r in old['cases'])
 assert list(p['groups'].values()).count('train')==2
 assert not p['test_used_for_training'] and not p['calibration_used_for_training']
 assert not p['consumed_diagnostic_used_for_training']

@pytest.mark.parametrize('ref',['bad:markup','https://other','bound_class_v2:payload',42,None])
def test_unknown_sources_rejected_before_docker(ref,monkeypatch):
 monkeypatch.setattr('app.audit_local_fixture.docker',lambda *_:pytest.fail('Docker not expected'))
 with pytest.raises(ValueError,match='repair_case'):case_source(ref)
 if ref is not None:
  with pytest.raises(ValueError,match='repair_case'):LocalFixture(repair_case_ref=ref)

def test_ambiguous_cohort_selection_rejected(monkeypatch):
 monkeypatch.setattr('app.audit_local_fixture.docker',lambda *_:pytest.fail('Docker not expected'))
 with pytest.raises(ValueError,match='ambiguous'):LocalFixture(repair_case_ref='bound_class_v2:text',guarded=True)
 with pytest.raises(ValueError,match='ambiguous'):LocalFixture(repair_case_ref='bound_class_v2:text',case_ref='class_v1:text')

def test_all_candidate_graphs_are_modeled_and_anonymous():
 for c in protocol()['cases']:
  g=build_logic_graph({'input.js':case_source(c['case_ref'])},allow_unowned=True,syntax_profile='class_initializer_v1')
  assert not g.unmodeled_edges and not g.guard_node_indices
  assert len(g.texts)==len(g.scopes)
  serialized=b' '.join(g.texts)
  assert b'#value' not in serialized and b'#result' not in serialized
  assert c['implementation_group'].encode() not in serialized
  assert c['split'].encode()+b':' not in serialized
