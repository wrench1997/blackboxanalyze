import pytest
from app.audit_entry_graph import build_entry_graph
from app.anonymous_logic_projection import build_logic_graph,RepresentationError
from app.audit_entry_sources import protocol,case_source


def test_preserves_all_nodes_edges_no_unreachable_or_safe_label():
 source="function f(v){document.body.innerHTML=v;}"
 old=build_logic_graph({'a.js':source},projection='span',allow_unowned=True,syntax_profile='class_initializer_v1')
 new=build_entry_graph({'a.js':source});n=len(old.texts)
 assert new.texts[:n]==old.texts and new.edges[:len(old.edges)]==old.edges
 assert new.scopes[:n]==old.scopes
 assert any(b'entry_not_observed' in t for t in new.texts[n:])
 assert all(b'external_entry=unknown' in t for t in new.texts[n:])
 assert all(b'unreachable' not in t and b'safe' not in t for t in new.texts[n:])


def test_direct_call_observability_is_structural_not_runtime_claim():
 graph=build_entry_graph({'a.js':"function f(x){return x;} f('text');"})
 assert any(b'call_edge_observed' in t for t in graph.texts)
 assert not graph.projection_stats['entry_proves_runtime_reachability']


def test_capacity_no_silent_drop():
 with pytest.raises(RepresentationError):
  build_entry_graph({'a.js':"function f(x){return x;} f('text');"},max_nodes=2)


def test_split_and_unknown_admission_frozen():
 p=protocol();cases=p['cases']
 assert len(cases)==10
 assert sum(c['split']=='train' for c in cases)==6
 assert sum(c['split']=='test' for c in cases)==3
 assert all(c['training_admission']=='forbidden' for c in cases if c['split']!='train')
 assert len({c['source_sha256'] for c in cases})==10


def test_alias_source_and_unknown_fixture_validate_before_start():
 assert 'deliver(' in case_source('private_alias_v4:called_markup')
 from app.audit_local_fixture import LocalFixture
 with pytest.raises(ValueError,match='unknown_entry_case'):LocalFixture(entry_case_ref='unknown')
