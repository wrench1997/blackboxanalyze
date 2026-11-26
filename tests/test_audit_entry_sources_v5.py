import pytest
from app.audit_entry_sources_v5 import protocol,fixture_source,case_source
from app.audit_entry_graph_v5 import build_entry_graph


def test_frozen_counts_and_train_only_source_resolver():
    p=protocol();assert p['counts']=={'train':30,'test':15}
    assert len({r['source_sha256'] for r in p['cases']})==45
    for row in p['cases']:
        if row['split']=='test':
            with pytest.raises(ValueError,match='heldout_not_admitted'):fixture_source(row['case_ref'])
        else:assert fixture_source(row['case_ref'])==case_source(row['case_ref'])


def test_train_graph_coverage_only_no_heldout_graph():
    rows=[r for r in protocol()['cases'] if r['split']=='train'];hashes=set()
    for row in rows:
        g=build_entry_graph({'input.js':fixture_source(row['case_ref'])})
        assert g.projection_stats['entry_profile']=='source_scope_entry_v5'
        assert g.projection_stats['member_coordinate_axis_encoded'] and g.projection_stats['receiver_binding_axis_encoded']
        assert not g.projection_stats['receiver_identity_proved']
        hashes.add(tuple(g.texts))
    assert len(hashes)==30
