import pytest
from app.audit_accuracy_sources import case_source, protocol
from app.audit_fixture_catalog import IMPLEMENTATIONS
from app.audit_repair_sources import GROUPS


def test_sources_new_and_protocol_frozen():
    p=protocol(); sources=[case_source(r['case_ref']) for r in p['cases']]
    assert len(set(sources))==6
    assert not set(sources)&{s for _,s in IMPLEMENTATIONS.values()}
    assert not set(sources)&{s for _,s in GROUPS.values()}
    assert p['threshold']==.5 and p['model_training_steps']==0
    assert p['unit'].startswith('unique source case')


def test_dead_sink_not_deleted_from_model_source():
    for group in ('event_detail_v3','array_pipeline_v3'):
        source=case_source(group+':dead_sink')
        assert 'unusedWriter' in source and '.innerHTML=' in source and '.textContent=' in source


@pytest.mark.parametrize('ref',['','unknown:vulnerable','event_detail_v3:unknown'])
def test_unknown_rejected_before_resources(ref):
    with pytest.raises(ValueError): case_source(ref)


def test_ambiguous_fixture_rejected_before_docker():
    from app.audit_local_fixture import LocalFixture
    with pytest.raises(ValueError,match='ambiguous'):
        LocalFixture(accuracy_case_ref='event_detail_v3:fixed',guarded=True)
