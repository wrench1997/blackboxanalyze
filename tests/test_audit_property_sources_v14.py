import hashlib
import pytest
from app.audit_property_sources_v14 import case_source,manifest
from app.audit_entry_property_overlay import build_entry_graph
from app.audit_entry_occurrence_model import model_projection
from app.audit_entry_property_model import validate_property_graph

def test_all_roles_transport_intent_source_pins_and_strict_input_contract():
    cases=manifest();assert len(cases)==24 and len({c['source_sha256'] for c in cases})==24
    for c in cases:
        source=case_source(c['case_ref']);assert hashlib.sha256(source.encode()).hexdigest()==c['source_sha256']
        assert ("method:'POST'" in source)==c['intended_transport'].startswith('http_post')
        assert c['oracle_truth']=='not_evaluated' and not c['training_allowed']
        if c['role']=='repaired':assert '.innerHTML=' not in source
        if c['role']=='dormant':assert 'display(record.value)' in source or 'display(extract())' in source
        validate_property_graph(model_projection(build_entry_graph({'input.js':source})))

@pytest.mark.parametrize('ref',['https://external.example','unknown:candidate','post_json_store_v16:other',None])
def test_unknown_case_cannot_expand_sources(ref):
    with pytest.raises(ValueError,match='unknown_property_holdout_case'):case_source(ref)
