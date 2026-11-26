import hashlib
import pytest
import app.audit_local_fixture as fixture
from app.audit_entry_sources_v3 import protocol, case_source, fixture_source
from app.audit_entry_sources import protocol as previous
from app.audit_accuracy_sources import protocol as accuracy_previous


def test_split_and_source_exclusions_are_fixed():
    p = protocol(); rows = p['cases']
    assert p['counts'] == {'train': 18, 'test': 6, 'diagnostic': 2}
    assert len({r['group'] for r in rows if r['split'] == 'train'}) == 6
    assert len({r['group'] for r in rows if r['split'] == 'test'}) == 2
    assert len(set(r['source_sha256'] for r in rows)) == 26
    old = {r['source_sha256'] for r in previous()['cases'] + accuracy_previous()['cases']}
    assert not old.intersection(r['source_sha256'] for r in rows)
    for r in rows:
        assert hashlib.sha256(case_source(r['case_ref']).encode()).hexdigest() == r['source_sha256']
        assert '__ACTION__' not in case_source(r['case_ref'])
        if r['split'] != 'train': assert r['training_admission'] == 'forbidden'


@pytest.mark.parametrize('ref,reason', [('external:payload', 'unknown_entry_v3_case'),
    ('nested_scope_receiver_v5:vulnerable', 'heldout_not_admitted')])
def test_invalid_and_heldout_rejected_before_docker(monkeypatch,ref,reason):
    calls = []; monkeypatch.setattr(fixture, 'docker', lambda *a: calls.append(a))
    with pytest.raises(ValueError, match=reason): fixture.LocalFixture(entry_v3_case_ref=ref)
    assert not calls


def test_ambiguous_selection_rejected_before_docker(monkeypatch):
    calls = []; monkeypatch.setattr(fixture, 'docker', lambda *a: calls.append(a))
    with pytest.raises(ValueError, match='ambiguous'):
        fixture.LocalFixture(entry_v3_case_ref='setup_arrow_v5:fixed', entry_case_ref='private_closure_v4:called_text')
    assert not calls


def test_only_fixed_wire_source_selection_no_arbitrary_input():
    assert fixture_source('setup_arrow_v5:fixed') == case_source('setup_arrow_v5:fixed')
    assert '.innerHTML=' not in fixture_source('setup_arrow_v5:fixed')
