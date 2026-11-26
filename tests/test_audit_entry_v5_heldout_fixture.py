import pytest
from app import audit_entry_v5_heldout_fixture as fixture


@pytest.mark.parametrize('ref',['field_reference_direct_v6:vulnerable','not_in_cohort:vulnerable'])
def test_heldout_boundary_rejects_train_and_unknown_before_docker(monkeypatch,ref):
    monkeypatch.setenv('BBA_ENTRY_V5_HELDOUT_EVAL','1')
    monkeypatch.setattr(fixture,'docker',lambda *args:pytest.fail('no Docker call on invalid case'))
    with pytest.raises(ValueError):fixture.HeldoutEntryV5Fixture(entry_v5_case_ref=ref)


def test_heldout_requires_explicit_flag_before_docker(monkeypatch):
    monkeypatch.delenv('BBA_ENTRY_V5_HELDOUT_EVAL',raising=False)
    monkeypatch.setattr(fixture,'docker',lambda *args:pytest.fail('no Docker call without explicit flag'))
    with pytest.raises(ValueError,match='explicit_v5_heldout_eval_required'):
        fixture.HeldoutEntryV5Fixture(entry_v5_case_ref='class_wrapped_field_v6:vulnerable')
