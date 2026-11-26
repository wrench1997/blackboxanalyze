import pytest
from app import audit_occurrence_heldout_fixture as fixture


@pytest.mark.parametrize('ref',['field_reference_direct_v6:vulnerable','class_wrapped_field_v6:vulnerable'])
def test_old_train_and_consumed_holdout_rejected_before_docker(monkeypatch,ref):
    monkeypatch.setenv('BBA_ENTRY_V6_HELDOUT_EVAL','1')
    monkeypatch.setattr(fixture,'docker',lambda *args:pytest.fail('invalid case reached Docker'))
    with pytest.raises(ValueError,match='unknown_occurrence_heldout_case'):fixture.HeldoutOccurrenceFixture(entry_v5_case_ref=ref)


def test_new_heldout_requires_explicit_flag_before_docker(monkeypatch):
    monkeypatch.delenv('BBA_ENTRY_V6_HELDOUT_EVAL',raising=False)
    monkeypatch.setattr(fixture,'docker',lambda *args:pytest.fail('missing flag reached Docker'))
    with pytest.raises(ValueError,match='explicit_v6_heldout_eval_required'):
        fixture.HeldoutOccurrenceFixture(entry_v5_case_ref='nested_controller_class_v7:vulnerable')
