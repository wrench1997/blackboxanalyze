import pytest
from app.audit_entry_v5_train_fixture import TrainEntryV5Fixture


def test_heldout_and_unknown_rejected_before_docker(monkeypatch):
    import app.audit_entry_v5_train_fixture as fixture
    monkeypatch.setattr(fixture,'docker',lambda *args:pytest.fail('must not touch Docker'))
    with pytest.raises(ValueError,match='heldout_not_admitted'):
        TrainEntryV5Fixture(entry_v5_case_ref='class_wrapped_field_v6:vulnerable')
    with pytest.raises(ValueError,match='unknown_entry_v5_case'):
        TrainEntryV5Fixture(entry_v5_case_ref='unknown:vulnerable')
    monkeypatch.delenv('BBA_ENTRY_V5_SOURCE_EVAL',raising=False)
    with pytest.raises(ValueError,match='explicit_v5_source_eval_required'):
        TrainEntryV5Fixture(entry_v5_case_ref='field_reference_direct_v6:vulnerable')
