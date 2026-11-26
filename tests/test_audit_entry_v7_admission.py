import json
import pytest
from app.audit_runtime_contract import digest
import app.audit_entry_v7_admission as gate
import app.audit_entry_v7_heldout_fixture as fixture


def test_untrusted_admission_cannot_start_resources(monkeypatch):
    calls=[];monkeypatch.setattr(fixture,'docker',lambda *args:calls.append(args))
    with pytest.raises(ValueError,match='untrusted_holdout_admission'):
        fixture.AdmittedEntryV7Fixture(entry_v7_case_ref='nested_scope_receiver_v5:vulnerable',admission={})
    assert not calls


def test_false_model_gate_preserves_holdout_before_checkpoint_access(tmp_path,monkeypatch):
    folder=tmp_path/'research/website_hybrid_plan_execution_v1/B_entry_repair_v7';folder.mkdir(parents=True)
    report={'status':'completed_small_set_diagnostic_only','small_set_gate_passed':True,
            'after':{'mean_BCE':.2,'false_positive':0,'false_negative':0}}
    report['report_sha256']=digest(report);(folder/'training_report.json').write_text(json.dumps(report))
    monkeypatch.setattr(gate,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='preserve_holdout'):gate.admitted_checkpoint()
    assert not (folder/'fresh_holdout').exists()
