import json
import pytest
from app.audit_runtime_contract import digest
import scripts.evaluate_hybrid_b_entry_encoder_holdout as evaluator


def test_failed_gate_refuses_before_checkpoint_or_holdout_access(tmp_path,monkeypatch):
    folder=tmp_path/'research/website_hybrid_plan_execution_v1/B_entry_repair_v4'
    folder.mkdir(parents=True)
    report={'status':'completed_small_set_diagnostic_only','small_set_gate_passed':False,
            'after':{'mean_BCE':.46,'false_positive':1,'false_negative':1}}
    report['report_sha256']=digest(report);(folder/'training_report.json').write_text(json.dumps(report))
    monkeypatch.setattr(evaluator,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='preserve_holdout'):evaluator.admitted_checkpoint()
    assert not (folder/'fresh_holdout').exists()


def test_boolean_cannot_override_actual_bad_metrics(tmp_path,monkeypatch):
    folder=tmp_path/'research/website_hybrid_plan_execution_v1/B_entry_repair_v4'
    folder.mkdir(parents=True)
    report={'status':'completed_small_set_diagnostic_only','small_set_gate_passed':True,
            'after':{'mean_BCE':.46,'false_positive':1,'false_negative':1},
            'heldout_rows_seen':0,'parent_weights_unchanged':True}
    report['report_sha256']=digest(report);(folder/'training_report.json').write_text(json.dumps(report))
    monkeypatch.setattr(evaluator,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='preserve_holdout'):evaluator.admitted_checkpoint()
