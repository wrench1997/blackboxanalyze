import json
import pytest
from app.audit_runtime_contract import digest
import scripts.evaluate_hybrid_b_entry_meanmax_holdout as evaluator
import scripts.audit_hybrid_b_entry_meanmax_holdout as auditor


def test_boolean_does_not_admit_failed_actual_metrics(tmp_path, monkeypatch):
    folder = tmp_path / 'research/website_hybrid_plan_execution_v1/B_entry_repair_v6'
    folder.mkdir(parents=True)
    report = {'status': 'completed_small_set_diagnostic_only', 'small_set_gate_passed': True,
              'after': {'mean_BCE': .46, 'false_positive': 0, 'false_negative': 1},
              'heldout_rows_seen': 0, 'parent_weights_unchanged': True}
    report['report_sha256'] = digest(report)
    (folder / 'training_report.json').write_text(json.dumps(report))
    monkeypatch.setattr(evaluator, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='preserve_holdout'):
        evaluator.admitted_checkpoint()
    assert not (folder / 'fresh_holdout').exists()


def test_tampered_heldout_report_cannot_be_audited(tmp_path):
    report = {'status': 'completed_raw_candidate_holdout', 'metrics': {'recall': 0}}
    report['report_sha256'] = digest(report)
    report['metrics']['recall'] = 1
    (tmp_path / 'report.json').write_text(json.dumps(report))
    with pytest.raises(AssertionError):
        auditor.audit(tmp_path)
    assert not (tmp_path / 'artifact_audit.json').exists()
