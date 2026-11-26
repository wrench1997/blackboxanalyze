"""Artifact reviewer refuses recomputed-hash bad evidence without rewriting archive."""
import copy,json,importlib.util
from pathlib import Path
import pytest
from app.audit_runtime_contract import digest

@pytest.mark.parametrize('fault',['running','fresh_reused','baseline_dirty','wrong_nonce_effect','browser_error','missing_effect'])
def test_reviewer_refuses_bad_evidence_before_export(monkeypatch,fault):
 root=Path(__file__).resolve().parents[1];path=root/'scripts/audit_hybrid_coverage_sources.py'
 spec=importlib.util.spec_from_file_location('coverage_review_fault_'+fault,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 folder=root/'research/website_hybrid_plan_execution_v1/coverage_sources_v7';report_path=folder/'collection/report.json'
 original_read=Path.read_text;original_exists=Path.exists;original_write=Path.write_text
 report=json.loads(original_read(report_path));report.pop('report_sha256');row=report['cases'][0];obs=row['replays'][0]['truth_execution']['body']['observation']
 if fault=='running':report['status']='running'
 elif fault=='fresh_reused':row['replays'][1]['truth_execution']['body']['session_id']=row['replays'][0]['truth_execution']['body']['session_id']
 elif fault=='baseline_dirty':obs['baseline']['result_empty']=False
 elif fault=='wrong_nonce_effect':obs['expected_dialog_matches']=0
 elif fault=='browser_error':obs['page_error_count']=1
 elif fault=='missing_effect':obs['dialog_count']=0;obs['expected_dialog_matches']=0
 report['report_sha256']=digest(report)
 monkeypatch.setattr(Path,'read_text',lambda self,*args,**kwargs:json.dumps(report) if self==report_path else original_read(self,*args,**kwargs))
 monkeypatch.setattr(Path,'exists',lambda self:False if self==folder/'train_export.json' else original_exists(self))
 def write_forbidden(self,*args,**kwargs):
  if self in {folder/'collection/artifact_audit.json',folder/'train_export.json'}:pytest.fail('bad evidence reached artifact/export write')
  return original_write(self,*args,**kwargs)
 monkeypatch.setattr(Path,'write_text',write_forbidden)
 with pytest.raises(AssertionError):module.main()
