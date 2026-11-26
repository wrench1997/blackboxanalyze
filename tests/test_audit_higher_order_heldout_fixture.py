import json
from pathlib import Path
import pytest
from app.audit_runtime_contract import digest
from app import audit_higher_order_heldout_fixture as fixture

@pytest.mark.parametrize('fault',['mix_incomplete','mix_gate_failed','control_gate_failed','train_ref'])
def test_real_training_gate_and_closed_test_list_before_docker(monkeypatch,fault):
 root=Path(__file__).resolve().parents[1]/'research/website_hybrid_plan_execution_v1/B_entry_repair_v12';original=Path.read_text;calls=[]
 def read(self,*args,**kwargs):
  value=original(self,*args,**kwargs)
  if self in {root/'training_report.json',root/'old60_control/training_report.json'}:
   body=json.loads(value);body.pop('report_sha256')
   if self==root/'training_report.json' and fault=='mix_incomplete':body['status']='running'
   if self==root/'training_report.json' and fault=='mix_gate_failed':body['small_set_gate_passed']=False
   if self==root/'old60_control/training_report.json' and fault=='control_gate_failed':body['small_set_gate_passed']=False
   body['report_sha256']=digest(body);return json.dumps(body)
  return value
 monkeypatch.setattr(Path,'read_text',read)
 monkeypatch.setattr(fixture,'docker',lambda *args:calls.append(args))
 ref='function_factory_capture_v10:dom_value' if fault=='train_ref' else 'double_return_factory_v10:dom_value'
 with pytest.raises((AssertionError,ValueError)):fixture.HeldoutHigherOrderFixture(entry_v5_case_ref=ref)
 assert calls==[]
