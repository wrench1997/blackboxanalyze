import json
from pathlib import Path
import pytest
from app.audit_runtime_contract import digest
from scripts.build_hybrid_b_entry_training import build


SOURCE=Path(__file__).resolve().parents[1]/'research/website_hybrid_plan_execution_v1/B_entry_repair_v1/verified_collection'


def test_export_is_bounded_pilot_preserves_heldout_and_separates_targets(tmp_path):
    out=tmp_path/'export.json';result=build(SOURCE,out)
    assert result['heldout_rows_exported']==0 and not result['holdout_input_loaded']
    assert result['training_allowed'] and not result['promotion_allowed']
    assert result['admission_scope']=='isolated_readout_small_set_diagnostic_only'
    assert len(result['rows'])==6 and sum(r['target'] for r in result['rows'])==2
    assert all('target' not in r['input'] for r in result['rows'])
    assert all(len(r['oracle_evidence_sha256'])==2 for r in result['rows'])
    for row in result['rows']:
        assert digest(row['input'])==row['input_sha256']
        stats=row['input']['projection_stats']
        assert stats['dynamic_binding_axis_encoded'] and not stats['entry_scope_filter_applied']
    reopened=json.loads(out.read_text());pin=reopened.pop('export_sha256')
    assert digest(reopened)==pin
    with pytest.raises(ValueError,match='preserve_previous'):build(SOURCE,out)


def test_training_flag_is_fail_closed_before_checkpoint_or_optimizer(monkeypatch):
    monkeypatch.delenv('BBA_ENTRY_READOUT_TRAIN',raising=False)
    from scripts.train_hybrid_b_entry_candidate import main
    with pytest.raises(ValueError,match='explicit_training_flag'):main()
