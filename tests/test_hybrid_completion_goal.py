import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_current_tokenizer_has_unreachable_required_axes():
    spec=importlib.util.spec_from_file_location('gap_audit',ROOT/'scripts/audit_hybrid_model_input_gaps.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report=module.audit()
    assert len(report['A']['required_axes'])==13
    assert set(report['A']['never_assigned_axes'])=={'filter_class','filter_state','history_action',
        'response_shape_observed','step_budget','surface_shape_observed'}
    assert report['A']['complete_input_reachable_with_current_tokenizer'] is False
    assert report['A']['current_runner_omits_surface'] is True
    assert not report['models_loaded'] and not report['targets_contacted']

def test_goal_does_not_count_evaluator_success_as_model_success():
    document=(ROOT/'docs/WEBSITE_HYBRID_COMPLETION_GOAL_V1.md').read_text(encoding='utf-8')
    for term in ['framework_gate','model_gate','effect_gate','recovery_gate','DeepSeek','MV3','PG384','PG588']:
        assert term in document
    assert '拟议验收协议（不是当前成绩）' in document
    assert '固定evaluator计划单列工程证据' in document
