from scripts.run_desktop_task_bound_suite_e2e import (
    _deepseek_evidence_summary,
    _deepseek_plan_tool_route,
)


def test_failed_plan_is_reported_as_attempted_not_invoked_or_completed():
    summary = _deepseek_evidence_summary([
        {'type': 'deepseek_agent_plan_requested', 'payload': {'request_sha256': 'a' * 64}},
        {'type': 'deepseek_agent_plan_failed', 'payload': {
            'error_class': 'deepseek_http_error',
            'failure_metadata': {
                'failure_category': 'connection_error',
                'bridge_http_status': 502,
                'upstream_http_status': None,
                'message': 'PROVIDER_BODY_SECRET',
            },
        }},
    ])

    assert summary == {
        'task_bound_plan_attempted': True,
        'valid_plan_receipt_completed': False,
        'read_only_tool_receipt_completed': False,
        'plan_failure_class': 'deepseek_http_error',
        'plan_failure_metadata': {
            'failure_category': 'connection_error',
            'bridge_http_status': 502,
            'upstream_http_status': None,
        },
    }
    assert 'PROVIDER_BODY_SECRET' not in repr(summary)


def test_completed_plan_and_tool_are_separate_task_bound_receipts():
    summary = _deepseek_evidence_summary([
        {'type': 'deepseek_agent_plan_requested', 'payload': {}},
        {'type': 'deepseek_agent_plan_completed', 'payload': {'decision': 'call_tool'}},
        {'type': 'deepseek_agent_tool_completed', 'payload': {'tool_name': 'inspect_http_history'}},
    ])
    assert summary == {
        'task_bound_plan_attempted': True,
        'valid_plan_receipt_completed': True,
        'read_only_tool_receipt_completed': True,
        'plan_failure_class': None,
        'plan_failure_metadata': None,
    }


def test_untrusted_failure_fields_are_dropped_from_e2e_summary():
    summary = _deepseek_evidence_summary([
        {'type': 'deepseek_agent_plan_requested', 'payload': {}},
        {'type': 'deepseek_agent_plan_failed', 'payload': {
            'error_class': 'PROMPT_SECRET',
            'failure_metadata': {
                'failure_category': ['not', 'hashable'],
                'bridge_http_status': True,
                'upstream_http_status': 9999,
            },
        }},
    ])
    assert summary['task_bound_plan_attempted'] is True
    assert summary['valid_plan_receipt_completed'] is False
    assert summary['plan_failure_class'] is None
    assert summary['plan_failure_metadata'] is None


def test_valid_answer_or_ask_does_not_force_a_redundant_tool_call():
    assert _deepseek_plan_tool_route({
        'decision': 'answer', 'tool': None, 'message': '基于摘要回答。',
    }) == 'not_requested'
    assert _deepseek_plan_tool_route({
        'decision': 'ask', 'tool': None, 'message': '需要补充授权。',
    }) == 'not_requested'


def test_only_real_http_history_adapter_can_produce_completed_tool_receipt():
    assert _deepseek_plan_tool_route({
        'decision': 'call_tool', 'tool': 'inspect_http_history', 'message': '读取摘要。',
    }) == 'execute_inspect_http_history'
    assert _deepseek_plan_tool_route({
        'decision': 'call_tool', 'tool': 'analyze_current_page', 'message': '分析页面。',
    }) == 'adapter_unavailable'
    assert _deepseek_plan_tool_route({
        'decision': 'call_tool', 'tool': 'other', 'message': '未知工具。',
    }) == 'invalid_plan'
