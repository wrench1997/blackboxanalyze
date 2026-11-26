from app.audit_structured_report import project_structured_effect_assessment


def _suite():
    action_ids = {
        'candidate': ['c1', 'c2'], 'reference': ['r1', 'r2'],
        'negative': ['n1', 'n2'], 'ASK': ['a1'],
    }
    evidence = {
        lane: [str(index + 1).zfill(64) for index in range(offset, offset + len(ids))]
        for lane, ids, offset in (
            ('candidate', action_ids['candidate'], 0),
            ('reference', action_ids['reference'], 2),
            ('negative', action_ids['negative'], 4),
            ('ASK', action_ids['ASK'], 6),
        )
    }
    rows = []
    for lane in action_ids:
        for action_id, evidence_hash in zip(action_ids[lane], evidence[lane]):
            rows.append({'type': 'action_observed', 'payload': {
                'action_id': action_id,
                'evidence_sha256': evidence_hash,
                'receipt': {
                    'task_id': 'task-1', 'action_id': action_id,
                    'target_attestation': {'source_sha256': 'a' * 64},
                },
            }})
    oracle = {
        'status': 'confirmed_positive', 'oracle_suite_schema': 'matched_control_suite_v1',
        'effect_gate': 'passed', 'effect_type': 'dom_script_execution',
        'task_ids': ['task-1'], 'fresh_reset': True,
        'matched_negative_violation_count': 0,
        'confirmation_authority': 'independent_browser_oracle',
        'purpose': 'disposable_evaluator_only', 'model_detection_claim': False,
        'case_statuses': {'candidate': 'confirmed_positive', 'reference': 'confirmed_positive',
            'negative': 'matched_negative', 'ASK': 'not_evaluated'},
        'case_action_ids': action_ids, 'case_evidence_sha256': evidence,
    }
    analysis = {'source': {'captures': [{
        'capture_id': 'capture-1',
        'scripts': [{'source_sha256': 'a' * 64}],
        'surface_references': [{
            'script_path_shape': '/assets/app.js', 'source_sha256': 'a' * 64,
            'category': 'dom_markup_write', 'line': 7, 'column': 19,
        }],
    }]}}
    return rows, oracle, analysis


def test_report_projection_correlates_static_location_but_does_not_claim_flow_or_vulnerability():
    rows, oracle, analysis = _suite()
    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, oracle, rows, analysis)

    assert result['status'] == 'typed_effect_confirmed'
    assert result['scope'] == 'disposable_evaluator_only'
    assert result['vulnerability_finding_confirmed'] is False
    assert result['severity'] == {'status': 'not_assessed', 'value': None}
    assert result['affected_location']['status'] == 'static_surface_correlated_not_dataflow_proven'
    assert result['affected_location']['dataflow_proof'] == 'not_provided'
    assert result['affected_location']['candidates'] == [{
        'capture_id': 'capture-1', 'script_path_shape': '/assets/app.js',
        'source_sha256': 'a' * 64, 'surface': 'dom_markup_write', 'line': 7,
        'column': 19, 'relationship': 'exact_source_digest_static_surface_only',
    }]
    assert result['impact']['status'] == 'evaluator_only'
    assert result['root_cause']['status'] == 'not_established'
    assert result['remediation']['status'] == 'review_guidance'
    assert result['reproduction']['status'] == 'matched_suite_passed'
    assert len(result['reproduction']['evidence']['candidate']) == 2
    assert result['accuracy_evaluated'] is False


def test_report_projection_does_not_correlate_a_sink_from_different_source_bytes():
    rows, oracle, analysis = _suite()
    analysis['source']['captures'][0]['scripts'][0]['source_sha256'] = 'b' * 64
    analysis['source']['captures'][0]['surface_references'][0]['source_sha256'] = 'b' * 64
    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, oracle, rows, analysis)

    assert result['status'] == 'typed_effect_confirmed'
    assert result['affected_location']['status'] == 'not_correlated_to_oracle_source'
    assert result['affected_location']['candidates'] == []


def test_report_exposes_digest_bound_static_flow_candidate_without_promoting_it():
    rows, oracle, analysis = _suite()
    capture = analysis['source']['captures'][0]
    capture['source_sink_flow_paths'] = [{
        'script_path_shape': '/assets/app.js', 'source_sha256': 'a' * 64,
        'source_category': 'url_location', 'sink_category': 'dom_markup_write',
        'source_line': 4, 'source_column': 18, 'sink_line': 9, 'sink_column': 5,
        'relation': 'reaching_definition', 'reaching_definition_hops': 2,
        'sanitization': 'not_evaluated', 'control_flow': 'not_evaluated',
    }]

    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, oracle, rows, analysis)

    assert result['status'] == 'typed_effect_confirmed'
    assert result['vulnerability_finding_confirmed'] is False
    assert result['affected_location']['status'] == 'static_dataflow_candidate_correlated'
    assert result['affected_location']['dataflow_proof'] == 'static_candidate_path_only'
    assert result['affected_location']['dataflow_candidates'] == [{
        'capture_id': 'capture-1', 'script_path_shape': '/assets/app.js',
        'source_sha256': 'a' * 64, 'source_category': 'url_location',
        'sink_category': 'dom_markup_write', 'source_line': 4,
        'source_column': 18, 'sink_line': 9, 'sink_column': 5,
        'relation': 'reaching_definition', 'reaching_definition_hops': 2,
        'sanitization': 'not_evaluated', 'control_flow': 'not_evaluated',
        'relationship': 'static_same_script_same_function_candidate',
    }]
    assert '净化、控制流与运行时因果仍未评估' in result['root_cause']['summary']
    assert any('sanitizer safety' in item for item in result['limitations'])


def test_report_labels_resolved_fetch_response_flow_without_claiming_server_echo_or_vulnerability():
    rows, oracle, analysis = _suite()
    analysis['source']['captures'][0]['source_sink_flow_paths'] = [{
        'script_path_shape': '/assets/app.js', 'source_sha256': 'a' * 64,
        'source_category': 'http_response_json', 'sink_category': 'dom_markup_write',
        'source_line': 14, 'source_column': 23, 'sink_line': 5, 'sink_column': 8,
        'relation': 'resolved_call_parameter', 'reaching_definition_hops': 2,
        'sanitization': 'not_evaluated', 'control_flow': 'not_evaluated',
    }]

    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, oracle, rows, analysis)

    assert result['status'] == 'typed_effect_confirmed'
    assert result['vulnerability_finding_confirmed'] is False
    assert result['affected_location']['dataflow_candidates'][0]['relationship'] == \
        'static_same_script_resolved_call_candidate'
    assert 'HTTP 响应值经已解析函数参数流向 DOM 标记写入' in result['root_cause']['summary']
    assert '服务端是否回显用户输入' in result['root_cause']['summary']
    assert any('server-side response relation' in item for item in result['limitations'])


def test_static_prototype_mutation_path_is_reported_without_oracle_or_finding_claim():
    rows, _, analysis = _suite()
    capture = analysis['source']['captures'][0]
    capture['source_sink_flow_paths'] = [{
        'capture_id': 'capture-1', 'script_path_shape': '/assets/app.js',
        'source_sha256': 'a' * 64, 'source_category': 'http_response_json',
        'sink_category': 'prototype_set_operation', 'source_line': 12,
        'source_column': 18, 'sink_line': 20, 'sink_column': 7,
        'relation': 'resolved_call_parameter', 'reaching_definition_hops': 2,
        'sanitization': 'not_evaluated', 'control_flow': 'not_evaluated',
    }]

    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, None, rows, analysis)

    assert result['status'] == 'not_evaluated'
    assert result['vulnerability_finding_confirmed'] is False
    assert result['typed_effect'] == {'status': 'not_evaluated', 'type': None}
    assert result['static_source_candidates'] == [{
        'capture_id': 'capture-1', 'script_path_shape': '/assets/app.js',
        'source_sha256': 'a' * 64, 'source_category': 'http_response_json',
        'sink_category': 'prototype_set_operation', 'source_line': 12,
        'source_column': 18, 'sink_line': 20, 'sink_column': 7,
        'relation': 'resolved_call_parameter', 'reaching_definition_hops': 2,
        'sanitization': 'not_evaluated', 'control_flow': 'not_evaluated',
        'relationship': 'static_same_script_resolved_call_candidate',
        'status': 'static_candidate_only', 'runtime_effect': 'not_evaluated',
        'finding_claim': False,
    }]
    assert any('prototype-member/setPrototypeOf' in item for item in result['limitations'])
    assert 'payload' not in str(result).lower()


def test_static_source_candidate_must_match_script_digest_in_its_own_capture():
    _, _, analysis = _suite()
    capture = analysis['source']['captures'][0]
    capture['source_sink_flow_paths'] = [{
        'capture_id': 'capture-1', 'script_path_shape': '/assets/app.js',
        'source_sha256': 'b' * 64, 'source_category': 'dom_input_value',
        'sink_category': 'prototype_member_write', 'source_line': 4,
        'source_column': 9, 'sink_line': 8, 'sink_column': 3,
        'relation': 'reaching_definition', 'reaching_definition_hops': 1,
        'sanitization': 'not_evaluated', 'control_flow': 'not_evaluated',
    }]

    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, None, [], analysis)

    assert result['static_source_candidates'] == []


def test_dom_matched_suite_cannot_confirm_an_unregistered_prototype_effect():
    rows, oracle, analysis = _suite()
    oracle['effect_type'] = 'prototype_pollution'

    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, oracle, rows, analysis)

    assert result['status'] == 'unsupported_effect_type'
    assert result['vulnerability_finding_confirmed'] is False
    assert result['typed_effect']['status'] == 'not_evaluated'


def test_report_projection_keeps_single_lane_positive_as_candidate():
    rows, oracle, analysis = _suite()
    oracle = {
        'status': 'confirmed_positive', 'effect_type': 'dom_script_execution',
        'evidence_sha256': [rows[0]['payload']['evidence_sha256']],
    }
    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, oracle, rows, analysis)

    assert result['status'] == 'candidate'
    assert result['scope'] == 'task_lane_observation'
    assert result['vulnerability_finding_confirmed'] is False
    assert result['reproduction']['status'] == 'incomplete_or_unmatched'
    assert result['affected_location']['status'] == 'static_surface_correlated_not_dataflow_proven'


def test_report_projection_stays_empty_of_finding_claim_without_oracle():
    result = project_structured_effect_assessment(
        {'target_origin': 'http://127.0.0.1:18761'}, None, [], {'source': {'captures': []}})

    assert result['schema'] == 'bba-structured-effect-assessment-v1'
    assert result['status'] == 'not_evaluated'
    assert result['vulnerability_finding_confirmed'] is False
    assert result['severity']['status'] == 'not_assessed'
    assert result['affected_location']['candidates'] == []
