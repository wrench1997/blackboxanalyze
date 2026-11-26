import hashlib
import base64
import json
import time
from types import MappingProxyType

import pytest

from app.repository_evidence_projection import (project_repository_evidence, project_repository_graph,
    project_route_candidate_scope_associations, project_business_contract_path_associations,
    prove_latest_source_event_window, query_repository_candidate_page)
from app.repository_whitebox import analyze_selection, validate_selection
from app.joined_evidence_binding import (ATTESTATION_EVENT, TRUST_KEYS_ENV, canonical_json,
    graph_binding_projection, project_joined_evidence_binding, trusted_key_store)


TASK = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'
OTHER = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb'
SELECTION = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc'
AUTHORIZATION_ID = 'eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee'
FILES = [
    {'path': 'private/controller.py', 'source': 'SECRET_SOURCE_MARKER'},
    {'path': 'private/service.py', 'source': 'SECRET_OTHER_MARKER'},
]


def receipt(task_id=TASK, files=FILES):
    binding, _ = validate_selection(task_id, SELECTION, files)
    source_path, sink_path = files[0]['path'], files[1]['path']
    missing = ['legacy_reverse_trace_has_no_ordered_relation_path']
    hint_body = {'selection_sha256': binding['selection_sha256'], 'source_file': source_path,
        'source_line': 1, 'sink_file': sink_path, 'sink_line': 1,
        'state': 'incomplete', 'missing_evidence': missing}
    file_rows = [{
        'file_path': row['path'], 'file_sha256': binding['files'][index]['sha256'],
        'language': 'py', 'adapter': 'python_ast_cpg', 'state': 'parsed', 'diagnostic_codes': [],
        'bytes': len(row['source'].encode('utf-8')), 'line_count': len(row['source'].splitlines()),
        'node_count': 0, 'node_type_counts': {}, 'edge_count': 0, 'edge_type_counts': {},
        'source_count': 0, 'sink_count': 0, 'guard_count': 0,
        'unresolved_call_count': 0, 'ambiguous_call_count': 0,
        'source_sink_catalog': 'heuristic_pattern_catalog',
    } for index, row in enumerate(files)]
    return {
        'schema': 'bba-repository-whitebox-candidate-v2',
        'status': 'static_candidate_analysis', 'binding': binding,
        'finding_authority': False, 'accuracy_evaluated': False,
        'coverage': {'schema': 'bba-repository-analysis-coverage-v1', 'state': 'partial',
            'files_total': 2, 'files_parsed': 2, 'files_partial': 0, 'files_failed': 0, 'files_unsupported': 0,
            'source_sink_catalog': 'heuristic_pattern_catalog_not_exhaustive',
            'path_semantics': 'directed_dfg_param_return_edges_only',
            'guard_semantics': 'control_dependencies_and_cfg_dominators_listed_not_semantically_evaluated',
            'cross_file_bindings': 'exact_for_supported_import_bindings_only',
            'cross_file_calls_incomplete': 0, 'cross_file_calls_omitted': 0,
            'evidence_paths_omitted': 0, 'path_hop_limit': 24,
            'path_search_truncated': False, 'pair_search_truncated': False},
        'independent_oracle': 'not_evaluated',
        'graph': {'files_analyzed': 2, 'nodes': 0, 'call_edges': 0, 'sources': 0, 'sinks': 0, 'guards': 0},
        'file_coverage': file_rows, 'cross_file_call_bindings': [],
        'taint_paths': [{'source_file': source_path, 'source_line': 1,
                         'sink_file': sink_path, 'sink_line': 1, 'classification': 'static_candidate',
                         'evidence_kind': 'legacy_reverse_hint', 'evidence_state': 'incomplete',
                         'evidence_hash': hashlib.sha256(json.dumps(hint_body, sort_keys=True,
                             ensure_ascii=False, separators=(',', ':')).encode()).hexdigest(),
                         'path_nodes': [], 'ordered_relations': [], 'guard_coverage': 'not_evaluated',
                         'guard_relations': [], 'missing_evidence': missing}],
        'evidence_path_count': 0, 'complete_path_count': 0, 'incomplete_path_count': 0,
        'incomplete_hint_count': 1,
        'logic_candidates': [{'rule_id': 'SEC-LOGIC-003', 'entry_file': files[0]['path'],
                              'entry_function': 'PRIVATE_FUNCTION', 'sink_file': files[1]['path'],
                              'sink_function': 'PRIVATE_SINK', 'classification': 'static_candidate',
                              'evidence_state': 'incomplete',
                              'missing_evidence': ['heuristic_rule_trace_not_directed_dataflow_path']}],
        'taint_paths_omitted': 0, 'logic_candidates_omitted': 0,
        'source_authorization': {
            'schema': 'bba-repository-source-authorization-v1',
            'authorization_id': AUTHORIZATION_ID, 'task_id': task_id,
            'selection_id': binding['selection_id'], 'selection_sha256': binding['selection_sha256'],
            'file_count': len(binding['files']), 'confirmed': True,
            'scope': 'local_static_analysis', 'source_retention': 'transient_worker_only',
            'confirmation_surface': 'native_main_dialog',
            'attestation': 'desktop_confirmation_claim_not_cryptographic',
        },
    }


def event(payload, seq=2, task_id=TASK):
    return {'task_id': task_id, 'sequence': seq, 'type': 'repository_source_analysis', 'payload': payload}


def test_projection_is_bound_bounded_and_excludes_source_names_and_answers():
    task = {'id': TASK, 'revision': 2}
    projected = project_repository_evidence(task, [event(receipt())])
    assert projected['state'] == 'static_candidates'
    assert projected['selected_file_count'] == 2
    assert [row['kind'] for row in projected['candidate_refs']] == ['taint_path', 'logic_rule']
    assert projected['candidate_refs'][0]['source_line'] == 1
    assert projected['candidate_refs'][0]['origin_semantics'] == 'unverified_heuristic'
    assert projected['candidate_refs'][0]['ordered_dataflow'] == 'not_proven'
    assert projected['candidate_refs'][1]['source_line'] is None
    assert projected['deployment_binding'] == projected['website_association'] == 'not_established'
    assert projected['source_authorization'] == 'native_confirmation_recorded_unverified'
    assert projected['worker_isolation'] == 'not_attested'
    assert projected['finding_authority'] is False and projected['accuracy_evaluated'] is False
    encoded = json.dumps(projected)
    for secret in ('SECRET_SOURCE_MARKER', 'private/', 'PRIVATE_FUNCTION', 'PRIVATE_SINK', 'SEC-LOGIC-003'):
        assert secret not in encoded
    assert projected == project_repository_evidence(task, [event(receipt())])


def test_business_contract_candidate_projection_is_snapshot_bound_and_deidentified():
    body = receipt()
    body['schema'] = 'bba-repository-whitebox-candidate-v3'
    missing = ['independent_oracle_not_evaluated', 'static_contract_engine_not_independently_validated']
    spans = []
    for index, row in enumerate(body['binding']['files']):
        file_ref = hashlib.sha256(json.dumps(
            [TASK, body['binding']['selection_sha256'], row['path'], row['sha256']],
            ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
        spans.append({'file_ref': file_ref, 'file_path': row['path'],
            'start_line': 1, 'end_line': 1, 'index': index})
    evidence = {'schema': 'bba-business-contract-source-evidence-v1',
        'state': 'static_candidates_only_not_evaluated', 'candidate_count': 1,
        'candidates_omitted': 0, 'candidates': [{
            'classification': 'static_candidate', 'evidence_state': 'incomplete',
            'evidence_kind': 'cross_file_business_contract_span_set',
            'evidence_spans': spans, 'missing_evidence': missing,
            'evidence_hash': hashlib.sha256(json.dumps({
                'task_id': TASK, 'selection_sha256': body['binding']['selection_sha256'],
                'classification': 'static_candidate', 'evidence_state': 'incomplete',
                'evidence_kind': 'cross_file_business_contract_span_set',
                'evidence_spans': spans, 'missing_evidence': missing,
            }, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest(),
        }]}
    body['business_contract_evidence'] = evidence
    projected = project_repository_evidence({'id': TASK, 'revision': 2}, [event(body)])
    assert projected['state'] == 'static_candidates'
    assert projected['business_contract_analysis'] == 'static_candidates_only_not_evaluated'
    assert projected['business_contract_candidate_count'] == 1
    candidate = next(row for row in projected['candidate_refs'] if row['kind'] == 'business_contract')
    assert candidate['origin_semantics'] == 'unverified_static_contract_engine'
    assert candidate['evidence_state'] == 'incomplete'
    assert candidate['ordered_dataflow'] == 'not_proven'
    assert candidate['coordinate_binding'] == 'unordered_evidence_span_set'
    assert not {'source_file_ref', 'sink_file_ref', 'source_line', 'sink_line'} & set(candidate)
    assert projected['business_contract_path_associations']['state'] == 'no_coordinate_overlap_in_scanned_candidates'
    assert len(candidate['evidence_span_refs']) == 2
    assert projected['candidate_refs_omitted_by_kind'] == {
        'taint_path': 0, 'logic_rule': 0, 'business_contract': 0}
    encoded = json.dumps(projected)
    for secret in ('SECRET_SOURCE_MARKER', 'private/', 'proved_violation', 'SEC-CONTRACT-'):
        assert secret not in encoded
    graph = project_repository_graph({'id': TASK, 'revision': 2}, [event(body)])
    candidate_id = 'repository-candidate:' + candidate['candidate_ref']
    candidate_node = next(row for row in graph['nodes'] if row['id'] == candidate_id)
    assert candidate_node['coordinate_binding'] == 'unordered_evidence_span_set'
    business_edges = [row for row in graph['edges'] if row['source'] == candidate_id]
    assert len(business_edges) == 2
    assert all(row['relation'] == 'CANDIDATE_EVIDENCE_SPAN_FILE' for row in business_edges)
    assert all({'span_index', 'start_line', 'end_line'} <= set(row) for row in business_edges)
    assert not any(row['relation'] in {'CANDIDATE_EVIDENCE_START_FILE', 'CANDIDATE_EVIDENCE_END_FILE',
        'CANDIDATE_REPORTED_ORIGIN_FILE', 'CANDIDATE_SINK_FILE'} for row in business_edges)
    stale = project_repository_evidence({'id': TASK, 'revision': 1}, [event(body)])
    assert stale['state'] == 'not_observed' and stale['candidate_refs'] == []


def test_business_coordinate_overlap_is_exact_orderless_and_snapshot_scoped(monkeypatch):
    import app.repository_evidence_projection as projection

    file_a, file_b, file_other = '1' * 64, '2' * 64, '3' * 64
    contract_ref, path_ref, miss_ref = '4' * 64, '5' * 64, '6' * 64
    contract_evidence, path_evidence = '7' * 64, '8' * 64
    snapshot_binding = {'task_id': TASK, 'selection_sha256': '9' * 64,
        'source_event_sequence': 3}
    snapshot = {
        'schema': 'bba-repository-evidence-projection-v1', 'state': 'static_candidates',
        'task_id': TASK, 'task_revision': 12, 'selection_sha256': '9' * 64,
        'source_event_sequence': 3, 'latest_source_event_coverage': 'proven',
        'event_window_complete': True,
        'business_contract_analysis': 'static_candidates_only_not_evaluated',
        'business_contract_candidate_omitted': 0, 'candidate_refs_omitted': 0,
        'analysis_candidates_omitted': 0,
        'candidate_refs': [
            {'candidate_ref': contract_ref, 'kind': 'business_contract',
                'snapshot_binding': snapshot_binding,
                'origin_semantics': 'unverified_static_contract_engine', 'evidence_state': 'incomplete',
                'ordered_dataflow': 'not_proven', 'guard_coverage': 'not_evaluated',
                'coordinate_binding': 'unordered_evidence_span_set',
                'evidence_ref': contract_evidence,
                'evidence_span_refs': [
                    {'file_ref': file_a, 'start_line': 20, 'end_line': 22},
                    {'file_ref': file_b, 'start_line': 40, 'end_line': 40},
                ]},
            {'candidate_ref': path_ref, 'kind': 'taint_path',
                'snapshot_binding': snapshot_binding,
                'origin_semantics': 'unverified_heuristic', 'evidence_state': 'complete',
                'ordered_dataflow': 'ordered_directed_cpg_path',
                'guard_coverage': 'not_evaluated', 'source_scope_depth': 1, 'sink_scope_depth': 1,
                'evidence_ref': path_evidence, 'source_file_ref': file_a, 'source_line': 21,
                'sink_file_ref': file_b, 'sink_line': 40},
            {'candidate_ref': miss_ref, 'kind': 'taint_path',
                'snapshot_binding': snapshot_binding,
                'origin_semantics': 'unverified_heuristic', 'evidence_state': 'complete',
                'ordered_dataflow': 'ordered_directed_cpg_path',
                'guard_coverage': 'not_evaluated', 'source_scope_depth': 1, 'sink_scope_depth': 1,
                'evidence_ref': 'a' * 64, 'source_file_ref': file_other, 'source_line': 21,
                'sink_file_ref': file_b, 'sink_line': 41},
        ],
    }
    associations = project_business_contract_path_associations(snapshot)
    assert associations['state'] == 'observed_coordinate_overlaps'
    assert associations['association_count'] == 1
    match = associations['associations'][0]
    assert match['business_contract_candidate_ref'] == contract_ref
    assert match['path_candidate_ref'] == path_ref
    assert match['relation'] == 'SAME_SNAPSHOT_COORDINATE_OVERLAP'
    assert match['coordinate_matches'] == [
        {'span_index': 0, 'endpoint_role': 'source_endpoint', 'line': 21},
        {'span_index': 1, 'endpoint_role': 'sink_endpoint', 'line': 40},
    ]
    assert match['semantic_dataflow_relation'] == 'not_established'
    assert match['runtime_reachability'] == 'not_established'
    assert match['supporting_evidence_refs'] == [contract_evidence, path_evidence]
    assert match['task_id'] == TASK and match['task_revision'] == 12
    assert match['selection_sha256'] == snapshot['selection_sha256']
    assert associations['finding_authority'] is False

    disjoint = {**snapshot, 'candidate_refs': [
        snapshot['candidate_refs'][0],
        {**snapshot['candidate_refs'][1], 'source_file_ref': file_other, 'source_line': 19,
            'sink_line': 41},
    ]}
    assert project_business_contract_path_associations(disjoint)['state'] == \
        'no_coordinate_overlap_in_scanned_candidates'

    incomplete = {**snapshot, 'latest_source_event_coverage': 'not_proven'}
    assert project_business_contract_path_associations(incomplete)['state'] == 'incomplete'
    cross_selection = {**snapshot, 'candidate_refs': [
        snapshot['candidate_refs'][0],
        {**snapshot['candidate_refs'][1], 'snapshot_binding': {
            **snapshot_binding, 'selection_sha256': '0' * 64}},
    ]}
    assert project_business_contract_path_associations(cross_selection)['state'] == 'incomplete'

    snapshot['business_contract_path_associations'] = associations
    snapshot['source_authorization'] = 'native_confirmation_recorded_unverified'
    snapshot['repository_root_binding'] = {'state': 'not_provided'}
    snapshot['worker_isolation'] = 'not_attested'
    snapshot['route_inventory'] = projection.route_analysis.public_route_inventory(None)
    snapshot['selected_file_count'] = 2
    snapshot['coverage'] = 'partial'
    monkeypatch.setattr(projection, 'project_repository_evidence', lambda *args, **kwargs: snapshot)
    graph = project_repository_graph({'id': TASK, 'revision': 12}, [])
    relation_edges = [edge for edge in graph['edges']
        if edge['relation'] == 'SAME_SNAPSHOT_COORDINATE_OVERLAP']
    assert len(relation_edges) == 1
    edge = relation_edges[0]
    assert edge['source'] == 'repository-candidate:' + contract_ref
    assert edge['target'] == 'repository-candidate:' + path_ref
    assert edge['supporting_evidence_refs'] == [contract_evidence, path_evidence]
    assert edge['semantic_dataflow_relation'] == edge['runtime_reachability'] == 'not_established'


@pytest.mark.parametrize('truncation', ['candidate', 'route', 'association_output'])
def test_route_scope_matches_remain_partial_when_any_scan_or_output_is_truncated(truncation):
    from app import repository_route_analysis as route_analysis

    route_file = '1' * 64
    route = {'state': 'static_candidate', 'registration_state': 'direct_fastapi_app_decorator',
        'route_ref': '2' * 64, 'handler_ref': '3' * 64, 'cpg_file_ref': route_file,
        'handler_line': 10, 'handler_end_line': 30}
    count = 65 if truncation == 'association_output' else 1
    candidates = [{'candidate_ref': f'{i + 10:064x}', 'kind': 'taint_path',
        'ordered_dataflow': 'ordered_directed_cpg_path', 'source_file_ref': route_file,
        'source_line': 15, 'source_scope_depth': 1, 'sink_file_ref': route_file,
        'sink_line': 25, 'sink_scope_depth': 1} for i in range(count)]
    repository = {'state': 'static_candidates', 'candidate_refs': candidates,
        'candidate_refs_omitted': 1 if truncation == 'candidate' else 0,
        'analysis_candidates_omitted': 0,
        'route_inventory': {'schema': route_analysis.SCHEMA,
            'routes': [route], 'routes_omitted': 1 if truncation == 'route' else 0}}
    result = project_route_candidate_scope_associations(repository)
    assert result['state'] == 'partial'
    assert result['association_count'] == count
    if truncation == 'association_output':
        assert result['association_output_truncated'] is True
        assert result['associations_omitted'] == 1
        assert len(result['associations']) == 64
    elif truncation == 'candidate':
        assert result['candidate_lookup_truncated'] is True
        assert result['association_count'] == 1
    else:
        assert result['route_inventory_truncated'] is True
        assert result['association_count'] == 1


def test_latest_source_event_window_requires_contiguous_task_revision_tail():
    limit = 500
    task = {'id': TASK, 'revision': 503}
    rows = [{'task_id': TASK, 'sequence': sequence, 'type': 'task_event'}
        for sequence in range(4, 504)]
    coverage = prove_latest_source_event_window(task, rows, window_limit=limit)
    assert coverage['state'] == 'proven'
    assert coverage['event_window_complete'] is False
    assert coverage['latest_source_event_coverage_proven'] is True

    missing_latest = [row for row in rows if row['sequence'] != task['revision']]
    assert prove_latest_source_event_window(task, missing_latest,
        window_limit=limit)['latest_source_event_coverage_proven'] is False
    cross_task = [*rows[:-1], {'task_id': OTHER, 'sequence': task['revision'], 'type': 'task_event'}]
    assert prove_latest_source_event_window(task, cross_task,
        window_limit=limit)['state'] == 'unproven'
    duplicate = [*rows, dict(rows[-1])]
    assert prove_latest_source_event_window(task, duplicate,
        window_limit=limit)['state'] == 'unproven'


def test_real_worker_receipt_can_be_projected_without_source():
    result = analyze_selection(TASK, SELECTION, FILES, timeout=30)
    assert result['status'] == 'static_candidate_analysis'
    binding = result['binding']
    result['source_authorization'] = receipt()['source_authorization']
    projected = project_repository_evidence({'id': TASK, 'revision': 2}, [event(result)])
    assert projected['state'] == 'static_candidates'
    assert projected['coverage'] == 'partial'
    assert projected['ordered_evidence_path_count'] == result['evidence_path_count']
    assert projected['incomplete_hint_count'] == result['incomplete_hint_count']
    assert 'SECRET_SOURCE_MARKER' not in json.dumps(projected)
    assert 'private/' not in json.dumps(projected)


def test_guard_structure_summary_survives_projection_without_claiming_mitigation():
    files = [
        {'path': 'src/controller.py', 'source':
            'def run(request):\n    if request:\n        return db.execute(request)\n    return None\n'},
        {'path': 'src/other.py', 'source': 'def noop():\n    return 1\n'},
    ]
    result = analyze_selection(TASK, SELECTION, files, timeout=30)
    assert result['status'] == 'static_candidate_analysis'
    result['source_authorization'] = {
        'schema': 'bba-repository-source-authorization-v1',
        'authorization_id': AUTHORIZATION_ID, 'task_id': TASK,
        'selection_id': result['binding']['selection_id'],
        'selection_sha256': result['binding']['selection_sha256'],
        'file_count': len(result['binding']['files']), 'confirmed': True,
        'scope': 'local_static_analysis', 'source_retention': 'transient_worker_only',
        'confirmation_surface': 'native_main_dialog',
        'attestation': 'desktop_confirmation_claim_not_cryptographic',
    }
    projected = project_repository_evidence({'id': TASK, 'revision': 2}, [event(result)])
    candidate = next(row for row in projected['candidate_refs'] if row['kind'] == 'taint_path')
    assert candidate['guard_structure']['mitigation_assessment'] == 'not_evaluated'
    assert candidate['guard_structure']['path_definition_relations']['shared_definition'] > 0
    assert 'src/' not in json.dumps(projected)


def test_missing_truncated_and_cross_task_sources_remain_distinct():
    task = {'id': TASK, 'revision': 10}
    assert project_repository_evidence(task, [])['state'] == 'not_observed'
    truncated = project_repository_evidence(task, [], window_complete=False)
    assert truncated['state'] == 'unknown_window_truncated' and truncated['event_window_complete'] is False
    unproven_source = project_repository_evidence(task, [event(receipt())], window_complete=False)
    assert unproven_source['state'] == 'incomplete'
    assert unproven_source['reason'] == 'event_window_latest_source_unproven'
    assert project_repository_evidence(task, [event(receipt(OTHER), task_id=OTHER)])['state'] == 'not_observed'
    assert project_repository_evidence({'id': TASK, 'revision': 1}, [event(receipt())])['state'] == 'not_observed'


def test_complete_event_tail_proves_latest_source_without_claiming_full_history():
    from app.repository_evidence_projection import project_repository_evidence

    task = {'id': TASK, 'revision': 503}
    rows = [{'task_id': TASK, 'sequence': sequence, 'type': 'task_transition', 'payload': {}}
        for sequence in range(4, 503)]
    rows.append(event(receipt(), seq=503))
    coverage = prove_latest_source_event_window(task, rows, window_limit=500)
    assert coverage['latest_source_event_coverage_proven'] is True
    assert coverage['event_window_complete'] is False
    projected = project_repository_evidence(task, rows,
        window_complete=coverage['event_window_complete'],
        event_window_limit=500)
    assert projected['state'] == 'static_candidates'
    assert projected['latest_source_event_coverage'] == 'proven'
    assert projected['event_window_complete'] is False


def test_newest_incomplete_or_tampered_result_cannot_reuse_old_candidate():
    good = receipt()
    incomplete = {'status': 'incomplete', 'reason': 'analysis_worker_timeout', 'binding': good['binding'],
                  'source_authorization': good['source_authorization']}
    result = project_repository_evidence({'id': TASK, 'revision': 3}, [event(good), event(incomplete, 3)])
    assert result['state'] == 'incomplete' and result['reason'] == 'analysis_worker_timeout'
    assert result['candidate_refs'] == []
    bad = receipt()
    bad['binding']['selection_sha256'] = '0' * 64
    assert project_repository_evidence({'id': TASK, 'revision': 2}, [event(bad)])['reason'] == 'invalid_source_binding'
    bad = receipt()
    bad['finding_authority'] = True
    assert project_repository_evidence({'id': TASK, 'revision': 2}, [event(bad)])['reason'] == 'invalid_analysis_receipt'
    bad = receipt()
    bad['logic_candidates'][0]['entry_function'] = '\ud800'
    assert project_repository_evidence({'id': TASK, 'revision': 2}, [event(bad)])['reason'] == 'invalid_analysis_receipt'
    assert project_repository_evidence({'id': TASK, 'revision': 2}, [event(good), event(good)])['reason'] == 'ambiguous_source_event'


def test_candidates_have_explicit_limit_and_omissions():
    body = receipt()
    body['taint_paths'] *= 40
    body['incomplete_hint_count'] = 40
    body['taint_paths_omitted'] = 3
    body['coverage']['evidence_paths_omitted'] = 3
    body['logic_candidates_omitted'] = 2
    result = project_repository_evidence({'id': TASK, 'revision': 2}, [event(body)])
    assert len(result['candidate_refs']) == 32
    assert result['candidate_refs_omitted'] == 9
    assert result['candidate_refs_omitted_by_kind'] == {'taint_path': 9, 'logic_rule': 0}
    assert any(row['kind'] == 'logic_rule' for row in result['candidate_refs'])
    assert result['analysis_candidates_omitted'] == 5
    assert len({row['candidate_ref'] for row in result['candidate_refs']}) == 32
    assert result['candidate_lookup_available'] is True
    page = query_repository_candidate_page({'id': TASK, 'revision': 2}, [event(body)],
        selection_sha256=body['binding']['selection_sha256'], offset=32)
    assert page['returned_count'] == 8 and page['candidate_count'] == 41 and page['has_more'] is True
    assert page['candidate_refs'][0]['kind'] == 'taint_path'
    assert 'private/' not in json.dumps(page) and 'PRIVATE_FUNCTION' not in json.dumps(page)
    with pytest.raises(ValueError, match='source_candidates_stale_or_unavailable'):
        query_repository_candidate_page({'id': TASK, 'revision': 2}, [event(body)],
            selection_sha256='0' * 64, offset=32)


def test_invalid_input_does_not_become_absence():
    with pytest.raises(ValueError):
        project_repository_evidence({'id': TASK, 'revision': 2}, [], window_complete=1)
    bad = event(receipt(), seq=True)
    assert project_repository_evidence({'id': TASK, 'revision': 2}, [bad])['reason'] == 'invalid_event_sequence'


def test_database_mapping_rows_are_supported_and_unbounded_lines_fail_closed():
    task = MappingProxyType({'id': TASK, 'revision': 2})
    row = MappingProxyType(event(receipt()))
    assert project_repository_evidence(task, [row])['state'] == 'static_candidates'
    body = receipt()
    body['taint_paths'][0]['source_line'] = 1_000_001
    result = project_repository_evidence(task, [event(body)])
    assert result['state'] == 'incomplete' and result['reason'] == 'invalid_analysis_receipt'
    assert result['candidate_refs'] == []


def test_source_graph_does_not_infer_a_connection_to_website_observations():
    task = {'id': TASK, 'revision': 3}
    browser = {'task_id': TASK, 'sequence': 3, 'type': 'browser_observation_batch',
               'payload': {'observations': [{'path': '/private/controller.py'}]}}
    graph = project_repository_graph(task, [event(receipt()), browser])
    assert graph['deployment_binding'] == graph['website_association'] == 'not_established'
    assert {row['type'] for row in graph['nodes']} == {
        'RepositorySnapshot', 'RepositoryFileRef', 'RepositoryCandidate'}
    assert {row['relation'] for row in graph['edges']} == {
        'SELECTED_REPOSITORY_SNAPSHOT', 'HAS_STATIC_CANDIDATE',
        'CANDIDATE_REPORTED_ORIGIN_FILE', 'CANDIDATE_SINK_FILE'}
    assert all(row['event_sequence'] == 2 for row in graph['edges'])
    assert '/private/controller.py' not in json.dumps(graph)


def test_graph_preserves_incomplete_snapshot_and_changes_candidate_refs_on_source_revision():
    body = receipt()
    incomplete = {'status': 'incomplete', 'reason': 'analysis_worker_timeout', 'binding': body['binding']}
    incomplete['source_authorization'] = body['source_authorization']
    graph = project_repository_graph({'id': TASK, 'revision': 2}, [event(incomplete)])
    assert graph['state'] == 'incomplete'
    assert [row['type'] for row in graph['nodes']] == ['RepositorySnapshot']
    assert graph['candidate_refs_omitted'] is None and graph['analysis_candidates_omitted'] is None
    changed = receipt(files=[dict(FILES[0], source=FILES[0]['source'] + 'changed'), FILES[1]])
    old_ref = project_repository_evidence({'id': TASK, 'revision': 2}, [event(body)])['candidate_refs'][0]['candidate_ref']
    new_ref = project_repository_evidence({'id': TASK, 'revision': 2}, [event(changed)])['candidate_refs'][0]['candidate_ref']
    assert old_ref != new_ref
    rerun_ref = project_repository_evidence({'id': TASK, 'revision': 3}, [event(body, 3)])['candidate_refs'][0]['candidate_ref']
    assert old_ref != rerun_ref


def test_real_task_store_keeps_source_and_website_observation_separate():
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from app.audit_task_store import AuditTaskStore, metadata

    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    try:
        task = store.create('http://127.0.0.1:19793')
        store.record_repository_source(task['id'], SELECTION, FILES, source_authorization={
            'authorization_id': AUTHORIZATION_ID, 'confirmed': True,
            'confirmation_surface': 'native_main_dialog'})
        store.record_browser_observations(task['id'], 'dddddddd-dddd-4ddd-8ddd-dddddddddddd', [{
            'kind': 'request', 'method': 'GET', 'path': '/private/controller.py',
            'query_keys': [], 'resource_type': 'xhr', 'status': 200,
        }])
        fresh = store.get(task['id'])
        rows = store.event_list(task['id'], 0, 100)
        graph = project_repository_graph(fresh, rows)
        assert graph['state'] == 'static_candidates'
        assert graph['website_association'] == graph['deployment_binding'] == 'not_established'
        assert not any('REQUEST' in edge['relation'] for edge in graph['edges'])
        assert 'private/' not in json.dumps(graph)
        assert project_repository_graph(AuditTaskStore(engine).get(task['id']), rows) == graph
        combined = store.browser_target_graph(task['id'])
        assert {'Task', 'Request', 'RepositorySnapshot'} <= {row['type'] for row in combined['nodes']}
        request_ids = {row['id'] for row in combined['nodes'] if row['type'] == 'Request'}
        assert not any(edge['target'] in request_ids and edge['source'].startswith('repository-')
                       for edge in combined['edges'])
        assert combined['repository_evidence']['deployment_binding'] == 'not_established'
        report = store.report(task['id'])
        repository = report['analysis_evidence']['repository']
        assert repository['state'] == 'static_candidates'
        assert report['verdict']['status'] == 'not_evaluated'
        from app.deepseek_task_chat import build_task_context, _request_payload
        from app.deepseek_task_planner import _payload
        context = build_task_context(store, fresh)
        assert context['repository_evidence']['selection_sha256'] == repository['selection_sha256']
        assert context['repository_evidence']['candidate_lookup_available'] is False
        assert context['repository_evidence']['source_authorization'] == 'native_confirmation_recorded_unverified'
        association = context['cross_surface_association']
        assert association['schema'] == 'bba-cross-surface-association-v1'
        assert association['task_revision'] == fresh['revision']
        assert association['relation_state'] == 'same_task_co_presence_only'
        assert association['repository_source_event_sequence'] == repository['source_event_sequence']
        assert association['http_observation_count'] == 1
        assert association['established_relations'] == []
        assert association['route_to_handler'] == association['deployment_binding'] == 'not_established'
        assert association['execution_authority'] is association['finding_authority'] is False
        for body in (_request_payload(context, [{'role': 'user', 'content': '请说明证据'}])[0],
                     _payload(context, [{'role': 'user', 'content': '请说明证据'}])[0]):
            text = json.dumps(body, ensure_ascii=False)
            assert 'SECRET_SOURCE_MARKER' not in text and 'SECRET_OTHER_MARKER' not in text
            assert 'cross_surface_association.relation_state' in text
            assert '没有源码到请求/运行时的已证实边' in text
        other = store.create('http://127.0.0.1:19793')
        assert 'repository' not in store.report(other['id'])['analysis_evidence']
        assert 'repository_evidence' not in build_task_context(store, other)
    finally:
        engine.dispose()


def test_report_uses_its_task_revision_not_events_appended_after_it(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from app.audit_task_store import AuditTaskStore, metadata

    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    try:
        old = store.create('http://127.0.0.1:19793')
        store.record_repository_source(old['id'], SELECTION, FILES, source_authorization={
            'authorization_id': AUTHORIZATION_ID, 'confirmed': True,
            'confirmation_surface': 'native_main_dialog'})
        monkeypatch.setattr(store, 'get', lambda task_id: old)
        report = store.report(old['id'])
        assert report['revision'] == old['revision']
        assert 'repository' not in report['analysis_evidence']
    finally:
        engine.dispose()


def _signed_build_deployment_attestation(private_key, *, task_id=TASK, selection_sha256,
                                         target_origin='http://127.0.0.1:19793', now=None):
    from cryptography.hazmat.primitives import serialization
    now = int(time.time()) if now is None else now
    public_key = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    body = {
        'schema': 'bba-build-deployment-attestation-v1',
        'attestation_id': 'dddddddd-dddd-4ddd-8ddd-dddddddddddd',
        'task_id': task_id,
        'source_selection_sha256': selection_sha256,
        'build_manifest_sha256': '1' * 64,
        'build_artifact_sha256': '2' * 64,
        'deployment_manifest_sha256': '3' * 64,
        'deployment_instance_sha256': '4' * 64,
        'target_origin': target_origin,
        'issued_at': now,
        'expires_at': now + 3600,
        'signer_key_id': 'local-build-key-v1',
    }
    signature = base64.b64encode(private_key.sign(canonical_json(body))).decode('ascii')
    trust = json.dumps({'local-build-key-v1': base64.b64encode(public_key).decode('ascii')})
    return {**body, 'signature': signature}, trust


def test_joined_binding_requires_trusted_signature_exact_snapshot_and_origin():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    private_key = Ed25519PrivateKey.generate()
    source = event(receipt(), seq=2)
    repository = project_repository_evidence({'id': TASK, 'revision': 4}, [source])
    now = int(time.time())
    attestation, trust_raw = _signed_build_deployment_attestation(private_key,
        selection_sha256=repository['selection_sha256'], now=now)
    trust = trusted_key_store(trust_raw)
    runtime = {'task_id': TASK, 'sequence': 3, 'type': 'browser_observation_batch',
        'created_at': now + 30.0, 'payload': {'observations': [{'method': 'GET', 'status': 200}]}}
    signed_event = {'task_id': TASK, 'sequence': 4, 'type': ATTESTATION_EVENT,
        'created_at': now + 40.0, 'payload': attestation}
    task = {'id': TASK, 'revision': 4, 'lane_mode': 'joined',
        'target_origin': 'http://127.0.0.1:19793'}
    binding = project_joined_evidence_binding(task, [source, runtime, signed_event], repository,
        key_store=trust, now=now + 60)
    assert binding['state'] == 'deployment_runtime_event_recorded_in_window'
    assert binding['attestation']['state'] == 'verified'
    assert binding['runtime']['event_count'] == 1
    assert binding['runtime']['attested_window_event_count'] == 1
    assert binding['established_relations'] == [
        'source_snapshot_to_build', 'build_to_deployment',
        'deployment_to_runtime_event_recording_window']
    assert binding['route_to_handler'] == 'not_established'
    assert binding['finding_authority'] is binding['execution_authority'] is False
    graph = graph_binding_projection(task, binding)
    assert {row['type'] for row in graph['nodes']} == {'BuildArtifact', 'DeploymentInstance', 'RuntimeObservationEvent'}
    assert all('handler' not in row['relation'].lower() for row in graph['edges'])
    assert all('REQUEST_TO_HANDLER' not in row['relation'] for row in graph['edges'])

    untrusted = trusted_key_store(None)
    no_trust = project_joined_evidence_binding(task, [source, runtime, signed_event], repository,
        key_store=untrusted, now=now + 60)
    assert no_trust['state'] == 'not_established'
    assert no_trust['attestation']['reason'] == 'trust_store_unconfigured'
    assert no_trust['established_relations'] == []
    assert graph_binding_projection(task, no_trust) == {'nodes': [], 'edges': []}

    mismatch = dict(attestation, target_origin='http://127.0.0.1:18761')
    mismatch_event = {**signed_event, 'payload': mismatch}
    rejected = project_joined_evidence_binding(task, [source, runtime, mismatch_event], repository,
        key_store=trust, now=now + 60)
    assert rejected['state'] == 'not_established'
    assert rejected['attestation']['reason'] == 'target_origin_mismatch'

    corrupt = dict(attestation, signature=base64.b64encode(bytes(64)).decode('ascii'))
    corrupt_event = {**signed_event, 'payload': corrupt}
    rejected = project_joined_evidence_binding(task, [source, runtime, corrupt_event], repository,
        key_store=trust, now=now + 60)
    assert rejected['state'] == 'not_established'
    assert rejected['attestation']['reason'] == 'signature_invalid'

    outside = {**runtime, 'created_at': float(now + 4000)}
    outside_binding = project_joined_evidence_binding(task, [source, outside, signed_event], repository,
        key_store=trust, now=now + 60)
    assert outside_binding['state'] == 'deployment_verified_runtime_events_outside_window'
    assert outside_binding['runtime']['attested_window_event_count'] == 0
    assert len(graph_binding_projection(task, outside_binding)['edges']) == 2


def test_joined_store_records_only_trusted_attestation(monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from app.audit_task_store import AuditTaskStore, metadata
    import app.repository_whitebox

    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    monkeypatch.setattr(app.repository_whitebox, 'analyze_selection', lambda task_id, selection_id, files: receipt(task_id, files))
    try:
        task = store.create('http://127.0.0.1:19793/', lane_mode='joined')
        source_task, result, duplicate = store.record_repository_source(task['id'], SELECTION, FILES,
            source_authorization={'authorization_id': AUTHORIZATION_ID, 'confirmed': True,
                'confirmation_surface': 'native_main_dialog'})
        assert duplicate is False
        attestation, trust_raw = _signed_build_deployment_attestation(Ed25519PrivateKey.generate(),
            task_id=task['id'], selection_sha256=result['binding']['selection_sha256'])
        monkeypatch.delenv(TRUST_KEYS_ENV, raising=False)
        from app.audit_task_store import TaskError
        with pytest.raises(TaskError, match='joined_attestation_trust_store_unconfigured'):
            store.record_joined_build_deployment_attestation(task['id'], attestation)
        monkeypatch.setenv(TRUST_KEYS_ENV, trust_raw)
        saved_task, duplicate, verification = store.record_joined_build_deployment_attestation(task['id'], attestation)
        assert saved_task['revision'] == source_task['revision'] + 1
        assert duplicate is False and verification['state'] == 'verified'
        _, duplicate, _ = store.record_joined_build_deployment_attestation(task['id'], attestation)
        assert duplicate is True
        report = store.report(task['id'])
        binding = report['analysis_evidence']['joined_evidence_binding']
        assert binding['state'] == 'deployment_verified_no_runtime_event_in_window'
        assert binding['route_to_handler'] == 'not_established'
        assert report['verdict']['status'] == 'not_evaluated'
        serialized = json.dumps(report, ensure_ascii=False)
        assert 'SECRET_SOURCE_MARKER' not in serialized and 'SECRET_OTHER_MARKER' not in serialized
    finally:
        engine.dispose()


def test_joined_attestation_api_fails_closed_then_returns_bound_receipt(monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from app.audit_task_store import AuditTaskStore, metadata
    from app.audit_tasks_api import get_audit_store, router
    import app.repository_whitebox

    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    monkeypatch.setattr(app.repository_whitebox, 'analyze_selection',
        lambda task_id, selection_id, files: receipt(task_id, files))
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    client = TestClient(api)
    try:
        task = store.create('http://127.0.0.1:19793/', lane_mode='joined')
        source_task, source_result, duplicate = store.record_repository_source(task['id'], SELECTION, FILES,
            source_authorization={'authorization_id': AUTHORIZATION_ID, 'confirmed': True,
                'confirmation_surface': 'native_main_dialog'})
        assert duplicate is False
        attestation, trust_raw = _signed_build_deployment_attestation(Ed25519PrivateKey.generate(),
            task_id=task['id'], selection_sha256=source_result['binding']['selection_sha256'])
        endpoint = f"/api/audit/tasks/{task['id']}/joined-build-deployment-attestation"

        monkeypatch.delenv(TRUST_KEYS_ENV, raising=False)
        refused = client.post(endpoint, json={'attestation': attestation})
        assert refused.status_code == 400
        assert refused.json()['detail'] == 'joined_attestation_trust_store_unconfigured'
        assert store.get(task['id'])['revision'] == source_task['revision']

        monkeypatch.setenv(TRUST_KEYS_ENV, trust_raw)
        accepted = client.post(endpoint, json={'attestation': attestation})
        assert accepted.status_code == 200
        body = accepted.json()
        assert body['task']['id'] == task['id']
        assert body['task']['revision'] == source_task['revision'] + 1
        assert body['duplicate'] is False
        assert body['verification']['state'] == 'verified'
        assert body['verification']['signer_key_id'] == 'local-build-key-v1'
        assert 'signature' not in json.dumps(body)

        replay = client.post(endpoint, json={'attestation': attestation})
        assert replay.status_code == 200
        assert replay.json()['duplicate'] is True
        public_report = store.report(task['id'])
        assert public_report['analysis_evidence']['joined_evidence_binding']['route_to_handler'] == 'not_established'
        assert 'signature' not in json.dumps(public_report)
        public_events = client.get(f"/api/audit/tasks/{task['id']}/events").json()['events']
        public_attestation = next(row for row in public_events if row['type'] == ATTESTATION_EVENT)
        assert public_attestation['payload']['classification'] == 'joined_attestation_redacted'
        assert public_attestation['payload']['attestation_sha256'] == body['verification']['attestation_sha256']
        assert 'signature' not in json.dumps(public_events)
        from app.deepseek_task_chat import build_task_context
        context = build_task_context(store, store.get(task['id']))
        assert context['joined_evidence_binding']['attestation']['state'] == 'verified'
        assert 'signature' not in json.dumps(context)
    finally:
        engine.dispose()



def test_cross_file_call_bindings_aggregate_is_count_only_and_never_dataflow():
    body = receipt()
    body['cross_file_call_bindings'] = [
        {'caller_file': FILES[0]['path'], 'caller_node_id': 1,
         'callee_file': FILES[1]['path'], 'callee_node_id': 2,
         'state': 'parsed', 'reason': 'exact_argument_binding',
         'parameter_edges': 0, 'return_edges': 1},
    ]
    projected = project_repository_evidence({'id': TASK, 'revision': 2}, [event(body)])
    bindings = projected['cross_file_call_bindings']
    assert bindings['schema'] == 'bba-repository-cross-file-bindings-v1'
    assert bindings['state'] == 'observed'
    assert bindings['binding_count'] == 1
    # A call was observed and bound, but it carried no argument edge; that must never
    # be read as "dataflow proven".
    assert bindings['bindings_with_parameter_edges'] == 0
    assert bindings['dataflow'] == 'not_proven'
    assert bindings['binding_semantics'] == 'argument_binding_observation_not_dataflow_proof'
    assert bindings['state_counts'] == {'parsed': 1, 'incomplete': 0}
    assert bindings['reason_counts'] == {'exact_argument_binding': 1}
    assert bindings['bindings_omitted'] == 0 and bindings['bindings_incomplete'] == 0
    assert bindings['finding_authority'] is False
    assert bindings['execution_authority'] is False
    assert bindings['accuracy_evaluated'] is False
    encoded = json.dumps(bindings)
    # No filename or node id may survive into the de-identified aggregate.
    for name in (FILES[0]['path'], FILES[1]['path']):
        assert name not in encoded


def test_cross_file_call_bindings_empty_is_not_observed_not_clean():
    projected = project_repository_evidence({'id': TASK, 'revision': 2}, [event(receipt())])
    bindings = projected['cross_file_call_bindings']
    assert bindings['state'] == 'not_observed'
    assert bindings['binding_count'] == 0
    assert bindings['bindings_with_parameter_edges'] == 0
    assert bindings['dataflow'] == 'not_proven'
    assert bindings['finding_authority'] is False
