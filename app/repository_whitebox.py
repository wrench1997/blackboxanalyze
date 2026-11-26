"""Bounded, candidate-only adapter for explicitly selected source snapshots.

This module accepts an already-authorized in-memory selection. It does not read
paths, grant repository access, create tasks, or expose a planner action.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import PurePosixPath, Path
import re
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
MAX_FILES = 48
MAX_FILE_BYTES = 128 * 1024
MAX_TOTAL_BYTES = 1024 * 1024
MAX_RESULT_BYTES = 256 * 1024
EXTENSIONS = frozenset({'.py', '.go', '.java', '.js', '.jsx', '.ts', '.tsx'})


def _uuid(value: str) -> str:
    try:
        if str(uuid.UUID(value)) == value:
            return value
    except (ValueError, TypeError, AttributeError):
        pass
    raise ValueError('invalid_binding_id')


def validate_selection(task_id: str, selection_id: str, files: list[dict]) -> tuple[dict, dict[str, str]]:
    """Validate the exact selection and compute its task-bound content digest."""
    _uuid(task_id)
    _uuid(selection_id)
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError('invalid_selection_size')
    selected: dict[str, str] = {}
    seen: set[str] = set()
    entries = []
    total = 0
    for row in files:
        if not isinstance(row, dict) or set(row) != {'path', 'source'}:
            raise ValueError('invalid_source_entry')
        name, source = row['path'], row['source']
        if (not isinstance(name, str) or not name or len(name) > 512 or
                '\\' in name or ':' in name or re.search(r'[\x00-\x1f\x7f]', name)):
            raise ValueError('invalid_source_path')
        parts = name.split('/')
        path = PurePosixPath(name)
        if path.is_absolute() or any(part in {'', '.', '..'} for part in parts) or path.suffix not in EXTENSIONS:
            raise ValueError('invalid_source_path')
        if name.casefold() in seen:
            raise ValueError('duplicate_source_path')
        if not isinstance(source, str):
            raise ValueError('invalid_source_content')
        try:
            encoded = source.encode('utf-8')
        except UnicodeEncodeError:
            raise ValueError('invalid_source_encoding') from None
        total += len(encoded)
        if len(encoded) > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError('source_selection_capacity_exceeded')
        seen.add(name.casefold())
        selected[name] = source
        entries.append({'path': name, 'sha256': hashlib.sha256(encoded).hexdigest(), 'bytes': len(encoded)})
    entries.sort(key=lambda item: item['path'])
    binding = {'schema': 'bba-repository-selection-v1', 'task_id': task_id,
               'selection_id': selection_id, 'files': entries}
    binding['selection_sha256'] = hashlib.sha256(json.dumps(
        binding, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    return binding, selected


def analyze_selection(task_id: str, selection_id: str, files: list[dict], *, timeout: float = 30) -> dict:
    """Run the existing multi-file CPG and taint engine in a bounded worker."""
    binding, selected = validate_selection(task_id, selection_id, files)
    if not 0 < timeout <= 120:
        raise ValueError('invalid_worker_timeout')
    env = {key: os.environ[key] for key in ('PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP',
            'PATHEXT', 'APPDATA', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH') if key in os.environ}
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    try:
        run = subprocess.run([sys.executable, '-m', 'app.repository_whitebox_worker'],
            input=json.dumps({'binding': binding, 'files': selected}, ensure_ascii=False).encode('utf-8'),
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {'status': 'incomplete', 'reason': 'analysis_worker_timeout', 'binding': binding}
    except OSError:
        return {'status': 'incomplete', 'reason': 'analysis_worker_unavailable', 'binding': binding}
    if run.returncode != 0 or len(run.stdout) > MAX_RESULT_BYTES:
        return {'status': 'incomplete', 'reason': 'analysis_worker_failed', 'binding': binding}
    try:
        result = json.loads(run.stdout.decode('utf-8'))
    except (ValueError, UnicodeError):
        return {'status': 'incomplete', 'reason': 'analysis_worker_invalid_receipt', 'binding': binding}
    if not _valid_receipt(result, binding):
        return {'status': 'incomplete', 'reason': 'analysis_worker_invalid_receipt', 'binding': binding}
    return result


def _valid_receipt_unchecked(result: object, binding: dict) -> bool:
    """Fail closed before a worker result can become task evidence."""
    expected = {'schema', 'status', 'binding', 'finding_authority', 'accuracy_evaluated',
        'coverage', 'independent_oracle', 'graph', 'file_coverage', 'cross_file_call_bindings',
        'taint_paths', 'evidence_path_count', 'complete_path_count', 'incomplete_path_count',
        'incomplete_hint_count', 'logic_candidates',
        'taint_paths_omitted', 'logic_candidates_omitted'}
    expected_v3 = expected | {'business_contract_evidence'}
    result_schema = result.get('schema') if isinstance(result, dict) else None
    if (not isinstance(result, dict) or
        (result_schema == 'bba-repository-whitebox-candidate-v2' and set(result) != expected) or
        (result_schema in {'bba-repository-whitebox-candidate-v3', 'bba-repository-whitebox-candidate-v4'} and
            set(result) != expected_v3) or
        result_schema not in {'bba-repository-whitebox-candidate-v2', 'bba-repository-whitebox-candidate-v3',
            'bba-repository-whitebox-candidate-v4'} or
        result['status'] != 'static_candidate_analysis' or result['binding'] != binding or
        result['finding_authority'] is not False or result['accuracy_evaluated'] is not False or
        result['independent_oracle'] != 'not_evaluated'):
        return False
    names = {row['path'] for row in binding['files']}
    file_hashes = {row['path']: row['sha256'] for row in binding['files']}
    coverage = result['coverage']
    coverage_keys = {'schema', 'state', 'files_total', 'files_parsed', 'files_partial', 'files_failed',
        'files_unsupported', 'source_sink_catalog', 'path_semantics', 'guard_semantics',
        'cross_file_bindings', 'cross_file_calls_incomplete', 'cross_file_calls_omitted',
        'evidence_paths_omitted', 'path_hop_limit',
        'path_search_truncated', 'pair_search_truncated'}
    expected_guard_semantics = ('predicate_shape_and_path_definition_overlap_reported_mitigation_not_evaluated'
        if result_schema == 'bba-repository-whitebox-candidate-v4' else
        'control_dependencies_and_cfg_dominators_listed_not_semantically_evaluated')
    if (not isinstance(coverage, dict) or set(coverage) != coverage_keys or
        coverage.get('schema') != 'bba-repository-analysis-coverage-v1' or coverage.get('state') != 'partial' or
        coverage.get('source_sink_catalog') != 'heuristic_pattern_catalog_not_exhaustive' or
        coverage.get('path_semantics') != 'directed_dfg_param_return_edges_only' or
        coverage.get('guard_semantics') != expected_guard_semantics or
        coverage.get('cross_file_bindings') != 'exact_for_supported_import_bindings_only' or
        type(coverage.get('path_search_truncated')) is not bool or
        type(coverage.get('pair_search_truncated')) is not bool):
        return False
    count_fields = ('files_total', 'files_parsed', 'files_partial', 'files_failed', 'files_unsupported',
                    'cross_file_calls_incomplete', 'cross_file_calls_omitted', 'evidence_paths_omitted',
                    'path_hop_limit')
    if any(type(coverage.get(key)) is not int or coverage[key] < 0 for key in count_fields):
        return False
    if (coverage['files_total'] != len(names) or
        coverage['path_hop_limit'] != 24 or
        sum(coverage[key] for key in ('files_parsed', 'files_partial', 'files_failed', 'files_unsupported')) != len(names)):
        return False

    def valid_nonnegative_int(value, *, minimum=0):
        return type(value) is int and value >= minimum

    file_rows = result['file_coverage']
    file_keys = {'file_path', 'file_sha256', 'language', 'adapter', 'state', 'diagnostic_codes',
        'bytes', 'line_count', 'node_count', 'node_type_counts', 'edge_count', 'edge_type_counts',
        'source_count', 'sink_count', 'guard_count', 'unresolved_call_count', 'ambiguous_call_count',
        'source_sink_catalog'}
    if not isinstance(file_rows, list) or len(file_rows) != len(names):
        return False
    if {row.get('file_path') for row in file_rows if isinstance(row, dict)} != names:
        return False
    file_ref_to_path = {}
    file_line_counts = {}
    allowed_file_states = {'parsed', 'partial', 'failed', 'unsupported'}
    allowed_diagnostics = {'unsupported_extension', 'file_graph_missing', 'javascript_syntax_error',
        'javascript_ast_depth_limit', 'python_syntax_error', 'tree_sitter_syntax_error',
        'parser_status_unavailable', 'cpg_adapter_diagnostic', 'package_graph_missing_file',
        'javascript_package_worker_failed', 'adapter_failed', 'adapter_dependency_unavailable'}
    for row in file_rows:
        if not isinstance(row, dict) or set(row) != file_keys:
            return False
        path = row['file_path']
        if (path not in names or row['file_sha256'] != file_hashes[path] or
                row['state'] not in allowed_file_states or row['source_sink_catalog'] != 'heuristic_pattern_catalog'):
            return False
        if (not isinstance(row['language'], str) or len(row['language']) > 8 or
                not isinstance(row['adapter'], str) or len(row['adapter']) > 64 or
                not isinstance(row['diagnostic_codes'], list) or
                any(code not in allowed_diagnostics for code in row['diagnostic_codes'])):
            return False
        if any(not valid_nonnegative_int(row[key]) for key in (
                'bytes', 'line_count', 'node_count', 'edge_count', 'source_count', 'sink_count',
                'guard_count', 'unresolved_call_count', 'ambiguous_call_count')):
            return False
        for counts_key, total_key in (('node_type_counts', 'node_count'), ('edge_type_counts', 'edge_count')):
            counts = row[counts_key]
            if (not isinstance(counts, dict) or any(not isinstance(key, str) or len(key) > 40 or
                    not valid_nonnegative_int(value) for key, value in counts.items()) or
                    sum(counts.values()) != row[total_key]):
                return False
        file_ref = hashlib.sha256(json.dumps([binding['task_id'], binding['selection_sha256'], path,
            file_hashes[path]], ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
        file_ref_to_path[file_ref] = path
        file_line_counts[path] = row['line_count']
    if (sum(row['state'] == 'parsed' for row in file_rows) != coverage['files_parsed'] or
        sum(row['state'] == 'partial' for row in file_rows) != coverage['files_partial'] or
        sum(row['state'] == 'failed' for row in file_rows) != coverage['files_failed'] or
        sum(row['state'] == 'unsupported' for row in file_rows) != coverage['files_unsupported']):
        return False

    graph = result['graph']
    if (not isinstance(graph, dict) or set(graph) != {'files_analyzed', 'nodes', 'call_edges', 'sources', 'sinks', 'guards'} or
        any(not valid_nonnegative_int(value) for value in graph.values()) or
        graph['files_analyzed'] != coverage['files_total']):
        return False

    call_rows = result['cross_file_call_bindings']
    call_keys = {'caller_file', 'caller_node_id', 'callee_file', 'callee_node_id', 'state', 'reason',
        'parameter_edges', 'return_edges'}
    call_reasons = {'argument_or_arity_ambiguous', 'exact_argument_binding', 'parameter_inventory_mismatch',
        'starred_or_ambiguous_arguments', 'non_identifier_argument_not_proven', 'argument_definition_not_found',
        'callsite_not_unique', 'callsite_or_target_missing', 'direct_import', 'unresolved_import',
        'unsupported_call_shape', 'receiver_definition_ambiguous', 'receiver_not_static_imported_instance',
        'receiver_class_import_unresolved', 'method_target_unresolved', 'module_import',
        'resolved_target_mismatch', 'package_adapter_binding'}
    if not isinstance(call_rows, list) or len(call_rows) > 200:
        return False
    for row in call_rows:
        if (not isinstance(row, dict) or set(row) != call_keys or row['caller_file'] not in names or
                row['callee_file'] not in names or row['caller_file'] == row['callee_file'] or
                row['state'] not in {'parsed', 'incomplete'} or row['reason'] not in call_reasons or
                any(not valid_nonnegative_int(row[key], minimum=1) for key in ('caller_node_id', 'callee_node_id')) or
                any(not valid_nonnegative_int(row[key]) for key in ('parameter_edges', 'return_edges'))):
            return False
    if (sum(row['state'] == 'incomplete' for row in call_rows) > coverage['cross_file_calls_incomplete'] or
            len(call_rows) + coverage['cross_file_calls_omitted'] < coverage['cross_file_calls_incomplete'] or
            len(call_rows) + coverage['cross_file_calls_omitted'] > 1000000):
        return False

    def valid_pointer(pointer, *, ordered=False):
        pointer_keys = {'file_ref', 'file_path', 'line', 'end_line', 'start_byte', 'end_byte', 'node_type', 'ast_type', 'scope_depth'}
        if ordered:
            pointer_keys.add('index')
        return (isinstance(pointer, dict) and set(pointer) == pointer_keys and pointer['file_ref'] in file_ref_to_path and
            pointer['file_path'] == file_ref_to_path[pointer['file_ref']] and
            valid_nonnegative_int(pointer['line'], minimum=1) and
            pointer['line'] <= file_line_counts[pointer['file_path']] and
            valid_nonnegative_int(pointer['end_line'], minimum=pointer['line']) and
            pointer['end_line'] <= file_line_counts[pointer['file_path']] and
            type(pointer['start_byte']) is int and pointer['start_byte'] >= -1 and
            type(pointer['end_byte']) is int and pointer['end_byte'] >= pointer['start_byte'] and
            isinstance(pointer['node_type'], str) and len(pointer['node_type']) <= 40 and
            isinstance(pointer['ast_type'], str) and len(pointer['ast_type']) <= 64 and
            valid_nonnegative_int(pointer['scope_depth']))

    taints = result['taint_paths']
    if not isinstance(taints, list) or len(taints) > 100:
        return False
    exact_count = complete_count = incomplete_exact_count = hint_count = 0
    path_keys = {'source_file', 'source_line', 'sink_file', 'sink_line', 'classification', 'evidence_kind',
        'evidence_state', 'evidence_hash', 'path_nodes', 'ordered_relations', 'guard_coverage',
        'guard_relations', 'missing_evidence'}
    missing_codes = {'source_span_missing', 'adapter_semantics_not_validated',
        'parser_or_cpg_incomplete_in_path', 'legacy_reverse_trace_has_no_ordered_relation_path',
        'guard_relations_truncated'}
    for row in taints:
        if (not isinstance(row, dict) or set(row) != path_keys or row['source_file'] not in names or
                row['sink_file'] not in names or row['classification'] != 'static_candidate' or
                not valid_nonnegative_int(row['source_line'], minimum=1) or
                not valid_nonnegative_int(row['sink_line'], minimum=1) or
                row['source_line'] > file_line_counts[row['source_file']] or
                row['sink_line'] > file_line_counts[row['sink_file']] or
                row['evidence_state'] not in {'complete', 'incomplete'} or
                not re.fullmatch(r'[0-9a-f]{64}', row['evidence_hash']) or
                not isinstance(row['path_nodes'], list) or len(row['path_nodes']) > MAX_FILES * 16 or
                not isinstance(row['ordered_relations'], list) or len(row['ordered_relations']) > MAX_FILES * 16 or
                not isinstance(row['guard_relations'], list) or len(row['guard_relations']) > MAX_FILES * 16 or
                not isinstance(row['missing_evidence'], list) or
                any(code not in missing_codes for code in row['missing_evidence']) or
                row['missing_evidence'] != sorted(set(row['missing_evidence']))):
            return False
        if row['evidence_kind'] == 'legacy_reverse_hint':
            hint_count += 1
            missing = ['legacy_reverse_trace_has_no_ordered_relation_path']
            body = {'selection_sha256': binding['selection_sha256'], 'source_file': row['source_file'],
                'source_line': row['source_line'], 'sink_file': row['sink_file'], 'sink_line': row['sink_line'],
                'state': 'incomplete', 'missing_evidence': missing}
            if (row['evidence_state'] != 'incomplete' or row['path_nodes'] or row['ordered_relations'] or
                    row['guard_relations'] or row['guard_coverage'] != 'not_evaluated' or
                    row['missing_evidence'] != missing or
                    hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                        separators=(',', ':')).encode('utf-8')).hexdigest() != row['evidence_hash']):
                return False
            continue
        if row['evidence_kind'] != 'ordered_cpg_path':
            return False
        exact_count += 1
        complete_count += row['evidence_state'] == 'complete'
        incomplete_exact_count += row['evidence_state'] == 'incomplete'
        if (not row['path_nodes'] or row['guard_coverage'] != 'not_semantically_evaluated' or
                not valid_pointer(row['path_nodes'][0], ordered=True) or
                not valid_pointer(row['path_nodes'][-1], ordered=True) or
                row['path_nodes'][0]['line'] != row['source_line'] or
                row['path_nodes'][-1]['line'] != row['sink_line'] or
                file_ref_to_path.get(row['path_nodes'][0].get('file_ref')) != row['source_file'] or
                file_ref_to_path.get(row['path_nodes'][-1].get('file_ref')) != row['sink_file']):
            return False
        for index, pointer in enumerate(row['path_nodes']):
            if not valid_pointer(pointer, ordered=True) or pointer.get('index') != index:
                return False
        if len(row['ordered_relations']) != len(row['path_nodes']) - 1:
            return False
        for index, relation in enumerate(row['ordered_relations']):
            if (not isinstance(relation, dict) or set(relation) != {
                    'source_index', 'target_index', 'relation', 'binding_sha256'} or
                    relation['source_index'] != index or relation['target_index'] != index + 1 or
                    relation['relation'] not in {'DFG', 'PARAM_IN', 'RETURN'} or
                    (relation['binding_sha256'] is not None and
                     not re.fullmatch(r'[0-9a-f]{64}', relation['binding_sha256']))):
                return False
        guard_keys = {'guard', 'relation', 'branch', 'controls_path_node_index', 'assessment'}
        if result_schema == 'bba-repository-whitebox-candidate-v4':
            guard_keys |= {'predicate_shape', 'comparison_operators', 'path_definition_relation'}
        for relation in row['guard_relations']:
            if (not isinstance(relation, dict) or set(relation) != guard_keys or
                    not valid_pointer(relation['guard']) or relation['relation'] not in {'control_dependency', 'cfg_dominates'} or
                    relation['branch'] not in {'true', 'false', 'unknown'} or
                    not valid_nonnegative_int(relation['controls_path_node_index']) or
                    relation['controls_path_node_index'] >= len(row['path_nodes']) or
                    relation['assessment'] != 'not_evaluated'):
                return False
            if result_schema == 'bba-repository-whitebox-candidate-v4':
                operators = relation['comparison_operators']
                if (relation['predicate_shape'] not in {'comparison', 'call_predicate',
                        'identifier_or_truthiness', 'constant_or_other'} or
                        not isinstance(operators, list) or len(operators) > 16 or
                        operators != sorted(set(operators)) or
                        any(operator not in {'==', '!=', '===', '!==', '<', '<=', '>', '>=',
                            'is', 'is not', 'in', 'not in', 'other'} for operator in operators) or
                        relation['path_definition_relation'] not in {'shared_path_definition',
                            'no_shared_path_definition', 'unknown'}):
                    return False
        if row['evidence_state'] == 'complete' and row['missing_evidence']:
            return False
        if row['evidence_state'] == 'incomplete' and not row['missing_evidence']:
            return False
        body = {'selection_sha256': binding['selection_sha256'], 'nodes': row['path_nodes'],
            'relations': row['ordered_relations'], 'guard_relations': row['guard_relations'],
            'state': row['evidence_state'], 'missing_evidence': row['missing_evidence']}
        if hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                separators=(',', ':')).encode('utf-8')).hexdigest() != row['evidence_hash']:
            return False

    if (not valid_nonnegative_int(result['evidence_path_count']) or
            not valid_nonnegative_int(result['complete_path_count']) or
            not valid_nonnegative_int(result['incomplete_path_count']) or
            not valid_nonnegative_int(result['incomplete_hint_count']) or
            result['complete_path_count'] + result['incomplete_path_count'] != result['evidence_path_count'] or
            exact_count > result['evidence_path_count'] or complete_count > result['complete_path_count'] or
            incomplete_exact_count > result['incomplete_path_count'] or
            hint_count > result['incomplete_hint_count'] or
            result['evidence_path_count'] + result['incomplete_hint_count'] < len(taints) or
            coverage['evidence_paths_omitted'] != result['taint_paths_omitted'] or
            any(not valid_nonnegative_int(result[key]) for key in ('taint_paths_omitted', 'logic_candidates_omitted'))):
        return False
    candidates = result['logic_candidates']
    candidate_keys = {'rule_id', 'entry_file', 'entry_function', 'sink_file', 'sink_function',
        'classification', 'evidence_state', 'missing_evidence'}
    if not isinstance(candidates, list) or len(candidates) > 100:
        return False
    for item in candidates:
        if (not isinstance(item, dict) or set(item) != candidate_keys or
                item['entry_file'] not in names or item['sink_file'] not in names or
                item['classification'] != 'static_candidate' or item['evidence_state'] != 'incomplete' or
                item['missing_evidence'] != ['heuristic_rule_trace_not_directed_dataflow_path'] or
                not isinstance(item['rule_id'], str) or not re.fullmatch(r'SEC-LOGIC-[0-9]{3}', item['rule_id']) or
                any(not isinstance(item[key], str) or len(item[key]) > 200 for key in ('entry_function', 'sink_function'))):
            return False
    if result_schema in {'bba-repository-whitebox-candidate-v3', 'bba-repository-whitebox-candidate-v4'}:
        business = result['business_contract_evidence']
        if (not isinstance(business, dict) or set(business) != {
                'schema', 'state', 'candidate_count', 'candidates', 'candidates_omitted'} or
                business['schema'] != 'bba-business-contract-source-evidence-v1' or
                business['state'] != 'static_candidates_only_not_evaluated' or
                type(business['candidate_count']) is not int or not 0 <= business['candidate_count'] <= 1_000_000 or
                type(business['candidates_omitted']) is not int or
                not 0 <= business['candidates_omitted'] <= 1_000_000 or
                not isinstance(business['candidates'], list) or len(business['candidates']) > 100 or
                business['candidate_count'] != len(business['candidates']) + business['candidates_omitted']):
            return False
        business_missing = ['independent_oracle_not_evaluated',
            'static_contract_engine_not_independently_validated']
        for candidate in business['candidates']:
            if (not isinstance(candidate, dict) or set(candidate) != {
                    'classification', 'evidence_state', 'evidence_kind', 'evidence_spans',
                    'missing_evidence', 'evidence_hash'} or
                    candidate['classification'] != 'static_candidate' or
                    candidate['evidence_state'] != 'incomplete' or
                    candidate['evidence_kind'] != 'cross_file_business_contract_span_set' or
                    candidate['missing_evidence'] != business_missing or
                    not isinstance(candidate['evidence_spans'], list) or
                    not 1 <= len(candidate['evidence_spans']) <= MAX_FILES * 16 or
                    not isinstance(candidate['evidence_hash'], str) or
                    not re.fullmatch(r'[0-9a-f]{64}', candidate['evidence_hash'])):
                return False
            span_rows = candidate['evidence_spans']
            span_keys = {'file_ref', 'file_path', 'start_line', 'end_line', 'index'}
            span_order = []
            for index, span in enumerate(span_rows):
                if (not isinstance(span, dict) or set(span) != span_keys or
                        span.get('file_ref') not in file_ref_to_path or
                        span.get('file_path') != file_ref_to_path[span['file_ref']] or
                        type(span.get('start_line')) is not int or type(span.get('end_line')) is not int or
                        span['start_line'] < 1 or span['end_line'] < span['start_line'] or
                        span['end_line'] > file_line_counts[span['file_path']] or span.get('index') != index):
                    return False
                span_order.append((span['file_path'], span['start_line'], span['end_line']))
            if span_order != sorted(set(span_order)):
                return False
            body = {'task_id': binding['task_id'], 'selection_sha256': binding['selection_sha256'],
                'classification': candidate['classification'], 'evidence_state': candidate['evidence_state'],
                'evidence_kind': candidate['evidence_kind'], 'evidence_spans': span_rows,
                'missing_evidence': candidate['missing_evidence']}
            if hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                    separators=(',', ':')).encode('utf-8')).hexdigest() != candidate['evidence_hash']:
                return False
    return True


def _valid_receipt(result: object, binding: dict) -> bool:
    """Treat every malformed worker value as a rejected receipt."""
    try:
        return _valid_receipt_unchecked(result, binding)
    except Exception:
        return False
