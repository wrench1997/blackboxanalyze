"""Subprocess entry point for bounded, selected-source whitebox analysis."""
from __future__ import annotations

import hashlib
import json
import sys

from app.repository_whitebox import MAX_TOTAL_BYTES, validate_selection
from app.repository_whitebox_evidence import collect_repository_evidence


MAX_BUSINESS_CONTRACT_CANDIDATES = 100


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':')).encode('utf-8')).hexdigest()


def _business_contract_evidence(binding, selected, graph):
    """Keep only bounded snapshot coordinates from static BSIR contract signals.

    Raw verdicts, rule IDs, explanations, expressions, and source snippets remain
    inside this worker. A persisted candidate never means an independently
    confirmed violation or a proof of safety.
    """
    from app.cpg_engine.bsir_projector import BSIRProjector
    from app.cpg_engine.business_contracts import BusinessSecurityContractSolver

    transactions = BSIRProjector.project_from_global_cpg(graph)
    evaluations = BusinessSecurityContractSolver().evaluate_transactions(transactions)
    file_rows = {row['path']: row for row in binding['files']}
    line_counts = {path: len(source.splitlines()) for path, source in selected.items()}
    file_refs = {path: _digest([binding['task_id'], binding['selection_sha256'], path, row['sha256']])
                 for path, row in file_rows.items()}
    missing = ['independent_oracle_not_evaluated', 'static_contract_engine_not_independently_validated']
    candidates = []
    candidate_total = 0
    seen_span_sets = set()
    for evaluation in evaluations:
        verdict = getattr(getattr(evaluation, 'verdict', None), 'value', None)
        if verdict != 'proved_violation':
            continue
        spans = []
        for span in getattr(evaluation, 'source_spans', ()):
            path = getattr(span, 'file_path', None)
            start = getattr(span, 'start_line', None)
            end = getattr(span, 'end_line', None)
            if (path not in file_refs or type(start) is not int or type(end) is not int or
                    start < 1 or end < start or end > line_counts[path]):
                continue
            spans.append((path, start, end))
        spans = sorted(set(spans))
        if not spans:
            continue
        span_set = tuple(spans)
        if span_set in seen_span_sets:
            continue
        seen_span_sets.add(span_set)
        candidate_total += 1
        pointers = [{'file_ref': file_refs[path], 'file_path': path,
                     'start_line': start, 'end_line': end, 'index': index}
                    for index, (path, start, end) in enumerate(spans)]
        body = {'task_id': binding['task_id'], 'selection_sha256': binding['selection_sha256'],
            'classification': 'static_candidate', 'evidence_state': 'incomplete',
            'evidence_kind': 'cross_file_business_contract_span_set',
            'evidence_spans': pointers, 'missing_evidence': missing}
        candidate = {key: body[key] for key in (
            'classification', 'evidence_state', 'evidence_kind', 'evidence_spans', 'missing_evidence')}
        candidate['evidence_hash'] = _digest(body)
        if len(candidates) < MAX_BUSINESS_CONTRACT_CANDIDATES:
            candidates.append(candidate)
    omitted = max(0, candidate_total - len(candidates))
    return {'schema': 'bba-business-contract-source-evidence-v1',
        'state': 'static_candidates_only_not_evaluated', 'candidate_count': candidate_total,
        'candidates': candidates, 'candidates_omitted': omitted}


def main() -> int:
    try:
        request = json.load(sys.stdin)
        binding = request['binding']
        files = request['files']
        expected, selected = validate_selection(binding['task_id'], binding['selection_id'],
            [{'path': name, 'source': source} for name, source in files.items()])
        if binding != expected:
            raise ValueError('binding_mismatch')
        from app.cpg_engine.global_cpg import GlobalCPGTaintEngine, GlobalLogicAuditor, ProjectCPGBuilder

        selected = dict(sorted(selected.items()))
        graph = ProjectCPGBuilder().build_from_files(selected)
        paths = GlobalCPGTaintEngine(graph).run_global_analysis()
        traces = GlobalLogicAuditor(graph).audit_all_rules()
        evidence = collect_repository_evidence(binding, selected, graph, paths)
        business_contract_evidence = _business_contract_evidence(binding, selected, graph)
        candidates = []
        for trace in traces[:100]:
            if trace.entry_file not in selected or trace.sink_file not in selected:
                continue
            candidates.append({'rule_id': str(trace.rule_id)[:80],
                'entry_file': trace.entry_file, 'entry_function': str(trace.entry_function)[:200],
                'sink_file': trace.sink_file, 'sink_function': str(trace.sink_function)[:200],
                'classification': 'static_candidate', 'evidence_state': 'incomplete',
                'missing_evidence': ['heuristic_rule_trace_not_directed_dataflow_path']})
        result = {'schema': 'bba-repository-whitebox-candidate-v4',
            'status': 'static_candidate_analysis', 'binding': binding,
            'finding_authority': False, 'accuracy_evaluated': False,
            'coverage': evidence['coverage'], 'independent_oracle': 'not_evaluated',
            'graph': {'files_analyzed': len(selected), 'nodes': len(graph.global_nodes),
                      'call_edges': len(graph.call_edges), 'sources': len(graph.source_nodes),
                      'sinks': len(graph.sink_nodes), 'guards': len(graph.guard_nodes)},
            'file_coverage': evidence['file_coverage'],
            'cross_file_call_bindings': evidence['cross_file_call_bindings'],
            'taint_paths': evidence['taint_paths'],
            'evidence_path_count': evidence['evidence_path_count'],
            'complete_path_count': evidence['complete_path_count'],
            'incomplete_path_count': evidence['incomplete_path_count'],
            'incomplete_hint_count': evidence['incomplete_hint_count'],
            'logic_candidates': candidates,
            'taint_paths_omitted': evidence['taint_paths_omitted'],
            'logic_candidates_omitted': max(0, len(traces) - len(candidates)),
            'business_contract_evidence': business_contract_evidence}
        print(json.dumps(result, ensure_ascii=False, separators=(',', ':')))
        return 0
    except Exception:
        # Never echo source, paths from an unvalidated input, or exception text.
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
