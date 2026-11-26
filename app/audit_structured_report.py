"""Evidence-bounded structured assessment projection for task reports.

This module turns a persisted oracle result into a report-shaped object without
promoting a disposable evaluator effect into a production vulnerability claim.
Source locations are attached only when the browser source digest is identical
to the digest attested by the executed browser adapter; that still is not a
source-to-sink proof.
"""
from __future__ import annotations

import re
from typing import Any

from .audit_finding_tracks import (
    TrackEvidence, code_risk_verdict, combine, site_exploit_verdict,
)

SCHEMA = 'bba-structured-effect-assessment-v1'
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_SUPPORTED_EFFECTS = {
    'dom_script_execution': {
        'title': 'DOM 脚本执行效果',
        'class': 'client_side_script_execution',
        'candidate_surfaces': {'dom_markup_write', 'document_markup_call', 'dynamic_code_call'},
        'suite_schema': 'matched_control_suite_v1',
    },
    'prototype_mutation_object_scoped': {
        'title': '对象作用域原型修改效果',
        'class': 'prototype_mutation_effect',
        'candidate_surfaces': {'prototype_member_write', 'prototype_set_operation'},
        'suite_schema': 'prototype_object_effect_suite_v1',
    },
    # The cve_range oracle grades a single observation and can report that the *global* Object.prototype
    # itself changed. That is the more serious of the two prototype outcomes, and without a spec here the
    # report had no way to describe it: every such run fell through to `unsupported_effect_type`.
    # This entry only lets the report name what the oracle observed; it confers no confirmation.
    'prototype_mutation_global_object_prototype': {
        'title': '全局对象原型修改效果',
        'class': 'prototype_mutation_effect',
        'candidate_surfaces': {'prototype_member_write', 'prototype_set_operation'},
        'suite_schema': 'matched_control_suite_v1',
    },
}
_LANES = ('candidate', 'reference', 'negative', 'ASK')
_SOURCE_FLOW_SINKS = {
    'dom_markup_write', 'prototype_member_write', 'prototype_set_operation',
}


def _safe_script_path_shape(value: Any) -> bool:
    return (isinstance(value, str) and len(value) <= 160 and
        re.fullmatch(r'/[a-zA-Z0-9_./{}-]*', value) is not None)


def _capture_source_hashes(capture: dict) -> set[str]:
    scripts = capture.get('scripts', [])
    if not isinstance(scripts, list):
        return set()
    return {
        source_hash for script in scripts[:32] if isinstance(script, dict)
        for source_hash in [_sha(script.get('source_sha256'))]
        if source_hash is not None
    }


def _sha(value: Any) -> str | None:
    return value if isinstance(value, str) and _SHA256.fullmatch(value) else None


def _safe_location_refs(analysis: dict, source_hashes: set[str], allowed: set[str]) -> list[dict]:
    source = analysis.get('source') if isinstance(analysis, dict) else None
    captures = source.get('captures', []) if isinstance(source, dict) else []
    if not isinstance(captures, list):
        return []
    result = []
    seen = set()
    for capture in captures[-20:]:
        if not isinstance(capture, dict):
            continue
        capture_id = capture.get('capture_id')
        refs = capture.get('surface_references', [])
        if not isinstance(refs, list):
            continue
        for ref in refs[:64]:
            if not isinstance(ref, dict):
                continue
            source_hash = _sha(ref.get('source_sha256'))
            category = ref.get('category')
            path = ref.get('script_path_shape')
            line, column = ref.get('line'), ref.get('column')
            if (source_hash not in source_hashes or category not in allowed or
                    not _safe_script_path_shape(path) or
                    type(line) is not int or line < 1 or type(column) is not int or column < 1):
                continue
            key = (capture_id, source_hash, path, category, line, column)
            if key in seen:
                continue
            seen.add(key)
            result.append({
                'capture_id': capture_id if isinstance(capture_id, str) else None,
                'script_path_shape': path,
                'source_sha256': source_hash,
                'surface': category,
                'line': line,
                'column': column,
                'relationship': 'exact_source_digest_static_surface_only',
            })
            if len(result) >= 12:
                return result
    return result


def _captured_source_hashes(analysis: dict) -> set[str]:
    """Every script digest the capture itself carries.

    A capture is the page's own bytes as we read them. If the analysed bundle's hashes are
    all in here, the location we name is bound to source we actually hold - no executed
    probe needed, because the claim is about the code, not about a runtime effect.
    """
    source = analysis.get('source') if isinstance(analysis, dict) else None
    captures = source.get('captures', []) if isinstance(source, dict) else []
    if not isinstance(captures, list):
        captures = analysis.get('captures') if isinstance(analysis, dict) else []
    if not isinstance(captures, list):
        return set()
    hashes: set[str] = set()
    for capture in captures[-20:]:
        if not isinstance(capture, dict):
            continue
        for script in capture.get('scripts', [])[:32] if isinstance(capture.get('scripts'), list) else []:
            if isinstance(script, dict):
                digest = _sha(script.get('source_sha256'))
                if digest:
                    hashes.add(digest)
    return hashes


def _source_has_digest(analysis: dict, source_hashes: set[str]) -> bool:
    source = analysis.get('source') if isinstance(analysis, dict) else None
    captures = source.get('captures', []) if isinstance(source, dict) else []
    if not isinstance(captures, list):
        return False
    for capture in captures[-20:]:
        if not isinstance(capture, dict):
            continue
        scripts = capture.get('scripts', [])
        if not isinstance(scripts, list):
            continue
        for script in scripts[:32]:
            if isinstance(script, dict) and _sha(script.get('source_sha256')) in source_hashes:
                return True
    return False


_SANITIZATION_VOCABULARY = frozenset({'not_evaluated', 'observed_matching_sink',
    'absent_in_value_expression'})


def _safe_source_flow_refs(analysis: dict, source_hashes: set[str] | None,
                           allowed_sinks: set[str]) -> list[dict]:
    """Keep only source-digest-bound, de-identified static path candidates."""
    source = analysis.get('source') if isinstance(analysis, dict) else None
    captures = source.get('captures', []) if isinstance(source, dict) else []
    if not isinstance(captures, list):
        return []
    result, seen = [], set()
    for capture in captures[-20:]:
        if not isinstance(capture, dict):
            continue
        capture_hashes = _capture_source_hashes(capture)
        permitted_hashes = capture_hashes if source_hashes is None else capture_hashes & source_hashes
        if not permitted_hashes:
            continue
        paths = capture.get('source_sink_flow_paths', [])
        if not isinstance(paths, list):
            continue
        for row in paths[:32]:
            if not isinstance(row, dict):
                continue
            source_hash = _sha(row.get('source_sha256'))
            script_path = row.get('script_path_shape')
            source_category, sink_category = row.get('source_category'), row.get('sink_category')
            source_line, source_column = row.get('source_line'), row.get('source_column')
            sink_line, sink_column = row.get('sink_line'), row.get('sink_column')
            relation, hops = row.get('relation'), row.get('reaching_definition_hops')
            if (source_hash not in permitted_hashes or not isinstance(sink_category, str) or
                    sink_category not in allowed_sinks or not isinstance(source_category, str) or
                    source_category not in {'url_location', 'dom_input_value',
                        'http_response_json', 'http_response_text'} or
                    not _safe_script_path_shape(script_path) or
                    type(source_line) is not int or source_line < 1 or
                    type(source_column) is not int or source_column < 1 or
                    type(sink_line) is not int or sink_line < 1 or
                    type(sink_column) is not int or sink_column < 1 or
                    not isinstance(relation, str) or
                    relation not in {'expression_dependency', 'reaching_definition',
                        'resolved_call_parameter'} or
                    type(hops) is not int or not 0 <= hops <= 32 or
                    row.get('sanitization') not in _SANITIZATION_VOCABULARY or
                    row.get('control_flow') != 'not_evaluated'):
                continue
            key = (capture.get('capture_id'), source_hash, script_path, source_line,
                source_column, sink_category, sink_line, sink_column, relation, hops)
            if key in seen:
                continue
            seen.add(key)
            result.append({
                'capture_id': capture.get('capture_id') if isinstance(capture.get('capture_id'), str) else None,
                'script_path_shape': script_path,
                'source_sha256': source_hash,
                'source_category': source_category,
                'sink_category': sink_category,
                'source_line': source_line,
                'source_column': source_column,
                'sink_line': sink_line,
                'sink_column': sink_column,
                'relation': relation,
                'reaching_definition_hops': hops,
                'sanitization': row.get('sanitization'),
                'control_flow': 'not_evaluated',
                'relationship': ('static_same_script_resolved_call_candidate'
                    if relation == 'resolved_call_parameter'
                    else 'static_same_script_same_function_candidate'),
            })
            if len(result) >= 16:
                return result
    return result


def _guard_refs(value):
    """Bounded projection of the sink's own key check for the report.

    `scope` says how far the reading looked: the writing function itself, or one local helper it
    calls. Without it a reader cannot tell "checked here" from "checked one call away", and would
    not know when verifying by hand is warranted.
    """
    # `writer_local` is a real state: the only check found sits inside the writing function
    # itself, not on the call path that reaches it. Dropping it to `unknown` here erased the
    # distinction the analyser had just made, and the model then read "no evidence" for a
    # library whose guard does not cover the path.
    if not isinstance(value, dict) or value.get('state') not in {'present', 'absent', 'writer_local'}:
        return {'state': 'unknown', 'scope': 'unknown', 'checks': []}
    checks = []
    raw = value.get('checks')
    for row in (raw if isinstance(raw, list) else [])[:3]:
        if not isinstance(row, dict):
            continue
        literal, line = row.get('literal'), row.get('line')
        if literal in {'__proto__', 'constructor', 'prototype'} and type(line) is int and line > 0:
            entry = {'literal': literal, 'line': line}
            if isinstance(row.get('via'), str) and row['via']:
                entry['via'] = row['via'][:60]
            checks.append(entry)
    scope = value.get('scope')
    hops = value.get('hops')
    projected = {'state': value['state'],
                 'scope': scope if scope in {'function_body', 'local_helper', 'external_script', 'none'} else 'unknown',
                 'hops': hops if type(hops) is int else None,
                 'checks': checks}
    # Whether the check sits on the call path that reached the write. A guard found in the
    # writer alone may protect something else: lodash's `baseAssignValue` has
    # `key == '__proto__'` in both the patched and the unpatched build. Without this flag a
    # reader sees "guarded" for a library that is not guarded, and the report cannot be used
    # to decide anything.
    if value.get('on_call_chain') is True:
        projected['on_call_chain'] = True
    elif value.get('state') == 'writer_local':
        # Say plainly that the check does not cover this path, so a reader does not take
        # `present`-shaped evidence for protection.
        projected['on_call_chain'] = False
        projected['covers_this_path'] = False
        projected['note'] = ('The only check found is inside the writing function itself, not on '
                             'the call path that reaches it. It may guard a different concern; '
                             'this is not evidence that the path is protected.')
    return projected


def _excerpt_ref(value) -> dict | None:
    """Bounded projection of the code window the analyser cut from the same bytes.

    Kept narrow on purpose: this is a reading aid a model may quote, so it must stay small, stay
    tied to the script hash, and never read like a full source dump.
    """
    if not isinstance(value, dict):
        return None
    line, first, last = value.get('line'), value.get('first_line'), value.get('last_line')
    rows, sha = value.get('lines'), value.get('source_sha256')
    if (type(line) is not int or type(first) is not int or type(last) is not int or
            not 0 < first <= line <= last <= 1_000_000 or not isinstance(rows, list) or
            not isinstance(sha, str) or len(sha) != 64):
        return None
    pairs = []
    for row in rows[:32]:
        if (not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or
                not isinstance(row[1], str) or not first <= row[0] <= last):
            return None
        pairs.append([row[0], row[1][:200]])
    if not pairs:
        return None
    return {'line': line, 'first_line': first, 'last_line': last, 'lines': pairs,
            'source_sha256': sha, 'truncated': value.get('truncated') is True}


def _library_crossing_refs(crossing: dict | None) -> list[dict]:
    """Bounded location rows for the crossing, so the report can name the lines it claims.

    Two shapes reach this module and both must work: the raw analyser output carries
    `page_path` plus `candidates[{page_call_line, library_path, ...}]`, while the flattened
    projection carries one `{page_path_shape, call_line, library_path_shape, ...}` row.
    Reading only one of them is how the claim once shipped with an empty candidate list.
    """
    if not isinstance(crossing, dict):
        return []

    def _pair(page_path, call_line, library_path, library_function, library_line,
              source_category, source_line, guard=None, excerpt=None):
        numbers = (call_line, source_line, library_line)
        if (not _safe_script_path_shape(page_path) or not _safe_script_path_shape(library_path) or
                any(type(value) is not int or not 0 < value <= 1_000_000 for value in numbers) or
                not isinstance(library_function, str) or not library_function or
                not isinstance(source_category, str) or not source_category):
            return None
        window = _excerpt_ref(excerpt)
        return {
            'page_path': page_path,
            'page_call_line': call_line,
            'source_category': source_category,
            'source_line': source_line,
            'library_path': library_path,
            'library_function': library_function[:80],
            'library_line': library_line,
            'sink_guard': _guard_refs(guard),
        } | ({'excerpt': window} if window else {})

    rows = []
    raw = crossing.get('candidates')
    if isinstance(raw, list):
        for row in raw[:4]:
            if not isinstance(row, dict):
                continue
            built = _pair(crossing.get('page_path'), row.get('page_call_line'),
                row.get('library_path'), row.get('library_function'), row.get('library_line'),
                row.get('source_category'), row.get('source_line'), row.get('sink_guard'),
                row.get('excerpt'))
            if built:
                rows.append(built)
        return rows
    # Flattened projection: a single crossing, already reduced to one row.
    built = _pair(crossing.get('page_path_shape'), crossing.get('call_line'),
        crossing.get('library_path_shape'), crossing.get('library_function'),
        crossing.get('library_line'), crossing.get('source_category'),
        crossing.get('source_line'), crossing.get('sink_guard'), crossing.get('excerpt'))
    return [built] if built else []


def _library_crossing(analysis: dict) -> dict | None:
    """First bounded cross-script crossing the collector recorded, if any.

    Two shapes reach this module: the raw event bundle (`{'source': {'captures': ...}}`, the shape
    `_safe_source_flow_refs` reads) and the flattened projection returned by
    `project_source_analysis` (`{'captures': ...}`).  Reading only the first made the new location
    state unreachable even though the projection carried the crossing -- measured, not assumed.
    """
    if not isinstance(analysis, dict):
        return None
    # A third shape reaches this module: the stored analysis carries `library_crossing` at the
    # top level, not inside `captures`. Reading only the two nested shapes found nothing, so the
    # report shipped `sink_guard: unknown` for a crossing the analyser had already judged --
    # and the reader then went looking for source to decide what the analyser already knew.
    top = analysis.get('library_crossing')
    if isinstance(top, dict) and top.get('status') == 'static_library_sink_candidate':
        return top
    source = analysis.get('source')
    captures = (source.get('captures') if isinstance(source, dict) else None)
    if not isinstance(captures, list):
        captures = analysis.get('captures')
    if not isinstance(captures, list):
        return None
    # Newest first: a capture recorded later is a later reading of the same page, so it must
    # win. Scanning oldest-first meant a re-analysis never took effect -- the report kept
    # returning the first crossing ever recorded, even after the page or the reader changed.
    for capture in reversed(captures[-20:]):
        if not isinstance(capture, dict):
            continue
        crossing = capture.get('library_crossing')
        if isinstance(crossing, dict) and crossing.get('status') == 'static_library_sink_candidate':
            return crossing
    return None


def static_source_candidates(analysis: dict) -> list[dict]:
    """Expose capture-bound static paths without requiring a runtime oracle.

    These are source-review leads only. The status fields make it impossible to
    confuse a prototype operation in page JavaScript with an observed runtime
    mutation or a confirmed vulnerability.

    Public because two readers need the *same* derivation: the persisted task
    report and the DeepSeek task context. A second copy of this rule would let the
    two drift apart, and the drift would look like a disagreement between what the
    model was told and what the report says.
    """
    paths = _safe_source_flow_refs(analysis, None, _SOURCE_FLOW_SINKS)
    return [{**row, 'status': 'static_candidate_only',
        'runtime_effect': 'not_evaluated', 'finding_claim': False}
        for row in paths]


# Backwards-compatible alias: existing internal callers keep using the private name.
_static_source_candidates = static_source_candidates


def _flow_fact_text(rows: list) -> str:
    """Render the *already verified* static flow candidate as a bounded sentence.

    Measured 2026-11-03: `root_cause.summary` was a fixed placeholder even though
    `source_flow_refs` already carried real reaching-definition paths (source kind, sink
    kind, line numbers, hop count, script shape).  A placeholder tells a reader -- and a
    reviewing model -- nothing it can act on.  This projects the facts that exist and
    states the two things that are still not evaluated.  It never changes `status`:
    `established` still requires sanitization, control flow and runtime causality.
    """
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        return ''
    row = rows[0]
    source, sink = row.get('source_category'), row.get('sink_category')
    relation, hops = row.get('relation'), row.get('reaching_definition_hops')
    source_line, sink_line = row.get('source_line'), row.get('sink_line')
    if not (isinstance(source, str) and isinstance(sink, str) and isinstance(relation, str)):
        return ''
    if type(source_line) is not int or type(sink_line) is not int:
        return ''
    text = '静态数据流：%s(第%d行) → %s(第%d行)，关系 %s，%d 跳' % (
        source, source_line, sink, sink_line, relation,
        hops if type(hops) is int else 0)
    shape = row.get('script_path_shape')
    if _safe_script_path_shape(shape):
        text += '，脚本 %s' % shape
    extra = len(rows) - 1
    if extra > 0:
        text += '（另有 %d 条同类路径）' % extra
    return text + '；净化与条件可达未评估'


def project_structured_effect_assessment(task: dict, oracle: dict | None,
                                         event_rows: list, analysis: dict) -> dict:
    """Project bounded report fields from an oracle-backed task ledger.

    A completed matched suite confirms only the typed effect observed in that
    disposable evaluator. It intentionally does not emit severity, business
    impact, or a confirmed production vulnerability.
    """
    effect = oracle.get('effect_type') if isinstance(oracle, dict) else None
    effect_spec = _SUPPORTED_EFFECTS.get(effect)
    suite = bool(effect_spec and isinstance(oracle, dict) and
        oracle.get('oracle_suite_schema') == effect_spec.get('suite_schema', 'matched_control_suite_v1'))
    suite_passed = bool(suite and oracle.get('status') == 'confirmed_positive' and
        oracle.get('effect_gate') == 'passed' and oracle.get('fresh_reset') is True and
        oracle.get('matched_negative_violation_count') == 0 and
        oracle.get('model_detection_claim') is False and
        oracle.get('purpose') == 'disposable_evaluator_only' and
        oracle.get('case_statuses') == {
            'candidate': 'confirmed_positive', 'reference': 'confirmed_positive',
            'negative': 'matched_negative', 'ASK': 'not_evaluated'})
    if suite_passed and effect == 'prototype_mutation_object_scoped':
        suite_passed = (oracle.get('fixture_profile') == 'prototype_matched_suite_v1' and
            oracle.get('effect_scope') == 'fixture_target_object_prototype_only' and
            oracle.get('global_object_prototype_changed') is False)

    if oracle is None:
        assessment_status = 'not_evaluated'
    elif effect_spec is None:
        assessment_status = 'unsupported_effect_type'
    elif suite_passed:
        assessment_status = 'typed_effect_confirmed'
    elif oracle.get('status') == 'confirmed_positive':
        assessment_status = 'candidate'
    elif oracle.get('status') == 'candidate':
        # A single graded observation. The worker's own contract says this verdict can correlate a
        # location but can never confirm a vulnerability, so it lands on the same conservative label:
        # still only a candidate, never a confirmation.
        assessment_status = 'candidate'
    elif oracle.get('status') == 'matched_negative':
        assessment_status = 'matched_negative'
    else:
        assessment_status = 'incomplete'

    observed_by_id = {}
    observed_by_hash = {}
    for row in event_rows:
        if isinstance(row, dict):
            kind, payload = row.get('type'), row.get('payload', {})
        else:
            try:
                kind, payload = row[0], row[1]
            except (IndexError, KeyError, TypeError):
                continue
        if kind != 'action_observed' or not isinstance(payload, dict):
            continue
        action_id = payload.get('action_id')
        evidence_hash = payload.get('evidence_sha256')
        receipt = payload.get('receipt')
        if isinstance(action_id, str) and isinstance(receipt, dict):
            observed_by_id[action_id] = receipt
            if _sha(evidence_hash):
                observed_by_hash[evidence_hash] = receipt

    lane_ids = {lane: [] for lane in _LANES}
    lane_hashes = {lane: [] for lane in _LANES}
    if suite_passed:
        raw_ids = oracle.get('case_action_ids', {})
        raw_hashes = oracle.get('case_evidence_sha256', {})
        if isinstance(raw_ids, dict) and isinstance(raw_hashes, dict):
            for lane in _LANES:
                ids = raw_ids.get(lane)
                hashes = raw_hashes.get(lane)
                if isinstance(ids, list) and isinstance(hashes, list) and len(ids) == len(hashes):
                    lane_ids[lane] = [value for value in ids if isinstance(value, str)]
                    lane_hashes[lane] = [value for value in hashes if _sha(value)]
    elif isinstance(oracle, dict):
        for evidence_hash in oracle.get('evidence_sha256', []):
            if _sha(evidence_hash) and evidence_hash in observed_by_hash:
                receipt = observed_by_hash[evidence_hash]
                action_id = receipt.get('action_id')
                if isinstance(action_id, str):
                    lane_ids['candidate'].append(action_id)
                    lane_hashes['candidate'].append(evidence_hash)

    candidate_receipts = [observed_by_id.get(action_id) for action_id in lane_ids['candidate']]
    reference_receipts = [observed_by_id.get(action_id) for action_id in lane_ids['reference']]
    positive_receipts = candidate_receipts + reference_receipts
    source_hashes = {
        value for receipt in positive_receipts if isinstance(receipt, dict)
        for value in [_sha((receipt.get('target_attestation') or {}).get('source_sha256'))]
        if value is not None
    }
    source_hash_consistent = len(source_hashes) == 1 and all(
        isinstance(receipt, dict) and
        _sha((receipt.get('target_attestation') or {}).get('source_sha256')) in source_hashes
        for receipt in positive_receipts)
    locations = _safe_location_refs(analysis, source_hashes if source_hash_consistent else set(),
        effect_spec['candidate_surfaces'] if effect_spec else set())
    source_flow_refs = _safe_source_flow_refs(analysis,
        source_hashes if source_hash_consistent else set(),
        effect_spec['candidate_surfaces'] if effect_spec else set())
    static_source_candidates = _static_source_candidates(analysis)
    source_capture_correlated = bool(source_hash_consistent and
        _source_has_digest(analysis, source_hashes))

    evidence = {
        lane: [{'action_id': action_id, 'evidence_sha256': evidence_hash}
               for action_id, evidence_hash in zip(lane_ids[lane], lane_hashes[lane])]
        for lane in _LANES
    }
    if suite_passed:
        typed_effect = {
            'status': 'confirmed_in_disposable_evaluator',
            'type': effect,
            'authority': 'independent_browser_oracle',
            'fresh_reset': True,
            'matched_negative_violations': 0,
        }
    elif assessment_status == 'candidate':
        typed_effect = {'status': 'candidate_only', 'type': effect, 'authority': 'lane_observation'}
    elif assessment_status == 'matched_negative':
        typed_effect = {'status': 'not_observed_in_matched_negative', 'type': effect}
    else:
        typed_effect = {'status': 'not_evaluated', 'type': effect if effect_spec else None}

    crossing = _library_crossing(analysis)
    # The sink the crossing resolved to, if any. Used by both tracks below.
    candidate_function = crossing.get('library_function') if isinstance(crossing, dict) else None
    candidate_line = crossing.get('library_line') if isinstance(crossing, dict) else None
    # A captured page whose own bytes hash to the analysed bundle is enough to place a
    # location. Requiring an executed probe receipt for a *static* location conflated two
    # different claims: "this code path exists in the source we read" and "this path was
    # driven at runtime". The first is provable from the capture alone; the second is the
    # website's job, not ours. `source_capture_bound` records that distinction explicitly.
    source_capture_bound = bool(_captured_source_hashes(analysis))
    if source_flow_refs and source_hash_consistent:
        location_state = 'static_dataflow_candidate_correlated'
    elif crossing and source_hash_consistent:
        # A page hands a tainted value to a *web-visible* library whose body writes a data-derived
        # key.  This is a location, not a verdict: the crossing carries its own `does_not_prove`.
        location_state = 'static_library_sink_correlated'
    elif crossing and source_capture_bound:
        # Same crossing, read from the captured bundle itself rather than an executed receipt.
        # Still a location, still not a verdict.
        location_state = 'static_library_sink_captured'
    elif locations and source_hash_consistent:
        location_state = 'static_surface_correlated_not_dataflow_proven'
    elif locations and source_capture_bound:
        location_state = 'static_surface_captured_not_dataflow_proven'
    elif source_capture_correlated:
        location_state = 'source_correlated_no_supported_sink'
    else:
        location_state = 'not_correlated_to_oracle_source'

    flow_fact = _flow_fact_text(source_flow_refs)
    if suite_passed:
        impact = {
            'status': 'evaluator_only',
            'summary': ('隔离页面中的目标对象原型变化已复现；全局 Object.prototype 未变化，产品端业务影响未评估。'
                if effect == 'prototype_mutation_object_scoped' else
                '隔离靶场中的浏览器 typed effect 已复现；真实业务影响未评估。'),
        }
        if effect == 'prototype_mutation_object_scoped':
            root_cause = {
                'status': 'not_established',
                'summary': ('隔离页面中，受控输入改变了目标对象的原型关系并暴露继承属性；全局 Object.prototype 未改变。'
                    '产品代码中的输入可控性、跨对象传播和业务因果尚未建立。'),
            }
            remediation = {
                'status': 'review_guidance',
                'summary': ('检查不可信键和值是否进入 __proto__/prototype 写入或 setPrototypeOf 调用；'
                    '按业务结构使用键白名单或 own-property 映射，并以具体数据流验证修复。'),
            }
        else:
            response_flow = any(row.get('source_category') in {
                'http_response_json', 'http_response_text'} for row in source_flow_refs)
            root_cause = {
                'status': 'not_established',
                'summary': ('静态图观察到 HTTP 响应值经已解析函数参数流向 DOM 标记写入的候选路径；服务端是否回显用户输入、净化、控制流与运行时因果仍未评估。'
                    if response_flow else
                    '静态图观察到同一脚本中的输入→DOM 标记写入候选路径；净化、控制流与运行时因果仍未评估。'
                    if source_flow_refs else
                    '静态语法位置与执行源码摘要一致，但没有可关联的局部 source-to-sink 路径。'),
            }
            remediation = {
                'status': 'review_guidance',
                'summary': '若不需要富文本，优先使用 textContent / DOM text API；确需 HTML 时采用经过审查的 allowlist sanitizer。',
            }
    else:
        impact = {'status': 'not_assessed', 'summary': '没有通过的同任务 typed 正负对照。'}
        root_cause = {'status': 'not_established', 'summary': '缺少独立验证与 source-to-sink 证据。'}
        remediation = {'status': 'not_assessed', 'summary': '没有生成漏洞修复结论。'}

    if flow_fact and isinstance(root_cause, dict):
        base = (root_cause.get('summary') or '').rstrip('。；')
        root_cause = {**root_cause, 'summary': (base + '。' if base else '') + flow_fact}

    # Two tracks, because "this code is unsafe" and "this site is exploitable" are different
    # claims. The old report had one axis and forced a choice between calling every dangerous
    # pattern a vulnerability and refusing to report anything not personally exploited.
    #
    # Each half is a fact the ledger already holds, or None when it was never performed.
    # None must stay None: "not done" is not "done and negative".
    #
    # The black-box halves come from `finding_track_evidence` events, which the probe tools
    # write when they actually run something. Newest wins: a later run is a later reading.
    probe_evidence = {}
    for row in event_rows:
        if isinstance(row, dict):
            kind, payload = row.get('type'), row.get('payload', {})
        else:
            try:
                kind, payload = row[0], row[1]
            except (IndexError, KeyError, TypeError):
                continue
        if kind != 'finding_track_evidence' or not isinstance(payload, dict):
            continue
        track, half = payload.get('track'), payload.get('half')
        observation = payload.get('observation')
        if track in ('code_risk', 'site_exploitability') and half in ('white_box', 'black_box'):
            if isinstance(observation, dict) and observation:
                probe_evidence[(track, half)] = observation

    risk_white = None
    if crossing and source_capture_bound:
        risk_white = {
            'served_bytes_sha256': sorted(_captured_source_hashes(analysis))[:4],
            'pattern': 'page passes a user-controlled value to a library that writes a data-derived key',
            'sink': '%s:%s' % (candidate_function, candidate_line),
        }
    risk_black = probe_evidence.get(('code_risk', 'black_box'))
    risk_evidence = TrackEvidence(
        white_box=risk_white,
        black_box=risk_black,
        matched_negative_clean=(risk_black.get('negative_clean')
                                if isinstance(risk_black, dict) else None),
        notes=['黑盒这一半是在隔离环境里复现页面实际下发的字节，不是访问站点本身。'],
        # What a reviewer re-runs: the call shape, against the exact library bytes.
        payload=(risk_black.get('call_shape') if isinstance(risk_black, dict) else None),
        steps=([
            f"在隔离环境里加载页面实际下发的 {risk_black.get('library_path')}",
            f"调用 {risk_black.get('call_shape')}",
            '新建一个空对象，读一次 canary 键，确认被污染',
            f"对已修复的同名构建重复同一调用（复现结果：{risk_black.get('negative_control', {}).get('reproduced')}）",
        ] if isinstance(risk_black, dict) else []),
        evidence_hashes=({k: v for k, v in {
            'served_library_sha256': (risk_black or {}).get('library_sha256'),
            'library_version': (risk_black or {}).get('library_version'),
        }.items() if v} if isinstance(risk_black, dict) else {}),
    )

    # The white-box half answers one question: does the page's own code hand a
    # user-controlled value to the sink? Two different shapes can answer it, and only one
    # was accepted before.
    #
    #   * a library crossing -- the analyser followed a page call into a library that writes
    #     a data-derived key. This is the prototype-pollution shape.
    #   * a recorded white-box observation -- someone read the page's template and found the
    #     unescaped interpolation that reaches the sink. A template XSS has no library
    #     crossing at all, so requiring one meant the white-box half could never be filled
    #     for that class, and the track stayed `exploit_unproven` no matter what was proven.
    #
    # The recorded observation is held to the same standard as the crossing: it must name
    # the sink and the page location, and it must be bound to captured source bytes.
    exploit_white = None
    if crossing and source_capture_bound:
        exploit_white = {
            'page_path': crossing.get('page_path'),
            'page_call_line': crossing.get('page_call_line'),
            'source_line': crossing.get('source_line'),
            'sink': '%s:%s' % (candidate_function, candidate_line),
            'guard': _guard_refs(crossing.get('sink_guard')),
        }
    if exploit_white is None and source_capture_bound:
        recorded_white = probe_evidence.get(('site_exploitability', 'white_box'))
        if isinstance(recorded_white, dict) and recorded_white.get('sink'):
            # Keep only what the report can defend: a named sink, where in the page it is
            # reached, and the captured bytes it was read from. Anything else is the
            # caller's prose, which is not evidence.
            exploit_white = {
                'sink': str(recorded_white.get('sink'))[:120],
                'page_path': recorded_white.get('page_path'),
                'source_line': recorded_white.get('source_line'),
                'pattern': str(recorded_white.get('pattern') or '')[:200] or None,
                'guard': _guard_refs(recorded_white.get('guard')),
                'basis': 'recorded_white_box_observation',
            }
    # Prefer a recorded drive of the page; fall back to a passed matched suite, which is the
    # same shape of evidence produced by the evaluator.
    exploit_black = probe_evidence.get(('site_exploitability', 'black_box'))
    if exploit_black is None and suite_passed:
        exploit_black = {
            'method': 'matched control suite in a disposable evaluator',
            'effect_observed': True,
            'matched_negative_violations': oracle.get('matched_negative_violation_count'),
            'fresh_reset': oracle.get('fresh_reset') is True,
            'negative_clean': oracle.get('matched_negative_violation_count') == 0,
        }
    # Did the observed effect carry its own proof?
    #
    # A canary is the clear case: the payload names a random global that the page has never
    # seen, so the only way that global becomes 1 is that the payload ran as script. Nothing
    # else on the page could have set it. An effect like that does not need a matched negative
    # to mean something -- the negative is how a fixture proves its own harness, not how a real
    # site's execution becomes believable.
    #
    # A prototype-pollution effect is different: a key becoming inheritable could also come
    # from the page's own code, so without a clean control it stays unproven.
    exploit_self_proving = False
    if isinstance(exploit_black, dict):
        method = str(exploit_black.get('method') or '').lower()
        canary_fired = exploit_black.get('canary') is not None and \
            exploit_black.get('effect_observed') is True
        if 'xss' in method and canary_fired:
            exploit_self_proving = True

    exploit_evidence = TrackEvidence(
        white_box=exploit_white,
        black_box=exploit_black,
        matched_negative_clean=(exploit_black.get('negative_clean')
                                if isinstance(exploit_black, dict) else None),
        effect_self_proving=exploit_self_proving,
        notes=(['负面对照是同一个页面跑在必须保持干净的构建上。']
               if not exploit_self_proving else
               ['这个效果自带证明：载荷里写了一个随机 canary 名，页面不可能自己设置它。',
                '真实站点没有“修复版”可对照，所以负面对照未执行；这不影响“载荷确实执行了”这一事实。']),
        payload=(exploit_black.get('path_value') if isinstance(exploit_black, dict) else None),
        steps=([
            # `crossing` is None when the task has no page analysis yet -- a real site that
            # was bound but never analysed. Reading through it raised AttributeError and the
            # whole report endpoint answered 500, so the evidence panel showed nothing at all
            # instead of showing "no crossing recorded".
            f"在任务浏览器里打开 {(crossing or {}).get('page_path') or '/'}",
            f"把页面的路径输入框填成 {exploit_black.get('path_value')}",
            '提交表单，让页面自己把值写进 sink',
            '从页面外新建一个空对象，读 canary 键，确认原型已被污染',
            '对已修复的构建重复同样的操作，确认不再发生',
        ] if isinstance(exploit_black, dict) and not exploit_self_proving else
        [
            f"在任务浏览器里打开 {(crossing or {}).get('page_path') or '/'}",
            f"把载荷 {exploit_black.get('path_value')} 送进页面的 sink",
            '载荷里带一个随机 canary 名，页面不可能自己设置它',
            '触发事件，读回 canary：为 1 说明载荷作为脚本执行了',
        ] if isinstance(exploit_black, dict) else []),
        evidence_hashes=({k: v for k, v in {
            'served_page_sha256': (sorted(_captured_source_hashes(analysis)) or [None])[0],
            'sink': f"{candidate_function}:{candidate_line}",
        }.items() if v} if isinstance(exploit_black, dict) else {}),
    )
    tracks = combine(code_risk_verdict(risk_evidence), site_exploit_verdict(exploit_evidence))

    return {
        'schema': SCHEMA,
        'status': assessment_status,
        # Two independent verdicts. `vulnerability_finding_confirmed` stays False on purpose:
        # a code risk is not a vulnerability, and this projection never runs the site.
        'finding_tracks': tracks,
        'title': effect_spec['title'] if effect_spec else None,
        'classification': effect_spec['class'] if effect_spec else None,
        'vulnerability_finding_confirmed': False,
        'target_origin': task.get('target_origin') if isinstance(task, dict) else None,
        'severity': {'status': 'not_assessed', 'value': None},
        'scope': 'disposable_evaluator_only' if suite_passed else 'task_lane_observation',
        'typed_effect': typed_effect,
        'affected_location': {
            'status': location_state,
            'candidates': (_library_crossing_refs(crossing)
                if location_state in {'static_library_sink_correlated', 'static_library_sink_captured'}
                else locations),
            'dataflow_proof': 'static_candidate_path_only' if source_flow_refs else 'not_provided',
            'dataflow_candidates': source_flow_refs,
            'source_binding': ('executed_receipt' if source_hash_consistent
                else 'captured_bundle' if source_capture_bound else 'none'),
        },
        'static_source_candidates': static_source_candidates,
        # Where a page hands a value to a web-visible library that writes a data-derived key.
        # Present whenever the analyser saw one, independent of oracle correlation: the rows are
        # locations, and hiding them behind a missing oracle is how the report once said
        # 'not correlated' while a crossing existed.
        'static_cross_script_locations': _library_crossing_refs(crossing),
        'impact': impact,
        'reproduction': {
            'status': 'matched_suite_passed' if suite_passed else 'incomplete_or_unmatched',
            'fresh_reset': bool(suite_passed and oracle.get('fresh_reset') is True),
            'case_statuses': oracle.get('case_statuses') if suite_passed else None,
            'evidence': evidence,
        },
        'root_cause': root_cause,
        'remediation': remediation,
        'accuracy_evaluated': False,
        'limitations': [
            'typed effect confirmation is limited to this isolated evaluator',
            ('static prototype paths do not establish untrusted input control, cross-object propagation, runtime causality, or production business impact'
                if effect == 'prototype_mutation_object_scoped' and source_flow_refs else
             'static data-flow candidates do not establish user controllability, server-side response relation, sanitizer safety, runtime causality, or production business impact'
                if source_flow_refs else 'no source-to-sink data-flow path was correlated to the evaluator source digest'),
            *(['explicit prototype-member/setPrototypeOf paths are static candidates only; prototype mutation and exploitability were not evaluated']
              if any(row.get('sink_category') in {'prototype_member_write', 'prototype_set_operation'}
                  for row in static_source_candidates) else []),
            'model detection accuracy is not evaluated',
        ],
    }
