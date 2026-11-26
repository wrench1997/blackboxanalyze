"""Narrow task-bound entry points for disposable SQL shape lanes."""
from __future__ import annotations

import hashlib
import time
from typing import Any, Mapping


def _planning_receipt_kind(receipt: Mapping[str, Any]) -> str | None:
    """Return the signed plan kind accepted by this bounded SQL adapter."""
    from .audit_runtime_contract import verify_signed
    for kind in ('abstract_planner', 'abstract_feedback_plan'):
        if verify_signed(receipt, kind):
            return kind
    return None


def sql_candidate_feedback_execution(report: Mapping[str, Any], *, store: Any,
        task_id: str, grant: Mapping[str, Any], target: Any,
        plan_receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Select one committed candidate HTTP receipt for feedback, excluding oracle data.

    The scanner report contains typed evaluator outcomes. This helper deliberately
    selects only the BrowserView's raw-free request/response receipt and never
    returns the scanner report or its oracle projection to the planner.
    """
    from .audit_runtime_contract import digest, verify_signed
    from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
        is_active_probe_sql_post_profile)
    from .audit_strategy_registry import active_sql_profile_for_strategy

    target_attestation=getattr(target,'attestation',None)
    if (_planning_receipt_kind(plan_receipt) is None or
            not verify_signed(grant,'local_preflight') or
            not isinstance(report, Mapping) or not isinstance(target_attestation,Mapping) or
            not isinstance(getattr(target,'session_id',None),str) or not target.session_id):
        raise ValueError('sql_feedback_candidate_source_invalid')
    profile = target_attestation.get('fixture_profile')
    get_lane = is_active_probe_sql_get_profile(profile)
    post_lane = is_active_probe_sql_post_profile(profile)
    if (not (get_lane or post_lane) or grant['body'].get('task_id')!=task_id or
            grant['body'].get('origin')!=target.origin or
            grant['body'].get('session_id')!=target.session_id or
            grant['body'].get('target_attestation')!=target_attestation or
            active_sql_profile_for_strategy(plan_receipt['body'].get('plan', {}).get('rule_ir')) != profile):
        raise ValueError('sql_feedback_candidate_profile_mismatch')

    expected_method = 'GET' if get_lane else 'POST'
    expected_path_hash = hashlib.sha256(b'/vuln/sql-search').hexdigest()
    candidates = []
    for probe in report.get('probes', []):
        if not isinstance(probe, Mapping) or probe.get('status') != 'sent':
            continue
        joined = probe.get('task_browser_receipts')
        roles = joined.get('roles') if isinstance(joined, Mapping) else None
        reference = roles.get('candidate') if isinstance(roles, Mapping) else None
        if (not isinstance(joined, Mapping) or joined.get('complete') is not True or
                not isinstance(reference, Mapping) or reference.get('task_id') != task_id or
                reference.get('preflight_sha256') != digest(grant['body']) or
                reference.get('session_id') != target.session_id or
                reference.get('execution_surface') != 'electron_visible_browserview_session_fetch' or
                not isinstance(reference.get('action_id'), str) or
                not isinstance(reference.get('receipt_sha256'), str)):
            continue
        candidates.append(reference)
    if not candidates:
        raise ValueError('sql_feedback_candidate_receipt_missing')

    events = store.event_list(task_id, limit=500)
    for reference in candidates:
        observed = next((row['payload'] for row in events
            if row['type'] == 'action_observed' and
            row['payload'].get('action_id') == reference['action_id']), None)
        receipt = observed.get('signed_receipt') if isinstance(observed, Mapping) else None
        if (not verify_signed(receipt, 'adapter_execution') or
                digest(receipt) != reference['receipt_sha256']):
            continue
        body = receipt['body']
        observation = body.get('observation')
        if (body.get('task_id') != task_id or
                body.get('preflight_sha256') != digest(grant['body']) or
                body.get('session_id') != target.session_id or
                body.get('target_attestation') != target_attestation or
                body.get('action_id') != reference['action_id'] or
                not isinstance(observation, Mapping) or
                observation.get('plan_receipt_sha256') != digest(plan_receipt['body']) or
                observation.get('method') != expected_method or
                observation.get('path_sha256') != expected_path_hash or
                observation.get('raw_request_persisted') is not False or
                observation.get('raw_response_persisted') is not False):
            continue
        if get_lane and observation.get('query_field_names') != ['q']:
            continue
        if post_lane and (observation.get('query_field_names') != [] or
                observation.get('content_type') != 'application/x-www-form-urlencoded'):
            continue
        return receipt
    raise ValueError('sql_feedback_candidate_execution_unbound')


async def run_task_bound_sql_active_probe(*, store: Any, broker: Any,
        task_id: str, grant: Mapping[str, Any], target: Any,
        operator_confirmed: bool, plan_receipt: Mapping[str, Any],
        strategy_variant: str | None = None) -> dict[str, Any]:
    """Run one exactly attested SQL GET or POST fixture through task Chromium.

    This is an adapter building block, not a public/general URL scanner entry
    point. The caller owns the live task lifecycle and must obtain its current
    signed preflight grant before invoking this function.
    """
    from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
        is_active_probe_sql_post_profile)
    from .audit_runtime_contract import digest, verify_signed
    from .audit_strategy_registry import (ACTIVE_SQL_GET_RESPONSE_SHAPE,
        ACTIVE_SQL_POST_RESPONSE_SHAPE,active_sql_profile_for_strategy,
        active_sql_probe_variant)
    from .codex_vuln_lab_adapter import ADAPTER_NAME
    from .lab_active_probe import run_active_lab_scan, _sha256

    if operator_confirmed is not True:
        raise ValueError("active_probe_operator_confirmation_required")
    if not verify_signed(grant,'local_preflight'):
        raise ValueError('active_probe_preflight_receipt_required')
    profile=getattr(target, "attestation", {}).get("fixture_profile")
    active_get=is_active_probe_sql_get_profile(profile)
    active_post=is_active_probe_sql_post_profile(profile)
    if not (active_get or active_post):
        raise ValueError("active_probe_sql_fixture_required")
    expected_broad_strategy=(ACTIVE_SQL_GET_RESPONSE_SHAPE if active_get else
        ACTIVE_SQL_POST_RESPONSE_SHAPE)
    plan_kind=_planning_receipt_kind(plan_receipt)
    if plan_kind is None:
        raise ValueError('active_probe_plan_receipt_required')
    plan = plan_receipt['body']
    if (plan.get('task_id') != task_id or plan.get('plan', {}).get('action') not in {'ASSEMBLE','REPAIR'} or
            active_sql_profile_for_strategy(plan.get('plan', {}).get('rule_ir'))!=profile or
            plan.get('execution_authorized') is not False or plan.get('missing_axes') or
            plan.get('expires_at', 0) <= time.time()):
        raise ValueError('active_probe_plan_receipt_scope_mismatch')
    if plan_kind=='abstract_feedback_plan':
        grant_body=grant.get('body',{}) if isinstance(grant,Mapping) else {}
        if (plan.get('execution_authorized') is not False or
                plan.get('new_model_forwards')!=0 or
                plan.get('strategy_changed') is not True or
                plan.get('parent_plan_sha256')!=grant_body.get('successor_parent_plan_sha256') or
                digest(plan)!=grant_body.get('successor_feedback_plan_sha256') or
                plan.get('execution_sha256')!=grant_body.get('successor_execution_sha256') or
                plan.get('action_id')!=grant_body.get('successor_action_id')):
            raise ValueError('active_probe_feedback_plan_lineage_mismatch')
    plan_strategy=plan['plan']['rule_ir']
    expected_variant=active_sql_probe_variant(plan_strategy)
    if (plan_strategy==expected_broad_strategy and strategy_variant is None):
        pass  # Backward-compatible full bounded scan for old broad Rule-IR callers.
    elif expected_variant is not None and strategy_variant==expected_variant:
        pass
    else:
        raise ValueError('active_probe_plan_variant_mismatch')
    if active_get:
        from .audit_browser_http_transport import task_bound_browser_get_transport
        transport=task_bound_browser_get_transport(store=store,broker=broker,
            task_id=task_id,grant=grant,target=target,operator_confirmed=True,
            max_requests=64,plan_receipt=plan_receipt)
    else:
        from .audit_browser_http_transport import task_bound_browser_sql_post_transport
        transport=task_bound_browser_sql_post_transport(store=store,broker=broker,
            task_id=task_id,grant=grant,target=target,operator_confirmed=True,
            max_requests=64,plan_receipt=plan_receipt)
    report = await run_active_lab_scan(
        target.origin + "/",
        operator_confirmed=True,
        allow_stateful=False,
        adapter_name=ADAPTER_NAME,
        model_mode="off",
        families=("sql_injection",),
        # The source-bound fixture has two fixed routes. Keeping each pass to
        # those two routes leaves a deterministic ten-action ceiling (five
        # typed roles per route) and a reserved second-pass budget.
        max_routes=2,
        max_probes=2,
        http_transport=transport,
        require_task_browser_execution_receipts=True,
        probe_variant=strategy_variant,
    )
    report["task_browser_execution"].update({
        "task_id": task_id,
        "preflight_sha256": digest(grant["body"]),
        "transport_request_count": transport.request_count,
        "scope": profile,
    })
    report["safety"]["task_bound_visible_browser_required"] = True
    report["safety"]["deepseek_or_model_forward_used_for_probe_selection"] = False
    # This fixture lane demonstrates transport/oracle plumbing only. It is not
    # a model-accuracy result and cannot promote a vulnerability claim.
    report["promotion"] = {
        "training": False, "memory": False, "payload_catalog": False,
        "vulnerability_claim": False,
    }
    report["evidence_sha256"]=_sha256({key:value for key,value in report.items()
        if key!='evidence_sha256'})
    return report


async def run_task_bound_sql_get_active_probe(**kwargs):
    """Compatibility entry point for the original, unchanged GET-only lane."""
    target=kwargs.get('target')
    from .audit_fixture_profiles import is_active_probe_sql_get_profile
    if not is_active_probe_sql_get_profile(
            getattr(target,'attestation',{}).get('fixture_profile')):
        raise ValueError('active_probe_sql_get_fixture_required')
    return await run_task_bound_sql_active_probe(**kwargs)


def summarize_task_bound_sql_probe(report: Mapping[str, Any], *, task_id: str,
        grant: Mapping[str, Any], target: Any,
        plan_receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a minimal task ledger projection; never persist the scanner report."""
    from .audit_runtime_contract import digest, _signature, verify_signed
    from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
        is_active_probe_sql_post_profile)
    from .audit_strategy_registry import (ACTIVE_SQL_GET_RESPONSE_SHAPE,
        ACTIVE_SQL_POST_RESPONSE_SHAPE,active_sql_profile_for_strategy,
        active_sql_probe_variant)
    from .lab_active_probe import _sha256

    report_target=report.get('target') if isinstance(report, Mapping) else None
    plan_kind=_planning_receipt_kind(plan_receipt)
    if (not isinstance(report, Mapping) or report.get('schema_version') != 'sift-lab-active-scan-v1' or
            not verify_signed(grant,'local_preflight') or
            not (is_active_probe_sql_get_profile(target.attestation.get('fixture_profile')) or
                is_active_probe_sql_post_profile(target.attestation.get('fixture_profile'))) or
            not isinstance(report_target, Mapping) or report_target.get('origin') != target.origin or
            report.get('probe_families') != ['sql_injection'] or
            plan_kind is None):
        raise ValueError('active_probe_summary_scope_invalid')
    plan = plan_receipt['body']
    expected_profile=target.attestation.get('fixture_profile')
    selected_strategy=plan.get('plan',{}).get('rule_ir')
    grant_body=grant.get('body',{}) if isinstance(grant,Mapping) else {}
    if (plan.get('task_id') != task_id or
            active_sql_profile_for_strategy(selected_strategy)!=expected_profile or
            grant.get('body', {}).get('task_id') != task_id or
            grant.get('body', {}).get('session_id') != target.session_id or
            grant.get('body', {}).get('target_attestation') != target.attestation):
        raise ValueError('active_probe_summary_lineage_invalid')
    if plan_kind=='abstract_feedback_plan' and (
            plan.get('execution_authorized') is not False or
            plan.get('new_model_forwards')!=0 or
            plan.get('strategy_changed') is not True or
            plan.get('parent_plan_sha256')!=grant_body.get('successor_parent_plan_sha256') or
            plan.get('execution_sha256')!=grant_body.get('successor_execution_sha256') or
            plan.get('action_id')!=grant_body.get('successor_action_id') or
            digest(plan)!=grant_body.get('successor_feedback_plan_sha256')):
        raise ValueError('active_probe_summary_feedback_lineage_invalid')
    selected_variant=active_sql_probe_variant(selected_strategy)
    if selected_variant is not None:
        sent=[probe for probe in report.get('probes',[])
            if isinstance(probe,Mapping) and probe.get('status')=='sent']
        if (len(sent)!=report.get('counts',{}).get('sent') or len(sent)>8 or
                any(probe.get('variant')!=selected_variant for probe in sent)):
            raise ValueError('active_probe_summary_variant_mismatch')
    safety = report.get('safety', {})
    if (report.get('task_browser_execution', {}).get('required_for_confirmation') is not True or
            report.get('task_browser_execution', {}).get('scope') != target.attestation.get('fixture_profile') or
            report.get('task_browser_execution', {}).get('task_browser_receipt_join_failures') != 0 or
            report.get('reset', {}).get('fresh_reset_proof_available') is not True or
            safety.get('external_network') is not False or safety.get('credentials_accessed') is not False or
            safety.get('raw_response_body_stored') is not False or
            safety.get('model_context_includes_wire_payload') is not False or
            safety.get('task_bound_visible_browser_required') is not True or
            report.get('promotion') != {'training': False, 'memory': False,
                'payload_catalog': False, 'vulnerability_claim': False}):
        raise ValueError('active_probe_summary_safety_gate_failed')
    counts = report.get('counts')
    count_keys = {'routes','planned','sent','blocked','adapter_required','candidate',
        'clean','abstain','confirmed_positive'}
    if (not isinstance(counts, Mapping) or set(counts) != count_keys or
            any(type(counts[key]) is not int or counts[key] < 0 for key in count_keys) or
            counts['routes'] > 8 or counts['planned'] > 8 or
            counts['sent'] != sum(1 for row in report.get('probes', [])
                if isinstance(row, Mapping) and row.get('status') == 'sent') or
            counts['confirmed_positive'] > counts['sent']):
        raise ValueError('active_probe_summary_counts_invalid')
    report_hash = report.get('evidence_sha256')
    unsigned_report={key:value for key,value in report.items() if key!='evidence_sha256'}
    if (not isinstance(report_hash, str) or len(report_hash) != 64 or
            any(c not in '0123456789abcdef' for c in report_hash) or
            report_hash!=_sha256(unsigned_report)):
        raise ValueError('active_probe_summary_evidence_invalid')
    action_ids=[];evidence=[];positive_count=0;positive_probes=[]
    for probe in report.get('probes', []):
        if not isinstance(probe, Mapping) or probe.get('status') != 'sent':
            continue
        joined=probe.get('task_browser_receipts')
        roles=joined.get('roles') if isinstance(joined, Mapping) else None
        if (not isinstance(joined, Mapping) or joined.get('complete') is not True or
                joined.get('same_task_preflight_session') is not True or
                joined.get('distinct_task_actions') is not True or
                not isinstance(roles, Mapping) or set(roles) != {'reset','reference','candidate','replay','negative'}):
            raise ValueError('active_probe_summary_receipt_join_incomplete')
        for role in ('reset','reference','candidate','replay','negative'):
            ref=roles[role]
            if (not isinstance(ref, Mapping) or ref.get('task_id') != task_id or
                    ref.get('preflight_sha256') != digest(grant['body']) or
                    ref.get('session_id') != target.session_id or
                    ref.get('execution_surface') != 'electron_visible_browserview_session_fetch' or
                    not isinstance(ref.get('action_id'), str) or not ref.get('action_id') or
                    not isinstance(ref.get('receipt_sha256'), str) or len(ref['receipt_sha256']) != 64 or
                    any(c not in '0123456789abcdef' for c in ref['receipt_sha256'])):
                raise ValueError('active_probe_summary_receipt_binding_invalid')
            action_ids.append(ref['action_id']);evidence.append(ref['receipt_sha256'])
        oracle=probe.get('typed_oracle', {})
        if (probe.get('decision') == 'confirmed_positive' and
                oracle.get('positive_authority') is True and
                oracle.get('matched_reference_clean') is True and
                oracle.get('matched_negative_clean') is True and
                oracle.get('fresh_reset') is True and
                oracle.get('task_browser_receipts_complete') is True):
            positive_count+=1
            positive_probes.append(probe)
    if (positive_count != counts['confirmed_positive'] or not action_ids or
            len(action_ids) != len(set(action_ids)) or len(evidence) != len(set(evidence))):
        raise ValueError('active_probe_summary_oracle_mismatch')
    typed_effect_evidence=None
    if positive_count:
        if positive_count != 1 or len(positive_probes) != 1:
            raise ValueError('active_probe_summary_positive_count_unsupported')
        positive_probe=positive_probes[0]
        oracle=positive_probe.get('typed_oracle')
        row_counts=oracle.get('row_counts') if isinstance(oracle,Mapping) else None
        joined=positive_probe.get('task_browser_receipts')
        roles=joined.get('roles') if isinstance(joined,Mapping) else None
        role_names=('reset','reference','candidate','replay','negative')
        if (positive_probe.get('family')!='sql_injection' or
                not isinstance(oracle,Mapping) or
                oracle.get('schema_version')!='codex-vuln-lab-typed-oracle-v3' or
                oracle.get('oracle_name')!='codex_vuln_lab_sql_injection_v3' or
                oracle.get('positive') is not True or
                oracle.get('candidate_signal') is not True or
                not isinstance(row_counts,Mapping) or
                set(row_counts)!={'candidate','reference','replay','negative'} or
                any(type(row_counts[key]) is not int or row_counts[key]<0
                    for key in row_counts) or
                not isinstance(joined,Mapping) or joined.get('complete') is not True or
                joined.get('same_task_preflight_session') is not True or
                joined.get('distinct_task_actions') is not True or
                not isinstance(roles,Mapping) or set(roles)!=set(role_names)):
            raise ValueError('active_probe_summary_typed_effect_incomplete')
        checks={
            'candidate_exceeds_reference':row_counts['candidate']>row_counts['reference'],
            'replay_stable':oracle.get('replay_stable') is True and
                row_counts['replay']==row_counts['candidate'],
            'matched_reference_clean':oracle.get('matched_reference_clean') is True,
            'matched_negative_clean':oracle.get('matched_negative_clean') is True and
                row_counts['negative']<=row_counts['reference'],
            'fresh_reset':oracle.get('fresh_reset') is True,
            'task_browser_receipts_complete':oracle.get('task_browser_receipts_complete') is True,
        }
        if any(value is not True for value in checks.values()):
            raise ValueError('active_probe_summary_typed_effect_gate_failed')
        role_receipts={role:{'action_id':roles[role]['action_id'],
            'evidence_sha256':roles[role]['receipt_sha256']} for role in role_names}
        typed_effect_evidence={
            'schema_version':'bba-sql-row-count-evidence-v1',
            'oracle_name':'codex_vuln_lab_sql_injection_v3',
            'decision':'confirmed_positive',
            'row_counts':dict(row_counts),
            'checks':checks,
            'role_receipts':role_receipts,
        }
    identity_fields=('image_id','target_implementation_sha256','page_sha256','source_sha256',
        'fixture_profile','network','readonly_root','mounts','domain_state','reset_strategy')
    identity={key:target.attestation[key] for key in identity_fields}
    evaluation_status=('evaluator_confirmed_positive' if positive_count else
        'matched_negative' if counts['candidate']==0 else 'candidate_only')
    body={'kind':'active_probe_summary','schema_version':'bba-task-active-probe-summary-v2',
        'task_id':task_id,'plan_receipt_sha256':digest(plan),'preflight_sha256':digest(grant['body']),
        'session_id':target.session_id,'target_identity_sha256':digest(identity),
        'fixture_profile':target.attestation['fixture_profile'],
        'scanner_schema_version':report['schema_version'],'scanner_evidence_sha256':report_hash,
        'counts':dict(counts),'evaluation_status':evaluation_status,
        'finding_status':'not_evaluated','accuracy_evaluated':False,
        'model_detection_claim':False,'raw_requests_persisted':False,
        'raw_responses_persisted':False,'reset_verified':True,
        'action_ids':action_ids,'evidence_sha256':evidence,
        'promotion':dict(report['promotion']),
        'typed_effect_evidence':typed_effect_evidence}
    return {'body':body,'signature':_signature(body)}


__all__ = ["run_task_bound_sql_active_probe", "run_task_bound_sql_get_active_probe",
    "summarize_task_bound_sql_probe"]
