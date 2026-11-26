"""Small allowlist of source-bound abstract strategies backed by real adapters."""
import hashlib,json
from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
    is_active_probe_sql_post_profile,
    is_prototype_matched_suite_profile,
    is_dom_matched_suite_profile)

DOM_FORM_DIALOG = {
    'transport_ref': 'dom_form',
    'parameter_ref': 'dom_input',
    'variant_ref': 'readonly_dom_dialog',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}

# This is not an additional initial probe. It is a matched safe-path control
# available only after the source-bound DOM canary has produced an observation.
DOM_FORM_SAFE_CONTROL = {
    'transport_ref': 'dom_form',
    'parameter_ref': 'dom_input',
    'variant_ref': 'bounded_property_effect',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}

# This strategy is available only on the fixed, disposable prototype canary.
# It selects an object-scoped mutation; it never names a property, supplies a
# JavaScript expression, or grants access to global Object.prototype.
PROTOTYPE_OBJECT_EFFECT = {
    'transport_ref': 'dom_form',
    'parameter_ref': 'dom_input',
    'variant_ref': 'object_scoped_prototype_effect',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}

SOURCE_POST_DIALOG = {
    'transport_ref': 'http_post',
    'parameter_ref': 'request_field',
    'variant_ref': 'readonly_dom_dialog',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}

# The only active HTTP lane currently admitted to the task worker is a fixed,
# read-only SQL response-shape fixture. The Rule-IR selects that reviewed lane;
# it never carries a URL, query literal, or free-form payload.
ACTIVE_SQL_GET_RESPONSE_SHAPE = {
    'transport_ref': 'http_get',
    'parameter_ref': 'request_field',
    'variant_ref': 'bounded_response_shape',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}

# The separately attested SQL POST fixture accepts exactly one form field and
# is read-only. It is intentionally a distinct Rule-IR, not a widening of GET.
ACTIVE_SQL_POST_RESPONSE_SHAPE = {
    'transport_ref': 'http_post',
    'parameter_ref': 'request_field',
    'variant_ref': 'bounded_response_shape',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}

# Post-probe SQL feedback is deliberately narrower than the initial response-
# shape lane.  These two references select only the already reviewed GET/POST
# templates in `lab_active_probe`; they do not carry a route, field name, or
# wire value.  A feedback choice is useful only when it maps to a pending
# candidate on the same source-observed route/parameter.
ACTIVE_SQL_GET_BOOLEAN_SHAPE = {
    'transport_ref': 'http_get',
    'parameter_ref': 'request_field',
    'variant_ref': 'bounded_sql_boolean_shape',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}
ACTIVE_SQL_GET_QUOTE_BOUNDARY = {
    'transport_ref': 'http_get',
    'parameter_ref': 'request_field',
    'variant_ref': 'bounded_sql_quote_boundary',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}
ACTIVE_SQL_POST_BOOLEAN_SHAPE = {
    'transport_ref': 'http_post',
    'parameter_ref': 'request_field',
    'variant_ref': 'bounded_sql_boolean_shape',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}
ACTIVE_SQL_POST_QUOTE_BOUNDARY = {
    'transport_ref': 'http_post',
    'parameter_ref': 'request_field',
    'variant_ref': 'bounded_sql_quote_boundary',
    'setup_ref': 'fresh_local',
    'observation_ref': 'typed_effect',
}

ACTIVE_SQL_GET_VARIANTS = (ACTIVE_SQL_GET_BOOLEAN_SHAPE, ACTIVE_SQL_GET_QUOTE_BOUNDARY)
ACTIVE_SQL_POST_VARIANTS = (ACTIVE_SQL_POST_BOOLEAN_SHAPE, ACTIVE_SQL_POST_QUOTE_BOUNDARY)
ACTIVE_SQL_STRATEGIES = (ACTIVE_SQL_GET_RESPONSE_SHAPE, ACTIVE_SQL_POST_RESPONSE_SHAPE,
    *ACTIVE_SQL_GET_VARIANTS, *ACTIVE_SQL_POST_VARIANTS)

# These observations stay explicitly unresolved in the model context. They are
# not prerequisites for dispatching this exact, bounded, read-only probe into
# the attested disposable SQL fixture: its adapter fixes the request shape and
# its independent oracle compares candidate/reference/negative after fresh
# reset. This exception must not be generalized to arbitrary websites or other
# strategies.
ACTIVE_SQL_GET_NONBLOCKING_AXES = frozenset({
    'encoding_observed', 'filter_class', 'filter_state',
})

# The fixed object-scoped canary does not use a serialized request or a
# frontend filter. Keep these axes unresolved in the model context, but do not
# ask for them as prerequisites to this exact local adapter.
PROTOTYPE_NONBLOCKING_AXES = frozenset({
    'encoding_observed', 'filter_class', 'filter_state',
})

_REGISTERED = (DOM_FORM_DIALOG, SOURCE_POST_DIALOG, DOM_FORM_SAFE_CONTROL,
    PROTOTYPE_OBJECT_EFFECT, *ACTIVE_SQL_STRATEGIES)


def active_sql_strategies_for_profile(profile):
    if is_active_probe_sql_get_profile(profile):
        return [dict(item) for item in ACTIVE_SQL_GET_VARIANTS]
    if is_active_probe_sql_post_profile(profile):
        return [dict(item) for item in ACTIVE_SQL_POST_VARIANTS]
    return []


def active_sql_profile_for_strategy(strategy):
    if strategy in (ACTIVE_SQL_GET_RESPONSE_SHAPE, *ACTIVE_SQL_GET_VARIANTS):
        return 'active_probe_sql_get_v1'
    if strategy in (ACTIVE_SQL_POST_RESPONSE_SHAPE, *ACTIVE_SQL_POST_VARIANTS):
        return 'active_probe_sql_post_v1'
    return None


def active_sql_probe_variant(strategy):
    """Map an abstract SQL strategy to its trusted scanner template, if specific."""
    if strategy in (ACTIVE_SQL_GET_RESPONSE_SHAPE, ACTIVE_SQL_POST_RESPONSE_SHAPE):
        return None
    if strategy in (ACTIVE_SQL_GET_BOOLEAN_SHAPE, ACTIVE_SQL_POST_BOOLEAN_SHAPE):
        return 'boolean_shape'
    if strategy in (ACTIVE_SQL_GET_QUOTE_BOUNDARY, ACTIVE_SQL_POST_QUOTE_BOUNDARY):
        return 'quote_boundary'
    return None


def strategies_for_source_admission(admission):
    """Project only the exact GET/POST binding attested by the source adapter."""
    if not isinstance(admission, dict):
        return []
    transport = admission.get('intended_transport')
    if transport == 'dom_get':
        return [dict(DOM_FORM_DIALOG)]
    if transport in {'http_post', 'http_post_json'}:
        return [dict(SOURCE_POST_DIALOG)]
    return []


def strategies_for_baseline(capture):
    """Return only strategies supported by the captured, signed browser surface."""
    if not isinstance(capture, dict):
        return []
    receipt = capture.get('receipt')
    if not isinstance(receipt, dict):
        return []
    body = receipt.get('body')
    if not isinstance(body, dict):
        return []
    record = capture.get('input', {})
    if not isinstance(record, dict):
        return []
    if is_prototype_matched_suite_profile(body.get('fixture_profile')):
        axes = record.get('core_axes', {})
        method = axes.get('method', {}) if isinstance(axes, dict) else {}
        role = axes.get('parameter_role', {}) if isinstance(axes, dict) else {}
        surface = axes.get('surface_shape_observed', {}) if isinstance(axes, dict) else {}
        if (body.get('observer_profile') == 'closed_frontend_source_v1' and
                isinstance(body.get('source_sha256'), str) and len(body['source_sha256']) == 64 and
                method.get('state') == 'observed' and method.get('value') == 'get' and
                role.get('state') == 'observed' and role.get('value') == 'dom_input' and
                surface.get('state') == 'observed' and surface.get('value') == 'form_document'):
            return [dict(PROTOTYPE_OBJECT_EFFECT)]
        return []
    if is_active_probe_sql_get_profile(body.get('fixture_profile')):
        axes = record.get('core_axes', {})
        observations = record.get('observations', {})
        request = observations.get('request_transport', {}) if isinstance(observations, dict) else {}
        role = axes.get('parameter_role', {}) if isinstance(axes, dict) else {}
        surface = axes.get('surface_shape_observed', {}) if isinstance(axes, dict) else {}
        method = axes.get('method', {}) if isinstance(axes, dict) else {}
        if (body.get('observer_profile') == 'closed_frontend_source_v1' and
                isinstance(body.get('source_sha256'), str) and len(body['source_sha256']) == 64 and
                method.get('state') == 'observed' and method.get('value') == 'get' and
                role.get('state') == 'observed' and role.get('value') == 'dom_input' and
                surface.get('state') == 'observed' and surface.get('value') == 'form_document' and
                isinstance(request, dict) and request.get('method') == 'GET'):
            return active_sql_strategies_for_profile(body.get('fixture_profile'))
        return []
    if is_active_probe_sql_post_profile(body.get('fixture_profile')):
        axes = record.get('core_axes', {})
        observations = record.get('observations', {})
        request = observations.get('request_transport', {}) if isinstance(observations, dict) else {}
        navigation = observations.get('navigation', {}) if isinstance(observations, dict) else {}
        forms = navigation.get('form_inventory') if isinstance(navigation, dict) else None
        role = axes.get('parameter_role', {}) if isinstance(axes, dict) else {}
        surface = axes.get('surface_shape_observed', {}) if isinstance(axes, dict) else {}
        method = axes.get('method', {}) if isinstance(axes, dict) else {}
        if (body.get('observer_profile') == 'closed_frontend_source_v1' and
                isinstance(body.get('source_sha256'), str) and len(body['source_sha256']) == 64 and
                method == {'state':'observed','value':'post','provenance':'browser_dom_form_method'} and
                role.get('state') == 'observed' and role.get('value') == 'dom_input' and
                surface.get('state') == 'observed' and surface.get('value') == 'form_document' and
                isinstance(request, dict) and request.get('method') == 'GET' and
                isinstance(forms,list) and len(forms)==1 and isinstance(forms[0],dict) and
                forms[0].get('method_class')=='post' and
                forms[0].get('action_relation')=='same_origin' and
                forms[0].get('enctype_class')=='urlencoded' and
                type(forms[0].get('control_count')) is int and forms[0]['control_count']>=1 and
                type(forms[0].get('submit_count')) is int and forms[0]['submit_count']==1 and
                forms[0].get('submitter_override_counts')=={
                    'formaction':0,'formmethod':0,'formenctype':0}):
            return active_sql_strategies_for_profile(body.get('fixture_profile'))
        return []
    if body.get('observer_profile') != 'closed_frontend_source_v1':
        return []
    observations = record.get('observations', {})
    axes = record.get('core_axes', {})
    if not isinstance(observations, dict) or not isinstance(axes, dict):
        return []
    role = axes.get('parameter_role', {})
    surface = axes.get('surface_shape_observed', {})
    navigation = observations.get('navigation', {})
    if not isinstance(role, dict) or not isinstance(surface, dict) or not isinstance(navigation, dict):
        return []
    if body.get('fixture_profile') == 'http_post_matched_suite_v1':
        admission = body.get('source_admission')
        expected_path = hashlib.sha256(b'/echo').hexdigest()
        if (isinstance(admission, dict) and
                set(admission) == {'schema','intended_transport','source_sha256','path_sha256',
                    'declaration_count','runtime_fetch_proved','model_send_permission'} and
                admission.get('schema') == 'bba-source-post-admission-v1' and
                admission.get('intended_transport') == 'http_post_json' and
                admission.get('source_sha256') == body.get('source_sha256') and
                admission.get('path_sha256') == expected_path and
                admission.get('declaration_count') == 1 and
                admission.get('runtime_fetch_proved') is False and
                admission.get('model_send_permission') is False and
                surface.get('state') == 'observed' and surface.get('value') == 'form_document' and
                role.get('state') == 'observed' and role.get('value') == 'named_field'):
            return [dict(SOURCE_POST_DIALOG)]
        return []
    if body.get('fixture_profile') == 'dom_post_matched_suite_v1':
        admission=body.get('source_admission')
        expected_path=hashlib.sha256(b'/echo').hexdigest()
        encoding=axes.get('encoding_observed',{})
        filter_class=axes.get('filter_class',{})
        filter_state=axes.get('filter_state',{})
        if (isinstance(admission,dict) and
                set(admission)=={'schema','intended_transport','source_sha256','path_sha256',
                    'declaration_count','encoding_class','runtime_fetch_proved','model_send_permission'} and
                admission.get('schema')=='bba-dom-post-source-admission-v1' and
                admission.get('intended_transport')=='dom_post_json' and
                admission.get('source_sha256')==body.get('source_sha256') and
                admission.get('path_sha256')==expected_path and admission.get('declaration_count')==1 and
                admission.get('encoding_class')=='json_utf8' and
                admission.get('runtime_fetch_proved') is False and
                admission.get('model_send_permission') is False and
                surface.get('state')=='observed' and surface.get('value')=='form_document' and
                role.get('state')=='observed' and role.get('value')=='dom_input' and
                encoding.get('state')=='observed' and encoding.get('value')=='json_utf8' and
                filter_class.get('state')=='observed' and
                filter_class.get('value')=='none_in_closed_frontend_source' and
                filter_state.get('state')=='observed' and
                filter_state.get('value')=='no_frontend_filter_declared'):
            return [dict(DOM_FORM_DIALOG)]
        return []
    # New visible captures bind form shape in the signed core axis. A legacy
    # normalized observation may still carry form_count under navigation.
    form_observed=(surface.get('state') == 'observed' and surface.get('value') == 'form_document')
    legacy_form_observed=(type(navigation.get('form_count')) is int and navigation['form_count']>0)
    if ((form_observed or legacy_form_observed) and
            role.get('state') == 'observed' and role.get('value') == 'dom_input'):
        return [dict(DOM_FORM_DIALOG)]
    return []


def strategies_for_feedback(capture, parent_plan):
    """Offer only reviewed, distinct follow-ups for the exact parent lane."""
    if not isinstance(parent_plan, dict):
        return []
    plan = parent_plan.get('plan', {})
    if not isinstance(plan, dict):
        return []
    receipt = capture.get('receipt') if isinstance(capture, dict) else None
    body = receipt.get('body') if isinstance(receipt, dict) else None
    if not isinstance(body, dict):
        return []
    parent_ir=plan.get('rule_ir')
    sql_profile=active_sql_profile_for_strategy(parent_ir)
    if sql_profile is not None:
        get_lane=sql_profile=='active_probe_sql_get_v1'
        profile='active_probe_sql_get_v1' if get_lane else 'active_probe_sql_post_v1'
        profile_check=is_active_probe_sql_get_profile if get_lane else is_active_probe_sql_post_profile
        expected_transport='http_get' if get_lane else 'http_post'
        baseline=active_sql_strategies_for_profile(profile)
        legacy_strategy=(ACTIVE_SQL_GET_RESPONSE_SHAPE if get_lane else
            ACTIVE_SQL_POST_RESPONSE_SHAPE)
        # Old signed planner receipts exposed the broad SQL Rule-IR as a
        # singleton menu. Keep those receipts replayable without reintroducing
        # that broad strategy into today's model-facing baseline menu.
        legacy_parent=(parent_ir==legacy_strategy and
            parent_plan.get('available_strategies')==[dict(legacy_strategy)])
        if (not profile_check(body.get('fixture_profile')) or
                (strategies_for_baseline(capture)!=baseline and not legacy_parent) or
                parent_plan.get('fixture_profile')!=profile):
            return []
        candidates=ACTIVE_SQL_GET_VARIANTS if get_lane else ACTIVE_SQL_POST_VARIANTS
        if parent_ir in candidates:
            candidates=tuple(item for item in candidates if item!=parent_ir)
        return [dict(item) for item in candidates if item['transport_ref']==expected_transport]
    if parent_ir != DOM_FORM_DIALOG:
        return []
    if (not isinstance(body, dict) or not is_dom_matched_suite_profile(body.get('fixture_profile')) or
            strategies_for_baseline(capture) != [dict(DOM_FORM_DIALOG)]):
        return []
    return [dict(DOM_FORM_SAFE_CONTROL)]


def is_registered_strategy_list(strategies):
    if not isinstance(strategies, list) or len(strategies) > len(_REGISTERED):
        return False
    if any(not isinstance(item, dict) for item in strategies):
        return False
    if any(set(item) != set(DOM_FORM_DIALOG) or
            any(not isinstance(value, str) for value in item.values()) for item in strategies):
        return False
    if len(strategies) != len({tuple(sorted(item.items())) for item in strategies}):
        return False
    return all(item in _REGISTERED for item in strategies)


def _canonical_sha256(value):
    encoded=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def strategy_refs_for(task_id,revision,input_sha256,strategies,capture_receipt_sha256,fixture_profile):
    """Derive opaque, single-task references for the exact server-admitted menu."""
    if (not isinstance(task_id,str) or not task_id or type(revision) is not int or revision<1 or
            not isinstance(input_sha256,str) or len(input_sha256)!=64 or
            not isinstance(capture_receipt_sha256,str) or len(capture_receipt_sha256)!=64 or
            not isinstance(fixture_profile,str) or not fixture_profile or len(fixture_profile)>96 or
            not is_registered_strategy_list(strategies)):
        raise ValueError('invalid_strategy_reference_scope')
    menu_sha=_canonical_sha256(strategies)
    refs=[]
    for strategy in strategies:
        seed={'task_id':task_id,'revision':revision,'input_sha256':input_sha256,
            'capture_receipt_sha256':capture_receipt_sha256,'fixture_profile':fixture_profile,
            'available_strategies_sha256':menu_sha,'rule_ir_sha256':_canonical_sha256(strategy)}
        refs.append('strategy_'+_canonical_sha256(seed)[:24])
    return refs


def strategy_menu_for(task_id,revision,input_sha256,strategies,capture_receipt_sha256,fixture_profile):
    return [{'strategy_ref':ref,'rule_ir':dict(strategy)} for ref,strategy in zip(
        strategy_refs_for(task_id,revision,input_sha256,strategies,capture_receipt_sha256,fixture_profile),strategies)]


def validate_strategy_ref_binding(body):
    """Verify that a selected model-visible reference resolves to its signed Rule-IR.

    Legacy receipts without strategy_ref fields remain ingestible; new planner
    receipts carry the complete binding tuple.
    """
    reference_fields={'available_strategy_refs','available_strategy_refs_sha256','selected_strategy_ref'}
    binding_fields=reference_fields|{'capture_receipt_sha256','fixture_profile'}
    present=reference_fields.intersection(body) if isinstance(body,dict) else set()
    # Some pre-reference receipts already carried capture/profile metadata.
    # Preserve that legacy contract; only the appearance of a strategy-ref
    # field opts a receipt into the complete reference-binding contract.
    if not present:return True
    if present!=reference_fields or not binding_fields.issubset(body):return False
    strategies=body.get('available_strategies')
    if not is_registered_strategy_list(strategies):return False
    try:
        expected=strategy_refs_for(body.get('task_id'),body.get('revision'),
            body.get('input_sha256'),strategies,body.get('capture_receipt_sha256'),body.get('fixture_profile'))
    except (TypeError,ValueError):return False
    refs=body.get('available_strategy_refs')
    if (refs!=expected or body.get('available_strategy_refs_sha256')!=_canonical_sha256(expected)):
        return False
    plan=body.get('plan')
    if not isinstance(plan,dict):return False
    selected=body.get('selected_strategy_ref')
    rule_ir=plan.get('rule_ir')
    if rule_ir is None:return selected is None
    try:index=strategies.index(rule_ir)
    except ValueError:return False
    return selected==expected[index]
