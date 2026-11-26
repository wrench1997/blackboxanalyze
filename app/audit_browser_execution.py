"""One-shot bridge from the preflight worker to the visible task Chromium.

The bridge transports a tiny reviewed command vocabulary, never model-provided
JavaScript or URLs.  Commands are process-local, single-claim leases tied to a
persisted task action and a live disposable matched fixture.  The server signs
the typed observation only after the Electron main process returns it.
"""
from __future__ import annotations

from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import dataclass
import hashlib
import hmac
import secrets
import threading
import time
import uuid

from .audit_runtime_contract import digest, seal_execution, verify_execution_grant, verify_signed
from .audit_task_store import RUNNING, TaskConflict, TaskError
from .audit_fixture_profiles import (allowed_browser_requests, is_browser_matched_suite_profile,
    is_dom_post_profile, is_prototype_matched_suite_profile, valid_dom_post_http_exchange,
    valid_prototype_baseline, valid_prototype_effect)


_ROLE_CONTRACT = {
    'dom_submit_candidate': (True, 'unsafe', 'inert-alert-canary-v1'),
    'dom_submit_reference': (True, 'unsafe', 'inert-alert-canary-v1'),
    'dom_submit_hard_negative': (True, 'safe', 'matched-safe-path-v1'),
    'prototype_submit_candidate': (True, 'unsafe', 'prototype-object-candidate-v1'),
    'prototype_submit_reference': (True, 'unsafe', 'prototype-object-reference-v1'),
    'prototype_submit_hard_negative': (True, 'safe', 'prototype-object-repaired-negative-v1'),
    'observe_only': (False, 'not_observed', 'observation-only'),
}
_FAILURE_CLASSES = frozenset({
    'browser_unavailable', 'task_state_changed', 'target_mismatch',
    'page_precondition_failed', 'source_hash_mismatch', 'unsupported_command',
    'browser_result_timeout', 'browser_execution_unknown',
})


@dataclass
class _Pending:
    command: dict
    grant: dict
    target: object
    future: Future
    expires_at: float
    claimed: bool = False
    result_request: dict | None = None
    response: dict | None = None


class VisibleBrowserExecutionBroker:
    """Allow one Electron main process to execute one bounded local-fixture action."""

    def __init__(self, *, timeout_seconds: float = 90.0):
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not 1 <= timeout_seconds <= 180:
            raise ValueError('invalid_browser_execution_timeout')
        self.timeout_seconds = float(timeout_seconds)
        self._lock = threading.RLock()
        self._pending: dict[str, _Pending] = {}

    @staticmethod
    def _validate_target(task, action, grant, target):
        from .audit_local_fixture import LocalFixture

        if type(target) is not LocalFixture or target.matched_suite is not True or not target.verify():
            raise TaskError('matched_suite_fixture_required')
        if task.get('target_origin') != target.origin or action.get('task_id') != task.get('id'):
            raise TaskError('browser_execution_scope_mismatch')
        if not verify_execution_grant(grant, task):
            raise TaskError('execution_preflight_required')
        body = grant['body']
        if body.get('session_id') != target.session_id or body.get('source_sha256') != target.script_sha256:
            raise TaskError('browser_execution_preflight_binding_mismatch')
        attestation = target.attestation
        if (not is_browser_matched_suite_profile(attestation.get('fixture_profile')) or
                attestation.get('network') != 'none' or
                attestation.get('readonly_root') is not True or
                attestation.get('mounts') != [] or
                attestation.get('source_sha256') != target.script_sha256):
            raise TaskError('browser_execution_fixture_attestation_invalid')

    @staticmethod
    def _validate_action(action, target, plan_receipt=None):
        spec = action.get('spec')
        role = spec.get('role_ref') if isinstance(spec, dict) else None
        contract = _ROLE_CONTRACT.get(role)
        if contract is None:
            raise TaskError('browser_execution_role_not_reviewed')
        submitted, mode, variant = contract
        prototype_profile = is_prototype_matched_suite_profile(
            target.attestation.get('fixture_profile'))
        prototype_role = role.startswith('prototype_submit_')
        if prototype_profile != prototype_role and not (
                prototype_profile and role == 'observe_only'):
            raise TaskError('browser_execution_role_profile_mismatch')
        expected = {
            'adapter_ref': ('local-prototype-canary-v1' if prototype_profile
                else 'local-dom-canary-v1'),
            'target_origin': target.origin,
            'role_ref': role,
            'input_hash': digest({'variant': variant}),
            'effect_class': 'readonly',
        }
        if plan_receipt is not None:
            expected['plan_receipt_sha256']=digest(plan_receipt['body'])
        if spec != expected or action.get('spec_sha256') != digest(spec):
            raise TaskError('browser_execution_action_spec_mismatch')
        return submitted, mode

    def prepare(self, task, action, grant, target, *, plan_receipt=None):
        """Register a command before the durable action_dispatched event is emitted."""
        self._validate_target(task, action, grant, target)
        if plan_receipt is not None and not (
                verify_signed(plan_receipt,'abstract_planner') or
                verify_signed(plan_receipt,'abstract_feedback_plan')):
            raise TaskError('browser_execution_plan_receipt_untrusted')
        submitted, mode = self._validate_action(action, target, plan_receipt)
        now = time.monotonic()
        command_id = str(uuid.uuid4())
        command = {
            'schema': 'bba-visible-browser-command-v1',
            'command_id': command_id,
            'task_id': task['id'],
            'action_id': action['id'],
            'browser_context_ref': str(uuid.uuid4()),
            'target_origin': target.origin,
            'expected_source_sha256': target.script_sha256,
            'fixture_profile': target.attestation['fixture_profile'],
            'adapter_ref': action['spec']['adapter_ref'],
            'role_ref': action['spec']['role_ref'],
            'submitted': submitted,
            'form_mode': mode,
            'nonce': 'bba-' + secrets.token_hex(12),
            'allowed_requests': allowed_browser_requests(target.attestation['fixture_profile']),
            'command_token': secrets.token_hex(32),
        }
        from .audit_fixture_profiles import CVE_RANGE_PROBE_PATH, is_cve_range_profile
        if is_cve_range_profile(target.attestation['fixture_profile']):
            # The executor writes this into #value; without it the page receives the prototype's own
            # envelope and the library is never handed the path that pollutes -- measured in r154.
            command['probe_path']=CVE_RANGE_PROBE_PATH
        if plan_receipt is not None:
            command['plan_receipt_sha256']=digest(plan_receipt['body'])
        pending = _Pending(command=command, grant=grant, target=target,
            future=Future(), expires_at=now + self.timeout_seconds)
        with self._lock:
            self._prune(now)
            if any(not item.future.done() for item in self._pending.values()):
                raise TaskConflict('browser_execution_busy')
            if command_id in self._pending or any(
                    item.command['action_id'] == action['id'] for item in self._pending.values()):
                raise TaskConflict('browser_command_already_registered')
            self._pending[command_id] = pending
        return command_id

    def claim(self, task_id, action_id, command_id, store):
        """Claim exactly once, only after the matching action is durably dispatched."""
        with self._lock:
            pending = self._pending.get(command_id)
            if pending is None:
                raise TaskError('browser_command_not_found')
            if (pending.command['task_id'] != task_id or
                    pending.command['action_id'] != action_id):
                raise TaskError('browser_command_scope_mismatch')
            if pending.expires_at <= time.monotonic():
                raise TaskConflict('browser_command_expired')
            if pending.claimed:
                raise TaskConflict('browser_command_already_claimed')
            task = store.get(task_id)
            action = next((row for row in store.action_list(task_id)
                if row['id'] == action_id), None)
            if task['status'] not in RUNNING or action is None or action['status'] != 'dispatched':
                raise TaskConflict('browser_action_not_dispatchable')
            event = next((row for row in reversed(store.event_list(task_id, limit=500))
                if row['type'] == 'action_dispatched' and
                row['payload'].get('action_id') == action_id), None)
            if (event is None or event['payload'].get('command_id') != command_id or
                    action['spec_sha256'] != digest(action['spec']) or
                    action['spec'].get('plan_receipt_sha256') != pending.command.get('plan_receipt_sha256') or
                    task['target_origin'] != pending.command['target_origin']):
                raise TaskError('browser_command_dispatch_binding_mismatch')
            pending.claimed = True
            return dict(pending.command)

    @staticmethod
    def _validate_observation(command, observation):
        required = {
            'execution_surface', 'browser_context_ref', 'page_origin', 'page_path', 'page_ready',
            'browser_view_generation', 'browser_view_visible', 'source_response_status',
            'source_response_redirected', 'browser_source_sha256', 'baseline',
            'form_present', 'input_present', 'mode_selector_present', 'form_mode',
            'submitted', 'dialog_count', 'expected_dialog_matches',
            'result_text_is_canary', 'blocked_requests',
            'fresh_browser_context', 'probe_nonce_sha256',
        }
        post_profile = is_dom_post_profile(command.get('fixture_profile'))
        prototype_profile = is_prototype_matched_suite_profile(command.get('fixture_profile'))
        if post_profile:
            required.add('http_exchange')
        if prototype_profile:
            required.update({'prototype_baseline', 'prototype_effect'})
        optional={'plan_receipt_sha256'}
        if (not isinstance(observation, dict) or not required.issubset(observation) or
                set(observation)-required-optional):
            raise TaskError('browser_observation_schema_mismatch')
        bool_fields = ('page_ready', 'browser_view_visible', 'source_response_redirected', 'form_present',
            'input_present', 'mode_selector_present', 'submitted',
            'result_text_is_canary', 'fresh_browser_context')
        if any(type(observation[key]) is not bool for key in bool_fields):
            raise TaskError('browser_observation_type_mismatch')
        int_fields = ('browser_view_generation', 'source_response_status',
            'dialog_count', 'expected_dialog_matches', 'blocked_requests')
        if any(type(observation[key]) is not int or observation[key] < 0
                for key in int_fields):
            raise TaskError('browser_observation_type_mismatch')
        if (observation['execution_surface'] != 'electron_visible_browserview' or
                observation['browser_view_visible'] is not True or
                observation['page_origin'] != command['target_origin'] or
                observation['page_path'] != '/' or observation['page_ready'] is not True or
                observation['browser_view_generation'] < 1 or
                observation['source_response_status'] != 200 or
                observation['source_response_redirected'] is not False or
                observation['browser_source_sha256'] != command['expected_source_sha256'] or
                observation['blocked_requests'] != 0 or
                observation['fresh_browser_context'] is not True or
                observation['browser_context_ref'] != command['browser_context_ref']):
            raise TaskError('browser_observation_scope_or_source_mismatch')
        if ('plan_receipt_sha256' in observation) != ('plan_receipt_sha256' in command):
            raise TaskError('browser_observation_plan_binding_mismatch')
        if 'plan_receipt_sha256' in observation:
            value=observation['plan_receipt_sha256']
            if (not isinstance(value,str) or len(value)!=64 or
                    any(char not in '0123456789abcdef' for char in value) or
                    value!=command.get('plan_receipt_sha256')):
                raise TaskError('browser_observation_plan_binding_mismatch')
        baseline = observation['baseline']
        if (not isinstance(baseline, dict) or set(baseline) != {'result_empty', 'dialogs'} or
                baseline.get('result_empty') is not True or
                type(baseline.get('dialogs')) is not int or baseline['dialogs'] != 0):
            raise TaskError('browser_observation_baseline_invalid')
        submitted, mode, _variant = _ROLE_CONTRACT[command['role_ref']]
        if (observation['submitted'] is not submitted or
                observation['form_mode'] != mode or
                observation['dialog_count'] > 8 or
                observation['expected_dialog_matches'] > observation['dialog_count'] or
                observation['expected_dialog_matches'] > 1 or
                observation['probe_nonce_sha256'] != hashlib.sha256(
                    command['nonce'].encode('utf-8')).hexdigest()):
            raise TaskError('browser_observation_effect_contract_mismatch')
        if submitted:
            if (observation['form_present'] is not True or
                    observation['input_present'] is not True or
                    observation['mode_selector_present'] is not True):
                raise TaskError('browser_observation_form_contract_missing')
        elif (observation['dialog_count'] != 0 or
                observation['expected_dialog_matches'] != 0):
            raise TaskError('ask_action_observed_unexpected_dialog')
        if prototype_profile:
            role = command['role_ref']
            expected_positive = role in {
                'prototype_submit_candidate', 'prototype_submit_reference'}
            expected_effect = ({
                'state': 'observed',
                'object_prototype_changed': expected_positive,
                'canary_inherited': expected_positive,
                'canary_own_property': False,
                'global_prototype_unchanged': True,
            } if submitted else {
                'state': 'not_observed',
                'object_prototype_changed': None,
                'canary_inherited': None,
                'canary_own_property': None,
                'global_prototype_unchanged': None,
            })
            # The CVE range's positive is a *global* prototype pollution: the canary is inherited
            # from a shared prototype and the written object itself is untouched.  That is the same
            # vocabulary the effect oracle already carries; only this profile may use it.
            from .audit_fixture_profiles import is_cve_range_profile
            global_pollution = is_cve_range_profile(command.get('fixture_profile'))
            if global_pollution:
                expected_effect = ({
                    'state': 'global_prototype_observed',
                    'object_prototype_changed': False,
                    'canary_inherited': True,
                    'canary_own_property': False,
                    'global_prototype_unchanged': False,
                } if submitted else expected_effect)
            if (not valid_prototype_baseline(observation.get('prototype_baseline')) or
                    not valid_prototype_effect(observation.get('prototype_effect'),
                        allow_not_observed=not submitted,
                        allow_global_pollution=global_pollution) or
                    observation.get('prototype_effect') != expected_effect):
                raise TaskError('browser_observation_prototype_effect_invalid')
        if post_profile and not valid_dom_post_http_exchange(
                observation.get('http_exchange'), submitted=submitted):
            raise TaskError('browser_observation_http_exchange_invalid')

    def complete(self, task_id, action_id, result, store):
        """Validate and persist a sanitized result; duplicate identical ACKs are idempotent."""
        if not isinstance(result, dict):
            raise TaskError('invalid_browser_execution_result')
        command_id = result.get('command_id')
        with self._lock:
            pending = self._pending.get(command_id)
            if pending is None:
                raise TaskError('browser_command_not_found')
            command = pending.command
            if command['task_id'] != task_id or command['action_id'] != action_id:
                raise TaskError('browser_command_scope_mismatch')
            if not hmac.compare_digest(str(result.get('command_token', '')),
                    command['command_token']):
                raise TaskError('browser_command_token_invalid')
            if pending.result_request is not None:
                if pending.result_request != result:
                    raise TaskConflict('browser_result_payload_conflict')
                return dict(pending.response, duplicate=True)
            if not pending.claimed:
                raise TaskConflict('browser_command_not_claimed')
            status = result.get('status')
            if status == 'completed':
                if set(result) != {'command_id', 'command_token', 'status', 'observation'}:
                    raise TaskError('invalid_browser_execution_result')
                self._validate_observation(command, result['observation'])
                target = pending.target
                task = store.get(task_id)
                action = next((row for row in store.action_list(task_id)
                    if row['id'] == action_id), None)
                if (action is None or not target.verify() or
                        task['target_origin'] != target.origin or
                        action['status'] != 'dispatched' or
                        action['spec'] != self._expected_spec(command)):
                    raise TaskConflict('browser_execution_state_changed')
                receipt = seal_execution({
                    'task_id': task_id, 'action_id': action_id,
                    'spec_sha256': action['spec_sha256'],
                    'preflight_sha256': digest(pending.grant['body']),
                    'session_id': target.session_id,
                    'target_attestation': target.attestation,
                    'observation': result['observation'],
                })
                observed = store.record_local_result(task_id, action_id, receipt)
                response = {'status': 'completed', 'receipt': receipt,
                    'evidence_sha256': digest(observed), 'duplicate': False}
            elif status in {'not_started', 'outcome_unknown'}:
                if set(result) != {'command_id', 'command_token', 'status', 'failure_class'}:
                    raise TaskError('invalid_browser_execution_result')
                failure_class = result.get('failure_class')
                if failure_class not in _FAILURE_CLASSES:
                    raise TaskError('invalid_browser_execution_failure')
                store.record_local_failure(task_id, action_id, command_id,
                    outcome=status, failure_class=failure_class)
                response = {'status': status, 'failure_class': failure_class,
                    'duplicate': False}
            else:
                raise TaskError('invalid_browser_execution_result')
            pending.result_request = dict(result)
            pending.response = dict(response)
            pending.future.set_result(response)
            return dict(response)

    @staticmethod
    def _expected_spec(command):
        submitted, mode, variant = _ROLE_CONTRACT[command['role_ref']]
        spec={
            'adapter_ref': ('local-prototype-canary-v1'
                if is_prototype_matched_suite_profile(command.get('fixture_profile'))
                else 'local-dom-canary-v1'),
            'target_origin': command['target_origin'],
            'role_ref': command['role_ref'],
            'input_hash': digest({'variant': variant}),
            'effect_class': 'readonly',
        }
        if 'plan_receipt_sha256' in command:
            spec['plan_receipt_sha256']=command['plan_receipt_sha256']
        return spec

    def wait(self, command_id):
        return self._wait(command_id, None)

    def _wait(self, command_id, store):
        with self._lock:
            pending = self._pending.get(command_id)
        if pending is None:
            raise TaskError('browser_command_not_found')
        remaining = max(0.0, pending.expires_at - time.monotonic())
        try:
            response = pending.future.result(timeout=remaining)
        except FutureTimeout:
            with self._lock:
                # A result can race the timeout; re-check while holding the same
                # lock used by complete() before deciding that the effect is unknown.
                if pending.future.done():
                    response = pending.future.result()
                else:
                    if store is None:
                        raise TaskConflict('browser_execution_outcome_unknown') from None
                    outcome = 'unknown_outcome' if pending.claimed else 'not_started'
                    failure_class = ('browser_execution_unknown' if pending.claimed
                        else 'browser_result_timeout')
                    store.record_local_failure(pending.command['task_id'],
                        pending.command['action_id'], command_id,
                        outcome=outcome, failure_class=failure_class)
                    response = {'status': outcome, 'failure_class': failure_class}
                    pending.result_request = {'status': outcome, 'failure_class': failure_class}
                    pending.response = dict(response)
                    pending.future.set_result(response)
        with self._lock:
            self._pending.pop(command_id, None)
        if response['status'] != 'completed':
            raise TaskConflict('browser_execution_' + response['status'])
        return response['receipt']

    def execute_plan(self, store, task_id, plan, receipts, target, *, return_grant=False,
                     capture=None, source_script=None):
        """Run one planner-approved candidate through the visible Electron view."""
        from .audit_local_adapter import PlanBoundBrowserAdapter
        from .audit_runtime_contract import issue_preflight

        if type(return_grant) is not bool:
            raise TaskError('browser_execution_grant_return_setting_invalid')
        adapter = PlanBoundBrowserAdapter(None)
        task = adapter.validate_intent(store, task_id, plan, receipts,
            target=target,capture=capture,source_script=source_script)
        from .audit_strategy_registry import PROTOTYPE_OBJECT_EFFECT
        specification_adapter=adapter
        if plan['body']['plan']['rule_ir']==PROTOTYPE_OBJECT_EFFECT:
            from .audit_local_adapter import PrototypeEffectBrowserAdapter
            specification_adapter=PrototypeEffectBrowserAdapter()
        # This executor is bound to the already-observed visible BrowserView;
        # do not fetch the fixture through the legacy Docker HTTP client again.
        grant = issue_preflight(task, target, receipts, identity_only=True)
        task = store.transition(task_id, 'discovering',
            expected_revision=task['revision'], preflight_receipt=grant)
        action = store.propose_action(task_id,
            'visible-plan:' + digest(plan['body']['plan']),
            dict(specification_adapter.specification(target, control='candidate'),
                plan_receipt_sha256=digest(plan['body'])))
        if action['status'] != 'proposed':
            raise TaskConflict('browser_action_already_dispatched')
        command_id = self.prepare(task, action, grant, target,plan_receipt=plan)
        try:
            store.dispatch_local(task_id, action['id'], grant, command_id=command_id)
        except BaseException:
            with self._lock:
                self._pending.pop(command_id, None)
            raise
        execution=self._wait(command_id, store)
        return (execution,grant) if return_grant else execution

    def execute_feedback_plan(self,store,task_id,feedback_plan,receipts,target,capture,
                              source_script,parent_plan,parent_execution,grant):
        """Execute one LLM-selected matched-safe control, never a repeated candidate."""
        from .audit_local_adapter import PlanBoundBrowserAdapter
        adapter=PlanBoundBrowserAdapter(None)
        task=adapter.validate_feedback_intent(store,task_id,feedback_plan,receipts,
            target=target,capture=capture,source_script=source_script,
            parent_plan=parent_plan,execution=parent_execution)
        if (not verify_execution_grant(grant,task) or
                grant['body'].get('session_id')!=target.session_id or
                grant['body'].get('source_sha256')!=target.script_sha256):
            raise TaskError('feedback_execution_preflight_binding_mismatch')
        spec=dict(adapter.specification(target,control='negative'),
            plan_receipt_sha256=digest(feedback_plan['body']))
        action=store.propose_action(task_id,
            'feedback-plan:'+digest(feedback_plan['body']),spec)
        if action['status']!='proposed':raise TaskConflict('feedback_action_already_dispatched')
        command_id=self.prepare(task,action,grant,target,plan_receipt=feedback_plan)
        try:
            store.dispatch_local(task_id,action['id'],grant,command_id=command_id)
        except BaseException:
            with self._lock:self._pending.pop(command_id,None)
            raise
        return self._wait(command_id,store)

    def execute_matched_suite_role(self,store,task_id,role_ref,action_index,target,grant):
        """Execute one pre-registered evaluator role on its own disposable fixture."""
        from .audit_local_adapter import LocalBrowserAdapter
        from .audit_task_store import RUNNING
        task=store.get(task_id)
        if (task['status'] not in RUNNING or not verify_execution_grant(grant,task) or
                grant['body'].get('session_id')!=target.session_id or
                grant['body'].get('target_attestation')!=target.attestation or
                grant['body'].get('successor_action_index')!=action_index or
                grant['body'].get('successor_role_ref')!=role_ref or
                len(store.action_list(task_id))+1!=action_index or
                not is_browser_matched_suite_profile(target.attestation.get('fixture_profile')) or
                not target.verify_identity()):
            raise TaskError('matched_suite_role_preflight_mismatch')
        prototype_profile=is_prototype_matched_suite_profile(
            target.attestation.get('fixture_profile'))
        if prototype_profile:
            from .audit_local_adapter import PrototypeEffectBrowserAdapter
            adapter=PrototypeEffectBrowserAdapter()
            controls={'prototype_submit_candidate':('candidate',False),
                'prototype_submit_reference':('reference',False),
                'prototype_submit_hard_negative':('negative',False),
                'observe_only':('ask',True)}
        else:
            adapter=LocalBrowserAdapter(None)
            controls={'dom_submit_candidate':('candidate',False),
                'dom_submit_reference':('reference',False),
                'dom_submit_hard_negative':('negative',False),
                'observe_only':('ask',True)}
        if role_ref not in controls:raise TaskError('matched_suite_role_not_registered')
        control,ask=controls[role_ref]
        spec=adapter.specification(target,ask=ask,control=control)
        action=store.propose_action(task_id,
            f'matched-suite:{action_index}:{role_ref}',spec)
        if action['status']!='proposed':raise TaskConflict('matched_suite_action_already_dispatched')
        command_id=self.prepare(task,action,grant,target)
        try:store.dispatch_local(task_id,action['id'],grant,command_id=command_id)
        except BaseException:
            with self._lock:self._pending.pop(command_id,None)
            raise
        return self._wait(command_id,store)

    def _prune(self, now):
        for command_id, pending in list(self._pending.items()):
            if pending.expires_at <= now and pending.future.done():
                self._pending.pop(command_id, None)
