"""Contract tests for the declarative audit model registry.

These assert that the white-box logic-pair head is a first-class named head
rather than an unlabelled legacy artifact, that the existing runtime profiles
still resolve to the same checkpoints, and that no head claims authority it
cannot prove.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import audit_model_registry as registry  # noqa: E402


def test_whitebox_logic_pair_head_is_pg588_and_first_class():
    whitebox = registry.heads_for_role(registry.ROLE_WHITEBOX_LOGIC_PAIR)
    assert whitebox == ['pg588-v5-single-graph']
    entry = registry.head('pg588-v5-single-graph')
    assert entry['family'] == 'pg584-logic-pairs-v5'
    assert entry['input_contract'] == 'pg588-logic-pairs-v5-zero-oracle'
    assert entry['worker'] == 'app.audit_model_worker'
    # The role must not be described as a migration placeholder.
    assert 'legacy' not in entry['role']


def test_profiles_preserve_the_existing_checkpoint_pairs():
    legacy = registry.profile_heads('legacy_v1')
    assert legacy == {'A': 'pg384-browser-v1', 'B': 'pg588-v5-single-graph'}
    candidate = registry.profile_heads('axis_collector_pilot_v2')
    assert candidate == {'A': 'bba-A-collector-coordinates-v2',
                         'B': 'bba-B-return-member-v34.2-v1.3'}
    assert registry.profile_heads('unknown_profile') == {}


def test_registry_pins_match_the_runtime_worker_pins():
    """The registry must not drift from the worker that actually loads weights."""
    source = (ROOT / 'app' / 'audit_model_worker.py').read_text(encoding='utf-8')
    for model_id in ('pg384-browser-v1', 'pg588-v5-single-graph'):
        entry = registry.head(model_id)
        assert entry['checkpoint_sha256'] in source, model_id
        assert Path(entry['checkpoint']).as_posix() in source, model_id


def test_every_head_declares_advisory_limits_only():
    for model_id, entry in registry.HEADS.items():
        limits = registry.COMMON_LIMITS
        assert limits['advisory_only'] is True, model_id
        assert limits['accuracy_evaluated'] is False, model_id
        assert limits['promotion_allowed'] is False, model_id
        assert limits['finding_authority'] is False, model_id
        assert limits['execution_authority'] is False, model_id
        assert entry['checkpoint_sha256'] and len(entry['checkpoint_sha256']) == 64


def test_lane_plans_cover_all_three_roles():
    assert registry.heads_for_lane('source_only') == [
        'pg588-v5-single-graph', 'bba-B-return-member-v34.2-v1.3']
    assert registry.heads_for_lane('website_only') == [
        'pg384-browser-v1', 'bba-A-collector-coordinates-v2']
    assert set(registry.heads_for_lane('joined')) == set(registry.HEADS)
    assert registry.heads_for_lane('nope') == []


def test_declared_checkpoints_exist_and_are_pinned():
    report = registry.verify_heads(hash_files=False)
    missing = [model_id for model_id, row in report.items() if not row['present']]
    assert missing == [], 'declared head checkpoint missing: %s' % missing


def test_describe_is_bounded_and_contains_no_paths_or_weights():
    payload = registry.describe()
    assert payload['schema'] == registry.SCHEMA
    assert len(payload['heads']) == len(registry.HEADS)
    text = json.dumps(payload, ensure_ascii=False)
    assert '.pt' not in text, 'checkpoint paths must not leak into UI payloads'
    for row in payload['heads']:
        assert row['finding_authority'] is False
        assert row['accuracy_evaluated'] is False
        assert len(row['checkpoint_sha256']) == 64
