"""R3a acceptance: the collector-coordinate migration is append-only and untrained.

Guards the contract, not capability. If these artifacts are absent the test is
skipped rather than silently passing.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_DIR = ROOT / 'research/website_hybrid_plan_execution_v1/collector_coordinates_v3'
CANDIDATE = CANDIDATE_DIR / 'candidate.pt'
MANIFEST = CANDIDATE_DIR / 'manifest.json'
AUDIT = CANDIDATE_DIR / 'audit.json'
PARENT = ROOT / 'research/website_hybrid_plan_execution_v1/collector_coordinates_v2/candidate.pt'
PARENT_PIN = 'c3b444587fa2175bcdcb4dec78a228453e030a849f7e55d9ee178385c305af1c'
SCHEMA = 'bba-A-collector-coordinates-v3'

pytestmark = pytest.mark.skipif(
    not (CANDIDATE.exists() and MANIFEST.exists() and AUDIT.exists()),
    reason='R3a migration artifacts not present')


def _manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def _audit():
    return json.loads(AUDIT.read_text(encoding='utf-8'))


def test_manifest_declares_an_append_only_untrained_migration():
    manifest = _manifest()
    assert manifest['status'] == 'passed_r3a_collector_coordinate_migration'
    assert manifest['schema'] == SCHEMA
    assert manifest['parent_sha256'] == PARENT_PIN
    assert manifest['vocabulary_size'] - manifest['old_vocabulary_size'] == manifest['new_embedding_rows']
    assert manifest['new_embedding_rows'] > 0
    # coordinates only: nothing was trained and no heldout row was touched
    assert manifest['new_rows_training_steps'] == 0
    assert manifest['heldout_rows_fit'] == 0
    assert manifest['probes_used_for_vocabulary'] == 0
    assert manifest['probes_used_for_training'] == 0
    # no authority is granted by a vocabulary migration
    assert manifest['forward_allowed'] is False
    assert manifest['promotion_allowed'] is False
    assert manifest['runtime_selected'] is False
    assert manifest['accuracy_evaluated'] is False
    assert manifest['expected_readiness_after_migration'] == 'quarantined_untrained_collector_coordinates'


def test_manifest_claims_old_behaviour_was_preserved():
    manifest = _manifest()
    assert manifest['old_token_ids_preserved'] is True
    assert manifest['old_non_embedding_tensors_bitwise_equal'] is True
    assert manifest['old_composition_logits_bitwise_equal'] is True
    assert manifest['old_LM_prefix_logits_close'] is True
    assert manifest['axis_probe_tokens'] == 26
    assert manifest['actual_root_forwards'] == 2 + 2 * len(manifest['compatibility_probes'])


def test_every_real_probe_has_zero_unknown_under_the_current_tokenizer():
    manifest = _manifest()
    probes = manifest['compatibility_probes']
    assert len(probes) >= 3
    for probe in probes:
        assert probe['unknown_tokens_after_current_tokenizer'] == 0, probe['probe']
        assert probe['retokenized_tokens'] > 0
        assert probe['backbone_hidden_bitwise_equal'] is True
        # stale pre-migration tokens stay visible as diagnostics, never as coverage
        assert 'stale_note' in probe


def test_independent_audit_passed_without_issues():
    audit = _audit()
    assert audit['status'] == 'passed'
    assert audit['issues'] == []
    assert audit['parent_sha256'] == PARENT_PIN
    assert audit['old_token_ids_preserved'] is True
    assert audit['non_embedding_tensors_bitwise_equal'] is True
    assert audit['old_embedding_rows_bitwise_equal'] is True
    assert audit['lm_head_tied'] is True
    assert audit['old_position_rows_bitwise_equal'] is True
    assert audit['new_rows_training_steps'] == 0
    assert audit['heldout_rows_fit'] == 0
    assert audit['training_executed'] is False
    assert audit['target_contacted'] is False
    assert audit['promotion_allowed'] is False
    assert audit['accuracy_evaluated'] is False
    for row in audit['coverage']:
        assert row['unknown_tokens'] == 0, row['probe']


def test_checkpoint_itself_matches_the_declared_contract():
    import torch

    from app.audit_model_worker import file_sha

    assert file_sha(PARENT) == PARENT_PIN, 'parent checkpoint must stay untouched'
    parent = torch.load(PARENT, map_location='cpu', weights_only=True, mmap=True)
    candidate = torch.load(CANDIDATE, map_location='cpu', weights_only=True, mmap=True)
    manifest = _manifest()

    assert candidate['schema'] == SCHEMA
    assert len(candidate['vocabulary']) == manifest['vocabulary_size']
    metadata = candidate['collector_coordinate_metadata']
    assert metadata['new_rows_training_steps'] == 0
    assert metadata['heldout_rows_fit'] == 0
    assert metadata['parent_checkpoint_sha256'] == PARENT_PIN
    assert candidate['promotion_allowed'] is False
    assert candidate['runtime_selected'] is False
    # append-only: every old token keeps its id and the embedding prefix is identical
    old_vocabulary = parent['vocabulary']
    assert all(candidate['vocabulary'].get(token) == index
        for token, index in old_vocabulary.items())
    assert torch.equal(
        candidate['model_state']['backbone.token_embedding.weight'][:len(old_vocabulary)],
        parent['model_state']['backbone.token_embedding.weight'])
    # position window was not widened by this step
    assert (candidate['model_state']['backbone.position_embedding.weight'].shape[0]
        == parent['model_state']['backbone.position_embedding.weight'].shape[0]
        == candidate['config']['max_length'])
