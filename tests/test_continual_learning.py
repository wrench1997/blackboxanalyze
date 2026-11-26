"""Unit Tests for Continual Learning, Dynamic Prototypes, and Adversarial Self-Play."""

from __future__ import annotations

import pytest
import torch

from app.pg295_causal_moe import CausalMoEConfig
from app.pg394_lh_v8_structured import history_category_order
from app.pg416_cpg_encoder import RULE_CLASSES
from app.pg417_aar_reasoner import PG417AARReasoner
from app.pg417_self_play import AdversarialSelfPlayEngine


def test_dynamic_prototype_registration_and_expansion() -> None:
    vocab = {"<pad>": 0, "<unk>": 1, "test_tok": 2, "history_observation=typed": 3}
    classes = {
        "next_action": {"abstain": 0, "ask": 1, "confirm": 2, "repair": 3},
        "safe_to_send": {"0": 0, "1": 1},
        "repair_action": {"abstain": 0, "repair": 1},
        "ask_reason": {"none": 0, "threat_detected": 1},
        "probe_variant_ref": {"v0": 0, "v1": 1},
        "observation_goal": {"g0": 0, "g1": 1},
        "belief_update": {"b0": 0, "b1": 1},
        "value_bucket": {"v0": 0, "v1": 1},
    }
    cfg = CausalMoEConfig(d_model=64, n_heads=4, n_layers=2)

    model = PG417AARReasoner(
        vocabulary_size=len(vocab),
        config=cfg,
        slot_classes=classes,
        vocabulary=vocab,
        history_observation_ids=[3],
        action_bundle_order=[],
        history_category_order=history_category_order(vocab),
        enable_cpg_encoder=True,
        enable_semantic_metric=True,
    )

    assert model.rule_prototypes.shape == (9, 9)
    assert len(model.dynamic_rule_classes) == 9

    # 1. Dynamically Register Novel Rule: SEC-LOGIC-009
    novel_sig = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    new_idx = model.register_new_prototype("SEC-LOGIC-009", new_category_id=3, signature=novel_sig)

    assert new_idx == 9
    assert model.rule_prototypes.shape == (10, 9)
    assert len(model.dynamic_rule_classes) == 10
    assert model.rule_to_cat_indices.shape == (10,)

    # 2. Forward pass with expanded 10-class output
    batch_size = 2
    seq_len = 8
    context_ids = torch.randint(0, len(vocab), (batch_size, seq_len))
    context_mask = torch.ones((batch_size, seq_len), dtype=torch.bool)
    cpg_types = torch.randint(0, 10, (batch_size, 16))
    cpg_taints = torch.zeros((batch_size, 16), dtype=torch.long)
    cpg_rels = torch.zeros((batch_size, 16, 16), dtype=torch.long)
    cpg_masks = torch.ones((batch_size, 16), dtype=torch.bool)

    outputs = model(
        context_ids,
        context_mask,
        cpg_node_types=cpg_types,
        cpg_taint_statuses=cpg_taints,
        cpg_rel_matrix=cpg_rels,
        cpg_node_mask=cpg_masks,
    )

    assert outputs["rule_classification_metric"].shape == (batch_size, 10)
    assert outputs["rule_classification"].shape == (batch_size, 10)


def test_open_set_novelty_detection() -> None:
    vocab = {"<pad>": 0, "<unk>": 1}
    classes = {
        "next_action": {"abstain": 0, "ask": 1},
        "safe_to_send": {"0": 0, "1": 1},
        "repair_action": {"abstain": 0, "repair": 1},
        "ask_reason": {"none": 0},
        "probe_variant_ref": {"v0": 0},
        "observation_goal": {"g0": 0},
        "belief_update": {"b0": 0},
        "value_bucket": {"v0": 0},
    }
    cfg = CausalMoEConfig(d_model=64, n_heads=4, n_layers=2)
    model = PG417AARReasoner(
        vocabulary_size=len(vocab),
        config=cfg,
        slot_classes=classes,
        vocabulary=vocab,
        history_observation_ids=[0],
        action_bundle_order=[],
        history_category_order=history_category_order(vocab),
        enable_cpg_encoder=True,
        enable_semantic_metric=True,
    )

    h_adapted = torch.randn(4, 64)
    is_novel, novelty_score = model.detect_novel_class(h_adapted, threshold=0.5)

    assert is_novel.shape == (4,)
    assert novelty_score.shape == (4,)
    assert is_novel.dtype == torch.bool


def test_adversarial_self_play_engine_step() -> None:
    device = torch.device("cpu")
    vocab = {"<pad>": 0, "<unk>": 1, "cpg_modality=active": 2, "cpg_language=python": 3, "cpg_node_count=4": 4}
    classes = {
        "next_action": {"abstain": 0, "ask": 1, "confirm": 2, "repair": 3},
        "safe_to_send": {"0": 0, "1": 1},
        "repair_action": {"abstain": 0, "repair": 1},
        "ask_reason": {"none": 0, "threat_detected": 1},
        "probe_variant_ref": {"v0": 0, "v1": 1},
        "observation_goal": {"g0": 0, "g1": 1},
        "belief_update": {"b0": 0, "b1": 1},
        "value_bucket": {"v0": 0, "v1": 1},
    }
    cfg = CausalMoEConfig(d_model=64, n_heads=4, n_layers=2)
    model = PG417AARReasoner(
        vocabulary_size=len(vocab),
        config=cfg,
        slot_classes=classes,
        vocabulary=vocab,
        history_observation_ids=[0],
        action_bundle_order=[],
        history_category_order=history_category_order(vocab),
        enable_cpg_encoder=True,
        enable_semantic_metric=True,
    )

    engine = AdversarialSelfPlayEngine(
        reasoner=model,
        ds_vocab=vocab,
        classes=classes,
        device=device,
        learning_rate=1e-3,
        seed=41701,
    )

    res = engine.run_exploration_step(step_idx=1)
    assert res.step == 1
    assert isinstance(res.verification_passed, bool)
    assert isinstance(res.reward, float)
    assert isinstance(res.loss, float)
    assert res.elapsed_ms > 0
