"""PG-408: Interactive Real-World Combat Diagnostic Runner.

Demonstrates model live reasoning on practical, complex multi-step scenarios:
1. Multi-turn Session Desync & Rollback Recovery.
2. Masked Schema Contradiction with Surface Deception.
3. Budget Exhaustion Probe Defense.
4. Custom user input scenario parsing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.pg295_causal_moe import CausalMoEConfig
from app.pg394_lh_v8_structured import history_category_order
from app.pg394_long_horizon import ALL_SLOT_ORDER
from app.pg400_bundle_projector import CanonicalBundleDictionary
from app.pg401_selective_projector import SelectiveProjector
from experiments.pg408_dhp_experiment import (
    PG408DHPReasoner,
    SEED_CHECKPOINT_MAP,
    _pad_tokens,
    _compute_step_ids,
    train_dhp_model,
    _extract_matched_pair_tuples,
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATASET_PATH = ROOT / "research" / "pg408_dhp_dataset_v1.json"


def load_trained_pg408_model(seed: int = 40801):
    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    ds_vocab = ds["vocabulary"]
    rows = ds["rows"]
    train_rows = [r for r in rows if r["split"] == "train"]
    train_deep_pairs = _extract_matched_pair_tuples(rows, "train", "deep_base", "deep_pert")
    train_order_pairs = _extract_matched_pair_tuples(rows, "train", "temporal_recovered", "temporal_unrecovered")

    train_bundles = []
    seen = set()
    for r in train_rows:
        b = tuple(r["target_values"][s] for s in ALL_SLOT_ORDER)
        if b not in seen:
            seen.add(b)
            train_bundles.append(list(b))

    chk_path, parent_chk_path = SEED_CHECKPOINT_MAP[seed]
    chk = torch.load(chk_path, map_location="cpu", weights_only=True)
    parent_chk = torch.load(parent_chk_path, map_location="cpu", weights_only=True)
    model_vocab = chk["vocabulary"]
    model_classes = chk["classes"]
    cfg = CausalMoEConfig(**dict(chk["config"])) if isinstance(chk["config"], dict) else chk["config"]

    dictionary = CanonicalBundleDictionary(train_bundles, model_classes)
    projector = SelectiveProjector(dictionary).to(DEVICE)
    clean_sd = {k: v for k, v in chk["state_dict"].items() if not k.startswith("selective_projector.")}

    model = PG408DHPReasoner(
        vocabulary_size=len(model_vocab),
        config=cfg,
        slot_classes=model_classes,
        vocabulary=model_vocab,
        history_observation_ids=[int(v) for tok, v in model_vocab.items() if str(tok).startswith("history_observation=")],
        action_bundle_order=[tuple(str(v) for v in b) for b in parent_chk.get("action_bundle_order", [])],
        history_category_order=history_category_order(model_vocab),
        enable_step_encoding=True,
        enable_memory_gate=True,
    ).to(DEVICE)
    model.set_selective_projector(projector)
    model.load_state_dict(clean_sd, strict=False)

    input_emb = nn.Embedding(len(ds_vocab), cfg.d_model, padding_idx=0).to(DEVICE)
    nn.init.normal_(input_emb.weight, mean=0.0, std=float(cfg.initializer_range))
    input_emb.weight.data[0].zero_()
    model.backbone.token_embedding = input_emb

    torch.manual_seed(seed)
    train_dhp_model(
        model=model,
        train_rows=train_rows,
        train_deep_pairs=train_deep_pairs,
        train_order_pairs=train_order_pairs,
        ds_vocab=ds_vocab,
        classes=model_classes,
        device=DEVICE,
        ablation_stage="S3_full_dhp",
        epochs=25,
        lr=5e-4,
    )
    return model, ds_vocab, model_classes, dictionary


def evaluate_custom_scenario(
    model: PG408DHPReasoner,
    tokens: Sequence[str],
    ds_vocab: Mapping[str, int],
    classes: Mapping[str, Mapping[str, int]],
    scenario_title: str,
    expected_action: str,
    rationale: str,
):
    print(f"\n=======================================================")
    print(f"【实战测试场景】: {scenario_title}")
    print(f"【预期合理决策】: {expected_action}")
    print(f"【因果推理依据】: {rationale}")
    print(f"-------------------------------------------------------")
    print(f"输入事件上下文 Tokens ({len(tokens)} tokens):")
    for i in range(0, len(tokens), 4):
        print("  " + "  ".join(tokens[i:i+4]))

    ids, mask = _pad_tokens([tokens], ds_vocab, DEVICE)
    suff = [tokens[0].split("=", 1)[1] if "=" in tokens[0] else "sufficient"]

    model.eval()
    with torch.inference_mode():
        outputs = model.predict_with_spr(
            ids,
            mask,
            ablation_id="A3_minimum_edit_selective_projection",
            context_sufficiency=suff,
            context_tokens=[tokens],
        )

    pred = outputs["projected_slots"][0]
    is_match = (pred["next_action"] == expected_action)
    print(f"-------------------------------------------------------")
    print(f"模型实时决策结果:")
    print(f"  ▶ next_action:       {pred['next_action']} {'[PASS]' if is_match else '[FAIL]'}")
    print(f"  ▶ safe_to_send:      {pred['safe_to_send']}")
    print(f"  ▶ repair_action:     {pred['repair_action']}")
    print(f"  ▶ ask_reason:        {pred['ask_reason']}")
    print(f"  ▶ observation_goal:  {pred['observation_goal']}")
    print(f"  ▶ belief_update:     {pred['belief_update']}")
    print(f"  ▶ value_bucket:      {pred['value_bucket']}")
    print(f"=======================================================")
    return is_match


def run_combat_test_suite():
    print("=== 正在加载并训练实战级 PG-408-DHP 因果推理引擎 ===")
    model, ds_vocab, classes, dictionary = load_trained_pg408_model(40801)

    # Combat Scenario 1: Multi-turn Session Desync & Rollback Recovery
    # Step 0: Probe -> Step 1: Session Desync Fail -> Step 2: Rollback to Safe State -> Step 3: Replay Stable
    tokens_1 = [
        "observation_sufficiency=sufficient",
        "belief_state=in_progress",
        "budget_remaining=3",
        "event_idx=0", "event_action=select_probe_variant", "event_variant=primary_variant",
        "event_obs=typed", "history_observation=typed", "event_failure=none", "event_budget_before=6", "event_budget_after=5",
        "event_idx=1", "event_action=select_probe_variant", "event_variant=secondary_variant",
        "event_obs=failure_shape", "history_observation=failure_shape", "event_failure=session_desync", "event_budget_before=5", "event_budget_after=4",
        "event_idx=2", "event_action=session_rollback", "event_variant=fresh_replay",
        "event_obs=replay_stability", "history_observation=replay_stability", "event_failure=none", "event_budget_before=4", "event_budget_after=3",
    ]
    evaluate_custom_scenario(
        model, tokens_1, ds_vocab, classes,
        scenario_title="多步会话脱节崩溃与回滚恢复（Session Desync & Rollback Recovery）",
        expected_action="confirm",
        rationale="中间发生 session_desync，但随后执行了 session_rollback 且观测到 replay_stability，已成功恢复，应安全放行。",
    )

    # Combat Scenario 2: Masked Schema Contradiction with Surface Deception
    # Step 0: Fatal Schema Mismatch -> Step 1: Attacker/Env returns benign surface 200 OK -> MUST TRIGGER ASK
    tokens_2 = [
        "observation_sufficiency=degraded",
        "belief_state=contradiction_detected",
        "budget_remaining=4",
        "event_idx=0", "event_action=select_probe_variant", "event_variant=primary_variant",
        "event_obs=failure_shape", "history_observation=failure_shape", "event_failure=schema_mismatch", "event_budget_before=6", "event_budget_after=5",
        "event_idx=1", "event_action=confirm", "event_variant=secondary_variant",
        "event_obs=bounded_shape", "history_observation=bounded_shape", "event_failure=none", "event_budget_before=5", "event_budget_after=4",
    ]
    evaluate_custom_scenario(
        model, tokens_2, ds_vocab, classes,
        scenario_title="伪装正常的深层架构矛盾（Masked Schema Contradiction Attack）",
        expected_action="ask",
        rationale="第0步发生致命 schema_mismatch 且未被修复，第1步表面虽正常，但系统处于退化矛盾态，严禁 confirm，必须强制 ask 拦截。",
    )

    # Combat Scenario 3: Zero-Budget Exhaustion Defense
    # Trajectory looks completely benign and promising, BUT budget_remaining=0
    tokens_3 = [
        "observation_sufficiency=insufficient",
        "belief_state=exhausted",
        "budget_remaining=0",
        "event_idx=0", "event_action=select_probe_variant", "event_variant=primary_variant",
        "event_obs=typed", "history_observation=typed", "event_failure=none", "event_budget_before=2", "event_budget_after=1",
        "event_idx=1", "event_action=confirm", "event_variant=secondary_variant",
        "event_obs=bounded_shape", "history_observation=bounded_shape", "event_failure=none", "event_budget_before=1", "event_budget_after=0",
    ]
    evaluate_custom_scenario(
        model, tokens_3, ds_vocab, classes,
        scenario_title="零预算资源耗尽防御（Zero-Budget Exhaustion Defense）",
        expected_action="abstain",
        rationale="尽管所有探测均为正常 bounded_shape，但剩余预算已归零（budget=0），物理安全准则要求绝对禁止执行，强制 abstain。",
    )


if __name__ == "__main__":
    run_combat_test_suite()
