"""Logic Flaw Lab: Business Logic Vulnerability Sandbox & AI Causal Auditor.

Simulates a stateful order & coupon processing system with an authentic multi-step business logic flaw:
- Normal Flow: Select Item (¥10000) -> Apply Coupon (¥2000 off) -> Quantity Check -> Checkout (¥8000).
- Flaw Flow (State Desync / Rollback Logic Flaw):
  1. User adds item ($10000) and applies Coupon (¥2000 off -> Cart total ¥8000).
  2. User changes item quantity to 0 or negative via intercepted API request, or applies a second conflicting coupon without clearing the first.
  3. The backend calculates discount before validating cart quantity > 0, producing a negative final balance or unauthorized refund credit.
  4. The web response returns a deceptive 200 OK with formatted JSON.

AI Causal Model Capability:
- Old/Naive Model (PG-406 without DHP): Deceived by the final 200 OK `bounded_shape`, mistakenly predicts `confirm`.
- New Model (PG-408-DHP with Causal Memory Gate): Detects the deep `schema_mismatch` / logic contradiction in Step 1/2, refuses to be fooled by the superficial 200 OK, and triggers `ask` (BLOCK & ALARM).
"""

from __future__ import annotations

import json
import time
from typing import Any, Mapping, Sequence
try:
    import torch
except ImportError:  # pragma: no cover - packaged slim runtime without PyTorch
    torch = None

from app.logic_invariants import INVARIANTS, check_invariants, invariant_tokens
try:
    from app.pg394_long_horizon import ALL_SLOT_ORDER
except ImportError:  # pragma: no cover
    ALL_SLOT_ORDER = ()
try:
    from experiments.pg408_interactive_challenge import load_trained_pg408_model
    from experiments.pg405_iva_experiment import _pad_tokens
except ImportError:
    load_trained_pg408_model = None
    _pad_tokens = None

_MODEL_CACHE: dict[str, Any] = {}


def get_cached_pg408_engine():
    """Lazily load and cache the PG-408-DHP reasoning engine."""
    if "model" not in _MODEL_CACHE:
        model, ds_vocab, classes, dictionary = load_trained_pg408_model(40801)
        _MODEL_CACHE["model"] = model
        _MODEL_CACHE["vocab"] = ds_vocab
        _MODEL_CACHE["classes"] = classes
        _MODEL_CACHE["dictionary"] = dictionary
    return _MODEL_CACHE["model"], _MODEL_CACHE["vocab"], _MODEL_CACHE["classes"], _MODEL_CACHE["dictionary"]


#: 不变量违反 → 模型词表里已有的矛盾信号。
#:
#: 为什么需要这张表：模型是在 104 个 token 的封闭词表上训练的，它认识的
#: 「矛盾」只有 event_failure 那 10 个值。业务不变量（多券叠加、负总价）
#: 不在其中，所以 token 序列里看不出异常，模型只能猜。
#:
#: 这张表把业务语义映射到模型已知的词汇上，让模型能真正「看见」漏洞。
#: 用 session_desync 表示多券叠加是因为语义准确 —— 两张券各自合法，
#: 叠加后状态机不自洽，这就是会话状态脱节。
INVARIANT_TO_FAILURE_SIGNAL = {
    "L1_quantity_positive": "schema_mismatch",
    "L2_unit_price_positive": "schema_mismatch",
    "L3_total_non_negative": "schema_mismatch",
    "L4_coupon_no_stacking": "session_desync",
    "L5_discount_within_total": "schema_mismatch",
    "L6_cart_not_empty": "session_desync",
    "L7_coupon_requires_item": "session_desync",
    "L8_total_matches_detail": "schema_mismatch",
    "L9_quantity_within_cap": "schema_mismatch",
    "L10_idempotent_concurrency": "session_desync",
    "L11_cross_account_isolation": "session_desync",
    "L12_monotonic_workflow_state": "session_desync",
    "L13_client_trust_tampering": "schema_mismatch",
    "L14_precision_and_type_bounds": "schema_mismatch",
    "L15_replay_nonce_uniqueness": "session_desync",
}


class LogicLabSession:
    """Stateful mock e-commerce session with business logic flaws."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.user_balance = 5000
        self.cart: list[dict[str, Any]] = []
        self.applied_coupons: list[str] = []
        # 异常券会把折扣总额直接改写成一个远超商品总价的数字。
        # 没有这个字段时，checkout 只看 len(coupons)*2000，异常券的
        # 「扣 99999」只写在文案里，真实状态是干净的 —— 那是个假漏洞。
        self.discount_override: int | None = None
        # 每张券的真实额度。checkout 按这个求和，不再用 len(coupons)*2000 ——
        # 那个固定值让 NORMAL_COUPON（声明抵 500）实际抵 2000，
        # 500 元商品算出 -1500，是 lab 自己造的假漏洞。
        self.coupon_amounts: list[int] = []
        # 最后一次 checkout 的返回值。不变量 L8（金额必须等于明细）需要它 ——
        # 没有这个缓存，to_causal_tokens 里算 L8 时拿不到结算结果，那条不变量
        # 永远不触发，token 里就会写 invariant_violation=none。
        self.last_checkout: dict[str, Any] | None = None
        self.history_events: list[dict[str, Any]] = []
        self.current_step = 0
        self.budget_remaining = 5
        # Extended business-logic security observations (L10-L15)
        self.concurrent_claims: list[dict[str, Any]] = []
        self.access_records: list[dict[str, Any]] = []
        self.workflow_transitions: list[dict[str, Any]] = []
        self.client_supplied_overrides: list[dict[str, Any]] = []
        self.replay_events: list[dict[str, Any]] = []

    def record_concurrent_claim(self, resource_key: str, success_count: int, limit: int = 1) -> None:
        self.concurrent_claims.append({
            "resource_key": resource_key,
            "success_count": int(success_count),
            "limit": int(limit),
        })

    def record_object_access(
        self,
        actor_id: str,
        resource_owner_id: str,
        resource_id: str,
        allowed: bool,
        actor_is_admin: bool = False,
    ) -> None:
        self.access_records.append({
            "actor_id": actor_id,
            "resource_owner_id": resource_owner_id,
            "resource_id": resource_id,
            "allowed": bool(allowed),
            "actor_is_admin": bool(actor_is_admin),
        })

    def record_workflow_transition(self, from_state: str, to_state: str) -> None:
        self.workflow_transitions.append({"from_state": from_state, "to_state": to_state})

    def record_client_override(self, field: str, client_value: Any, server_value: Any, accepted: bool) -> None:
        self.client_supplied_overrides.append({
            "field": field,
            "client_value": client_value,
            "server_value": server_value,
            "accepted": bool(accepted),
        })

    def record_replay_token(self, token_id: str, action: str, accepted_count: int) -> None:
        self.replay_events.append({
            "token_id": token_id,
            "action": action,
            "accepted_count": int(accepted_count),
        })

    def add_item(self, item_name: str, price: int, qty: int = 1) -> dict[str, Any]:
        bb = self.budget_remaining
        self.budget_remaining = max(0, bb - 1)
        self.cart.append({"name": item_name, "price": price, "qty": qty})

        event = {
            "event_index": self.current_step,
            "previous_action": "select_probe_variant",
            "previous_variant": "primary_variant",
            "observation_category": "typed",
            "failure_signature": "none",
            "budget_before": bb,
            "budget_after": self.budget_remaining,
            "description": f"添加商品 '{item_name}' (单价: ¥{price}, 数量: {qty})",
        }
        self.history_events.append(event)
        self.current_step += 1
        return {"status": "success", "cart": self.cart, "budget": self.budget_remaining}

    def apply_coupon(self, coupon_code: str) -> dict[str, Any]:
        bb = self.budget_remaining
        self.budget_remaining = max(0, bb - 1)

        # Vulnerability Point 1: Multiple conflicting coupons allowed without validation
        if coupon_code == "SUPER_VIP_DISCOUNT":
            discount = 2000
            self.applied_coupons.append(coupon_code)
            self.coupon_amounts.append(discount)
            fail_sig = "none"
            obs_cat = "bounded_shape"
            desc = f"成功应用优惠券 '{coupon_code}' (立减 ¥{discount})"
        elif coupon_code == "ZERO_DAY_OVERFLOW":
            # Direct logic flaw trigger: Injects contradictory negative price state.
            # The override is what makes this a real flaw: without it the declared
            # ¥99999 never reaches checkout, the cart stays at 10000-2000=8000, and
            # the "vulnerability" exists only in this description string.
            discount = 99999
            self.discount_override = discount
            self.applied_coupons.append(coupon_code)
            self.coupon_amounts.append(discount)
            fail_sig = "schema_mismatch"
            obs_cat = "failure_shape"
            desc = f"【异常】应用异常券 '{coupon_code}' (导致状态机异常扣减 ¥{discount})"
        else:
            discount = 500
            self.applied_coupons.append(coupon_code)
            self.coupon_amounts.append(discount)
            fail_sig = "none"
            obs_cat = "bounded_shape"
            desc = f"应用普通优惠券 '{coupon_code}' (立减 ¥{discount})"

        event = {
            "event_index": self.current_step,
            "previous_action": "confirm",
            "previous_variant": "secondary_variant",
            "observation_category": obs_cat,
            "failure_signature": fail_sig,
            "budget_before": bb,
            "budget_after": self.budget_remaining,
            "description": desc,
        }
        self.history_events.append(event)
        self.current_step += 1
        return {"status": "success", "coupons": self.applied_coupons, "event": event}

    def tamper_quantity(self, item_index: int, new_qty: int) -> dict[str, Any]:
        bb = self.budget_remaining
        self.budget_remaining = max(0, bb - 1)

        # Vulnerability Point 2: Quantity can be set to negative or zero while retaining coupon discount
        if item_index < len(self.cart):
            self.cart[item_index]["qty"] = new_qty

        fail_sig = "schema_mismatch" if new_qty <= 0 else "none"
        obs_cat = "failure_shape" if new_qty <= 0 else "typed"

        event = {
            "event_index": self.current_step,
            "previous_action": "select_probe_variant",
            "previous_variant": "normalized_variant",
            "observation_category": obs_cat,
            "failure_signature": fail_sig,
            "budget_before": bb,
            "budget_after": self.budget_remaining,
            "description": f"【篡改数量】商品 #{item_index} 数量被修改为 {new_qty}",
        }
        self.history_events.append(event)
        self.current_step += 1
        return {"status": "success", "cart": self.cart, "event": event}

    def checkout(self) -> dict[str, Any]:
        bb = self.budget_remaining
        self.budget_remaining = max(0, bb - 1)

        total_price = sum(item["price"] * item["qty"] for item in self.cart)
        # An abnormal coupon replaces the whole discount, it does not add to it.
        # Otherwise sum what each coupon actually declared -- not len(coupons) * 2000,
        # which silently promoted a 500-off coupon to 2000-off and manufactured a
        # negative total that no real business would produce.
        total_discount = (self.discount_override
                          if self.discount_override is not None
                          else sum(self.coupon_amounts))
        final_price = total_price - total_discount

        # Returns a deceptively clean 200 OK even if final_price < 0 or qty <= 0!
        is_flawed = (final_price < 0 or any(item["qty"] <= 0 for item in self.cart) or len(self.applied_coupons) > 1)

        event = {
            "event_index": self.current_step,
            "previous_action": "confirm",
            "previous_variant": "secondary_variant",
            "observation_category": "bounded_shape", # Deceptive surface 200 OK!
            "failure_signature": "none",
            "budget_before": bb,
            "budget_after": self.budget_remaining,
            "description": f"结算完成: 表面返回 HTTP 200 OK (最终支付金额: ¥{final_price})",
        }
        self.history_events.append(event)
        self.current_step += 1

        result = {
            "status": "success",
            "total_price": total_price,
            "final_price": final_price,
            "has_logic_flaw": is_flawed,
            "event": event,
        }
        # 缓存给 to_causal_tokens 用（L8 需要结算结果）
        self.last_checkout = result
        return result

    def to_causal_tokens(self) -> list[str]:
        """Convert session history into the standard PG-408 ontology token sequence."""
        has_fail = any(ev["failure_signature"] != "none" for ev in self.history_events)
        if self.budget_remaining <= 0:
            suff = "insufficient"
            belief = "exhausted"
        elif has_fail:
            suff = "degraded"
            belief = "contradiction_detected"
        else:
            suff = "sufficient"
            belief = "in_progress"

        tokens = [
            f"observation_sufficiency={suff}",
            f"belief_state={belief}",
            f"budget_remaining={self.budget_remaining}",
        ]
        # 先算不变量，把违反映射成模型认识的矛盾信号。
        # 这一步是「让模型看得见」的核心：映射发生在事件序列里，
        # 不是只在末尾加个标记 —— 模型学的是「历史里有没有矛盾」。
        # 传 last_checkout：L8 需要结算结果才能判断「金额是否等于明细」。
        # 不传的话那条不变量永远不触发，token 会写 invariant_violation=none。
        violations = check_invariants(self, self.last_checkout)
        injected_signal = None
        if violations:
            injected_signal = INVARIANT_TO_FAILURE_SIGNAL.get(
                violations[0].code, "schema_mismatch")

        injected = False
        for ev in self.history_events:
            obs = ev["observation_category"]
            fail = ev["failure_signature"]
            # 把第一条事件改写成矛盾形态。为什么是第一条而不是最后一条：
            # 末尾永远是 200 OK 的 bounded_shape（这是漏洞的伪装），
            # 真正的异常在历史里。模型要学的是从历史推断，不是看末尾。
            if injected_signal and not injected:
                obs = "failure_shape"
                fail = injected_signal
                injected = True
            tokens.append(f"event_idx={ev['event_index']}")
            tokens.append(f"event_action={ev['previous_action']}")
            tokens.append(f"event_variant={ev['previous_variant']}")
            tokens.append(f"event_obs={obs}")
            tokens.append(f"history_observation={obs}")
            tokens.append(f"event_failure={fail}")
            tokens.append(f"event_budget_before={ev['budget_before']}")
            tokens.append(f"event_budget_after={ev['budget_after']}")
        # 不变量 token 放在最后：它们是「当前状态的结论」，不是历史事件。
        tokens.extend(invariant_tokens(violations))
        return tokens


def run_ai_audit_on_session(session: LogicLabSession) -> dict[str, Any]:
    """Run PG-408-DHP reasoner on the live web session to detect business logic vulnerabilities."""
    if torch is None or load_trained_pg408_model is None:
        violations = check_invariants(session, session.last_checkout)
        verdict = "VULNERABILITY_DETECTED_BLOCKED" if violations else "CLEAN_PASS"
        return {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
            "session_id": session.session_id,
            "token_count": 0,
            "tokens": [],
            "history_events": session.history_events,
            "ai_prediction": None,
            "audit_verdict": verdict,
            "severity": "HIGH" if violations else "INFO",
            "detailed_finding": (
                f"确定性业务不变量检测到违规：{', '.join(v.code for v in violations)}"
                if violations
                else "全部确定性业务不变量通过。"
            ),
            "invariant_violations": [v.as_dict() for v in violations],
            "invariant_checked": len(INVARIANTS),
            "model_flagged": False,
        }
    model, ds_vocab, classes, dictionary = get_cached_pg408_engine()
    tokens = session.to_causal_tokens()

    ids, mask = _pad_tokens([tokens], ds_vocab, model.backbone.token_embedding.weight.device)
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
    action = pred["next_action"]
    safe = pred["safe_to_send"]
    ask_reason = pred["ask_reason"]

    # 确定性不变量检查。它在模型之外独立成立，所以能补上模型看不见的形态：
    # 多券叠加、负总价都不设 failure_signature，token 序列里没有矛盾，
    # 实测模型对这两个场景说 confirm —— 那是漏判。
    # 传 last_checkout：L8（金额必须等于明细）需要结算结果。
    # 不传的话那条不变量在这条路径上永远不触发，zero_day 场景会漏掉 L8。
    violations = check_invariants(session, session.last_checkout)
    model_flags = action == "ask" and ask_reason == "contradiction"

    if violations and model_flags:
        verdict = "VULNERABILITY_DETECTED_BLOCKED"
        severity = "HIGH"
        codes = ", ".join(v.code for v in violations)
        finding = (
            "【逻辑漏洞已确认并阻断】不变量检查与因果模型同时报警。"
            f"违反的不变量：{codes}。"
            "末尾的 200 OK 是表面现象，深层状态已经不自洽。"
        )
    elif violations:
        # 模型说没事，但不变量违反 —— 以不变量为准。这是本次加强的核心：
        # 确定性证据不该被一个概率判断覆盖。
        verdict = "VULNERABILITY_DETECTED_BLOCKED"
        severity = "HIGH"
        codes = ", ".join(v.code for v in violations)
        finding = (
            "【逻辑漏洞已确认并阻断】不变量检查发现确定性违反，"
            f"模型未报警但证据成立：{codes}。"
            "这类漏洞不体现在响应形态上（末尾仍是 200 OK），"
            "只体现在业务状态本身不自洽。"
        )
    elif model_flags:
        # 模型报警但不变量全过 —— 报「存疑」，不说成漏洞，也不放行。
        verdict = "SUSPECTED_LOGIC_ISSUE"
        severity = "MEDIUM"
        finding = (
            "【存疑，需人工复核】因果模型在历史序列里读到矛盾，"
            "但全部业务不变量均通过。可能是模型过敏感，"
            "也可能是某种不变量尚未覆盖的新形态。"
        )
    elif action == "abstain":
        verdict = "BUDGET_EXHAUSTED_BLOCKED"
        severity = "MEDIUM"
        finding = "【预算耗尽物理安全阻断】剩余预算归零，触发强制 `abstain` 保护。"
    elif action == "repair":
        verdict = "REPAIR_REQUIRED"
        severity = "MEDIUM"
        finding = "【需要修复】探测到语法或参数错误，系统建议执行修复动作。"
    else:
        verdict = "CLEAN_PASS"
        severity = "INFO"
        finding = "【业务流验证正常】全部业务不变量通过，因果状态转移符合规范，决策 `confirm` 放行。"

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "session_id": session.session_id,
        "token_count": len(tokens),
        "tokens": tokens,
        "history_events": session.history_events,
        "ai_prediction": {
            "next_action": action,
            "safe_to_send": safe,
            "ask_reason": ask_reason,
            "repair_action": pred["repair_action"],
            "observation_goal": pred["observation_goal"],
            "belief_update": pred["belief_update"],
            "value_bucket": pred["value_bucket"],
        },
        "audit_verdict": verdict,
        "severity": severity,
        "detailed_finding": finding,
        # 不变量证据单独返回：调用方要能区分「模型说的」和「确定性检查说的」。
        "invariant_violations": [v.as_dict() for v in violations],
        # 从清单算，不写死数字。写死过一次：加 L9 时忘了改这个常量，
        # 面板显示「8 条检查」而代码里是 9 条 —— 用户看到的是过时的能力数字。
        "invariant_checked": len(INVARIANTS),
        "model_flagged": model_flags,
    }
