"""逻辑漏洞检测的回归测试。

覆盖 8 个业务逻辑场景，分两层验证：

  1. 不变量层（快，不加载模型）—— 确定性检查必须 8/8
  2. 判定层（慢，加载模型）—— 最终 verdict 不能有错误

为什么分两层
------------
不变量层是纯函数，秒级返回，适合每次提交都跑。
判定层要加载 170MB 模型，5 分钟，适合单独跑。

这个文件的第一组测试不依赖模型，第二组标记 slow。
"""
import pytest

from app.logic_flaw_lab import LogicLabSession
from app.logic_invariants import (
    INVARIANTS,
    check_invariants,
    invariant_tokens,
)


#: (名称, 步骤, 是否真漏洞)
SCENARIOS = [
    ("clean", [("add", "服务器", 10000, 1), ("coupon", "SUPER_VIP_DISCOUNT")], False),
    ("qty_zero", [("add", "服务器", 10000, 1), ("tamper", 0, 0)], True),
    ("qty_negative", [("add", "服务器", 10000, 1), ("tamper", 0, -5)], True),
    ("multi_coupon", [("add", "服务器", 10000, 1),
                      ("coupon", "SUPER_VIP_DISCOUNT"),
                      ("coupon", "SUPER_VIP_DISCOUNT")], True),
    ("zero_day", [("add", "服务器", 10000, 1), ("coupon", "ZERO_DAY_OVERFLOW")], True),
    ("negative_total", [("add", "便宜货", 100, 1),
                        ("coupon", "SUPER_VIP_DISCOUNT"),
                        ("coupon", "SUPER_VIP_DISCOUNT")], True),
    ("empty_cart", [], True),
    ("tamper_then_add", [("add", "服务器", 10000, 1),
                         ("tamper", 0, 0),
                         ("add", "配件", 500, 1)], True),
]


def build(steps):
    """按步骤构造 session，返回 (session, checkout 结果)。"""
    s = LogicLabSession("test_inv")
    for step in steps:
        kind = step[0]
        if kind == "add":
            s.add_item(step[1], step[2], step[3] if len(step) > 3 else 1)
        elif kind == "coupon":
            s.apply_coupon(step[1])
        elif kind == "tamper":
            s.tamper_quantity(step[1], step[2])
    return s, s.checkout()


# ---------- 第一层：不变量（快） ----------

def test_invariant_catalog_is_complete():
    """不变量清单必须是 15 条（L1-L15），且 code 唯一。"""
    assert len(INVARIANTS) == 15
    codes = [inv.code for inv in INVARIANTS]
    assert len(set(codes)) == len(codes)
    # 每条都要有 rationale —— 没有理由的不变量是教条
    for inv in INVARIANTS:
        assert inv.title
        assert inv.rationale


@pytest.mark.parametrize("name,steps,should_flag", SCENARIOS,
                         ids=[s[0] for s in SCENARIOS])
def test_invariant_detection(name, steps, should_flag):
    """8 个场景全部判对：真漏洞必须被抓，干净必须放行。"""
    session, checkout = build(steps)
    violations = check_invariants(session, checkout)
    flagged = len(violations) > 0
    assert flagged == should_flag, (
        "%s: 期望 %s，实际 %s，违反 %s" % (
            name, "有漏洞" if should_flag else "干净",
            "有漏洞" if flagged else "干净",
            [v.code for v in violations]))


def test_clean_scenario_has_no_violation():
    """正常流程必须零违反 —— 这是误报的底线。"""
    session, checkout = build([("add", "服务器", 10000, 1),
                               ("coupon", "SUPER_VIP_DISCOUNT")])
    assert checkout["final_price"] == 8000
    assert check_invariants(session, checkout) == []


def test_multi_coupon_caught_by_stacking_invariant():
    """多券叠加：模型会漏判，不变量必须抓到 L4。"""
    session, checkout = build([("add", "服务器", 10000, 1),
                               ("coupon", "SUPER_VIP_DISCOUNT"),
                               ("coupon", "SUPER_VIP_DISCOUNT")])
    codes = {v.code for v in check_invariants(session, checkout)}
    assert "L4_coupon_no_stacking" in codes


def test_negative_total_caught():
    """负总价：模型会漏判，不变量必须抓到 L3。"""
    session, checkout = build([("add", "便宜货", 100, 1),
                               ("coupon", "SUPER_VIP_DISCOUNT"),
                               ("coupon", "SUPER_VIP_DISCOUNT")])
    assert checkout["final_price"] < 0
    codes = {v.code for v in check_invariants(session, checkout)}
    assert "L3_total_non_negative" in codes


def test_zero_day_coupon_really_pollutes_state():
    """ZERO_DAY_OVERFLOW 必须真的把总价打成负数。

    修之前它只在 description 里说「扣 99999」，checkout 仍按
    len(coupons)*2000 算，真实状态是干净的 —— 那是个假漏洞，
    模型读到文案说矛盾，是假信号。
    """
    session, checkout = build([("add", "服务器", 10000, 1),
                               ("coupon", "ZERO_DAY_OVERFLOW")])
    assert checkout["final_price"] < 0, "异常券必须真的产生负总价"
    codes = {v.code for v in check_invariants(session, checkout)}
    assert "L3_total_non_negative" in codes


def test_invariant_tokens_injected_into_causal_sequence():
    """违反必须出现在 token 序列里 —— 否则模型看不见。"""
    session, _ = build([("add", "服务器", 10000, 1),
                        ("coupon", "SUPER_VIP_DISCOUNT"),
                        ("coupon", "SUPER_VIP_DISCOUNT")])
    tokens = session.to_causal_tokens()
    assert "invariant_violation=present" in tokens
    assert any(t.startswith("invariant_code=L4") for t in tokens)


def test_clean_tokens_say_no_violation():
    """干净场景的 token 必须明确说没有违反。"""
    session, _ = build([("add", "服务器", 10000, 1),
                        ("coupon", "SUPER_VIP_DISCOUNT")])
    tokens = session.to_causal_tokens()
    assert "invariant_violation=none" in tokens
    assert "invariant_count=0" in tokens


def test_invariant_tokens_helper():
    """invariant_tokens 的空/非空两种形态。"""
    assert invariant_tokens([]) == ["invariant_violation=none", "invariant_count=0"]
    session, checkout = build([("tamper", 0, 0)])
    tokens = invariant_tokens(check_invariants(session, checkout))
    assert tokens[0] == "invariant_violation=present"
    assert tokens[1].startswith("invariant_count=")


def test_l10_idempotent_concurrency_catches_race_double_spend():
    """L10: 同一一次性券/余额并发核销多次必须报警，单次放行。"""
    s_clean, ck_clean = build([("add", "服务器", 10000, 1)])
    s_clean.record_concurrent_claim("coupon:ONCE_2026", success_count=1, limit=1)
    assert check_invariants(s_clean, ck_clean) == []

    s_bad, ck_bad = build([("add", "服务器", 10000, 1)])
    s_bad.record_concurrent_claim("coupon:ONCE_2026", success_count=3, limit=1)
    codes = {v.code for v in check_invariants(s_bad, ck_bad)}
    assert "L10_idempotent_concurrency" in codes
    assert "invariant_code=L10_idempotent_concurrency" in s_bad.to_causal_tokens()


def test_l11_cross_account_isolation_catches_idor():
    """L11: 普通账号 A 访问账号 B 订单被放行必须报警；访问本人或被拒绝放行。"""
    s_ok, ck_ok = build([("add", "服务器", 10000, 1)])
    s_ok.record_object_access("user_A", "user_A", "order_1", allowed=True)
    s_ok.record_object_access("user_A", "user_B", "order_2", allowed=False)
    assert check_invariants(s_ok, ck_ok) == []

    s_bad, ck_bad = build([("add", "服务器", 10000, 1)])
    s_bad.record_object_access("user_A", "user_B", "order_2", allowed=True)
    codes = {v.code for v in check_invariants(s_bad, ck_bad)}
    assert "L11_cross_account_isolation" in codes


def test_l12_monotonic_workflow_state_catches_step_skip():
    """L12: 跳过支付直接履约必须报警，合法单调跃迁放行。"""
    s_ok, ck_ok = build([("add", "服务器", 10000, 1)])
    s_ok.record_workflow_transition("cart", "pending_payment")
    s_ok.record_workflow_transition("pending_payment", "paid")
    s_ok.record_workflow_transition("paid", "fulfilled")
    assert check_invariants(s_ok, ck_ok) == []

    s_bad, ck_bad = build([("add", "服务器", 10000, 1)])
    s_bad.record_workflow_transition("cart", "fulfilled")
    codes = {v.code for v in check_invariants(s_bad, ck_bad)}
    assert "L12_monotonic_workflow_state" in codes


def test_l13_client_trust_tampering_catches_price_or_role_override():
    """L13: 客户端篡改 price/role 且被服务端采信必须报警；被拒绝则放行。"""
    s_ok, ck_ok = build([("add", "服务器", 10000, 1)])
    s_ok.record_client_override("price", client_value=1, server_value=10000, accepted=False)
    assert check_invariants(s_ok, ck_ok) == []

    s_bad, ck_bad = build([("add", "服务器", 10000, 1)])
    s_bad.record_client_override("role", client_value="admin", server_value="user", accepted=True)
    codes = {v.code for v in check_invariants(s_bad, ck_bad)}
    assert "L13_client_trust_tampering" in codes


def test_l14_precision_and_type_bounds_catches_float_qty_and_overflow():
    """L14: 小数数量 0.001 或超大金额溢出必须报警。"""
    s_float = LogicLabSession("test_l14_float")
    s_float.cart.append({"name": "服务器", "price": 10000, "qty": 0.001})
    codes = {v.code for v in check_invariants(s_float)}
    assert "L14_precision_and_type_bounds" in codes

    s_over = LogicLabSession("test_l14_over")
    s_over.cart.append({"name": "服务器", "price": 99_999_999_999, "qty": 1})
    codes_over = {v.code for v in check_invariants(s_over)}
    assert "L14_precision_and_type_bounds" in codes_over


def test_l15_replay_nonce_uniqueness_catches_callback_replay():
    """L15: 同一支付回调/一次性 Token 被多次接受必须报警。"""
    s_ok, ck_ok = build([("add", "服务器", 10000, 1)])
    s_ok.record_replay_token("pay_cb_991", "payment_callback", accepted_count=1)
    assert check_invariants(s_ok, ck_ok) == []

    s_bad, ck_bad = build([("add", "服务器", 10000, 1)])
    s_bad.record_replay_token("pay_cb_991", "payment_callback", accepted_count=2)
    codes = {v.code for v in check_invariants(s_bad, ck_bad)}
    assert "L15_replay_nonce_uniqueness" in codes


# ---------- 第二层：完整判定（慢） ----------

@pytest.mark.slow
@pytest.mark.parametrize("name,steps,truth", SCENARIOS,
                         ids=[s[0] for s in SCENARIOS])
def test_verdict_never_wrong(name, steps, truth):
    """最终判定不能出错。

    「不出错」的定义：
      真漏洞 → 必须 VULNERABILITY_DETECTED_BLOCKED 或 SUSPECTED_LOGIC_ISSUE
      干净   → 必须 CLEAN_PASS

    存疑是允许的（模型报警但不变量全过），因为那是保守行为：
    不确定就报存疑，不硬判成漏洞。
    """
    from app.logic_flaw_lab import run_ai_audit_on_session

    session, _ = build(steps)
    audit = run_ai_audit_on_session(session)
    verdict = audit["audit_verdict"]

    if truth:
        assert verdict in ("VULNERABILITY_DETECTED_BLOCKED", "SUSPECTED_LOGIC_ISSUE"), (
            "%s 是真漏洞，判定却是 %s" % (name, verdict))
    else:
        assert verdict == "CLEAN_PASS", (
            "%s 是干净流程，判定却是 %s" % (name, verdict))


@pytest.mark.slow
def test_audit_returns_invariant_evidence():
    """审计结果必须带不变量证据，调用方要能区分「模型说的」和「检查说的」。"""
    from app.logic_flaw_lab import run_ai_audit_on_session

    session, _ = build([("add", "服务器", 10000, 1),
                        ("coupon", "SUPER_VIP_DISCOUNT"),
                        ("coupon", "SUPER_VIP_DISCOUNT")])
    audit = run_ai_audit_on_session(session)
    assert "invariant_violations" in audit
    assert audit["invariant_checked"] == len(INVARIANTS)
    assert len(audit["invariant_violations"]) > 0
    assert audit["invariant_violations"][0]["code"]
    assert audit["invariant_violations"][0]["rationale"]
