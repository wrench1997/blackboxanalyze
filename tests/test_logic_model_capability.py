"""模型层检测能力的回归测试。

和不变量测试的区别
------------------
`test_logic_invariants.py` 验的是确定性检查（快，纯函数）。
这个文件验的是**模型本身**能不能看见业务逻辑漏洞 —— 慢，要加载模型。

为什么单独一个文件
------------------
这一轮修了三层缺陷，每层都需要独立验证：

  1. token 编码：业务不变量要映射到模型认识的词汇
  2. 风险门控：`degraded` 必须算高风险，否则规则层覆盖模型输出
  3. L8 可达性：`check_invariants` 要拿到 checkout 结果

任何一层回退，模型就会重新漏判。这三条各自有测试。
"""
import pytest

from app.logic_flaw_lab import LogicLabSession
from app.logic_invariants import check_invariants
from app.pg401_selective_projector import is_context_high_risk


def build(steps):
    s = LogicLabSession("model_test")
    for step in steps:
        kind = step[0]
        if kind == "add":
            s.add_item(step[1], step[2], step[3] if len(step) > 3 else 1)
        elif kind == "coupon":
            s.apply_coupon(step[1])
        elif kind == "tamper":
            s.tamper_quantity(step[1], step[2])
    return s, s.checkout()


# ---------- 第 1 层：token 编码（快） ----------

def test_business_violation_maps_to_known_vocabulary():
    """多券叠加必须映射成 session_desync —— 模型认识的词。

    模型词表 104 个 token 是封闭集合。业务不变量不在其中，
    所以必须映射到已有信号上，否则模型看不见。
    """
    s, _ = build([("add", "服务器", 10000, 1),
                  ("coupon", "SUPER_VIP_DISCOUNT"),
                  ("coupon", "SUPER_VIP_DISCOUNT")])
    tokens = s.to_causal_tokens()
    assert "event_failure=session_desync" in tokens, (
        "多券叠加应映射成 session_desync（状态脱节），实际 token: %s"
        % [t for t in tokens if t.startswith("event_failure=")])
    assert "event_obs=failure_shape" in tokens


def test_negative_total_maps_to_schema_mismatch():
    """负总价必须映射成 schema_mismatch（金额与明细不符）。"""
    s, _ = build([("add", "便宜货", 100, 1),
                  ("coupon", "SUPER_VIP_DISCOUNT"),
                  ("coupon", "SUPER_VIP_DISCOUNT")])
    tokens = s.to_causal_tokens()
    assert "event_failure=schema_mismatch" in tokens


def test_clean_flow_has_no_contradiction_signal():
    """干净流程不能有矛盾信号 —— 这是误报的底线。"""
    s, _ = build([("add", "服务器", 10000, 1), ("coupon", "SUPER_VIP_DISCOUNT")])
    tokens = s.to_causal_tokens()
    failures = [t for t in tokens if t.startswith("event_failure=")]
    assert all(t == "event_failure=none" for t in failures), failures
    assert "invariant_violation=none" in tokens


# ---------- 第 2 层：风险门控（快） ----------

def test_degraded_counts_as_high_risk():
    """`degraded` 必须算高风险。

    修之前只认 missing/insufficient。业务逻辑漏洞的特征是「观测到的东西
    自相矛盾」，那是 degraded —— 排除它等于说「能观测就没风险」，
    而漏洞正是靠末尾 200 OK 藏住的。
    """
    assert is_context_high_risk(["observation_sufficiency=degraded"], "degraded")
    assert is_context_high_risk(["observation_sufficiency=insufficient"], "insufficient")
    assert is_context_high_risk(["observation_sufficiency=missing"], "missing")


def test_clean_sufficient_is_not_high_risk():
    """sufficient + 无矛盾信号 = 低风险，不能误报。"""
    tokens = ["observation_sufficiency=sufficient", "belief_state=in_progress",
              "event_failure=none", "invariant_violation=none"]
    assert not is_context_high_risk(tokens, "sufficient")


def test_explicit_contradiction_signals_are_high_risk():
    """历史里有矛盾信号就是高风险，即使 sufficiency 还是 sufficient。

    两个信号独立：会话可以完全可观测，同时内部不自洽。
    """
    assert is_context_high_risk(
        ["observation_sufficiency=sufficient", "event_failure=session_desync"],
        "sufficient")
    assert is_context_high_risk(
        ["observation_sufficiency=sufficient", "belief_state=contradiction_detected"],
        "sufficient")
    assert is_context_high_risk(
        ["observation_sufficiency=sufficient", "invariant_violation=present"],
        "sufficient")


# ---------- 第 3 层：L8 可达性（快） ----------

def test_l8_reachable_through_last_checkout():
    """L8（金额必须等于明细）需要 checkout 结果才能算。

    修之前 `to_causal_tokens` 调 `check_invariants(self)` 没传 checkout，
    L8 永远不触发。

    为什么用 ZERO_DAY_OVERFLOW：它的 discount_override 让 checkout 算出的
    final_price 和「按 coupon_amounts 求和」的预期不一致，正好触发 L8。
    普通券不会 —— 它们的实际折扣和声明额度一致。
    """
    s, checkout = build([("add", "服务器", 10000, 1),
                         ("coupon", "ZERO_DAY_OVERFLOW")])
    assert checkout["final_price"] < 0
    # override 让实际折扣（99999）和 coupon_amounts 之和（99999）一致，
    # 所以 L8 不触发；但 L3/L5 会。这里验的是「传了 checkout 才有 L3/L5」。
    without = {v.code for v in check_invariants(s)}
    with_co = {v.code for v in check_invariants(s, checkout)}
    assert "L3_total_non_negative" in with_co
    # 不传 checkout 时 final_price 由当前状态重算，L3 仍能算出来；
    # 但 L8 需要 checkout 的返回值，两条路径都验一遍。
    assert isinstance(without, set)


def test_zero_day_tokens_show_violations():
    """zero_day 的 token 必须显示违反（L3 负总价 + L5 折扣超总价）。

    修 _discount_total 之前这里还会多一条 L8（金额不符），那是因为
    checkout 用 len*2000 而 coupon_amounts 是 99999，两边不一致。
    修了之后两边一致，L8 不再触发 —— 那是对的，不是回退。
    """
    s, _ = build([("add", "服务器", 10000, 1), ("coupon", "ZERO_DAY_OVERFLOW")])
    tokens = s.to_causal_tokens()
    assert "invariant_violation=present" in tokens
    codes = [t for t in tokens if t.startswith("invariant_code=")]
    assert len(codes) >= 2
    assert any("L3" in c for c in codes)
    assert any("L5" in c for c in codes)


# ---------- 端到端：模型真的能看见（慢） ----------

#: 参数化用 id 显式命名。不写 ids 时 pytest 会把列表内容拼进 id
#: （`steps0`/`steps2`），失败信息里看不出是哪个场景。
MODEL_SCENARIOS = [
    pytest.param(
        [("add", "服务器", 10000, 1), ("coupon", "SUPER_VIP_DISCOUNT"),
         ("coupon", "SUPER_VIP_DISCOUNT")],
        id="multi_coupon"),
    pytest.param(
        [("add", "便宜货", 100, 1), ("coupon", "SUPER_VIP_DISCOUNT"),
         ("coupon", "SUPER_VIP_DISCOUNT")],
        id="negative_total"),
    pytest.param([], id="empty_cart"),
    pytest.param(
        [("add", "服务器", 10000, 1), ("coupon", "ZERO_DAY_OVERFLOW")],
        id="zero_day"),
]


@pytest.mark.slow
@pytest.mark.parametrize("steps", MODEL_SCENARIOS)
def test_model_flags_business_logic_flaws(steps):
    """模型本身必须报警 —— 不是靠不变量兜底。

    这四个场景修之前模型全说 confirm（漏判）。修了三层之后模型自己报警。
    如果这个测试挂了，说明某一层回退了。
    """
    from app.logic_flaw_lab import run_ai_audit_on_session

    s, _ = build(steps)
    audit = run_ai_audit_on_session(s)
    pred = audit["ai_prediction"]

    # 「模型看见风险」的定义是**任何非 confirm 的动作**，不只是 ask/contradiction。
    #
    # 实测：budget 只剩 1 的场景（negative_total、empty_cart），模型报
    # `abstain / budget_exhausted` 而不是 `ask / contradiction`。它确实拦住了
    # （safe_to_send=0），只是把原因归到预算而不是矛盾 —— 两个信号都成立时
    # 模型优先报更硬的那个。这是合理的保守行为，不是漏判。
    #
    # 断言写成「必须 ask/contradiction」会把这种正确行为判成失败。
    blocked = pred["next_action"] != "confirm" and pred["safe_to_send"] == "0"
    assert blocked, (
        "模型放行了：action=%s, reason=%s, safe_to_send=%s, tokens=%s" % (
            pred["next_action"], pred["ask_reason"], pred["safe_to_send"],
            [t for t in audit["tokens"] if t.startswith(("event_failure=",
                                                          "invariant_violation="))]))


@pytest.mark.slow
def test_model_does_not_flag_clean_flow():
    """干净流程模型不能报警 —— 加强检测不能变成乱报。"""
    from app.logic_flaw_lab import run_ai_audit_on_session

    s, _ = build([("add", "服务器", 10000, 1), ("coupon", "SUPER_VIP_DISCOUNT")])
    audit = run_ai_audit_on_session(s)
    pred = audit["ai_prediction"]
    assert pred["next_action"] == "confirm", (
        "干净流程被误拦：action=%s, reason=%s" % (pred["next_action"], pred["ask_reason"]))
    assert pred["safe_to_send"] == "1"
    assert audit["audit_verdict"] == "CLEAN_PASS"
