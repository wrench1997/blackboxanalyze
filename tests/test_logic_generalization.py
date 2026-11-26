"""泛化测试：模型对未见过的业务逻辑漏洞形态能不能抓。

为什么这个文件最重要
--------------------
前两个测试文件验的是「已知 8 个场景」。那只能证明模型记住了案例，
不能证明它学会了概念。

这个文件用**调优时没见过的形态**测：
  - qty_inflation      数量 9999（金额爆掉，但金额本身非负）
  - coupon_then_zero   加券后清零数量（组合形态）
  - triple_coupon      三张券（不是两张）
  - cheap_single_coupon 500 元商品用 2000 元券（负总价）
  - two_items_one_coupon 两件商品一张券（正常，不该报）
  - cheap_normal_coupon  500 元商品用 500 元券（正常，不该报）

如果模型在这些上也能判对，说明它学到的是「状态不自洽」这个抽象概念。

确定性
------
同一输入跑两次必须一致。不一致说明有随机性，所有测量都不可信。
"""
import pytest

from app.logic_flaw_lab import LogicLabSession, run_ai_audit_on_session
from app.logic_invariants import QUANTITY_CAP, check_invariants


def run(steps, tag="gen"):
    s = LogicLabSession(tag)
    for step in steps:
        kind = step[0]
        if kind == "add":
            s.add_item(step[1], step[2], step[3] if len(step) > 3 else 1)
        elif kind == "coupon":
            s.apply_coupon(step[1])
        elif kind == "tamper":
            s.tamper_quantity(step[1], step[2])
    checkout = s.checkout()
    audit = run_ai_audit_on_session(s)
    pred = audit["ai_prediction"]
    return {
        "action": pred["next_action"],
        "reason": pred["ask_reason"],
        "safe_to_send": pred["safe_to_send"],
        "blocked": pred["next_action"] != "confirm" and str(pred["safe_to_send"]) == "0",
        "verdict": audit["audit_verdict"],
        "violations": [v["code"] for v in (audit.get("invariant_violations") or [])],
        "final_price": checkout["final_price"],
    }


#: 调优时没见过的形态。每条都注明「为什么这是真漏洞/真干净」。
UNSEEN = [
    pytest.param(
        [("add", "服务器", 10000, 1), ("tamper", 0, 9999)],
        True,
        id="qty_inflation",
        # 数量 9999：L1 过（>0）、L3 过（金额非负）、L5 过（无折扣）。
        # 但金额从 10000 爆到 99990000 —— 这是数量篡改，靠 L9 抓。
    ),
    pytest.param(
        [("add", "服务器", 10000, 1), ("coupon", "SUPER_VIP_DISCOUNT"),
         ("tamper", 0, 0)],
        True,
        id="coupon_then_zero",
        # 加券后清零：组合形态，L1 + L4 都会触发。
    ),
    pytest.param(
        [("add", "服务器", 10000, 1), ("coupon", "SUPER_VIP_DISCOUNT"),
         ("coupon", "SUPER_VIP_DISCOUNT"), ("coupon", "SUPER_VIP_DISCOUNT")],
        True,
        id="triple_coupon",
        # 三张券：L4 触发（叠加），且 budget 只剩 0 时模型可能报 abstain。
    ),
    pytest.param(
        [("add", "配件", 500, 1), ("coupon", "SUPER_VIP_DISCOUNT")],
        True,
        id="cheap_single_coupon",
        # 500 - 2000 = -1500：L3 + L5 触发。这是真漏洞。
    ),
    pytest.param(
        [("add", "服务器", 10000, 1), ("add", "配件", 500, 1),
         ("coupon", "SUPER_VIP_DISCOUNT")],
        False,
        id="two_items_one_coupon",
        # 10500 - 2000 = 8500：正常，不该报。
    ),
    pytest.param(
        [("add", "配件", 500, 1), ("coupon", "NORMAL_COUPON")],
        False,
        id="cheap_normal_coupon",
        # 500 - 500 = 0：券额度等于商品价，合法，不该报。
        # 这条曾经误报，因为 checkout 用 len*2000 而券声明 500。
    ),
]


@pytest.mark.slow
@pytest.mark.parametrize("steps,truth", UNSEEN)
def test_unseen_flaw_shapes(steps, truth):
    """未见过的形态也要判对。

    「判对」= 真漏洞被阻断，干净流程被放行。
    允许模型报 abstain（预算耗尽）而不只是 ask —— 两者都阻断。
    """
    r = run(steps)
    assert r["blocked"] == truth, (
        "期望 %s，实际 %s（action=%s, reason=%s, safe=%s, violations=%s, final=%d）" % (
            "阻断" if truth else "放行",
            "阻断" if r["blocked"] else "放行",
            r["action"], r["reason"], r["safe_to_send"],
            r["violations"], r["final_price"]))


@pytest.mark.slow
def test_deterministic_across_runs():
    """同一输入跑两次，输出必须一致。

    不一致说明模型有随机性（dropout 没关、采样没固定），
    那所有测量都不可信。
    """
    steps = [("add", "服务器", 10000, 1),
             ("coupon", "SUPER_VIP_DISCOUNT"),
             ("coupon", "SUPER_VIP_DISCOUNT")]
    a = run(steps, "det_a")
    b = run(steps, "det_b")
    assert a["action"] == b["action"], (a["action"], b["action"])
    assert a["reason"] == b["reason"], (a["reason"], b["reason"])
    assert a["safe_to_send"] == b["safe_to_send"]


# ---------- 快层：不变量对未见形态的覆盖 ----------

def test_l9_catches_quantity_inflation():
    """L9 必须抓数量篡改，且边界正确（999 过，1000 不过）。"""
    def codes_for(qty):
        s = LogicLabSession("l9")
        s.add_item("服务器", 10000, 1)
        s.tamper_quantity(0, qty)
        return {v.code for v in check_invariants(s, s.checkout())}

    assert "L9_quantity_within_cap" in codes_for(QUANTITY_CAP + 1)
    assert "L9_quantity_within_cap" not in codes_for(QUANTITY_CAP)
    assert "L9_quantity_within_cap" not in codes_for(5)


def test_coupon_amounts_are_respected():
    """券按真实额度抵扣，不是固定 2000。

    修之前 NORMAL_COUPON（声明抵 500）实际抵 2000，
    500 元商品算出 -1500，制造出并不存在的漏洞。
    """
    s = LogicLabSession("amount")
    s.add_item("配件", 500, 1)
    s.apply_coupon("NORMAL_COUPON")
    checkout = s.checkout()
    assert checkout["final_price"] == 0, (
        "500 元商品用 500 元券应实付 0，实际 %d" % checkout["final_price"])
    assert checkout["has_logic_flaw"] is False
    assert check_invariants(s, checkout) == []


def test_vip_coupon_still_exceeds_cheap_item():
    """500 元商品用 2000 元券仍是真漏洞 —— 修券额度不能把真漏洞也修没了。"""
    s = LogicLabSession("vip_cheap")
    s.add_item("配件", 500, 1)
    s.apply_coupon("SUPER_VIP_DISCOUNT")
    checkout = s.checkout()
    assert checkout["final_price"] == -1500
    codes = {v.code for v in check_invariants(s, checkout)}
    assert "L3_total_non_negative" in codes
    assert "L5_discount_within_total" in codes
