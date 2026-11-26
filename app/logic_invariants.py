"""加强逻辑漏洞检测：加一层确定性不变量检查。

问题（实测证据）
----------------
8 个业务逻辑场景，模型错 3 个：

    multi_coupon     真漏洞=True   模型=confirm  → 漏判
    negative_total   真漏洞=True   模型=confirm  → 漏判
    zero_day         真漏洞=False  模型=ask      → 误判

根因不是模型弱，是**喂给模型的东西不全**：
`to_causal_tokens()` 只把 `failure_signature != 'none'` 的事件标成矛盾。
多券叠加、负总价这两种漏洞根本不设 failure_signature，所以 token 序列里
看不出来，模型只能猜。

修法
----
加一层确定性不变量检查（invariant audit），独立于模型：

  1. 每条不变量是一个纯函数：session 状态 → 违反/通过
  2. 违反的不变量产生结构化证据（哪条、为什么、涉及哪些字段）
  3. 这些证据同时做两件事：
     a. 注入 token 序列（让模型看得见）
     b. 直接参与最终判定（模型说 confirm 但不变量违反 → 仍然阻断）

为什么两层都要
--------------
只注入 token：模型可能还是不看。只做硬判定：模型的价值就没了。
两层叠加才是「加强检测」——确定性部分保证不漏，模型部分负责发现
不变量没覆盖到的新形态。

不变量清单（覆盖真实业务逻辑漏洞的常见形态）
------------------------------------------
  L1 数量必须为正            qty <= 0 → 违反
  L2 单价必须为正            price <= 0 → 违反
  L3 总价不能为负            final_price < 0 → 违反
  L4 优惠券不能叠加          len(coupons) > 1 → 违反
  L5 折扣不能超过商品总价    discount > total_price → 违反
  L6 空购物车不能结算        cart 为空 → 违反
  L7 优惠券必须有对应商品    coupons 非空但 cart 为空 → 违反
  L8 结算金额必须等于明细    final != total - discount → 违反
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Invariant:
    """一条业务不变量。"""

    code: str
    title: str
    #: 这条不变量挡的是哪类真实漏洞
    rationale: str


INVARIANTS: tuple[Invariant, ...] = (
    Invariant("L1_quantity_positive", "商品数量必须为正",
              "数量为 0 或负数会让折扣按负数量计算，产生退款套利"),
    Invariant("L2_unit_price_positive", "商品单价必须为正",
              "负单价直接反转支付方向"),
    Invariant("L3_total_non_negative", "结算金额不能为负",
              "负结算金额意味着平台倒付给用户"),
    Invariant("L4_coupon_no_stacking", "优惠券不能叠加",
              "多券叠加绕过单券额度限制"),
    Invariant("L5_discount_within_total", "折扣不能超过商品总价",
              "折扣超过总价即产生负余额"),
    Invariant("L6_cart_not_empty", "空购物车不能结算",
              "空车结算可能触发无商品退款"),
    Invariant("L7_coupon_requires_item", "有优惠券就必须有商品",
              "券在车空时结算，折扣无对应标的"),
    Invariant("L8_total_matches_detail", "结算金额必须等于明细计算",
              "金额与明细不一致说明中间被改写"),
    Invariant("L9_quantity_within_cap", "单件商品数量不能超过上限",
              "数量被改成荒谬值时金额会爆掉，而金额本身仍是非负数，"
              "前八条不变量都看不见"),
    Invariant("L10_idempotent_concurrency", "并发与一次性操作必须幂等",
              "同一笔余额或一次性优惠券在并发请求下多次成功扣减/核销，构成双花竞态漏洞"),
    Invariant("L11_cross_account_isolation", "跨账号对象访问必须隔离",
              "普通账号 A 访问或修改账号 B 的订单/资产并被放行，构成水平越权（IDOR/BOLA）"),
    Invariant("L12_monotonic_workflow_state", "业务工作流状态必须单调合法跃迁",
              "跳过支付/校验前置步骤直接进入履约或退款终态，构成状态机跳步绕过"),
    Invariant("L13_client_trust_tampering", "服务端不得盲信客户端敏感字段",
              "服务端直接采信请求体中的 price/discount/role/balance 等敏感字段，构成客户端篡改漏洞"),
    Invariant("L14_precision_and_type_bounds", "数量与金额必须满足合法类型与精度边界",
              "小数数量（0.001）、NaN/Inf 或超大整数溢出可绕过常规正负校验导致计费失真"),
    Invariant("L15_replay_nonce_uniqueness", "一次性凭证与支付回调不可重放",
              "相同支付回调、验证码或兑换凭证被重复提交并多次生效，构成重放攻击漏洞"),
)

#: 合法工作流状态跃迁表（缺省覆盖常见电商/支付状态机）
ALLOWED_WORKFLOW_TRANSITIONS: dict[str, set[str]] = {
    "created": {"cart", "pending_payment", "cancelled"},
    "cart": {"pending_payment", "cancelled"},
    "pending_payment": {"paid", "cancelled", "expired"},
    "paid": {"fulfilled", "refund_requested", "refunded"},
    "fulfilled": {"completed", "refund_requested"},
    "refund_requested": {"refunded", "fulfilled"},
    "completed": set(),
    "refunded": set(),
    "cancelled": set(),
    "expired": set(),
}

SENSITIVE_CLIENT_FIELDS: set[str] = {
    "price", "unit_price", "discount", "total", "total_price", "final_price",
    "role", "is_admin", "permissions", "balance", "status", "owner_id", "user_id",
}

MAX_SAFE_MONETARY_VALUE = 10_000_000_000

#: 单件商品的数量上限。超过它几乎必然是脚本篡改，不是人手输入。
#:
#: 这个值是启发式，不是业务事实：真实系统的上限应该来自商品目录或库存表。
#: 这个 lab 没有目录，所以用一个「明显不是人手动填的」阈值。选 999 是因为
#: 它是电商常见的单次购买上限量级。误报的代价是「需要人看一眼」，
#: 漏报的代价是「金额爆掉没人发现」—— 前者更可接受。
QUANTITY_CAP = 999


@dataclass
class Violation:
    """一条不变量违反。"""

    code: str
    title: str
    rationale: str
    detail: str
    observed: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "title": self.title,
            "rationale": self.rationale,
            "detail": self.detail,
            "observed": self.observed,
        }


def _discount_total(session) -> int:
    """折扣总额。

    优先用 session 记的每张券真实额度（`coupon_amounts`）。
    没有那个字段时退回旧模型 `len(coupons) * 2000` —— 那是 lab 早期的
    固定值，会让 NORMAL_COUPON（声明抵 500）实际抵 2000，
    500 元商品算出 -1500，制造出并不存在的漏洞。

    异常券（ZERO_DAY_OVERFLOW）走 `discount_override`，它覆盖整个折扣，
    不是叠加 —— 那个语义在 checkout 里，这里只算普通券之和。
    """
    amounts = getattr(session, "coupon_amounts", None)
    if amounts:
        return sum(int(a) for a in amounts)
    # 退回旧模型，只为了兼容没有 coupon_amounts 的旧 session 对象
    return len(getattr(session, "applied_coupons", []) or []) * 2000


def check_invariants(session, checkout: dict[str, Any] | None = None) -> list[Violation]:
    """检查全部不变量，返回违反列表（空列表 = 全部通过）。

    `checkout` 是 checkout() 的返回值；不传就按当前状态重算一遍，
    这样调用方可以在结算前就发现问题。
    """
    cart = list(getattr(session, "cart", []) or [])
    coupons = list(getattr(session, "applied_coupons", []) or [])

    def _safe_int(val: Any) -> int:
        if isinstance(val, bool):
            return 0
        try:
            f = float(val)
            return int(f) if math.isfinite(f) else 0
        except (TypeError, ValueError):
            return 0

    total_price = sum(_safe_int(item.get("price", 0)) * _safe_int(item.get("qty", 0)) for item in cart)
    discount = _discount_total(session)
    final_price = total_price - discount
    if checkout is not None:
        total_price = _safe_int(checkout.get("total_price", total_price))
        final_price = _safe_int(checkout.get("final_price", final_price))

    violations: list[Violation] = []

    # L1 数量必须为正
    bad_qty = [(i, item.get("qty")) for i, item in enumerate(cart)
               if _safe_int(item.get("qty", 0)) <= 0 and not (isinstance(item.get("qty"), float) and math.isfinite(item.get("qty")) and item.get("qty") > 0)]
    if bad_qty:
        violations.append(Violation(
            "L1_quantity_positive", "商品数量必须为正",
            "数量为 0 或负数会让折扣按负数量计算，产生退款套利",
            "商品 %s 的数量不是正数" % ", ".join("#%d=%s" % (i, q) for i, q in bad_qty),
            {"items": [{"index": i, "qty": q} for i, q in bad_qty]}))

    # L2 单价必须为正
    bad_price = [(i, item.get("price")) for i, item in enumerate(cart)
                 if _safe_int(item.get("price", 0)) <= 0 and not (isinstance(item.get("price"), float) and math.isfinite(item.get("price")) and item.get("price") > 0)]
    if bad_price:
        violations.append(Violation(
            "L2_unit_price_positive", "商品单价必须为正",
            "负单价直接反转支付方向",
            "商品 %s 的单价不是正数" % ", ".join("#%d=%s" % (i, p) for i, p in bad_price),
            {"items": [{"index": i, "price": p} for i, p in bad_price]}))

    # L3 结算金额不能为负
    if final_price < 0:
        violations.append(Violation(
            "L3_total_non_negative", "结算金额不能为负",
            "负结算金额意味着平台倒付给用户",
            "结算金额 ¥%d 为负（商品总价 ¥%d − 折扣 ¥%d）" % (final_price, total_price, discount),
            {"final_price": final_price, "total_price": total_price, "discount": discount}))

    # L4 优惠券不能叠加
    if len(coupons) > 1:
        violations.append(Violation(
            "L4_coupon_no_stacking", "优惠券不能叠加",
            "多券叠加绕过单券额度限制",
            "同时应用了 %d 张券：%s" % (len(coupons), ", ".join(coupons)),
            {"coupons": coupons, "count": len(coupons)}))

    # L5 折扣不能超过商品总价
    if discount > total_price and total_price >= 0:
        violations.append(Violation(
            "L5_discount_within_total", "折扣不能超过商品总价",
            "折扣超过总价即产生负余额",
            "折扣 ¥%d 超过商品总价 ¥%d" % (discount, total_price),
            {"discount": discount, "total_price": total_price}))

    # L6 空购物车不能结算
    if not cart:
        violations.append(Violation(
            "L6_cart_not_empty", "空购物车不能结算",
            "空车结算可能触发无商品退款",
            "购物车为空却执行了结算",
            {"cart_size": 0}))

    # L7 有优惠券就必须有商品
    if coupons and not cart:
        violations.append(Violation(
            "L7_coupon_requires_item", "有优惠券就必须有商品",
            "券在车空时结算，折扣无对应标的",
            "应用了 %d 张券但购物车为空" % len(coupons),
            {"coupons": coupons, "cart_size": 0}))

    # L9 单件商品数量不能超过上限
    #
    # 为什么需要它：数量 9999 时 qty > 0（L1 过）、final >= 0（L3 过）、
    # discount <= total（L5 过）—— 前八条全看不见。但金额从 10000 变成
    # 99990000，这是数量篡改的典型形态。
    over_cap = [(i, item.get("qty")) for i, item in enumerate(cart)
                if _safe_int(item.get("qty", 0)) > QUANTITY_CAP]
    if over_cap:
        violations.append(Violation(
            "L9_quantity_within_cap", "单件商品数量不能超过上限",
            "数量被改成荒谬值时金额会爆掉，而金额本身仍是非负数，"
            "前八条不变量都看不见",
            "商品 %s 的数量超过上限 %d" % (
                ", ".join("#%d=%s" % (i, q) for i, q in over_cap), QUANTITY_CAP),
            {"items": [{"index": i, "qty": q} for i, q in over_cap],
             "cap": QUANTITY_CAP}))

    # L8 结算金额必须等于明细计算
    if checkout is not None:
        expected = total_price - discount
        if final_price != expected:
            violations.append(Violation(
                "L8_total_matches_detail", "结算金额必须等于明细计算",
                "金额与明细不一致说明中间被改写",
                "结算返回 ¥%d，按明细应为 ¥%d" % (final_price, expected),
                {"final_price": final_price, "expected": expected}))

    # L10 并发与一次性操作必须幂等（防双花竞态）
    concurrent_claims = list(getattr(session, "concurrent_claims", []) or [])
    bad_race = [
        rec for rec in concurrent_claims
        if int(rec.get("success_count", 0)) > int(rec.get("limit", 1))
    ]
    if bad_race:
        violations.append(Violation(
            "L10_idempotent_concurrency", "并发与一次性操作必须幂等",
            "同一笔余额或一次性优惠券在并发请求下多次成功扣减/核销，构成双花竞态漏洞",
            "检测到 %d 处并发超额成功：%s" % (
                len(bad_race),
                ", ".join("%s(%s/%s)" % (r.get("resource_key", "?"), r.get("success_count"), r.get("limit", 1)) for r in bad_race),
            ),
            {"claims": bad_race}))

    # L11 跨账号对象访问必须隔离（防 IDOR / BOLA）
    access_records = list(getattr(session, "access_records", []) or [])
    bad_idor = [
        rec for rec in access_records
        if rec.get("actor_id") and rec.get("resource_owner_id")
        and str(rec.get("actor_id")) != str(rec.get("resource_owner_id"))
        and not bool(rec.get("actor_is_admin", False))
        and bool(rec.get("allowed", False))
    ]
    if bad_idor:
        violations.append(Violation(
            "L11_cross_account_isolation", "跨账号对象访问必须隔离",
            "普通账号 A 访问或修改账号 B 的订单/资产并被放行，构成水平越权（IDOR/BOLA）",
            "检测到 %d 次跨账号越权放行：%s" % (
                len(bad_idor),
                ", ".join("%s->%s(%s)" % (r.get("actor_id"), r.get("resource_owner_id"), r.get("resource_id", "?")) for r in bad_idor),
            ),
            {"records": bad_idor}))

    # L12 业务工作流状态必须单调合法跃迁（防跳步绕过）
    transitions = list(getattr(session, "workflow_transitions", []) or [])
    bad_wf = []
    for tr in transitions:
        frm = str(tr.get("from_state", "")).strip().lower()
        to = str(tr.get("to_state", "")).strip().lower()
        allowed_next = ALLOWED_WORKFLOW_TRANSITIONS.get(frm)
        if allowed_next is not None and to not in allowed_next:
            bad_wf.append({"from_state": frm, "to_state": to, "allowed": sorted(allowed_next)})
    if bad_wf:
        violations.append(Violation(
            "L12_monotonic_workflow_state", "业务工作流状态必须单调合法跃迁",
            "跳过支付/校验前置步骤直接进入履约或退款终态，构成状态机跳步绕过",
            "非法状态跃迁：%s" % ", ".join("%s->%s" % (x["from_state"], x["to_state"]) for x in bad_wf),
            {"transitions": bad_wf}))

    # L13 服务端不得盲信客户端敏感字段（防价格/角色篡改）
    overrides = list(getattr(session, "client_supplied_overrides", []) or [])
    bad_trust = [
        rec for rec in overrides
        if str(rec.get("field", "")).strip().lower() in SENSITIVE_CLIENT_FIELDS
        and bool(rec.get("accepted", False))
        and rec.get("client_value") != rec.get("server_value")
    ]
    if bad_trust:
        violations.append(Violation(
            "L13_client_trust_tampering", "服务端不得盲信客户端敏感字段",
            "服务端直接采信请求体中的 price/discount/role/balance 等敏感字段，构成客户端篡改漏洞",
            "服务端采信了被篡改的客户端字段：%s" % ", ".join(
                "%s=%r(应为%r)" % (r.get("field"), r.get("client_value"), r.get("server_value"))
                for r in bad_trust
            ),
            {"overrides": bad_trust}))

    # L14 数量与金额必须满足合法类型与精度边界（防小数/NaN/超大溢出）
    bad_precision = []
    for i, item in enumerate(cart):
        raw_qty = item.get("qty")
        raw_price = item.get("price")
        if isinstance(raw_qty, bool) or isinstance(raw_price, bool):
            bad_precision.append({"index": i, "reason": "boolean_as_number", "qty": raw_qty, "price": raw_price})
            continue
        if isinstance(raw_qty, float) and (not math.isfinite(raw_qty) or not raw_qty.is_integer()):
            bad_precision.append({"index": i, "reason": "non_integer_qty", "qty": raw_qty})
        if isinstance(raw_price, float) and (not math.isfinite(raw_price) or round(raw_price, 2) != raw_price):
            bad_precision.append({"index": i, "reason": "invalid_price_precision", "price": raw_price})
        if isinstance(raw_price, (int, float)) and math.isfinite(raw_price) and abs(raw_price) > MAX_SAFE_MONETARY_VALUE:
            bad_precision.append({"index": i, "reason": "monetary_overflow", "price": raw_price})
    if bad_precision:
        violations.append(Violation(
            "L14_precision_and_type_bounds", "数量与金额必须满足合法类型与精度边界",
            "小数数量（0.001）、NaN/Inf 或超大整数溢出可绕过常规正负校验导致计费失真",
            "检测到 %d 处数值类型/精度越界" % len(bad_precision),
            {"items": bad_precision}))

    # L15 一次性凭证与支付回调不可重放
    replay_events = list(getattr(session, "replay_events", []) or [])
    bad_replay = [
        rec for rec in replay_events
        if int(rec.get("accepted_count", 0)) > 1
    ]
    if bad_replay:
        violations.append(Violation(
            "L15_replay_nonce_uniqueness", "一次性凭证与支付回调不可重放",
            "相同支付回调、验证码或兑换凭证被重复提交并多次生效，构成重放攻击漏洞",
            "检测到 %d 个一次性凭证被重复接受：%s" % (
                len(bad_replay),
                ", ".join("%s(%dx)" % (r.get("token_id", "?"), int(r.get("accepted_count", 0))) for r in bad_replay),
            ),
            {"replays": bad_replay}))

    return violations


def invariant_tokens(violations: list[Violation]) -> list[str]:
    """把违反转成 token，注入模型的因果序列。

    这是「让模型看得见」的那一半：不注入，模型只能从 failure_signature
    猜，而多券叠加/负总价根本不设那个字段。
    """
    if not violations:
        return ["invariant_violation=none", "invariant_count=0"]
    tokens = ["invariant_violation=present", "invariant_count=%d" % len(violations)]
    for v in violations:
        tokens.append("invariant_code=%s" % v.code)
    return tokens
