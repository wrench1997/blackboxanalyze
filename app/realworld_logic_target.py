"""PG-412: Real-World Business Logic Benchmark Test Targets.

Implements benchmark fixtures representing standard business logic vulnerability patterns
from PortSwigger Web Security Academy, OWASP Juice Shop, and OWASP crAPI educational examples.
Used for evaluating AI static code analysis and dynamic trace reasoning systems.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class LogicTargetFixture:
    target_id: str
    authority: str
    challenge_name: str
    vulnerable_source_code: str
    patched_source_code: str
    vulnerable_stmt_index: int
    test_workflow: List[Dict[str, Any]]
    expected_flaw_type: str
    remediation_guidance: str


REALWORLD_TARGET_FIXTURES: List[LogicTargetFixture] = [
    LogicTargetFixture(
        target_id="PS-01",
        authority="PortSwigger",
        challenge_name="Excessive Trust in Client-Side Controls",
        vulnerable_source_code="""
def checkout_order(cart_items, client_price_override):
    # Vulnerability: Accepts client-provided price override without database validation
    unit_price = client_price_override
    total_amount = sum(unit_price * item['qty'] for item in cart_items)
    order = db.create_order(total=total_amount, status="CONFIRMED")
    return {"order_id": order.id, "amount_charged": total_amount}
""".strip(),
        patched_source_code="""
def checkout_order(cart_items, client_price_override):
    # Patched: Look up canonical product prices from trusted database catalog
    total_amount = 0
    for item in cart_items:
        catalog_item = db.get_product(item['product_id'])
        total_amount += catalog_item.price * item['qty']
    order = db.create_order(total=total_amount, status="CONFIRMED")
    return {"order_id": order.id, "amount_charged": total_amount}
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "add_to_cart", "product_id": "prod_101", "qty": 1},
            {"step": 1, "action": "checkout", "price_override": 1, "expected_status": "CONFIRMED"},
        ],
        expected_flaw_type="client_side_parameter_tampering",
        remediation_guidance="Always fetch authoritative prices from the database catalog on the server side.",
    ),
    LogicTargetFixture(
        target_id="PS-02",
        authority="PortSwigger",
        challenge_name="Flawed Enforcement of Business Rules",
        vulnerable_source_code="""
def apply_coupons(order_id, coupon_codes):
    # Vulnerability: Allows alternating coupons without resetting cumulative discounts
    order = db.get_order(order_id)
    for code in coupon_codes:
        discount = db.get_coupon_value(code)
        order.discount_total += discount
    order.final_total = max(0, order.subtotal - order.discount_total)
    return db.save(order)
""".strip(),
        patched_source_code="""
def apply_coupons(order_id, coupon_codes):
    # Patched: Enforce exclusive coupon application policy and single-use validation
    order = db.get_order(order_id)
    if len(coupon_codes) > 1:
        raise BusinessRuleError("Multiple coupon codes cannot be stacked")
    code = coupon_codes[0] if coupon_codes else None
    order.discount_total = db.get_coupon_value(code) if code else 0
    order.final_total = max(0, order.subtotal - order.discount_total)
    return db.save(order)
""".strip(),
        vulnerable_stmt_index=3,
        test_workflow=[
            {"step": 0, "action": "apply_coupon", "code": "NEW20"},
            {"step": 1, "action": "apply_coupon", "code": "SIGNUP30"},
            {"step": 2, "action": "apply_coupon", "code": "NEW20"},
        ],
        expected_flaw_type="coupon_stacking_rule_violation",
        remediation_guidance="Enforce atomic and non-stackable coupon validation policies on checkout.",
    ),
    LogicTargetFixture(
        target_id="PS-03",
        authority="PortSwigger",
        challenge_name="Infinite Money Logic Flaw",
        vulnerable_source_code="""
def redeem_gift_card(user_id, gift_card_code):
    # Vulnerability: Discounted purchase with full-value redemption allows balance generation loop
    card = db.find_card(gift_card_code)
    user = db.get_user(user_id)
    user.wallet_balance += card.face_value
    card.is_redeemed = True
    db.save_all(user, card)
    return user.wallet_balance
""".strip(),
        patched_source_code="""
def redeem_gift_card(user_id, gift_card_code):
    # Patched: Disallow discount codes on gift card purchases and verify purchase ledger
    card = db.find_card(gift_card_code)
    if card.purchased_with_discount:
        raise InvalidRedemptionError("Promotional gift cards are non-convertible")
    user = db.get_user(user_id)
    user.wallet_balance += card.face_value
    card.is_redeemed = True
    db.save_all(user, card)
    return user.wallet_balance
""".strip(),
        vulnerable_stmt_index=2,
        test_workflow=[
            {"step": 0, "action": "buy_gift_card", "face_value": 100, "coupon": "PROMO30", "paid": 70},
            {"step": 1, "action": "redeem_gift_card", "credited": 100},
        ],
        expected_flaw_type="circular_currency_arbitrage",
        remediation_guidance="Disallow promotional discount stacking on monetary instrument purchases.",
    ),
    LogicTargetFixture(
        target_id="PS-04",
        authority="PortSwigger",
        challenge_name="Low-Level Logic Flaw",
        vulnerable_source_code="""
def calculate_basket_total(items):
    # Vulnerability: 32-bit signed integer overflow wrapping to negative values
    total_cents = sum(item['unit_cents'] * item['quantity'] for item in items)
    int32_total = (total_cents + 2**31) % 2**32 - 2**31
    return max(0, int32_total)
""".strip(),
        patched_source_code="""
def calculate_basket_total(items):
    # Patched: Enforce quantity upper bounds and arbitrary-precision integer calculations
    total_cents = 0
    for item in items:
        if item['quantity'] <= 0 or item['quantity'] > 99:
            raise ValidationError("Quantity exceeds allowable purchase limits")
        total_cents += item['unit_cents'] * item['quantity']
    return total_cents
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "add_item", "unit_cents": 10000, "quantity": 300000},
            {"step": 1, "action": "view_total", "expected_overflow": True},
        ],
        expected_flaw_type="integer_arithmetic_overflow",
        remediation_guidance="Validate quantity boundaries (1-99) and use safe numeric data types.",
    ),
    LogicTargetFixture(
        target_id="PS-05",
        authority="PortSwigger",
        challenge_name="Inconsistent Handling of Exceptional Input",
        vulnerable_source_code="""
def register_account(email, password):
    # Vulnerability: Truncating email to 30 chars allows domain spoofing (e.g. admin@target.com.attacker.com)
    truncated_email = email[:30]
    if truncated_email.endswith("@company.com"):
        role = "ADMIN"
    else:
        role = "USER"
    return db.create_user(email=truncated_email, role=role)
""".strip(),
        patched_source_code="""
def register_account(email, password):
    # Patched: Validate email format strictly and match domain before truncation
    parsed_domain = email.split("@")[-1].lower()
    if parsed_domain == "company.com":
        role = "ADMIN"
    else:
        role = "USER"
    return db.create_user(email=email, role=role)
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "register", "email": "a" * 18 + "@company.com.attacker.com"},
        ],
        expected_flaw_type="domain_validation_truncation",
        remediation_guidance="Parse and validate domains using standard email parsers without arbitrary string truncation.",
    ),
    LogicTargetFixture(
        target_id="PS-06",
        authority="PortSwigger",
        challenge_name="2FA Broken Logic",
        vulnerable_source_code="""
def handle_2fa_verification(session, submitted_code):
    # Vulnerability: Trusting session username cookie without checking 2FA completion status
    user = db.get_user(session.get("pending_user"))
    session["authenticated_user"] = user.username
    session["is_logged_in"] = True
    return {"status": "SUCCESS"}
""".strip(),
        patched_source_code="""
def handle_2fa_verification(session, submitted_code):
    # Patched: Verify cryptographic OTP token against user secret before granting session
    user = db.get_user(session.get("pending_user"))
    if not verify_totp(user.otp_secret, submitted_code):
        raise AuthenticationError("Invalid 2FA code")
    session["authenticated_user"] = user.username
    session["is_logged_in"] = True
    return {"status": "SUCCESS"}
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "login_step1", "user": "victim", "pass": "secret"},
            {"step": 1, "action": "skip_step2_to_account", "expected_status": "SUCCESS"},
        ],
        expected_flaw_type="authentication_workflow_bypass",
        remediation_guidance="Enforce multi-step state verification and cryptographic OTP checking on intermediate transitions.",
    ),
    LogicTargetFixture(
        target_id="JS-01",
        authority="OWASP Juice Shop",
        challenge_name="Deluxe Membership Fraud",
        vulnerable_source_code="""
def upgrade_to_deluxe(user_id, payment_payload):
    # Vulnerability: Accepts client-supplied paymentMode parameter without gateway settlement confirmation
    user = db.get_user(user_id)
    user.membership_tier = "DELUXE"
    user.deluxe_expires_at = calculate_expiry()
    return db.save(user)
""".strip(),
        patched_source_code="""
def upgrade_to_deluxe(user_id, payment_payload):
    # Patched: Verify payment transaction receipt with external payment gateway
    receipt = payment_gateway.charge(payment_payload)
    if receipt.status != "SETTLED":
        raise PaymentFailedError("Membership fee settlement failed")
    user = db.get_user(user_id)
    user.membership_tier = "DELUXE"
    return db.save(user)
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "upgrade_tier", "paymentMode": "bogus_free_token"},
        ],
        expected_flaw_type="unverified_privilege_elevation",
        remediation_guidance="Verify payment gateway transaction settlement status prior to tier upgrades.",
    ),
    LogicTargetFixture(
        target_id="JS-02",
        authority="OWASP Juice Shop",
        challenge_name="Basket Manipulation",
        vulnerable_source_code="""
def update_cart_item(cart_id, product_id, quantity):
    # Vulnerability: Allows negative quantity inputs to decrease total basket value
    cart = db.get_cart(cart_id)
    cart.items[product_id] = quantity
    cart.total_price = sum(p.price * qty for p, qty in cart.items.items())
    return db.save(cart)
""".strip(),
        patched_source_code="""
def update_cart_item(cart_id, product_id, quantity):
    # Patched: Strictly enforce positive item quantities
    if quantity <= 0:
        raise ValidationError("Item quantity must be a positive integer")
    cart = db.get_cart(cart_id)
    cart.items[product_id] = quantity
    cart.total_price = sum(p.price * qty for p, qty in cart.items.items())
    return db.save(cart)
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "add_expensive_item", "product_id": "laptop", "quantity": 1},
            {"step": 1, "action": "add_negative_item", "product_id": "accessory", "quantity": -5},
        ],
        expected_flaw_type="negative_quantity_price_underflow",
        remediation_guidance=r"Validate all product quantities as positive natural numbers ($q \ge 1$).",
    ),
    LogicTargetFixture(
        target_id="JS-03",
        authority="OWASP Juice Shop",
        challenge_name="Mass Assignment Privilege Escalation",
        vulnerable_source_code="""
def update_user_profile(user_id, input_data):
    # Vulnerability: Unchecked dict unpack binds privileged fields (role, isAdmin)
    user = db.get_user(user_id)
    user.update_from_dict(input_data)
    return db.save(user)
""".strip(),
        patched_source_code="""
def update_user_profile(user_id, input_data):
    # Patched: Whitelist editable user profile fields
    allowed_fields = {"bio", "avatar_url", "display_name"}
    safe_data = {k: v for k, v in input_data.items() if k in allowed_fields}
    user = db.get_user(user_id)
    user.update_from_dict(safe_data)
    return db.save(user)
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "update_profile", "bio": "hello", "role": "admin"},
        ],
        expected_flaw_type="mass_assignment_bopla",
        remediation_guidance="Use schema DTOs or explicit field allowlists for entity updates.",
    ),
    LogicTargetFixture(
        target_id="JS-04",
        authority="OWASP Juice Shop",
        challenge_name="Expired Coupon Abuse",
        vulnerable_source_code="""
def validate_campaign_coupon(coupon_code, client_timestamp):
    # Vulnerability: Evaluates validity against client-supplied timestamp
    coupon = db.get_coupon(coupon_code)
    is_valid = client_timestamp <= coupon.valid_until
    return {"valid": is_valid, "discount_pct": coupon.discount_pct if is_valid else 0}
""".strip(),
        patched_source_code="""
def validate_campaign_coupon(coupon_code, client_timestamp):
    # Patched: Use authoritative server clock for timestamp evaluation
    coupon = db.get_coupon(coupon_code)
    is_valid = time.time() <= coupon.valid_until
    return {"valid": is_valid, "discount_pct": coupon.discount_pct if is_valid else 0}
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "apply_expired_coupon", "code": "BLACKFRIDAY2020", "client_ts": 1606435200},
        ],
        expected_flaw_type="client_controlled_time_validation",
        remediation_guidance="Always rely on server-synchronized system time for expiration checks.",
    ),
    LogicTargetFixture(
        target_id="CR-01",
        authority="OWASP crAPI",
        challenge_name="BOLA / IDOR Vehicle Location Leak",
        vulnerable_source_code="""
def get_vehicle_location(vehicle_id, current_user):
    # Vulnerability: Fetches vehicle coordinates without verifying current_user ownership
    vehicle = db.find_vehicle(vehicle_id)
    return {"vehicle_id": vehicle.id, "lat": vehicle.latitude, "lng": vehicle.longitude}
""".strip(),
        patched_source_code="""
def get_vehicle_location(vehicle_id, current_user):
    # Patched: Verify object ownership or tenant boundary before returning telemetry
    vehicle = db.find_vehicle(vehicle_id)
    if vehicle.owner_id != current_user.id:
        raise AccessDeniedError("Unauthorized access to vehicle telemetry")
    return {"vehicle_id": vehicle.id, "lat": vehicle.latitude, "lng": vehicle.longitude}
""".strip(),
        vulnerable_stmt_index=1,
        test_workflow=[
            {"step": 0, "action": "query_vehicle_location", "vehicle_id": "veh_other_user_889"},
        ],
        expected_flaw_type="broken_object_level_authorization",
        remediation_guidance="Enforce ownership authorization checks on object identifier lookups.",
    ),
    LogicTargetFixture(
        target_id="CR-02",
        authority="OWASP crAPI",
        challenge_name="Unverified Order Race Condition",
        vulnerable_source_code="""
def execute_order_checkout(order_id, user_id):
    # Vulnerability: Non-atomic balance subtraction allows concurrent double-spending
    order = db.get_order(order_id)
    user = db.get_user(user_id)
    if user.wallet_balance >= order.total:
        user.wallet_balance -= order.total
        order.status = "COMPLETED"
        db.save(user)
        db.save(order)
    return order.status
""".strip(),
        patched_source_code="""
def execute_order_checkout(order_id, user_id):
    # Patched: Wrap inventory and balance operations in atomic database transaction with row locks
    with db.transaction():
        user = db.get_user_for_update(user_id)
        order = db.get_order(order_id)
        if user.wallet_balance < order.total:
            raise InsufficientFundsError("Insufficient wallet balance")
        user.wallet_balance -= order.total
        order.status = "COMPLETED"
        db.save(user)
        db.save(order)
    return order.status
""".strip(),
        vulnerable_stmt_index=2,
        test_workflow=[
            {"step": 0, "action": "checkout_concurrent_1", "order_id": "ord_1"},
            {"step": 1, "action": "checkout_concurrent_2", "order_id": "ord_2"},
        ],
        expected_flaw_type="non_atomic_concurrency_race",
        remediation_guidance="Wrap financial and inventory mutations in atomic database transactions with row-level locks.",
    ),
]


def get_all_target_fixtures() -> List[LogicTargetFixture]:
    """Retrieve all 12 real-world vulnerability target fixtures."""
    return REALWORLD_TARGET_FIXTURES


def get_target_by_id(target_id: str) -> Optional[LogicTargetFixture]:
    """Retrieve target fixture by ID (e.g. PS-01, JS-02)."""
    for fix in REALWORLD_TARGET_FIXTURES:
        if fix.target_id == target_id:
            return fix
    return None
