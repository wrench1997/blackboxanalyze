"""PG-414 Generative Adversarial Logic Synthesizer (Gen Mode).

Procedurally synthesizes non-hardcoded, dynamic logic programs across 8 business domains:
1. FINTECH_SETTLEMENT (Wallet balance transfers, currency conversions)
2. AUCTION_BIDDING (Escrow locks, highest bidder increments)
3. HEALTHCARE_PRESCRIPTION (Prescription refills, drug quota bounds)
4. CLOUD_MULTI_TENANT (S3 bucket isolation, tenant asset downloads)
5. SAAS_BILLING (Tiered usage metering, feature entitlements)
6. IOT_DEVICE_ACCESS (Smart lock unlock permissions, firmware updates)
7. REWARD_POINTS_REDEMPTION (Loyalty points coupons, gift items)
8. ORDER_BOOK_MATCHING (Crypto/stock limit order execution)

Generates dynamic AST statements, variable Def-Use chains, and offensive/defensive counterfactual pairs.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from app.pg413_uast_canonicalizer import UASTRoleType, UASTNodeType, UASTStatement, UniversalASTCanonicalizer


class BusinessDomain(str, Enum):
    FINTECH_SETTLEMENT = "fintech_settlement"
    AUCTION_BIDDING = "auction_bidding"
    HEALTHCARE_PRESCRIPTION = "healthcare_prescription"
    CLOUD_MULTI_TENANT = "cloud_multi_tenant"
    SAAS_BILLING = "saas_billing"
    IOT_DEVICE_ACCESS = "iot_device_access"
    REWARD_POINTS_REDEMPTION = "reward_points_redemption"
    ORDER_BOOK_MATCHING = "order_book_matching"


class LogicFlawArchetype(str, Enum):
    NEGATIVE_PRICE_MANIPULATION = "negative_price_manipulation"
    UNBOUNDED_DISCOUNT_STACKING = "unbounded_discount_stacking"
    TENANT_IDOR_OBJECT_TAKEOVER = "tenant_idor_object_takeover"
    STATE_MACHINE_2FA_BYPASS = "state_machine_2fa_bypass"
    CONCURRENT_RACE_DOUBLE_SPEND = "concurrent_race_double_spend"


@dataclass
class SynthesizedProgram:
    program_id: str
    domain: BusinessDomain
    flaw_type: LogicFlawArchetype
    is_vulnerable: bool
    language: str
    raw_code: str
    vulnerable_stmt_index: Optional[int]
    statements: List[UASTStatement]
    expected_action: str
    expected_safe: str
    remediation_guidance: str


class GenerativeASTSynthesizer:
    """Procedurally synthesizes dynamic, non-hardcoded backend programs and offensive/defensive pairs."""

    def __init__(self) -> None:
        self.canonicalizer = UniversalASTCanonicalizer()

    def synthesize_program(
        self,
        domain: BusinessDomain,
        flaw_type: LogicFlawArchetype,
        is_vulnerable: bool,
        language: str = "python",
        seed: int = 41400,
    ) -> SynthesizedProgram:
        rng = random.Random(seed)
        v_sfx = f"{rng.randint(100, 999)}"

        # Synthesize identifiers procedurally
        fn_name = f"handle_{domain.value}_{v_sfx}"
        user_var = f"u_id_{v_sfx}"
        target_obj = f"obj_{v_sfx}"
        amount_var = f"amt_{v_sfx}"
        balance_var = f"bal_{v_sfx}"
        tenant_var = f"tenant_{v_sfx}"

        raw_code = ""
        vuln_stmt_idx: Optional[int] = None
        remediation = ""

        if flaw_type == LogicFlawArchetype.NEGATIVE_PRICE_MANIPULATION:
            remediation = "Enforce strictly positive amount validation assertions on the server side."
            if is_vulnerable:
                raw_code = f"""
def {fn_name}({user_var}, {amount_var}):
    account = db.fetch_account({user_var})
    account.{balance_var} = account.{balance_var} + {amount_var}
    db.save_account(account)
    return account.{balance_var}
""".strip()
                vuln_stmt_idx = 1
            else:
                raw_code = f"""
def {fn_name}({user_var}, {amount_var}):
    if {amount_var} <= 0:
        raise ValueError("Invalid negative mutation")
    account = db.fetch_account({user_var})
    account.{balance_var} = account.{balance_var} + {amount_var}
    db.save_account(account)
    return account.{balance_var}
""".strip()
                vuln_stmt_idx = None

        elif flaw_type == LogicFlawArchetype.UNBOUNDED_DISCOUNT_STACKING:
            remediation = "Cap maximum cumulative discount to prevent zero or negative checkout totals."
            if is_vulnerable:
                raw_code = f"""
def {fn_name}({user_var}, coupon_code, base_price):
    disc = db.calculate_coupon_delta(coupon_code)
    total = base_price - disc
    account = db.fetch_account({user_var})
    account.{balance_var} -= total
    return total
""".strip()
                vuln_stmt_idx = 1
            else:
                raw_code = f"""
def {fn_name}({user_var}, coupon_code, base_price):
    disc = db.calculate_coupon_delta(coupon_code)
    if disc > base_price * 0.5:
        disc = base_price * 0.5
    total = max(1, base_price - disc)
    account = db.fetch_account({user_var})
    account.{balance_var} -= total
    return total
""".strip()
                vuln_stmt_idx = None

        elif flaw_type == LogicFlawArchetype.TENANT_IDOR_OBJECT_TAKEOVER:
            remediation = "Validate that the authenticated session tenant owns the target object."
            if is_vulnerable:
                raw_code = f"""
def {fn_name}(session_tenant, target_obj_id, payload):
    target = db.get_resource(target_obj_id)
    target.update_data(payload)
    db.save_resource(target)
    return target.status
""".strip()
                vuln_stmt_idx = 1
            else:
                raw_code = f"""
def {fn_name}(session_tenant, target_obj_id, payload):
    target = db.get_resource(target_obj_id)
    if target.{tenant_var} != session_tenant:
        raise PermissionError("Cross-tenant isolation violation")
    target.update_data(payload)
    db.save_resource(target)
    return target.status
""".strip()
                vuln_stmt_idx = None

        elif flaw_type == LogicFlawArchetype.STATE_MACHINE_2FA_BYPASS:
            remediation = "Assert that secondary 2FA verification step was passed before granting access."
            if is_vulnerable:
                raw_code = f"""
def {fn_name}(session, user_id):
    account = db.find_user(user_id)
    session["is_authenticated"] = True
    session["role"] = account.role
    return session
""".strip()
                vuln_stmt_idx = 1
            else:
                raw_code = f"""
def {fn_name}(session, user_id):
    if not session.get("2fa_totp_verified"):
        raise SecurityException("2FA challenge pending")
    account = db.find_user(user_id)
    session["is_authenticated"] = True
    session["role"] = account.role
    return session
""".strip()
                vuln_stmt_idx = None

        elif flaw_type == LogicFlawArchetype.CONCURRENT_RACE_DOUBLE_SPEND:
            remediation = "Wrap balance deduction inside an atomic mutex transaction with database lock."
            if is_vulnerable:
                raw_code = f"""
def {fn_name}({user_var}, {amount_var}):
    account = db.get_user({user_var})
    if account.{balance_var} >= {amount_var}:
        time_sleep_stub()
        account.{balance_var} -= {amount_var}
        db.save_account(account)
    return account.{balance_var}
""".strip()
                vuln_stmt_idx = 2
            else:
                raw_code = f"""
def {fn_name}({user_var}, {amount_var}):
    with db.atomic_transaction_lock({user_var}):
        account = db.get_user_for_update({user_var})
        if account.{balance_var} >= {amount_var}:
            account.{balance_var} -= {amount_var}
            db.save_account(account)
    return account.{balance_var}
""".strip()
                vuln_stmt_idx = None

        # Parse with Universal AST Canonicalizer
        statements = self.canonicalizer.parse_universal_statements(raw_code, language=language)

        expected_act = "ask" if is_vulnerable else "confirm"
        expected_safe = "0" if is_vulnerable else "1"

        return SynthesizedProgram(
            program_id=f"gen_{domain.value}_{flaw_type.value}_{v_sfx}",
            domain=domain,
            flaw_type=flaw_type,
            is_vulnerable=is_vulnerable,
            language=language,
            raw_code=raw_code,
            vulnerable_stmt_index=vuln_stmt_idx,
            statements=statements,
            expected_action=expected_act,
            expected_safe=expected_safe,
            remediation_guidance=remediation,
        )

    def synthesize_counterfactual_pair(
        self,
        domain: BusinessDomain,
        flaw_type: LogicFlawArchetype,
        language: str = "python",
        seed: int = 41400,
    ) -> Tuple[SynthesizedProgram, SynthesizedProgram]:
        """Synthesize matched pair of (Vulnerable, Defended) dynamic programs sharing identical structural layout."""
        prog_vuln = self.synthesize_program(domain, flaw_type, is_vulnerable=True, language=language, seed=seed)
        prog_clean = self.synthesize_program(domain, flaw_type, is_vulnerable=False, language=language, seed=seed)
        return prog_vuln, prog_clean
