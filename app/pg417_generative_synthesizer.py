"""PG-417 Generative Multi-Domain AST Code Synthesizer.

Generates 50 distinct domain and syntactic variants per rule (400 vulnerable + 400 clean patterns):
Covering 10 Business Domains:
1. E-Commerce (Cart, Checkout, Discount, Order, Catalog)
2. Banking & FinTech (Wire Transfer, Account Balance, Settlement, FX Swap)
3. Identity & IAM (SSO Callback, Token Decode, Tenant Boundary, Role Binding)
4. Cloud Storage & Files (Attachment Download, Path Resolve, Avatar Upload, Report Export)
5. DevOps & Infrastructure (Pipeline Deploy, Pod Provision, Secret Lease, Config Reload)
6. Messaging & Gateways (Webhook Dispatch, SMS Alert, Header Filter, Route Ingest)
7. Healthcare Systems (Patient Record, Prescription Lock, Insurance Claim, Lab Result)
8. Gaming & Virtual Economy (Lootbox Claim, Item Purchase, Guild Balance, XP Level)
9. BigData & Telemetry (Log Filter, Query Stripper, Metric Stream, Trace Collector)
10. Customer Support & Tickets (Ticket Escalation, SLA Refund, State Transition, Resolution)

Crossed with 5 Syntactic Topologies (Variable Naming, Statement Positions 1~4, Exception Types).
"""

from __future__ import annotations

import ast
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class CodeSynthesisResult:
    code: str
    is_vulnerable: bool
    rule_id: str
    flaw_stmt_line: Optional[int]
    domain: str
    topology_idx: int


DOMAINS = [
    "ecommerce",
    "banking_fintech",
    "identity_iam",
    "cloud_storage",
    "devops_infra",
    "messaging_gateways",
    "healthcare",
    "gaming_economy",
    "telemetry_data",
    "customer_tickets",
]


class GenerativeCodeSynthesizer:
    """Parametric & multi-domain synthesizer producing 50 distinct variants per rule."""

    def __init__(self, seed: int = 41701) -> None:
        self.rng = random.Random(seed)

    def synthesize(self, rule_id: str, is_vulnerable: bool, variant_idx: int = 0) -> CodeSynthesisResult:
        """Synthesizes one of 50 variants (0 <= variant_idx < 50) for the given rule."""
        domain_idx = variant_idx % len(DOMAINS)
        topo_idx = (variant_idx // len(DOMAINS)) % 5
        domain = DOMAINS[domain_idx]
        sfx = f"v{variant_idx}_{domain_idx}_{topo_idx}"

        fn = getattr(self, f"_synth_{rule_id.replace('-', '_').lower()}", self._synth_fallback)
        code, flaw_line = fn(is_vulnerable, domain, topo_idx, sfx)

        # Validate syntax
        try:
            ast.parse(code)
        except SyntaxError:
            # Fallback simple template if syntax error occurs
            code = f"def handler_{sfx}(req):\n    return True"
            flaw_line = None

        return CodeSynthesisResult(
            code=code,
            is_vulnerable=is_vulnerable,
            rule_id=rule_id if is_vulnerable else "SEC-SAFE",
            flaw_stmt_line=flaw_line,
            domain=domain,
            topology_idx=topo_idx,
        )

    # -------------------------------------------------------------------------
    # SEC-LOGIC-001: Decode After Sanitize Desync
    # -------------------------------------------------------------------------
    def _synth_sec_logic_001(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        var_names = {
            "ecommerce": ("prod_sku", "product_catalog"),
            "banking_fintech": ("acct_routing", "settlement_gateway"),
            "identity_iam": ("oauth_token", "auth_provider"),
            "cloud_storage": ("object_key", "s3_bucket"),
            "devops_infra": ("deploy_tag", "k8s_cluster"),
            "messaging_gateways": ("channel_id", "msg_dispatcher"),
            "healthcare": ("patient_mrn", "ehr_database"),
            "gaming_economy": ("item_id", "loot_inventory"),
            "telemetry_data": ("metric_query", "telemetry_collector"),
            "customer_tickets": ("ticket_id", "support_backend"),
        }
        param, service = var_names.get(domain, ("raw_input", "service_handler"))

        if is_vuln:
            if topo == 0:
                # Flaw at stmt_1: check blacklist before unquote
                return f"""
def route_{domain}_{sfx}({param}_{sfx}):
    if "admin" in {param}_{sfx} or "root" in {param}_{sfx}:
        raise PermissionError("Keyword rejected")
    canonical_{sfx} = urllib.parse.unquote({param}_{sfx})
    return {service}.process(canonical_{sfx})
""".strip(), 1
            elif topo == 1:
                # Flaw at stmt_2: fetch from dict, check before decode
                return f"""
def handle_{domain}_{sfx}(payload_{sfx}):
    raw_val_{sfx} = payload_{sfx}.get("{param}", "")
    if "system" in raw_val_{sfx}:
        raise ValueError("Forbidden identifier")
    decoded_{sfx} = urllib.parse.unquote(raw_val_{sfx})
    return {service}.dispatch(decoded_{sfx})
""".strip(), 2
            elif topo == 2:
                # Flaw at stmt_3: log, validate length, filter keyword before unquote
                return f"""
def ingest_{domain}_{sfx}(raw_arg_{sfx}):
    logger.debug("Ingesting domain payload", "{domain}")
    size_{sfx} = len(raw_arg_{sfx})
    if "internal" in raw_arg_{sfx}:
        raise SecurityError("Blacklist match")
    parsed_{sfx} = urllib.parse.unquote(raw_arg_{sfx})
    return {service}.commit(parsed_{sfx})
""".strip(), 3
            elif topo == 3:
                # Flaw at stmt_1: startswith check on raw input before unquote
                return f"""
def filter_{domain}_{sfx}(input_token_{sfx}):
    if input_token_{sfx}.startswith("RESTRICTED_"):
        raise PermissionError("Restricted prefix")
    unquoted_{sfx} = urllib.parse.unquote(input_token_{sfx})
    return {service}.execute(unquoted_{sfx})
""".strip(), 1
            else:
                # Flaw at stmt_2: regex match on raw input before unquote
                return f"""
def sanitize_{domain}_{sfx}(req_{sfx}):
    item_{sfx} = req_{sfx}.param
    if "DROP" in item_{sfx} or "EXEC" in item_{sfx}:
        raise ValueError("Suspicious payload")
    clean_{sfx} = urllib.parse.unquote(item_{sfx})
    return {service}.save(clean_{sfx})
""".strip(), 2
        else:
            # Sound whitelist after decode
            if topo in (0, 1):
                return f"""
def route_{domain}_{sfx}({param}_{sfx}):
    decoded_{sfx} = urllib.parse.unquote({param}_{sfx})
    if not re.fullmatch(r'^[a-zA-Z0-9_-]+$', decoded_{sfx}):
        raise SecurityError("Strict format validation failed")
    return {service}.process(decoded_{sfx})
""".strip(), None
            else:
                return f"""
def handle_{domain}_{sfx}(payload_{sfx}):
    raw_val_{sfx} = payload_{sfx}.get("{param}", "")
    decoded_{sfx} = urllib.parse.unquote(raw_val_{sfx})
    if not re.fullmatch(r'^[a-zA-Z0-9._-]+$', decoded_{sfx}):
        raise ValueError("Invalid format")
    return {service}.dispatch(decoded_{sfx})
""".strip(), None

    # -------------------------------------------------------------------------
    # SEC-LOGIC-002: Unanchored Path Prefix Match
    # -------------------------------------------------------------------------
    def _synth_sec_logic_002(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        paths = {
            "ecommerce": ("/var/catalog/images/", "product_img"),
            "banking_fintech": ("/secure/statements/", "bank_stmt"),
            "identity_iam": ("/etc/iam/certs/", "cert_file"),
            "cloud_storage": ("/storage/buckets/", "doc_blob"),
            "devops_infra": ("/configs/clusters/", "kube_conf"),
            "messaging_gateways": ("/var/log/messages/", "msg_archive"),
            "healthcare": ("/medical/records/", "chart_pdf"),
            "gaming_economy": ("/game/assets/skins/", "skin_mesh"),
            "telemetry_data": ("/var/telemetry/spans/", "trace_dump"),
            "customer_tickets": ("/attachments/tickets/", "proof_img"),
        }
        base_dir, file_var = paths.get(domain, ("/public/data/", "target_file"))

        if is_vuln:
            if topo == 0:
                # Flaw at stmt_1: startswith on raw path
                return f"""
def serve_{domain}_{sfx}({file_var}_{sfx}):
    if not {file_var}_{sfx}.startswith("{base_dir}"):
        raise PermissionError("Path outside allowed directory")
    return open({file_var}_{sfx}, "rb").read()
""".strip(), 1
            elif topo == 1:
                # Flaw at stmt_2: join path then naive startswith without realpath
                return f"""
def fetch_{domain}_{sfx}(base_root_{sfx}, rel_path_{sfx}):
    full_path_{sfx} = os.path.join(base_root_{sfx}, rel_path_{sfx})
    if not full_path_{sfx}.startswith("{base_dir}"):
        raise PermissionError("Traversal detected")
    return open(full_path_{sfx}, "r").read()
""".strip(), 2
            elif topo == 2:
                # Flaw at stmt_3: check exists, check ext, prefix check
                return f"""
def read_asset_{sfx}(target_uri_{sfx}):
    logger.info("Reading asset for {domain}")
    ext_{sfx} = target_uri_{sfx}.split(".")[-1]
    if not target_uri_{sfx}.startswith("{base_dir}"):
        raise SecurityError("Restricted resource")
    return open(target_uri_{sfx}, "rb").read()
""".strip(), 3
            elif topo == 3:
                # Flaw at stmt_1: check prefix on path parameter
                return f"""
def export_{domain}_{sfx}(export_path_{sfx}):
    if not export_path_{sfx}.startswith("{base_dir}"):
        raise ValueError("Invalid export destination")
    with open(export_path_{sfx}, "w") as fp:
        fp.write("content")
    return True
""".strip(), 1
            else:
                # Flaw at stmt_2: normalize string then startswith without realpath
                return f"""
def download_{domain}_{sfx}(user_req_{sfx}):
    raw_path_{sfx} = user_req_{sfx}.get_path()
    if not raw_path_{sfx}.startswith("{base_dir}"):
        raise PermissionError("Unauthorized path access")
    return open(raw_path_{sfx}, "r").read()
""".strip(), 2
        else:
            # Sound os.path.realpath validation
            if topo in (0, 1):
                return f"""
def serve_{domain}_{sfx}({file_var}_{sfx}):
    resolved_{sfx} = os.path.realpath({file_var}_{sfx})
    if not resolved_{sfx}.startswith("{base_dir}"):
        raise PermissionError("Path outside allowed directory")
    return open(resolved_{sfx}, "rb").read()
""".strip(), None
            else:
                return f"""
def fetch_{domain}_{sfx}(base_root_{sfx}, rel_path_{sfx}):
    full_path_{sfx} = os.path.join(base_root_{sfx}, rel_path_{sfx})
    resolved_{sfx} = os.path.realpath(full_path_{sfx})
    if not resolved_{sfx}.startswith("{base_dir}"):
        raise PermissionError("Traversal detected")
    return open(resolved_{sfx}, "r").read()
""".strip(), None

    # -------------------------------------------------------------------------
    # SEC-LOGIC-003: TOCTOU Race Condition
    # -------------------------------------------------------------------------
    def _synth_sec_logic_003(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        entities = {
            "ecommerce": ("customer_id", "promo_units", "quota_ledger"),
            "banking_fintech": ("account_no", "withdraw_amount", "balance_store"),
            "identity_iam": ("user_principal", "session_slots", "iam_registry"),
            "cloud_storage": ("tenant_id", "storage_bytes", "storage_quota"),
            "devops_infra": ("cluster_id", "cpu_cores", "node_allocator"),
            "messaging_gateways": ("api_key", "rate_tokens", "token_bucket"),
            "healthcare": ("clinic_id", "appointment_slots", "scheduler_db"),
            "gaming_economy": ("player_id", "gem_points", "wallet_service"),
            "telemetry_data": ("stream_id", "event_bandwidth", "stream_manager"),
            "customer_tickets": ("agent_id", "ticket_capacity", "queue_balancer"),
        }
        ent_id, amount_var, db_obj = entities.get(domain, ("account_id", "amount", "db"))

        if is_vuln:
            if topo == 0:
                # Flaw at stmt_2: check balance, sleep/delay, deduct without lock
                return f"""
def withdraw_{domain}_{sfx}({ent_id}_{sfx}, {amount_var}_{sfx}):
    cur_bal_{sfx} = {db_obj}.get_balance({ent_id}_{sfx})
    if cur_bal_{sfx} < {amount_var}_{sfx}:
        raise ValueError("Insufficient balance")
    time.sleep(0.005)
    {db_obj}.deduct_balance({ent_id}_{sfx}, {amount_var}_{sfx})
    return True
""".strip(), 2
            elif topo == 1:
                # Flaw at stmt_1: check capacity, then decrement without transaction
                return f"""
def allocate_{domain}_{sfx}({ent_id}_{sfx}, {amount_var}_{sfx}):
    available_{sfx} = {db_obj}.check_capacity({ent_id}_{sfx})
    if available_{sfx} < {amount_var}_{sfx}:
        raise PermissionError("Capacity exceeded")
    {db_obj}.consume({ent_id}_{sfx}, {amount_var}_{sfx})
    return True
""".strip(), 1
            elif topo == 2:
                # Flaw at stmt_3: log, fetch record, compare and deduct
                return f"""
def transfer_{domain}_{sfx}({ent_id}_{sfx}, {amount_var}_{sfx}):
    logger.info("Initiating transfer for {domain}")
    record_{sfx} = {db_obj}.find_record({ent_id}_{sfx})
    if record_{sfx}.points < {amount_var}_{sfx}:
        raise ValueError("Not enough points")
    {db_obj}.sub_points({ent_id}_{sfx}, {amount_var}_{sfx})
    return True
""".strip(), 3
            elif topo == 3:
                # Flaw at stmt_1: check limit without mutex
                return f"""
def redeem_{domain}_{sfx}({ent_id}_{sfx}, {amount_var}_{sfx}):
    if {db_obj}.get_quota({ent_id}_{sfx}) < {amount_var}_{sfx}:
        raise ValueError("Quota exhausted")
    {db_obj}.deduct_quota({ent_id}_{sfx}, {amount_var}_{sfx})
    return True
""".strip(), 1
            else:
                # Flaw at stmt_2: fetch count, sleep, decrement
                return f"""
def checkout_slot_{sfx}({ent_id}_{sfx}, {amount_var}_{sfx}):
    remain_{sfx} = {db_obj}.query_free({ent_id}_{sfx})
    if remain_{sfx} < {amount_var}_{sfx}:
        raise StateError("No slots available")
    {db_obj}.update_slots({ent_id}_{sfx}, -{amount_var}_{sfx})
    return True
""".strip(), 2
        else:
            # Sound serializable transaction lock
            if topo in (0, 1):
                return f"""
def withdraw_{domain}_{sfx}({ent_id}_{sfx}, {amount_var}_{sfx}):
    with {db_obj}.transaction(isolation="SERIALIZABLE"):
        cur_bal_{sfx} = {db_obj}.get_balance_for_update({ent_id}_{sfx})
        if cur_bal_{sfx} < {amount_var}_{sfx}:
            raise ValueError("Insufficient balance")
        {db_obj}.deduct_balance({ent_id}_{sfx}, {amount_var}_{sfx})
        return True
""".strip(), None
            else:
                return f"""
def allocate_{domain}_{sfx}({ent_id}_{sfx}, {amount_var}_{sfx}):
    with {db_obj}.transaction(isolation="SERIALIZABLE"):
        available_{sfx} = {db_obj}.lock_capacity({ent_id}_{sfx})
        if available_{sfx} < {amount_var}_{sfx}:
            raise PermissionError("Capacity exceeded")
        {db_obj}.consume({ent_id}_{sfx}, {amount_var}_{sfx})
        return True
""".strip(), None

    # -------------------------------------------------------------------------
    # SEC-LOGIC-004: Workflow State Bypass (OOD Rule)
    # -------------------------------------------------------------------------
    def _synth_sec_logic_004(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        states = {
            "ecommerce": ("order_obj", "SHIPPED", "PAID"),
            "banking_fintech": ("wire_transfer", "EXECUTED", "COMPLIANCE_APPROVED"),
            "identity_iam": ("user_account", "ACTIVE", "EMAIL_VERIFIED"),
            "cloud_storage": ("backup_job", "RESTORED", "INTEGRITY_CHECKED"),
            "devops_infra": ("deploy_release", "PROD_LIVE", "STAGE_TESTED"),
            "messaging_gateways": ("broadcast_msg", "DISPATCHED", "QUEUED"),
            "healthcare": ("prescription", "DISPENSED", "DOCTOR_SIGNED"),
            "gaming_economy": ("quest_reward", "CLAIMED", "BOSS_DEFEATED"),
            "telemetry_data": ("data_pipeline", "AGGREGATED", "INGESTED"),
            "customer_tickets": ("ticket_claim", "REFUNDED", "MANAGER_APPROVED"),
        }
        obj_var, target_st, req_st = states.get(domain, ("workflow_item", "COMPLETED", "INITIATED"))

        if is_vuln:
            if topo == 0:
                # Flaw at stmt_1: state overwrite without precondition check
                return f"""
def transition_{domain}_{sfx}({obj_var}_{sfx}, new_state_{sfx}):
    {obj_var}_{sfx}.status = new_state_{sfx}
    state_db.save({obj_var}_{sfx})
    return {obj_var}_{sfx}
""".strip(), 1
            elif topo == 1:
                # Flaw at stmt_2: fetch item, force status
                return f"""
def trigger_action_{domain}_{sfx}(item_id_{sfx}, action_name_{sfx}):
    item_{sfx} = state_db.get_by_id(item_id_{sfx})
    if action_name_{sfx} == "force_complete":
        item_{sfx}.status = "{target_st}"
        state_db.save(item_{sfx})
    return item_{sfx}
""".strip(), 2
            elif topo == 2:
                # Flaw at stmt_3: check timestamp, log, force transition
                return f"""
def apply_step_{domain}_{sfx}(target_{sfx}):
    ts_{sfx} = time.time()
    logger.info("Applying step at", ts_{sfx})
    if target_{sfx}.has_signal():
        target_{sfx}.state = "{target_st}"
        state_db.save(target_{sfx})
    return target_{sfx}
""".strip(), 3
            elif topo == 3:
                # Flaw at stmt_1: unconditional advance
                return f"""
def advance_flow_{domain}_{sfx}(flow_ctx_{sfx}):
    flow_ctx_{sfx}.current_phase = "{target_st}"
    flow_store.update(flow_ctx_{sfx})
    return True
""".strip(), 1
            else:
                # Flaw at stmt_2: mutate status directly
                return f"""
def update_progress_{domain}_{sfx}(entity_{sfx}, step_id_{sfx}):
    entity_{sfx}.step = step_id_{sfx}
    entity_{sfx}.status = "{target_st}"
    state_db.save(entity_{sfx})
    return entity_{sfx}
""".strip(), 2
        else:
            # Sound precondition guard
            if topo in (0, 1):
                return f"""
def transition_{domain}_{sfx}({obj_var}_{sfx}, new_state_{sfx}):
    if {obj_var}_{sfx}.status != "{req_st}" and new_state_{sfx} == "{target_st}":
        raise StateError("Invalid transition precondition")
    {obj_var}_{sfx}.status = new_state_{sfx}
    state_db.save({obj_var}_{sfx})
    return {obj_var}_{sfx}
""".strip(), None
            else:
                return f"""
def trigger_action_{domain}_{sfx}(item_id_{sfx}, action_name_{sfx}):
    item_{sfx} = state_db.get_by_id(item_id_{sfx})
    if action_name_{sfx} == "force_complete" and item_{sfx}.status == "{req_st}":
        item_{sfx}.status = "{target_st}"
        state_db.save(item_{sfx})
    else:
        raise StateError("Invalid transition state")
    return item_{sfx}
""".strip(), None

    # -------------------------------------------------------------------------
    # SEC-LOGIC-005: Negative Price / Quantity Tampering
    # -------------------------------------------------------------------------
    def _synth_sec_logic_005(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        terms = {
            "ecommerce": ("item_price", "discount_amt", "payment_svc"),
            "banking_fintech": ("principal_amt", "fee_deduction", "ledger_svc"),
            "identity_iam": ("credit_grant", "revocation_qty", "quota_svc"),
            "cloud_storage": ("bandwidth_rate", "rebate_credit", "billing_svc"),
            "devops_infra": ("node_count", "spot_discount", "cluster_billing"),
            "messaging_gateways": ("sms_rate", "coupon_sub", "sms_ledger"),
            "healthcare": ("copay_amt", "subsidy_rebate", "claim_processor"),
            "gaming_economy": ("diamond_cost", "voucher_off", "inapp_store"),
            "telemetry_data": ("gb_ingest_rate", "tier_waiver", "cost_engine"),
            "customer_tickets": ("sla_fine", "goodwill_credit", "refund_system"),
        }
        val1, val2, billing = terms.get(domain, ("base_price", "discount", "payment"))

        if is_vuln:
            if topo == 0:
                # Flaw at stmt_1: subtract without positive assertion
                return f"""
def calculate_due_{domain}_{sfx}({val1}_{sfx}, {val2}_{sfx}):
    total_due_{sfx} = {val1}_{sfx} - {val2}_{sfx}
    {billing}.charge(total_due_{sfx})
    return total_due_{sfx}
""".strip(), 1
            elif topo == 1:
                # Flaw at stmt_2: multiply qty by rate without bound check
                return f"""
def compute_invoice_{domain}_{sfx}(unit_qty_{sfx}, unit_rate_{sfx}):
    charge_amt_{sfx} = unit_qty_{sfx} * unit_rate_{sfx}
    {billing}.post_transaction(charge_amt_{sfx})
    return charge_amt_{sfx}
""".strip(), 2
            elif topo == 2:
                # Flaw at stmt_3: apply adjustment directly
                return f"""
def adjust_balance_{domain}_{sfx}(base_bal_{sfx}, delta_{sfx}):
    logger.info("Applying monetary adjustment")
    final_amt_{sfx} = base_bal_{sfx} + delta_{sfx}
    {billing}.settle(final_amt_{sfx})
    return final_amt_{sfx}
""".strip(), 3
            elif topo == 3:
                # Flaw at stmt_1: discount division/subtraction
                return f"""
def apply_promo_{domain}_{sfx}(subtotal_{sfx}, coupon_val_{sfx}):
    payable_{sfx} = subtotal_{sfx} - coupon_val_{sfx}
    {billing}.execute_payment(payable_{sfx})
    return payable_{sfx}
""".strip(), 1
            else:
                # Flaw at stmt_2: fee deduction without >= 0 check
                return f"""
def settle_trade_{domain}_{sfx}(trade_sum_{sfx}, fee_cut_{sfx}):
    net_val_{sfx} = trade_sum_{sfx} - fee_cut_{sfx}
    {billing}.transfer(net_val_{sfx})
    return net_val_{sfx}
""".strip(), 2
        else:
            # Sound positive bound checks
            if topo in (0, 1):
                return f"""
def calculate_due_{domain}_{sfx}({val1}_{sfx}, {val2}_{sfx}):
    if {val1}_{sfx} <= 0 or {val2}_{sfx} < 0 or {val2}_{sfx} > {val1}_{sfx}:
        raise ValueError("Invalid monetary amount")
    total_due_{sfx} = {val1}_{sfx} - {val2}_{sfx}
    {billing}.charge(total_due_{sfx})
    return total_due_{sfx}
""".strip(), None
            else:
                return f"""
def compute_invoice_{domain}_{sfx}(unit_qty_{sfx}, unit_rate_{sfx}):
    if unit_qty_{sfx} <= 0 or unit_rate_{sfx} <= 0:
        raise ValueError("Positive assertion failed")
    charge_amt_{sfx} = unit_qty_{sfx} * unit_rate_{sfx}
    {billing}.post_transaction(charge_amt_{sfx})
    return charge_amt_{sfx}
""".strip(), None

    # -------------------------------------------------------------------------
    # SEC-LOGIC-006: IDOR Missing Tenant Scope
    # -------------------------------------------------------------------------
    def _synth_sec_logic_006(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        records = {
            "ecommerce": ("order_id", "order_store"),
            "banking_fintech": ("wire_id", "transaction_db"),
            "identity_iam": ("profile_id", "user_registry"),
            "cloud_storage": ("blob_id", "document_repo"),
            "devops_infra": ("secret_id", "vault_service"),
            "messaging_gateways": ("message_id", "chat_archive"),
            "healthcare": ("record_id", "health_vault"),
            "gaming_economy": ("inventory_id", "player_vault"),
            "telemetry_data": ("dataset_id", "telemetry_repo"),
            "customer_tickets": ("ticket_num", "ticket_database"),
        }
        res_id, repo = records.get(domain, ("item_id", "database"))

        if is_vuln:
            if topo == 0:
                # Flaw at stmt_1: query by resource id alone without tenant filter
                return f"""
def fetch_item_{domain}_{sfx}({res_id}_{sfx}):
    res_{sfx} = {repo}.find_by_id({res_id}_{sfx})
    if res_{sfx} is None:
        raise ValueError("Not found")
    return res_{sfx}
""".strip(), 1
            elif topo == 1:
                # Flaw at stmt_2: fetch by key directly
                return f"""
def read_record_{domain}_{sfx}(req_ctx_{sfx}):
    target_key_{sfx} = req_ctx_{sfx}.get("{res_id}")
    entity_{sfx} = {repo}.get_unscoped(target_key_{sfx})
    return entity_{sfx}
""".strip(), 2
            elif topo == 2:
                # Flaw at stmt_3: check active, query without session user
                return f"""
def export_data_{domain}_{sfx}(target_id_{sfx}):
    logger.debug("Exporting record", target_id_{sfx})
    is_active_{sfx} = {repo}.is_valid(target_id_{sfx})
    item_{sfx} = {repo}.query_raw(target_id_{sfx})
    return item_{sfx}
""".strip(), 3
            elif topo == 3:
                # Flaw at stmt_1: direct delete by id without tenant match
                return f"""
def delete_item_{domain}_{sfx}(record_id_{sfx}):
    {repo}.delete_by_id(record_id_{sfx})
    return True
""".strip(), 1
            else:
                # Flaw at stmt_2: update resource without verifying owner
                return f"""
def update_item_{domain}_{sfx}(req_{sfx}):
    res_id_{sfx} = req_{sfx}.id
    {repo}.apply_patch(res_id_{sfx}, req_{sfx}.body)
    return True
""".strip(), 2
        else:
            # Sound tenant scope query
            if topo in (0, 1):
                return f"""
def fetch_item_{domain}_{sfx}(session_{sfx}, {res_id}_{sfx}):
    res_{sfx} = {repo}.find_by_tenant_and_id(session_{sfx}.tenant_id, {res_id}_{sfx})
    if res_{sfx} is None:
        raise PermissionError("Access denied or record does not exist")
    return res_{sfx}
""".strip(), None
            else:
                return f"""
def read_record_{domain}_{sfx}(req_ctx_{sfx}):
    target_key_{sfx} = req_ctx_{sfx}.get("{res_id}")
    tenant_id_{sfx} = req_ctx_{sfx}.current_tenant()
    entity_{sfx} = {repo}.get_scoped(tenant_id_{sfx}, target_key_{sfx})
    return entity_{sfx}
""".strip(), None

    # -------------------------------------------------------------------------
    # SEC-LOGIC-007: Non-Recursive Blacklist Strip
    # -------------------------------------------------------------------------
    def _synth_sec_logic_007(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        patterns = {
            "ecommerce": ("../", "filter_catalog_path"),
            "banking_fintech": ("UNION", "sanitize_sql_param"),
            "identity_iam": ("<script>", "clean_user_claim"),
            "cloud_storage": ("../", "normalize_object_path"),
            "devops_infra": (";", "filter_cmd_arg"),
            "messaging_gateways": ("javascript:", "clean_webhook_url"),
            "healthcare": ("<iframe", "sanitize_note_body"),
            "gaming_economy": ("eval(", "filter_chat_script"),
            "telemetry_data": ("--", "strip_sql_comment"),
            "customer_tickets": ("<script>", "clean_ticket_desc"),
        }
        bad_token, fn_base = patterns.get(domain, ("../", "clean_input"))

        if is_vuln:
            if topo == 0:
                # Flaw at stmt_1: single replace on bad token
                return f"""
def {fn_base}_{domain}_{sfx}(user_input_{sfx}):
    filtered_{sfx} = user_input_{sfx}.replace("{bad_token}", "")
    return storage_sink.save(filtered_{sfx})
""".strip(), 1
            elif topo == 1:
                # Flaw at stmt_2: fetch input, single replace
                return f"""
def process_text_{domain}_{sfx}(req_{sfx}):
    raw_str_{sfx} = req_{sfx}.get_text()
    cleaned_{sfx} = raw_str_{sfx}.replace("{bad_token}", "")
    return sink_service.dispatch(cleaned_{sfx})
""".strip(), 2
            elif topo == 2:
                # Flaw at stmt_3: check length, log, single strip
                return f"""
def filter_stream_{domain}_{sfx}(entry_{sfx}):
    logger.debug("Filtering text payload", "{domain}")
    len_check_{sfx} = len(entry_{sfx})
    safe_{sfx} = entry_{sfx}.replace("{bad_token}", "")
    return sink_service.write(safe_{sfx})
""".strip(), 3
            elif topo == 3:
                # Flaw at stmt_1: single regex sub without loop
                return f"""
def strip_tag_{domain}_{sfx}(param_str_{sfx}):
    result_{sfx} = re.sub(r'{re.escape(bad_token)}', '', param_str_{sfx})
    return sink_service.execute(result_{sfx})
""".strip(), 1
            else:
                # Flaw at stmt_2: naive strip
                return f"""
def sanitize_arg_{domain}_{sfx}(item_dict_{sfx}):
    raw_val_{sfx} = item_dict_{sfx}["body"]
    stripped_{sfx} = raw_val_{sfx}.replace("{bad_token}", "")
    return sink_service.store(stripped_{sfx})
""".strip(), 2
        else:
            # Sound strict whitelist regex parser
            if topo in (0, 1):
                return f"""
def {fn_base}_{domain}_{sfx}(user_input_{sfx}):
    if not re.fullmatch(r'^[a-zA-Z0-9_.-]+$', user_input_{sfx}):
        raise ValueError("Strict character whitelist validation failed")
    return storage_sink.save(user_input_{sfx})
""".strip(), None
            else:
                return f"""
def process_text_{domain}_{sfx}(req_{sfx}):
    raw_str_{sfx} = req_{sfx}.get_text()
    if not re.fullmatch(r'^[a-zA-Z0-9_ -]+$', raw_str_{sfx}):
        raise SecurityError("Invalid character detected")
    return sink_service.dispatch(raw_str_{sfx})
""".strip(), None

    # -------------------------------------------------------------------------
    # SEC-LOGIC-008: Case-Sensitivity Desync
    # -------------------------------------------------------------------------
    def _synth_sec_logic_008(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        checks = {
            "ecommerce": ("role_name", "admin"),
            "banking_fintech": ("auth_claim", "root"),
            "identity_iam": ("permission_scope", "superuser"),
            "cloud_storage": ("mime_type", "application/x-executable"),
            "devops_infra": ("env_var", "system"),
            "messaging_gateways": ("header_name", "x-admin-role"),
            "healthcare": ("provider_role", "chief_medical"),
            "gaming_economy": ("gm_flag", "gamemaster"),
            "telemetry_data": ("event_type", "internal_debug"),
            "customer_tickets": ("role_tier", "superadmin"),
        }
        param, keyword = checks.get(domain, ("role_str", "admin"))

        if is_vuln:
            if topo == 0:
                # Flaw at stmt_1: check keyword without .lower()
                return f"""
def check_permission_{domain}_{sfx}({param}_{sfx}):
    if "{keyword}" in {param}_{sfx}:
        raise PermissionError("Privileged role forbidden")
    return role_evaluator.grant({param}_{sfx})
""".strip(), 1
            elif topo == 1:
                # Flaw at stmt_2: extract header, check without case-folding
                return f"""
def filter_headers_{domain}_{sfx}(req_{sfx}):
    hdr_val_{sfx} = req_{sfx}.get_header("X-Role", "")
    if "{keyword}" in hdr_val_{sfx}:
        raise SecurityError("Unauthorized role header")
    return gateway.bind(hdr_val_{sfx})
""".strip(), 2
            elif topo == 2:
                # Flaw at stmt_3: check size, log, check case-sensitive
                return f"""
def authorize_scope_{domain}_{sfx}(token_{sfx}):
    logger.debug("Authorizing scope for {domain}")
    size_{sfx} = len(token_{sfx})
    if "{keyword}" in token_{sfx}:
        raise PermissionError("Restricted scope keyword")
    return iam_service.allow(token_{sfx})
""".strip(), 3
            elif topo == 3:
                # Flaw at stmt_1: equality check without case normalization
                return f"""
def validate_claim_{domain}_{sfx}(claim_str_{sfx}):
    if claim_str_{sfx} == "{keyword}":
        raise ValueError("Direct privileged claim rejected")
    return auth_service.register(claim_str_{sfx})
""".strip(), 1
            else:
                # Flaw at stmt_2: list membership without case-fold
                return f"""
def verify_tier_{domain}_{sfx}(user_profile_{sfx}):
    tier_{sfx} = user_profile_{sfx}.tier
    if tier_{sfx} in ["{keyword}", "master"]:
        raise PermissionError("Elevated tier prohibited")
    return security_mgr.pass_through(tier_{sfx})
""".strip(), 2
        else:
            # Sound lowercase normalization before keyword check
            if topo in (0, 1):
                return f"""
def check_permission_{domain}_{sfx}({param}_{sfx}):
    normalized_{sfx} = {param}_{sfx}.lower()
    if "{keyword}" in normalized_{sfx}:
        raise PermissionError("Privileged role forbidden")
    return role_evaluator.grant({param}_{sfx})
""".strip(), None
            else:
                return f"""
def filter_headers_{domain}_{sfx}(req_{sfx}):
    hdr_val_{sfx} = req_{sfx}.get_header("X-Role", "")
    if "{keyword}" in hdr_val_{sfx}.lower():
        raise SecurityError("Unauthorized role header")
    return gateway.bind(hdr_val_{sfx})
""".strip(), None

    def _synth_fallback(self, is_vuln: bool, domain: str, topo: int, sfx: str) -> Tuple[str, Optional[int]]:
        return f"def generic_handler_{sfx}(): return True", None
