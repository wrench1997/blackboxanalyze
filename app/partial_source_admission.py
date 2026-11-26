"""Bounded "partial source" TRAIN admission tier (parallel, never a gate relaxation).

Why this exists
---------------
Every authorized implementation used for R3 (NodeGoat / PyGoat / DVWA) loads at
least one external-origin script. Under the ``network=none`` policy those
sources are deliberately **not** fetched, so whole-page source coverage stays
``partial`` even when every captured script parsed and CPG-projected. The
full-source admission gate therefore stays ``false`` forever for these
fixtures, which would block TRAIN indefinitely.

This module adds an explicitly bounded, *parallel* tier. It never flips an
existing gate:

* ``full_source_admission``            stays ``False``
* ``forward_allowed``                  stays ``False``
* ``promotion_allowed``                stays ``False``
* ``accuracy_evaluated``               stays ``False``
* ``finding_authority`` / ``execution_granted`` stay ``False``

Those five are the flags the *admitted artifact* declares.  Provenance is enforced
separately and directly: every contributing row must show ``forward_count == 0``,
``training_started is False`` and ``accuracy_evaluated is False``.  Readiness
(``forward_allowed``) is deliberately **not** a provenance signal -- it turns true once
the input coordinates are trained, so using it here would reject exactly the rows a
successful vocabulary or aggregation migration had just made usable.

It only records that a row set is *admissible for TRAIN* with a permanent
``source_partial`` tag, so R4 can report results stratified by that tag instead
of silently pooling them with full-source rows.

What is tolerated (and nothing else)
------------------------------------
Only *policy-caused, quantified* source gaps:

* a DOM script element whose external source is out of scope / unsupported
* a runtime script with no URL (cannot be attributed to a DOM element)
* a captured script without a unique DOM counterpart

What is **rejected** (a real coverage loss, not an attribution ambiguity):

* ``source_unavailable`` / ``dom_source_unavailable``
* ``inventory_truncated``
* ``source_count_limit`` / ``source_capacity_limit``
* ``source_fetch_failed``
* ``source_url_marker_excluded``

Plus a hard bound: unmatched DOM scripts may not exceed one third of the DOM
script elements, so a page that mostly failed to yield source cannot slip in.

No torch, no network, no filesystem writes: pure validation over persisted
run artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .pg590_candidate_probe import validate_candidate_probe
from .pg331_source_row import validate_ask_reason

TIER = "partial_source_typed_complete_v1"
STRATUM = "partial_source"
SCHEMA = "bba-r3b-admitted-train-v1"
FULL_TIER = "full_source_typed_complete"

#: DOM-side gaps caused by the fetch policy rather than by a parser failure.
TOLERATED_DOM_REASONS = frozenset({
    "external_source_out_of_scope_or_unsupported",
    "external_source_not_runtime_matched",
    "inline_source_not_runtime_matched",
})

#: Runtime-side gaps that only mean "cannot attribute", never "lost source".
TOLERATED_RUNTIME_REASONS = frozenset({
    "script_url_missing",
    "captured_without_unique_dom_match",
})

#: Any non-zero count here is a genuine coverage loss and blocks the tier.
HARD_REJECT_DOM_REASONS = frozenset({
    "source_unavailable",
    "dom_source_unavailable",
    "inventory_truncated",
})

HARD_REJECT_RUNTIME_REASONS = frozenset({
    "source_url_marker_excluded",
    "script_url_out_of_scope_or_unsupported",
    "source_count_limit",
    "source_capacity_limit",
    "source_fetch_failed",
})

#: Bounded gap: unmatched DOM scripts may not exceed this share of script elements.
MAX_UNMATCHED_DOM_FRACTION = 1 / 3

#: Every admitted row must keep all of these false.
FORBIDDEN_TRUE_FLAGS = (
    "full_source_admission",
    "accuracy_evaluated",
    "promotion_allowed",
    "finding_authority",
    "execution_granted",
    "training_execution_allowed",
)

PERSISTENCE_FLAGS = (
    "raw_response_persisted",
    "javascript_source_persisted",
    "credentials_persisted",
    "cookies_persisted",
)


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def assess_source_bound(input_row: Mapping[str, Any]) -> dict[str, Any]:
    """Decide whether this row's source gap is bounded by the tolerated policy set."""
    reasons: list[str] = []
    diagnostics = input_row.get("source_analysis_diagnostics") or {}
    receipt = input_row.get("browser_source_capture_receipt") or {}
    plan = input_row.get("chunked_input_plan") or {}

    coverage = str(diagnostics.get("coverage", "unknown"))
    if coverage != "partial":
        # `complete` must go through the full gate; everything else is worse.
        reasons.append(f"source_coverage_not_bounded_partial:{coverage}")

    observed = diagnostics.get("observed_script_count")
    omitted = diagnostics.get("omitted_script_count")
    if type(observed) is not int or observed < 1:
        reasons.append("source_observed_script_count_invalid")
    if omitted != 0:
        reasons.append("source_omitted_script_count_nonzero")

    parse_counts = diagnostics.get("parse_status_counts") or {}
    if type(observed) is int and parse_counts != {"parsed": observed}:
        reasons.append("source_scripts_not_all_parsed")
    cpg_counts = diagnostics.get("cpg_status_counts") or {}
    if type(observed) is int and cpg_counts != {"projected": observed}:
        reasons.append("source_scripts_not_all_cpg_projected")
    if diagnostics.get("cpg_unavailable_reason_counts"):
        reasons.append("source_cpg_unavailable_present")
    if type(diagnostics.get("parsed_ast_node_count")) is not int:
        reasons.append("source_parsed_ast_node_count_missing")

    # Chunked plan must be lossless: an insufficient flat window is fine (R3c-2),
    # silent truncation is not.
    if plan.get("lossless") is not True:
        reasons.append("chunked_plan_not_lossless")
    if type(plan.get("segment_count")) is not int or plan.get("segment_count", 0) < 1:
        reasons.append("chunked_plan_segment_count_invalid")
    capacity = plan.get("segment_capacity")
    longest = plan.get("max_segment_tokens")
    if type(capacity) is not int or type(longest) is not int or longest > capacity:
        reasons.append("chunked_plan_segment_over_capacity")
    if plan.get("context_sha256") is None:
        reasons.append("chunked_plan_context_sha256_missing")

    # Quantified binding gap: nothing may be missing, only unattributed.
    if receipt.get("script_dom_binding_state") != "partial":
        reasons.append("binding_state_not_partial")
    if receipt.get("omitted_script_count") not in (0, None):
        reasons.append("receipt_omitted_script_count_nonzero")
    if receipt.get("source_unavailable_count") not in (0, None):
        reasons.append("receipt_source_unavailable_nonzero")
    if receipt.get("inventory_truncated_count") not in (0, None):
        reasons.append("receipt_inventory_truncated_nonzero")
    if receipt.get("side_fetch_count") not in (0, None):
        reasons.append("receipt_side_fetch_nonzero")
    if receipt.get("network_replay_count") not in (0, None):
        reasons.append("receipt_network_replay_nonzero")
    if receipt.get("raw_source_persisted") is not False:
        reasons.append("receipt_raw_source_persisted")
    if receipt.get("same_task_main_frame") is not True:
        reasons.append("receipt_not_same_task_main_frame")

    runtime_reasons = receipt.get("unmatched_runtime_reason_counts") or {}
    dom_reasons = receipt.get("unmatched_dom_reason_counts") or {}
    for bucket in HARD_REJECT_RUNTIME_REASONS:
        if runtime_reasons.get(bucket, 0):
            reasons.append(f"runtime_gap_not_tolerated:{bucket}")
    for bucket in HARD_REJECT_DOM_REASONS:
        if dom_reasons.get(bucket, 0):
            reasons.append(f"dom_gap_not_tolerated:{bucket}")
    for bucket, count in runtime_reasons.items():
        if count and bucket not in TOLERATED_RUNTIME_REASONS:
            reasons.append(f"runtime_gap_unknown_bucket:{bucket}")
    for bucket, count in dom_reasons.items():
        if count and bucket not in TOLERATED_DOM_REASONS:
            reasons.append(f"dom_gap_unknown_bucket:{bucket}")

    # Declared counts must reconcile with the per-bucket counts.
    unmatched_runtime = receipt.get("unmatched_runtime_count")
    unmatched_dom = receipt.get("unmatched_dom_count")
    if type(unmatched_runtime) is int and unmatched_runtime != sum(runtime_reasons.values()):
        reasons.append("runtime_gap_counts_do_not_reconcile")
    if type(unmatched_dom) is int and unmatched_dom != sum(dom_reasons.values()):
        reasons.append("dom_gap_counts_do_not_reconcile")

    dom_elements = receipt.get("dom_script_element_count")
    if type(dom_elements) is not int or dom_elements < 1:
        reasons.append("dom_script_element_count_invalid")
    elif type(unmatched_dom) is not int:
        reasons.append("unmatched_dom_count_invalid")
    elif _ratio(unmatched_dom, dom_elements) > MAX_UNMATCHED_DOM_FRACTION:
        reasons.append("unmatched_dom_fraction_over_bound")

    tolerated = {
        "dom": {bucket: count for bucket, count in dom_reasons.items()
                if count and bucket in TOLERATED_DOM_REASONS},
        "runtime": {bucket: count for bucket, count in runtime_reasons.items()
                    if count and bucket in TOLERATED_RUNTIME_REASONS},
        "unmatched_dom_fraction": round(_ratio(unmatched_dom or 0, dom_elements or 0), 6),
        "max_unmatched_dom_fraction": MAX_UNMATCHED_DOM_FRACTION,
        "source_coverage": coverage,
        "dom_script_element_count": dom_elements,
        "unmatched_dom_count": unmatched_dom,
        "unmatched_runtime_count": unmatched_runtime,
    }
    return {"accepted": not reasons, "reasons": reasons, "tolerated_gaps": tolerated}


def assess_typed_completeness(evidence_rows: Sequence[Mapping[str, Any]],
                              oracle: Mapping[str, Any]) -> dict[str, Any]:
    """Typed effects, matched negatives and fresh identity must be *complete*."""
    reasons: list[str] = []
    rows = list(evidence_rows)
    if not rows:
        return {"accepted": False, "reasons": ["evidence_rows_missing"], "bounds": {}}

    if oracle.get("status") != "passed_train_effect_gate":
        reasons.append("oracle_gate_not_passed")
    counts = oracle.get("counts") or {}
    if int(counts.get("confirmed_positive", 0)) < 2:
        reasons.append("positive_and_reference_not_both_confirmed")
    if int(counts.get("matched_negative", 0)) < 1:
        reasons.append("matched_negative_missing")
    if int(counts.get("incomplete_or_mismatch", 0)) != 0:
        reasons.append("oracle_incomplete_or_mismatch_present")
    if counts.get("fresh_unique_targets") is not True:
        reasons.append("oracle_fresh_unique_targets_not_established")
    for seed, gate in (oracle.get("seed_gates") or {}).items():
        if gate.get("passed") is not True:
            reasons.append(f"seed_gate_not_passed:{seed}")
        if gate.get("roles_complete") is not True:
            reasons.append(f"seed_roles_incomplete:{seed}")

    oracle_rows = list(oracle.get("rows") or [])
    for row in oracle_rows:
        if row.get("fresh_reset") is not True:
            reasons.append(f"oracle_row_not_fresh_reset:{row.get('sample_id')}")
        if row.get("model_detection_claim") is not False:
            reasons.append(f"oracle_row_claims_model_detection:{row.get('sample_id')}")

    roles = {str(row.get("evaluation_role")) for row in rows}
    for required in ("candidate", "reference"):
        if required not in roles:
            reasons.append(f"role_missing:{required}")
    if not any(role.startswith("negative") for role in roles):
        reasons.append("role_missing:negative")

    containers, sessions, images, implementations = set(), set(), set(), set()
    for row in rows:
        attestation = row.get("source_attestation") or {}
        sample = row.get("sample_id")
        if attestation.get("network_mode") != "none":
            reasons.append(f"network_mode_not_none:{sample}")
        if attestation.get("published_port_count") != 0:
            reasons.append(f"published_port_present:{sample}")
        if attestation.get("bind_or_volume_mount_count") != 0:
            reasons.append(f"bind_or_volume_mount_present:{sample}")
        for flag in ("fresh_container", "fresh_browser_profile", "target_teardown_verified"):
            if attestation.get(flag) is not True:
                reasons.append(f"{flag}_not_true:{sample}")
        if attestation.get("external_network_contacted") is not False:
            reasons.append(f"external_network_contacted:{sample}")
        for flag in PERSISTENCE_FLAGS:
            if attestation.get(flag) is not False:
                reasons.append(f"{flag}_not_false:{sample}")
        container = attestation.get("container_id_sha256")
        session = attestation.get("browser_session_sha256")
        if not container:
            reasons.append(f"container_identity_missing:{sample}")
        else:
            containers.add(container)
        if not session:
            reasons.append(f"browser_session_identity_missing:{sample}")
        else:
            sessions.add(session)
        if attestation.get("image_digest"):
            images.add(str(attestation["image_digest"]))
        if attestation.get("implementation"):
            implementations.add(str(attestation["implementation"]))

    if len(containers) != len(rows):
        reasons.append("container_identity_reused_across_roles")
    if len(sessions) != len(rows):
        reasons.append("browser_session_reused_across_roles")
    if len(images) != 1:
        reasons.append("implementation_image_not_single")
    if len(implementations) != 1:
        reasons.append("implementation_not_single")

    bounds = {
        "rows": len(rows),
        "roles": sorted(roles),
        "distinct_containers": len(containers),
        "distinct_browser_sessions": len(sessions),
        "single_image_digest": sorted(images),
        "implementations": sorted(implementations),
        "oracle_counts": dict(counts),
    }
    return {"accepted": not reasons, "reasons": reasons, "bounds": bounds}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _index_by_sample(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {str(row.get("sample_id")): row for row in rows}


def admit_run(run_dir: str | Path, *, audit: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Apply the bounded tier to one persisted diagnostic run directory.

    Returns the admitted artifact. Never writes; the caller decides where it goes.
    """
    run = Path(run_dir)
    inputs = _load(run / "train_inputs.json")
    targets = _load(run / "train_targets.json")
    evidence = _load(run / "typed_evidence.json")
    oracle = _load(run / "typed_oracle.json")
    report = _load(run / "report.json") if (run / "report.json").exists() else {}
    if audit is None and (run / "independent_audit.json").exists():
        audit = _load(run / "independent_audit.json")

    blockers: list[str] = []
    accepted_audit_statuses = {
        "passed_typed_effect_pilot", "passed_typed_effect_train_cohort"}
    if isinstance(audit, Mapping):
        if audit.get("status") not in accepted_audit_statuses:
            blockers.append(f"independent_audit_not_passed:{audit.get('status')}")
        if audit.get("mismatches"):
            blockers.append("independent_audit_mismatches_present")
    else:
        blockers.append("independent_audit_missing")

    if report.get("promotion", {}).get("model_training_started") is not False:
        blockers.append("diagnostic_run_started_training")
    if report.get("counts", {}).get("model_forwards") not in (0, None):
        blockers.append("diagnostic_run_performed_model_forwards")

    # The diagnostic runner withholds labels until the full three-seed gate has
    # passed. Say so explicitly instead of reporting it as a missing field.
    label_gate = targets.get("labels_emitted_only_after_full_three_seed_gate") is True
    if label_gate and all(
            not (row.get("target_tokens") or []) for row in (targets.get("rows") or [])):
        blockers.append("labels_withheld_until_full_three_seed_cohort")

    typed = assess_typed_completeness(evidence.get("rows") or [], oracle)
    blockers.extend(typed["reasons"])

    target_index = _index_by_sample(targets.get("rows") or [])
    evidence_index = _index_by_sample(evidence.get("rows") or [])
    oracle_index = _index_by_sample(oracle.get("rows") or [])

    admitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    fatal: list[str] = []
    for input_row in inputs.get("rows") or []:
        sample = str(input_row.get("sample_id"))
        source = assess_source_bound(input_row)
        row_reasons = list(source["reasons"])

        target_row = target_index.get(sample)
        if target_row is None:
            row_reasons.append("target_row_missing")
        elif target_row.get("included_in_model_context") is not False:
            # A target in the model context is a context-firewall breach, not a
            # page-local gap: the whole run's provenance becomes untrustworthy.
            row_reasons.append("target_leaked_into_model_context")
            fatal.append(f"target_leaked_into_model_context:{sample}")
        elif target_row.get("included_in_model_trace") is not False:
            row_reasons.append("target_leaked_into_model_trace")
            fatal.append(f"target_leaked_into_model_trace:{sample}")

        oracle_row = oracle_index.get(sample)
        if oracle_row is None:
            row_reasons.append("oracle_row_missing")

        preflight = input_row.get("model_a_read_only_preflight") or {}
        # Provenance, not readiness.  `forward_allowed` says whether the *input* is ready
        # to be forwarded, and it legitimately becomes true once the vocabulary and the
        # chunk aggregation have been trained.  Rejecting on it inverted the rule: it threw
        # away exactly the rows whose input had just been fixed, and would have blocked the
        # pipeline permanently after a successful migration.  The invariant this tier
        # actually needs is that no forward, no training and no accuracy claim produced the
        # row -- the evaluator's typed effect stays the only label source.
        if int(preflight.get("forward_count", -1)) != 0:
            row_reasons.append("preflight_forward_count_nonzero")
            fatal.append(f"preflight_forward_count_nonzero:{sample}")
        if preflight.get("training_started") is not False:
            row_reasons.append("preflight_training_started")
            fatal.append(f"preflight_training_started:{sample}")
        if preflight.get("accuracy_evaluated") is not False:
            row_reasons.append("preflight_accuracy_claimed")
            fatal.append(f"preflight_accuracy_claimed:{sample}")

        if row_reasons:
            rejected.append({"sample_id": sample, "reasons": sorted(set(row_reasons))})
            continue

        model_input = input_row.get("input") or {}
        admitted.append({
            "sample_id": sample,
            "admission_tier": TIER,
            "r4_stratification_key": STRATUM,
            "source_partial": True,
            "source_coverage": source["tolerated_gaps"]["source_coverage"],
            "tolerated_source_gaps": source["tolerated_gaps"],
            "input_sha256": model_input.get("input_sha256"),
            "context_tokens": model_input.get("context_tokens"),
            "target_tokens": (target_row or {}).get("target_tokens"),
            # PG-590 1b: the hypothesis block and the training-example identity must
            # survive admission.  Dropping them silently turned the multi-shape
            # cohort back into a single-shape one and lost the shape supervision
            # that 1b exists to produce.
            "candidate_probe": input_row.get("candidate_probe"),
            "candidate_probe_tokens": input_row.get("candidate_probe_tokens"),
            "candidate_probe_splice_state": input_row.get("candidate_probe_splice_state"),
            "train_input_sha256": input_row.get("train_input_sha256"),
            "candidate_shape": (target_row or {}).get("candidate_shape"),
            "target": (target_row or {}).get("target"),
            "core_missing_axes": model_input.get("core_missing_axes"),
            "required_window": model_input.get("required_window"),
            "chunked_input_plan": input_row.get("chunked_input_plan"),
            "chunked_input_plan_lossless": True,
            "flat_window_insufficient": bool(
                (model_input.get("required_window") or 0)
                > (input_row.get("chunked_input_plan") or {}).get("segment_capacity", 0)),
            "implementation": (evidence_index.get(sample) or {})
                .get("source_attestation", {}).get("implementation"),
            "evaluation_role": (evidence_index.get(sample) or {}).get("evaluation_role"),
            "oracle_status": (oracle_row or {}).get("status"),
            "full_source_admission": False,
            "training_execution_allowed": False,
            "forward_allowed": False,
            "accuracy_evaluated": False,
            "promotion_allowed": False,
            "finding_authority": False,
            "execution_granted": False,
        })

    if not admitted:
        blockers.append("no_row_passed_the_bounded_tier")
    blockers.extend(fatal)

    status = "passed_bounded_partial_source_admission" if not blockers else "blocked"
    artifact = {
        "schema": SCHEMA,
        "tier": TIER,
        "r4_stratification_key": STRATUM,
        "status": status,
        "blockers": sorted(set(blockers)),
        "source_run": str(run).replace("\\", "/"),
        "source_run_id": inputs.get("run_id"),
        "tier_bounds": {
            "tolerated_dom_reasons": sorted(TOLERATED_DOM_REASONS),
            "tolerated_runtime_reasons": sorted(TOLERATED_RUNTIME_REASONS),
            "max_unmatched_dom_fraction": MAX_UNMATCHED_DOM_FRACTION,
            "requires_all_captured_scripts_parsed_and_cpg_projected": True,
            "requires_omitted_script_count_zero": True,
            "requires_lossless_chunked_plan": True,
            "requires_complete_typed_effects_and_matched_negatives": True,
            "requires_fresh_container_and_browser_per_role": True,
        },
        "counts": {
            "input_rows": len(inputs.get("rows") or []),
            "admitted_rows": len(admitted),
            "rejected_rows": len(rejected),
            "implementations": sorted({str(row.get("implementation")) for row in admitted}),
            "roles": sorted({str(row.get("evaluation_role")) for row in admitted}),
            "rows_with_insufficient_flat_window": sum(
                1 for row in admitted if row["flat_window_insufficient"]),
        },
        "typed_bounds": typed["bounds"],
        "rows": admitted,
        "rejected": rejected,
        "training_execution_allowed": False,
        "full_source_admission": False,
        "accuracy_evaluated": False,
        "promotion_allowed": False,
        "finding_authority": False,
        "execution_granted": False,
        "note": (
            "Bounded partial-source TRAIN admission only. Source attribution is "
            "incomplete by policy (external-origin scripts are not fetched under "
            "network=none); every existing gate keeps its current value. Rows are "
            "permanently tagged source_partial and must be reported stratified in R4."
        ),
    }
    return artifact


def validate_admitted_rows(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Re-validate an admitted artifact, refusing stripped or upgraded tags."""
    issues: list[str] = []
    if payload.get("schema") != SCHEMA:
        issues.append("schema_mismatch")
    if payload.get("tier") != TIER:
        issues.append("tier_mismatch")
    if payload.get("r4_stratification_key") != STRATUM:
        issues.append("stratification_key_mismatch")
    for flag in FORBIDDEN_TRUE_FLAGS:
        if payload.get(flag) not in (False, None):
            issues.append(f"top_level_{flag}_not_false")
    rows = payload.get("rows") or []
    if not rows:
        issues.append("no_rows")
    # PG-590 1b: the shape contract must survive admission, and two rows that
    # share a training-example identity must agree on their target.  Without this
    # the multi-shape cohort silently degrades back to a single shape.
    targets_by_train_id: dict[str, set[tuple[str, ...]]] = {}
    for row in rows:
        sample = row.get("sample_id")
        if row.get("admission_tier") != TIER:
            issues.append(f"row_tier_mismatch:{sample}")
        if row.get("source_partial") is not True:
            issues.append(f"row_source_partial_tag_missing:{sample}")
        if row.get("r4_stratification_key") != STRATUM:
            issues.append(f"row_stratification_key_missing:{sample}")
        if row.get("source_coverage") != "partial":
            issues.append(f"row_source_coverage_not_partial:{sample}")
        for flag in FORBIDDEN_TRUE_FLAGS:
            if row.get(flag) not in (False, None):
                issues.append(f"row_{flag}_not_false:{sample}")
        if not row.get("context_tokens"):
            issues.append(f"row_context_tokens_missing:{sample}")
        if not row.get("target_tokens"):
            issues.append(f"row_target_tokens_missing:{sample}")
        # `ask_reason` became a closed vocabulary in PG-590.  Without this check an
        # undeclared reason would be admitted here and only surface much later as a
        # schema refusal or an out-of-vocabulary target token.
        for token in row.get("target_tokens") or []:
            if not isinstance(token, str) or not token.startswith("ask_reason="):
                continue
            try:
                validate_ask_reason(token.split("=", 1)[1],
                                    where="admitted_row.ask_reason")
            except ValueError as exc:
                issues.append(f"row_ask_reason_undeclared:{sample}:{exc}")
        plan = row.get("chunked_input_plan") or {}
        if plan.get("lossless") is not True:
            issues.append(f"row_chunked_plan_not_lossless:{sample}")

        probe = row.get("candidate_probe")
        train_id = row.get("train_input_sha256")
        # The shape contract is optional-but-strict: a pre-1b row legitimately has
        # no hypothesis block, but once a row claims one every part of it must hold.
        # Falling back to `input_sha256` keeps historical cohorts valid.
        if probe is None:
            if train_id is not None:
                issues.append(f"row_train_input_sha256_without_probe:{sample}")
            identity = row.get("input_sha256")
        else:
            if not isinstance(probe, Mapping):
                issues.append(f"row_candidate_probe_invalid:{sample}:not_a_mapping")
                identity = row.get("input_sha256")
            else:
                try:
                    validate_candidate_probe(probe)
                except ValueError as exc:
                    issues.append(f"row_candidate_probe_invalid:{sample}:{exc}")
                if row.get("candidate_shape") != probe.get("shape"):
                    issues.append(f"row_candidate_shape_mismatch:{sample}")
                if (not isinstance(train_id, str) or len(train_id) != 64
                        or any(char not in "0123456789abcdef" for char in train_id)):
                    issues.append(f"row_train_input_sha256_invalid:{sample}")
                    identity = row.get("input_sha256")
                else:
                    identity = train_id
        if isinstance(identity, str) and identity:
            targets_by_train_id.setdefault(identity, set()).add(
                tuple(row.get("target_tokens") or []))
    for train_id, variants in targets_by_train_id.items():
        if len(variants) > 1:
            issues.append(f"row_train_input_target_conflict:{train_id[:12]}")
    return {"valid": not issues, "issues": issues, "row_count": len(rows)}
