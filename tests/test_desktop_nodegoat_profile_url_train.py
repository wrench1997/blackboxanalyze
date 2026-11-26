from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import shutil
import subprocess
import pytest

from app.nodegoat_profile_url_oracle import (
    BASE_SOURCE_HASHES, IMAGE_DIGEST, ROLE_EXPECTATIONS, evaluate_suite,
)
from scripts.audit_desktop_nodegoat_profile_url_train import (
    _browser_source_capture_receipt_mismatches, _expected_model_a_preflight,
    _expected_report_status, _identical_input_target_conflict,
    _pre_probe_training_set_mismatches, _source_collection_protocol_mismatches,
    _whole_page_input_contract_mismatches, EXPECTED_PRE_PROBE_ELIGIBLE,
    EXPECTED_PRE_PROBE_EXCLUDED,
)
from scripts import run_desktop_nodegoat_profile_url_train as runner


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _row(role, number, *, seed="51901"):
    spec = ROLE_EXPECTATIONS[role]
    after = dict(BASE_SOURCE_HASHES)
    if spec["patch_kind"] == "fixed_link_target":
        after["view"] = hashlib.sha256(b"fixed-link-view").hexdigest()
    elif spec["patch_kind"] == "constant_source_value":
        after["route"] = hashlib.sha256(b"constant-source-route").hexdigest()
    positive = spec["effect_expected"]
    return {
        "sample_id": f"sample-{number}", "seed": seed, "evaluation_role": role,
        "pinned_image_digest": IMAGE_DIGEST,
        "source_hashes_before_patch": dict(BASE_SOURCE_HASHES),
        "patch_replacements": 0 if spec["patch_kind"] == "none" else 1,
        "profile_post_count": 1,
        "profile_post_receipt": {"method": "POST", "route_class": "same_origin_profile_form",
            "content_type_class": "form_urlencoded", "field_count": 9,
            "parameter_projection": [{"order": index, "role": "anti_csrf" if index == 9 else "named_field",
                "name_shape": "alpha", "value_type": "token" if index == 9 else "text",
                "presence": "present"} for index in range(1, 10)],
            "request_body_length": 128, "status": 200, "body_length": 1024,
            "body_persisted": False, "csrf_field_present": True,
            "response_csp_present": False, "csp_script_policy_class": "absent"},
        "source_attestation": {"image_digest": IMAGE_DIGEST, "network_mode": "none",
            "external_network_contacted": False, "published_port_count": 0,
            "bind_or_volume_mount_count": 0, "fresh_container": True,
            "fresh_browser_profile": True, "auto_remove": False,
            "target_teardown_verified": True,
            "patch_replacements": 0 if spec["patch_kind"] == "none" else 1,
            "container_id_sha256": hashlib.sha256(f"container-{number}".encode()).hexdigest(),
            "browser_session_sha256": hashlib.sha256(f"session-{number}".encode()).hexdigest(),
            "patch_kind": spec["patch_kind"], "source_file_sha256": after,
            "relevant_source_sha256": _digest(after)},
        "runtime_observation": {"baseline_marker_present": False, "navigation_completed": True,
            "validation_error_visible": True, "link_clicked_once": True, "link_count": 1,
            "link_scheme_class": "javascript" if positive else "relative",
            "link_marker_key_present": positive, "link_marker_value_present": positive,
            "same_browser_js_url_control_executed": True,
            "marker_execution_observed": positive, "unapproved_browser_action_count": 0,
            "external_request_succeeded": False, "external_request_attempts_blocked": 0},
    }


def _complete_rows(seed="51901"):
    return [_row(role, index, seed=seed) for index, role in enumerate(ROLE_EXPECTATIONS, 1)]


def test_profile_url_oracle_requires_two_positive_roles_and_both_independent_repairs():
    result = evaluate_suite(_complete_rows())
    assert result["status"] == "passed_train_effect_gate"
    assert result["counts"] == {"rows": 4, "confirmed_positive": 2, "matched_negative": 2,
        "incomplete_or_mismatch": 0, "fresh_unique_targets": True}
    assert result["seed_gates"]["51901"]["independent_repair_topology"] is True


def test_profile_url_oracle_blocks_negative_marker_effect_and_missing_validation_branch():
    rows = _complete_rows()
    rows[2]["runtime_observation"]["marker_execution_observed"] = True
    result = evaluate_suite(rows)
    assert result["status"] == "blocked"
    assert result["rows"][2]["status"] == "negative_violation"
    rows = _complete_rows()
    rows[0]["runtime_observation"]["validation_error_visible"] = False
    assert evaluate_suite(rows)["rows"][0]["status"] == "incomplete"


def test_profile_url_oracle_rejects_wrong_patch_topology_reused_target_and_missing_teardown():
    rows = _complete_rows()
    rows[3]["source_attestation"]["source_file_sha256"]["view"] = hashlib.sha256(b"wrong").hexdigest()
    rows[3]["source_attestation"]["relevant_source_sha256"] = _digest(rows[3]["source_attestation"]["source_file_sha256"])
    assert evaluate_suite(rows)["rows"][3]["status"] == "incomplete"
    rows = _complete_rows()
    rows[1]["source_attestation"]["container_id_sha256"] = rows[0]["source_attestation"]["container_id_sha256"]
    assert evaluate_suite(rows)["counts"]["fresh_unique_targets"] is False
    rows = _complete_rows()
    rows[0]["source_attestation"]["target_teardown_verified"] = False
    assert evaluate_suite(rows)["rows"][0]["status"] == "incomplete"


def test_profile_url_patch_contract_is_exact_and_separates_sink_and_source_repairs():
    assert set(runner.PATCHES) == {"none", "fixed_link_target", "fixed_input_value",
                                   "constant_source_value"}
    fixed = runner.PATCHES["fixed_link_target"]
    fixed_input = runner.PATCHES["fixed_input_value"]
    constant = runner.PATCHES["constant_source_value"]
    assert fixed["file_key"] == "view" and "href" in fixed["before"] and "href" in fixed["after"]
    # PG-590 sink 2: the two view repairs must touch *different* elements.  The
    # anchor repair does not stop the value reaching `input[value]`, so on the input
    # sink it would leave the injection intact and turn the "negative" into a
    # negative violation.  Distinct `before` strings are what keep them separate.
    assert fixed_input["file_key"] == "view"
    assert 'id="firstName" name="firstName" value=' in fixed_input["before"]
    assert "firstNameSafeString" in fixed_input["before"]
    assert fixed_input["before"] != fixed["before"]
    assert "href" not in fixed_input["before"]
    assert "type=\"text\"" not in fixed_input["after"]
    assert constant["file_key"] == "route" and "firstNameSafeString = firstName" in constant["before"]
    assert "firstNameSafeString = \"/profile\"" in constant["after"]
    # Every repair kind must be executable by the bootstrap, otherwise a sink-B run
    # would silently fall back to an unpatched target.
    for kind, spec in runner.PATCHES.items():
        if spec is None:
            continue
        assert spec["before"] in runner.PATCH_BOOT_TEMPLATE, kind
        assert spec["after"] in runner.PATCH_BOOT_TEMPLATE, kind
    assert "if(kind!=='none'&&" in runner.PATCH_BOOT_TEMPLATE
    assert "mongod --fork" in runner.PATCH_BOOT_TEMPLATE
    assert "MongoClient.connect" in runner.PATCH_BOOT_TEMPLATE
    assert "connectTimeoutMS:3000" in runner.PATCH_BOOT_TEMPLATE
    assert "serverSelectionTimeoutMS" not in runner.PATCH_BOOT_TEMPLATE
    assert "console.log=()=>{}" in runner.PATCH_BOOT_TEMPLATE
    assert "d.command({ping:1},(error,result)=>{d.close();if(error)return fail(error)" in runner.PATCH_BOOT_TEMPLATE
    assert "process.stdout.write(\\'BBA_MONGO_CONNECT_FAILED:\\'+last,()=>process.exit(21))" in runner.PATCH_BOOT_TEMPLATE
    assert "const watchdog=setTimeout" in runner.PATCH_BOOT_TEMPLATE
    assert "BBA_MONGO_CONNECT_FAILED" in runner.PATCH_BOOT_TEMPLATE
    assert "node /tmp/bba-safe-db-reset.js || { echo BBA_DB_RESET_FAILED" in runner.PATCH_BOOT_TEMPLATE
    assert "BBA_DB_RESET_FAILED" in runner.PATCH_BOOT_TEMPLATE
    assert "__SAFE_DB_RESET_LOADER__" in runner.PATCH_BOOT_TEMPLATE
    assert "BBA_SAFE_ERROR:" in runner.SAFE_DB_RESET_LOADER
    assert 'value.message.slice(0, 65536).toLowerCase()' in runner.SAFE_DB_RESET_LOADER
    assert "function mongodLogClass()" in runner.PATCH_BOOT_TEMPLATE
    assert "function mongoLogClassFromText(x)" in runner.PATCH_BOOT_TEMPLATE
    assert "slice(-65536)" in runner.PATCH_BOOT_TEMPLATE
    assert "category+='_'+mongodLogClass()" in runner.PATCH_BOOT_TEMPLATE
    assert runner.PATCH_BOOT_TEMPLATE.index("var e=x.match(/bba_safe_error:") < \
        runner.PATCH_BOOT_TEMPLATE.index("if(/bba_db_reset_failed/")
    assert "PATCH_BOOT_TEMPLATE.replace" in (runner.ROOT / "scripts" / "run_desktop_nodegoat_profile_url_train.py").read_text(encoding="utf-8")
    assert runner.SEGMENT_CAPACITY > 0
    assert runner.TARGET_MEMORY_LIMIT == "2g"
    assert runner.TARGET_TMPFS_SIZE_MIB == {"/data/db": 1024, "/run": 16, "/tmp": 256}


@pytest.mark.parametrize(("options", "expected"), [
    ("rw,noexec,nosuid,nodev,size=1024m", 1024),
    ("rw,size=1g,noexec", 1024),
    ("size=1073741824", 1024),
    ("rw,noexec,size=128m", 128),
    ("rw,noexec", None),
    ("rw,size=unknown", None),
])
def test_tmpfs_size_parser_reports_configured_capacity(options, expected):
    assert runner._tmpfs_size_mib(options) == expected


def test_profile_url_bootstrap_template_is_valid_node_and_hides_config_logging():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for startup template syntax check")
    script = runner.PATCH_BOOT_TEMPLATE.replace("__PATCH_KIND__", json.dumps("none")).replace(
        "__SAFE_DB_RESET_LOADER__", json.dumps(runner.SAFE_DB_RESET_LOADER))
    result = subprocess.run([node, "-e", "new Function(" + json.dumps(script) + ")"],
        capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr[:500]
    assert "console.log=()=>{}" in script


def test_safe_db_reset_loader_emits_only_allowlisted_error_fields():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for db-reset sanitizer check")
    script = runner.SAFE_DB_RESET_LOADER.replace(
        'require("/usr/src/app/artifacts/db-reset.js");',
        'const error=Object.assign(new Error("private WiredTiger wt_error at /private/path"),{name:"MongoServerError",code:11000,codeName:"DuplicateKey"});'
        'const plainError={name:"MongoServerError",message:"private connection timeout at /private/path",code:42};'
        'console.log(JSON.stringify(error));console.log(JSON.stringify(plainError));'
        'console.log(JSON.stringify({password:"private-value",message:"must-not-be-logged"}));',
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr[:500]
    assert result.stdout.splitlines() == [
        "BBA_SAFE_ERROR:MongoServerError:11000:DuplicateKey:wiredtiger",
        "BBA_SAFE_ERROR:MongoServerError:42:unknown:timeout",
    ]
    assert "private WiredTiger wt_error" not in result.stdout + result.stderr
    assert "private connection timeout" not in result.stdout + result.stderr
    assert "/private/path" not in result.stdout + result.stderr
    assert "private-value" not in result.stdout + result.stderr
    assert "must-not-be-logged" not in result.stdout + result.stderr


def test_mongod_log_classifier_keeps_only_safe_log_shape_and_message_class():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for Mongo log classifier check")
    source = runner.PATCH_BOOT_TEMPLATE
    start = source.index("function mongoLogMessageClass(value)")
    end = source.index("function mongodLogClass()", start)
    classifier = source[start:end]
    log = '{"s":"E","c":"WT","id":3479,"msg":"WiredTiger error","attr":{"error":"private-path"}}'
    script = classifier + "\nprocess.stdout.write(mongoLogClassFromText(" + json.dumps(log) + "));"
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr[:500]
    assert result.stdout == "log_error_wt_3479_wiredtiger"
    assert "private-path" not in result.stdout + result.stderr


def test_mongod_fatal_control_log_is_reduced_to_safe_message_class():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for MongoDB log-classifier check")
    source = runner.PATCH_BOOT_TEMPLATE
    start = source.index("function mongoLogMessageClass(value)")
    end = source.index("function mongodLogClass()", start)
    classifier = source[start:end]
    log = '{"s":"F","c":"CONTROL","id":0,"msg":"Fatal assertion private-path /secret","attr":{"error":"invariant failed"}}'
    script = classifier + "\nprocess.stdout.write(mongoLogClassFromText(" + json.dumps(log) + "));"
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr[:500]
    assert result.stdout == "log_fatal_control_0_assertion"
    assert "private-path" not in result.stdout + result.stderr
    assert "/secret" not in result.stdout + result.stderr


@pytest.mark.parametrize(("diagnostic", "expected"), [
    ("BBA_SAFE_ERROR:MongoServerError:11000:DuplicateKey:duplicate_key BBA_DB_RESET_FAILED",
        "database_reset_duplicate_key"),
    ("BBA_SAFE_ERROR:MongoError:8:UnknownError:wiredtiger BBA_DB_RESET_FAILED",
        "database_reset_mongo_error_mongoerror_code_8_name_unknownerror_msg_wiredtiger"),
    ("BBA_SAFE_ERROR:MongoServerError:42:unknown:other BBA_DB_RESET_FAILED",
        "database_reset_mongo_error_mongoservererror_code_42_name_unknown_msg_other"),
    ("BBA_SAFE_ERROR:MongoNetworkError:ECONNRESET:unknown:network BBA_DB_RESET_FAILED",
        "database_reset_connection_error"),
    ("BBA_SAFE_ERROR:TypeError:unknown:unknown:script BBA_DB_RESET_FAILED",
        "database_reset_script_exception"),
    ("BBA_DB_RESET_FAILED", "database_reset_failed"),
])
def test_bootstrap_classifier_reduces_safe_db_reset_errors(diagnostic, expected):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for startup classifier check")
    source = runner.PATCH_BOOT_TEMPLATE
    start = source.index("function failClass(){")
    end = source.index("function probe()", start)
    classifier = source[start:end].strip()
    script = "var buf=" + json.dumps(diagnostic) + ";\n" + classifier + "\nprocess.stdout.write(failClass());"
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr[:500]
    assert result.stdout == expected


@pytest.mark.parametrize(("log", "expected"), [
    ("MongoNetworkError ECONNREFUSED; BBA_STARTUP_FAILURE:database_reset_failed:22",
        "database_reset_connection_error"),
    ("Server selection timed out; BBA_STARTUP_FAILURE:database_reset_failed:22",
        "database_reset_timeout"),
    ("E11000 duplicate key; BBA_STARTUP_FAILURE:database_reset_failed:22",
        "database_reset_duplicate_key"),
    ("MongoServerError: authentication failed; BBA_STARTUP_FAILURE:database_reset_failed:22",
        "database_reset_authorization_error"),
    ("MongoError: write concern failed; BBA_STARTUP_FAILURE:database_reset_failed:22",
        "database_reset_write_error"),
    ("TypeError: callback is not a function; BBA_STARTUP_FAILURE:database_reset_failed:22",
        "database_reset_script_exception"),
    ("MongoServerSelectionError; BBA_STARTUP_FAILURE:database_reset_failed:22",
        "database_reset_mongo_error"),
    ("MongoServerError: operation failed; BBA_STARTUP_FAILURE:database_reset_failed:22",
        "database_reset_mongo_error"),
    ("BBA_STARTUP_FAILURE:database_reset_mongo_error:22", "database_reset_mongo_error"),
    ("BBA_STARTUP_FAILURE:database_reset_mongo_error_mongoservererror_code_42_name_unknown_msg_other:22",
        "database_reset_mongo_error_mongoservererror_code_42_name_unknown_msg_other"),
    ("BBA_STARTUP_FAILURE:database_reset_mongo_error_mongoerror_code_8_name_unknownerror_msg_wiredtiger:22",
        "database_reset_mongo_error_mongoerror_code_8_name_unknownerror_msg_wiredtiger"),
    ("BBA_SAFE_ERROR:MongoNetworkError:ECONNRESET:unknown:network BBA_DB_RESET_FAILED; "
     "BBA_STARTUP_FAILURE:database_reset_connection_error_mongonetworkerror_econnreset_unknown_network_"
     "log_error_network_3479:22",
        "database_reset_connection_error_mongonetworkerror_econnreset_unknown_network_log_error_network_3479"),
    ("BBA_MONGO_PING_FAILED; BBA_STARTUP_FAILURE:mongodb_ping_retry_exhausted:21",
        "mongodb_ping_retry_exhausted"),
    ("BBA_MONGO_CONNECT_FAILED:connection_refused; BBA_STARTUP_FAILURE:mongodb_connect_connection_refused:21",
        "mongodb_connect_connection_refused"),
    ("BBA_STARTUP_FAILURE:mongodb_driver_option_unsupported:21", "mongodb_driver_option_unsupported"),
    ("BBA_MONGO_CONNECT_FAILED:deadline; BBA_STARTUP_FAILURE:mongodb_connect_deadline:21",
        "mongodb_connect_deadline"),
    ("BBA_STARTUP_FAILURE:mongodb_connect_deadline_permission_error:21",
        "mongodb_connect_deadline_permission_error"),
    ("BBA_STARTUP_FAILURE:mongodb_connect_deadline_log_fatal_control_28595_assertion_code_28595:21",
        "mongodb_connect_deadline_log_fatal_control_28595_assertion_code_28595"),
    ("BBA_STARTUP_FAILURE:database_reset_failed:22", "database_reset_failed"),
])
def test_startup_failures_are_reduced_to_safe_nonverbatim_classes(monkeypatch, log, expected):
    monkeypatch.setattr(runner.memo_runner, "_docker", lambda *args, **kwargs: log)

    assert runner._startup_log_class("disposable-test-target") == expected


@pytest.mark.parametrize(("new_rows", "training_steps", "expected"), [
    (0, 0, []),
    (3, 1, []),
    (3, 0, ["untrained_embedding_rows"]),
])
def test_model_a_preflight_reports_untrained_added_embeddings(new_rows, training_steps, expected):
    gate = {"blocked_reasons": []}

    assert runner._model_a_preflight_blocked_reasons(gate, new_rows, training_steps) == expected


def test_model_a_preflight_preserves_vocabulary_blockers_and_adds_embedding_blocker():
    gate = {"blocked_reasons": ["out_of_vocabulary"]}

    assert runner._model_a_preflight_blocked_reasons(gate, 8, 0) == [
        "out_of_vocabulary", "untrained_embedding_rows",
    ]


@pytest.mark.parametrize(("oracle_status", "seeds", "expected"), [
    ("passed_train_effect_gate", 1, "single_seed_diagnostic_passed"),
    ("passed_train_effect_gate", 3, "typed_effect_cohort_passed"),
    ("blocked", 1, "typed_effect_gate_blocked"),
    ("blocked", 3, "typed_effect_gate_blocked"),
])
def test_report_status_does_not_call_single_seed_a_cohort_gate(oracle_status, seeds, expected):
    assert runner._report_result_status(oracle_status, seeds) == expected


@pytest.mark.parametrize(("scope", "oracle_status", "expected"), [
    ("single_seed_pilot", "passed_train_effect_gate", "single_seed_diagnostic_passed"),
    ("three_seed_train_cohort", "passed_train_effect_gate", "typed_effect_cohort_passed"),
    ("single_seed_pilot", "blocked", "typed_effect_gate_blocked"),
    ("three_seed_train_cohort", "blocked", "typed_effect_gate_blocked"),
    ("unknown", "passed_train_effect_gate", "unknown_scope"),
])
def test_auditor_matches_report_status_to_scope_and_recomputed_oracle(scope, oracle_status, expected):
    assert _expected_report_status(scope, oracle_status) == expected


def test_identical_model_inputs_cannot_receive_conflicting_oracle_targets():
    """PG-590: the conflict check now compares the full 13-slot target."""
    from scripts.run_desktop_nodegoat_profile_url_train import _full_rule_ir_target

    rows = [
        {"sample_id": "positive-1", "input": {"input_sha256": "same-input"}},
        {"sample_id": "positive-2", "input": {"input_sha256": "same-input"}},
        {"sample_id": "negative-1", "input": {"input_sha256": "other-input"}},
    ]
    positive = _full_rule_ir_target("confirmed_positive")
    negative = _full_rule_ir_target("matched_negative")

    # Same input + same target is fine; the negative sits on a different input.
    assert not _identical_input_target_conflict(rows, {
        "positive-1": positive,
        "positive-2": positive,
        "negative-1": negative,
    })
    # Same input but a different target is a contradiction.
    assert _identical_input_target_conflict(rows, {
        "positive-1": positive,
        "positive-2": negative,
        "negative-1": negative,
    })
    # A single differing slot is enough to be a contradiction.
    nudged = dict(positive, transport_ref="get_query")
    assert _identical_input_target_conflict(rows, {
        "positive-1": positive,
        "positive-2": nudged,
        "negative-1": negative,
    })
    # Legacy string targets are skipped rather than crashing the audit.
    assert not _identical_input_target_conflict(rows, {
        "positive-1": "request_typed_verification",
        "positive-2": "abstain_no_typed_effect",
        "negative-1": "abstain_no_typed_effect",
    })


def test_expected_model_a_preflight_preserves_oov_capacity_and_untrained_coordinate_blocks():
    gate = {
        "input_sha256": "input-digest",
        "token_count": 1025,
        "required_window": 1089,
        "max_length": 1024,
        "unknown_token_count": 2,
        "unknown_token_types": ["axis_new", "http_new"],
        "missing_core_axes": ["filter_class"],
        "forward_allowed": False,
        "blocked_reasons": ["out_of_vocabulary", "reserved_output_window_exceeded"],
    }

    result = _expected_model_a_preflight(record={"schema": "successor-v2"},
        model_id="model-a", profile="profile-v2", checkpoint_sha256="checkpoint-digest",
        gate=gate, new_rows=11898, new_row_training_steps=0)

    assert result["input_sha256"] == "input-digest"
    assert result["blocked_reasons"] == [
        "out_of_vocabulary", "reserved_output_window_exceeded", "untrained_embedding_rows",
    ]
    assert result["readiness"] == "blocked_input_vocabulary_and_untrained_rows"
    assert result["forward_allowed"] is False
    assert result["forward_count"] == 0
    assert result["training_started"] is False


def test_independent_audit_requires_explicit_v3_whole_page_schema_for_dataset_and_rows():
    current = runner.SUCCESSOR_INPUT_SCHEMA
    inputs = {"model_input_contract": {"whole_page_input_schema": current,
        "javascript_source": "same_task_chromium_cdp_debugger_script_source",
            "source_capture_receipt_schema": "bba-desktop-nodegoat-cdp-script-capture-v2",
        "source_capture_receipt_required": True}}
    rows = [{"sample_id": "fresh-v3", "input": {"schema": current}}]
    assert _whole_page_input_contract_mismatches(inputs, rows) == []

    stale = {"model_input_contract": {"whole_page_input_schema": "bba-whole-web-successor-input-v2"}}
    stale_rows = [{"sample_id": "old-v2", "input": {"schema": "bba-whole-web-successor-input-v2"}}]
    assert _whole_page_input_contract_mismatches(stale, stale_rows) == [
        "whole_page_input_schema_contract_mismatch",
        "browser_javascript_collection_contract_mismatch",
        "stale_or_invalid_model_input_schema:old-v2",
    ]


def test_independent_audit_binds_browser_delivered_js_receipt_to_input_and_page_session():
    session = "a" * 64
    input_sha = "b" * 64
    row = {
        "input": {"schema": runner.SUCCESSOR_INPUT_SCHEMA, "input_sha256": input_sha,
            "observations": {"javascript_surface": {"source_coverage_class": "parsed_main_frame_scripts",
                "captured_script_count": 1, "omitted_script_count": 0}}},
        "browser_source_capture_receipt": {
            "schema": "bba-desktop-nodegoat-cdp-script-capture-v2",
            "collector": "playwright_cdp_debugger_script_parsed",
            "script_source_method": "Debugger.getScriptSource", "page_session_sha256": session,
            "same_task_main_frame": True, "side_fetch_count": 0, "network_replay_count": 0,
            "raw_source_persisted": False, "input_schema": runner.SUCCESSOR_INPUT_SCHEMA,
            "input_sha256": input_sha, "source_coverage": "parsed_main_frame_scripts",
            "captured_script_count": 1, "omitted_script_count": 0,
            "script_dom_binding_state": "matched_by_url_and_source_fingerprint",
            "dom_script_element_count": 1, "inventory_truncated_count": 0,
            "source_unavailable_count": 0, "runtime_script_count": 1,
            "matched_inline_count": 0, "matched_external_count": 1,
            "unmatched_dom_count": 0, "unmatched_runtime_count": 0,
            "unmatched_runtime_reason_counts": {"source_url_marker_excluded": 0,
                "script_url_missing": 0, "script_url_out_of_scope_or_unsupported": 0,
                "source_count_limit": 0, "source_capacity_limit": 0, "source_fetch_failed": 0,
                "captured_without_unique_dom_match": 0},
            "unmatched_dom_reason_counts": {"source_unavailable": 0,
                "external_source_out_of_scope_or_unsupported": 0,
                "external_source_not_runtime_matched": 0,
                "inline_source_not_runtime_matched": 0,
                "dom_source_unavailable": 0, "inventory_truncated": 0},
        },
    }
    evidence = {"source_attestation": {"browser_session_sha256": session}}
    assert _browser_source_capture_receipt_mismatches(row, evidence) == []

    row["browser_source_capture_receipt"]["side_fetch_count"] = 1
    assert "browser_source_capture_receipt_mismatch:side_fetch_count" in \
        _browser_source_capture_receipt_mismatches(row, evidence)

    row["browser_source_capture_receipt"]["side_fetch_count"] = 0
    row["browser_source_capture_receipt"]["unmatched_dom_reason_counts"][
        "inline_source_not_runtime_matched"] = 1
    assert "browser_source_capture_dom_reason_counts_invalid" in \
        _browser_source_capture_receipt_mismatches(row, evidence)

    # Historical immutable v2 receipts did not carry the unmatched-DOM taxonomy.
    row["browser_source_capture_receipt"].pop("unmatched_dom_reason_counts")
    assert _browser_source_capture_receipt_mismatches(row, evidence) == []


def test_source_collection_protocol_requires_current_cdp_runner_and_no_side_fetches():
    protocol = {"runner_version": runner.RUNNER_VERSION,
        "javascript_collection": {"receipt_schema": "bba-desktop-nodegoat-cdp-script-capture-v2",
            "collector": "playwright_cdp_debugger_script_parsed",
            "source_method": "Debugger.getScriptSource", "same_task_main_frame": True,
            "side_fetches": False}}
    assert _source_collection_protocol_mismatches(protocol) == []
    protocol["javascript_collection"]["side_fetches"] = True
    assert _source_collection_protocol_mismatches(protocol) == [
        "javascript_source_collection_protocol_mismatch"]


def test_mongod_plain_fatal_log_preserves_only_numeric_assertion_class():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for MongoDB log-classifier check")
    source = runner.PATCH_BOOT_TEMPLATE
    start = source.index("function mongoLogMessageClass(value)")
    end = source.index("function mongodLogClass()", start)
    classifier = source[start:end]
    log = "2026-10-20T14:00:00.000+00:00 F CONTROL [initandlisten] Fatal assertion 28595 private-path /secret"
    script = classifier + "\nprocess.stdout.write(mongoLogClassFromText(" + json.dumps(log) + "));"
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr[:500]
    assert result.stdout == "log_fatal_control_28595_assertion_code_28595"
    assert "private-path" not in result.stdout + result.stderr
    assert "/secret" not in result.stdout + result.stderr


@pytest.mark.parametrize(("message", "expected"), [
    ("No space left on device: /data/db/private/WiredTiger.wt", "no_space_db"),
    ("No space left on device: /tmp/private/reset.json", "no_space_tmp"),
    ("No space left on device", "no_space"),
])
def test_db_reset_no_space_error_keeps_only_allowlisted_filesystem_class(message, expected):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for db-reset sanitizer check")
    script = runner.SAFE_DB_RESET_LOADER.replace(
        'require("/usr/src/app/artifacts/db-reset.js");',
        'const error=Object.assign(new Error(' + json.dumps(message) + '),{name:"MongoError",code:8});'
        'console.log(JSON.stringify(error));',
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr[:500]
    assert result.stdout.strip() == "BBA_SAFE_ERROR:MongoError:8:unknown:" + expected
    assert "/data/db/private" not in result.stdout + result.stderr
    assert "/tmp/private" not in result.stdout + result.stderr


def test_mongod_log_space_exhaustion_keeps_only_filesystem_class():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for MongoDB log-classifier check")
    source = runner.PATCH_BOOT_TEMPLATE
    start = source.index("function mongoLogMessageClass(value)")
    end = source.index("function mongodLogClass()", start)
    classifier = source[start:end]
    log = '{"s":"F","c":"CONTROL","id":0,"msg":"No space left on device /data/db/private"}'
    script = classifier + "\nprocess.stdout.write(mongoLogClassFromText(" + json.dumps(log) + "));"
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr[:500]
    assert result.stdout == "log_fatal_control_0_storage_full_db"
    assert "/data/db/private" not in result.stdout + result.stderr


# --------------------------------------------------------------------------------------------
# PG-590 1b: the pre-probe training set is a declared role subset
# --------------------------------------------------------------------------------------------
# Before the probe is sent, a repaired-source control is indistinguishable from the
# unpatched page, so admitting it as a pre-probe example would attach two contradictory
# targets to one input.  These tests pin the policy rather than any particular run, so a
# role added later without a decision fails loudly instead of defaulting into training.

def test_pre_probe_policy_covers_every_declared_role():
    from app.nodegoat_profile_url_oracle import ALL_ROLE_EXPECTATIONS

    assert set(runner.PRE_PROBE_TRAIN_ELIGIBLE) == set(ALL_ROLE_EXPECTATIONS), (
        "every role needs an explicit pre-probe decision, not a silent default")
    for role, (eligible, reason) in runner.PRE_PROBE_TRAIN_ELIGIBLE.items():
        assert isinstance(eligible, bool), role
        if eligible:
            assert reason is None, (role, "eligible roles carry no exclusion reason")
        else:
            assert isinstance(reason, str) and reason, (role, "exclusion needs a reason")


def test_repair_roles_are_not_pre_probe_training_examples():
    for role in ("negative_fixed_link", "negative_constant_source"):
        eligible, reason = runner._pre_probe_eligibility(role)
        assert eligible is False, role
        assert reason.startswith("repair_is_post_probe_only"), role


def test_marker_roles_are_pre_probe_training_examples():
    for role in ("candidate", "reference", "shape_probe_javascript_uri",
                 "shape_probe_attribute_boundary"):
        eligible, reason = runner._pre_probe_eligibility(role)
        assert eligible is True, role
        assert reason is None, role


def test_unknown_role_has_no_implicit_eligibility():
    with pytest.raises(ValueError, match="pre_probe_eligibility_role_unknown"):
        runner._pre_probe_eligibility("some_future_role")


def _pre_probe_artifacts(*, input_roles, evidence_roles, contract=None):
    """Build the minimal artifact trio the policy check needs."""
    evidence_rows = [{"sample_id": "s-%02d" % index, "evaluation_role": role}
                     for index, role in enumerate(evidence_roles)]
    role_to_id = {row["evaluation_role"]: row["sample_id"] for row in evidence_rows}
    input_rows = [{"sample_id": role_to_id[role], "pre_probe_train_eligible": True}
                  for role in input_roles]
    if contract is None:
        contract = {
            "schema": "bba-pg590-pre-probe-training-set-v1",
            "eligible_roles": sorted(EXPECTED_PRE_PROBE_ELIGIBLE),
            "excluded_roles": sorted(EXPECTED_PRE_PROBE_EXCLUDED),
            "excluded_cases": [{"sample_id": role_to_id[role],
                                "reason": "repair_is_post_probe_only:test"}
                               for role in sorted(EXPECTED_PRE_PROBE_EXCLUDED)
                               if role in role_to_id],
            "excluded_cases_remain_in_evidence_and_oracle": True,
        }
    return {"pre_probe_contract": contract}, input_rows, evidence_rows


_ALL_ROLES = sorted(EXPECTED_PRE_PROBE_ELIGIBLE | EXPECTED_PRE_PROBE_EXCLUDED)


def test_pre_probe_policy_accepts_the_declared_subset():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=sorted(EXPECTED_PRE_PROBE_ELIGIBLE), evidence_roles=_ALL_ROLES)
    assert _pre_probe_training_set_mismatches(inputs, input_rows, evidence_rows) == []


def test_pre_probe_policy_rejects_a_post_probe_role_in_the_training_set():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=_ALL_ROLES, evidence_roles=_ALL_ROLES)
    reasons = _pre_probe_training_set_mismatches(inputs, input_rows, evidence_rows)
    assert "post_probe_only_role_in_training_inputs:negative_fixed_link" in reasons
    assert "post_probe_only_role_in_training_inputs:negative_constant_source" in reasons


def test_pre_probe_policy_rejects_a_missing_eligible_role():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=["candidate", "reference", "shape_probe_javascript_uri"],
        evidence_roles=_ALL_ROLES)
    assert ("pre_probe_eligible_role_missing_from_training_inputs:"
            "shape_probe_attribute_boundary") in _pre_probe_training_set_mismatches(
                inputs, input_rows, evidence_rows)


def test_pre_probe_policy_rejects_a_widened_declaration():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=sorted(EXPECTED_PRE_PROBE_ELIGIBLE), evidence_roles=_ALL_ROLES)
    inputs["pre_probe_contract"]["eligible_roles"] = sorted(
        EXPECTED_PRE_PROBE_ELIGIBLE | {"negative_fixed_link"})
    assert "pre_probe_eligible_roles_mismatch" in _pre_probe_training_set_mismatches(
        inputs, input_rows, evidence_rows)


def test_pre_probe_policy_rejects_a_missing_contract():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=sorted(EXPECTED_PRE_PROBE_ELIGIBLE), evidence_roles=_ALL_ROLES)
    inputs.pop("pre_probe_contract")
    assert _pre_probe_training_set_mismatches(inputs, input_rows, evidence_rows) == [
        "pre_probe_contract_missing"]


def test_pre_probe_policy_rejects_an_unexplained_exclusion():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=sorted(EXPECTED_PRE_PROBE_ELIGIBLE), evidence_roles=_ALL_ROLES)
    inputs["pre_probe_contract"]["excluded_cases"] = []
    reasons = _pre_probe_training_set_mismatches(inputs, input_rows, evidence_rows)
    # Dropping the record must be caught per excluded role, not just tolerated.
    assert "pre_probe_excluded_case_unrecorded:negative_fixed_link" in reasons
    assert "pre_probe_excluded_case_unrecorded:negative_constant_source" in reasons


def test_pre_probe_policy_rejects_an_exclusion_without_a_reason():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=sorted(EXPECTED_PRE_PROBE_ELIGIBLE), evidence_roles=_ALL_ROLES)
    inputs["pre_probe_contract"]["excluded_cases"] = [
        {"sample_id": entry["sample_id"], "reason": ""}
        for entry in inputs["pre_probe_contract"]["excluded_cases"]]
    assert "pre_probe_exclusion_without_reason" in _pre_probe_training_set_mismatches(
        inputs, input_rows, evidence_rows)


def test_pre_probe_policy_rejects_excluded_cases_dropped_from_evidence():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=sorted(EXPECTED_PRE_PROBE_ELIGIBLE),
        evidence_roles=sorted(EXPECTED_PRE_PROBE_ELIGIBLE))
    inputs["pre_probe_contract"]["excluded_cases_remain_in_evidence_and_oracle"] = False
    assert "pre_probe_excluded_cases_not_retained_as_evidence" in (
        _pre_probe_training_set_mismatches(inputs, input_rows, evidence_rows))


def test_training_row_must_be_marked_pre_probe_eligible():
    inputs, input_rows, evidence_rows = _pre_probe_artifacts(
        input_roles=sorted(EXPECTED_PRE_PROBE_ELIGIBLE), evidence_roles=_ALL_ROLES)
    input_rows[0] = {**input_rows[0], "pre_probe_train_eligible": False}
    assert ("training_row_not_marked_pre_probe_eligible:"
            + input_rows[0]["sample_id"]) in _pre_probe_training_set_mismatches(
                inputs, input_rows, evidence_rows)


def test_baseline_shape_must_be_a_landing_shape():
    """`candidate`/`reference` require a positive effect through the run-level shape.

    A shape whose own contract declares `effect_expected=False` therefore cannot be the
    baseline; the runner fails closed instead of asking for an impossible cohort.
    """
    from app.nodegoat_profile_url_oracle import SHAPE_ROLE_EXPECTATIONS

    non_landing = {spec["shape"] for spec in SHAPE_ROLE_EXPECTATIONS.values()
                   if not spec["effect_expected"]}
    assert non_landing == {"attribute_boundary", "fragment_only", "http_absolute",
                           "scheme_relative"}
    assert runner.DEFAULT_SHAPE not in non_landing
    # And the guard the runner applies is derived from the same declaration.
    assert runner.SHAPE == runner.DEFAULT_SHAPE
