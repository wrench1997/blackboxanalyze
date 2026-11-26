import hashlib
import http.client
import json
import shutil
import subprocess
import threading
from copy import deepcopy
from urllib.parse import urlencode

import pytest

from app.desktop_nodegoat_train_bridge import (
    NODE_BRIDGE,
    NodeGoatTrainRelay,
    _parse_form,
    safe_page_path,
    safe_target_get_path,
)
from app.nodegoat_typed_train_oracle import ROLE_EXPECTATIONS, evaluate_suite
from app.pg331_web_tokenizer import build_vocabulary, encode_strict, tokenize_web_observation
from app.browser_source_analysis import _validate_navigation_projection
from scripts.audit_desktop_nodegoat_typed_train import _not_observed, _observed, _projection_mismatches


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _oracle_row(role, sample_no, *, seed="41801", marker=None):
    baseline = {"route": _sha("baseline route"), "view": _sha("baseline view")}
    hashes = dict(baseline)
    if role == "negative_escape":
        hashes["view"] = _sha("escaped view")
    elif role == "negative_constant":
        hashes["route"] = _sha("constant route")
    expected = ROLE_EXPECTATIONS[role]
    if marker is None:
        marker = expected["effect_expected"]
    container = _sha(f"container-{seed}-{role}-{sample_no}")
    session = _sha(f"session-{seed}-{role}-{sample_no}")
    return {
        "sample_id": f"sample-{seed}-{role}-{sample_no}",
        "seed": seed,
        "evaluation_role": role,
        "pinned_image_digest": _sha("pinned-image"),
        "patch_replacements": 0 if expected["patch_kind"] == "none" else 1,
        "memo_post_count": 1,
        "source_attestation": {
            "image_digest": _sha("pinned-image"),
            "network_mode": "none",
            "external_network_contacted": False,
            "published_port_count": 0,
            "bind_or_volume_mount_count": 0,
            "fresh_container": True,
            "fresh_browser_profile": True,
            "auto_remove": False,
            "container_id_sha256": container,
            "browser_session_sha256": session,
            "patch_kind": expected["patch_kind"],
            "source_file_sha256": hashes,
            "relevant_source_sha256": _canonical_sha(hashes),
        },
        "memo_post_receipt": {
            "method": "POST",
            "route_class": "same_origin_form_action",
            "content_type_class": "form_urlencoded",
            "field_count": 2,
            "request_body_length": 80,
            "body_length": 128,
            "status": 200,
            "body_persisted": False,
        },
        "runtime_observation": {
            "baseline_marker_present": False,
            "navigation_completed": True,
            "unapproved_browser_action_count": 0,
            "external_request_succeeded": False,
            "marker_execution_observed": marker,
            "probe_script_present": expected["effect_expected"],
            "probe_text_visible": False,
            "memo_panel_count": 1,
        },
    }


def _complete_oracle_rows(seed="41801"):
    return [_oracle_row(role, index, seed=seed)
        for index, role in enumerate(ROLE_EXPECTATIONS, start=1)]


def test_safe_target_paths_and_node_bridge_are_loopback_and_route_bounded():
    assert safe_page_path("/") == "/"
    assert safe_page_path("/signup") == "/signup"
    assert safe_page_path("/profile") == "/profile"
    assert safe_page_path("/static/js/app.js") == "/static/js/app.js"
    font_query = "/vendor/theme/font-awesome/fonts/fontawesome-webfont.woff?v=4.7.0"
    assert safe_target_get_path(font_query) == font_query
    assert safe_target_get_path("/memos?v=4.7.0") is None
    assert safe_target_get_path("/vendor/theme/font-awesome/fonts/fontawesome-webfont.ttf?x=1") is None
    assert safe_target_get_path("/vendor/theme/font-awesome/fonts/fontawesome-webfont.woff?v=latest") is None
    for value in (
        "//example.invalid/", "/memos?next=/", "/memos#x", "/reset",
        "/%2e%2e/admin.js", "/static/../admin.js", "/a\\b", "https://example.invalid/",
    ):
        assert safe_page_path(value) is None
    assert "hostname:'127.0.0.1'" in NODE_BRIDGE
    assert "port:4000" in NODE_BRIDGE
    assert "https.request" not in NODE_BRIDGE
    assert "x.method!=='GET'&&x.method!=='POST'" in NODE_BRIDGE
    assert "fontawesome-webfont\\.(woff|ttf)" in NODE_BRIDGE
    assert "p==='/profile'" in NODE_BRIDGE
    assert "'content-security-policy':1" in NODE_BRIDGE


def test_form_parser_rejects_duplicate_unknown_oversized_and_wrong_media_type():
    good = urlencode({"memo": "harmless", "_csrf": "token"}).encode()
    assert _parse_form("/memos", "application/x-www-form-urlencoded", good) == {
        "memo": "harmless", "_csrf": "token"}
    assert _parse_form("/memos", "application/json", good) is None
    assert _parse_form("/memos", "application/x-www-form-urlencoded", b"memo=a&memo=b") is None
    assert _parse_form("/memos", "application/x-www-form-urlencoded", b"memo=x&unknown=y") is None
    assert _parse_form("/memos", "application/x-www-form-urlencoded", b"memo=" + b"a" * 4097) is None
    assert _parse_form("/outside", "application/x-www-form-urlencoded", good) is None

    profile = urlencode({"firstName": "first", "lastName": "last", "ssn": "", "dob": "",
        "address": "", "bankAcc": "", "bankRouting": "invalid", "website": "",
        "_csrf": "token"}).encode()
    assert _parse_form("/profile", "application/x-www-form-urlencoded", profile) == {
        "firstName": "first", "lastName": "last", "ssn": "", "dob": "", "address": "",
        "bankAcc": "", "bankRouting": "invalid", "website": "", "_csrf": "token"}
    assert _parse_form("/profile", "application/x-www-form-urlencoded",
        profile + b"&unknown=x") is None


def test_browser_source_contract_names_a_real_form_submission_navigation():
    projection = {"link_count": 0, "path_segment_count": 0, "path_segment_shape": [],
        "query_key_count": 0, "query_key_shape": [], "form_action_shape": "path_like",
        "navigation_event": "form_submit_result", "links": []}
    # dom is the second parameter because the validator forwards it to _validate_form_inventory
    # when orm_inventory is present.  This projection declares no form inventory (it is a
    # form-submission navigation with zero links), so the value is never read -- pass an empty one.
    # The form-inventory branch itself is covered by the typed-source tests, not here.
    assert _validate_navigation_projection(projection, {}) == projection


def test_loopback_relay_allows_only_one_exact_synthetic_memo_post():
    secret = "<script>window.marker='ephemeral'</script>"

    class StubBridge:
        def request(self, method, path, *, headers, body):
            assert path == "/memos"
            assert method == "POST"
            return {"status": 200, "headers": {"content-type": "text/html"}, "body": b"ok"}

    relay = NodeGoatTrainRelay(expected_memo=secret)
    relay.bridge = StubBridge()
    thread = threading.Thread(target=relay.serve_forever, daemon=True)
    thread.start()
    try:
        body = urlencode({"memo": secret, "_csrf": "ephemeral-token"})
        connection = http.client.HTTPConnection("127.0.0.1", relay.port, timeout=3)
        connection.request("POST", "/memos", body=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        response = connection.getresponse()
        assert response.status == 200
        response.read()
        connection.close()

        receipt = relay.memo_post_receipt
        assert receipt is not None
        assert receipt["body_persisted"] is False
        assert receipt["field_count"] == 2
        assert receipt["request_body_length"] == len(body.encode())
        assert secret not in json.dumps(receipt)
        assert relay.request_counts["POST_memos"] == 1

        connection = http.client.HTTPConnection("127.0.0.1", relay.port, timeout=3)
        connection.request("POST", "/memos", body=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        response = connection.getresponse()
        assert response.status == 403
        response.read()
        connection.close()
        assert relay.request_counts["POST_memos"] == 1

        connection = http.client.HTTPConnection("127.0.0.1", relay.port, timeout=3)
        connection.request("GET", "/memos?next=/")
        response = connection.getresponse()
        assert response.status == 403
        response.read()
        connection.close()
    finally:
        relay.shutdown()
        thread.join(timeout=3)
        relay.server_close()


def test_loopback_relay_allows_only_one_exact_synthetic_profile_post():
    supplied = "javascript:void(window.marker='ephemeral')"
    expected = {"firstName": supplied, "bankRouting": "invalid"}

    class StubBridge:
        def request(self, method, path, *, headers, body):
            assert path == "/profile"
            assert method == "POST"
            return {"status": 200, "headers": {"content-type": "text/html",
                "content-security-policy": "default-src 'self'; script-src 'self'"}, "body": b"ok"}

    relay = NodeGoatTrainRelay(expected_profile=expected)
    relay.bridge = StubBridge()
    thread = threading.Thread(target=relay.serve_forever, daemon=True)
    thread.start()
    form = {"firstName": supplied, "lastName": "BBA", "ssn": "", "dob": "",
        "address": "", "bankAcc": "", "bankRouting": "invalid", "website": "",
        "_csrf": "ephemeral-token"}
    body = urlencode(form)
    try:
        connection = http.client.HTTPConnection("127.0.0.1", relay.port, timeout=3)
        connection.request("POST", "/profile", body=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Security-Policy") == "default-src 'self'; script-src 'self'"
        response.read()
        connection.close()

        receipt = relay.profile_post_receipt
        assert receipt is not None
        assert receipt["route_class"] == "same_origin_profile_form"
        assert receipt["field_count"] == 9
        assert receipt["csrf_field_present"] is True
        assert receipt["body_persisted"] is False
        assert receipt["response_csp_present"] is True
        assert receipt["csp_script_policy_class"] == "script_src_restricted"
        assert receipt["parameter_projection"][0] == {"order": 1, "role": "named_field",
            "name_shape": "alpha", "value_type": "text", "presence": "present"}
        assert receipt["parameter_projection"][-1]["role"] == "anti_csrf"
        assert receipt["request_body_length"] == len(body.encode())
        assert supplied not in json.dumps(receipt)
        assert "firstName" not in json.dumps(receipt) and "bankRouting" not in json.dumps(receipt)
        assert relay.request_counts["POST_profile"] == 1

        connection = http.client.HTTPConnection("127.0.0.1", relay.port, timeout=3)
        connection.request("POST", "/profile", body=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        response = connection.getresponse()
        assert response.status == 403
        response.read()
        connection.close()
        assert relay.request_counts["POST_profile"] == 1
    finally:
        relay.shutdown()
        thread.join(timeout=3)
        relay.server_close()


def test_bridge_container_and_relay_host_must_be_task_owned_loopback(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid bridge constructor reached Docker")

    monkeypatch.setattr("app.desktop_nodegoat_train_bridge.subprocess.Popen", unexpected)
    with pytest.raises(ValueError, match="container_identity"):
        from app.desktop_nodegoat_train_bridge import NodeGoatTrainBridge
        NodeGoatTrainBridge("unrelated-container", "127.0.0.1:18861")
    with pytest.raises(ValueError, match="relay_host"):
        NodeGoatTrainBridge("bba-nodegoat-typed-train-test", "0.0.0.0:18861")


def test_target_lifecycle_retains_only_a_known_container_until_explicit_teardown(monkeypatch):
    from scripts import run_desktop_nodegoat_typed_train as runner

    name = "bba-nodegoat-typed-train-unit-01"
    container_id = "a" * 64
    target = {"Id": container_id, "Config": {"Image": runner.IMAGE, "Volumes": None,
            "Labels": {"bba.purpose": "desktop-nodegoat-typed-train",
                "bba.image.digest": "sha256:" + runner.IMAGE_DIGEST, "bba.patch.kind": "none"}},
        "HostConfig": {"NetworkMode": "none", "Tmpfs": {"/data/db": "rw", "/run": "rw", "/tmp": "rw"},
            "AutoRemove": False},
        "NetworkSettings": {"Ports": {"4000/tcp": None}},
        "Mounts": [{"Type": "tmpfs"}, {"Type": "tmpfs"}, {"Type": "tmpfs"}],
        "State": {"Running": True, "Status": "running", "ExitCode": 0}}
    exists = {"value": False}
    calls = []

    monkeypatch.setattr(runner, "_container_exists", lambda _: exists["value"])

    def fake_docker(*args, **kwargs):
        calls.append(args)
        if args[0] == "run":
            exists["value"] = True
            return container_id
        if args[:2] == ("inspect", name):
            return json.dumps([deepcopy(target)])
        if args[0] == "stop":
            target["State"].update(Running=False, Status="exited", ExitCode=0)
            return ""
        if args[0] == "rm":
            exists["value"] = False
            return ""
        raise AssertionError(args)

    monkeypatch.setattr(runner, "_docker", fake_docker)
    attestation = runner._start_target(name, "none")
    run_args = next(call for call in calls if call[0] == "run")
    assert "--rm" not in run_args
    assert run_args[run_args.index("--network") + 1] == "none"
    assert attestation["auto_remove"] is False
    assert runner._stop_target(name, attestation) is True
    assert any(call[0] == "rm" and call[1] == name for call in calls)


def test_patched_target_bootstrap_is_valid_node_and_reports_bounded_startup_state():
    from scripts import run_desktop_nodegoat_typed_train as runner

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable for bootstrap syntax validation")
    for patch_kind in ("escape_rendered_text", "constant_server_value"):
        script = runner.PATCH_BOOT_TEMPLATE.replace("__PATCH_KIND__", json.dumps(patch_kind))
        result = subprocess.run([node, "-e", "new Function(" + json.dumps(script) + ")"],
            capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr[:500]
    assert "stdio:['ignore','pipe','pipe']" in runner.PATCH_BOOT_TEMPLATE
    assert "BBA_STARTUP_FAILURE:" in runner.PATCH_BOOT_TEMPLATE


def test_typed_oracle_requires_candidate_reference_and_both_hard_negatives():
    result = evaluate_suite(_complete_oracle_rows())
    assert result["status"] == "passed_train_effect_gate"
    assert result["counts"]["confirmed_positive"] == 2
    assert result["counts"]["matched_negative"] == 2
    assert result["seed_gates"]["41801"]["same_vulnerable_source"] is True

    rows = _complete_oracle_rows()
    rows[-1]["runtime_observation"]["marker_execution_observed"] = True
    mismatch = evaluate_suite(rows)
    assert mismatch["status"] == "blocked"
    assert mismatch["counts"]["incomplete_or_mismatch"] == 1


def test_typed_oracle_rejects_duplicate_roles_reused_profiles_and_unattested_post_status():
    rows = _complete_oracle_rows()
    duplicate = deepcopy(rows[0])
    duplicate["sample_id"] = "distinct-duplicate-role"
    rows.append(duplicate)
    assert evaluate_suite(rows)["status"] == "blocked"

    rows = _complete_oracle_rows()
    rows[1]["source_attestation"]["browser_session_sha256"] = rows[0]["source_attestation"]["browser_session_sha256"]
    assert evaluate_suite(rows)["status"] == "blocked"

    rows = _complete_oracle_rows()
    rows[0]["memo_post_receipt"]["status"] = 500
    result = evaluate_suite(rows)
    assert result["status"] == "blocked"
    assert result["rows"][0]["reason"] == "post_observation_missing_or_unbounded"


def test_pg331_probe_step_and_append_only_strict_vocabulary():
    tokenized = tokenize_web_observation({"belief_and_replay": {"process_step": "probe"}})
    assert "belief_process_step=probe" in tokenized["context_tokens"]

    base = {"[PAD]": 0, "[UNK]": 1, "existing": 2}
    extended = build_vocabulary([{"context_tokens": ["new_coordinate"]}], base_vocabulary=base)
    assert {key: extended[key] for key in base} == base
    assert extended["new_coordinate"] >= len(base)
    assert sorted(extended.values()) == list(range(len(extended)))
    assert encode_strict(["existing"], extended, max_length=8, reserved_output_tokens=0) == [2]
    with pytest.raises(ValueError, match="context_vocabulary_mismatch"):
        encode_strict(["not_in_vocab"], extended, max_length=8, reserved_output_tokens=0)
    with pytest.raises(ValueError, match="context_capacity_exceeded"):
        encode_strict(["existing"], extended, max_length=1, reserved_output_tokens=1)


def test_independent_audit_rebuilds_post_and_history_axes_from_observation_receipts():
    post = {"status": 200, "response_content_type_class": "html", "body_length": 128,
        "response_charset_class": "utf8", "response_header_presence_class": "observed_subset",
        "response_cache_shape": "absent", "redirect_hop_count": 0,
        "redirect_location_class": "none", "redirect_chain_shape": "empty",
        "csrf_field_present": True, "request_header_presence_class": "observed_subset",
        "request_cookie_presence_class": "present", "request_body_length": 80}
    runtime = {"document_charset_class": "utf8"}
    context = {"observations": {
        "request_transport": {"method": "POST", "placement": "body", "content_type_class": "form_urlencoded",
            "encoding_chain": "urlencoded_utf8", "charset_class": "utf8", "body_shape": "form_pairs",
            "query_count": 0, "form_count": 1, "json_field_count": 0, "multipart_part_count": 0,
            "header_presence_class": "observed_subset", "cookie_presence_class": "present",
            "csrf_presence_class": "present", "content_length": 80,
            "parameters": [{"order": 1, "role": "user_supplied_text", "name_shape": "form_field",
                "value_type": "text", "presence": "present"},
                {"order": 2, "role": "csrf_control", "name_shape": "csrf_control",
                    "value_type": "token", "presence": "present"}]},
        "response_transport": {"status_class": "2xx", "content_type_class": "html",
            "connection_outcome": "received", "body_length": 128, "body_shape": "document_markup",
            "charset_class": "utf8", "header_presence_class": "observed_subset", "cache_shape": "absent",
            "redirect_hop_count": 0, "redirect_location_class": "none", "redirect_chain_shape": "empty"},
        "belief_and_replay": {"observation_presence": "present", "history_action": "submit_form",
            "history_length": 1, "typed_available": "absent", "evidence_present": "present",
            "negative_control": "unknown", "fresh_reset": "present", "replay_ready": "absent",
            "reference_present": "unknown", "candidate_present": "unknown", "step_budget": 11,
            "probe_count": 1, "evidence_hash_present": "absent", "process_step": "probe"}},
        "core_axes": {"method": _observed("post", "browser_form_request"),
            "parameter_role": _observed("user_supplied_text", "submitted_form_control"),
            "encoding_observed": _observed("urlencoded_utf8", "browser_form_encoding_and_document_charset"),
            "response_shape_observed": _observed("document_markup", "post_response_metadata"),
            "history_action": _observed("submit_form", "same_task_browser_event"),
            "step_budget": _observed(11, "fixed_task_budget"),
            "filter_class": _not_observed("no_browser_filter_identity"),
            "filter_state": _not_observed("no_browser_filter_identity")}}
    evidence = {"memo_post_receipt": post, "runtime_observation": runtime}
    assert _projection_mismatches(context, evidence) == []
    context["observations"]["request_transport"]["content_length"] += 1
    assert "request_projection_not_bound_to_observed_post" in _projection_mismatches(context, evidence)
