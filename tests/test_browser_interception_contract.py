import pytest

from app.browser_interception_contract import (
    project_browser_interceptions,
    validate_browser_interception_records,
    validate_interception_transitions,
)


ORIGIN = "http://127.0.0.1:19793"
RECORD_ID = "11111111-1111-4111-8111-111111111111"


def row(revision, state, **extra):
    value = {
        "record_id": RECORD_ID,
        "revision": revision,
        "method": "POST",
        "path": "/profile/12345678-1234-4234-8234-123456789abc",
        "resource_type": "XHR",
        "body_present": True,
        "body_bytes": 27,
        "state": state,
    }
    value.update(extra)
    return value


def test_interception_contract_accepts_only_redacted_origin_bound_metadata():
    result = validate_browser_interception_records(ORIGIN, ORIGIN, [row(1, "paused")])
    assert result == [row(1, "paused", modified=False)]
    with pytest.raises(ValueError, match="origin_mismatch"):
        validate_browser_interception_records("http://127.0.0.1:19794", ORIGIN, [row(1, "paused")])
    for invalid in (
        row(1, "paused", url=ORIGIN + "/profile?token=secret"),
        row(1, "paused", path="/profile?token=secret"),
        row(1, "paused", request_headers={"Authorization": "secret"}),
        row(1, "paused", body="raw request body"),
        row(1, "paused", body_bytes=1, body_present=False),
        row(1, "paused", method="post"),
        row(1, "paused", body_bytes=70 * 1024 * 1024),
        row(1, "paused", modified="yes"),
        row(2, "continuing", method="GET", body_present=False, body_bytes=0,
            modified=True, modified_component="body"),
        row(2, "continuing", method="GET", body_present=False, body_bytes=0,
            modified=True, modified_component={"secret": "value"}),
        row(2, "continuing", method="POST", modified=True, modified_component="query_value"),
        row(2, "continuing", method="GET", body_present=False, body_bytes=0,
            modified=True, modified_component="post_form_value"),
        row(2, "continuing", method="POST", body_present=False, body_bytes=0,
            modified=True, modified_component="post_form_value"),
    ):
        with pytest.raises(ValueError):
            validate_browser_interception_records(ORIGIN, ORIGIN, [invalid])


def test_interception_transitions_are_monotone_and_identity_bound():
    latest = validate_interception_transitions([row(1, "paused")], {})
    latest = validate_interception_transitions([row(2, "continuing"), row(3, "continued")], latest)
    assert latest[RECORD_ID]["state"] == "continued"
    for invalid in (
        [row(2, "continued")],
        [row(3, "dropping")],
        [row(2, "continuing", path="/other")],
        [row(2, "dropping"), row(3, "continued")],
    ):
        with pytest.raises(ValueError):
            validate_interception_transitions(invalid, {RECORD_ID: row(1, "paused")})


def test_only_paused_bodyless_get_can_change_path_on_single_continue_transition():
    before = row(1, "paused", method="GET", body_present=False, body_bytes=0, modified=False)
    edited_path = "/changed/12345678-1234-4234-8234-123456789abc"
    edited = row(2, "continuing", method="GET", path=edited_path,
                 body_present=False, body_bytes=0, modified=True)
    after = row(3, "continued", method="GET", path=edited_path,
                body_present=False, body_bytes=0, modified=True)
    latest = validate_interception_transitions([before], {})
    latest = validate_interception_transitions([edited, after], latest)
    assert latest[RECORD_ID]["path"] == edited_path
    assert latest[RECORD_ID]["modified"] is True
    for invalid in (
        row(1, "paused", method="GET", body_present=False, body_bytes=0, modified=True),
        row(2, "continuing", method="POST", path="/changed", modified=True),
        row(2, "continuing", method="GET", path="/changed", body_present=True, modified=True),
        row(2, "continuing", method="GET", path="/changed", body_present=False, body_bytes=0),
        row(2, "continuing", method="GET", path=before["path"], body_present=False, body_bytes=0, modified=True),
    ):
        with pytest.raises(ValueError):
            validate_interception_transitions([invalid], {RECORD_ID: before})


def test_only_paused_bodyless_get_can_change_one_existing_query_value_without_persisting_it():
    before = row(1, "paused", method="GET", body_present=False, body_bytes=0, modified=False)
    edited = row(2, "continuing", method="GET", body_present=False, body_bytes=0,
                 modified=True, modified_component="query_value")
    after = row(3, "continued", method="GET", body_present=False, body_bytes=0,
                modified=True, modified_component="query_value")
    latest = validate_interception_transitions([before], {})
    latest = validate_interception_transitions([edited, after], latest)
    assert latest[RECORD_ID]["path"] == before["path"]
    assert latest[RECORD_ID]["modified_component"] == "query_value"
    for invalid in (
        row(2, "continuing", method="GET", body_present=False, body_bytes=0, modified=True),
        row(2, "continuing", method="GET", path="/different", body_present=False, body_bytes=0,
            modified=True, modified_component="query_value"),
        row(2, "continuing", method="POST", body_present=False, body_bytes=0,
            modified=True, modified_component="query_value"),
        row(2, "continued", method="GET", body_present=False, body_bytes=0,
            modified=True, modified_component="query_value"),
    ):
        with pytest.raises(ValueError):
            validate_interception_transitions([invalid], {RECORD_ID: before})


def test_only_paused_post_can_change_one_form_value_on_a_single_continue_transition():
    before = row(1, "paused", method="POST", body_present=True, body_bytes=27, modified=False)
    edited = row(2, "continuing", method="POST", body_present=True, body_bytes=27,
                 modified=True, modified_component="post_form_value")
    after = row(3, "continued", method="POST", body_present=True, body_bytes=27,
                modified=True, modified_component="post_form_value")
    latest = validate_interception_transitions([before], {})
    latest = validate_interception_transitions([edited, after], latest)
    assert latest[RECORD_ID]["modified_component"] == "post_form_value"
    for invalid in (
        row(2, "continuing", method="POST", body_present=True, body_bytes=27,
            modified=True, modified_component="post_form_value", path="/changed"),
        row(2, "continued", method="POST", body_present=True, body_bytes=27,
            modified=True, modified_component="post_form_value"),
        row(2, "continuing", method="POST", body_present=False, body_bytes=0,
            modified=True, modified_component="post_form_value"),
        row(2, "continuing", method="POST", body_present=True, body_bytes=27,
            modified=True, modified_component="query_value"),
    ):
        with pytest.raises(ValueError):
            validate_interception_transitions([invalid], {RECORD_ID: before})


def test_report_projection_keeps_only_path_shape_and_action_history():
    rows = [
        {"type": "browser_interception_batch", "sequence": 8, "created_at": 1.0,
         "payload": {"records": [row(1, "paused")]}},
        {"type": "browser_interception_batch", "sequence": 9, "created_at": 2.0,
         "payload": {"records": [row(2, "dropping")]}},
        {"type": "browser_interception_batch", "sequence": 10, "created_at": 3.0,
         "payload": {"records": [row(3, "dropped")]}},
    ]
    projection = project_browser_interceptions(rows)
    assert projection["state"] == "observed"
    assert projection["request_count"] == 1
    assert projection["transition_count"] == 3
    entry = projection["recent_requests"][0]
    assert entry["path_shape"] == "/profile/{segment}"
    assert entry["final_state"] == "dropped"
    assert entry["modified"] is False
    assert projection["modified_request_count"] == 0
    assert [item["state"] for item in entry["transitions"]] == ["paused", "dropping", "dropped"]
    serialized = str(projection)
    assert "body_present" in serialized and "body_bytes" in serialized
    assert "raw request body" not in serialized and "token=secret" not in serialized


def test_report_projection_counts_path_modified_requests_without_query_values():
    edited = row(1, "paused", method="GET", body_present=False, body_bytes=0)
    edited["path"] = "/account/12345678-1234-4234-8234-123456789abc"
    edited["modified"] = True
    projection = project_browser_interceptions([{
        "type": "browser_interception_batch", "sequence": 1, "created_at": 1.0,
        "payload": {"records": [edited]},
    }])
    assert projection["modified_request_count"] == 1
    assert projection["recent_requests"][0]["modified"] is True
    assert projection["recent_requests"][0]["path_shape"] == "/account/{segment}"


def test_report_projection_records_query_edit_kind_but_never_value():
    edited = row(3, "continued", method="GET", body_present=False, body_bytes=0,
                 modified=True, modified_component="query_value")
    projection = project_browser_interceptions([{
        "type": "browser_interception_batch", "sequence": 1, "created_at": 1.0,
        "payload": {"records": [edited]},
    }])
    entry = projection["recent_requests"][0]
    assert entry["modified"] is True
    assert entry["modified_component"] == "query_value"
    assert "token=secret" not in str(projection)


def test_report_projection_records_post_form_edit_kind_without_field_values():
    edited = row(3, "continued", method="POST", body_present=True, body_bytes=27,
                 modified=True, modified_component="post_form_value")
    projection = project_browser_interceptions([{
        "type": "browser_interception_batch", "sequence": 1, "created_at": 1.0,
        "payload": {"records": [edited]},
    }])
    entry = projection["recent_requests"][0]
    assert entry["modified"] is True
    assert entry["modified_component"] == "post_form_value"
    assert "fixture-secret" not in str(projection)
    assert "probe-value" not in str(projection)

