from __future__ import annotations

import json

import pytest

from app.http_history_projection import project_http_history
from scripts.desktop_train_browser_history import IsolatedChromiumHistoryRecorder


CAPTURE_ID = "11111111-1111-4111-8111-111111111111"
RESPONSE_CAPTURE_ID = "22222222-2222-4222-8222-222222222222"
_UNSET = object()


class _Page:
    def __init__(self):
        self.main_frame = object()
        self.listeners = {}

    def on(self, event, callback):
        self.listeners.setdefault(event, []).append(callback)

    def remove_listener(self, event, callback):
        self.listeners.get(event, []).remove(callback)

    def emit(self, event, value):
        for callback in self.listeners[event]:
            callback(value)


class _Request:
    def __init__(self, url, *, method="GET", resource_type="xhr", frame=None,
                 redirected_from=None, failure=None, navigation=False, headers=None,
                 post_data_buffer=None, request_body_size=_UNSET, sizes_available=True,
                 body_read_error=False):
        self.url = url
        self.method = method
        self.resource_type = resource_type
        self.frame = frame
        self.redirected_from = redirected_from
        self.failure = failure
        self.navigation = navigation
        self.headers = headers or {}
        self._post_data_buffer = post_data_buffer
        self._request_body_size = (len(post_data_buffer) if post_data_buffer is not None else 0
            ) if request_body_size is _UNSET else request_body_size
        self._sizes_available = sizes_available
        self._body_read_error = body_read_error
        self.body_read_count = 0
        self._response = None

    def is_navigation_request(self):
        return self.navigation

    def response(self):
        return self._response

    def sizes(self):
        if not self._sizes_available:
            raise RuntimeError("request size not available")
        return {} if self._request_body_size is None else {"requestBodySize": self._request_body_size}

    @property
    def post_data_buffer(self):
        self.body_read_count += 1
        if self._body_read_error:
            raise RuntimeError("request body unavailable")
        return self._post_data_buffer


class _Response:
    def __init__(self, request, status=200, headers=None):
        self.request = request
        self.status = status
        self.headers = headers or {}
        request._response = self


def _recorder(page, capture=lambda: CAPTURE_ID):
    return IsolatedChromiumHistoryRecorder(
        "http://127.0.0.1:18761", page=page, current_capture_id=capture)


def test_recorder_projects_same_origin_request_and_response_without_values():
    page = _Page()
    recorder = _recorder(page)
    request = _Request(
        "http://127.0.0.1:18761/users/12345?firstName=private&token=secret",
        frame=page.main_frame)

    page.emit("request", request)
    page.emit("response", _Response(request, 201, {
        "Content-Type": "application/json; charset=utf-8", "Content-Length": "256"}))
    snapshot = recorder.snapshot()

    assert snapshot["pending_count"] == 0
    assert snapshot["projection_rejected_count"] == 0
    row = snapshot["observations"][0]
    assert row["path"] == "/users/{segment}"
    assert row["query_keys"] == ["firstName", "omittedToken2"]
    assert row["status"] == 201
    assert row["page_capture_id"] == CAPTURE_ID
    assert row["request_shape"] == {
        "schema": "bba-http-request-shape-v2", "state": "observed",
        "media_type_class": "unknown", "body_shape": "empty",
        "item_count_bucket": "0", "body_length_bucket": "0-255",
        "encoding_chain": "url_percent", "charset_class": "unknown",
        "parameter_projection_state": "observed", "parameters_truncated": False,
        "parameters": [
            {"placement": "query", "role": "query_parameter", "name_shape": "alpha",
                "value_type": "alpha", "presence": "present", "order": 1},
            {"placement": "query", "role": "security_token_hint", "name_shape": "alpha",
                "value_type": "alpha", "presence": "present", "order": 2},
        ],
    }
    assert row["response_shape"] == {
        "schema": "bba-http-response-shape-v1", "state": "observed",
        "content_type_class": "json", "declared_length_bucket": "256-1023",
        "redirect_count": 0, "redirect_statuses": [],
    }
    serialized = json.dumps(snapshot, sort_keys=True)
    assert "private" not in serialized and "secret" not in serialized
    projected = project_http_history([{
        "type": "browser_source_analysis", "payload": {"capture_id": CAPTURE_ID}},
        {"type": "browser_observation_batch", "payload": {"observations": [row]}},
    ])
    history_row = projected["recent_observations"][0]
    assert history_row["query_key_count"] == 2
    assert history_row["sensitive_or_omitted_query_key_count"] == 1


def test_recorder_can_seal_complete_snapshot_before_evaluator_only_traffic():
    page = _Page()
    recorder = _recorder(page)
    request = _Request("http://127.0.0.1:18761/profile", frame=page.main_frame)
    page.emit("request", request)
    page.emit("response", _Response(request, 200, {"content-type": "text/html"}))
    before = recorder.snapshot()

    recorder.stop_observing()
    after = _Request("http://127.0.0.1:18761/after-snapshot", frame=page.main_frame)
    page.emit("request", after)
    page.emit("response", _Response(after))

    assert recorder.snapshot() == before
    assert all(not listeners for listeners in page.listeners.values())


def test_recorder_refuses_to_seal_when_a_request_is_still_pending():
    page = _Page()
    recorder = _recorder(page)
    pending = _Request("http://127.0.0.1:18761/pending", frame=page.main_frame)
    page.emit("request", pending)

    with pytest.raises(ValueError, match="pending_requests"):
        recorder.stop_observing()
    page.emit("response", _Response(pending))
    assert recorder.snapshot()["pending_count"] == 0


def test_recorder_binds_only_the_main_frame_and_retains_redirect_shape():
    page = _Page()
    recorder = _recorder(page)
    parent = _Request("http://127.0.0.1:18761/start", frame=page.main_frame)
    parent_response = _Response(parent, 302, {"Location": "/final"})
    child = _Request("http://127.0.0.1:18761/final", frame=object(), redirected_from=parent)
    page.emit("request", parent)
    page.emit("response", parent_response)
    page.emit("request", child)
    page.emit("response", _Response(child, 200, {"content-type": "text/html"}))

    rows = recorder.snapshot()["observations"]
    assert rows[0]["page_capture_id"] == CAPTURE_ID
    assert "page_capture_id" not in rows[1]
    assert rows[1]["response_shape"]["redirect_count"] == 1
    assert rows[1]["response_shape"]["redirect_statuses"] == [302]


def test_navigation_response_links_request_and_response_pages_by_request_identity():
    page = _Page()
    recorder = _recorder(page)
    request = _Request("http://127.0.0.1:18761/profile", method="POST",
        resource_type="document", frame=page.main_frame, navigation=True)
    response = _Response(request, 200, {"content-type": "text/html"})
    page.emit("request", request)
    page.emit("response", response)

    recorder.bind_response_page(response.request, RESPONSE_CAPTURE_ID)
    row = recorder.snapshot()["observations"][0]
    assert row["page_capture_id"] == CAPTURE_ID
    assert row["response_page_capture_id"] == RESPONSE_CAPTURE_ID
    projected = project_http_history([
        {"type": "browser_source_analysis", "payload": {"capture_id": CAPTURE_ID}},
        {"type": "browser_source_analysis", "payload": {"capture_id": RESPONSE_CAPTURE_ID}},
        {"type": "browser_observation_batch", "payload": {"observations": [row]}},
    ])
    projected_row = projected["recent_observations"][0]
    assert projected_row["page_capture_id"] == CAPTURE_ID
    assert projected_row["response_page_capture_id"] == RESPONSE_CAPTURE_ID


def test_navigation_response_binding_rejects_unobserved_or_non_document_request():
    page = _Page()
    recorder = _recorder(page)
    request = _Request("http://127.0.0.1:18761/api", method="POST",
        resource_type="fetch", frame=page.main_frame)
    page.emit("request", request)
    page.emit("response", _Response(request))

    with pytest.raises(ValueError, match="not_main_document"):
        recorder.bind_response_page(request, RESPONSE_CAPTURE_ID)
    with pytest.raises(ValueError, match="request_unobserved"):
        recorder.bind_response_page(_Request("http://127.0.0.1:18761/unknown", navigation=True),
            RESPONSE_CAPTURE_ID)


def test_recorder_counts_expected_blocked_requests_without_failing_history():
    page = _Page()
    recorder = _recorder(page)
    outside = _Request("https://example.invalid/pixel", frame=page.main_frame)
    forbidden_method = _Request("http://127.0.0.1:18761/profile", method="PUT", frame=page.main_frame)
    page.emit("request", outside)
    page.emit("requestfailed", outside)
    page.emit("request", forbidden_method)
    page.emit("requestfailed", forbidden_method)

    snapshot = recorder.snapshot()
    assert snapshot["observations"] == []
    assert snapshot["nonlocal_requests_blocked"] == 1
    assert snapshot["rejected_methods"] == 1


@pytest.mark.parametrize(("content_type", "body", "expected"), [
    ("application/x-www-form-urlencoded; charset=utf-8",
     b"email=alice%40example.test&role=private-role",
     ("urlencoded", "urlencoded_pairs", "2-3")),
    ("application/vnd.example+json", b'{"account":"private-account","enabled":true}',
     ("json", "json_object", "2-3")),
    ("application/json", b'["private-a","private-b"]',
     ("json", "json_array", "2-3")),
    ("application/json", b'"private-scalar"',
     ("json", "json_scalar", "unknown")),
    ("multipart/form-data; boundary=private-boundary",
     b"--private-boundary\r\nname=private-value\r\n--private-boundary--",
     ("multipart", "multipart_parts", "unknown")),
])
def test_recorder_keeps_only_bounded_request_body_shape(content_type, body, expected):
    page = _Page()
    recorder = _recorder(page)
    request = _Request("http://127.0.0.1:18761/submit", method="POST", frame=page.main_frame,
        headers={"content-type": content_type}, post_data_buffer=body)
    page.emit("request", request)
    page.emit("response", _Response(request, 200, {"content-type": "application/json"}))

    row = recorder.snapshot()["observations"][0]
    shape = row["request_shape"]
    assert (shape["media_type_class"], shape["body_shape"], shape["item_count_bucket"]) == expected
    assert shape["body_length_bucket"] == "0-255"
    assert shape["encoding_chain"] == {
        "urlencoded": "form_urlencoded", "json": "json_utf8", "multipart": "multipart",
    }[expected[0]]
    if expected[0] == "urlencoded":
        assert shape["parameter_projection_state"] == "observed"
        assert [(item["role"], item["value_type"]) for item in shape["parameters"]] == [
            ("contact_hint", "mixed"), ("form_field", "word_mixed")]
    elif expected[0] == "json" and expected[1] == "json_object":
        assert [(item["role"], item["value_type"]) for item in shape["parameters"]] == [
            ("account_identifier_hint", "word_mixed"), ("json_field", "boolean")]
    elif expected[0] == "json" and expected[1] == "json_array":
        assert [(item["role"], item["name_shape"], item["value_type"]) for item in shape["parameters"]] == [
            ("json_value", "not_observed", "word_mixed"), ("json_value", "not_observed", "word_mixed")]
    elif expected[0] == "json":
        assert [(item["role"], item["name_shape"], item["value_type"]) for item in shape["parameters"]] == [
            ("json_value", "not_observed", "word_mixed")]
    else:
        assert shape["parameter_projection_state"] == "partial"
        assert shape["parameters"] == []
    assert request.body_read_count == 1
    serialized = json.dumps(row, sort_keys=True)
    assert all(secret not in serialized for secret in (
        "alice", "example.test", "private-role", "private-account", "enabled", '"account"',
        "private-a", "private-b", "private-scalar", "private-boundary", "private-value"))

    projected = project_http_history([
        {"type": "browser_source_analysis", "payload": {"capture_id": CAPTURE_ID}},
        {"type": "browser_observation_batch", "payload": {"observations": [row]}},
    ])
    assert projected["recent_observations"][0]["request_shape"] == shape


def test_oversized_or_unmeasurable_request_bodies_are_not_read():
    page = _Page()
    recorder = _recorder(page)
    oversized = _Request("http://127.0.0.1:18761/submit", method="POST", frame=page.main_frame,
        headers={"content-type": "application/json"}, post_data_buffer=b"private" * 6000,
        request_body_size=42000)
    page.emit("request", oversized)
    page.emit("response", _Response(oversized))
    unknown_size = _Request("http://127.0.0.1:18761/submit", method="POST", frame=page.main_frame,
        headers={"content-type": "application/json"}, post_data_buffer=b'{"secret":"value"}',
        sizes_available=False)
    page.emit("request", unknown_size)
    page.emit("response", _Response(unknown_size))

    rows = recorder.snapshot()["observations"]
    assert rows[0]["request_shape"] == {
        "schema": "bba-http-request-shape-v2", "state": "observed",
        "media_type_class": "json", "body_shape": "opaque",
        "item_count_bucket": "unknown", "body_length_bucket": "16384+",
        "encoding_chain": "unknown", "charset_class": "unknown",
        "parameter_projection_state": "partial", "parameters_truncated": False, "parameters": [],
    }
    assert rows[1]["request_shape"] == {
        "schema": "bba-http-request-shape-v2", "state": "not_observed",
        "media_type_class": "json", "body_shape": "not_observed",
        "item_count_bucket": "not_observed", "body_length_bucket": "not_observed",
        "encoding_chain": "unknown", "charset_class": "unknown",
        "parameter_projection_state": "partial", "parameters_truncated": False, "parameters": [],
    }
    assert oversized.body_read_count == unknown_size.body_read_count == 0
    assert "private" not in json.dumps(rows)


@pytest.mark.parametrize("body", [
    b'{"outer":{"field":1,"field":2}}',
    b"[" * 65 + b"0" + b"]" * 65,
])
def test_duplicate_or_overdeep_json_is_opaque_without_persisting_keys(body):
    page = _Page()
    recorder = _recorder(page)
    request = _Request("http://127.0.0.1:18761/submit", method="POST", frame=page.main_frame,
        headers={"content-type": "application/json"}, post_data_buffer=body)
    page.emit("request", request)
    page.emit("response", _Response(request))

    row = recorder.snapshot()["observations"][0]
    shape = row["request_shape"]
    assert shape["body_shape"] == "opaque"
    assert shape["encoding_chain"] == "unknown"
    assert shape["parameter_projection_state"] == "partial"
    assert shape["parameters"] == []
    assert "outer" not in json.dumps(row) and "field" not in json.dumps(row)


def test_malformed_form_body_retains_media_encoding_but_not_parameter_claims():
    page = _Page()
    recorder = _recorder(page)
    request = _Request("http://127.0.0.1:18761/submit", method="POST", frame=page.main_frame,
        headers={"content-type": "application/x-www-form-urlencoded"},
        post_data_buffer=b"safe=1&bad=%Q0")
    page.emit("request", request)
    page.emit("response", _Response(request))

    shape = recorder.snapshot()["observations"][0]["request_shape"]
    assert shape["body_shape"] == "opaque"
    assert shape["encoding_chain"] == "form_urlencoded"
    assert shape["parameter_projection_state"] == "partial"
    assert shape["parameters"] == []


def test_oversized_multipart_keeps_declared_encoding_without_claiming_part_shape():
    page = _Page()
    recorder = _recorder(page)
    request = _Request("http://127.0.0.1:18761/submit", method="POST", frame=page.main_frame,
        headers={"content-type": "multipart/form-data; boundary=private-boundary"},
        post_data_buffer=b"private" * 6000, request_body_size=42000)
    page.emit("request", request)
    page.emit("response", _Response(request))

    shape = recorder.snapshot()["observations"][0]["request_shape"]
    assert shape["body_shape"] == "opaque"
    assert shape["encoding_chain"] == "multipart"
    assert shape["parameter_projection_state"] == "partial"
    assert shape["parameters"] == []
    assert "private-boundary" not in json.dumps(shape)


def test_failed_request_keeps_safe_transport_category_and_request_shape():
    page = _Page()
    recorder = _recorder(page)
    request = _Request("http://127.0.0.1:18761/submit", method="POST", frame=page.main_frame,
        headers={"content-type": "application/json"}, post_data_buffer=b'{"private":"value"}',
        failure="net::ERR_CONNECTION_RESET")
    page.emit("request", request)
    page.emit("requestfailed", request)

    row = recorder.snapshot()["observations"][0]
    assert row["status"] == "net::ERR_CONNECTION_RESET"
    assert row["transport_error_class"] == "connection"
    assert row["request_shape"]["body_shape"] == "json_object"
    assert row["request_shape"]["parameters"][0]["role"] == "json_field"
    assert row["request_shape"]["parameters"][0]["value_type"] == "alpha"
    assert "private" not in json.dumps(row)


def test_native_form_submission_binds_exact_post_redirect_chain_to_captured_pages():
    page = _Page()
    recorder = _recorder(page)
    post = _Request("http://127.0.0.1:18761/sessions", method="POST",
        resource_type="document", frame=page.main_frame, navigation=True)
    landing = _Request("http://127.0.0.1:18761/dashboard", method="GET",
        resource_type="document", frame=page.main_frame, navigation=True,
        redirected_from=post)

    page.emit("request", post)
    page.emit("response", _Response(post, 302, {"Location": "/dashboard"}))
    page.emit("request", landing)
    page.emit("response", _Response(landing, 200, {"Content-Type": "text/html"}))
    recorder.bind_response_page(landing, RESPONSE_CAPTURE_ID)

    binding = recorder.bind_form_submission(
        landing, source_page_capture_id=CAPTURE_ID,
        result_page_capture_id=RESPONSE_CAPTURE_ID, matching_form_count=1,
    )
    rows = recorder.snapshot()["observations"]

    assert binding["form_submission_state"] == "matched_unique"
    assert rows[0]["method"] == "POST"
    assert rows[0]["page_capture_id"] == CAPTURE_ID
    assert binding["observation_id"] == rows[0]["observation_id"]
    assert binding["response_page_capture_id"] == RESPONSE_CAPTURE_ID
    assert "form_submission_binding" not in rows[0]
    assert "response_page_capture_id" not in rows[0]
    assert rows[1]["response_page_capture_id"] == RESPONSE_CAPTURE_ID


def test_native_form_submission_keeps_ambiguous_forms_ambiguous():
    page = _Page()
    recorder = _recorder(page)
    post = _Request("http://127.0.0.1:18761/sessions", method="POST",
        resource_type="document", frame=page.main_frame, navigation=True)
    page.emit("request", post)
    page.emit("response", _Response(post, 200, {"Content-Type": "text/html"}))
    recorder.bind_response_page(post, RESPONSE_CAPTURE_ID)

    binding = recorder.bind_form_submission(
        post, source_page_capture_id=CAPTURE_ID,
        result_page_capture_id=RESPONSE_CAPTURE_ID, matching_form_count=2,
    )

    assert binding["form_submission_state"] == "ambiguous"
    row = recorder.snapshot()["observations"][0]
    assert binding["observation_id"] == row["observation_id"]
    assert "form_submission_binding" not in row


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:18761/profile?" + "&".join(f"k{i}=x" for i in range(33)),
    "http://127.0.0.1:18761/profile?x=" + ("v" * 4097),
    "http://127.0.0.1:18761/" + ("x" * 16400),
])
def test_recorder_fails_closed_on_unprojectable_request(url):
    page = _Page()
    recorder = _recorder(page)
    page.emit("request", _Request(url, frame=page.main_frame))

    with pytest.raises(ValueError, match="history_projection_incomplete"):
        recorder.snapshot()


def test_recorder_refuses_inflight_and_overflowed_history():
    page = _Page()
    recorder = _recorder(page)
    pending = _Request("http://127.0.0.1:18761/pending", frame=page.main_frame)
    page.emit("request", pending)
    with pytest.raises(ValueError, match="pending_requests"):
        recorder.snapshot()
    page.emit("response", _Response(pending))

    for index in range(101):
        request = _Request(f"http://127.0.0.1:18761/r{index}", frame=page.main_frame)
        page.emit("request", request)
        page.emit("response", _Response(request))
    with pytest.raises(ValueError, match="capacity_exceeded"):
        recorder.snapshot()
