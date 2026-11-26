import json
import uuid

from app.http_history_projection import (
    MAX_TASK_EVENT_WINDOW,
    http_history_projection_sha256,
    project_http_history,
    project_task_http_history,
)


def test_projection_masks_common_dynamic_path_segments_and_sensitive_query_names():
    path = "/account/person@example.test/12345678901234567890/0123456789abcdef0123456789abcdef"
    projection = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "GET", "path": path,
            "query_keys": ["q", "token", "session_id", "sort"],
            "resource_type": "xhr", "status": 200,
        }]},
    }])

    serialized = json.dumps(projection, ensure_ascii=False)
    assert projection["state"] == "observed"
    assert projection["recent_observations"][0]["path_shape"] == "/account/{segment}/{segment}/{segment}"
    assert projection["recent_observations"][0]["query_keys"] == ["q", "sort"]
    assert projection["recent_observations"][0]["sensitive_or_omitted_query_key_count"] == 2
    assert "response_shape" not in projection["recent_observations"][0]
    for secret in ("person@example.test", "12345678901234567890", "0123456789abcdef", "token", "session_id"):
        assert secret not in serialized
    assert len(http_history_projection_sha256(projection)) == 64


def test_projection_keeps_only_versioned_abstract_response_shape():
    response_shape = {
        "schema": "bba-http-response-shape-v1",
        "state": "observed",
        "content_type_class": "json",
        "declared_length_bucket": "1024-4095",
        "redirect_count": 2,
        "redirect_statuses": [302, 307],
    }
    projection = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "GET", "path": "/orders/12345678901234567890",
            "query_keys": ["token"], "resource_type": "xhr", "status": 200,
            "response_shape": response_shape,
        }]},
    }])

    row = projection["recent_observations"][0]
    assert row["response_shape"] == response_shape
    serialized = json.dumps(projection, ensure_ascii=False)
    for raw in ("application/json", "3054", "token", "12345678901234567890",
                "location", "response body"):
        assert raw not in serialized


def test_projection_marks_corrupt_response_shape_invalid_without_copying_fields():
    projection = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "GET", "path": "/route", "query_keys": [],
            "resource_type": "fetch", "status": 200,
            "response_shape": {"schema": "attacker", "body": "PRIVATE_BODY"},
        }]},
    }])

    assert projection["recent_observations"][0]["response_shape"] == {
        "schema": "bba-http-response-shape-v1", "state": "invalid",
    }
    assert "PRIVATE_BODY" not in json.dumps(projection)


def test_projection_keeps_bounded_request_body_shape_and_discards_untrusted_extras():
    request_shape = {
        "schema": "bba-http-request-shape-v1", "state": "observed",
        "media_type_class": "urlencoded", "body_shape": "urlencoded_pairs",
        "item_count_bucket": "2-3", "body_length_bucket": "0-255",
    }
    projection = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "POST", "path": "/profile", "query_keys": [],
            "resource_type": "fetch", "status": 200,
            "request_shape": {**request_shape, "raw_body": "PRIVATE_BODY", "field_name": "private-name"},
        }]},
    }])

    row = projection["recent_observations"][0]
    assert row["request_shape"] == {"schema": "bba-http-request-shape-v1", "state": "invalid"}
    assert "PRIVATE_BODY" not in json.dumps(projection)
    assert "private-name" not in json.dumps(projection)


def test_projection_preserves_a_valid_abstract_request_body_shape():
    request_shape = {
        "schema": "bba-http-request-shape-v1", "state": "observed",
        "media_type_class": "urlencoded", "body_shape": "urlencoded_pairs",
        "item_count_bucket": "2-3", "body_length_bucket": "0-255",
    }
    projection = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "POST", "path": "/profile", "query_keys": [],
            "resource_type": "document", "status": 200, "request_shape": request_shape,
        }]},
    }])
    row = projection["recent_observations"][0]
    assert row["request_shape"] == request_shape
    assert "raw_body" not in json.dumps(projection)


def test_projection_rejects_mismatched_request_media_type_and_body_shape():
    projection = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "POST", "path": "/submit", "query_keys": [],
            "resource_type": "fetch", "status": 200,
            "request_shape": {
                "schema": "bba-http-request-shape-v1", "state": "observed",
                "media_type_class": "json", "body_shape": "urlencoded_pairs",
                "item_count_bucket": "2-3", "body_length_bucket": "0-255",
            },
        }]},
    }])
    assert projection["recent_observations"][0]["request_shape"] == {
        "schema": "bba-http-request-shape-v1", "state": "invalid",
    }


def test_projection_accepts_v2_parameter_shapes_and_rejects_names_or_values():
    request_shape = {
        "schema": "bba-http-request-shape-v2", "state": "observed",
        "media_type_class": "urlencoded", "body_shape": "urlencoded_pairs",
        "item_count_bucket": "2-3", "body_length_bucket": "0-255",
        "encoding_chain": "form_urlencoded", "charset_class": "unknown",
        "parameter_projection_state": "observed", "parameters_truncated": False,
        "parameters": [
            {"placement": "body", "role": "credential_hint", "name_shape": "alpha",
                "value_type": "word_mixed", "presence": "present", "order": 1},
            {"placement": "body", "role": "form_field", "name_shape": "word_mixed",
                "value_type": "numeric", "presence": "present", "order": 2},
        ],
    }
    projection = project_http_history([{
        "type": "browser_observation_batch", "payload": {"observations": [{
            "method": "POST", "path": "/profile", "query_keys": [],
            "resource_type": "document", "status": 200, "request_shape": request_shape,
        }]},
    }])
    assert projection["recent_observations"][0]["request_shape"] == request_shape
    assert "password" not in json.dumps(projection)
    assert "private-value" not in json.dumps(projection)

    unsafe = {**request_shape, "parameters": [{**request_shape["parameters"][0], "raw_value": "private-value"},
        request_shape["parameters"][1]]}
    rejected = project_http_history([{
        "type": "browser_observation_batch", "payload": {"observations": [{
            "method": "POST", "path": "/profile", "query_keys": [],
            "resource_type": "document", "status": 200, "request_shape": unsafe,
        }]},
    }])
    assert rejected["recent_observations"][0]["request_shape"] == {
        "schema": "bba-http-request-shape-v2", "state": "invalid",
    }
    assert "private-value" not in json.dumps(rejected)


def test_projection_accepts_only_consistent_versioned_transport_error_receipts():
    projection = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "POST", "path": "/submit", "query_keys": [],
            "resource_type": "fetch", "status": "net::ERR_NAME_NOT_RESOLVED",
            "transport_error_class": "name_resolution",
        }]},
    }])
    row = projection["recent_observations"][0]
    assert row["transport_error_class"] == "name_resolution"

    mismatched = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "POST", "path": "/submit", "query_keys": [],
            "resource_type": "fetch", "status": "net::ERR_NAME_NOT_RESOLVED",
            "transport_error_class": "PRIVATE_ERROR_DETAIL",
        }]},
    }])
    assert mismatched["recent_observations"][0]["transport_error_class"] == "invalid"
    legacy = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "POST", "path": "/submit", "query_keys": [],
            "resource_type": "fetch", "status": "net::ERR_NAME_NOT_RESOLVED",
        }]},
    }])
    assert "transport_error_class" not in legacy["recent_observations"][0]
    assert "PRIVATE_ERROR_DETAIL" not in json.dumps(mismatched)


def test_projection_is_bounded_to_the_latest_twenty_observations():
    observations = [{
        "method": "GET", "path": f"/route/{index}", "query_keys": [],
        "resource_type": "fetch", "status": 200,
    } for index in range(25)]
    projection = project_http_history([{
        "type": "browser_observation_batch", "payload": {"observations": observations},
    }])

    assert projection["observation_count"] == 25
    assert projection["included_count"] == 20
    assert projection["truncated"] is True
    assert projection["recent_observations"][0]["path_shape"] == "/route/{segment}"
    assert projection["recent_observations"][-1]["path_shape"] == "/route/{segment}"


def test_projection_never_exposes_unrelated_event_payloads():
    projection = project_http_history([{
        "type": "browser_source_analysis", "payload": {"source": "PRIVATE_SOURCE"},
    }])
    assert projection == {
        "state": "not_observed", "observation_count": 0, "included_count": 0,
        "truncated": False, "recent_observations": [],
    }


def test_task_projection_marks_omitted_older_event_window():
    task_id = "task-current"
    rows = [{
        "task_id": task_id, "sequence": sequence,
        "type": "task_control", "payload": {},
    } for sequence in range(1, MAX_TASK_EVENT_WINDOW + 3)]
    rows[0] = {
        "task_id": task_id, "sequence": 1,
        "type": "browser_observation_batch",
        "payload": {"observations": [{"method": "GET", "path": "/old",
            "query_keys": [], "resource_type": "xhr", "status": 200}]},
    }
    rows[-1] = {
        "task_id": task_id, "sequence": MAX_TASK_EVENT_WINDOW + 2,
        "type": "browser_observation_batch",
        "payload": {"observations": [{"method": "POST", "path": "/recent",
            "query_keys": [], "resource_type": "fetch", "status": 201}]},
    }

    class Store:
        def event_list(self, selected_task_id, after, limit):
            assert selected_task_id == task_id
            return [row for row in rows if row["sequence"] > after][:limit]

    projection = project_task_http_history(Store(), {"id": task_id, "revision": len(rows)})

    assert projection["window_truncated"] is True
    assert projection["state"] == "observed"
    assert projection["observation_count"] == 1
    assert projection["recent_observations"][0]["method"] == "POST"
    assert "/old" not in json.dumps(projection)


def test_task_projection_rejects_a_gap_in_the_current_event_window():
    task_id = "task-gap"

    class Store:
        def event_list(self, selected_task_id, after, limit):
            return [{"task_id": task_id, "sequence": 2, "type": "task_control", "payload": {}}]

    try:
        project_task_http_history(Store(), {"id": task_id, "revision": 3})
    except ValueError as exc:
        assert str(exc) == "incomplete_task_http_history_window"
    else:
        raise AssertionError("incomplete task event windows must fail closed")


def test_projection_preserves_only_a_canonical_source_capture_binding():
    capture_id = str(uuid.uuid4())
    projection = project_http_history([{
        "type": "browser_source_analysis",
        "payload": {"capture_id": capture_id},
    }, {
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "GET", "path": "/api/orders/12345678901234567890",
            "query_keys": [], "resource_type": "fetch", "status": 200,
            "page_capture_id": capture_id,
        }]},
    }])
    row = projection["recent_observations"][0]
    assert row["page_capture_id"] == capture_id
    assert row["path_shape"] == "/api/orders/{segment}"
    assert "/api/orders/12345678901234567890" not in json.dumps(projection)

    malformed = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "GET", "path": "/api", "query_keys": [],
            "resource_type": "fetch", "status": 200,
            "page_capture_id": "not-a-capture-id",
        }]},
    }])
    assert malformed["recent_observations"][0]["page_capture_binding_state"] == "invalid"
    assert "not-a-capture-id" not in json.dumps(malformed)


def test_projection_preserves_an_exact_response_page_capture_relation():
    request_capture_id = str(uuid.uuid4())
    response_capture_id = str(uuid.uuid4())
    projection = project_http_history([
        {"type": "browser_source_analysis", "payload": {"capture_id": request_capture_id}},
        {"type": "browser_source_analysis", "payload": {"capture_id": response_capture_id}},
        {"type": "browser_observation_batch", "payload": {"observations": [{
            "method": "POST", "path": "/profile", "query_keys": [],
            "resource_type": "document", "status": 200,
            "page_capture_id": request_capture_id,
            "response_page_capture_id": response_capture_id,
        }]}},
    ])
    row = projection["recent_observations"][0]
    assert row["page_capture_id"] == request_capture_id
    assert row["response_page_capture_id"] == response_capture_id


def test_projection_does_not_bind_a_response_to_a_capture_recorded_later():
    response_capture_id = str(uuid.uuid4())
    projection = project_http_history([
        {"type": "browser_observation_batch", "payload": {"observations": [{
            "method": "POST", "path": "/profile", "query_keys": [],
            "resource_type": "document", "status": 200,
            "response_page_capture_id": response_capture_id,
        }]}},
        {"type": "browser_source_analysis", "payload": {"capture_id": response_capture_id}},
    ])
    row = projection["recent_observations"][0]
    assert "response_page_capture_id" not in row
    assert row["response_page_capture_binding_state"] == "invalid"


def test_projection_joins_only_prior_response_binding_events_and_hides_internal_ids():
    capture_id = str(uuid.uuid4())
    observation_id = str(uuid.uuid4())
    projection = project_http_history([
        {"type": "browser_observation_batch", "payload": {"observations": [{
            "observation_id": observation_id, "method": "POST", "path": "/profile",
            "query_keys": [], "resource_type": "mainFrame", "status": 200,
        }]}},
        {"type": "browser_source_analysis", "payload": {"capture_id": capture_id}},
        {"type": "browser_response_page_binding_batch", "payload": {"bindings": [{
            "observation_id": observation_id, "response_page_capture_id": capture_id,
        }]}},
    ])
    row = projection["recent_observations"][0]
    assert row["response_page_capture_id"] == capture_id
    assert "observation_id" not in row
    assert observation_id not in json.dumps(projection)


def test_projection_marks_only_a_unique_same_origin_form_document_relation():
    request_capture_id = str(uuid.uuid4())
    response_capture_id = str(uuid.uuid4())
    observation_id = str(uuid.uuid4())
    action_id = str(uuid.uuid4())

    def rows(*, request_method='POST', action_method='post', same_origin='yes', state='matched_unique'):
        return [
            {'type': 'browser_source_analysis', 'payload': {'capture_id': request_capture_id}},
            {'type': 'browser_action_batch', 'payload': {'records': [{
                'action_id': action_id, 'event_type': 'submit', 'form_method': action_method,
                'same_origin_form': same_origin, 'page_capture_id': request_capture_id,
            }]}},
            {'type': 'browser_observation_batch', 'payload': {'observations': [{
                'observation_id': observation_id, 'method': request_method, 'path': '/submit',
                'query_keys': [], 'resource_type': 'mainFrame', 'status': 200,
                'page_capture_id': request_capture_id,
            }]}},
            {'type': 'browser_source_analysis', 'payload': {'capture_id': response_capture_id}},
            {'type': 'browser_response_page_binding_batch', 'payload': {'bindings': [{
                'observation_id': observation_id, 'response_page_capture_id': response_capture_id,
                'form_submission_state': state,
                **({'form_submission_action_id': action_id, 'request_page_capture_id': request_capture_id}
                    if state == 'matched_unique' else {}),
            }]}},
        ]

    accepted = project_http_history(rows())
    event = accepted['recent_observations'][0]
    assert event['form_submission_binding'] == 'matched_unique'
    serialized = json.dumps(accepted)
    for internal_id in (observation_id, action_id):
        assert internal_id not in serialized

    for bad_rows in (
        rows(request_method='GET'),
        rows(action_method='get'),
        rows(same_origin='no'),
    ):
        assert project_http_history(bad_rows)['recent_observations'][0]['form_submission_binding'] == 'invalid'
    assert project_http_history(rows(state='ambiguous'))['recent_observations'][0][
        'form_submission_binding'] == 'ambiguous'


def test_projection_rejects_response_binding_to_a_future_page_capture():
    capture_id = str(uuid.uuid4())
    observation_id = str(uuid.uuid4())
    projection = project_http_history([
        {"type": "browser_observation_batch", "payload": {"observations": [{
            "observation_id": observation_id, "method": "POST", "path": "/profile",
            "query_keys": [], "resource_type": "mainFrame", "status": 200,
        }]}},
        {"type": "browser_response_page_binding_batch", "payload": {"bindings": [{
            "observation_id": observation_id, "response_page_capture_id": capture_id,
        }]}},
        {"type": "browser_source_analysis", "payload": {"capture_id": capture_id}},
    ])
    row = projection["recent_observations"][0]
    assert "response_page_capture_id" not in row
    assert row["response_page_capture_binding_state"] == "invalid"


def test_projection_does_not_bind_a_request_to_a_capture_recorded_later():
    capture_id = str(uuid.uuid4())
    projection = project_http_history([{
        "type": "browser_observation_batch",
        "payload": {"observations": [{
            "method": "GET", "path": "/api/orders", "query_keys": [],
            "resource_type": "fetch", "status": 200,
            "page_capture_id": capture_id,
        }]},
    }, {
        "type": "browser_source_analysis",
        "payload": {"capture_id": capture_id},
    }])

    row = projection["recent_observations"][0]
    assert "page_capture_id" not in row
    assert row["page_capture_binding_state"] == "invalid"


def _manual_replay_event(observation_id, *, mode, baseline_id=None, path='/search', body='changed'):
    comparison = None if mode == 'baseline' else {
        'status': 'unchanged', 'content_type': 'unchanged',
        'body_length': 'unchanged', 'body': body,
    }
    return {
        'type': 'browser_observation_batch',
        'payload': {'observations': [{
            'observation_id': observation_id, 'method': 'GET', 'path': path,
            'query_keys': ['q', 'view'], 'resource_type': 'http_replay', 'status': 200,
            'manual_replay_comparison': {
                'schema': 'bba-manual-http-replay-comparison-v1', 'mode': mode,
                'baseline_observation_id': baseline_id or observation_id,
                'body_capture_state': 'complete', 'comparison': comparison,
                'classification': 'client_observation_not_vulnerability_evidence',
            },
        }]},
    }


def _manual_post_replay_event(observation_id, *, mode, baseline_id=None,
                              name_shape='alpha', value_type=None):
    comparison = None if mode == 'baseline' else {
        'status': 'unchanged', 'content_type': 'unchanged',
        'body_length': 'changed', 'body': 'changed',
    }
    return {
        'type': 'browser_observation_batch',
        'payload': {'observations': [{
            'observation_id': observation_id, 'method': 'POST', 'path': '/search',
            'query_keys': [], 'resource_type': 'http_replay', 'status': 200,
            'request_shape': {
                'schema': 'bba-http-request-shape-v2', 'state': 'observed',
                'media_type_class': 'urlencoded', 'body_shape': 'urlencoded_pairs',
                'item_count_bucket': '2-3', 'body_length_bucket': '0-255',
                'encoding_chain': 'form_urlencoded', 'charset_class': 'utf8',
                'parameter_projection_state': 'observed', 'parameters_truncated': False,
                'parameters': [
                    {'placement': 'body', 'role': 'query_text_hint', 'name_shape': 'alpha',
                     'value_type': 'alpha', 'presence': 'present', 'order': 1},
                    {'placement': 'body', 'role': 'form_field', 'name_shape': name_shape,
                     'value_type': value_type or ('word_mixed' if mode == 'form_variant' else 'alpha'),
                     'presence': 'present', 'order': 2},
                ],
            },
            'manual_replay_comparison': {
                'schema': 'bba-manual-http-replay-comparison-v2', 'mode': mode,
                'baseline_observation_id': baseline_id or observation_id,
                'body_capture_state': 'complete', 'comparison': comparison,
                'classification': 'client_observation_not_vulnerability_evidence',
                'method': 'POST', 'read_only_confirmed': True,
            },
        }]},
    }
def test_manual_replay_projection_links_only_prior_same_route_and_hides_ids_and_values():
    baseline_id = str(uuid.uuid4())
    variant_id = str(uuid.uuid4())
    projection = project_http_history([
        _manual_replay_event(baseline_id, mode='baseline'),
        _manual_replay_event(variant_id, mode='query_variant', baseline_id=baseline_id),
    ])
    baseline, variant = projection['recent_observations']
    assert baseline['manual_replay_comparison'] == {
        'schema': 'bba-manual-http-replay-comparison-v1', 'state': 'baseline',
        'mode': 'baseline', 'baseline_link_state': 'self',
        'body_capture_state': 'complete',
        'classification': 'client_observation_not_vulnerability_evidence',
    }
    assert variant['manual_replay_comparison'] == {
        'schema': 'bba-manual-http-replay-comparison-v1', 'state': 'observed',
        'mode': 'query_variant', 'baseline_link_state': 'matched_prior_baseline',
        'body_capture_state': 'complete',
        'comparison': {'status': 'unchanged', 'content_type': 'unchanged',
            'body_length': 'unchanged', 'body': 'changed'},
        'classification': 'client_observation_not_vulnerability_evidence',
    }
    serialized = json.dumps(projection, ensure_ascii=False)
    assert baseline_id not in serialized and variant_id not in serialized
    for forbidden in ('body_fingerprint', 'raw body', 'query value', 'private-value'):
        assert forbidden not in serialized


def test_manual_replay_projection_downgrades_missing_or_mismatched_baseline():
    baseline_id = str(uuid.uuid4())
    missing = project_http_history([_manual_replay_event(
        str(uuid.uuid4()), mode='query_variant', baseline_id=baseline_id)])
    missing_comparison = missing['recent_observations'][0]['manual_replay_comparison']
    assert missing_comparison['state'] == 'missing_prior_baseline'
    assert missing_comparison['baseline_link_state'] == 'missing_prior_baseline'
    assert set(missing_comparison['comparison'].values()) == {'inconclusive'}

    variant_id = str(uuid.uuid4())
    mismatch = project_http_history([
        _manual_replay_event(baseline_id, mode='baseline'),
        _manual_replay_event(variant_id, mode='query_variant', baseline_id=baseline_id, path='/other'),
    ])['recent_observations'][1]['manual_replay_comparison']
    assert mismatch['state'] == 'invalid'
    assert mismatch['baseline_link_state'] == 'invalid'
    assert set(mismatch['comparison'].values()) == {'inconclusive'}


def test_post_manual_replay_projection_requires_bound_read_only_form_shape_and_hides_values():
    baseline_id = str(uuid.uuid4())
    variant_id = str(uuid.uuid4())
    projection = project_http_history([
        _manual_post_replay_event(baseline_id, mode='baseline'),
        _manual_post_replay_event(variant_id, mode='form_variant', baseline_id=baseline_id),
    ])
    baseline, variant = projection['recent_observations']
    assert baseline['manual_replay_comparison'] == {
        'schema': 'bba-manual-http-replay-comparison-v2', 'state': 'baseline',
        'mode': 'baseline', 'baseline_link_state': 'self', 'body_capture_state': 'complete',
        'classification': 'client_observation_not_vulnerability_evidence',
        'method': 'POST', 'read_only_confirmed': True,
    }
    assert variant['manual_replay_comparison'] == {
        'schema': 'bba-manual-http-replay-comparison-v2', 'state': 'observed',
        'mode': 'form_variant', 'baseline_link_state': 'matched_prior_baseline',
        'body_capture_state': 'complete',
        'comparison': {'status': 'unchanged', 'content_type': 'unchanged',
            'body_length': 'changed', 'body': 'changed'},
        'classification': 'client_observation_not_vulnerability_evidence',
        'method': 'POST', 'read_only_confirmed': True,
    }
    mismatch = project_http_history([
        _manual_post_replay_event(baseline_id, mode='baseline'),
        _manual_post_replay_event(variant_id, mode='form_variant', baseline_id=baseline_id,
            name_shape='mixed'),
    ])['recent_observations'][1]['manual_replay_comparison']
    assert mismatch['baseline_link_state'] == 'invalid'
    assert set(mismatch['comparison'].values()) == {'inconclusive'}
    serialized = json.dumps(projection, ensure_ascii=False)
    assert baseline_id not in serialized and variant_id not in serialized
    assert 'raw_value' not in serialized and 'body_fingerprint' not in serialized
