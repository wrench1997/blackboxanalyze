'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { HIDDEN, REDACTED, contentTypeClass, declaredLengthBucket,
  publicNetworkRecord, redactURL, requestShapeForTaskObservation,
  responseShapeForTaskObservation, sanitizeHeaders, transportErrorClass } = require('./http-observation.cjs');

test('redacts URL credentials, query values and fragments while keeping route and parameter names', () => {
  const safe = redactURL('http://alice:secret@127.0.0.1:18761/item/4?user=alice&token=fixture-secret&x=1#private');
  assert.match(safe, /^http:\/\/127\.0\.0\.1:18761\/item\/4\?/);
  assert.match(safe, /user=%5Bredacted%5D/);
  assert.match(safe, /token=%5Bredacted%5D/);
  assert.doesNotMatch(safe, /alice|secret|fixture-secret|private|#|:secret/);
});

test('sanitizes credential headers, hides custom values and retains useful protocol/security headers', () => {
  const safe = sanitizeHeaders({
    Authorization: 'Bearer fixture-secret',
    Cookie: 'session=fixture-secret',
    'X-User-Email': 'alice@example.test',
    'X-Trace-Id': 'trace-123',
    'Content-Type': 'application/json',
    'Content-Security-Policy': "default-src 'self'",
    Location: '/next?token=fixture-secret',
  }, 'response', 'http://127.0.0.1:18761/start');
  const byName = Object.fromEntries(safe.map(row => [row.name.toLowerCase(), row.value]));
  assert.equal(byName.authorization, REDACTED);
  assert.equal(byName.cookie, REDACTED);
  assert.equal(byName['x-user-email'], HIDDEN);
  assert.equal(byName['x-trace-id'], HIDDEN);
  assert.equal(byName['content-type'], 'application/json');
  assert.equal(byName['content-security-policy'], "default-src 'self'");
  assert.match(byName.location, /\/next\?token=%5Bredacted%5D/);
  assert.doesNotMatch(JSON.stringify(safe), /fixture-secret|alice@example\.test|trace-123/);
});

test('accepts Chromium header-entry arrays without exposing their values', () => {
  const safe = sanitizeHeaders([
    { name: 'Authorization', value: 'Bearer fixture-secret' },
    { name: 'Content-Type', value: 'application/json' },
    { name: 'X-Private', value: 'private-value' },
  ], 'request', 'http://127.0.0.1:18761/');
  assert.deepEqual(safe.map(row => row.value), [REDACTED, 'application/json', HIDDEN]);
  assert.doesNotMatch(JSON.stringify(safe), /fixture-secret|private-value/);
});

test('omits the disposable runtime trace correlation token from browser evidence', () => {
  const safe = sanitizeHeaders({
    'X-BBA-Runtime-Trace-Correlation': 'signed-correlation-token',
    'Content-Type': 'application/json',
  }, 'request', 'http://127.0.0.1:18762/');
  assert.deepEqual(safe, [{ name: 'Content-Type', value: 'application/json' }]);
  assert.doesNotMatch(JSON.stringify(safe), /correlation|signed-correlation-token/i);
});

test('publishes only bounded, sanitized HTTP history fields and drops internal timing/raw data', () => {
  const result = publicNetworkRecord({
    id: 3, method: 'post', url: 'http://127.0.0.1:18761/post?token=secret#fragment', type: 'xhr',
    status: 201, time: '2026-10-19T00:00:00.000Z', duration_ms: 2.5,
    started_at: 123, request_body: 'raw request',
    request_headers: { Authorization: 'Bearer secret', 'X-Private': 'alice' },
    response_headers: { 'Set-Cookie': 'session=secret', 'Content-Type': 'application/json' },
    redirects: [{ status: 302, url: 'http://127.0.0.1:18761/final?key=secret#fragment' }],
  });
  assert.deepEqual(Object.keys(result), ['id', 'method', 'url', 'type', 'status', 'time', 'duration_ms', 'mime_type', 'request_headers', 'response_headers', 'redirects']);
  assert.equal(result.method, 'POST');
  assert.equal(result.duration_ms, 3);
  assert.equal(result.mime_type, 'application/json');
  assert.equal(result.request_headers[0].value, REDACTED);
  assert.equal(result.request_headers[1].value, HIDDEN);
  assert.equal(result.response_headers[0].value, REDACTED);
  assert.doesNotMatch(JSON.stringify(result), /secret|alice|raw request|started_at|fragment/);
});

test('projects response MIME, declared-size and redirect metadata into a bounded abstract shape', () => {
  const shape = responseShapeForTaskObservation({
    status: 200, mime_type: 'application/problem+json; charset=utf-8',
    redirect_count: 2,
    redirects: [
      { status: 302, url: 'http://127.0.0.1:18761/next?token=fixture-secret' },
      { status: 307, url: 'http://127.0.0.1:18761/final?session=private' },
    ],
  }, [{ name: 'Content-Length', value: '3054' }]);
  assert.deepEqual(shape, {
    schema: 'bba-http-response-shape-v1', state: 'observed',
    content_type_class: 'json', declared_length_bucket: '1024-4095',
    redirect_count: 2, redirect_statuses: [302, 307],
  });
  assert.doesNotMatch(JSON.stringify(shape), /application\/problem\+json|3054|fixture-secret|session=private|next\?/);
  assert.equal(contentTypeClass('text/html; charset=UTF-8'), 'html');
  assert.equal(contentTypeClass('image/svg+xml'), 'image');
  assert.equal(contentTypeClass('not a mime type'), 'unknown');
  assert.deepEqual(responseShapeForTaskObservation({ status: 200, mime_type: '' }, [
    { name: 'Content-Type', value: 'application/json; charset=utf-8' },
  ]), {
    schema: 'bba-http-response-shape-v1', state: 'observed',
    content_type_class: 'json', declared_length_bucket: 'not_observed',
    redirect_count: 0, redirect_statuses: [],
  });
  assert.equal(declaredLengthBucket([{ name: 'Content-Length', value: '0' }]), '0-255');
  assert.equal(declaredLengthBucket([{ name: 'Content-Length', value: '999999999999999999' }]), 'unknown');
  assert.equal(declaredLengthBucket([]), 'not_observed');
  const manyRedirects = Array.from({ length: 11 }, (_, index) => ({
    status: 302, url: `http://127.0.0.1:18761/hop/${index}?token=private`,
  }));
  const bounded = responseShapeForTaskObservation({
    status: 200, mime_type: 'text/html', redirect_count: manyRedirects.length, redirects: manyRedirects,
  }, []);
  assert.equal(bounded.redirect_count, 11);
  assert.equal(bounded.redirect_statuses.length, 10);
  assert.equal(JSON.stringify(bounded).includes('private'), false);
});

test('projects bounded request bodies to shape and count buckets without retaining values or file paths', () => {
  const formBytes = Buffer.from('email=alice%40example.test&role=private-role');
  const form = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post', uploadData: [{ bytes: formBytes }] }, {
    'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
  });
  assert.deepEqual(form, {
    schema: 'bba-http-request-shape-v2', state: 'observed', media_type_class: 'urlencoded',
    body_shape: 'urlencoded_pairs', item_count_bucket: '2-3', body_length_bucket: '0-255',
    encoding_chain: 'form_urlencoded', charset_class: 'utf8', parameter_projection_state: 'observed',
    parameters_truncated: false,
    parameters: [
      { placement: 'body', role: 'contact_hint', name_shape: 'alpha', value_type: 'mixed', presence: 'present', order: 1 },
      { placement: 'body', role: 'form_field', name_shape: 'alpha', value_type: 'word_mixed', presence: 'present', order: 2 },
    ],
  });
  assert.doesNotMatch(JSON.stringify(form), /alice|example\.test|private-role|email/);

  const jsonBytes = Buffer.from('{"account":"private-account","enabled":true}');
  const json = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post', uploadData: [{ bytes: jsonBytes }] }, {
    'content-type': 'application/vnd.example+json',
  });
  assert.equal(json.media_type_class, 'json');
  assert.equal(json.body_shape, 'json_object');
  assert.equal(json.item_count_bucket, '2-3');
  assert.equal(json.encoding_chain, 'json_utf8');
  assert.equal(json.parameter_projection_state, 'observed');
  assert.deepEqual(json.parameters.map(item => item.value_type), ['word_mixed', 'boolean']);
  assert.doesNotMatch(JSON.stringify(json), /private-account|enabled|"account"/);

  const file = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post', uploadData: [{ file: 'C:\\Users\\alice\\private.txt' }] }, {
    'Content-Type': 'multipart/form-data; boundary=secret-boundary', 'Content-Length': '5000',
  });
  assert.deepEqual(file, {
    schema: 'bba-http-request-shape-v2', state: 'observed', media_type_class: 'multipart',
    body_shape: 'multipart_parts', item_count_bucket: 'unknown', body_length_bucket: '4096-16383',
    encoding_chain: 'multipart', charset_class: 'unknown', parameter_projection_state: 'partial',
    parameters_truncated: false, parameters: [],
  });
  assert.doesNotMatch(JSON.stringify(file), /Users|alice|private\.txt|secret-boundary/);

  const unavailable = requestShapeForTaskObservation({ method: 'POST', url: 'http://127.0.0.1:18761/post' }, {
    'Content-Type': 'application/json',
  });
  assert.deepEqual(unavailable, {
    schema: 'bba-http-request-shape-v2', state: 'not_observed', media_type_class: 'json',
    body_shape: 'not_observed', item_count_bucket: 'not_observed', body_length_bucket: 'not_observed',
    encoding_chain: 'unknown', charset_class: 'unknown', parameter_projection_state: 'partial',
    parameters_truncated: false, parameters: [],
  });
  const oversized = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post', uploadData: [{ bytes: Buffer.alloc(40000, 0x41) }] }, {
    'Content-Type': 'application/x-www-form-urlencoded',
  });
  assert.equal(oversized.body_shape, 'opaque');
  assert.equal(oversized.encoding_chain, 'form_urlencoded');
  assert.equal(oversized.item_count_bucket, 'unknown');
  assert.equal(oversized.body_length_bucket, '16384+');
  assert.equal(oversized.parameter_projection_state, 'partial');
  assert.equal(oversized.parameters.length, 0);

  const oversizedMultipart = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post',
    uploadData: [{ bytes: Buffer.alloc(40000, 0x41) }] }, {
    'Content-Type': 'multipart/form-data; boundary=private-boundary',
  });
  assert.equal(oversizedMultipart.body_shape, 'opaque');
  assert.equal(oversizedMultipart.encoding_chain, 'multipart');
  assert.equal(oversizedMultipart.parameter_projection_state, 'partial');
  assert.doesNotMatch(JSON.stringify(oversizedMultipart), /private-boundary/);

  const queryAndBody = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post?q=hello',
    uploadData: [{ bytes: Buffer.from('userId=7') }] }, { 'Content-Type': 'application/x-www-form-urlencoded' });
  assert.equal(queryAndBody.encoding_chain, 'mixed');
  assert.deepEqual(queryAndBody.parameters.map(item => item.placement), ['query', 'body']);
  assert.deepEqual(queryAndBody.parameters.map(item => item.role), ['query_text_hint', 'record_identifier_hint']);

  const exported = publicNetworkRecord({ id: 1, url: 'http://127.0.0.1:18761/post', request_shape: form });
  assert.deepEqual(exported.request_shape, form);
  assert.doesNotMatch(JSON.stringify(exported), /alice|example\.test|private-role/);
});

test('keeps malformed, duplicate-key, and overdeep bodies opaque while preserving only known encoding', () => {
  const malformedForm = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post',
    uploadData: [{ bytes: Buffer.from('safe=1&bad=%Q0') }] }, {
    'Content-Type': 'application/x-www-form-urlencoded',
  });
  assert.equal(malformedForm.body_shape, 'opaque');
  assert.equal(malformedForm.encoding_chain, 'form_urlencoded');
  assert.equal(malformedForm.parameter_projection_state, 'partial');
  assert.deepEqual(malformedForm.parameters, []);

  const duplicateJson = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post',
    uploadData: [{ bytes: Buffer.from('{"outer":{"field":1,"field":2}}') }] }, {
    'Content-Type': 'application/json',
  });
  assert.equal(duplicateJson.body_shape, 'opaque');
  assert.equal(duplicateJson.encoding_chain, 'unknown');
  assert.equal(duplicateJson.parameter_projection_state, 'partial');
  assert.deepEqual(duplicateJson.parameters, []);
  assert.doesNotMatch(JSON.stringify(duplicateJson), /outer|field/);

  const nestedText = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post',
    uploadData: [{ bytes: Buffer.from('{"message":"embedded \\\"key\\\": 1"}') }] }, {
    'Content-Type': 'application/json',
  });
  assert.equal(nestedText.body_shape, 'json_object');
  assert.equal(nestedText.item_count_bucket, '1');

  const tooDeepJson = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post',
    uploadData: [{ bytes: Buffer.from(`${'['.repeat(65)}0${']'.repeat(65)}`) }] }, {
    'Content-Type': 'application/json',
  });
  assert.equal(tooDeepJson.body_shape, 'opaque');
  assert.equal(tooDeepJson.encoding_chain, 'unknown');
});

test('keeps the v1 request-shape contract readable and rejects raw values in v2 parameter entries', () => {
  const legacy = { schema: 'bba-http-request-shape-v1', state: 'observed', media_type_class: 'urlencoded',
    body_shape: 'urlencoded_pairs', item_count_bucket: '1', body_length_bucket: '0-255' };
  assert.deepEqual(publicNetworkRecord({ id: 1, url: 'http://127.0.0.1:18761/post', request_shape: legacy }).request_shape, legacy);
  const invalid = requestShapeForTaskObservation({ url: 'http://127.0.0.1:18761/post',
    uploadData: [{ bytes: Buffer.from('email=a%40b.test') }] }, { 'Content-Type': 'application/x-www-form-urlencoded' });
  invalid.parameters[0].private_value = 'a@b.test';
  const exported = publicNetworkRecord({ id: 1, url: 'http://127.0.0.1:18761/post', request_shape: invalid });
  assert.deepEqual(exported.request_shape, { schema: 'bba-http-request-shape-v2', state: 'invalid' });
  assert.doesNotMatch(JSON.stringify(exported), /a@b\.test|private_value/);
});

test('classifies Chromium transport errors without retaining raw error details', () => {
  assert.equal(transportErrorClass('net::ERR_NAME_NOT_RESOLVED'), 'name_resolution');
  assert.equal(transportErrorClass('net::ERR_CONNECTION_RESET'), 'connection');
  assert.equal(transportErrorClass('net::ERR_CERT_AUTHORITY_INVALID'), 'tls');
  assert.equal(transportErrorClass('net::ERR_BLOCKED_BY_CLIENT'), 'blocked');
  assert.equal(transportErrorClass('net::ERR_ABORTED'), 'aborted');
  assert.equal(transportErrorClass('net::ERR_UNCLASSIFIED_SAFE_ENUM'), 'other');
  assert.equal(transportErrorClass('private error detail'), null);
});

test('distinguishes failed-before-response from a partially observed redirect chain', () => {
  const noResponse = responseShapeForTaskObservation({ status: 'net::ERR_BLOCKED_BY_CLIENT', redirects: [] });
  assert.deepEqual(noResponse, {
    schema: 'bba-http-response-shape-v1', state: 'not_observed',
    content_type_class: 'not_observed', declared_length_bucket: 'not_observed',
    redirect_count: 0, redirect_statuses: [],
  });
  const partial = responseShapeForTaskObservation({
    status: 'net::ERR_ABORTED', redirect_count: 1, redirects: [{ status: 302, url: '/private?token=secret' }],
  });
  assert.deepEqual(partial, {
    schema: 'bba-http-response-shape-v1', state: 'partial',
    content_type_class: 'not_observed', declared_length_bucket: 'not_observed',
    redirect_count: 1, redirect_statuses: [302],
  });
});
