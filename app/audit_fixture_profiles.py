"""Reviewed loopback fixture profiles and their narrow compatibility groups."""

DOM_MATCHED_SUITE_PROFILES = frozenset({
    'dom_matched_suite_v1',
    'dom_post_matched_suite_v1',
})
PROTOTYPE_MATCHED_SUITE_PROFILE = 'prototype_matched_suite_v1'
CVE_RANGE_PROFILE = 'cve_range_lodash_v1'
# The path this range deliberately hands to the vulnerable library.  Fixed and reviewed: the
# range exists to expose exactly this CVE, and the value is what makes the write land on a
# shared prototype rather than inside the written object.
CVE_RANGE_PROBE_PATH = '__proto__.__bbaCanaryV1'
DOM_MATCHED_SUITE_ROLE_SEQUENCE = (
    'dom_submit_candidate', 'dom_submit_hard_negative',
    'dom_submit_candidate', 'dom_submit_reference', 'dom_submit_reference',
    'dom_submit_hard_negative', 'observe_only',
)
PROTOTYPE_MATCHED_SUITE_ROLE_SEQUENCE = (
    'prototype_submit_candidate', 'prototype_submit_hard_negative',
    'prototype_submit_candidate', 'prototype_submit_reference',
    'prototype_submit_reference', 'prototype_submit_hard_negative', 'observe_only',
)
ACTIVE_PROBE_SQL_GET_PROFILE = 'active_probe_sql_get_v1'
ACTIVE_PROBE_SQL_POST_PROFILE = 'active_probe_sql_post_v1'

DOM_BROWSER_REQUESTS = [
    {'method': 'GET', 'path': '/'},
    {'method': 'GET', 'path': '/app.js'},
    {'method': 'GET', 'path': '/missing'},
]
CVE_RANGE_BROWSER_REQUESTS = [dict(item) for item in DOM_BROWSER_REQUESTS] + [
    {'method': 'GET', 'path': '/lodash.js'}]

DOM_POST_BROWSER_REQUESTS = DOM_BROWSER_REQUESTS + [
    {'method': 'POST', 'path': '/echo'},
]
_HTTP_EXCHANGE_KEYS = frozenset({
    'state', 'method', 'route', 'status_code', 'redirected', 'content_type',
    'request_bytes', 'response_bytes', 'request_sha256', 'response_sha256',
    'raw_request_persisted', 'raw_response_persisted',
})


def is_dom_matched_suite_profile(value):
    return isinstance(value, str) and value in DOM_MATCHED_SUITE_PROFILES


def is_dom_post_profile(value):
    return value == 'dom_post_matched_suite_v1'


def is_cve_range_profile(value):
    """A range serving a real vulnerable library as an ordinary web-visible script."""
    return value == CVE_RANGE_PROFILE


def is_prototype_matched_suite_profile(value):
    # The range reuses the prototype lane end to end: same roles, same effect reader, same oracle.
    # Only the request list and the served scripts differ, and those live in the executor/fixture.
    # Keeping one predicate means every existing prototype call site keeps working unchanged.
    return value in {PROTOTYPE_MATCHED_SUITE_PROFILE, CVE_RANGE_PROFILE}


def is_browser_matched_suite_profile(value):
    return is_dom_matched_suite_profile(value) or is_prototype_matched_suite_profile(value)


def matched_suite_role_sequence(profile):
    """Return the reviewed fixed evaluator sequence for an admitted browser profile."""
    if is_prototype_matched_suite_profile(profile):
        return PROTOTYPE_MATCHED_SUITE_ROLE_SEQUENCE
    if is_dom_matched_suite_profile(profile):
        return DOM_MATCHED_SUITE_ROLE_SEQUENCE
    raise ValueError('unsupported_matched_suite_profile')


def is_active_probe_sql_get_profile(value):
    return value == ACTIVE_PROBE_SQL_GET_PROFILE


def is_active_probe_sql_post_profile(value):
    return value == ACTIVE_PROBE_SQL_POST_PROFILE


def active_probe_sql_get_request_allowed(method, url):
    """Allow only the synthetic SQL fixture's crawl, reset, and role routes."""
    import ipaddress
    from urllib.parse import parse_qsl, urlsplit

    if method != 'GET' or not isinstance(url, str) or len(url) > 2048:
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if (parsed.scheme != 'http' or not parsed.hostname or parsed.username or
            parsed.password or parsed.fragment):
        return False
    try:
        if not ipaddress.ip_address(parsed.hostname).is_loopback:
            return False
    except ValueError:
        if parsed.hostname.casefold() != 'localhost':
            return False
    if parsed.path in {'/', '/app.js', '/missing', '/reset', '/health'}:
        return not parsed.query
    if parsed.path not in {'/vuln/sql-search', '/clean/sql-search'}:
        return False
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    if len(pairs) != 1 or pairs[0][0] != 'q':
        return False
    value = pairs[0][1]
    return (value == '1' or value in {'1 OR 1=1', "'"} or
            (len(value) == 19 and value.startswith('sift-lab-') and
             all(char in '0123456789abcdef' for char in value[9:])))


def active_probe_sql_post_request_allowed(method, url, headers, body):
    """Allow the exact read-only SQL POST fixture routes and q form field."""
    import ipaddress
    from urllib.parse import parse_qsl, urlsplit

    if method not in {'GET', 'POST'} or not isinstance(url, str) or len(url) > 2048:
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if (parsed.scheme != 'http' or not parsed.hostname or parsed.username or
            parsed.password or parsed.fragment):
        return False
    try:
        if not ipaddress.ip_address(parsed.hostname).is_loopback:
            return False
    except ValueError:
        if parsed.hostname.casefold() != 'localhost':
            return False
    if method == 'GET':
        return parsed.path in {'/', '/app.js', '/missing', '/reset', '/health'} and not parsed.query
    if parsed.path not in {'/vuln/sql-search', '/clean/sql-search'} or parsed.query:
        return False
    if (not isinstance(headers, dict) or not isinstance(body, bytes) or
            len(body) > 256):
        return False
    normalized = {str(key).casefold(): str(value).casefold() for key, value in headers.items()}
    if normalized.get('content-type', '').split(';', 1)[0].strip() != 'application/x-www-form-urlencoded':
        return False
    try:
        pairs = parse_qsl(body.decode('ascii'), keep_blank_values=True,
            strict_parsing=True, max_num_fields=1)
    except (UnicodeDecodeError, ValueError):
        return False
    if len(pairs) != 1 or pairs[0][0] != 'q':
        return False
    value = pairs[0][1]
    return (value == '1' or value in {'1 OR 1=1', "'"} or
            (len(value) == 19 and value.startswith('sift-lab-') and
             all(char in '0123456789abcdef' for char in value[9:])))


def allowed_browser_requests(profile):
    if is_cve_range_profile(profile):
        # One extra script: the vulnerable library the page actually fetches.
        return [dict(item) for item in CVE_RANGE_BROWSER_REQUESTS]
    if profile in {'dom_matched_suite_v1', PROTOTYPE_MATCHED_SUITE_PROFILE}:
        return [dict(item) for item in DOM_BROWSER_REQUESTS]
    if is_dom_post_profile(profile):
        return [dict(item) for item in DOM_POST_BROWSER_REQUESTS]
    raise ValueError('unsupported_dom_fixture_profile')


_PROTOTYPE_EFFECT_KEYS = frozenset({
    'state', 'object_prototype_changed', 'canary_inherited',
    'canary_own_property', 'global_prototype_unchanged',
})


def valid_prototype_effect(value, *, allow_not_observed=False, allow_global_pollution=False):
    """Validate the typed, hash-free observation from the disposable PP fixture.

    `allow_global_pollution` admits the one shape the CVE range can produce: the canary is inherited
    from a *shared* prototype while the written object itself is untouched
    (`object_prototype_changed is False`, `global_prototype_unchanged is False`).  It is off by
    default so the object-scoped prototype fixture keeps its reviewed semantics.
    """
    if not isinstance(value, dict) or set(value) != _PROTOTYPE_EFFECT_KEYS:
        return False
    if allow_global_pollution and value.get('state') == 'global_prototype_observed':
        return (value.get('object_prototype_changed') is False and
            value.get('canary_inherited') is True and
            value.get('canary_own_property') is False and
            value.get('global_prototype_unchanged') is False)
    if value.get('state') == 'not_observed':
        return allow_not_observed and value == {
            'state': 'not_observed', 'object_prototype_changed': None,
            'canary_inherited': None, 'canary_own_property': None,
            'global_prototype_unchanged': None,
        }
    return (value.get('state') == 'observed' and
        all(type(value.get(key)) is bool for key in _PROTOTYPE_EFFECT_KEYS - {'state'}))


def valid_prototype_baseline(value):
    return (valid_prototype_effect(value) and
        value.get('object_prototype_changed') is False and
        value.get('canary_inherited') is False and
        value.get('canary_own_property') is False and
        value.get('global_prototype_unchanged') is True)


def valid_dom_post_http_exchange(value, *, submitted):
    """Accept only a hash/shape receipt for the one allowlisted POST; never raw data."""
    if not isinstance(value, dict) or set(value) != _HTTP_EXCHANGE_KEYS:
        return False
    if value.get('raw_request_persisted') is not False or value.get('raw_response_persisted') is not False:
        return False
    if not submitted:
        return (value == {
            'state': 'not_observed', 'method': None, 'route': None, 'status_code': None,
            'redirected': None, 'content_type': None, 'request_bytes': None,
            'response_bytes': None, 'request_sha256': None, 'response_sha256': None,
            'raw_request_persisted': False, 'raw_response_persisted': False,
        })
    if (value.get('state') != 'observed' or value.get('method') != 'POST' or
            value.get('route') != '/echo' or value.get('status_code') != 200 or
            type(value.get('redirected')) is not bool or value.get('redirected') is not False or
            value.get('content_type') != 'application/json'):
        return False
    for key, limit in (('request_bytes', 16384), ('response_bytes', 32768)):
        size = value.get(key)
        if type(size) is not int or not 0 < size <= limit:
            return False
    for key in ('request_sha256', 'response_sha256'):
        digest = value.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest):
            return False
    return True
