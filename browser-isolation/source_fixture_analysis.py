"""Analyze one observed local-fixture response without creating task evidence."""
import hashlib
import json
import sys

from app.browser_source_analysis import _analyze_script_isolated


def project(capture):
    if (not isinstance(capture, dict) or set(capture) != {'path', 'source'}
            or capture['path'] not in {'/app.js', '/__fixture_inline__.js'} or not isinstance(capture['source'], str)):
        raise ValueError('invalid_fixture_capture')
    raw = capture['source'].encode('utf-8')
    if len(raw) > 1048576:
        raise ValueError('fixture_source_too_large')
    syntax, _ = _analyze_script_isolated(raw)
    return {
        'schema': 'bba-container-source-fixture-analysis-v1',
        'collector': ('container_cdp_network_fixture_client_observation' if capture['path'] == '/app.js'
                      else 'container_cdp_dom_inline_fixture_client_observation'),
        'attestation_status': 'client_observation_only',
        'coverage': ('partial_external_response_fixture_only' if capture['path'] == '/app.js'
                     else 'partial_current_dom_inline_fixture_only'),
        'classification': 'static_surfaces_not_vulnerability_evidence',
        'source_sha256': hashlib.sha256(raw).hexdigest(),
        'byte_length': len(raw),
        'parse_status': syntax['parse_status'],
        'ast_node_count': syntax.get('ast_node_count', 0),
        'surface_count': len(syntax['surfaces']),
    }


def main():
    try:
        data = sys.stdin.buffer.read(2097153)
        if len(data) > 2097152:
            raise ValueError('fixture_input_too_large')
        result = project(json.loads(data))
        sys.stdout.write(json.dumps(result, separators=(',', ':')))
    except Exception:
        sys.stderr.write('fixture_analysis_failed')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
