"""Fixture-only bundle projection; raw script text remains in process memory."""
import json
import os
import sys
import uuid

from app.browser_source_analysis import analyze_capture


def main():
    try:
        data = sys.stdin.buffer.read(2097153)
        if len(data) > 2097152:
            raise ValueError('input_too_large')
        value = json.loads(data)
        if not isinstance(value, dict) or set(value) not in ({'dom', 'external', 'inline', 'network'},
                {'dom', 'external', 'inline', 'network', 'scheme'}, {'dom', 'sources', 'inline', 'network', 'profile'}):
            raise ValueError('invalid_fixture')
        multi = value.get('profile') == 'multi'
        if 'profile' in value and not multi:
            raise ValueError('invalid_fixture_profile')
        scheme = value.get('scheme', 'http')
        if scheme not in {'http', 'https'}:
            raise ValueError('invalid_fixture_scheme')
        network = value['network']
        paths = ['/fixture-a.js', '/fixture-b.js'] if multi else ['/app.js']
        page_path = '/multi-fixture' if multi else '/'
        expected = [{'type': 'Document', 'path': page_path, 'status': 200, 'method': 'GET'}] + [
                    {'type': 'Script', 'path': path, 'status': 200, 'method': 'GET'} for path in paths]
        if not isinstance(network, list) or len(network) != len(expected) or any(row not in network for row in expected):
            raise ValueError('fixture_network_incomplete')
        sources = value['sources'] if multi else [{'path': '/app.js', 'source': value['external']}]
        if (not isinstance(sources, list) or len(sources) != len(paths) or
                any(not isinstance(row, dict) or set(row) != {'path', 'source'} for row in sources) or
                sorted(row['path'] for row in sources) != sorted(paths)):
            raise ValueError('fixture_sources_invalid')
        origin = 'https://bba-target:8443' if scheme == 'https' else 'http://bba-target:8080'
        capture = {'capture_id': str(uuid.uuid4()), 'origin': origin, 'page_path': page_path,
                   'dom': value['dom'], 'omitted_script_count': 0,
                   'scripts': sources + [
                               {'path': '/__dom__/inline-script/1.js', 'source': value['inline'],
                                'source_kind': 'dom_inline_script'}]}
        database = os.environ.get('BBA_FIXTURE_TASK_DATABASE')
        task_id = os.environ.get('BBA_FIXTURE_TASK_ID')
        if bool(database) != bool(task_id):
            raise ValueError('fixture_task_binding_incomplete')
        if database:
            from sqlalchemy import create_engine
            from app.audit_task_store import AuditTaskStore
            engine = create_engine('sqlite:///' + database.replace('\\', '/'))
            try:
                store = AuditTaskStore(engine)
                task, result, duplicate = store._record_container_browser_source(task_id, capture)
                observations = [{'kind': 'request', 'method': row['method'], 'path': row['path'],
                                 'query_keys': [], 'resource_type': 'mainFrame' if row['type'] == 'Document' else 'script',
                                 'status': row['status']} for row in network]
                task, network_duplicate = store.record_browser_observations(task_id, str(uuid.uuid4()), observations,
                    source='container_cdp_fixture_observation')
            finally:
                engine.dispose()
        else:
            result = analyze_capture(capture, origin, collector='container_cdp_dom_and_network_partial')
        safe = {key: result[key] for key in ('schema', 'collector', 'attestation_status',
                'classification', 'coverage', 'input_sha256')}
        safe['scripts'] = [{key: row[key] for key in ('source_sha256', 'byte_length', 'parse_status')}
                           for row in result['scripts']]
        safe['inline_event_handler_count'] = result['dom']['inline_event_handler_count']
        if database:
            safe['task_id'] = task['id']
            safe['task_revision'] = task['revision']
            safe['duplicate'] = duplicate
            safe['network_duplicate'] = network_duplicate
        sys.stdout.write(json.dumps(safe, separators=(',', ':')))
    except Exception:
        sys.stderr.write('fixture_bundle_failed')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
