"""Private conversion of bounded container observations into task-store shapes.

This is not an HTTP API or proof of a trusted browser. Its caller must bind the
capture to a real authorized session; the task store independently validates it.
"""
import uuid


def prepare_container_capture(task, value):
    keys = {'capture_id', 'page_path', 'sources', 'inline', 'dom', 'omitted', 'network', 'coverage'}
    if not isinstance(task, dict) or task.get('status') != 'created' or not isinstance(task.get('config'), dict) or not task['config'].get('scope_contract'):
        raise ValueError('container_capture_task_unavailable')
    if not isinstance(value, dict) or set(value) != keys or value['coverage'] != 'partial':
        raise ValueError('container_capture_invalid')
    try:
        if str(uuid.UUID(value['capture_id'])) != value['capture_id']:
            raise ValueError
    except (ValueError, TypeError, AttributeError):
        raise ValueError('container_capture_id_invalid') from None
    sources, inline, network, omitted = value['sources'], value['inline'], value['network'], value['omitted']
    if (not isinstance(sources, list) or not isinstance(inline, list) or len(sources) + len(inline) > 32 or
            not isinstance(network, list) or not 1 <= len(network) <= 100 or
            type(omitted) is not int or not 0 <= omitted <= 100000):
        raise ValueError('container_capture_invalid')
    observations = []
    resource_types = {'Document': 'mainFrame', 'Script': 'script', 'XHR': 'xhr', 'Fetch': 'fetch',
        'Stylesheet': 'stylesheet', 'Image': 'image', 'Font': 'font', 'Media': 'media', 'Other': 'other'}
    for row in network:
        if (not isinstance(row, dict) or set(row) != {'type', 'path', 'status', 'method'} or
                row['type'] not in resource_types or row['method'] != 'GET' or type(row['status']) is not int or not 100 <= row['status'] <= 599):
            raise ValueError('container_capture_network_invalid')
        observations.append({'kind': 'request', 'method': 'GET', 'path': row['path'], 'query_keys': [],
            'resource_type': resource_types[row['type']], 'status': row['status']})
    if not any(row['type'] == 'Document' and row['path'] == value['page_path'] and row['status'] == 200 for row in network):
        raise ValueError('container_capture_document_missing')
    scripts = []
    for row in sources:
        if (not isinstance(row, dict) or set(row) != {'path', 'source', 'bytes'} or
                not isinstance(row['source'], str) or type(row['bytes']) is not int or
                len(row['source'].encode('utf-8')) != row['bytes'] or
                not any(item['type'] == 'Script' and item['path'] == row['path'] and item['status'] == 200 for item in network)):
            raise ValueError('container_capture_script_invalid')
        scripts.append({'path': row['path'], 'source': row['source']})
    for index, source in enumerate(inline, 1):
        if not isinstance(source, str):
            raise ValueError('container_capture_script_invalid')
        scripts.append({'path': f'/__dom__/inline-script/{index}.js', 'source': source, 'source_kind': 'dom_inline_script'})
    capture = {'capture_id': value['capture_id'], 'origin': task['target_origin'], 'page_path': value['page_path'],
        'dom': value['dom'], 'scripts': scripts, 'omitted_script_count': omitted}
    return capture, observations
