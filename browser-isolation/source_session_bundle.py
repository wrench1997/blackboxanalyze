"""Local fixture's private task-store bridge for the generic container capture."""
import json
import os
import sys
from sqlalchemy import create_engine
from app.audit_task_store import AuditTaskStore


def main():
    try:
        data = sys.stdin.buffer.read(9437185)
        if len(data) > 9437184:
            raise ValueError('input_too_large')
        value = json.loads(data)
        database, task_id = os.environ['BBA_FIXTURE_TASK_DATABASE'], os.environ['BBA_FIXTURE_TASK_ID']
        engine = create_engine('sqlite:///' + database.replace('\\', '/'))
        try:
            store = AuditTaskStore(engine)
            task, result, duplicate = store._record_container_capture_bundle(task_id, value)
        finally:
            engine.dispose()
        safe = {key: result[key] for key in ('schema', 'collector', 'attestation_status', 'classification', 'coverage', 'input_sha256')}
        safe['scripts'] = [{key: row[key] for key in ('source_sha256', 'byte_length', 'parse_status')} for row in result['scripts']]
        safe.update(task_id=task['id'], task_revision=task['revision'], duplicate=duplicate)
        sys.stdout.write(json.dumps(safe, separators=(',', ':')))
    except Exception:
        sys.stderr.write('session_bundle_failed')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
