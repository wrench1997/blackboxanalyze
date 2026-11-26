"""Resumable read-only SSE from committed task events; no execution side effects."""
import asyncio
import json
from starlette.concurrency import run_in_threadpool
from sqlalchemy.exc import SQLAlchemyError
from .audit_task_store import TaskError,TaskConflict

TERMINAL={'completed','partial','failed','cancelled'}

def resume_cursor(after,last_event_id):
    if last_event_id is None:return after
    if len(last_event_id)>19 or not last_event_id.isascii() or not last_event_id.isdigit():
        raise TaskError('invalid_last_event_id')
    cursor=int(last_event_id)
    if cursor>2**63-1:raise TaskError('invalid_last_event_id')
    if after and after!=cursor:raise TaskError('conflicting_event_cursors')
    return cursor

async def stream_events(store,task_id,cursor,request,*,poll_seconds=.25,heartbeat_seconds=10):
    """Advance cursor only for emitted durable rows; database failure never fabricates IDs."""
    yield 'retry: 1000\n\n'
    loop=asyncio.get_running_loop();last_heartbeat=loop.time()
    while not await request.is_disconnected():
        try:
            rows=await run_in_threadpool(store.event_list,task_id,cursor,100)
            for row in rows:
                if await request.is_disconnected():return
                sequence=row['sequence']
                if sequence<=cursor:raise TaskConflict('non_monotonic_event_cursor')
                data=json.dumps(row,ensure_ascii=False,separators=(',',':'))
                yield f'id: {sequence}\nevent: audit_event\ndata: {data}\n\n'
                cursor=sequence
            task=await run_in_threadpool(store.get,task_id)
        except SQLAlchemyError:
            yield 'event: audit_error\ndata: {"code":"audit_storage_unavailable","retryable":true}\n\n'
            return
        except TaskError:
            yield 'event: audit_error\ndata: {"code":"audit_stream_state_conflict","retryable":false}\n\n'
            return
        if task['status'] in TERMINAL and cursor>=task['revision']:
            data=json.dumps({'status':task['status'],'next_cursor':cursor},separators=(',',':'))
            yield 'event: audit_terminal\ndata: '+data+'\n\n'
            return
        if rows:continue  # Drain backlog before heartbeat or terminal transition.
        if loop.time()-last_heartbeat>=heartbeat_seconds:
            yield ': heartbeat\n\n';last_heartbeat=loop.time()
        await asyncio.sleep(poll_seconds)
