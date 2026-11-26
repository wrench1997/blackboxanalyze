from app.audit_runtime_contract import seal_execution
from app.audit_bounded_render_oracle import evaluate


def receipts(lane='neutral_constant',error=0):
    rows=[]
    for i in range(2):
        obs={'baseline':{'result_empty':True,'dialogs':0},'submitted':True,'dialog_count':0,'expected_dialog_matches':0,
          'result_text_is_canary':lane=='literal_canary','result_text_is_boolean_false':lane=='boolean_false',
          'result_text_is_neutral_constant':lane=='neutral_constant','result_child_count':0,'page_error_count':error,
          'blocked_requests':0,'browser_source_sha256':'source','fresh_browser_context':True,'probe_nonce_sha256':str(i)}
        rows.append(seal_execution({'session_id':str(i),'task_id':str(i),'target_attestation':{'container_id':str(i),'source_sha256':'source','network':'none','readonly_root':True,'mounts':[]},'observation':obs}))
    return rows


def test_typed_negative_requires_observed_render_not_no_dialog_only():
    for lane in ['literal_canary','boolean_false','neutral_constant']:
        result=evaluate(receipts(lane));assert result['status']=='matched_negative' and result['render_lane']==lane
    assert evaluate(receipts('empty'))['status']=='incomplete'


def test_errors_missing_reset_missing_fields_and_conflicting_shape_fail_closed():
    assert evaluate(receipts(error=1))['status']=='incomplete'
    rows=receipts();rows[1]=rows[0];assert evaluate(rows)['status']=='incomplete'
    rows=receipts();body=dict(rows[0]['body']);body.pop('kind');body['observation']=dict(body['observation'],result_text_is_canary=True);rows[0]=seal_execution(body)
    assert evaluate(rows)['status']=='incomplete'
    rows=receipts();body=dict(rows[0]['body']);body.pop('kind');body['observation']=dict(body['observation']);body['observation'].pop('result_child_count');rows[0]=seal_execution(body)
    assert evaluate(rows)['status']=='incomplete'
