"""Source/reset/effect and actual wire matching, independent of model/labels."""
from .audit_bounded_render_oracle import evaluate as bounded
from .audit_runtime_contract import verify_signed,digest
from .audit_independent_oracle import _verdict

def evaluate(replays):
    if len(replays)!=2 or any(not verify_signed(r,'adapter_execution') for r in replays):
        return {'status':'incomplete','reason':'untrusted_transport_observation'}
    for r in replays:
        body=r['body'];o=body.get('observation',{});a=body.get('target_attestation',{})
        intent=a.get('intended_transport')
        if intent not in {'dom_get','http_post_json','http_post_form'}:
            return {'status':'incomplete','reason':'transport_attestation_missing'}
        browser=o.get('browser_transport');server=o.get('server_transport')
        if not isinstance(browser,list) or not isinstance(server,list):
            return {'status':'incomplete','reason':'transport_receipts_missing'}
        if intent=='dom_get':
            if browser or server:return {'status':'incomplete','reason':'unexpected_native_POST'}
        else:
            if len(browser)!=1 or len(server)!=1 or browser[0]!=server[0]:
                return {'status':'incomplete','reason':'browser_server_wire_mismatch'}
            w=browser[0]
            expected='application/json' if intent=='http_post_json' else 'application/x-www-form-urlencoded'
            if (set(w)!={'method','route','content_type','request_body_sha256','request_bytes','response_body_sha256','response_bytes','status'}
                or w['method']!='POST' or w['route']!='/echo' or w['status']!=200 or w['content_type']!=expected
                or any(not isinstance(w[k],str) or len(w[k])!=64 for k in ['request_body_sha256','response_body_sha256'])
                or not 0<w['request_bytes']<=16384 or not 0<w['response_bytes']<=32768):
                return {'status':'incomplete','reason':'bounded_wire_contract_missing'}
    if len({r['body']['target_attestation']['intended_transport'] for r in replays})!=1:
        return {'status':'incomplete','reason':'mixed_transport_roles'}
    verdict=bounded(replays)
    if verdict['status']=='incomplete':return verdict
    payload={k:v for k,v in verdict.items() if k!='verification_receipt'}
    payload.update(transport_verified=True,transport=replays[0]['body']['target_attestation']['intended_transport'],
                   target_implementation_scope='locally authored synthetic only; not independent product or CVE')
    return _verdict(payload,[r['body'] for r in replays])
