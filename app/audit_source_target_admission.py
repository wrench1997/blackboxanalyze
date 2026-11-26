"""Closed Python-object/source/image/session admission, never website assertions."""
from pathlib import Path
import json,hashlib
from urllib.parse import urlsplit
from .audit_runtime_contract import digest

FIXTURE_SHA='09723e254c16fc478fd69d7ae6472e815cfa236026b1fb4583a8716a1baee258'
PROTOCOL_SHA='d38acf2c34f1032da442501fe0811f881fae0e6b64f5a105c4aaf905b391da60'
IMAGE_ID='sha256:83f487e0a63425e5b4d146fb5e5be574bcbe1b7b843d3ebafdd95eaf7767a7e5'

def admit_source_target(target):
    from .audit_local_fixture import _LIVE
    from .audit_property_holdout_fixture import PropertyHeldoutFixture,TARGET,PAGE
    if type(target) is not PropertyHeldoutFixture:
        raise ValueError('untrusted_source_target_type')
    root=Path(__file__).resolve().parents[1]
    if hashlib.sha256((root/'app/audit_property_holdout_fixture.py').read_bytes()).hexdigest()!=FIXTURE_SHA:
        raise ValueError('source_target_code_drift')
    p=json.loads((root/'research/website_hybrid_plan_execution_v1/property_holdout_v14/protocol.json').read_text())
    pin=p.pop('protocol_sha256')
    if pin!=PROTOCOL_SHA or digest(p)!=pin:raise ValueError('source_target_protocol_drift')
    try:
        origin=urlsplit(target.origin)
        if (origin.scheme!='http' or origin.hostname!='127.0.0.1' or origin.username is not None or origin.password is not None
            or origin.path or origin.query or origin.fragment or not 1<=origin.port<=65535):
            raise ValueError('source_target_origin_invalid')
        if (_LIVE.get(target.session_id) is not target or target.container_id is None
            or target.name!='bba-p14-fixture-'+target.session_id[:12]):
            raise ValueError('source_target_session_unregistered')
        a=target.attestation
        if (a['session_id']!=target.session_id or a['container_id']!=target.container_id or a['image_id']!=IMAGE_ID
            or target.image_id!=IMAGE_ID or a['source_sha256']!=target.script_sha256
            or a['target_implementation_sha256']!=hashlib.sha256(TARGET.encode()).hexdigest()
            or a['page_sha256']!=hashlib.sha256(PAGE.encode()).hexdigest()
            or a['network']!='none' or a['readonly_root'] is not True or a['mounts']!=[]
            or a['intended_transport']!=target.intended_transport):
            raise ValueError('source_target_attestation_mismatch')
        cases=[c for c in p['cases'] if c['source_sha256']==target.script_sha256 and c['intended_transport']==target.intended_transport]
        if len(cases)!=1 or hashlib.sha256(target.script.encode()).hexdigest()!=target.script_sha256:
            raise ValueError('source_target_source_not_pinned')
        if not target.verify():raise ValueError('source_target_not_live')
    except (AttributeError,KeyError,TypeError):raise ValueError('source_target_fields_missing') from None
    return dict(session_id=target.session_id,source_sha256=target.script_sha256,
                intended_transport=target.intended_transport,protocol_sha256=pin,
                purpose='disposable_evaluator_only',independent_product_CVE_proved=False)
