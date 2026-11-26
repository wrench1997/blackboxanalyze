import json
import pytest
from app.audit_js_request_declarations import fetch_declarations

def test_explicit_post_is_abstract_and_no_private_url_or_value_leaks():
    r=fetch_declarations("fetch('/private-route?secret=credential',{method:'POST',body:privateData});")
    assert r['fetch_count']==1 and r['fetch_method']=='POST' and r['fetch_target_shape']=='path_like'
    assert r['fetch_path_sha256'] is None
    assert not r['runtime_fetch_proved'] and not r['model_send_permission']
    assert not any(t in json.dumps(r) for t in ['private-route','credential','privateData'])

@pytest.mark.parametrize('source',[
 "const fetch=(url,opts)=>0;fetch('/echo',{method:'POST'});",
 "fetch('/echo',{method:chosen});", "fetch('/echo',{method:'POST',...extra});",
 "fetch('/echo',{method:'POST',method:'GET'});", "fetch('/echo');",
 "fetch('/echo',{[key]:'POST',method:'POST'});",
 "fetch('/echo',{method:'P\\u004fST'});",
])
def test_unknown_shadowed_dynamic_default_never_filled(source):
    assert fetch_declarations(source)['fetch_method']=='UNKNOWN'

def test_multiple_calls_keep_order_and_do_not_choose_one_method():
    r=fetch_declarations("fetch('/one',{method:'GET'});fetch('/two',{method:'POST'});")
    assert r['fetch_method']=='UNKNOWN'
    assert [x['method'] for x in r['fetch_declarations']]==['GET','POST']

def test_static_query_free_path_is_bound_by_hash_without_retaining_route():
    import hashlib
    r=fetch_declarations("fetch('/echo',{method:'POST'});")
    assert r['fetch_path_sha256']==hashlib.sha256(b'/echo').hexdigest()
    assert r['fetch_declarations'][0]['path_sha256']==r['fetch_path_sha256']
    assert '/echo' not in json.dumps(r)

def test_json_post_encoding_is_source_observed_only_when_headers_and_body_are_static():
    source="fetch('/echo',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({value:input.value})});"
    row=fetch_declarations(source)['fetch_declarations'][0]
    assert row['content_type_class']=='json'
    assert row['body_encoding']=='json_utf8'
    assert row['runtime_execution']=='not_observed'
    assert row['receiver_identity']=='not_proved'
    assert not any(value in json.dumps(row) for value in ('/echo','input.value','application/json'))

@pytest.mark.parametrize('source',[
    "fetch('/echo',{method:'POST',headers:headers,body:JSON.stringify(input)});",
    "fetch('/echo',{method:'POST',headers:{'Content-Type':'application/json'},body:body});",
    "fetch('/echo',{method:'POST',headers:{'Content-Type':'text/plain'},body:JSON.stringify(input)});",
    "fetch('/echo',{method:'POST',headers:{...headers,'Content-Type':'application/json'},body:JSON.stringify(input)});",
])
def test_dynamic_or_unmatched_post_encoding_remains_not_observed(source):
    row=fetch_declarations(source)['fetch_declarations'][0]
    assert row['body_encoding']=='not_observed'
