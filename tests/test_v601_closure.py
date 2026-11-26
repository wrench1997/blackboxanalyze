from __future__ import annotations
import json
import base64
import hashlib
from pathlib import Path
import subprocess
import pytest
from app.v601_script_projection import project_scripts
from app.v601_browser_model import tokenize

ROOT = Path(__file__).resolve().parents[1]

def ast(source):
    js = """const vm=require('node:vm'),fs=require('node:fs');const x=vm.createContext({Map,Set});
    for(const p of ['extension/vendor/acorn.js','extension/semantic_observation.js'])vm.runInContext(fs.readFileSync(p,'utf8'),x);
    const s=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(x.BlackboxSemantics.analyze(s)));"""
    p = subprocess.run(['node', '-e', js], input=json.dumps(source), capture_output=True,
                       text=True, encoding='utf8',cwd=ROOT,timeout=15)
    assert p.returncode == 0,p.stderr
    return json.loads(p.stdout)

@pytest.mark.parametrize('sink',['html','text'])
def test_AST_lexical_source_alias_sink(sink):
    data=ast(f"(()=>{{const q=new URLSearchParams(location.search).get('opaque');const box=jQuery('#opaque');box.{sink}(q);}})();")
    assert data['flows'][0]['sink']=='jquery_'+sink
    assert data['flows'][0]['runtime_effect']=='not_observed'
    assert data['flows'][0]['syntax']=='expression_node'
    assert 'opaque' not in json.dumps(data)

@pytest.mark.parametrize(('statement','expected_sink'),[
    ("const el=document.getElementById('x');el.innerHTML=q",'dom_inner_html'),
    ("const el=document.getElementById('x');el.outerHTML=q",'dom_outer_html'),
    ("const el=document.getElementById('x');el.insertAdjacentHTML('beforeend',q)",'dom_insert_adjacent_html'),
    ("document.write('<p>',q)",'document_write'),
    ("location.href=q",'location_href'),
    ("location.assign(q)",'location_assign'),
    ("location.replace(q)",'location_replace'),
    ("const el=document.getElementById('x');el.setAttribute('srcdoc',q)",'dom_srcdoc'),
    ("const el=document.getElementById('x');el.setAttribute('onclick',q)",'dom_event_attribute'),
    ("const el=document.getElementById('x');el.setAttribute('href',q)",'dom_url_attribute'),
    ("eval(q)",'eval_code'),
    ("new Function('arg',q)",'eval_code'),
    ("setTimeout(q,0)",'timer_string_code'),
])
def test_AST_reports_bounded_query_flows_to_common_browser_sinks(statement,expected_sink):
    data=ast(f"(()=>{{const q=new URLSearchParams(location.search).get('x');{statement};}})();")
    assert data['state']=='observed'
    assert [flow['sink'] for flow in data['flows']]==[expected_sink]
    assert data['flows'][0]['source']=='url_query'
    assert data['flows'][0]['relation']=='lexical_def_use_candidate'
    assert data['flows'][0]['runtime_effect']=='not_observed'
    assert '"x"' not in json.dumps(data)

@pytest.mark.parametrize('source',[
    "(()=>{const q=new URLSearchParams(location.search).get('x');const location={};location.assign(q);})();",
    "(()=>{const q=new URLSearchParams(location.search).get('x');const document={};document.write(q);})();",
    "(()=>{const q=new URLSearchParams(location.search).get('x');const eval=(value)=>value;eval(q);})();",
    "(()=>{const q=new URLSearchParams(location.search).get('x');const el={};el.textContent=q;})();",
])
def test_AST_does_not_report_shadowed_globals_or_text_only_sink(source):
    assert ast(source)['flows']==[]

def test_backend_preserves_new_sink_as_untrusted_candidate_only():
    p=project_scripts({'schema_version':'bba-script-projection-v2','scripts':[
      {'source_sha256':'a'*64,'semantics':{'state':'observed','flows':[
        {'source':'url_query','sink':'dom_inner_html','relation':'lexical_def_use_candidate',
         'syntax':'expression_node','encoding':'url_search_params_decoded',
         'runtime_effect':'claimed_positive'}]}}]})
    flow=p['scripts'][0]['flows'][0]
    assert flow['sink']=='dom_inner_html'
    assert flow['runtime_effect']=='not_observed'
    assert p['scripts'][0]['source_authentication']=='not_verified'
    assert 'claimed_positive' not in json.dumps(p)

@pytest.mark.parametrize('source',[
    "const q='new URLSearchParams(location.search).get()';jQuery('#x').html(q);",
    "(()=>{const q=new URLSearchParams(location.search).get('x');const b=jQuery('#x');const html='text';b[html](q);})();",
    "(()=>{const q=new URLSearchParams(location.search).get('x');const b=jQuery('#x');function f(q){b.html(q);}})();",
    "(()=>{const URLSearchParams=Other;const q=new URLSearchParams(location.search).get('x');jQuery('#x').html(q);})();",
    "const q=new URLSearchParams(location.search).get('x');let b=jQuery('#x');b=Other;b.html(q);",
    "const q=new URLSearchParams(location.search).get('x');let b=jQuery('#x');if(flag){b=Other;}b.html(q);",
])
def test_no_comment_literal_shadow_reassignment_or_dynamic_property_false_flow(source):
    assert ast(source)['flows']==[]

@pytest.mark.parametrize(('source','expected_source'),[
    ("(()=>{const q=new URLSearchParams(location.search).get('x')||'fallback';jQuery('#x').html(q);})();",'url_query'),
    ("(()=>{const q=`prefix:${new URLSearchParams(location.hash.slice(1)).get('x')}`;document.querySelector('#x').innerHTML=q;})();",'url_fragment'),
])
def test_AST_preserves_source_through_static_literal_composition(source,expected_source):
    flows=ast(source)['flows']
    assert len(flows)==1
    assert flows[0]['source']==expected_source
    assert flows[0]['runtime_effect']=='not_observed'

def test_AST_does_not_merge_distinct_source_families_into_one_flow():
    source="(()=>{const q=flag?location.hash:window.name;document.querySelector('#x').innerHTML=q;})();"
    assert ast(source)['flows']==[]

def test_source_and_vulnerability_family_fixtures_remain_diagnostic_candidates():
    fixture=ROOT/'fixtures'/'v601_source_coverage'
    candidate=ast((fixture/'candidate.js').read_text(encoding='utf8'))
    reference=ast((fixture/'reference.js').read_text(encoding='utf8'))
    negative=ast((fixture/'negative.js').read_text(encoding='utf8'))
    assert candidate['state']=='observed'
    observed={(flow['source'],flow['sink'],flow.get('vulnerability_family_candidate'))
              for flow in candidate['flows']}
    assert observed=={
      ('url_query','dom_inner_html','dom_xss_candidate'),
      ('url_fragment','dom_inner_html','dom_xss_candidate'),
      ('window_name','location_assign','client_side_open_redirect_candidate'),
      ('document_referrer','eval_code','client_side_code_injection_candidate'),
      ('web_storage','dom_url_attribute','unsafe_dom_url_assignment_candidate'),
      ('post_message','document_write','dom_xss_candidate'),
      ('form_value','dom_insert_adjacent_html','dom_xss_candidate'),
    }
    assert reference['flows']==[]
    assert negative['flows']==[]
    assert all(flow['relation']=='lexical_def_use_candidate' and
               flow['runtime_effect']=='not_observed' for flow in candidate['flows'])
    projected=project_scripts({'schema_version':'bba-script-projection-v2','scripts':[
      {'source_sha256':'a'*64,'semantics':candidate}]})
    flows=projected['scripts'][0]['flows']
    assert {(flow['source'],flow['sink'],flow.get('vulnerability_family_candidate'))
            for flow in flows}==observed
    assert projected['scripts'][0]['source_authentication']=='not_verified'
    assert all(flow['runtime_effect']=='not_observed' for flow in flows)
    encoded=json.dumps(projected)
    assert all(literal not in encoded for literal in ('fragmentValue','storedDestination','referredFrom','formValue'))
    contract=tokenize({'script_projection':projected},[{'method':'GET'}])
    assert contract['candidate_flow_count']==len(flows)
    assert contract['trusted_flow_count']==0
    assert contract['input_provenance']=='candidate_projection_no_authenticated_semantics'
    assert not any(family in token for family in (
      'dom_xss_candidate','client_side_open_redirect_candidate',
      'client_side_code_injection_candidate','unsafe_dom_url_assignment_candidate')
      for token in contract['tokens'])

def test_parse_error_stays_unknown():
    assert ast('const = ;')['state']=='unknown'

def test_backend_does_not_trust_claimed_library_or_runtime_answer():
    p=project_scripts({'schema_version':'bba-script-projection-v1','scripts':[
      {'source_sha256':'a'*64,'library':{'name':'jquery','version':'3.4.1'},
       'semantics':{'state':'observed','flows':[{'source':'url_query','sink':'jquery_html',
          'relation':'lexical_def_use_candidate','runtime_effect':'confirmed_positive'}]}}]})
    assert p['scripts'][0]['library'] is None
    assert p['scripts'][0]['flows'][0]['runtime_effect']=='not_observed'
    assert p['source_authentication']=='not_verified'
    assert 'confirmed_positive' not in json.dumps(p)

def test_v2_browser_sri_claim_is_preserved_as_unverified_candidate_only():
    p=project_scripts({'schema_version':'bba-script-projection-v2','scripts':[
      {'kind':'external','source_sha256':'0925e8ad7bd971391a8b1e98be8e87a6971919eb5b60c196485941c3c1df089a',
       'source_authentication':'runtime_sri_verified_candidate','runtime_load_trusted':True,
       'runtime_load_matches_current_source':True,'sri_match':True,
       'library':{'name':'fake','version':'9.9'},'semantics':{'state':'not_observed','flows':[]}},
      {'kind':'inline','source_sha256':'b'*64,'source_authentication':'inline_csp_hash_candidate',
       'semantics':{'state':'observed','flows':[{'source':'url_query','sink':'jquery_html',
         'relation':'lexical_def_use_candidate','runtime_effect':'claimed_positive'}]}}]})
    external,inline=p['scripts']
    assert external['library']['version']=='3.4.1'
    assert external['source_attestation_candidate']=='runtime_sri_claim_unverified'
    assert external['runtime_load_claim_unverified'] is True
    assert inline['source_attestation_candidate']=='inline_csp_claim_unverified'
    assert inline['flows'][0]['runtime_effect']=='not_observed'
    assert p['source_authentication']=='not_verified'
    assert 'claimed_positive' not in json.dumps(p)

def test_unverified_source_sink_candidates_do_not_enter_checkpoint_tokens():
    s={'script_projection':{'schema_version':'bba-bridge-script-projection-v2',
        'source_authentication':'not_verified','runtime_oracle':'not_observed','scripts':[{'flows':[
        {'sink':'jquery_html','syntax':'expression_node','encoding':'url_search_params_decoded',
         'encoding_observed_candidate':'url_percent'}]}]}}
    c=tokenize(s,[{'method':'GET'}])
    assert 'surface_surface_context=html_dom' not in c['tokens']
    assert 'surface_encoding_observed=url_percent' not in c['tokens']
    assert 'surface_surface_syntax_observed=expression_node' not in c['tokens']
    assert 'surface_belief_state=uncertain' in c['tokens']
    assert c['schema_version']=='bba-pg384-browser-adapter-v3'
    assert c['observed_axes']==['belief_state','method']
    assert c['candidate_flow_count']==1 and c['trusted_flow_count']==0
    assert c['input_provenance']=='candidate_projection_no_authenticated_semantics'
    assert len(c['missing_axes'])==11
    assert 'response_shape_observed' in c['missing_axes']
    assert not c['complete_input']
    assert not any('marker' in t or 'typed_effect' in t for t in c['tokens'])

def test_attested_source_sink_flow_is_bound_before_adapter_use():
    digest='712e1b9fe890c44a3b58a0d02f91d8f7f66f1ee1d140cb046f08674ed0529bc6'
    sri='sha256-'+base64.b64encode(bytes.fromhex(digest)).decode('ascii')
    url='http://127.0.0.1:18761/app/candidate.js'
    binding=hashlib.sha256(json.dumps([url,sri],separators=(',',':')).encode()).hexdigest()
    row={'kind':'external','source_sha256':digest,
        'source_authentication':'runtime_sri_verified_candidate','runtime_load_trusted':True,
        'runtime_load_matches_current_source':True,'runtime_load_binding_sha256':binding,
        'current_source_binding_sha256':binding,
        'integrity_metadata_sha256':hashlib.sha256(sri.encode()).hexdigest(),
        'integrity_algorithm':'sha256','sri_match':True,
        'semantics':{'state':'observed','flows':[{'source':'url_query','sink':'jquery_text',
            'relation':'lexical_def_use_candidate','syntax':'expression_node',
            'encoding':'url_search_params_decoded','runtime_effect':'claimed_positive'}]}}
    projection=project_scripts({'schema_version':'bba-script-projection-v2','scripts':[row]},
        request_context={'browser_extension_origin_allowlisted':True,'extension_id_sha256':'a'*64})
    assert projection['source_authentication']=='source_attested'
    assert projection['scripts'][0]['flows'][0]['source_binding']=='verified_runtime_sri_source_bytes'
    assert projection['scripts'][0]['flows'][0]['sink']=='jquery_html'
    assert projection['scripts'][0]['flows'][0]['relation']=='server_attested_source_semantics_v1'
    assert 'claimed_positive' not in json.dumps(projection)
    c=tokenize({'script_projection':projection},[{'method':'GET'}])
    assert c['trusted_flow_count']==1
    assert c['candidate_flow_count']==1
    assert c['input_provenance']=='server_verified_source_attested_projection'
    assert 'surface_surface_context=html_dom' in c['tokens']
    assert 'surface_encoding_observed=url_percent' not in c['tokens']
    assert 'surface_surface_syntax_observed=expression_node' in c['tokens']
    assert c['source_authentication']=='source_attested'
    assert c['runtime_oracle']=='not_observed'
    assert not c['complete_input']

def test_adapter_rejects_unknown_projection_schema_without_using_claimed_flows():
    s={'script_projection':{'schema_version':'unversioned','source_authentication':'not_verified',
      'runtime_oracle':'not_observed','scripts':[{'flows':[{'sink':'jquery_html','syntax':'expression_node',
        'encoding_observed_candidate':'url_percent'}]}]}}
    c=tokenize(s,[{'method':'GET'}])
    assert c['observed_axes']==['method']
    assert 'surface_surface_context=html_dom' not in c['tokens']
    assert 'surface_encoding_observed=url_percent' not in c['tokens']
    assert 'surface_surface_syntax_observed=expression_node' not in c['tokens']
    assert c['missing_axes'][-1]=='surface_syntax_observed' or 'surface_syntax_observed' in c['missing_axes']

def test_sidepanel_reports_effective_ask_gate_and_all_missing_axes():
    source=(ROOT/'extension'/'sidepanel.js').read_text(encoding='utf8')
    assert '有效动作:' in source
    assert '模型 next_action 建议' in source
    assert 'adapter.missing_axes' in source
    assert 'a.axis' in source and 'a.observation_state' in source
    assert 'model.forward_passes' in source
    assert '有效动作=${effectiveAction}' in source
    assert '依赖 / source-sink 证据状态' in source
    assert 'scriptProjection.source_authentication' in source
    assert 'scriptProjection.runtime_oracle' in source
    assert '权重未加载`' not in source

def test_bridge_health_badge_uses_the_configured_bridge_port():
    source=(ROOT/'extension'/'sidepanel.js').read_text(encoding='utf8')
    health=source[source.index('async function checkBridgeHealth() {'):
                  source.index('\nasync function loadConfig()', source.index('async function checkBridgeHealth() {'))]
    assert 'new URL(appConfig.localBridge)' in health
    assert '`${bridgePort} 在线`' in health
    assert '`${bridgePort} 离线`' in health
    assert 'lbl.textContent = "8861 在线"' not in health
    assert 'lbl.textContent = "8861 离线"' not in health

def test_sidepanel_report_card_renders_effective_ask_and_each_missing_axis():
    source=(ROOT/'extension'/'sidepanel.js').read_text(encoding='utf8')
    start=source.index('function renderCustomModelReportCard(result) {')
    end=source.index('\n}\n\n\n// 🌟 Action B', start)+2
    renderer=source[start:end]
    missing=['filter_class','filter_state','history_action','response_shape_observed',
             'step_budget','surface_shape_observed']
    result={'finding_status':'not_evaluated','model_descriptor':{'checkpoint_status':'loaded_cpu',
              'checkpoint_name':'pg384_seed_38101','architecture':'causal_moe_rule_ir'},
            'browser_model':{'effective_action':'ask','effective_safe_to_send':False,
              'finding_status':'not_evaluated','forward_passes':1,
              'adapter':{'schema_version':'bba-pg384-browser-adapter-v2',
                'observed_axes':['method','parameter_role'],'missing_axes':missing},
              'advisory_slots':{'next_action':'select_probe_variant'}},
            'ask_queries':[{'ask_type':'ASK_MODEL_AXIS','axis':axis,
              'observation_state':'not_observed','method':'OBSERVE','route_id':'page_surface',
              'prompt':'请补充该轴的抽象观测。'} for axis in missing],
            'page_surface_projection':{'script_projection':{
              'state':'candidate_projection','library_identity':'catalog_digest_candidate',
              'script_semantics':'ast_candidate_observed','source_authentication':'not_verified',
              'runtime_oracle':'not_observed','raw_source_returned':False,
              'collection_network_requests':0,'scripts':[{'kind':'inline',
                'source_sha256':'a'*64,'library':None,'source_attestation_candidate':'not_verified',
                'flows':[{'source':'url_query','sink':'jquery_html','vulnerability_family_candidate':'dom_xss_candidate','runtime_effect':'not_observed'}]}]}},
            'parameter_role_matrix':{},'verified_findings':[],'abstracted_routes_count':0}
    harness="""const vm=require('node:vm');const p=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const container={scrollHeight:1,appendChild(card){this.card=card}};
const document={getElementById(){return container},createElement(){return {}}};
const escapeHtml=(v)=>String(v??'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\"/g,'&quot;').replace(/'/g,'&#39;');
vm.runInNewContext(p.renderer+';renderCustomModelReportCard(p.result);',{document,escapeHtml,p});
process.stdout.write(container.card.innerHTML);"""
    proc=subprocess.run(['node','-e',harness],input=json.dumps({'renderer':renderer,'result':result}),
        capture_output=True,text=True,encoding='utf8',cwd=ROOT,timeout=15)
    assert proc.returncode==0,proc.stderr
    html=proc.stdout
    assert '有效动作:' in html and '<strong style="color:#d29922;">ask</strong>' in html
    assert '允许发送: <code>false</code>' in html
    assert 'CPU 前向: <code>1</code>' in html
    assert '依赖身份: <code>catalog_digest_candidate</code>' in html
    assert 'JS 语义: <code>ast_candidate_observed</code>' in html
    assert '来源认证: <code>not_verified</code>' in html
    assert 'typed runtime oracle: <code>not_observed</code>' in html
    assert 'url_query → jquery_html' in html
    assert 'candidate type dom_xss_candidate' in html
    assert 'runtime effect <code>not_observed</code>' in html
    assert '原始源码返回: <code>false</code>' in html
    assert '模型 next_action 建议: <code>select_probe_variant</code>（仅候选；不覆盖有效门控）' in html
    for axis in missing:
        assert axis in html
        assert f'缺失轴 {axis} · not_observed' in html

def test_full_content_extractor_calls_semantic_projection():
    vendor=ROOT/'fixtures/v600_jquery_xss_lab/vendor/jquery-3.4.1.min.js'
    data={'page_url':'http://127.0.0.1:8080/observed?q=%20','html':"<script src='/vendor/q.js'></script><script>const q=new URLSearchParams(location.search).get('note');jQuery('#x').html(q);</script>",
          'libraries':{'/vendor/q.js':vendor.read_text()}}
    p=subprocess.run(['node','scripts/v601_semantic_harness.js'],input=json.dumps(data),capture_output=True,
                     text=True,encoding='utf8',cwd=ROOT,timeout=15)
    assert p.returncode==0,p.stderr
    surface=json.loads(p.stdout)['surface']['script_projection']
    assert surface['scripts'][0]['library']['version']=='3.4.1'
    assert surface['scripts'][1]['semantics']['flows'][0]['sink']=='jquery_html'
    assert surface['scripts'][1]['encoding_observed_candidate']=='url_percent'
    assert vendor.read_text()[:80] not in p.stdout

def test_runtime_sri_and_inline_csp_candidates_are_reported_without_source_bytes():
    vendor=ROOT/'fixtures/v600_jquery_xss_lab/vendor/jquery-3.4.1.min.js'
    raw=vendor.read_bytes()
    sri='sha256-'+base64.b64encode(hashlib.sha256(raw).digest()).decode()
    inline="(()=>{const q=new URLSearchParams(location.search).get('n');jQuery('#x').html(q);})();"
    inline_hash='sha256-'+base64.b64encode(hashlib.sha256(inline.encode()).digest()).decode()
    html=("<html><head><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; "
          "script-src 'self' '"+inline_hash+"'\"></head><body>"
          "<script src=\"/vendor/jquery-3.4.1.min.js\" integrity=\""+sri+"\"></script>"
          "<script>"+inline+"</script></body></html>")
    data={'page_url':'http://127.0.0.1:8080/observed?n=%20','html':html,
          'libraries':{'/vendor/jquery-3.4.1.min.js':raw.decode()},'trusted_script_load':True}
    p=subprocess.run(['node','scripts/v601_semantic_harness.js'],input=json.dumps(data),capture_output=True,
                     text=True,encoding='utf8',cwd=ROOT,timeout=15)
    assert p.returncode==0,p.stderr
    projection=json.loads(p.stdout)['surface']['script_projection']
    external,inline_row=projection['scripts']
    assert projection['schema_version']=='bba-script-projection-v2'
    assert external['source_authentication']=='runtime_sri_verified_candidate'
    assert external['runtime_load_trusted'] is True and external['sri_match'] is True
    assert external['runtime_load_matches_current_source'] is True
    expected_binding=hashlib.sha256(json.dumps(
        ['http://127.0.0.1:8080/vendor/jquery-3.4.1.min.js',sri],separators=(',',':')).encode()).hexdigest()
    assert external['runtime_load_binding_sha256']==expected_binding
    assert external['current_source_binding_sha256']==expected_binding
    assert external['integrity_metadata_sha256']==hashlib.sha256(sri.encode()).hexdigest()
    assert sri not in p.stdout and '127.0.0.1:8080/vendor/jquery-3.4.1.min.js' not in p.stdout
    assert inline_row['source_authentication']=='inline_csp_hash_candidate'
    assert inline_row['semantics']['flows'][0]['sink']=='jquery_html'
    assert inline_row['encoding_observed_candidate']=='url_percent'
    assert raw[:80].decode() not in p.stdout

def test_sri_candidate_requires_load_event_url_to_match_current_script_source():
    vendor=ROOT/'fixtures/v600_jquery_xss_lab/vendor/jquery-3.4.1.min.js'
    raw=vendor.read_bytes()
    sri='sha256-'+base64.b64encode(hashlib.sha256(raw).digest()).decode()
    html=("<script src='/vendor/jquery.js' integrity=\""+sri+"\"></script>"
          "<script>const q=new URLSearchParams(location.search).get('n');jQuery('#x').html(q);</script>")
    data={'page_url':'http://127.0.0.1:8080/observed?n=%20','html':html,
          'libraries':{'/vendor/jquery.js':raw.decode(),'/vendor/other.js':raw.decode()},
          'trusted_script_load':True,'mutate_after_load':{'src':'/vendor/other.js'}}
    p=subprocess.run(['node','scripts/v601_semantic_harness.js'],input=json.dumps(data),capture_output=True,
                     text=True,encoding='utf8',cwd=ROOT,timeout=15)
    assert p.returncode==0,p.stderr
    external=json.loads(p.stdout)['surface']['script_projection']['scripts'][0]
    assert external['runtime_load_trusted'] is True
    assert external['runtime_load_matches_current_source'] is False
    assert external['runtime_load_binding_sha256']!=external['current_source_binding_sha256']
    assert external['sri_match'] is True
    assert external['source_authentication']=='not_verified'
