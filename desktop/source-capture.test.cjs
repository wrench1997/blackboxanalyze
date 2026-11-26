'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {EventEmitter}=require('node:events');
const vm=require('node:vm');
const {BrowserSourceCapture,DOM_SHAPE,bindScriptSurfaces}=require('./source-capture.cjs');
const origin='http://127.0.0.1:19793';
function fixture(options={}){
  const contents=new EventEmitter(),debuggerApi=new EventEmitter(),commands=[];
  let domCapture={dom:{element_count:10,form_count:1,control_count:1,link_count:0,
    script_element_count:1,inline_event_handler_count:0},
    script_inventory:[{executable:true,srcPresent:true,srcUrl:origin+'/app.js'}],
    script_inventory_truncated_count:0};
  contents.debugger=debuggerApi;let currentUrl=origin+'/candidate?token=not-captured';contents.getURL=()=>currentUrl;
  contents.mainFrame={frameTreeNodeId:7,parent:null,url:contents.getURL(),processId:3,routingId:5};
  contents.executeJavaScript=async()=>{throw new Error('source capture must use the isolated CDP world');};
  debuggerApi.attach=()=>{};debuggerApi.isAttached=()=>true;
  debuggerApi.sendCommand=async(name,args)=>{
    commands.push({name,args});
    if(name==='Page.getFrameTree')return {frameTree:{frame:{id:'main'}}};
    if(name==='Page.createIsolatedWorld')return {executionContextId:43};
    if(name==='Runtime.evaluate')return args?.expression===DOM_SHAPE?
      {result:{value:domCapture}}:{result:{value:true}};
    if(name==='Debugger.getScriptSource'){
      if(args.scriptId==='runtime-noop-unavailable')throw new Error('script source released');
      return {scriptSource:args.scriptId==='huge'?'x'.repeat(1048577):
        args.scriptId.includes('noop')?'void 0':'node.textContent=input;'};
    }
    return {};
  };
  const collector=new BrowserSourceCapture(contents,options);
  const parsed=(id,url=origin+'/app.js',frame='main',extra={})=>debuggerApi.emit('message',{},'Debugger.scriptParsed',{
    scriptId:id,url,executionContextAuxData:{frameId:frame,isDefault:true},...extra});
  return {collector,contents,debuggerApi,commands,parsed,
    setDOMCapture(value){domCapture=value;},
    setURL(value){currentUrl=value;contents.mainFrame={...contents.mainFrame,url:value};}};
}
test('isolated DOM snapshot captures bounded abstract form topology without field or action values',()=>{
  const all=[];
  const element=(tag,attrs={},parent=null)=>{
    const normalized=Object.fromEntries(Object.entries(attrs).map(([key,value])=>[key,String(value)]));
    const node={tagName:tag.toUpperCase(),parentElement:parent,children:[],childNodes:[],id:normalized.id||'',
      className:normalized.class||'',attributes:Object.entries(normalized).map(([name,value])=>({name,value})),
      getAttribute(name){return Object.hasOwn(normalized,name)?normalized[name]:null;},
      hasAttribute(name){return Object.hasOwn(normalized,name);}};
    if(parent)parent.children.push(node);all.push(node);return node;
  };
  const html=element('html',{lang:'en'}),head=element('head',{},html),body=element('body',{},html);
  const form=element('form',{method:'post',action:'/account/private?token=RAW_ACTION_VALUE',
    enctype:'multipart/form-data',id:'PRIVATE_FORM_ID'},body);
  const text=element('input',{type:'text',name:'PRIVATE_TEXT_NAME',value:'PRIVATE_TEXT_VALUE',required:''},form);
  const password=element('input',{type:'password',name:'PRIVATE_PASSWORD_NAME',value:'PRIVATE_PASSWORD_VALUE',required:''},form);
  const hidden=element('input',{type:'hidden',name:'PRIVATE_CSRF_NAME',value:'PRIVATE_CSRF_VALUE'},form);
  const select=element('select',{multiple:'',name:'PRIVATE_SELECT_NAME'},form);
  const submit=element('button',{type:'submit',formmethod:'get',name:'PRIVATE_SUBMIT_NAME'},form);
  const visibleLink=element('a',{href:'/orders'},body);visibleLink.innerText='Order history';
  visibleLink.getClientRects=()=>[{}];visibleLink.getBoundingClientRect=()=>({width:80,height:20});
  const hiddenLink=element('a',{href:'/private'},body);hiddenLink.innerText='HIDDEN_PRIVATE_LINK_LABEL';
  hiddenLink.getClientRects=()=>[];hiddenLink.getBoundingClientRect=()=>({width:0,height:0});
  form.elements=[text,password,hidden,select,submit];
  const external=element('form',{method:'get',action:'https://private.invalid/private/path?token=RAW_EXTERNAL_VALUE',
    enctype:'text/plain'},body);
  const url=element('input',{type:'url',name:'PRIVATE_URL_NAME',value:'PRIVATE_URL_VALUE'},external);
  external.elements=[url];
  const defaultForm=element('form',{},body);defaultForm.elements=[];
  const byTag=tag=>all.filter(node=>node.tagName.toLowerCase()===tag);
  const document={doctype:{},documentElement:html,title:'PRIVATE_PAGE_TITLE',scripts:[],forms:[form,external,defaultForm],
    querySelectorAll(selector){
      if(selector==='*')return all;
      if(selector==='a[href]')return [visibleLink,hiddenLink];
      if(selector==='input,textarea,select,button')return all.filter(node=>['INPUT','TEXTAREA','SELECT','BUTTON'].includes(node.tagName));
      if(selector==='body > header,body > nav,body > main,body > section,body > footer')return [];
      return byTag(selector);
    }};
  const location={href:'http://127.0.0.1:19793/candidate?token=RAW_PAGE_QUERY',origin:'http://127.0.0.1:19793',
    pathname:'/candidate',search:'?token=RAW_PAGE_QUERY'};
  const capture=vm.runInNewContext(DOM_SHAPE,{document,location,URL,URLSearchParams,TextEncoder,
    getComputedStyle:()=>({display:'block',visibility:'visible',opacity:'1'})});
  assert.equal(capture.dom.form_count,3);
  assert.equal(capture.navigation.form_inventory_omitted_count,0);
  assert.deepEqual(Array.from(capture.navigation_target_labels),['Order history','']);
  assert.deepEqual(Array.from(capture.navigation.form_inventory,form=>({id:form.form_id,method:form.method_class,
    action:form.action_relation,enctype:form.enctype_class,control_count:form.control_count,
    required:form.required_count,submit:form.submit_count,controls:{...form.control_type_counts},
    overrides:{...form.submitter_override_counts}})),[
    {id:'form_1',method:'post',action:'same_origin',enctype:'multipart',control_count:5,required:2,submit:1,
      controls:{text:1,password:1,email:0,search:0,url_input:0,tel:0,number:0,hidden:1,checkbox:0,radio:0,file:0,submit:1,image:0,reset:0,button:0,select_one:0,select_multiple:1,textarea:0,other:0},
      overrides:{formaction:0,formmethod:1,formenctype:0}},
    {id:'form_2',method:'get',action:'cross_origin',enctype:'text_plain',control_count:1,required:0,submit:0,
      controls:{text:0,password:0,email:0,search:0,url_input:1,tel:0,number:0,hidden:0,checkbox:0,radio:0,file:0,submit:0,image:0,reset:0,button:0,select_one:0,select_multiple:0,textarea:0,other:0},
      overrides:{formaction:0,formmethod:0,formenctype:0}},
    {id:'form_3',method:'get',action:'default_document',enctype:'urlencoded',control_count:0,required:0,submit:0,
      controls:{text:0,password:0,email:0,search:0,url_input:0,tel:0,number:0,hidden:0,checkbox:0,radio:0,file:0,submit:0,image:0,reset:0,button:0,select_one:0,select_multiple:0,textarea:0,other:0},
      overrides:{formaction:0,formmethod:0,formenctype:0}},
  ]);
  const serialized=JSON.stringify(capture);
  for(const secret of ['PRIVATE_','private.invalid','RAW_ACTION_VALUE','RAW_EXTERNAL_VALUE','RAW_PAGE_QUERY','/account/private'])
    assert.equal(serialized.includes(secret),false,`DOM snapshot leaked ${secret}`);
});
test('source capture uses parsed top-frame same-origin sources, no fetch or query values',async()=>{
  const f=fixture();f.parsed('valid');f.parsed('external','https://cdn.example.net/vendor.js');
  f.parsed('iframe',origin+'/frame.js','child');f.parsed('spoofed',origin+'/fake.js','main',{hasSourceURL:true});
  f.parsed('huge');f.parsed('missing-url','', 'main',{scriptLanguage:'JavaScript',isModule:false,isLiveEdit:false,
    embedderName:'private-embedder-label',sourceMapURL:'https://private.invalid/secret.map',
    stackTrace:{callFrames:[{scriptId:'valid',url:'https://private.invalid/secret.js',functionName:'privateFn'}]},length:1024});
  const result=await f.collector.capture(origin);
  assert.equal(result.page_path,'/candidate');
  // A cross-origin script is now captured rather than dropped: on a real site that is
  // where the page's behaviour lives. It gets a synthetic key and its URL travels in
  // `external_scripts`, so the path never pretends to be a resolvable address.
  assert.deepEqual(result.scripts,[
    {path:'/app.js',source:'node.textContent=input;'},
    {path:'/__external__/script/1.js',source:'node.textContent=input;',
      source_kind:'external_script'},
    {path:'/__runtime__/url-missing-main-frame/1.js',source:'node.textContent=input;',
      source_kind:'runtime_url_missing_main_frame'},
  ]);
  assert.deepEqual(result.external_scripts,[
    {url:'https://cdn.example.net/vendor.js',origin_relation:'cross_origin'},
  ]);
  assert.equal(result.omitted_script_count,2);
  assert.equal(result.script_dom_binding.state,'partial');
  assert.equal(result.script_dom_binding.matched_external_count,1);
  assert.equal(result.script_dom_binding.unmatched_runtime_count,4);
  assert.deepEqual(result.script_dom_binding.unmatched_dom_reason_counts,{
    source_unavailable:0,external_source_out_of_scope_or_unsupported:0,
    external_source_not_runtime_matched:0,inline_source_not_runtime_matched:0,
    dom_source_unavailable:0,inventory_truncated:0});
  assert.deepEqual(result.script_dom_binding.unmatched_runtime_reason_counts,{
    source_url_marker_excluded:1,script_url_missing:1,script_url_out_of_scope_or_unsupported:0,source_count_limit:0,
    // The cross-origin script is captured now, so it is no longer "out of scope"; it is
    // "captured but has no unique DOM entry", which is true: the DOM inventory in this
    // fixture lists only /app.js.
    source_capacity_limit:1,source_fetch_failed:0,captured_without_unique_dom_match:1});
  assert.deepEqual(result.script_dom_binding.script_url_missing_metadata_counts,{
    script_language:{javascript:1,other:0,unknown:0},
    module_class:{module:0,non_module:1,unknown:0},
    live_edit:{yes:0,no:1,unknown:0},
    embedder_name:{present:1,absent:0,unknown:0},
    source_map:{present:1,absent:0,unknown:0},
    parse_trigger_stack:{present:1,absent:0,unknown:0},
    script_length:{zero:0,short:0,medium:1,long:0,unknown:0},
    trigger_parent_context:{same_frame_default:1,same_frame_non_default:0,other_frame:0,frame_unknown:0,
      not_in_capture:0,no_stack:0,unknown:0},
    trigger_parent_url_state:{in_scope:1,url_missing:0,out_of_scope_or_unsupported:0,not_applicable:0,unknown:0}});
  assert.ok(!JSON.stringify(result).includes('script_inventory'));
  assert.doesNotMatch(JSON.stringify(result),/private-embedder-label|private\.invalid|privateFn/);
  // The cross-origin URL is now kept as provenance (it is what `external_scripts`
  // reports), so the old "no example.com anywhere" assertion no longer holds. What must
  // still hold: the URL never becomes a *path* the analyzer treats as a fetched address.
  assert.ok(!JSON.stringify(result.scripts).includes('cdn.example.net'));
  assert.deepEqual(f.commands.filter(c=>c.name==='Debugger.getScriptSource').map(c=>c.args.scriptId),
    ['valid','external','huge','missing-url']);
  assert.ok(!JSON.stringify(result).includes('not-captured'));
  await assert.rejects(()=>f.collector.capture('http://127.0.0.1:18761'),/不一致/);
});
test('safe-link hrefs stay in a non-enumerable main-process sidecar',async()=>{
  const f=fixture(),href=origin+'/orders?token=secret-value';
  f.setDOMCapture({dom:{element_count:2,form_count:0,control_count:0,link_count:1,
    script_element_count:0,inline_event_handler_count:0},
    document_structure:{},
    navigation:{link_count:1,path_segment_count:1,path_segment_shape:['alpha'],query_key_count:0,
      query_key_shape:[],form_action_shape:'empty',navigation_event:'page_load',links:[{
        method:'GET',scheme_class:'relative',target_shape:'word_mixed',same_origin:true,
        query_present:true,fragment_present:false,path_segment_count:1,
        path_segment_shape:['word_mixed'],query_key_count:1,query_key_shape:['alpha'],
      }]},
    navigation_target_urls:[href],navigation_target_labels:['Orders admin@example.com'],
    script_inventory:[],script_inventory_truncated_count:0});
  const result=await f.collector.capture(origin);
  assert.deepEqual(result.__bbaNavigationTargetUrls,[href]);
  assert.deepEqual(result.__bbaNavigationTargetLabels,['Orders admin@example.com']);
  assert.equal(Object.prototype.propertyIsEnumerable.call(result,'__bbaNavigationTargetUrls'),false);
  assert.equal(Object.prototype.propertyIsEnumerable.call(result,'__bbaNavigationTargetLabels'),false);
  assert.ok(!Object.keys(result).includes('__bbaNavigationTargetUrls'));
  assert.ok(!Object.keys(result).includes('__bbaNavigationTargetLabels'));
  assert.doesNotMatch(JSON.stringify(result),/orders|token|secret-value|example\.com|navigation_target_(?:urls|labels)/);
});
test('anonymous script metadata separates parent context from URL disposition without storing stack identities',async()=>{
  const f=fixture();
  f.parsed('parent-default');
  f.parsed('parent-non-default',origin+'/non-default.js','main',{executionContextAuxData:{frameId:'main',isDefault:false}});
  f.parsed('parent-other-frame',origin+'/other-frame.js','private-frame-id');
  f.parsed('parent-unknown-frame',origin+'/unknown-frame.js','main',{executionContextAuxData:null});
  const missing=(id,frame,stack)=>f.parsed(id,'',frame,{
    executionContextAuxData:{frameId:frame,isDefault:true},
    ...(stack===undefined?{}:{stackTrace:stack})
  });
  missing('anonymous-default','main',{callFrames:[{scriptId:'parent-default',functionName:'privateFunction'}]});
  missing('anonymous-non-default','main',{callFrames:[{scriptId:'parent-non-default'}]});
  missing('anonymous-other-frame','main',{callFrames:[{scriptId:'parent-other-frame'}]});
  missing('anonymous-unknown-frame','main',{callFrames:[{scriptId:'parent-unknown-frame'}]});
  missing('anonymous-not-captured','main',{callFrames:[{scriptId:'opaque-unobserved-id'}]});
  missing('anonymous-no-stack','main');
  const result=await f.collector.capture(origin);
  const counts=result.script_dom_binding.script_url_missing_metadata_counts;
  assert.deepEqual(counts.trigger_parent_context,{
    same_frame_default:1,same_frame_non_default:1,other_frame:1,frame_unknown:1,
    not_in_capture:1,no_stack:1,unknown:0
  });
  assert.deepEqual(counts.trigger_parent_url_state,{
    in_scope:1,url_missing:0,out_of_scope_or_unsupported:0,not_applicable:4,unknown:1
  });
  assert.equal(Object.values(counts.trigger_parent_context).reduce((a,b)=>a+b,0),6);
  assert.equal(Object.values(counts.trigger_parent_url_state).reduce((a,b)=>a+b,0),6);
  assert.doesNotMatch(JSON.stringify(result),/private-frame-id|opaque-unobserved-id|privateFunction/);
});
test('captures DOM inline source and binds an exact URL-less main-frame runtime source',async()=>{
  const source='node.textContent=input;';
  const f=fixture();
  f.setDOMCapture({dom:{element_count:10,form_count:0,control_count:0,link_count:0,
    script_element_count:1,inline_event_handler_count:0},
    script_inventory:[{executable:true,srcPresent:false,source}],script_inventory_truncated_count:0});
  f.parsed('anonymous-inline','', 'main',{scriptLanguage:'JavaScript',length:source.length});
  const result=await f.collector.capture(origin);
  assert.deepEqual(result.scripts,[{path:'/__dom__/inline-script/1.js',source,source_kind:'dom_inline_script'}]);
  assert.equal(result.script_dom_binding.state,'matched_by_url_and_source_fingerprint');
  assert.equal(result.script_dom_binding.matched_inline_count,1);
  assert.equal(result.script_dom_binding.unmatched_dom_count,0);
  assert.equal(result.script_dom_binding.unmatched_runtime_count,0);
  assert.doesNotMatch(JSON.stringify(result.script_dom_binding),/node\.textContent|input/);
});
test('script association uses one-to-one external URLs and inline source fingerprints, without persisting raw material',()=>{
  const inline='document.querySelector("#result").textContent="ok";';
  const binding=bindScriptSurfaces([
    {executable:true,srcPresent:false,source:inline},
    {executable:true,srcPresent:true,srcUrl:origin+'/app.js?v=1'},
    {executable:false,srcPresent:false},
  ],[
    {url:origin+'/candidate?secret=not-kept',source:inline},
    {url:origin+'/app.js?v=1',source:'export const ready=true;'},
  ],{pageURL:origin+'/candidate?secret=not-kept',origin,domScriptCount:3});
  assert.equal(binding.state,'matched_by_url_and_source_fingerprint');
  assert.equal(binding.matched_inline_count,1);
  assert.equal(binding.matched_external_count,1);
  assert.equal(binding.inert_script_count,1);
  assert.deepEqual(binding.unmatched_runtime_reason_counts,{
    source_url_marker_excluded:0,script_url_missing:0,script_url_out_of_scope_or_unsupported:0,source_count_limit:0,
    source_capacity_limit:0,source_fetch_failed:0,captured_without_unique_dom_match:0});
  assert.doesNotMatch(JSON.stringify(binding),/secret|document\.querySelector|app\.js/);

  const unresolved=bindScriptSurfaces([{executable:true,srcPresent:true,srcUrl:'https://outside.invalid/a.js'}],
    [{url:origin+'/candidate',source:'eval("x")'}],
    {pageURL:origin+'/candidate',origin,domScriptCount:1});
  assert.equal(unresolved.state,'partial');
  assert.equal(unresolved.unmatched_dom_count,1);
  assert.equal(unresolved.unmatched_runtime_count,1);
  assert.deepEqual(unresolved.unmatched_dom_reason_counts,{
    source_unavailable:0,external_source_out_of_scope_or_unsupported:1,
    external_source_not_runtime_matched:0,inline_source_not_runtime_matched:0,
    dom_source_unavailable:0,inventory_truncated:0});
  assert.equal(unresolved.unmatched_runtime_reason_counts.captured_without_unique_dom_match,1);

  const missingURL=bindScriptSurfaces([{executable:true,srcPresent:false,source:inline}],
    [{url:'',source:inline,captureDisposition:'script_url_missing',metadata:{script_language:'javascript'}}],
    {pageURL:origin+'/candidate',origin,domScriptCount:1});
  assert.equal(missingURL.state,'matched_by_url_and_source_fingerprint');
  assert.equal(missingURL.matched_inline_count,1);
  assert.equal(missingURL.unmatched_runtime_count,0);

  const ambiguous=bindScriptSurfaces([
    {executable:true,srcPresent:false,source:inline},
    {executable:true,srcPresent:true,srcUrl:origin+'/candidate'},
  ],[{url:origin+'/candidate',source:inline}],
    {pageURL:origin+'/candidate',origin,domScriptCount:2});
  assert.equal(ambiguous.state,'partial','a source used as both inline and same-URL external is not guessed');
  assert.equal(ambiguous.matched_inline_count,0);
  assert.equal(ambiguous.unmatched_dom_count,1);
});
test('exact zero-effect runtime no-ops are counted separately while meaningful unmatched scripts still fail coverage',async()=>{
  const f=fixture();f.parsed('valid');
  f.parsed('runtime-noop','','main',{scriptLanguage:'JavaScript',isModule:false,isLiveEdit:false,length:6});
  const capture=await f.collector.capture(origin);
  assert.deepEqual(capture.scripts,[{path:'/app.js',source:'node.textContent=input;'}]);
  assert.equal(capture.script_dom_binding.state,'matched_by_url_and_source_fingerprint');
  assert.equal(capture.script_dom_binding.runtime_script_count,2);
  assert.equal(capture.script_dom_binding.matched_external_count,1);
  assert.equal(capture.script_dom_binding.unmatched_runtime_count,0);
  assert.equal(capture.script_dom_binding.zero_effect_noop_excluded_count,1);

  const noOp='void 0';
  const inline=bindScriptSurfaces([{executable:true,srcPresent:false,source:noOp}], [
    {url:'',source:noOp,captureDisposition:'script_url_missing'},
    {url:'',source:noOp,captureDisposition:'script_url_missing'},
  ],{pageURL:origin+'/candidate',origin,domScriptCount:1});
  assert.equal(inline.state,'matched_by_url_and_source_fingerprint');
  assert.equal(inline.matched_inline_count,1);
  assert.equal(inline.zero_effect_noop_excluded_count,1);

  const unresolved=bindScriptSurfaces([], [
    {url:'',source:'document.write(1)',captureDisposition:'script_url_missing'},
  ],{pageURL:origin+'/candidate',origin,domScriptCount:0});
  assert.equal(unresolved.state,'partial');
  assert.equal(unresolved.zero_effect_noop_excluded_count,0);
  assert.equal(unresolved.unmatched_runtime_count,1);
});
test('URL-less main-frame runtime sources are fetched eagerly and retained only as bounded capture material',async()=>{
  const f=fixture();f.collector.mainFrameId='main';f.parsed('valid');
  f.parsed('runtime-noop','','main',{scriptLanguage:'JavaScript',isModule:false,isLiveEdit:false,length:6});
  const capture=await f.collector.capture(origin);
  assert.deepEqual(capture.scripts,[{path:'/app.js',source:'node.textContent=input;'}]);
  assert.equal(capture.script_dom_binding.zero_effect_noop_excluded_count,1);
  assert.equal(capture.script_dom_binding.state,'matched_by_url_and_source_fingerprint');
  assert.deepEqual(f.commands.filter(command=>command.name==='Debugger.getScriptSource')
    .map(command=>command.args.scriptId).sort(),['runtime-noop','valid']);
});
test('an unavailable six-byte script is excluded only when Chromium source identity matches a fetched no-op',async()=>{
  const f=fixture();f.collector.mainFrameId='main';f.parsed('valid');
  f.parsed('runtime-noop-known','','main',{scriptLanguage:'JavaScript',isModule:false,isLiveEdit:false,length:6,
    hash:'same-source'});
  f.parsed('runtime-noop-unavailable','','main',{scriptLanguage:'JavaScript',isModule:false,isLiveEdit:false,length:6,
    hash:'same-source'});
  const capture=await f.collector.capture(origin);
  assert.deepEqual(capture.scripts,[{path:'/app.js',source:'node.textContent=input;'}]);
  assert.equal(capture.omitted_script_count,0);
  assert.equal(capture.script_dom_binding.state,'matched_by_url_and_source_fingerprint');
  assert.equal(capture.script_dom_binding.zero_effect_noop_excluded_count,2);
  assert.equal(capture.script_dom_binding.zero_effect_noop_hash_bound_count,1);

  const different=fixture();different.collector.mainFrameId='main';different.parsed('valid');
  different.parsed('runtime-noop-known','','main',{length:6,hash:'known-noop'});
  different.parsed('runtime-noop-unavailable','','main',{length:6,hash:'different-source'});
  const incomplete=await different.collector.capture(origin);
  assert.equal(incomplete.script_dom_binding.state,'partial');
  assert.equal(incomplete.script_dom_binding.zero_effect_noop_hash_bound_count,0);
  assert.equal(incomplete.script_dom_binding.unmatched_runtime_reason_counts.source_fetch_failed,1);
  assert.equal(incomplete.omitted_script_count,1);
});
test('unmatched runtime reasons are bounded counters and never source identities',()=>{
  const binding=bindScriptSurfaces([], [
    {url:'',source:null,captureDisposition:'source_url_marker_excluded'},
    {url:'',source:null,captureDisposition:'script_url_missing',metadata:{
      script_language:'javascript',module_class:'module',live_edit:'yes',embedder_name:'absent',
      source_map:'absent',parse_trigger_stack:'absent',script_length:'short',
      trigger_parent_context:'not_in_capture',trigger_parent_url_state:'not_applicable'}},
    {url:'',source:null,captureDisposition:'script_url_out_of_scope_or_unsupported'},
    {url:'',source:null,captureDisposition:'source_count_limit'},
    {url:'',source:null,captureDisposition:'source_capacity_limit'},
    {url:'',source:null,captureDisposition:'source_fetch_failed'},
    {url:origin+'/private.js?secret=never-persist',source:'raw-secret-source',captureDisposition:'source_captured'},
  ],{pageURL:origin+'/candidate',origin,domScriptCount:0});
  assert.equal(binding.unmatched_runtime_count,7);
  assert.deepEqual(Object.values(binding.unmatched_runtime_reason_counts),[1,1,1,1,1,1,1]);
  assert.deepEqual(binding.script_url_missing_metadata_counts,{
    script_language:{javascript:1,other:0,unknown:0},
    module_class:{module:1,non_module:0,unknown:0},
    live_edit:{yes:1,no:0,unknown:0},
    embedder_name:{present:0,absent:1,unknown:0},
    source_map:{present:0,absent:1,unknown:0},
    parse_trigger_stack:{present:0,absent:1,unknown:0},
    script_length:{zero:0,short:1,medium:0,long:0,unknown:0},
    trigger_parent_context:{same_frame_default:0,same_frame_non_default:0,other_frame:0,frame_unknown:0,
      not_in_capture:1,no_stack:0,unknown:0},
    trigger_parent_url_state:{in_scope:0,url_missing:0,out_of_scope_or_unsupported:0,not_applicable:1,unknown:0}});
  assert.doesNotMatch(JSON.stringify(binding),/private\.js|secret|raw-secret-source/);
});
test('same-URL reload invalidates a capture and debugger loss is explicit',async()=>{
  const f=fixture();f.parsed('valid');
  const original=f.debuggerApi.sendCommand;
  f.debuggerApi.sendCommand=async(name,args)=>{
    if(name==='Runtime.evaluate'&&args?.expression===DOM_SHAPE)
      f.contents.emit('did-start-navigation',{},f.contents.getURL(),false,true);
    return original(name,args);
  };
  await assert.rejects(()=>f.collector.capture(origin),/页面已切换/);
  f.debuggerApi.emit('detach');
  await assert.rejects(()=>f.collector.capture(origin),/通道已断开/);
});
test('a main-frame script parsed during capture invalidates the mixed-time snapshot',async()=>{
  const f=fixture();f.parsed('valid');
  const original=f.debuggerApi.sendCommand;
  let injected=false;
  f.debuggerApi.sendCommand=async(name,args)=>{
    if(name==='Debugger.getScriptSource'&&!injected){
      injected=true;f.parsed('late',origin+'/late.js');
    }
    return original(name,args);
  };
  await assert.rejects(()=>f.collector.capture(origin),/脚本发生变化/);
});
test('source capture returns complete redacted DOM and navigation shapes',async()=>{
  const f=fixture();f.parsed('valid');
  f.contents.emit('did-start-navigation',{},origin+'/candidate',false,true);
  f.setDOMCapture({
    dom:{element_count:1,form_count:0,control_count:0,link_count:1,script_element_count:1,inline_event_handler_count:0},
    document_structure:{doctype:'html',html_lang:'present',title_shape:'alpha',head_count:1,meta_count:0,
      style_count:0,script_count:1,section_count:0,section_order:[],repeated_element_count:1,
      elements:[{tag:'main',depth:1,sibling_count:1,role:'not_observed',aria_role:'not_observed',
        id_shape:'empty',class_shape:'empty',text_shape:'alpha',text_length:5,attribute_presence:[]}]},
    navigation:{link_count:1,path_segment_count:1,path_segment_shape:['alpha'],query_key_count:1,
      query_key_shape:['word_mixed'],form_action_shape:'empty',navigation_event:'not_observed',
      links:[{method:'GET',target_shape:'path_like',same_origin:true,query_present:true,
        fragment_present:false,path_segment_count:2,path_segment_shape:['alpha','alpha'],
        query_key_count:1,query_key_shape:['word_mixed']}]},
    script_inventory:[{executable:true,srcPresent:true,srcUrl:origin+'/app.js'}],
    script_inventory_truncated_count:0
  });
  const result=await f.collector.capture(origin);
  assert.ok(f.commands.some(c=>c.name==='Page.createIsolatedWorld'&&c.args.worldName==='bba_source_capture_v1'));
  assert.equal(result.document_structure.elements.length,1);
  assert.equal(result.navigation.navigation_event,'page_load');
  assert.equal(result.navigation.links[0].query_present,true);
  assert.doesNotMatch(JSON.stringify(result),/not-captured|token=secret|private-route/);
});
test('request frame binding requires a committed capture and the exact current main frame',async()=>{
  const f=fixture();f.parsed('valid');
  const capture=await f.collector.capture(origin);
  const main={frameTreeNodeId:7,parent:null,url:f.contents.getURL()};
  const child={frameTreeNodeId:8,parent:main,url:f.contents.getURL()};
  assert.equal(f.collector.captureIdForFrame(main),null,'uncommitted source capture is not a binding');
  assert.equal(f.collector.activateCapture(capture),true);
  assert.equal(f.collector.captureIdForFrame(main),capture.capture_id);
  assert.equal(f.collector.captureIdForFrame(child),null,'subframes do not inherit the top-page binding');
  assert.equal(f.collector.captureIdForFrame({...main,url:origin+'/other'}),null);
  f.contents.emit('did-start-navigation',{},origin+'/candidate',false,true);
  assert.equal(f.collector.captureIdForFrame(main),null,'navigation invalidates the previous capture binding');
});
test('capture activation fails closed when the main frame changes before the service receipt',async()=>{
  const f=fixture();f.parsed('valid');
  const capture=await f.collector.capture(origin);
  f.contents.mainFrame={frameTreeNodeId:9,parent:null,url:f.contents.getURL()};
  assert.equal(f.collector.activateCapture(capture),false);
  assert.equal(f.collector.captureIdForFrame(f.contents.mainFrame),null);
});
test('response-page relation requires the exact committed top-frame navigation and capture',async()=>{
  const f=fixture();f.parsed('valid');
  const next=origin+'/profile?token=not-captured';
  f.contents.emit('did-start-navigation',{},next,false,true,3,5);
  const navigationId=f.collector.navigationIdForRequestFrame(f.contents.mainFrame);
  assert.match(navigationId,/^[0-9a-f-]{36}$/i);
  assert.equal(f.collector.navigationIdForRequestFrame({...f.contents.mainFrame,processId:99,routingId:88}),navigationId,
    'renderer process swaps preserve the stable top-frame tree identity');
  assert.equal(f.collector.navigationIdForRequestFrame({...f.contents.mainFrame,frameTreeNodeId:99}),null,
    'a different frame tree is never associated with this navigation');
  assert.equal(f.collector.navigationIdForRequestFrame({...f.contents.mainFrame,parent:f.contents.mainFrame}),null);
  f.setURL(next);
  f.contents.emit('did-frame-navigate',{},next,200,'OK',true,3,5);
  const capture=await f.collector.capture(origin);
  assert.equal(f.collector.activateCapture(capture),true);
  assert.equal(f.collector.responseNavigationIdForCapture(capture),navigationId);
  const repeat=await f.collector.capture(origin);
  assert.equal(f.collector.activateCapture(repeat),true);
  assert.equal(f.collector.responseNavigationIdForCapture(repeat),null,'one navigation response can bind only once');
  f.contents.emit('did-start-navigation',{},next+'#section',true,true,3,5);
  assert.equal(f.collector.responseNavigationIdForCapture(capture),null,'same-document navigation invalidates the capture binding');
});

test('request navigation identity can be joined after request start only for the exact frame and URL',()=>{
  const f=fixture(),next=origin+'/late-request';
  assert.equal(f.collector.navigationIdForRequestFrame(f.contents.mainFrame,next),null);
  f.contents.emit('did-start-navigation',{},next,false,true,3,5);
  const navigationId=f.collector.navigationIdForRequestFrame(f.contents.mainFrame,next);
  assert.match(navigationId,/^[0-9a-f-]{36}$/i);
  assert.equal(f.collector.navigationIdForRequestFrame(f.contents.mainFrame,origin+'/other'),null,
    'a main-frame row for a different URL cannot inherit this navigation');
  f.setURL(next);
  f.contents.emit('did-frame-navigate',{},next,200,'OK',true,3,5);
  assert.equal(f.collector.navigationIdForRequestFrame(f.contents.mainFrame,next),null,
    'committed navigation is closed to request-start joins by default');
  assert.equal(f.collector.navigationIdForRequestFrame(f.contents.mainFrame,next,true),navigationId,
    'a later response callback may join only the exact committed URL and frame');
});

test('Chromium action observer accepts only the isolated main-frame binding and binds a committed capture',async()=>{
  const f=fixture();f.parsed('valid');
  assert.equal(await f.collector.actionCaptureReady,true);
  assert.ok(f.commands.some(c=>c.name==='Runtime.addBinding'&&c.args.executionContextName==='bba_action_trace_v1'));
  assert.ok(f.commands.some(c=>c.name==='Page.addScriptToEvaluateOnNewDocument'&&c.args.worldName==='bba_action_trace_v1'));
  f.debuggerApi.emit('message',{},'Runtime.executionContextCreated',{context:{id:41,name:'bba_action_trace_v1',auxData:{frameId:'main'}}});
  f.debuggerApi.emit('message',{},'Runtime.executionContextCreated',{context:{id:42,name:'bba_action_trace_v1',auxData:{frameId:'child'}}});
  const capture=await f.collector.capture(origin);
  assert.equal(f.collector.activateCapture(capture),true);
  const received=[];f.collector.on('browser-action',row=>received.push(row));
  const raw={schema:'bba-browser-action-v1',event_type:'input',is_trusted:true,target_tag:'input',
    semantic_role:'textbox',control_type:'text',control_state:'nonempty',form_method:'post',
    form_control_count:1,form_required_count:1,same_origin_form:'yes',input_kind:'insert'};
  f.debuggerApi.emit('message',{},'Runtime.bindingCalled',{name:'__bbaRecordActionV1',executionContextId:41,payload:JSON.stringify(raw)});
  assert.equal(received.length,1);
  assert.equal(received[0].page_capture_id,capture.capture_id);
  assert.equal(received[0].event_type,'input');
  assert.ok(!JSON.stringify(received).includes('value'));
  f.debuggerApi.emit('message',{},'Runtime.bindingCalled',{name:'__bbaRecordActionV1',executionContextId:42,payload:JSON.stringify(raw)});
  f.debuggerApi.emit('message',{},'Runtime.bindingCalled',{name:'__bbaRecordActionV1',executionContextId:41,
    payload:JSON.stringify({...raw,value:'private-input'})});
  assert.equal(received.length,1,'subframe and value-bearing payloads are rejected');
});

test('JavaScript dialogs are denied, message-redacted and bound to the current main-frame capture',async()=>{
  const f=fixture();
  const capture=await f.collector.capture(origin);
  assert.equal(f.collector.activateCapture(capture),true);
  const observed=[];f.collector.on('javascript-dialog',row=>observed.push(row));
  const secret='bba-private-marker-should-not-be-retained';
  f.debuggerApi.emit('message',{},'Page.javascriptDialogOpening',
    {type:'alert',message:secret,frameId:'main'});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(observed.length,1);
  assert.equal(observed[0].dialog_type,'alert');
  assert.equal(observed[0].disposition,'dismissed');
  assert.equal(observed[0].frame_relation,'main_frame');
  assert.equal(observed[0].message_length_bucket,'short');
  assert.equal(observed[0].page_capture_id,capture.capture_id);
  assert.equal(JSON.stringify(observed).includes(secret),false);
  assert.ok(f.commands.some(row=>row.name==='Page.handleJavaScriptDialog'&&row.args.accept===false));
});

test('a pending user-visible dialog is dismissed and correlated when its task becomes active',async()=>{
  let automated=false;
  const f=fixture({autoDismissDialogs:()=>automated}),observed=[];
  const capture=await f.collector.capture(origin);
  assert.equal(f.collector.activateCapture(capture),true);
  f.collector.on('javascript-dialog',row=>observed.push(row));
  f.debuggerApi.emit('message',{},'Page.javascriptDialogOpening',
    {type:'alert',message:'private-pending-dialog',frameId:'main'});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(observed.length,1);
  assert.equal(observed[0].disposition,'left_open_for_user');
  automated=true;

  assert.equal(await f.collector.dismissPendingDialogIfAutomated(),true);

  assert.equal(observed.length,2);
  assert.equal(observed[1].dialog_id,observed[0].dialog_id);
  assert.equal(observed[1].disposition,'dismissed');
  assert.equal(observed[1].page_capture_id,capture.capture_id);
  assert.equal(JSON.stringify(observed).includes('private-pending-dialog'),false);
  assert.equal(f.commands.filter(row=>row.name==='Page.handleJavaScriptDialog').length,1);
  assert.equal(f.commands.find(row=>row.name==='Page.handleJavaScriptDialog').args.accept,false);
});

test('JavaScript dialog dismissal failure is explicit and still excludes the message',async()=>{
  const f=fixture(),observed=[];
  const original=f.debuggerApi.sendCommand;
  f.debuggerApi.sendCommand=async(name,args)=>{
    if(name==='Page.handleJavaScriptDialog')throw new Error('dialog handler unavailable');
    return original(name,args);
  };
  f.collector.on('javascript-dialog',row=>observed.push(row));
  f.debuggerApi.emit('message',{},'Page.javascriptDialogOpening',
    {type:'confirm',message:'private-confirm-text',frameId:'child'});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(observed.length,1);
  assert.equal(observed[0].disposition,'dismiss_failed');
  assert.equal(observed[0].frame_relation,'other_frame');
  assert.equal(Object.hasOwn(observed[0],'page_capture_id'),false);
  assert.equal(JSON.stringify(observed).includes('private-confirm-text'),false);
});

test('JavaScript dialogs stay open when the user has taken over the browser',async()=>{
  const f=fixture({autoDismissDialogs:()=>false}),observed=[];
  f.collector.on('javascript-dialog',row=>observed.push(row));
  f.debuggerApi.emit('message',{},'Page.javascriptDialogOpening',
    {type:'confirm',message:'manual action',frameId:'main'});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(observed.length,1);
  assert.equal(observed[0].disposition,'left_open_for_user');
  assert.equal(f.commands.some(row=>row.name==='Page.handleJavaScriptDialog'),false);
});

test('one captured same-origin form submit is associated with its matching main-frame navigation',async()=>{
  const f=fixture();f.parsed('valid');
  assert.equal(await f.collector.actionCaptureReady,true);
  f.debuggerApi.emit('message',{},'Runtime.executionContextCreated',{context:{id:41,name:'bba_action_trace_v1',auxData:{frameId:'main'}}});
  const firstCapture=await f.collector.capture(origin);
  assert.equal(f.collector.activateCapture(firstCapture),true);
  const received=[];f.collector.on('browser-action',row=>received.push(row));
  const submit={schema:'bba-browser-action-v1',event_type:'submit',is_trusted:true,target_tag:'form',
    semantic_role:'form',control_type:'not_applicable',control_state:'not_applicable',form_method:'post',
    form_control_count:1,form_required_count:1,same_origin_form:'yes',input_kind:'not_applicable'};
  f.debuggerApi.emit('message',{},'Runtime.bindingCalled',{name:'__bbaRecordActionV1',executionContextId:41,
    payload:JSON.stringify(submit)});
  assert.equal(received.length,1);
  assert.equal(received[0].page_capture_id,firstCapture.capture_id);
  const next=origin+'/profile-result';
  f.contents.emit('did-start-navigation',{},next,false,true,3,5);
  f.setURL(next);
  f.contents.emit('did-frame-navigate',{},next,200,'OK',true,3,5);
  const submission=f.collector.formSubmissionForRequestFrame(f.contents.mainFrame,'POST',next,true);
  assert.deepEqual(submission,{state:'matched_unique',action_id:received[0].action_id,
    request_page_capture_id:firstCapture.capture_id});
  assert.equal(f.collector.formSubmissionForRequestFrame(f.contents.mainFrame,'POST',next,true),null,
    'one submit action is never reused for another request');
  const responseCapture=await f.collector.capture(origin);
  assert.equal(f.collector.activateCapture(responseCapture),true);
  assert.deepEqual(f.collector.formSubmissionForCapture(responseCapture),submission);
  assert.doesNotMatch(JSON.stringify(received),/private|value/);
});

test('form submission association abstains on ambiguous actions or method mismatch',async()=>{
  async function prepared(){
    const f=fixture();f.parsed('valid');await f.collector.actionCaptureReady;
    f.debuggerApi.emit('message',{},'Runtime.executionContextCreated',{context:{id:41,name:'bba_action_trace_v1',auxData:{frameId:'main'}}});
    const capture=await f.collector.capture(origin);f.collector.activateCapture(capture);
    return {f,capture};
  }
  const submit={schema:'bba-browser-action-v1',event_type:'submit',is_trusted:true,target_tag:'form',
    semantic_role:'form',control_type:'not_applicable',control_state:'not_applicable',form_method:'post',
    form_control_count:1,form_required_count:0,same_origin_form:'yes',input_kind:'not_applicable'};
  const ambiguous=await prepared();
  for(let index=0;index<2;index++)ambiguous.f.debuggerApi.emit('message',{},'Runtime.bindingCalled',{
    name:'__bbaRecordActionV1',executionContextId:41,payload:JSON.stringify(submit)});
  ambiguous.f.contents.emit('did-start-navigation',{},origin+'/ambiguous',false,true,3,5);
  assert.deepEqual(ambiguous.f.collector.formSubmissionForRequestFrame(ambiguous.f.contents.mainFrame,'POST'),
    {state:'ambiguous'});

  const mismatch=await prepared();
  mismatch.f.debuggerApi.emit('message',{},'Runtime.bindingCalled',{
    name:'__bbaRecordActionV1',executionContextId:41,payload:JSON.stringify(submit)});
  mismatch.f.contents.emit('did-start-navigation',{},origin+'/mismatch',false,true,3,5);
  assert.deepEqual(mismatch.f.collector.formSubmissionForRequestFrame(mismatch.f.contents.mainFrame,'GET'),
    {state:'ambiguous'});
  assert.deepEqual(mismatch.f.collector.formSubmissionForRequestFrame(mismatch.f.contents.mainFrame,'POST'),
    {state:'ambiguous'});
});
