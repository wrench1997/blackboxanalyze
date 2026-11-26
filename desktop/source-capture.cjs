'use strict';
const {createHash,randomUUID}=require('node:crypto');
const {EventEmitter}=require('node:events');
const {inScope,httpTargetURL}=require('./policy.cjs');
const DOM_SHAPE=require('node:fs').readFileSync(require('node:path').join(__dirname,'dom-capture.js'),'utf8');
const ACTION_CAPTURE=require('node:fs').readFileSync(require('node:path').join(__dirname,'browser-action-capture.js'),'utf8');
const ACTION_WORLD='bba_action_trace_v1',ACTION_BINDING='__bbaRecordActionV1';
const SOURCE_WORLD='bba_source_capture_v1';
const MAX_CAPTURED_SCRIPTS=32,MAX_SCRIPT_BYTES=1048576,MAX_TOTAL_SCRIPT_BYTES=8388608;
const ACTION_TYPES=new Set(['click','input','change','submit']);
const ACTION_TAGS=new Set(['a','button','form','input','select','summary','textarea','other']);
const ACTION_ROLES=new Set(['button','checkbox','combobox','form','link','listbox','menuitem','option','radio','searchbox','switch','textbox','other']);
const ACTION_CONTROL_TYPES=new Set(['button','checkbox','color','date','datetime-local','email','file','hidden','image','month','number','password','radio','range','reset','search','select-multiple','select-one','submit','tel','text','textarea','time','url','week','not_applicable','other']);
const ACTION_STATES=new Set(['checked','empty','nonempty','not_applicable','not_observed','unchecked']);
const ACTION_FORM_METHODS=new Set(['dialog','get','not_applicable','other','post']);
const ACTION_INPUT_KINDS=new Set(['delete','format','history','insert','not_applicable','other','replace']);
const SAME_ORIGIN_FORM_STATES=new Set(['no','not_applicable','unknown','yes']);
const ZERO_EFFECT_RUNTIME_SOURCE='void 0';

function canonicalScriptURL(value,base,origin){
  if(typeof value!=='string'||!value)return null;
  try{
    const url=new URL(value,base);
    if(!['http:','https:'].includes(url.protocol)||url.origin!==origin)return null;
    url.hash='';return url.href;
  }catch{return null;}
}
function sourceFingerprint(value){return createHash('sha256').update(value,'utf8').digest('hex');}
const UNMATCHED_RUNTIME_REASON_KEYS=Object.freeze([
  'source_url_marker_excluded','script_url_missing','script_url_out_of_scope_or_unsupported','source_count_limit',
  'source_capacity_limit','source_fetch_failed','captured_without_unique_dom_match'
]);
const SCRIPT_URL_MISSING_METADATA_KEYS=Object.freeze({
  script_language:Object.freeze(['javascript','other','unknown']),
  module_class:Object.freeze(['module','non_module','unknown']),
  live_edit:Object.freeze(['yes','no','unknown']),
  embedder_name:Object.freeze(['present','absent','unknown']),
  source_map:Object.freeze(['present','absent','unknown']),
  parse_trigger_stack:Object.freeze(['present','absent','unknown']),
  script_length:Object.freeze(['zero','short','medium','long','unknown']),
  trigger_parent_context:Object.freeze(['same_frame_default','same_frame_non_default','other_frame',
    'frame_unknown','not_in_capture','no_stack','unknown']),
  trigger_parent_url_state:Object.freeze(['in_scope','url_missing','out_of_scope_or_unsupported','not_applicable','unknown'])
});
function boundedScriptMetadata(value){
  return Object.fromEntries(Object.entries(SCRIPT_URL_MISSING_METADATA_KEYS).map(([field,values])=>[
    field,values.includes(value?.[field])?value[field]:'unknown'
  ]));
}
function cdpScriptMetadata(params,scripts){
  const rawLength=params?.length;
  const scriptLength=Number.isSafeInteger(rawLength)&&rawLength>=0?
    rawLength===0?'zero':rawLength<=255?'short':rawLength<=4095?'medium':'long':'unknown';
  const marker=(value)=>typeof value==='string'?(value?'present':'absent'):
    value===undefined||value===null?'absent':'unknown';
  const stack=params?.stackTrace;
  const triggerStack=stack&&typeof stack==='object'&&Array.isArray(stack.callFrames)?'present':
    stack===undefined||stack===null?'absent':'unknown';
  const topFrame=stack&&typeof stack==='object'&&Array.isArray(stack.callFrames)?stack.callFrames[0]:null;
  const context=params?.executionContextAuxData;
  const parentScriptId=typeof topFrame?.scriptId==='string'?topFrame.scriptId:'';
  const parent=parentScriptId?scripts?.get(parentScriptId):null;
  let triggerParentContext='unknown',triggerParentURLState='unknown';
  if(!topFrame){triggerParentContext='no_stack';triggerParentURLState='not_applicable';}
  else if(!parentScriptId){triggerParentContext='unknown';triggerParentURLState='unknown';}
  else if(!parent){triggerParentContext='not_in_capture';triggerParentURLState='not_applicable';}
  else if(typeof context?.frameId!=='string'||typeof parent.executionContextAuxData?.frameId!=='string'){
    triggerParentContext='frame_unknown';triggerParentURLState='unknown';
  }else if(parent.executionContextAuxData.frameId!==context.frameId){
    triggerParentContext='other_frame';triggerParentURLState='not_applicable';
  }else if(parent.executionContextAuxData.isDefault!==true){
    triggerParentContext='same_frame_non_default';triggerParentURLState='not_applicable';
  }else{
    triggerParentContext='same_frame_default';
    triggerParentURLState=parent.urlDisposition==='in_scope'?'in_scope':
      parent.urlDisposition==='script_url_missing'?'url_missing':
      parent.urlDisposition==='script_url_out_of_scope_or_unsupported'?'out_of_scope_or_unsupported':'unknown';
  }
  const language=params?.scriptLanguage==='JavaScript'?'javascript':
    typeof params?.scriptLanguage==='string'?'other':'unknown';
  return {
    script_language:language,
    module_class:params?.isModule===true?'module':params?.isModule===false?'non_module':'unknown',
    live_edit:params?.isLiveEdit===true?'yes':params?.isLiveEdit===false?'no':'unknown',
    embedder_name:marker(params?.embedderName),
    source_map:marker(params?.sourceMapURL),
    parse_trigger_stack:triggerStack,
    script_length:scriptLength,
    trigger_parent_context:triggerParentContext,
    trigger_parent_url_state:triggerParentURLState
  };
}
function scriptUrlMissingMetadataCounts(rows){
  const result=Object.fromEntries(Object.entries(SCRIPT_URL_MISSING_METADATA_KEYS).map(([field,values])=>[
    field,Object.fromEntries(values.map(value=>[value,0]))
  ]));
  for(const row of rows){
    const metadata=boundedScriptMetadata(row?.metadata);
    for(const field of Object.keys(result))result[field][metadata[field]]++;
  }
  return result;
}
function bindScriptSurfaces(inventory,runtimeSources,{pageURL,origin,domScriptCount}){
  const elements=Array.isArray(inventory)?inventory:[];
  const runtime=Array.isArray(runtimeSources)?runtimeSources:[];
  const pageIdentity=canonicalScriptURL(pageURL,pageURL,origin);
  const externalURLs=new Set(elements.filter(row=>row?.executable===true&&row?.srcPresent===true)
    .map(row=>canonicalScriptURL(row.srcUrl,pageURL,origin)).filter(Boolean));
  const available=runtime.map(row=>({url:canonicalScriptURL(row?.url,pageURL,origin),
    source:typeof row?.source==='string'?row.source:null,used:false,
    captureDisposition:typeof row?.captureDisposition==='string'?row.captureDisposition:
      typeof row?.source==='string'?'source_captured':'script_url_missing',
    inferredZeroEffectNoop:row?.inferredZeroEffectNoop===true,
    metadata:boundedScriptMetadata(row?.metadata)}));
  const inlineRuntimeCandidate=row=>row.url===pageIdentity&&!externalURLs.has(row.url)||
    row.url===null&&row.captureDisposition==='script_url_missing'&&row.source!==null;
  const matchedDomElements=new Set();
  let matchedInline=0,matchedExternal=0,executableCount=0,inertCount=0,sourceUnavailableCount=0;
  for(let domIndex=0;domIndex<elements.length;domIndex++){
    const element=elements[domIndex];
    if(element?.executable!==true){inertCount++;continue;}
    executableCount++;
    if(element?.sourceUnavailable===true){sourceUnavailableCount++;continue;}
    let matchIndex=-1;
    if(element?.srcPresent===true){
      const src=canonicalScriptURL(element.srcUrl,pageURL,origin);
      if(src)matchIndex=available.findIndex(row=>!row.used&&row.source!==null&&row.url===src);
      if(matchIndex>=0)matchedExternal++;
    }else if(typeof element?.source==='string'&&pageIdentity){
      const fingerprint=sourceFingerprint(element.source);
      // Inline source needs exact bytes from the top document URL or an
      // explicitly URL-less main-frame runtime record; ambiguous code stays unmatched.
      const candidates=[];
      for(let i=0;i<available.length;i++){
        const row=available[i];
        if(!row.used&&row.source!==null&&inlineRuntimeCandidate(row)&&
          sourceFingerprint(row.source)===fingerprint)
          candidates.push(i);
      }
      if(candidates.length===1)matchIndex=candidates[0];
      else if(candidates.length>1){
        // Identical inline blocks are safe to pair as a multiset only when the
        // DOM contains the same multiplicity; handled in the group pass below.
        matchIndex=-1;
      }
      if(matchIndex>=0)matchedInline++;
    }
    if(matchIndex>=0){available[matchIndex].used=true;matchedDomElements.add(domIndex);}
  }
  // Duplicate identical inline blocks remain one-to-one through a multiset
  // count; a mismatch is left unresolved rather than guessed.
  const inlineGroups=new Map();
  for(const element of elements){
    if(element?.executable!==true||element?.srcPresent===true||element?.sourceUnavailable===true||typeof element?.source!=='string')continue;
    const key=sourceFingerprint(element.source);inlineGroups.set(key,(inlineGroups.get(key)||0)+1);
  }
  for(const [fingerprint,domCount] of inlineGroups){
    const source=elements.find(element=>element?.executable===true&&element?.srcPresent!==true&&
      element?.sourceUnavailable!==true&&typeof element?.source==='string'&&sourceFingerprint(element.source)===fingerprint)?.source;
    const url=pageIdentity;
    const unused=[];
    if(typeof source==='string'&&url){
      for(let i=0;i<available.length;i++){
        const row=available[i];
        if(!row.used&&row.source!==null&&inlineRuntimeCandidate(row)&&
          sourceFingerprint(row.source)===fingerprint)unused.push(i);
      }
    }
    if(unused.length===domCount&&domCount>1){
      for(const index of unused)available[index].used=true;
      let remaining=domCount;
      for(let domIndex=0;domIndex<elements.length&&remaining>0;domIndex++){
        const element=elements[domIndex];
        if(element?.executable===true&&element?.srcPresent!==true&&element?.sourceUnavailable!==true&&
           typeof element?.source==='string'&&sourceFingerprint(element.source)===fingerprint&&
           !matchedDomElements.has(domIndex)){
          matchedDomElements.add(domIndex);remaining--;
        }
      }
      matchedInline+=domCount;
    }else if(fingerprint===sourceFingerprint(ZERO_EFFECT_RUNTIME_SOURCE)&&unused.length>=domCount){
      // Chromium can expose its own exact, side-effect-free `void 0` runtime
      // placeholder beside the DOM script inventory. Pair any DOM-authored
      // copies one-to-one; only surplus identical no-ops are excluded below.
      for(const index of unused.slice(0,domCount))available[index].used=true;
      let remaining=domCount;
      for(let domIndex=0;domIndex<elements.length&&remaining>0;domIndex++){
        const element=elements[domIndex];
        if(element?.executable===true&&element?.srcPresent!==true&&element?.sourceUnavailable!==true&&
           element?.source===ZERO_EFFECT_RUNTIME_SOURCE&&!matchedDomElements.has(domIndex)){
          matchedDomElements.add(domIndex);remaining--;
        }
      }
      matchedInline+=domCount;
    }
  }
  const truncated=Math.max(0,domScriptCount-elements.length);
  const matchedCount=matchedInline+matchedExternal;
  const unmatchedDom=Math.max(0,executableCount-matchedCount)+truncated;
  const unmatchedRows=available.filter(row=>!row.used);
  const zeroEffectNoops=unmatchedRows.filter(row=>row.source===ZERO_EFFECT_RUNTIME_SOURCE);
  const hashBoundNoopCount=zeroEffectNoops.filter(row=>row.inferredZeroEffectNoop).length;
  const unresolvedRows=unmatchedRows.filter(row=>row.source!==ZERO_EFFECT_RUNTIME_SOURCE);
  const unmatchedRuntime=unresolvedRows.length;
  const unmatchedRuntimeReasons=Object.fromEntries(UNMATCHED_RUNTIME_REASON_KEYS.map(key=>[key,0]));
  const reasonForDisposition={
    source_url_marker_excluded:'source_url_marker_excluded',
    script_url_missing:'script_url_missing',
    script_url_out_of_scope_or_unsupported:'script_url_out_of_scope_or_unsupported',
    source_count_limit:'source_count_limit',
    source_capacity_limit:'source_capacity_limit',
    source_fetch_failed:'source_fetch_failed',
    source_captured:'captured_without_unique_dom_match'
  };
  const missingURLRows=[];
  for(const row of unresolvedRows){
    const reason=reasonForDisposition[row.captureDisposition]||
      (row.source!==null?'captured_without_unique_dom_match':'script_url_missing');
    unmatchedRuntimeReasons[reason]++;
    if(reason==='script_url_missing')missingURLRows.push(row);
  }
  const unmatchedDomReasons={source_unavailable:0,external_source_out_of_scope_or_unsupported:0,
    external_source_not_runtime_matched:0,inline_source_not_runtime_matched:0,
    dom_source_unavailable:0,inventory_truncated:truncated};
  for(let domIndex=0;domIndex<elements.length;domIndex++){
    const element=elements[domIndex];
    if(element?.executable!==true||matchedDomElements.has(domIndex))continue;
    if(element?.sourceUnavailable===true){
      unmatchedDomReasons[element?.srcPresent===true?'source_unavailable':'dom_source_unavailable']++;
    }else if(element?.srcPresent===true){
      const src=canonicalScriptURL(element.srcUrl,pageURL,origin);
      unmatchedDomReasons[src?'external_source_not_runtime_matched':'external_source_out_of_scope_or_unsupported']++;
    }else unmatchedDomReasons.inline_source_not_runtime_matched++;
  }
  if(Object.values(unmatchedDomReasons).reduce((a,b)=>a+b,0)!==unmatchedDom)
    throw new Error('script_dom_unmatched_reason_count_mismatch');
  const state=unmatchedDom===0&&unmatchedRuntime===0?'matched_by_url_and_source_fingerprint':'partial';
  return {schema:'bba-script-dom-binding-v1',state,dom_script_element_count:domScriptCount,
    inspected_script_count:elements.length,executable_script_count:executableCount,inert_script_count:inertCount,
    inventory_truncated_count:truncated,source_unavailable_count:sourceUnavailableCount,
    runtime_script_count:available.length,matched_inline_count:matchedInline,matched_external_count:matchedExternal,
    unmatched_dom_count:unmatchedDom,unmatched_runtime_count:unmatchedRuntime,
    zero_effect_noop_excluded_count:zeroEffectNoops.length,
    zero_effect_noop_hash_bound_count:hashBoundNoopCount,
    unmatched_dom_reason_counts:unmatchedDomReasons,
    unmatched_runtime_reason_counts:unmatchedRuntimeReasons,
    script_url_missing_metadata_counts:scriptUrlMissingMetadataCounts(missingURLRows)};
}

class BrowserSourceCapture extends EventEmitter {
  constructor(contents,{autoDismissDialogs=()=>true}={}){
    super();
    this.contents=contents;this.scripts=new Map();this.error='';this.overflow=0;this.generation=0;this.navigationEvent='not_observed';
    this.autoDismissDialogs=autoDismissDialogs;
    this.pendingJavaScriptDialog=null;
    this.dialogDismissalInFlight=null;
    this.scriptParseRevisions=new Map();
    this.pendingCapture=null;this.boundCapture=null;this.navigation=null;this.formSubmitCandidates=[];
    this.executionContexts=new Map();this.mainFrameId=null;this.actionCaptureError='';
    this.urlMissingPrefetchCount=0;
    this.runtimeContextDiagnostics={created:0,cleared:0,action_world:0,action_world_without_frame:0,other_named:0,default:0};
    const debuggerApi=contents.debugger;
    debuggerApi.on('message',(_event,method,params)=>{
      if(method==='Debugger.scriptParsed'&&typeof params?.scriptId==='string'&&params.scriptLanguage!=='WebAssembly'){
        const context=params.executionContextAuxData;
        if(context?.isDefault===true&&typeof context.frameId==='string')
          this.scriptParseRevisions.set(context.frameId,(this.scriptParseRevisions.get(context.frameId)||0)+1);
        if(this.scripts.size>=1024){this.overflow++;return;}
        let currentOrigin=null;
        try{currentOrigin=httpTargetURL(this.contents.getURL()).origin;}catch{}
        const rawURL=typeof params.url==='string'?params.url:'';
        const urlDisposition=!rawURL?'script_url_missing':
          currentOrigin&&inScope(rawURL,currentOrigin)?'in_scope':'script_url_out_of_scope_or_unsupported';
        // Keep the URL even when it is cross-origin. `url` is provenance, not a fetch
        // target: the capture reads the source Chromium already loaded, it never asks for
        // the address. Blanking it here is what made every CDN bundle look like a
        // URL-less runtime script, so the analyzer saw `script_url_missing` instead of
        // "jQuery came from ajax.googleapis.com".
        const scopedURL=rawURL;
        const entry={scriptId:params.scriptId,url:scopedURL,urlDisposition,
          hasSourceURL:params.hasSourceURL===true,
          sourceLength:Number.isSafeInteger(params.length)&&params.length>=0?params.length:null,
          engineScriptHash:typeof params.hash==='string'&&params.hash.length<=128?params.hash:null,
          metadata:cdpScriptMetadata(params,this.scripts),
          executionContextAuxData:context&&typeof context==='object'?{
            frameId:typeof context.frameId==='string'?context.frameId:'',isDefault:context.isDefault===true}:null};
        this.scripts.set(params.scriptId,entry);
        // URL-less scripts can be short-lived Chromium runtime entries. Pull
        // their source when CDP reports them, not only after the next UI/API
        // round trip, while limiting reads to the current default main frame.
        if(urlDisposition==='script_url_missing'&&!entry.hasSourceURL&&context?.isDefault===true&&
           context.frameId===this.mainFrameId&&entry.sourceLength!==null&&
           entry.sourceLength<=MAX_SCRIPT_BYTES&&this.urlMissingPrefetchCount<MAX_CAPTURED_SCRIPTS){
          this.urlMissingPrefetchCount++;
          try{
            entry.sourcePromise=debuggerApi.sendCommand('Debugger.getScriptSource',{scriptId:params.scriptId})
              .then(result=>{if(typeof result?.scriptSource==='string')entry.prefetchedSource=result.scriptSource;})
              .catch(()=>{});
          }catch{}
        }
      }else if(method==='Runtime.executionContextCreated'){
        const context=params?.context;
        this.runtimeContextDiagnostics.created++;
        if(context?.name===ACTION_WORLD){
          this.runtimeContextDiagnostics.action_world++;
          if(Number.isSafeInteger(context?.id)&&typeof context?.auxData?.frameId==='string')
            this.executionContexts.set(context.id,context.auxData.frameId);
          else this.runtimeContextDiagnostics.action_world_without_frame++;
        }else if(context?.name)this.runtimeContextDiagnostics.other_named++;
        else this.runtimeContextDiagnostics.default++;
      }else if(method==='Runtime.executionContextDestroyed'){
        this.executionContexts.delete(params?.executionContextId);
      }else if(method==='Runtime.executionContextsCleared'){
        this.runtimeContextDiagnostics.cleared++;
        this.executionContexts.clear();
      }else if(method==='Page.frameNavigated'&&params?.frame&&!params.frame.parentId){
        this.mainFrameId=params.frame.id;
      }else if(method==='Page.javascriptDialogOpening'){
        this._receiveJavaScriptDialog(params);
      }else if(method==='Page.javascriptDialogClosed'){
        this.pendingJavaScriptDialog=null;
      }else if(method==='Runtime.bindingCalled'&&params?.name===ACTION_BINDING){
        this._receiveAction(params);
      }
    });
    debuggerApi.on('detach',()=>{this.error='浏览器源码通道已断开，请重新启动应用';this.actionCaptureError='浏览器交互观察通道已断开';});
    contents.on('did-start-navigation',(_event,url,inPlace,mainFrame,frameProcessId,frameRoutingId)=>{
      if(mainFrame){
        const previousGeneration=this.generation,now=Date.now();
        const candidates=this.formSubmitCandidates.filter(item=>item.generation===previousGeneration&&
          item.frameId===this.mainFrameId&&item.page_capture_id&&item.same_origin_form==='yes'&&
          now>=item.observed_at_ms&&now-item.observed_at_ms<=5000);
        this.formSubmitCandidates=this.formSubmitCandidates.filter(item=>item.generation>previousGeneration);
        this.generation++;this.navigationEvent=inPlace?'same_document':'page_load';this.pendingCapture=null;this.boundCapture=null;
        if(!inPlace){
          this.scripts.clear();this.overflow=0;this.urlMissingPrefetchCount=0;
          const frame=this.contents.mainFrame;
          this.navigation={navigation_id:randomUUID(),generation:this.generation,url,
            frameProcessId:Number.isInteger(frameProcessId)?frameProcessId:null,
            frameRoutingId:Number.isInteger(frameRoutingId)?frameRoutingId:null,
            frameTreeNodeId:frame?.frameTreeNodeId??null,committed:false,committedUrl:null,
            redirectUrls:new Set(),
            form_submission_state:candidates.length===0?'not_observed':candidates.length===1?'pending_method_check':'ambiguous',
            ...(candidates.length===1?{form_submission_action_id:candidates[0].action_id,
              form_submission_page_capture_id:candidates[0].page_capture_id,
              form_submission_method:candidates[0].form_method}: {})};
        }else this.navigation=null;
      }
    });
    contents.on('did-redirect-navigation',(_event,url,_inPlace,isMainFrame)=>{
      const navigation=this.navigation,frame=this.contents.mainFrame;
      if(!isMainFrame||!navigation||navigation.generation!==this.generation||!frame||frame.parent!=null||
         frame.frameTreeNodeId!==navigation.frameTreeNodeId||typeof url!=='string')return;
      try{
        if(new URL(url).origin!==new URL(navigation.url).origin)return;
      }catch{return;}
      if(navigation.redirectUrls.size<10)navigation.redirectUrls.add(url);
    });
    contents.on('did-frame-navigate',(_event,url,_status,_statusText,isMainFrame)=>{
      const navigation=this.navigation,frame=this.contents.mainFrame;
      if(!isMainFrame||!navigation||navigation.generation!==this.generation||
         !Number.isInteger(navigation.frameProcessId)||!Number.isInteger(navigation.frameRoutingId)||
         !frame||frame.parent!=null||
         frame.frameTreeNodeId!==navigation.frameTreeNodeId||this.contents.getURL()!==url)return;
      if(url!==navigation.url&&!navigation.redirectUrls.has(url))return;
      navigation.committed=true;navigation.committedUrl=url;
    });
    try{
      debuggerApi.attach('1.3');
      this.ready=debuggerApi.sendCommand('Debugger.enable').catch(()=>{this.error='无法启用浏览器源码通道';});
      this.pageCaptureReady=this.ready.then(async()=>{
        if(this.error||!debuggerApi.isAttached())throw new Error('debugger_unavailable');
        await debuggerApi.sendCommand('Page.enable');
        await debuggerApi.sendCommand('Runtime.enable');
        return true;
      }).catch(error=>{this.pageCaptureError=String(error?.code||error?.message||'page_capture_unavailable').slice(0,80);return false;});
      this.actionCaptureReady=this.pageCaptureReady.then(async ready=>{
        if(!ready)throw new Error('page_capture_unavailable');
        await debuggerApi.sendCommand('Runtime.addBinding',{name:ACTION_BINDING,executionContextName:ACTION_WORLD});
        await debuggerApi.sendCommand('Page.addScriptToEvaluateOnNewDocument',{source:ACTION_CAPTURE,worldName:ACTION_WORLD});
        let installed=false,lastError=null;
        for(let attempt=0;attempt<2&&!installed;attempt++){
          const tree=await debuggerApi.sendCommand('Page.getFrameTree');
          const frameId=tree?.frameTree?.frame?.id;
          if(typeof frameId!=='string'||!frameId)throw new Error('main_frame_unavailable');
          this.mainFrameId=frameId;
          try{
            const isolated=await debuggerApi.sendCommand('Page.createIsolatedWorld',{frameId,worldName:ACTION_WORLD});
            const contextId=isolated?.executionContextId;
            if(!Number.isSafeInteger(contextId))throw new Error('action_world_context_unavailable');
            this.executionContexts.set(contextId,frameId);
            await debuggerApi.sendCommand('Runtime.evaluate',{expression:ACTION_CAPTURE,contextId,returnByValue:true});
            const status=await debuggerApi.sendCommand('Runtime.evaluate',{
              expression:"globalThis.__bbaActionObserverInstalled===true&&typeof globalThis.__bbaRecordActionV1==='function'",
              contextId,returnByValue:true});
            installed=status?.result?.value===true;
            if(!installed)throw new Error('action_world_binding_unavailable');
          }catch(error){lastError=error;}
        }
        if(!installed)throw lastError||new Error('action_observer_not_installed');
        return true;
      }).catch(error=>{this.actionCaptureError=String(error?.code||error?.message||'action_capture_unavailable').slice(0,80);return false;});
    }catch{this.error='无法连接浏览器源码通道';this.ready=Promise.resolve();this.actionCaptureError='browser_debugger_unavailable';this.actionCaptureReady=Promise.resolve(false);}
  }
  _receiveAction(params){
    const frameId=this.executionContexts.get(params.executionContextId);
    if(!frameId||frameId!==this.mainFrameId||typeof params.payload!=='string'||params.payload.length>2048)return;
    let raw;try{raw=JSON.parse(params.payload);}catch{return;}
    const keys=['schema','event_type','is_trusted','target_tag','semantic_role','control_type','control_state',
      'form_method','form_control_count','form_required_count','same_origin_form','input_kind'];
    if(!raw||typeof raw!=='object'||Array.isArray(raw)||Object.keys(raw).sort().join(',')!==keys.sort().join(',')||
       raw.schema!=='bba-browser-action-v1'||raw.is_trusted!==true||!ACTION_TYPES.has(raw.event_type)||
       !ACTION_TAGS.has(raw.target_tag)||!ACTION_ROLES.has(raw.semantic_role)||
       !ACTION_CONTROL_TYPES.has(raw.control_type)||!ACTION_STATES.has(raw.control_state)||
       !ACTION_FORM_METHODS.has(raw.form_method)||!ACTION_INPUT_KINDS.has(raw.input_kind)||
       !SAME_ORIGIN_FORM_STATES.has(raw.same_origin_form)||
       !Number.isInteger(raw.form_control_count)||raw.form_control_count<0||raw.form_control_count>256||
       !Number.isInteger(raw.form_required_count)||raw.form_required_count<0||raw.form_required_count>raw.form_control_count)return;
    const observed={action_id:randomUUID(),event_type:raw.event_type,is_trusted:true,
      target_tag:raw.target_tag,semantic_role:raw.semantic_role,control_type:raw.control_type,
      control_state:raw.control_state,form_method:raw.form_method,form_control_count:raw.form_control_count,
      form_required_count:raw.form_required_count,same_origin_form:raw.same_origin_form,input_kind:raw.input_kind,
      observed_at_ms:Date.now()};
    const pageCaptureId=this.captureIdForCDPFrame(frameId);
    if(pageCaptureId)observed.page_capture_id=pageCaptureId;
    if(observed.event_type==='submit'&&observed.page_capture_id&&
       ['get','post'].includes(observed.form_method)&&observed.same_origin_form==='yes'){
      this.formSubmitCandidates.push({action_id:observed.action_id,frameId,generation:this.generation,
        observed_at_ms:observed.observed_at_ms,page_capture_id:observed.page_capture_id,
        form_method:observed.form_method,same_origin_form:observed.same_origin_form});
      if(this.formSubmitCandidates.length>64)this.formSubmitCandidates.splice(0,this.formSubmitCandidates.length-64);
    }
    this.emit('browser-action',observed);
  }
  _receiveJavaScriptDialog(params){
    const types=new Set(['alert','confirm','prompt','beforeunload']);
    if(!params||!types.has(params.type))return;
    const frameId=typeof params.frameId==='string'?params.frameId:'';
    const mainFrame=Boolean(frameId&&frameId===this.mainFrameId);
    const message=typeof params.message==='string'?params.message:null;
    const lengthBucket=message===null?'unavailable':message.length===0?'empty':
      message.length<=80?'short':message.length<=512?'medium':'long';
    const observation={dialog_id:randomUUID(),dialog_type:params.type,
      frame_relation:mainFrame?'main_frame':'other_frame',message_length_bucket:lengthBucket,
      disposition:'left_open_for_user'};
    if(mainFrame){
      const captureId=this.captureIdForCDPFrame(frameId);
      if(captureId)observation.page_capture_id=captureId;
    }
    this.pendingJavaScriptDialog=observation;
    let autoDismiss=false;
    try{autoDismiss=Boolean(this.autoDismissDialogs());}catch{}
    if(!autoDismiss){this.emit('javascript-dialog',observation);return;}
    this._dismissJavaScriptDialog(observation);
  }
  async dismissPendingDialogIfAutomated(){
    const observation=this.pendingJavaScriptDialog;
    if(!observation)return false;
    let autoDismiss=false;
    try{autoDismiss=Boolean(this.autoDismissDialogs());}catch{}
    if(!autoDismiss)return false;
    return this._dismissJavaScriptDialog(observation);
  }
  _dismissJavaScriptDialog(observation){
    if(this.dialogDismissalInFlight?.dialog_id===observation.dialog_id)
      return this.dialogDismissalInFlight.promise;
    const current={...observation,disposition:'dismissed'};
    const promise=(async()=>{
      try{
        await this.contents.debugger.sendCommand('Page.handleJavaScriptDialog',{accept:false});
        if(this.pendingJavaScriptDialog?.dialog_id===observation.dialog_id)
          this.pendingJavaScriptDialog=null;
        this.emit('javascript-dialog',current);
        return true;
      }catch{
        this.emit('javascript-dialog',{...current,disposition:'dismiss_failed'});
        return false;
      }finally{
        if(this.dialogDismissalInFlight?.dialog_id===observation.dialog_id)
          this.dialogDismissalInFlight=null;
      }
    })();
    this.dialogDismissalInFlight={dialog_id:observation.dialog_id,promise};
    return promise;
  }
  captureIdForCDPFrame(frameId){
    const bound=this.boundCapture,mainFrame=this.contents.mainFrame;
    if(!bound||frameId!==this.mainFrameId||bound.generation!==this.generation||!mainFrame||mainFrame.parent!=null||
       mainFrame.frameTreeNodeId!==bound.frameTreeNodeId||mainFrame.url!==bound.url||this.contents.getURL()!==bound.url)return null;
    return bound.capture_id;
  }
  async capture(origin){
    const generation=this.generation,before=this.contents.getURL(),page=httpTargetURL(before);
    if(page.origin!==origin)throw new Error('当前页面与持久任务目标不一致');
    await this.ready;
    if(!await this.pageCaptureReady||this.pageCaptureError)throw new Error(this.pageCaptureError||'浏览器页面观测通道未连接');
    if(this.error||!this.contents.debugger.isAttached())throw new Error(this.error||'浏览器源码通道未连接');
    const frameTree=await this.contents.debugger.sendCommand('Page.getFrameTree');
    const frameId=frameTree.frameTree.frame.id;
    const scriptRevision=this.scriptParseRevisions.get(frameId)||0;
    const world=await this.contents.debugger.sendCommand('Page.createIsolatedWorld',{frameId,worldName:SOURCE_WORLD});
    if(!Number.isSafeInteger(world?.executionContextId))throw new Error('无法创建隔离页面观测上下文');
    const evaluated=await this.contents.debugger.sendCommand('Runtime.evaluate',{
      expression:DOM_SHAPE,contextId:world.executionContextId,returnByValue:true});
    if(evaluated?.exceptionDetails)throw new Error('隔离页面观测失败');
    const domCapture=evaluated?.result?.value;
    if(domCapture?.capture_error)throw new Error(domCapture.capture_error);
    const navigationTargetUrls=Array.isArray(domCapture?.navigation_target_urls)?
      domCapture.navigation_target_urls.map(value=>typeof value==='string'?value:null):[];
    const navigationTargetLabels=Array.isArray(domCapture?.navigation_target_labels)?
      domCapture.navigation_target_labels.map(value=>typeof value==='string'?value:''):[];
    // Exact hrefs are needed only by the desktop main-process navigation
    // adapter. Do not let them enter the serialized source-analysis request.
    if(domCapture&&typeof domCapture==='object'){
      delete domCapture.navigation_target_urls;
      delete domCapture.navigation_target_labels;
    }
    if(domCapture?.navigation)domCapture.navigation.navigation_event=this.navigationEvent;
    const dom=domCapture?.dom||domCapture;
    const inventory=Array.isArray(domCapture?.script_inventory)?domCapture.script_inventory:[];
    const records=[...this.scripts.values()].filter(s=>
      s.executionContextAuxData?.frameId===frameId&&s.executionContextAuxData?.isDefault===true);
    const scripts=[],runtimeSources=[],missingURLRecords=[],externalRefs=[];
    let omitted=this.overflow,total=0,missingURLIndex=0,externalIndex=0;
    const appendSource=(path,source,sourceKind)=>{
      if(scripts.length>=MAX_CAPTURED_SCRIPTS)return 'source_count_limit';
      if(typeof source!=='string')return 'source_fetch_failed';
      const bytes=Buffer.byteLength(source,'utf8');
      if(bytes>MAX_SCRIPT_BYTES||total+bytes>MAX_TOTAL_SCRIPT_BYTES)return 'source_capacity_limit';
      scripts.push({path,source,...(sourceKind?{source_kind:sourceKind}:{})});
      total+=bytes;return null;
    };
    for(const entry of records){
      const runtime={url:typeof entry.url==='string'?entry.url:'',
        source:null,captureDisposition:'source_captured',
        metadata:entry.metadata,sourceLength:entry.sourceLength,engineScriptHash:entry.engineScriptHash,
        omitted:false,inferredZeroEffectNoop:false};runtimeSources.push(runtime);
      // Keep only a redacted reason code for unmatched runtime scripts; never
      // retain the URL, source text, or script id in the binding receipt.
      if(entry.hasSourceURL){runtime.captureDisposition='source_url_marker_excluded';omitted++;continue;}
      if(entry.urlDisposition==='script_url_missing'){
        runtime.captureDisposition='script_url_missing';missingURLRecords.push({entry,runtime});continue;
      }
      // A cross-origin script is not out of scope -- it is where the site's logic lives.
      //
      // This branch used to drop every script whose URL was not the task's own origin.
      // Measured on books.toscrape.com: 7 external scripts, jQuery 1.9.1 among them, all
      // discarded before analysis, so `script_count` reported 2 and the report looked like
      // the page had almost no JavaScript. On a real site the opposite is true: the page's
      // own HTML is a shell and the behaviour is in bundles served from a CDN.
      //
      // The scope rule still governs what the task may *reach*. Reading a script the page
      // already loaded and executed is observation, not a new request, so the bytes are
      // admitted and the URL is recorded as provenance with its relation to the origin.
      if(!runtime.url){
        runtime.captureDisposition='script_url_missing';omitted++;continue;
      }
      if(scripts.length>=MAX_CAPTURED_SCRIPTS){runtime.captureDisposition='source_count_limit';omitted++;continue;}
      try{
        const {scriptSource}=await this.contents.debugger.sendCommand('Debugger.getScriptSource',{scriptId:entry.scriptId});
        const sameOrigin=inScope(runtime.url,origin);
        if(sameOrigin){
          const rejected=appendSource(new URL(runtime.url).pathname,scriptSource);
          if(rejected){runtime.captureDisposition=rejected;omitted++;continue;}
        }else{
          // Synthetic key, never the site URL: the path is a local receipt id, and the
          // real address travels in `external_scripts` so it cannot be mistaken for a
          // resolvable path the analyzer fetched itself.
          externalIndex++;
          const rejected=appendSource(`/__external__/script/${externalIndex}.js`,
            scriptSource,'external_script');
          if(rejected){externalIndex--;runtime.captureDisposition=rejected;omitted++;continue;}
          externalRefs.push({url:runtime.url,
            origin_relation:new URL(runtime.url).origin===origin?'same_origin':'cross_origin'});
        }
        runtime.source=scriptSource;
      }catch{runtime.captureDisposition='source_fetch_failed';omitted++;}
    }
    const inlineFingerprints=new Set();
    for(let index=0;index<inventory.length;index++){
      const element=inventory[index];
      if(element?.executable!==true||element?.srcPresent===true)continue;
      if(element?.sourceUnavailable===true||typeof element?.source!=='string'){omitted++;continue;}
      const rejected=appendSource(`/__dom__/inline-script/${index+1}.js`,element.source,'dom_inline_script');
      if(rejected){omitted++;continue;}
      inlineFingerprints.add(sourceFingerprint(element.source));
    }
    for(const {entry,runtime} of missingURLRecords){
      if(scripts.length>=MAX_CAPTURED_SCRIPTS){runtime.captureDisposition='source_count_limit';omitted++;runtime.omitted=true;continue;}
      if(entry.sourceLength>MAX_SCRIPT_BYTES){runtime.captureDisposition='source_capacity_limit';omitted++;runtime.omitted=true;continue;}
      try{
        if(entry.sourcePromise)await entry.sourcePromise;
        let scriptSource=entry.prefetchedSource;
        if(typeof scriptSource!=='string'){
          const fetched=await this.contents.debugger.sendCommand('Debugger.getScriptSource',{scriptId:entry.scriptId});
          scriptSource=fetched?.scriptSource;
        }
        if(typeof scriptSource!=='string'){runtime.captureDisposition='source_fetch_failed';omitted++;runtime.omitted=true;continue;}
        const bytes=Buffer.byteLength(scriptSource,'utf8');
        if(bytes>MAX_SCRIPT_BYTES||total+bytes>MAX_TOTAL_SCRIPT_BYTES){runtime.captureDisposition='source_capacity_limit';omitted++;runtime.omitted=true;continue;}
        runtime.source=scriptSource;
        if(inlineFingerprints.has(sourceFingerprint(scriptSource)))continue;
        missingURLIndex++;
        const rejected=appendSource(`/__runtime__/url-missing-main-frame/${missingURLIndex}.js`,
          scriptSource,'runtime_url_missing_main_frame');
        if(rejected){runtime.source=null;missingURLIndex--;runtime.captureDisposition=rejected;omitted++;runtime.omitted=true;}
      }catch(error){
        runtime.captureDisposition='source_fetch_failed';
        omitted++;runtime.omitted=true;
      }
    }
    // If Chromium has already released a short URL-less script source, accept
    // it as the exact no-op only when its engine-provided source identity hash
    // equals another main-frame source whose bytes were read and proven `void 0`.
    // Length alone never reclassifies an unavailable runtime script.
    const verifiedNoopHashes=new Set(runtimeSources.filter(row=>row.source===ZERO_EFFECT_RUNTIME_SOURCE&&
      typeof row.engineScriptHash==='string').map(row=>row.engineScriptHash));
    for(const row of runtimeSources){
      if(row.source!==null||row.captureDisposition!=='source_fetch_failed'||
         row.sourceLength!==Buffer.byteLength(ZERO_EFFECT_RUNTIME_SOURCE)||
         typeof row.engineScriptHash!=='string'||!verifiedNoopHashes.has(row.engineScriptHash))continue;
      row.source=ZERO_EFFECT_RUNTIME_SOURCE;row.captureDisposition='script_url_missing';
      row.inferredZeroEffectNoop=true;
      if(row.omitted){omitted--;row.omitted=false;}
    }
    if(this.contents.getURL()!==before||this.generation!==generation)throw new Error('采集期间页面已切换，请重新分析当前页面');
    if((this.scriptParseRevisions.get(frameId)||0)!==scriptRevision)
      throw new Error('采集期间页面脚本发生变化，请重新分析当前页面');
    const scriptDomBinding=bindScriptSurfaces(inventory,runtimeSources,{pageURL:before,origin,
      domScriptCount:Number.isInteger(dom?.script_element_count)?dom.script_element_count:0});
    const capture={capture_id:randomUUID(),origin,page_path:page.pathname,dom,
      ...(domCapture?.document_structure?{document_structure:domCapture.document_structure}:{}),
      ...(domCapture?.navigation?{navigation:domCapture.navigation}:{}),
      // What the page says and what it shows. Without these the capture is a DOM census:
      // it can tell you a heading exists but not what it says, and an operator asking
      // "what is on this page" gets nothing to read.
      ...(domCapture?.text?{text:domCapture.text}:{}),
      ...(domCapture?.images?{images:domCapture.images}:{}),
      scripts,omitted_script_count:omitted,script_dom_binding:scriptDomBinding,
      ...(externalRefs.length?{external_scripts:externalRefs}:{})};
    Object.defineProperty(capture,'__bbaNavigationTargetUrls',{
      value:navigationTargetUrls,enumerable:false,writable:false,configurable:false});
    Object.defineProperty(capture,'__bbaNavigationTargetLabels',{
      value:navigationTargetLabels,enumerable:false,writable:false,configurable:false});
    let noopsToExclude=Math.min(scriptDomBinding.zero_effect_noop_excluded_count,
      scripts.filter(script=>script.source_kind==='runtime_url_missing_main_frame'&&
        script.source===ZERO_EFFECT_RUNTIME_SOURCE).length);
    for(let index=scripts.length-1;index>=0&&noopsToExclude>0;index--){
      const script=scripts[index];
      if(script.source_kind==='runtime_url_missing_main_frame'&&script.source===ZERO_EFFECT_RUNTIME_SOURCE){
        scripts.splice(index,1);noopsToExclude--;
      }
    }
    if(noopsToExclude!==0)throw new Error('zero_effect_noop_capture_accounting_mismatch');
    const mainFrame=this.contents.mainFrame;
    const navigation=this._committedNavigationForCurrentPage(before,generation,mainFrame);
    this.pendingCapture={capture_id:capture.capture_id,generation,url:before,
      frameTreeNodeId:mainFrame?.frameTreeNodeId??null,
      ...(navigation?{navigation_id:navigation.navigation_id}: {})};
    return capture;
  }
  activateCapture(capture){
    const pending=this.pendingCapture,mainFrame=this.contents.mainFrame;
    if(!pending||capture?.capture_id!==pending.capture_id||pending.generation!==this.generation||
       this.contents.getURL()!==pending.url||!mainFrame||pending.frameTreeNodeId===null||
       mainFrame.frameTreeNodeId!==pending.frameTreeNodeId||mainFrame.url!==pending.url){
      this.pendingCapture=null;return false;
    }
    this.boundCapture=pending;
    if(pending.navigation_id&&this.navigation?.navigation_id===pending.navigation_id)
      this.navigation.capture_id=pending.capture_id;
    this.pendingCapture=null;return true;
  }
  captureIdForFrame(frame){
    const bound=this.boundCapture,mainFrame=this.contents.mainFrame;
    if(!bound||bound.generation!==this.generation||!frame||!mainFrame||frame.parent!=null||
       frame.frameTreeNodeId!==bound.frameTreeNodeId||mainFrame.frameTreeNodeId!==bound.frameTreeNodeId||
       frame.url!==bound.url||mainFrame.url!==bound.url||this.contents.getURL()!==bound.url)return null;
    return bound.capture_id;
  }
  navigationRequestMatchState(frame,requestURL,allowCommitted=false){
    const navigation=this.navigation,mainFrame=this.contents.mainFrame;
    if(!navigation||navigation.generation!==this.generation)return 'navigation_not_observed';
    if(!frame||!mainFrame)return 'frame_not_observed';
    if(frame.parent!=null)return 'not_main_frame';
    if(!Number.isInteger(navigation.frameProcessId)||!Number.isInteger(navigation.frameRoutingId)||
       navigation.frameTreeNodeId===null||navigation.frameTreeNodeId===undefined)return 'frame_identity_not_observed';
    if(frame.frameTreeNodeId!==navigation.frameTreeNodeId)return 'request_frame_tree_mismatch';
    if(mainFrame.frameTreeNodeId!==navigation.frameTreeNodeId)return 'current_frame_tree_mismatch';
    // A document request can be reported against the outgoing renderer while
    // Chromium swaps the main-frame process. The stable frame-tree node, exact
    // request/navigation URL, main-frame resource type, and later committed
    // navigation check are the identity contract; process/routing IDs are not.
    if(navigation.committed&&!allowCommitted)return 'navigation_already_committed';
    if(typeof requestURL==='string'&&requestURL!==navigation.url&&requestURL!==navigation.committedUrl)
      return 'request_url_mismatch';
    return 'matched';
  }
  navigationIdForRequestFrame(frame,requestURL,allowCommitted=false){
    if(this.navigationRequestMatchState(frame,requestURL,allowCommitted)!=='matched')return null;
    const navigation=this.navigation;
    return navigation.navigation_id;
  }
  formSubmissionForRequestFrame(frame,method,requestURL,allowCommitted=false){
    const navigation=this.navigation;
    if(!this.navigationIdForRequestFrame(frame,requestURL,allowCommitted))return null;
    if(navigation.form_submission_state==='ambiguous')return {state:'ambiguous'};
    if(navigation.form_submission_state!=='pending_method_check'||navigation.form_submission_bound)return null;
    const requestMethod=typeof method==='string'?method.toLowerCase():'';
    if(requestMethod!==navigation.form_submission_method){
      navigation.form_submission_state='ambiguous';
      return {state:'ambiguous'};
    }
    navigation.form_submission_bound=true;
    navigation.form_submission_state='matched_unique';
    return {state:'matched_unique',action_id:navigation.form_submission_action_id,
      request_page_capture_id:navigation.form_submission_page_capture_id};
  }
  formSubmissionForCapture(capture){
    if(!this.responseNavigationIdForCapture(capture))return {state:'not_observed'};
    const navigation=this.navigation;
    if(navigation?.form_submission_state==='matched_unique')return {
      state:'matched_unique',action_id:navigation.form_submission_action_id,
      request_page_capture_id:navigation.form_submission_page_capture_id};
    if(navigation?.form_submission_state==='ambiguous')return {state:'ambiguous'};
    return {state:'not_observed'};
  }
  responseNavigationIdForCapture(capture){
    const bound=this.boundCapture;
    if(!bound||capture?.capture_id!==bound.capture_id||bound.generation!==this.generation||
       !bound.navigation_id||this.contents.getURL()!==bound.url)return null;
    return bound.navigation_id;
  }
  _committedNavigationForCurrentPage(url,generation,mainFrame){
    const navigation=this.navigation;
    if(!navigation||!navigation.committed||navigation.capture_id||navigation.generation!==generation||
       navigation.committedUrl!==url||this.contents.getURL()!==url||!mainFrame||mainFrame.parent!=null||
       !Number.isInteger(navigation.frameProcessId)||!Number.isInteger(navigation.frameRoutingId)||
       mainFrame.frameTreeNodeId!==navigation.frameTreeNodeId)return null;
    return navigation;
  }
}
module.exports={BrowserSourceCapture,DOM_SHAPE,bindScriptSurfaces};
