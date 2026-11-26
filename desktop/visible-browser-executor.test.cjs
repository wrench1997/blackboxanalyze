'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {EventEmitter}=require('node:events');
const {createHash}=require('node:crypto');
const {executeVisibleBrowserCommand,validateVisibleBrowserCommand}=require('./visible-browser-executor.cjs');
const {freshEvaluatorPartition}=require('./task-browser-session.cjs');

const taskId='11111111-1111-4111-8111-111111111111';
const actionId='22222222-2222-4222-8222-222222222222';
const origin='http://127.0.0.1:19793';
const sourceHash='a'.repeat(64);
const domRequests=[{method:'GET',path:'/'},{method:'GET',path:'/app.js'},
  {method:'GET',path:'/missing'}];

function command(role='dom_submit_candidate',fixtureProfile='dom_matched_suite_v1'){
  const submitted=role!=='observe_only';
  const mode=role==='dom_submit_hard_negative'||role==='prototype_submit_hard_negative'
    ?'safe':role==='observe_only'?'not_observed':'unsafe';
  const prototype=['prototype_matched_suite_v1','cve_range_lodash_v1']
    .includes(fixtureProfile);
  return {schema:'bba-visible-browser-command-v1',command_id:'33333333-3333-4333-8333-333333333333',
    task_id:taskId,action_id:actionId,target_origin:origin,expected_source_sha256:sourceHash,
    fixture_profile:fixtureProfile,
    browser_context_ref:'44444444-4444-4444-8444-444444444444',
    adapter_ref:prototype?'local-prototype-canary-v1':'local-dom-canary-v1',role_ref:role,submitted,form_mode:mode,
    nonce:'bba-0123456789abcdef01234567',allowed_requests:fixtureProfile==='dom_post_matched_suite_v1'
      ? [...domRequests,{method:'POST',path:'/echo'}] : domRequests,
    command_token:'c'.repeat(64)};
}

function freshContext(value,generation){
  return {taskId,browserContextRef:value.browser_context_ref,
    partition:freshEvaluatorPartition(taskId,value.browser_context_ref),generation,fresh:true};
}

function visiblePage({path='/',origin:pageOrigin=origin,baseline={result_empty:true},
    dialogs=false,dialogDelayMs=0,dialogMessage='bba-0123456789abcdef01234567',dialogType='alert',
    source=sourceHash,postExchange=false,
    submit={submitted:true,result_text_is_canary:false},
    prototypeEffect={state:'observed',object_prototype_changed:true,canary_inherited:true,
      canary_own_property:false,global_prototype_unchanged:true},
    prototypeBaseline={state:'observed',object_prototype_changed:false,canary_inherited:false,
      canary_own_property:false,global_prototype_unchanged:true}}={}){
  const debuggerApi=new EventEmitter(),commands=[];
  debuggerApi.isAttached=()=>true;
  debuggerApi.sendCommand=async(method,params)=>{commands.push({method,params});
    if(method==='Network.getResponseBody')return {body:'{"value":"canary"}',base64Encoded:false};
    if(method==='Page.handleJavaScriptDialog'){
      await new Promise(resolve=>setImmediate(resolve));
      debuggerApi.emit('message',{},'Page.javascriptDialogClosed',{result:params?.accept===true,userInput:''});
    }
    return {};};
  // In production BrowserSourceCapture owns dismissal. The executor only
  // observes the exact probe alert and resumed page result, never a second CDP command.
  debuggerApi.on('message',(_event,method)=>{
    if(method==='Page.javascriptDialogOpening')
      void debuggerApi.sendCommand('Page.handleJavaScriptDialog',{accept:false});
  });
  const contents={debugger:debuggerApi,isDestroyed:()=>false,
    getURL:()=>pageOrigin+path,commands,executed:0,scripts:[],
    executeJavaScript:async script=>{
      contents.executed++;
      contents.scripts.push(script);
      if(script.includes("fetch('/app.js'"))return {page_origin:pageOrigin,page_path:path,page_ready:true,
        source_response_status:200,source_response_redirected:false,browser_source_sha256:source,
        result_empty:baseline.result_empty,form_present:true,input_present:true,
        mode_selector_present:true,script_path:true,
        ...(script.includes('prototype_baseline')?{prototype_baseline:prototypeBaseline}:{})};
      if(script.includes('form.requestSubmit')){
        if(postExchange){
          const requestId='request-post-1';
          debuggerApi.emit('message',{},'Network.requestWillBeSent',{requestId,request:{
            url:origin+'/echo',method:'POST',postData:'{"value":"canary"}',
            headers:{'Content-Type':'application/json'}}});
          debuggerApi.emit('message',{},'Network.responseReceived',{requestId,response:{
            url:origin+'/echo',status:200,headers:{'Content-Type':'application/json'}}});
          debuggerApi.emit('message',{},'Network.loadingFinished',{requestId,encodedDataLength:18});
        }
        if(dialogs){
          const open=()=>debuggerApi.emit('message',{},'Page.javascriptDialogOpening',
            {type:dialogType,message:dialogMessage});
          if(dialogDelayMs>0)setTimeout(open,dialogDelayMs);else open();
        }
        return {...submit,...(script.includes('__bbaReadPrototypeEffect')
          ?{prototype_effect:prototypeEffect}:{})};
      }
      throw new Error('unexpected_fixed_script');
    }};
  return {contents,debuggerApi,commands};
}

test('command contract allows only the fixed task-bound local action vocabulary',()=>{
  const value=command();
  assert.deepEqual(validateVisibleBrowserCommand(value,{taskId,actionId,targetOrigin:origin}),
    {submitted:true,mode:'unsafe'});
  assert.throws(()=>validateVisibleBrowserCommand({...value,target_origin:'http://127.0.0.1:19791'},
    {taskId,actionId,targetOrigin:origin}),/unsupported_command/);
  assert.throws(()=>validateVisibleBrowserCommand({...value,allowed_paths:['/','/admin']},
    {taskId,actionId,targetOrigin:origin}),/unsupported_command/);
  const bound={...value,plan_receipt_sha256:'d'.repeat(64)};
  assert.deepEqual(validateVisibleBrowserCommand(bound,{taskId,actionId,targetOrigin:origin}),
    {submitted:true,mode:'unsafe'});
  assert.throws(()=>validateVisibleBrowserCommand({...bound,plan_receipt_sha256:'bad'},
    {taskId,actionId,targetOrigin:origin}),/unsupported_command/);
});

test('candidate action runs in the visible task page and returns a bounded observation',async()=>{
  const value=command(),page=visiblePage({dialogs:true,dialogDelayMs:450});
  const result=await executeVisibleBrowserCommand({command:value,taskId,actionId,targetOrigin:origin,
    contents:page.contents,generation:7,browserContext:freshContext(value,7),isVisible:()=>true,isActive:()=>true,
    blockedRequestCount:()=>0});
  assert.equal(result.status,'completed');
  assert.equal(result.observation.execution_surface,'electron_visible_browserview');
  assert.equal(result.observation.browser_view_generation,7);
  assert.equal(result.observation.browser_view_visible,true);
  assert.equal(result.observation.browser_context_ref,value.browser_context_ref);
  assert.equal(result.observation.dialog_count,1);
  assert.equal(result.observation.expected_dialog_matches,1);
  assert.equal(page.commands.filter(row=>row.method==='Page.handleJavaScriptDialog').length,1,
    'only the shared BrowserSourceCapture owner dismisses the dialog');
  assert.equal(result.observation.submitted,true);
  assert.equal(result.observation.form_mode,'unsafe');
  assert.equal(result.observation.fresh_browser_context,true);
  assert.equal(result.observation.probe_nonce_sha256,
    createHash('sha256').update(value.nonce).digest('hex'));
  assert.equal(page.contents.executed,2);
  assert.equal(result.command_token,value.command_token);
});

test('unsafe candidate refuses a non-alert or non-matching dialog marker',async()=>{
  for(const dialog of [
    {dialogType:'confirm',dialogMessage:'bba-0123456789abcdef01234567'},
    {dialogType:'alert',dialogMessage:'bba-ffffffffffffffffffffffff'},
  ]){
    const value=command(),page=visiblePage({dialogs:true,...dialog});
    const result=await executeVisibleBrowserCommand({command:value,taskId,actionId,targetOrigin:origin,
      contents:page.contents,generation:7,browserContext:freshContext(value,7),isVisible:()=>true,isActive:()=>true,
      blockedRequestCount:()=>0});
    assert.equal(result.status,'outcome_unknown');
    assert.equal(result.failure_class,'browser_execution_unknown');
    assert.equal(page.commands.filter(row=>row.method==='Page.handleJavaScriptDialog').length,1);
  }
});

test('task plan binding is echoed in the browser receipt for later audit correlation',async()=>{
  const value={...command('dom_submit_hard_negative'),plan_receipt_sha256:'d'.repeat(64)};
  const page=visiblePage({submit:{submitted:true,result_text_is_canary:true}});
  const result=await executeVisibleBrowserCommand({command:value,taskId,actionId,targetOrigin:origin,
    contents:page.contents,generation:6,browserContext:freshContext(value,6),isVisible:()=>true,isActive:()=>true});
  assert.equal(result.status,'completed');
  assert.equal(result.observation.plan_receipt_sha256,value.plan_receipt_sha256);
});

test('matched safe control and ASK do not submit an unsafe canary',async()=>{
  const safe=command('dom_submit_hard_negative'),safePage=visiblePage({
    submit:{submitted:true,result_text_is_canary:true}});
  const safeResult=await executeVisibleBrowserCommand({command:safe,taskId,actionId,targetOrigin:origin,
    contents:safePage.contents,generation:2,browserContext:freshContext(safe,2),isVisible:()=>true,isActive:()=>true});
  assert.equal(safeResult.status,'completed');
  assert.equal(safeResult.observation.form_mode,'safe');
  assert.equal(safeResult.observation.dialog_count,0);
  assert.equal(safeResult.observation.result_text_is_canary,true);

  const ask=command('observe_only'),askPage=visiblePage();
  const askResult=await executeVisibleBrowserCommand({command:ask,taskId,actionId,targetOrigin:origin,
    contents:askPage.contents,generation:3,browserContext:freshContext(ask,3),isVisible:()=>true,isActive:()=>true});
  assert.equal(askResult.status,'completed');
  assert.equal(askResult.observation.submitted,false);
  assert.equal(askResult.observation.form_mode,'not_observed');
  assert.equal(askPage.contents.executed,1);
});

test('hidden, dirty, or wrong-origin pages stop before any active action',async()=>{
  const hidden=visiblePage();
  const hiddenCommand=command();
  const hiddenResult=await executeVisibleBrowserCommand({command:hiddenCommand,taskId,actionId,targetOrigin:origin,
    contents:hidden.contents,generation:1,browserContext:freshContext(hiddenCommand,1),isVisible:()=>false,isActive:()=>true});
  assert.equal(hiddenResult.status,'not_started');
  assert.equal(hidden.contents.executed,0);

  const dirty=visiblePage({baseline:{result_empty:false}});
  const dirtyCommand=command();
  const dirtyResult=await executeVisibleBrowserCommand({command:dirtyCommand,taskId,actionId,targetOrigin:origin,
    contents:dirty.contents,generation:1,browserContext:freshContext(dirtyCommand,1),isVisible:()=>true,isActive:()=>true});
  assert.equal(dirtyResult.status,'not_started');
  assert.equal(dirtyResult.failure_class,'page_precondition_failed');
  assert.equal(dirty.contents.executed,1);

  const wrong=visiblePage({origin:'http://127.0.0.1:19791'});
  const wrongCommand=command();
  const wrongResult=await executeVisibleBrowserCommand({command:wrongCommand,taskId,actionId,targetOrigin:origin,
    contents:wrong.contents,generation:1,browserContext:freshContext(wrongCommand,1),isVisible:()=>true,isActive:()=>true});
  assert.equal(wrongResult.status,'not_started');
  assert.equal(wrongResult.failure_class,'target_mismatch');
  assert.equal(wrong.contents.executed,0);
});

test('a persistent task profile cannot satisfy the fresh-evaluator context contract',async()=>{
  const value=command(),page=visiblePage();
  const result=await executeVisibleBrowserCommand({command:value,taskId,actionId,targetOrigin:origin,
    contents:page.contents,generation:4,
    browserContext:{taskId,browserContextRef:value.browser_context_ref,
      partition:`persist:bba-task-${taskId}`,generation:4,fresh:true},
    isVisible:()=>true,isActive:()=>true});
  assert.equal(result.status,'not_started');
  assert.equal(result.failure_class,'browser_unavailable');
  assert.equal(page.contents.executed,0);
});

test('POST-backed DOM role captures one hash-only same-origin echo exchange',async()=>{
  const value=command('dom_submit_candidate','dom_post_matched_suite_v1');
  const page=visiblePage({dialogs:true,postExchange:true});
  const result=await executeVisibleBrowserCommand({command:value,taskId,actionId,targetOrigin:origin,
    contents:page.contents,generation:9,browserContext:freshContext(value,9),isVisible:()=>true,isActive:()=>true});
  assert.equal(result.status,'completed');
  assert.equal(result.observation.dialog_count,1);
  assert.deepEqual(result.observation.http_exchange,{state:'observed',method:'POST',route:'/echo',
    status_code:200,redirected:false,content_type:'application/json',
    request_bytes:Buffer.byteLength('{"value":"canary"}'),response_bytes:Buffer.byteLength('{"value":"canary"}'),
    request_sha256:createHash('sha256').update('{"value":"canary"}').digest('hex'),
    response_sha256:createHash('sha256').update('{"value":"canary"}').digest('hex'),
    raw_request_persisted:false,raw_response_persisted:false});
  assert.ok(page.commands.some(row=>row.method==='Network.enable'));
  assert.ok(page.commands.some(row=>row.method==='Network.getResponseBody'));
  assert.equal(JSON.stringify(result).includes('request_post-1'),false);
});

test('POST profile ASK records no exchange and the DOM profile cannot open POST routes',async()=>{
  const ask=command('observe_only','dom_post_matched_suite_v1');
  const page=visiblePage();
  const result=await executeVisibleBrowserCommand({command:ask,taskId,actionId,targetOrigin:origin,
    contents:page.contents,generation:10,browserContext:freshContext(ask,10),isVisible:()=>true,isActive:()=>true});
  assert.equal(result.status,'completed');
  assert.deepEqual(result.observation.http_exchange,{state:'not_observed',method:null,route:null,
    status_code:null,redirected:null,content_type:null,request_bytes:null,response_bytes:null,
    request_sha256:null,response_sha256:null,raw_request_persisted:false,raw_response_persisted:false});
  const invalid={...command(),allowed_requests:[...domRequests,{method:'POST',path:'/echo'}]};
  assert.throws(()=>validateVisibleBrowserCommand(invalid,{taskId,actionId,targetOrigin:origin}),/unsupported_command/);
  const missing={...command('dom_submit_candidate','dom_post_matched_suite_v1'),
    allowed_requests:domRequests};
  assert.throws(()=>validateVisibleBrowserCommand(missing,{taskId,actionId,targetOrigin:origin}),/unsupported_command/);
});

test('prototype matched-suite commands return typed object-scoped effects and keep ASK inert',async()=>{
  const effect={state:'observed',object_prototype_changed:true,canary_inherited:true,
    canary_own_property:false,global_prototype_unchanged:true};
  const candidate=command('prototype_submit_candidate','prototype_matched_suite_v1');
  const candidatePage=visiblePage({prototypeEffect:effect});
  const candidateResult=await executeVisibleBrowserCommand({command:candidate,taskId,actionId,
    targetOrigin:origin,contents:candidatePage.contents,generation:11,
    browserContext:freshContext(candidate,11),isVisible:()=>true,isActive:()=>true});
  assert.equal(candidateResult.status,'completed');
  assert.deepEqual(candidateResult.observation.prototype_baseline,
    {state:'observed',object_prototype_changed:false,canary_inherited:false,
      canary_own_property:false,global_prototype_unchanged:true});
  assert.deepEqual(candidateResult.observation.prototype_effect,effect);
  assert.equal(candidateResult.observation.dialog_count,0);
  assert.equal(candidateResult.observation.result_text_is_canary,false);
  const submitScript=candidatePage.contents.scripts.find(script=>script.includes('form.requestSubmit'));
  assert.match(submitScript,/JSON\.stringify\(\{__bba_canary_v1:c\.nonce\}\)/);
  assert.doesNotMatch(submitScript,/eval\(|new Function\(|https?:\/\//);

  const negativeEffect={state:'observed',object_prototype_changed:false,canary_inherited:false,
    canary_own_property:false,global_prototype_unchanged:true};
  const negative=command('prototype_submit_hard_negative','prototype_matched_suite_v1');
  const negativePage=visiblePage({prototypeEffect:negativeEffect});
  const negativeResult=await executeVisibleBrowserCommand({command:negative,taskId,actionId,
    targetOrigin:origin,contents:negativePage.contents,generation:12,
    browserContext:freshContext(negative,12),isVisible:()=>true,isActive:()=>true});
  assert.equal(negativeResult.status,'completed');
  assert.deepEqual(negativeResult.observation.prototype_effect,negativeEffect);
  assert.equal(negativeResult.observation.dialog_count,0);

  const ask=command('observe_only','prototype_matched_suite_v1');
  const askPage=visiblePage();
  const askResult=await executeVisibleBrowserCommand({command:ask,taskId,actionId,
    targetOrigin:origin,contents:askPage.contents,generation:13,
    browserContext:freshContext(ask,13),isVisible:()=>true,isActive:()=>true});
  assert.equal(askResult.status,'completed');
  assert.equal(askResult.observation.submitted,false);
  assert.equal(askResult.observation.prototype_effect.state,'not_observed');
  assert.equal(askPage.contents.executed,1);
});

test('prototype commands fail closed on a dirty baseline or mismatched role/profile',async()=>{
  const value=command('prototype_submit_candidate','prototype_matched_suite_v1');
  assert.throws(()=>validateVisibleBrowserCommand({...value,adapter_ref:'local-dom-canary-v1'},
    {taskId,actionId,targetOrigin:origin}),/unsupported_command/);
  assert.throws(()=>validateVisibleBrowserCommand({...value,fixture_profile:'dom_matched_suite_v1'},
    {taskId,actionId,targetOrigin:origin}),/unsupported_command/);
  const page=visiblePage({prototypeBaseline:{state:'observed',object_prototype_changed:false,
    canary_inherited:false,canary_own_property:false,global_prototype_unchanged:false}});
  const result=await executeVisibleBrowserCommand({command:value,taskId,actionId,targetOrigin:origin,
    contents:page.contents,generation:14,browserContext:freshContext(value,14),
    isVisible:()=>true,isActive:()=>true});
  assert.equal(result.status,'not_started');
  assert.equal(result.failure_class,'page_precondition_failed');
  assert.equal(page.contents.executed,1);
});

test('the cve range profile requires its library script and only for itself',()=>{
  const range=command('prototype_submit_candidate','cve_range_lodash_v1');
  const withLibrary={...range,
    allowed_requests:[...range.allowed_requests,{method:'GET',path:'/lodash.js'}]};
  const role=validateVisibleBrowserCommand(withLibrary,{taskId,actionId,targetOrigin:origin});
  assert.equal(role.prototype,true);
  assert.equal(role.mode,'unsafe');
  // without the extra script the command is refused: the page has to be able to fetch its library
  assert.throws(()=>validateVisibleBrowserCommand(range,{taskId,actionId,targetOrigin:origin}),
    /unsupported_command/);
  // and the prototype profile must NOT accept the library route
  const proto=command('prototype_submit_candidate','prototype_matched_suite_v1');
  assert.throws(()=>validateVisibleBrowserCommand(
    {...proto,allowed_requests:withLibrary.allowed_requests},
    {taskId,actionId,targetOrigin:origin}),/unsupported_command/);
});
