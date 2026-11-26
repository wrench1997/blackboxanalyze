'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {TaskClient,PLAN_CONTRACT_VERSION,AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
  TASK_LANE_MODE_API_VERSION,JOINED_EVIDENCE_BINDING_API_VERSION,
  JOINED_ROUTE_DISPATCH_API_VERSION}=require('./task-client.cjs');
const {buildPassiveWebScope}=require('./authorized-web-scope.cjs');

const taskId='12345678-1234-1234-1234-123456789abc';

test('repository analysis is posted to the selected task with bounded timeout',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({analysis:{status:'incomplete'}})};
  });
  const selection={selection_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
    source_authorization:{authorization_id:'eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee',confirmed:true,
      confirmation_surface:'native_main_dialog'},files:[{path:'a.py',source:'x=1'}]};
  await client.analyzeRepositorySource(taskId,selection);
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/repository-source-analysis`);
  assert.equal(request.options.method,'POST');
  assert.deepEqual(JSON.parse(request.options.body),selection);
});

test('dependency snapshot uses a separate task-bound analysis route',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({analysis:{status:'incomplete'}})};
  });
  const selection={selection_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
    source_authorization:{authorization_id:'eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee',confirmed:true,
      confirmation_surface:'native_main_dialog'},
    files:[{path:'package.json',source:'{}'},{path:'package-lock.json',source:'{}'}]};
  await client.analyzeRepositoryDependencies(taskId,selection);
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/repository-dependency-analysis`);
  assert.equal(request.options.method,'POST');
  assert.deepEqual(JSON.parse(request.options.body),selection);
});

test('task API health checks the readiness route without reading task rows',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({status:'ready',
      planner_contract_version:PLAN_CONTRACT_VERSION,
      authorized_passive_scope_api_version:AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
      task_lane_mode_api_version:TASK_LANE_MODE_API_VERSION,
      task_lane_schema_status:'current',
      joined_evidence_binding_api_version:JOINED_EVIDENCE_BINDING_API_VERSION,
      joined_route_dispatch_api_version:JOINED_ROUTE_DISPATCH_API_VERSION,
      joined_route_trace_trust_status:'unconfigured',
      joined_attestation_verifier_status:'unconfigured'})};
  });
  assert.deepEqual(await client.health(),{status:'ready',planner_contract_status:'current',
    authorized_scope_api_status:'current',task_lane_mode_api_status:'current',
    task_lane_schema_status:'current',joined_evidence_binding_api_status:'current',
    joined_route_dispatch_api_status:'current',
    joined_route_trace_trust_status:'unconfigured',
    joined_attestation_verifier_status:'unconfigured',
    deepseek_provider:'loopback_8861',deepseek_provider_status:'unknown'});
  assert.equal(request.url,'http://127.0.0.1:8123/api/audit/tasks/health');
  assert.equal(request.options.method,'GET');
  assert.equal(request.options.redirect,'error');
});

test('legacy task API may be database-ready but cannot receive a current Agent plan',async()=>{
  const requests=[];
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    requests.push({url,options});
    return {ok:true,status:200,json:async()=>({status:'ready'})};
  });
  assert.deepEqual(await client.health(),{status:'ready',planner_contract_status:'outdated',
    authorized_scope_api_status:'outdated',task_lane_mode_api_status:'outdated',
    task_lane_schema_status:'migration_required',joined_evidence_binding_api_status:'outdated',
    joined_route_dispatch_api_status:'outdated',
    joined_route_trace_trust_status:'unavailable',
    joined_attestation_verifier_status:'unavailable',
    deepseek_provider:'loopback_8861',deepseek_provider_status:'unknown'});
  await assert.rejects(()=>client.deepseekPlan(taskId,{
    turn_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    messages:[{role:'user',content:'检查当前页面'}]
  }),error=>error.code==='task_plan_contract_mismatch'&&error.message.includes('重启本机任务 API'));
  assert.equal(requests.length,2);
  assert.ok(requests.every(row=>row.url.endsWith('/api/audit/tasks/health')));
});

test('task API health exposes actionable schema state and sanitizes table names',async()=>{
  const client=new TaskClient('http://127.0.0.1:8123',async()=>({ok:false,status:503,json:async()=>({detail:{
    code:'audit_schema_unready',missing_tables:['audit_tasks','bad table','audit_events']}})}));
  assert.deepEqual(await client.health(),{status:'schema_unready',missing_tables:['audit_tasks','audit_events']});
});

test('task API health distinguishes offline and legacy service endpoints',async()=>{
  const offline=new TaskClient('http://127.0.0.1:8123',async()=>{throw new TypeError('fetch failed');});
  const legacy=new TaskClient('http://127.0.0.1:8123',async()=>({ok:false,status:404,json:async()=>({detail:'not found'})}));
  assert.deepEqual(await offline.health(),{status:'offline'});
  assert.deepEqual(await legacy.health(),{status:'version_mismatch'});
});

test('source capability inventory is a separate bounded-time read-only API contract',async()=>{
  let request;
  const inventory={schema:'bba-website-audit-capabilities-v2',desktop_workbench:{
    source_status:'incomplete',components:{browser_and_http_observation:{source_status:'present',sources:[]}}}};
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>inventory};
  });
  assert.deepEqual(await client.capabilityInventory(),inventory);
  assert.equal(request.url,'http://127.0.0.1:8123/api/audit/capabilities');
  assert.equal(request.options.method,'GET');
  assert.equal(request.options.redirect,'error');
  assert.equal(request.options.headers.Accept,'application/json');
});

test('source capability inventory reports an older backend without guessing component state',async()=>{
  const client=new TaskClient('http://127.0.0.1:8123',async()=>({ok:false,status:404,
    json:async()=>({detail:'Not Found'})}));
  await assert.rejects(()=>client.capabilityInventory(),error=>
    error.code==='capability_inventory_unavailable'&&error.message.includes('版本较旧'));
});

test('source capability inventory rejects an incompatible response contract',async()=>{
  const client=new TaskClient('http://127.0.0.1:8123',async()=>({ok:true,status:200,
    json:async()=>({schema:'unknown',desktop_workbench:{components:{}}})}));
  await assert.rejects(()=>client.capabilityInventory(),error=>
    error.code==='capability_inventory_contract_mismatch');
});

test('page candidate request is bounded independently of the full Agent turn',async()=>{
  let requestedTimeout=null,request;
  const originalTimeout=AbortSignal.timeout;
  AbortSignal.timeout=ms=>{requestedTimeout=ms;return new AbortController().signal;};
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({model_receipt:{forward_count:1}})};
  });
  try{
    await client.runBrowserModelB(taskId,{capture_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'});
  }finally{AbortSignal.timeout=originalTimeout;}
  assert.equal(requestedTimeout,140000);
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/source-model-b`);
  assert.equal(request.options.method,'POST');
});

test('active start can bind the exact visible BrowserView capture',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({status:'preflight'})};
  });
  const visibleCapture={capture_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',origin:'http://127.0.0.1:19793',
    page_path:'/',dom:{script_element_count:1},document_structure:{},navigation:{},
    script_dom_binding:{},scripts:[{path:'/app.js',source:'fixture();'}],omitted_script_count:0};
  await client.control(taskId,'start',7,{visible_capture:visibleCapture});
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/start`);
  assert.deepEqual(JSON.parse(request.options.body),{expected_revision:7,visible_capture:visibleCapture});
  assert.throws(()=>client.control(taskId,'resume',7,{visible_capture:visibleCapture}),/无效任务控制/);
  assert.throws(()=>client.control(taskId,'start',7,{other:'not-allowed'}),/无效任务控制/);
});

test('new task records only the authorized origin, not a page path or query values',async()=>{
  let body;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    if(url.endsWith('/api/audit/tasks/health'))return {ok:true,status:200,json:async()=>({status:'ready',
      planner_contract_version:PLAN_CONTRACT_VERSION,
      authorized_passive_scope_api_version:AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
      task_lane_mode_api_version:TASK_LANE_MODE_API_VERSION,task_lane_schema_status:'current'})};
    body=JSON.parse(options.body);return {ok:true,status:202,json:async()=>({id:taskId})};
  });
  await client.create('http://127.0.0.1:19793/candidate?token=local-secret#panel');
  assert.deepEqual(body,{target_url:'http://127.0.0.1:19793/',max_actions:40,
    mode:'website_frontend_only',lane_mode:'website_only'});
});

test('legacy task API cannot create an authorized website task without scope support',async()=>{
  const requests=[];
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    requests.push({url,options});
    return {ok:true,status:200,json:async()=>({status:'ready',planner_contract_version:PLAN_CONTRACT_VERSION})};
  });
  const scope=buildPassiveWebScope({targetUrl:'http://fixture.test:18761/candidate',
    authorizationReference:'LOCAL-FIXTURE-API-1',dnsPins:['127.0.0.1'],allowPrivateNetwork:true});
  await assert.rejects(()=>client.create('http://fixture.test:18761/candidate',scope),error=>
    error.code==='task_api_scope_contract_outdated'&&error.message.includes('调查未创建'));
  assert.equal(requests.length,1);
  assert.equal(requests[0].options.method,'GET');
  assert.ok(requests[0].url.endsWith('/api/audit/tasks/health'));
});

test('current task API creates an authorized task only after its capability handshake',async()=>{
  const requests=[];
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    requests.push({url,options});
    if(url.endsWith('/api/audit/tasks/health'))return {ok:true,status:200,json:async()=>({status:'ready',
      planner_contract_version:PLAN_CONTRACT_VERSION,
      authorized_passive_scope_api_version:AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
      task_lane_mode_api_version:TASK_LANE_MODE_API_VERSION,
      task_lane_schema_status:'current'})};
    return {ok:true,status:202,json:async()=>({id:taskId})};
  });
  const scope=buildPassiveWebScope({targetUrl:'http://fixture.test:18761/candidate',
    authorizationReference:'LOCAL-FIXTURE-API-1',dnsPins:['127.0.0.1'],allowPrivateNetwork:true});
  await client.create('http://fixture.test:18761/candidate',scope);
  assert.equal(requests.length,2);
  assert.equal(requests[0].options.method,'GET');
  assert.equal(requests[1].options.method,'POST');
  assert.equal(JSON.parse(requests[1].options.body).scope_contract.scope_id,scope.scope_id);
  assert.equal(JSON.parse(requests[1].options.body).lane_mode,'website_only');
});

test('source-only creation has no target URL and refuses an old lane schema',async()=>{
  let body;
  const current=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    if(url.endsWith('/api/audit/tasks/health'))return {ok:true,status:200,json:async()=>({status:'ready',
      planner_contract_version:PLAN_CONTRACT_VERSION,
      authorized_passive_scope_api_version:AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
      task_lane_mode_api_version:TASK_LANE_MODE_API_VERSION,task_lane_schema_status:'current'})};
    body=JSON.parse(options.body);return {ok:true,status:202,json:async()=>({id:taskId})};
  });
  await current.createSourceOnly();
  assert.deepEqual(body,{max_actions:40,mode:'website_frontend_only',lane_mode:'source_only'});
  const outdated=new TaskClient('http://127.0.0.1:8123',async()=>({ok:true,status:200,
    json:async()=>({status:'ready',planner_contract_version:PLAN_CONTRACT_VERSION,
      authorized_passive_scope_api_version:AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
      task_lane_mode_api_version:TASK_LANE_MODE_API_VERSION,
      task_lane_schema_status:'migration_required'})}));
  await assert.rejects(()=>outdated.createSourceOnly(),error=>
    error.code==='task_lane_migration_required');
});

test('joined creation requires the binding API and exposes the verifier state',async()=>{
  let posted=false;
  const oldApi=new TaskClient('http://127.0.0.1:8123',async(url)=>({ok:true,status:200,
    json:async()=>url.endsWith('/health')?({status:'ready',planner_contract_version:PLAN_CONTRACT_VERSION,
      authorized_passive_scope_api_version:AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
      task_lane_mode_api_version:TASK_LANE_MODE_API_VERSION,task_lane_schema_status:'current'}):{}}));
  await assert.rejects(()=>oldApi.create('http://127.0.0.1:19793/',null,'joined'),error=>
    error.code==='joined_binding_contract_outdated');
  const current=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    if(url.endsWith('/health'))return {ok:true,status:200,json:async()=>({status:'ready',
      planner_contract_version:PLAN_CONTRACT_VERSION,
      authorized_passive_scope_api_version:AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
      task_lane_mode_api_version:TASK_LANE_MODE_API_VERSION,task_lane_schema_status:'current',
      joined_evidence_binding_api_version:JOINED_EVIDENCE_BINDING_API_VERSION,
      joined_attestation_verifier_status:'unconfigured'})};
    posted=true;return {ok:true,status:202,json:async()=>({id:taskId})};
  });
  await current.create('http://127.0.0.1:19793/',null,'joined');
  assert.equal(posted,true);
  assert.equal((await current.health()).joined_attestation_verifier_status,'unconfigured');
});

test('joined attestation submission stays task-bound and uses the explicit API route',async()=>{
  let request;
  const attestation={task_id:taskId,schema:'bba-build-deployment-attestation-v1'};
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    if(url.endsWith('/health'))return {ok:true,status:200,json:async()=>({status:'ready',
      joined_evidence_binding_api_version:JOINED_EVIDENCE_BINDING_API_VERSION})};
    request={url,options};return {ok:true,status:202,json:async()=>({task:{id:taskId}})};
  });
  await client.recordJoinedBuildDeploymentAttestation(taskId,attestation);
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/joined-build-deployment-attestation`);
  assert.equal(request.options.method,'POST');
  assert.deepEqual(JSON.parse(request.options.body),{attestation});
  await assert.rejects(()=>client.recordJoinedBuildDeploymentAttestation('aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',attestation),
    /与当前任务不匹配/);
});

test('joined route dispatch receipt submission checks the API contract and exact task binding',async()=>{
  let request;
  const attestation={task_id:taskId,schema:'bba-route-dispatch-attestation-v1'};
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    if(url.endsWith('/health'))return {ok:true,status:200,json:async()=>({status:'ready',
      joined_route_dispatch_api_version:JOINED_ROUTE_DISPATCH_API_VERSION,
      joined_route_trace_trust_status:'current'})};
    request={url,options};return {ok:true,status:200,json:async()=>({verification:{state:'verified'}})};
  });
  await client.recordJoinedRouteDispatchAttestation(taskId,attestation);
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/joined-route-dispatch-attestation`);
  assert.equal(request.options.method,'POST');
  assert.deepEqual(JSON.parse(request.options.body),{attestation});
  await assert.rejects(()=>client.recordJoinedRouteDispatchAttestation(
    'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',attestation),/与当前任务不匹配/);
});

test('missing budget endpoint reports an outdated API without implying the task is missing',async()=>{
  const client=new TaskClient('http://127.0.0.1:8123',async()=>({ok:false,status:404,
    json:async()=>({detail:'Not Found'})}));
  await assert.rejects(()=>client.scopeBudget(taskId,'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'),error=>
    error.code==='task_api_scope_contract_outdated'&&error.status===404);
});

test('authorized passive request budget uses the durable task API receipts',async()=>{
  const requests=[];
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    requests.push({url,options});
    return {ok:true,status:200,json:async()=>({scope_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
      request_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',scope_requests_used:1,
      scope_requests_remaining:9,duplicate:false})};
  });
  const scopeId='aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
  const requestId='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  const status=await client.scopeBudget(taskId,scopeId);
  assert.equal(requests[0].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/scope/budget?scope_id=${scopeId}`);
  assert.equal(requests[0].options.method,'GET');
  const receipt=await client.consumeScopeRequest(taskId,scopeId,requestId);
  assert.equal(requests[1].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/scope/consume`);
  assert.equal(requests[1].options.method,'POST');
  assert.deepEqual(JSON.parse(requests[1].options.body),{scope_id:scopeId,request_id:requestId});
  assert.equal(receipt.scope_requests_remaining,9);
  assert.throws(()=>client.scopeBudget(taskId,'invalid'),/无效 scope ID/);
  assert.throws(()=>client.consumeScopeRequest(taskId,scopeId,'invalid'),/无效 scope request receipt/);
  assert.ok(status);
});

test('interrupted-task recovery is revision-bound and cannot request forced replay',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({status:'partial',automatic_redispatch:false})};
  });
  const result=await client.reconcileInterrupted(taskId,9);
  assert.deepEqual(result,{status:'partial',automatic_redispatch:false});
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/recover-interrupted`);
  assert.equal(request.options.method,'POST');
  assert.deepEqual(JSON.parse(request.options.body),{expected_revision:9});
  assert.throws(()=>client.reconcileInterrupted(taskId,0),/无效恢复版本/);
  assert.throws(()=>client.reconcileInterrupted(taskId,Number.MAX_SAFE_INTEGER+1),/无效恢复版本/);
});

test('task SSE parser handles chunked CRLF, multiline data, comments, ids and terminal event',async()=>{
  const chunks=[
    'retry: 1000\r\n: heartbeat\r\nid: 2\r\nevent: audit_event\r\ndata: {"task_id":\r',
    '\ndata: "'+taskId+'","sequence":2}\r\n\r\nevent: audit_terminal\ndata: {"status":"cancelled"}\n\n'
  ];
  const body=new ReadableStream({pull(controller){const chunk=chunks.shift();if(chunk===undefined)controller.close();else controller.enqueue(new TextEncoder().encode(chunk));}});
  let request,opened=0;const received=[];
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{request={url,options};return {ok:true,status:200,body};});
  await client.streamEvents(taskId,1,new AbortController().signal,frame=>received.push(frame),()=>opened++);
  assert.equal(opened,1);
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/events/stream?after=1`);
  assert.equal(request.options.headers.Accept,'text/event-stream');
  assert.deepEqual(received,[
    {id:'2',event:'audit_event',data:`{"task_id":\n"${taskId}","sequence":2}`},
    {id:'2',event:'audit_terminal',data:'{"status":"cancelled"}'}
  ]);
});

test('task SSE rejects bad cursors and exposes only HTTP status on refusal',async()=>{
  const client=new TaskClient('http://127.0.0.1:8123',async()=>({ok:false,status:503,body:null}));
  await assert.rejects(()=>client.streamEvents('../report',0,new AbortController().signal,()=>{}),/无效 task ID/);
  await assert.rejects(()=>client.streamEvents(taskId,-1,new AbortController().signal,()=>{}),/无效事件游标/);
  await assert.rejects(()=>client.streamEvents(taskId,1,new AbortController().signal,()=>{}),error=>error.status===503&&error.message==='任务事件流 HTTP 503');
});

test('task SSE bounds untrusted event frames',async()=>{
  const body=new ReadableStream({start(controller){controller.enqueue(new TextEncoder().encode('data: '+'x'.repeat(1048577)+'\n\n'));controller.close();}});
  const client=new TaskClient('http://127.0.0.1:8123',async()=>({ok:true,status:200,body}));
  await assert.rejects(()=>client.streamEvents(taskId,0,new AbortController().signal,()=>{}),/容量限制/);
});

test('DeepSeek chat binds to one task and forwards only bounded message history',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({task_bound:true})};
  });
  const signal=new AbortController().signal;
  const turn={turn_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',messages:[
    {role:'user',content:'看当前本地页面的结构'},
    {role:'assistant',content:'目前只有抽象 DOM 计数，缺少请求观测。'},
    {role:'user',content:'先指出最关键的缺失项'}
  ]};
  const result=await client.deepseekChat(taskId,turn,{signal});
  assert.deepEqual(result,{task_bound:true});
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/deepseek-chat`);
  assert.equal(request.options.method,'POST');
  assert.equal(request.options.redirect,'error');
  assert.equal(request.options.signal.aborted,false);
  assert.deepEqual(JSON.parse(request.options.body),turn);
});

test('DeepSeek plan and tool receipt stay on the selected task and allowlisted action route',async()=>{
  const requests=[];
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    requests.push({url,options});
    if(url.endsWith('/api/audit/tasks/health'))
      return {ok:true,status:200,json:async()=>({status:'ready',planner_contract_version:PLAN_CONTRACT_VERSION})};
    return {ok:true,status:200,json:async()=>({task_bound:true})};
  });
  const turn={turn_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',messages:[{role:'user',content:'只读分析当前已授权页面'}]};
  const result=await client.deepseekPlan(taskId,turn);
  assert.deepEqual(result,{task_bound:true});
  assert.equal(requests[0].url,'http://127.0.0.1:8123/api/audit/tasks/health');
  assert.equal(requests[1].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/deepseek-plan`);
  assert.deepEqual(JSON.parse(requests[1].options.body),turn);
  await client.recordAgentToolResult(taskId,{turn_id:turn.turn_id,status:'completed',tool_name:'analyze_current_page',capture_id:'cccccccc-cccc-4ccc-8ccc-cccccccccccc'});
  assert.equal(requests[2].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/deepseek-tool-result`);
  assert.deepEqual(JSON.parse(requests[2].options.body),{
    turn_id:turn.turn_id,status:'completed',tool_name:'analyze_current_page',capture_id:'cccccccc-cccc-4ccc-8ccc-cccccccccccc'});
  await client.recordAgentToolResult(taskId,{turn_id:turn.turn_id,status:'completed',tool_name:'inspect_http_history'});
  assert.deepEqual(JSON.parse(requests[3].options.body),{
    turn_id:turn.turn_id,status:'completed',tool_name:'inspect_http_history'});
  const navigationReceipt={turn_id:turn.turn_id,status:'completed',tool_name:'navigate_safe_link',
    source_capture_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',link_id:'link_4',
    capture_id:'dddddddd-dddd-4ddd-8ddd-dddddddddddd'};
  await client.recordAgentToolResult(taskId,navigationReceipt);
  assert.deepEqual(JSON.parse(requests[4].options.body),navigationReceipt);
  const sourceQueryReceipt={turn_id:turn.turn_id,status:'completed',tool_name:'query_source_candidates',
    selection_sha256:'f'.repeat(64),offset:32,limit:8};
  await client.recordAgentToolResult(taskId,sourceQueryReceipt);
  assert.deepEqual(JSON.parse(requests[5].options.body),sourceQueryReceipt);
  const preflightReceipt={turn_id:turn.turn_id,status:'completed',tool_name:'run_authorized_preflight',
    capture_id:'eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee'};
  await client.recordAgentToolResult(taskId,preflightReceipt);
  assert.deepEqual(JSON.parse(requests[6].options.body),preflightReceipt);
  const unknownPreflight={turn_id:turn.turn_id,status:'failed',tool_name:'run_authorized_preflight',
    failure_class:'preflight_outcome_unknown'};
  await client.recordAgentToolResult(taskId,unknownPreflight);
  assert.deepEqual(JSON.parse(requests[7].options.body),unknownPreflight);
  assert.throws(()=>client.recordAgentToolResult(taskId,{turn_id:turn.turn_id,status:'completed'}),/无效 Agent 工具回执/);
  assert.throws(()=>client.recordAgentToolResult(taskId,{turn_id:turn.turn_id,status:'completed',tool_name:'inspect_http_history',capture_id:'cccccccc-cccc-4ccc-8ccc-cccccccccccc'}),/无效 Agent 工具回执/);
  assert.throws(()=>client.recordAgentToolResult(taskId,{...navigationReceipt,link_id:'link_0'}),/无效 Agent 工具回执/);
  assert.throws(()=>client.recordAgentToolResult(taskId,{...navigationReceipt,source_capture_id:'bad'}),/无效 Agent 工具回执/);
});

test('task API errors expose only bounded machine-readable detail codes',async()=>{
  const client=new TaskClient('http://127.0.0.1:8123',async()=>({ok:false,status:502,
    json:async()=>({detail:'deepseek_plan_contract_rejected'})}));
  await assert.rejects(()=>client.deepseekPlan(taskId,{
    turn_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    messages:[{role:'user',content:'检查'}]
  }),error=>error.status===502&&error.code==='deepseek_plan_contract_rejected'&&
    error.message==='任务服务 HTTP 502：deepseek_plan_contract_rejected');
  const untrusted=new TaskClient('http://127.0.0.1:8123',async()=>({ok:false,status:502,
    json:async()=>({detail:'PROMPT_SECRET provider text'})}));
  await assert.rejects(()=>untrusted.deepseekPlan(taskId,{
    turn_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    messages:[{role:'user',content:'检查'}]
  }),error=>error.code===undefined&&!error.message.includes('PROMPT_SECRET'));
});

test('task API transport failures give actionable local-service guidance without leaking native errors',async()=>{
  const offline=new TaskClient('http://127.0.0.1:8123',async()=>{
    const error=new TypeError('fetch failed');error.cause=Object.assign(new Error('connect ECONNREFUSED 127.0.0.1:8123'),{code:'ECONNREFUSED'});throw error;
  });
  await assert.rejects(()=>offline.list(),error=>error.code==='task_api_offline'&&
    error.message==='任务 API http://127.0.0.1:8123 当前无法连接；请启动配置的本机任务服务。应用不会切换到临时数据库。'&&
    !error.message.includes('ECONNREFUSED')&&!error.message.includes('fetch failed'));
  const timeout=new TaskClient('http://127.0.0.1:8123',async()=>{
    const error=new Error('The operation was aborted due to timeout');error.name='TimeoutError';throw error;
  });
  await assert.rejects(()=>timeout.list(),error=>error.code==='task_api_timeout'&&
    error.message==='任务 API http://127.0.0.1:8123 响应超时；请检查本机任务服务与数据库状态后重试。');
  const controller=new AbortController();controller.abort(new Error('caller_cancelled'));
  const cancelled=new TaskClient('http://127.0.0.1:8123',async(_url,options)=>{throw options.signal.reason;});
  await assert.rejects(()=>cancelled.deepseekChat(taskId,{
    turn_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',messages:[{role:'user',content:'检查'}]
  },{signal:controller.signal}),error=>error.message==='caller_cancelled'&&error.code===undefined);
});

test('visible Chromium claim/result are task-bound and reject loose receipts',async()=>{
  const requests=[];
  const actionId='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  const commandId='cccccccc-cccc-4ccc-8ccc-cccccccccccc';
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    requests.push({url,options});return {ok:true,status:200,json:async()=>({accepted:true})};
  });
  await client.claimVisibleBrowserExecution(taskId,actionId,commandId);
  assert.equal(requests[0].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/browser-executions/${actionId}/claim`);
  assert.deepEqual(JSON.parse(requests[0].options.body),{command_id:commandId});
  const result={command_id:commandId,command_token:'d'.repeat(64),status:'completed',observation:{page_path:'/'}};
  await client.completeVisibleBrowserExecution(taskId,actionId,result);
  assert.equal(requests[1].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/browser-executions/${actionId}/result`);
  assert.deepEqual(JSON.parse(requests[1].options.body),result);
  assert.throws(()=>client.completeVisibleBrowserExecution(taskId,actionId,{...result,debug:true}),/无效可见浏览器观测回执/);
  assert.throws(()=>client.claimVisibleBrowserExecution(taskId,'bad',commandId),/无效可见浏览器执行命令/);
});

test('visible Chromium HTTP claim/result bind the task and validate bounded success or failure receipts',async()=>{
  const requests=[];
  const actionId='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  const commandId='cccccccc-cccc-4ccc-8ccc-cccccccccccc';
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    requests.push({url,options});return {ok:true,status:200,json:async()=>({accepted:true})};
  });
  await client.claimVisibleBrowserHttpExecution(taskId,actionId,commandId);
  assert.equal(requests[0].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/browser-http-executions/${actionId}/claim`);
  assert.deepEqual(JSON.parse(requests[0].options.body),{command_id:commandId});
  const result={command_id:commandId,command_token:'d'.repeat(64),status:'completed',response:{
    status_code:200,final_url:'http://127.0.0.1:19793/',redirected:false,headers:{'content-type':'text/plain'},
    body_b64:'b2s=',body_sha256:'e'.repeat(64),request_sha256:'f'.repeat(64)}};
  await client.completeVisibleBrowserHttpExecution(taskId,actionId,result);
  assert.equal(requests[1].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/browser-http-executions/${actionId}/result`);
  assert.deepEqual(JSON.parse(requests[1].options.body),result);
  const failed={command_id:commandId,command_token:'d'.repeat(64),status:'not_started',failure_class:'browser_unavailable'};
  await client.completeVisibleBrowserHttpExecution(taskId,actionId,failed);
  assert.deepEqual(JSON.parse(requests[2].options.body),failed);
  assert.throws(()=>client.completeVisibleBrowserHttpExecution(taskId,actionId,{...result,debug:true}),/无效可见浏览器 HTTP/);
  assert.throws(()=>client.completeVisibleBrowserHttpExecution(taskId,actionId,{...result,response:{...result.response,body_b64:'a'.repeat(87385)}}),/无效可见浏览器 HTTP/);
  assert.throws(()=>client.claimVisibleBrowserHttpExecution(taskId,'bad',commandId),/无效可见浏览器 HTTP 命令/);
});

test('browser interception batches use the selected durable task endpoint',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({classification:'client_interception_not_vulnerability_evidence'})};
  });
  const batch={batch_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',origin:'http://127.0.0.1:19793',records:[{
    record_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',revision:1,method:'GET',path:'/candidate',
    resource_type:'XHR',body_present:false,body_bytes:0,state:'paused'
  }]};
  const result=await client.recordBrowserInterceptions(taskId,batch);
  assert.equal(result.classification,'client_interception_not_vulnerability_evidence');
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/interceptions`);
  assert.equal(request.options.method,'POST');
  assert.deepEqual(JSON.parse(request.options.body),batch);
  assert.throws(()=>client.recordBrowserInterceptions(taskId,{...batch,records:[]}),/无效浏览器拦截批次/);
});

test('browser JavaScript dialog batches enforce the sanitized observation contract',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({classification:'client_script_effect_not_vulnerability_evidence'})};
  });
  const batch={batch_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',records:[{
    dialog_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',dialog_type:'alert',frame_relation:'main_frame',
    message_length_bucket:'short',disposition:'dismissed',page_capture_id:'cccccccc-cccc-4ccc-8ccc-cccccccccccc'
  }]};
  const result=await client.recordBrowserDialogs(taskId,batch);
  assert.equal(result.classification,'client_script_effect_not_vulnerability_evidence');
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/browser-dialogs`);
  assert.deepEqual(JSON.parse(request.options.body),batch);
  assert.throws(()=>client.recordBrowserDialogs(taskId,{...batch,records:[{...batch.records[0],message:'raw'}]}),
    /无效 JavaScript 弹窗观察批次/);
});

test('task-time JavaScript dialog resolutions are exact and task-bound',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({classification:'client_script_effect_not_vulnerability_evidence'})};
  });
  const dialogId='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  const resolution={disposition:'dismissed'};
  const result=await client.resolveBrowserDialog(taskId,dialogId,resolution);
  assert.equal(result.classification,'client_script_effect_not_vulnerability_evidence');
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/browser-dialogs/${dialogId}/resolution`);
  assert.equal(request.options.method,'POST');
  assert.deepEqual(JSON.parse(request.options.body),resolution);
  assert.throws(()=>client.resolveBrowserDialog(taskId,dialogId,{disposition:'accepted'}),
    /无效 JavaScript 弹窗处理回执/);
  assert.throws(()=>client.resolveBrowserDialog(taskId,dialogId,{disposition:'dismissed',message:'raw'}),
    /无效 JavaScript 弹窗处理回执/);
});

test('response-page binding batches are exact, task-scoped receipts',async()=>{
  let request;
  const client=new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    request={url,options};return {ok:true,status:200,json:async()=>({classification:'client_observation_not_vulnerability_evidence'})};
  });
  const batch={batch_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',bindings:[{
    observation_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    response_page_capture_id:'cccccccc-cccc-4ccc-8ccc-cccccccccccc',
  }]};
  const result=await client.recordBrowserResponsePageBindings(taskId,batch);
  assert.equal(result.classification,'client_observation_not_vulnerability_evidence');
  assert.equal(request.url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/response-page-bindings`);
  assert.deepEqual(JSON.parse(request.options.body),batch);
  assert.throws(()=>client.recordBrowserResponsePageBindings(taskId,{...batch,bindings:[]}),/无效浏览器响应页绑定批次/);
  assert.throws(()=>client.recordBrowserResponsePageBindings(taskId,{...batch,bindings:[{
    ...batch.bindings[0],extra:'not-allowed',
  }]}),/无效浏览器响应页绑定批次/);
});

test('response-page bindings carry only complete form-to-navigation associations',async()=>{
  let body;
  const client=new TaskClient('http://127.0.0.1:8123',async(_url,options)=>{
    body=JSON.parse(options.body);return {ok:true,status:200,json:async()=>({})};
  });
  const binding={observation_id:'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    response_page_capture_id:'cccccccc-cccc-4ccc-8ccc-cccccccccccc',
    form_submission_state:'matched_unique',
    form_submission_action_id:'dddddddd-dddd-4ddd-8ddd-dddddddddddd',
    request_page_capture_id:'eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee'};
  await client.recordBrowserResponsePageBindings(taskId,{batch_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',bindings:[binding]});
  assert.deepEqual(body.bindings,[binding]);
  for(const invalid of [
    {...binding,request_page_capture_id:undefined},
    {...binding,form_submission_state:'ambiguous'},
    {...binding,form_submission_action_id:'not-an-id'},
    {...binding,extra:'raw-value'},
  ])assert.throws(()=>client.recordBrowserResponsePageBindings(taskId,{
    batch_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',bindings:[invalid]}),/无效浏览器响应页绑定批次/);
});


test('task API health exposes only allowlisted deepseek provider identity',async()=>{
  const body={status:'ready',planner_contract_version:PLAN_CONTRACT_VERSION,
    authorized_passive_scope_api_version:AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
    task_lane_mode_api_version:TASK_LANE_MODE_API_VERSION,task_lane_schema_status:'current',
    joined_evidence_binding_api_version:JOINED_EVIDENCE_BINDING_API_VERSION,
    joined_route_dispatch_api_version:JOINED_ROUTE_DISPATCH_API_VERSION,
    joined_route_trace_trust_status:'unconfigured',joined_attestation_verifier_status:'unconfigured',
    deepseek_provider:'public_gateway',deepseek_provider_status:'configured'};
  const client=new TaskClient('http://127.0.0.1:8123',async()=>({ok:true,status:200,json:async()=>body}));
  const health=await client.health();
  assert.equal(health.deepseek_provider,'public_gateway');
  assert.equal(health.deepseek_provider_status,'configured');
  body.deepseek_provider='attacker_value';body.deepseek_provider_status='<script>';
  const sanitized=await client.health();
  assert.equal(sanitized.deepseek_provider,'loopback_8861');
  assert.equal(sanitized.deepseek_provider_status,'unknown');
});
