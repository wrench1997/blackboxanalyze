'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {
  MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, executeTaskBoundBrowserHttpCommand,
  expectedRequestIdentity, validateTaskBoundBrowserHttpCommand,
} = require('./task-browser-http.cjs');

const taskId = '11111111-1111-4111-8111-111111111111';
const actionId = '22222222-2222-4222-8222-222222222222';
const commandId = '33333333-3333-4333-8333-333333333333';
const origin = 'http://127.0.0.1:18761';
const preflightSha256 = 'a'.repeat(64);

function command({method = 'POST', url = origin + '/api/item?mode=test',
  headers = {'content-type':'application/json','x-sift-probe':'sift-lab','x-lab-role':'candidate'},
  body = Buffer.from('{"probe":"bounded"}')} = {}) {
  const requestIdentity = expectedRequestIdentity({taskId, targetOrigin:origin, method, url, headers, body});
  return {
    schema:'bba-task-browser-http-v1', command_id:commandId, command_token:'c'.repeat(64),
    task_id:taskId, action_id:actionId, target_origin:origin, preflight_sha256:preflightSha256,
    method, url, headers, body_b64:body.toString('base64'), request_identity:requestIdentity,
  };
}

function page({pageUrl=origin+'/candidate', session={}}={}) {
  return {session, getURL:()=>pageUrl, isDestroyed:()=>false};
}

function successResponse(body=Buffer.from('{"ok":true}')) {
  return new Response(body, {status:200, headers:{
    'content-type':'application/json', 'set-cookie':'must-not-escape',
    'cache-control':'no-store', 'x-secret':'must-not-escape',
  }});
}

test('request command binds local task, origin, body and path without exposing path values in identity',()=>{
  const value=command({url:origin+'/users/12345/profile',method:'GET',
    headers:{accept:'application/json'},body:Buffer.alloc(0)});
  const parsed=validateTaskBoundBrowserHttpCommand(value,{taskId,targetOrigin:origin,preflightSha256});
  assert.equal(parsed.targetOrigin,origin);
  assert.equal(parsed.body.length,0);
  assert.equal(value.request_identity.path_segment_count,3);
  assert.equal(value.request_identity.path_sha256.length,64);
  assert.equal(JSON.stringify(value.request_identity).includes('12345'),false);
});

test('planned HTTP commands carry exactly one signed-plan receipt hash',()=>{
  const planned={...command(),plan_receipt_sha256:'f'.repeat(64)};
  const parsed=validateTaskBoundBrowserHttpCommand(planned,{taskId,targetOrigin:origin,preflightSha256});
  assert.equal(parsed.planReceiptSha256,'f'.repeat(64));
  assert.throws(()=>validateTaskBoundBrowserHttpCommand({...planned,plan_receipt_sha256:'short'},
    {taskId,targetOrigin:origin,preflightSha256}));
  assert.throws(()=>validateTaskBoundBrowserHttpCommand({...planned,unbound:true},
    {taskId,targetOrigin:origin,preflightSha256}));
  assert.equal(validateTaskBoundBrowserHttpCommand(command(),
    {taskId,targetOrigin:origin,preflightSha256}).planReceiptSha256,null);
});

test('rejects wrong task, preflight, external target, secret query, traversal and altered body before fetch',()=>{
  const valid=command();
  for(const changed of [
    {...valid,task_id:'44444444-4444-4444-8444-444444444444'},
    {...valid,preflight_sha256:'b'.repeat(64)},
    command({url:'https://example.test/api'}),
    command({url:origin+'/api?access_token=secret'}),
    command({url:origin+'/a/../admin'}),
    {...valid,body_b64:Buffer.from('different').toString('base64')},
  ]) assert.throws(()=>validateTaskBoundBrowserHttpCommand(changed,
    {taskId,targetOrigin:origin,preflightSha256}));
});

test('rejects unsafe methods, raw credentials, invalid content type and oversized request bodies',()=>{
  const valid=command();
  assert.throws(()=>validateTaskBoundBrowserHttpCommand({...valid,method:'DELETE'},
    {taskId,targetOrigin:origin,preflightSha256}));
  assert.throws(()=>validateTaskBoundBrowserHttpCommand(command({headers:{
    'content-type':'application/json','authorization':'Bearer secret'},body:Buffer.from('{}')}),
    {taskId,targetOrigin:origin,preflightSha256}));
  assert.throws(()=>validateTaskBoundBrowserHttpCommand(command({headers:{'content-type':'text/plain'},body:Buffer.from('x')}),
    {taskId,targetOrigin:origin,preflightSha256}));
  assert.throws(()=>validateTaskBoundBrowserHttpCommand(command({headers:{'content-type':'application/json'},
    body:Buffer.alloc(MAX_REQUEST_BYTES+1)}),{taskId,targetOrigin:origin,preflightSha256}));
});

test('uses the exact visible task Session, includes its cookies, and strips role metadata from wire headers',async()=>{
  const value=command(), calls=[], session={fetch:async(url,options)=>{
    calls.push({url,options});return successResponse();
  }};
  const result=await executeTaskBoundBrowserHttpCommand({command:value,taskId,targetOrigin:origin,
    preflightSha256,contents:page({session}),session,isVisible:()=>true,isActive:()=>true});
  assert.equal(calls.length,1);
  assert.equal(calls[0].url,value.url);
  assert.equal(calls[0].options.method,'POST');
  assert.equal(calls[0].options.credentials,'include');
  assert.equal(calls[0].options.redirect,'manual');
  assert.equal(calls[0].options.cache,'no-store');
  assert.equal(calls[0].options.headers['x-sift-probe'],'sift-lab');
  assert.equal(calls[0].options.headers['x-lab-role'],undefined);
  assert.equal(calls[0].options.body.toString(),'{"probe":"bounded"}');
  assert.equal(result.status_code,200);
  assert.equal(result.body.toString(),'{"ok":true}');
  assert.equal(result.headers['content-type'],'application/json');
  assert.equal(result.headers['set-cookie'],undefined);
  assert.equal(result.headers['x-secret'],undefined);
  assert.equal(result.request_sha256,value.request_identity.request_sha256);
});

test('stops before network on mismatched browser session, origin, visibility or task state',async()=>{
  let calls=0;
  const session={fetch:async()=>{calls++;return successResponse();}};
  const value=command({method:'GET',url:origin+'/api',headers:{accept:'*/*'},body:Buffer.alloc(0)});
  const cases=[
    {contents:page({session:{}}),session,isVisible:()=>true,isActive:()=>true,code:'browser_session_mismatch'},
    {contents:page({session,pageUrl:'http://127.0.0.1:18762/page'}),session,isVisible:()=>true,isActive:()=>true,code:'target_mismatch'},
    {contents:page({session}),session,isVisible:()=>false,isActive:()=>true,code:'browser_unavailable'},
    {contents:page({session}),session,isVisible:()=>true,isActive:()=>false,code:'task_state_changed'},
  ];
  for(const item of cases) await assert.rejects(executeTaskBoundBrowserHttpCommand({
    command:value,taskId,targetOrigin:origin,preflightSha256,contents:item.contents,session,
    isVisible:item.isVisible,isActive:item.isActive,
  }),error=>error.code===item.code);
  assert.equal(calls,0);
});

test('does not follow redirects or retry fetch failures; response size is bounded',async()=>{
  let calls=0;
  const value=command({method:'GET',url:origin+'/api',headers:{accept:'*/*'},body:Buffer.alloc(0)});
  const redirectSession={fetch:async()=>{calls++;return new Response('redirect',{status:302,headers:{location:'/next'}});}};
  await assert.rejects(executeTaskBoundBrowserHttpCommand({command:value,taskId,targetOrigin:origin,
    preflightSha256,contents:page({session:redirectSession}),session:redirectSession,
    isVisible:()=>true,isActive:()=>true}),error=>error.code==='browser_redirect_rejected');
  assert.equal(calls,1);

  const largeSession={fetch:async()=>new Response(Buffer.alloc(MAX_RESPONSE_BYTES+1),{status:200})};
  await assert.rejects(executeTaskBoundBrowserHttpCommand({command:value,taskId,targetOrigin:origin,
    preflightSha256,contents:page({session:largeSession}),session:largeSession,
    isVisible:()=>true,isActive:()=>true}),error=>error.code==='response_limit_exceeded');

  calls=0;
  const failedSession={fetch:async()=>{calls++;throw new Error('network failure after send');}};
  await assert.rejects(executeTaskBoundBrowserHttpCommand({command:value,taskId,targetOrigin:origin,
    preflightSha256,contents:page({session:failedSession}),session:failedSession,
    isVisible:()=>true,isActive:()=>true}),error=>error.code==='browser_execution_unknown');
  assert.equal(calls,1);
});
