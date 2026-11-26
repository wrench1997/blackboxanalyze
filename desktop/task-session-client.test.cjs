'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {TaskClient}=require('./task-client.cjs');

const taskId='12345678-1234-1234-1234-123456789abc';

function clientCapturing(sink,body={}){
  return new TaskClient('http://127.0.0.1:8123',async(url,options)=>{
    sink.push({url,options});
    return {ok:true,status:200,json:async()=>body};
  });
}

test('session profile listing is a GET that sends no body',async()=>{
  const seen=[];
  const client=clientCapturing(seen,{profiles:[],path_disclosed:false});
  await client.sessionProfiles();
  assert.equal(seen.length,1);
  assert.equal(seen[0].url,'http://127.0.0.1:8123/api/audit/tasks/session/profiles');
  assert.equal(seen[0].options.method,'GET');
  assert.equal(seen[0].options.body,undefined);
});

test('session import posts to the task route and forwards only the request body',async()=>{
  const seen=[];
  const client=clientCapturing(seen,{audit:{imported_cookie_count:1}});
  const body={mode:'cookie_jar',consent:true,cookies:[{name:'a',value:'1',domain:'127.0.0.1'}]};
  await client.importTaskSession(taskId,body);
  assert.equal(seen.length,1);
  assert.equal(seen[0].url,`http://127.0.0.1:8123/api/audit/tasks/${taskId}/session/import`);
  assert.equal(seen[0].options.method,'POST');
  assert.deepEqual(JSON.parse(seen[0].options.body),body);
});

test('session import refuses a caller-supplied origin before any request',async()=>{
  const seen=[];
  const client=clientCapturing(seen);
  for(const key of ['origin','target_origin']){
    await assert.rejects(
      ()=>client.importTaskSession(taskId,{mode:'in_app_login',[key]:'http://127.0.0.1:18761'}),
      /不接受调用方指定 origin/);
  }
  assert.equal(seen.length,0,'no request may leave the app');
});

test('session import requires explicit consent for the reading modes',async()=>{
  const seen=[];
  const client=clientCapturing(seen);
  for(const mode of ['cookie_jar','browser_profile']){
    await assert.rejects(
      ()=>client.importTaskSession(taskId,{mode}),
      /需要显式确认/);
    await assert.rejects(
      ()=>client.importTaskSession(taskId,{mode,consent:'yes'}),
      /需要显式确认/);
  }
  assert.equal(seen.length,0);
});

test('session import accepts in_app_login without consent',async()=>{
  const seen=[];
  const client=clientCapturing(seen,{audit:{}});
  await client.importTaskSession(taskId,{mode:'in_app_login'});
  assert.equal(seen.length,1);
});

test('session import rejects an unknown mode and a non-object body',async()=>{
  const seen=[];
  const client=clientCapturing(seen);
  await assert.rejects(()=>client.importTaskSession(taskId,{mode:'exfiltrate'}),/无效会话导入模式/);
  await assert.rejects(()=>client.importTaskSession(taskId,null),/无效会话导入请求/);
  await assert.rejects(()=>client.importTaskSession(taskId,[1,2]),/无效会话导入请求/);
  assert.equal(seen.length,0);
});

test('session import rejects a malformed task id',async()=>{
  const seen=[];
  const client=clientCapturing(seen);
  await assert.rejects(()=>client.importTaskSession('not-a-task',{mode:'in_app_login'}),/无效 task ID/);
  assert.equal(seen.length,0);
});
