import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const source=readFileSync('extension/audit_tasks_client.js','utf8');
const {localBase,frame,TaskClient}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
for(const value of ['https://127.0.0.1/','http://example.com/','http://127.0.0.1/x','http://u:p@127.0.0.1/','http://127.0.0.1/?x=1'])assert.throws(()=>localBase(value));
assert.equal(localBase('http://127.0.0.1:8000/'),'http://127.0.0.1:8000');
assert.deepEqual(frame(': heartbeat\nid: 1\nevent: audit_event\ndata: {"x":\ndata: 1}'),{id:'1',event:'audit_event',data:'{"x":\n1}'});
const id='12345678-1234-1234-1234-123456789abc';let saved;const seen=[];
const client=new TaskClient({load:async()=>undefined,save:async s=>{saved=s;}},r=>seen.push(r));
client.state.taskId=id;
const packet=n=>({event:'audit_event',id:String(n),data:JSON.stringify({task_id:id,sequence:n,type:'abstract_plan',payload:{text:'<img onerror=bad>'}})});
await client.consume(packet(1));assert.equal(saved.cursor,1);assert.equal(seen.length,1);
await client.consume(packet(1));assert.equal(seen.length,1);
await assert.rejects(()=>client.consume(packet(3)),/序列缺口/);
client.storage.save=async()=>{throw Error('quota');};await assert.rejects(()=>client.consume(packet(2)),/quota/);assert.equal(client.state.cursor,1);
client.storage.save=async s=>{saved=s;};await client.consume(packet(2));assert.equal(seen.length,2);
assert.equal(await client.consume({event:'audit_terminal',data:'{"status":"cancelled"}'}),true);
await assert.rejects(()=>client.consume({event:'audit_event',id:'3',data:'{"task_id":"foreign","sequence":3}'}),/绑定错误/);
client.storage.load=async()=>({base:'http://127.0.0.1:8000',taskId:id,cursor:2});await client.restore();assert.equal(client.state.cursor,2);
console.log('TASK_CLIENT_UNIT_OK loopback_validation frame_parser ordered_cursor dedup gap rejection storage_failure foreign_task restore terminal');
const previous={...client.state};await assert.rejects(()=>client.create('http://127.0.0.1:8000','https://outside.invalid/'));assert.deepEqual(client.state,previous);
const nativeFetch=globalThis.fetch;
try{
 globalThis.fetch=function(){assert.equal(this,undefined);return Promise.resolve({ok:true,json:async()=>({ok:true})});};
 const boundClient=new TaskClient({load:async()=>null,save:async()=>{}},()=>{});
 assert.deepEqual(await boundClient.request('/test'),{ok:true});
}finally{globalThis.fetch=nativeFetch;}
console.log('TASK_CLIENT_REGRESSION_OK default_fetch_receiver invalid_create_preserves_task');
