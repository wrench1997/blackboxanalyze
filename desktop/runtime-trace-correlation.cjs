'use strict';

const crypto=require('node:crypto');

const CORRELATION_SCHEMA='bba-browser-runtime-correlation-v1';
const CORRELATION_HEADER='X-BBA-Runtime-Trace-Correlation';
const TASK_UUID=/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const OBSERVATION_UUID=/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function canonicalJson(value){
  const keys=Object.keys(value).sort();
  return JSON.stringify(Object.fromEntries(keys.map(key=>[key,value[key]])));
}

function isDisposableLoopbackOrigin(value){
  if(typeof value!=='string'||value.length>512)return false;
  try{
    const url=new URL(value);
    return url.protocol==='http:'&&url.hostname==='127.0.0.1'&&
      !url.username&&!url.password&&!url.search&&!url.hash&&
      (url.pathname===''||url.pathname==='/')&&url.origin===value.replace(/\/$/,'');
  }catch{return false;}
}

function createBrowserTraceCorrelation({privateKey,taskId,observationId,origin,method,path,issuedAt,signerKeyId}){
  if(!privateKey||privateKey.type!=='private'||privateKey.asymmetricKeyType!=='ed25519')
    throw new TypeError('ed25519_private_key_required');
  if(!TASK_UUID.test(taskId||'')||!OBSERVATION_UUID.test(observationId||''))
    throw new TypeError('correlation_uuid_invalid');
  if(!isDisposableLoopbackOrigin(origin))throw new TypeError('correlation_loopback_origin_required');
  if(typeof method!=='string'||!/^[A-Z]{1,12}$/.test(method))throw new TypeError('correlation_method_invalid');
  if(typeof path!=='string'||path.length<1||path.length>1024||!path.startsWith('/')||
     /[?#\\\x00-\x1f\x7f]/.test(path))throw new TypeError('correlation_path_invalid');
  if(!Number.isSafeInteger(issuedAt)||issuedAt<0)throw new TypeError('correlation_time_invalid');
  if(typeof signerKeyId!=='string'||! /^[A-Za-z0-9._-]{1,64}$/.test(signerKeyId))
    throw new TypeError('correlation_signer_key_id_invalid');
  const body={schema:CORRELATION_SCHEMA,task_id:taskId,observation_id:observationId,
    origin,method,path,issued_at:issuedAt,signer_key_id:signerKeyId};
  const bytes=Buffer.from(canonicalJson(body),'utf8');
  const signature=crypto.sign(null,bytes,privateKey);
  return `${bytes.toString('base64url')}.${signature.toString('base64url')}`;
}

function loadDisposableBrowserCorrelationPrivateKey(env=process.env){
  if(env.BBA_DESKTOP_E2E!=='1'||env.BBA_ENABLE_DISPOSABLE_RUNTIME_TRACE_CORRELATION!=='1')return null;
  const encoded=env.BBA_DISPOSABLE_BROWSER_CORRELATION_PRIVATE_KEY_B64;
  delete env.BBA_DISPOSABLE_BROWSER_CORRELATION_PRIVATE_KEY_B64;
  if(typeof encoded!=='string'||encoded.length<32||encoded.length>8192)return null;
  try{
    const bytes=Buffer.from(encoded,'base64');
    if(!bytes.length||bytes.toString('base64')!==encoded)return null;
    const key=crypto.createPrivateKey(bytes);
    return key.type==='private'&&key.asymmetricKeyType==='ed25519'?key:null;
  }catch{return null;}
}

module.exports={CORRELATION_SCHEMA,CORRELATION_HEADER,canonicalJson,
  isDisposableLoopbackOrigin,createBrowserTraceCorrelation,
  loadDisposableBrowserCorrelationPrivateKey};
