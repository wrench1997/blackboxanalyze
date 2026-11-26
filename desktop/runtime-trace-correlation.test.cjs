'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const {
  CORRELATION_SCHEMA,CORRELATION_HEADER,canonicalJson,isDisposableLoopbackOrigin,
  createBrowserTraceCorrelation,loadDisposableBrowserCorrelationPrivateKey,
}=require('./runtime-trace-correlation.cjs');

const taskId='a1234567-1234-4234-8234-123456789abc';
const observationId='b1234567-1234-4234-8234-123456789abc';
const origin='http://127.0.0.1:18762';

test('browser trace correlation signs a canonical request binding',()=>{
  const {privateKey,publicKey}=crypto.generateKeyPairSync('ed25519');
  const token=createBrowserTraceCorrelation({privateKey,taskId,observationId,origin,
    method:'GET',path:'/records/37',issuedAt:1793250000,signerKeyId:'desktop-test'});
  const [encodedBody,encodedSignature]=token.split('.');
  const bodyBytes=Buffer.from(encodedBody,'base64url');
  const signature=Buffer.from(encodedSignature,'base64url');
  const body=JSON.parse(bodyBytes.toString('utf8'));
  assert.equal(body.schema,CORRELATION_SCHEMA);
  assert.deepEqual(Object.keys(body).sort(),
    ['schema','task_id','observation_id','origin','method','path','issued_at','signer_key_id'].sort());
  assert.equal(bodyBytes.toString('utf8'),canonicalJson(body));
  assert.equal(crypto.verify(null,bodyBytes,publicKey,signature),true);
  assert.equal(CORRELATION_HEADER,'X-BBA-Runtime-Trace-Correlation');
});

test('browser trace correlation refuses non-loopback, query, and path escapes',()=>{
  const {privateKey}=crypto.generateKeyPairSync('ed25519');
  assert.equal(isDisposableLoopbackOrigin(origin),true);
  assert.equal(isDisposableLoopbackOrigin('https://127.0.0.1:18762'),false);
  assert.equal(isDisposableLoopbackOrigin('http://localhost:18762'),false);
  assert.throws(()=>createBrowserTraceCorrelation({privateKey,taskId,observationId,
    origin:'http://192.0.2.12:18762',method:'GET',path:'/records/37',issuedAt:1,signerKeyId:'desktop-test'}),
    /correlation_loopback_origin_required/);
  assert.throws(()=>createBrowserTraceCorrelation({privateKey,taskId,observationId,origin,
    method:'GET',path:'/records/37?x=1',issuedAt:1,signerKeyId:'desktop-test'}),
    /correlation_path_invalid/);
});

test('test private key is loaded only under the explicit disposable correlation gate',()=>{
  const {privateKey}=crypto.generateKeyPairSync('ed25519');
  const pem=privateKey.export({type:'pkcs8',format:'pem'});
  const encoded=Buffer.from(pem).toString('base64');
  assert.equal(loadDisposableBrowserCorrelationPrivateKey({
    BBA_DESKTOP_E2E:'1',BBA_ENABLE_DISPOSABLE_RUNTIME_TRACE_CORRELATION:'0',
    BBA_DISPOSABLE_BROWSER_CORRELATION_PRIVATE_KEY_B64:encoded,
  }),null);
  const env={BBA_DESKTOP_E2E:'1',BBA_ENABLE_DISPOSABLE_RUNTIME_TRACE_CORRELATION:'1',
    BBA_DISPOSABLE_BROWSER_CORRELATION_PRIVATE_KEY_B64:encoded};
  const loaded=loadDisposableBrowserCorrelationPrivateKey(env);
  assert.equal(loaded.asymmetricKeyType,'ed25519');
  assert.equal(Object.hasOwn(env,'BBA_DISPOSABLE_BROWSER_CORRELATION_PRIVATE_KEY_B64'),false);
});
