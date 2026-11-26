'use strict';

// Hidden, loopback-only Electron contract probe. It verifies that Session.fetch
// uses the same persistent partition as a task BrowserWindow and does not follow
// redirects in manual mode. No user profile, external host, or task database is used.

const { app, BrowserWindow, session } = require('electron');
const crypto = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const {
  executeTaskBoundBrowserHttpCommand,
  expectedRequestIdentity,
} = require('../../task-browser-http.cjs');

const resultPath = process.argv[2];
const profilePath = process.argv[3];
let server;
let window;
let browserViewContents;
let landedCount = 0;

function listen(serverInstance) {
  return new Promise((resolve, reject) => {
    serverInstance.once('error', reject);
    serverInstance.listen(0, '127.0.0.1', resolve);
  });
}

function close(serverInstance) {
  return new Promise(resolve => {
    if (!serverInstance?.listening) return resolve();
    serverInstance.close(() => resolve());
  });
}

async function readRequest(request, maxBytes = 16384) {
  const chunks=[];
  let total=0;
  for await (const chunk of request) {
    total+=chunk.length;
    if (total>maxBytes) throw new Error('request_too_large');
    chunks.push(chunk);
  }
  return Buffer.concat(chunks,total).toString('utf8');
}

function waitForWebView(contents, expectedURL, timeoutMs = 10000) {
  return new Promise((resolve, reject) => {
    let timer;
    const finish = (error) => {
      clearTimeout(timer);
      contents.removeListener('did-finish-load', onFinish);
      contents.removeListener('did-fail-load', onFailure);
      if (error) reject(error); else resolve();
    };
    const onFinish = () => {
      if (contents.getURL() === expectedURL) finish();
    };
    const onFailure = (_event, code) => {
      if (code !== -3) finish(new Error('webview_target_load_failed'));
    };
    if (contents.getURL() === expectedURL && !contents.isLoadingMainFrame()) return resolve();
    contents.on('did-finish-load', onFinish);
    contents.on('did-fail-load', onFailure);
    timer = setTimeout(() => finish(new Error('webview_target_load_timeout')), timeoutMs);
  });
}

async function main() {
  if (!resultPath || !profilePath || !crypto.randomUUID) throw new Error('e2e_arguments_invalid');
  if (process.env.BBA_E2E_DISABLE_GPU === '1') app.disableHardwareAcceleration();
  app.setPath('userData', profilePath);
  await app.whenReady();

  server=http.createServer(async (request,response)=>{
    try {
      if (request.url==='/page' && request.method==='GET') {
        response.writeHead(200,{'content-type':'text/html; charset=utf-8',
          'set-cookie':'bba_session_probe=isolated-task-cookie; Path=/; HttpOnly; SameSite=Lax'});
        response.end('<!doctype html><html><body>isolated session contract page</body></html>');
        return;
      }
      if (request.url==='/echo' && (request.method==='GET'||request.method==='POST')) {
        const body=request.method==='POST'?await readRequest(request):'';
        response.writeHead(200,{'content-type':'application/json'});
        response.end(JSON.stringify({cookie:request.headers.cookie||null,method:request.method,body}));
        return;
      }
      if (request.url==='/redirect' && request.method==='GET') {
        response.writeHead(302,{location:'/landed'});
        response.end('redirect');
        return;
      }
      if (request.url==='/landed' && request.method==='GET') {
        landedCount++;
        response.writeHead(200,{'content-type':'text/plain'});
        response.end('landed');
        return;
      }
      response.writeHead(404);response.end();
    } catch {
      if (!response.headersSent) response.writeHead(413);
      response.end();
    }
  });
  await listen(server);

  const targetOrigin=`http://127.0.0.1:${server.address().port}`;
  const partition=`persist:bba-task-${crypto.randomUUID()}`;
  const taskSession=session.fromPartition(partition);
  const targetURL=targetOrigin+'/page';
  window=new BrowserWindow({show:false,width:640,height:480,
    webPreferences:{webviewTag:true,contextIsolation:true,nodeIntegration:false,sandbox:true}});
  const attached=new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(new Error('webview_attach_timeout')),10000);
    window.webContents.once('did-attach-webview',(_event,contents)=>{
      clearTimeout(timer);resolve(contents);
    });
  });
  // Use the same file-backed shell pattern as the desktop app. A data: shell
  // can stall the hidden renderer on Windows before its <webview> attaches.
  await window.loadFile(path.join(__dirname,'shell.html'));
  const shellReady=await window.webContents.executeJavaScript(`(() => ({
    ready_state:document.readyState,body_present:Boolean(document.body),
    webview_count:document.querySelectorAll('webview').length
  }))()`,true);
  if(shellReady.ready_state!=='complete'||shellReady.body_present!==true||shellReady.webview_count!==0)
    throw new Error('task_browser_session_shell_invalid');
  const config=JSON.stringify({partition,targetURL});
  await window.webContents.executeJavaScript(`(() => {
    const config=${config};
    const element=document.createElement('webview');
    element.id='target';element.setAttribute('partition',config.partition);
    element.setAttribute('src',config.targetURL);document.body.appendChild(element);
  })()`,true);
  browserViewContents=await attached;
  await waitForWebView(browserViewContents,targetURL);
  const sameSession=browserViewContents.session===taskSession;
  if (!sameSession) throw new Error('task_browser_session_mismatch');

  const taskId='11111111-1111-4111-8111-111111111111';
  const preflightSha256='a'.repeat(64);
  const makeCommand=(method,path,headers,body)=>{
    const url=targetOrigin+path;
    const identity=expectedRequestIdentity({taskId,targetOrigin,method,url,headers,body});
    return {schema:'bba-task-browser-http-v1',command_id:crypto.randomUUID(),
      command_token:'c'.repeat(64),task_id:taskId,action_id:crypto.randomUUID(),
      target_origin:targetOrigin,preflight_sha256:preflightSha256,method,url,headers,
      body_b64:body.toString('base64'),request_identity:identity};
  };
  const execute=command=>executeTaskBoundBrowserHttpCommand({command,taskId,targetOrigin,
    preflightSha256,contents:browserViewContents,session:taskSession,
    isVisible:()=>true,isActive:()=>true});

  const getResult=await execute(makeCommand('GET','/echo',{'accept':'application/json'},Buffer.alloc(0)));
  const getBody=JSON.parse(getResult.body.toString('utf8'));
  const expectedCookie='bba_session_probe=isolated-task-cookie';
  const getCookieBound=getBody.cookie===expectedCookie;

  const postResult=await execute(makeCommand('POST','/echo',{'content-type':'application/json'},
    Buffer.from('{"probe":"bounded"}')));
  const postBody=JSON.parse(postResult.body.toString('utf8'));
  const postCookieBound=postBody.cookie===expectedCookie;
  const postBodyBound=postBody.body==='{"probe":"bounded"}';

  let redirectBlocked=false;
  try {
    await execute(makeCommand('GET','/redirect',{'accept':'*/*'},Buffer.alloc(0)));
  } catch (error) {
    redirectBlocked=error?.code==='browser_execution_unknown';
  }
  if (!sameSession||!getCookieBound||!postCookieBound||!postBodyBound||!redirectBlocked||landedCount!==0)
    throw new Error('task_browser_http_session_contract_failed');

  fs.writeFileSync(resultPath,JSON.stringify({
    status:'passed',executor:'desktop/task-browser-http.cjs',
    execution_surface:'electron_webview_mainframe',
    partition_session_matches_webview:true,
    get_cookie_bound:true,post_cookie_bound:true,post_body_bound:true,
    manual_redirect_blocked:true,redirect_follow_count:landedCount,
    target_scope:'127.0.0.1_ephemeral_only',profile_scope:'temporary_userData',
  },null,2));
  window.destroy();window=null;browserViewContents=null;
  await close(server);server=null;
  await app.quit();
}

main().catch(async error=>{
  try { fs.writeFileSync(resultPath,JSON.stringify({status:'failed',failure_class:String(error?.message||'e2e_failed')})); }
  catch {}
  try { browserViewContents?.destroy(); } catch {}
  try { window?.destroy(); } catch {}
  try { await close(server); } catch {}
  app.exit(1);
});
