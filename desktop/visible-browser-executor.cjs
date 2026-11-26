'use strict';

const { targetURL } = require('./policy.cjs');
const { freshEvaluatorPartition } = require('./task-browser-session.cjs');
const { createHash } = require('node:crypto');

const COMMAND_REQUIRED_KEYS = [
  'adapter_ref', 'allowed_requests', 'command_id', 'command_token', 'expected_source_sha256',
  'fixture_profile',
  'form_mode', 'nonce', 'role_ref', 'schema', 'submitted', 'target_origin', 'task_id', 'action_id',
  'browser_context_ref',
].sort().join(',');
const COMMAND_PLAN_KEYS = [...COMMAND_REQUIRED_KEYS.split(','), 'plan_receipt_sha256'].sort().join(',');
// Optional probe path: a caller may ask what the probe types into `#value` when the fixture exposes a
// path-shaped parameter.  It is deliberately NOT part of the required shape, so the worker keeps
// emitting byte-identical commands and nothing changes unless a caller opts in.
const COMMAND_PATH_KEYS = [...COMMAND_REQUIRED_KEYS.split(','), 'probe_path'].sort().join(',');
const COMMAND_PATH_PLAN_KEYS = [...COMMAND_REQUIRED_KEYS.split(','), 'plan_receipt_sha256', 'probe_path']
  .sort().join(',');
const DOM_REQUESTS = [
  { method: 'GET', path: '/' },
  { method: 'GET', path: '/app.js' },
  { method: 'GET', path: '/missing' },
];
const PATHS = DOM_REQUESTS.map(item => item.path);
const POST_DOM_PROFILE = 'dom_post_matched_suite_v1';
const PROTOTYPE_PROFILE = 'prototype_matched_suite_v1';
// A range that serves a real vulnerable library as an ordinary web-visible script.  It reuses the
// prototype roles and effect reader (the page reports its own effect) but fetches one extra
// script, so it carries its own request list instead of sharing DOM_REQUESTS.
const CVE_RANGE_PROFILE = 'cve_range_lodash_v1';
const POST_DOM_REQUESTS = [...DOM_REQUESTS, { method: 'POST', path: '/echo' }];
const CVE_RANGE_REQUESTS = [...DOM_REQUESTS, { method: 'GET', path: '/lodash.js' }];
const ROLE = Object.freeze({
  dom_submit_candidate: { submitted: true, mode: 'unsafe' },
  dom_submit_reference: { submitted: true, mode: 'unsafe' },
  dom_submit_hard_negative: { submitted: true, mode: 'safe' },
  prototype_submit_candidate: { submitted: true, mode: 'unsafe', pageMode: 'candidate', prototype: true },
  prototype_submit_reference: { submitted: true, mode: 'unsafe', pageMode: 'reference', prototype: true },
  prototype_submit_hard_negative: { submitted: true, mode: 'safe', pageMode: 'safe', prototype: true },
  observe_only: { submitted: false, mode: 'not_observed' },
});
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const HASH = /^[0-9a-f]{64}$/i;

function validateVisibleBrowserCommand(command, { taskId, actionId, targetOrigin }) {
  const prototypeProfile = [PROTOTYPE_PROFILE, CVE_RANGE_PROFILE]
    .includes(command?.fixture_profile);
  const expectedRequests = command?.fixture_profile === POST_DOM_PROFILE
    ? POST_DOM_REQUESTS : command?.fixture_profile === CVE_RANGE_PROFILE
      ? CVE_RANGE_REQUESTS
      : ['dom_matched_suite_v1', PROTOTYPE_PROFILE].includes(command?.fixture_profile)
        ? DOM_REQUESTS : null;
  const expectedAdapter = prototypeProfile ? 'local-prototype-canary-v1' : 'local-dom-canary-v1';
  const role = ROLE[command?.role_ref];
  if (!command || typeof command !== 'object' || Array.isArray(command) ||
      ![COMMAND_REQUIRED_KEYS, COMMAND_PLAN_KEYS, COMMAND_PATH_KEYS, COMMAND_PATH_PLAN_KEYS]
        .includes(Object.keys(command).sort().join(',')) ||
      command.schema !== 'bba-visible-browser-command-v1' ||
      !UUID.test(command.command_id || '') || command.task_id !== taskId ||
      command.action_id !== actionId || !UUID.test(actionId || '') ||
      command.target_origin !== targetOrigin || command.adapter_ref !== expectedAdapter ||
      !expectedRequests ||
      !HASH.test(command.expected_source_sha256 || '') ||
      !UUID.test(command.browser_context_ref || '') ||
      typeof command.command_token !== 'string' || !HASH.test(command.command_token) ||
      (command.plan_receipt_sha256 !== undefined && !HASH.test(command.plan_receipt_sha256)) ||
      !/^bba-[0-9a-f]{24}$/.test(command.nonce || '') ||
      JSON.stringify(command.allowed_requests) !== JSON.stringify(expectedRequests) ||
      (command.probe_path !== undefined &&
        (typeof command.probe_path !== 'string' || command.probe_path.length < 1 ||
          command.probe_path.length > 128 || !/^[A-Za-z0-9_.$]+$/.test(command.probe_path))))
    throw new Error('unsupported_command');
  const prototypeRole = command?.role_ref?.startsWith('prototype_submit_') === true;
  if (!role || (prototypeRole !== prototypeProfile &&
        !(prototypeProfile && command?.role_ref === 'observe_only')) ||
      command.submitted !== role.submitted || command.form_mode !== role.mode)
    throw new Error('unsupported_command');
  let normalized;
  try { normalized = targetURL(targetOrigin.endsWith('/') ? targetOrigin : `${targetOrigin}/`).origin; }
  catch { throw new Error('target_mismatch'); }
  if (normalized !== targetOrigin) throw new Error('target_mismatch');
  return role;
}

function failure(status, failureClass) {
  return { status, failure_class: failureClass };
}

async function waitFor(promise, ms) {
  let timer;
  try {
    return await Promise.race([
      promise,
      new Promise(resolve => { timer = setTimeout(() => resolve(null), ms); }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

async function executeVisibleBrowserCommand({
  command, taskId, actionId, targetOrigin, contents, generation,
  browserContext, isVisible, isActive, blockedRequestCount = () => 0,
}) {
  let started = false;
  let debuggerApi = null;
  let onDebuggerMessage = null;
  let resolveExpectedDialog;
  let resolvePostExchange;
  const expectedDialogObserved = new Promise(resolve => { resolveExpectedDialog = resolve; });
  const postExchangeReady = new Promise(resolve => { resolvePostExchange = resolve; });
  const dialogCounts = { total: 0, expected: 0 };
  const postProfile = command?.fixture_profile === POST_DOM_PROFILE;
  const prototypeProfile = [PROTOTYPE_PROFILE, CVE_RANGE_PROFILE]
    .includes(command?.fixture_profile);
  let postExchangeResolved = false;
  let postExchangeCapture = null;
  const emptyPostExchange = () => ({ state: 'not_observed', method: null, route: null,
    status_code: null, redirected: null, content_type: null, request_bytes: null,
    response_bytes: null, request_sha256: null, response_sha256: null,
    raw_request_persisted: false, raw_response_persisted: false });
  const finishPostExchange = value => {
    if (postExchangeResolved) return;
    postExchangeResolved = true;
    resolvePostExchange(value);
  };
  const result = (status, snapshot = null) => ({
    command_id: command.command_id,
    command_token: command.command_token,
    status,
    ...(status === 'completed' ? { observation: {
      execution_surface: 'electron_visible_browserview',
      browser_context_ref: command.browser_context_ref,
      page_origin: snapshot.page_origin,
      page_path: snapshot.page_path,
      page_ready: snapshot.page_ready,
      browser_view_generation: generation,
      browser_view_visible: true,
      source_response_status: snapshot.source_response_status,
      source_response_redirected: snapshot.source_response_redirected,
      browser_source_sha256: snapshot.browser_source_sha256,
      baseline: { result_empty: snapshot.result_empty, dialogs: 0 },
      form_present: snapshot.form_present,
      input_present: snapshot.input_present,
      mode_selector_present: snapshot.mode_selector_present,
      form_mode: command.form_mode,
      submitted: command.submitted,
      dialog_count: dialogCounts.total,
      expected_dialog_matches: dialogCounts.expected,
      result_text_is_canary: snapshot.result_text_is_canary,
      blocked_requests: blockedRequestCount(),
      fresh_browser_context: true,
      probe_nonce_sha256: require('node:crypto').createHash('sha256').update(command.nonce, 'utf8').digest('hex'),
      ...(prototypeProfile ? {
        prototype_baseline: snapshot.prototype_baseline,
        prototype_effect: snapshot.prototype_effect,
      } : {}),
      ...(postProfile ? { http_exchange: snapshot.http_exchange || emptyPostExchange() } : {}),
      ...(command.plan_receipt_sha256 ? { plan_receipt_sha256: command.plan_receipt_sha256 } : {}),
    } } : {}),
  });

  try {
    const role = validateVisibleBrowserCommand(command, { taskId, actionId, targetOrigin });
    let expectedPartition;
    try { expectedPartition = freshEvaluatorPartition(taskId, command.browser_context_ref); }
    catch { return { ...result('not_started'), failure_class: 'browser_unavailable' }; }
    if (!browserContext || browserContext.taskId !== taskId ||
        browserContext.browserContextRef !== command.browser_context_ref ||
        browserContext.partition !== expectedPartition ||
        browserContext.generation !== generation || browserContext.fresh !== true)
      return { ...result('not_started'), failure_class: 'browser_unavailable' };
    if (!contents || contents.isDestroyed?.() || typeof contents.executeJavaScript !== 'function')
      return { ...result('not_started'), failure_class: 'browser_unavailable' };
    if (!isActive()) return { ...result('not_started'), failure_class: 'task_state_changed' };
    if (!isVisible()) return { ...result('not_started'), failure_class: 'browser_unavailable' };
    let current;
    try { current = new URL(contents.getURL()); }
    catch { return { ...result('not_started'), failure_class: 'page_precondition_failed' }; }
    if (current.origin !== targetOrigin) return { ...result('not_started'), failure_class: 'target_mismatch' };
    if (current.pathname !== '/' || current.search || current.hash)
      return { ...result('not_started'), failure_class: 'page_precondition_failed' };

    debuggerApi = contents.debugger;
    if (!debuggerApi || typeof debuggerApi.isAttached !== 'function' ||
        typeof debuggerApi.sendCommand !== 'function')
      return { ...result('not_started'), failure_class: 'browser_unavailable' };
    try {
      if (!debuggerApi.isAttached()) debuggerApi.attach('1.3');
      await debuggerApi.sendCommand('Page.enable');
      if (postProfile) await debuggerApi.sendCommand('Network.enable', { maxPostDataSize: 16384 });
    } catch {
      return { ...result('not_started'), failure_class: 'browser_unavailable' };
    }

    onDebuggerMessage = (_event, method, params) => {
      if (method === 'Page.javascriptDialogOpening') {
        dialogCounts.total = Math.min(9, dialogCounts.total + 1);
        const expected = params?.type === 'alert' && params?.message === command.nonce;
        if (expected) {
          dialogCounts.expected = Math.min(2, dialogCounts.expected + 1);
          // BrowserSourceCapture is the sole CDP dismissal owner. Correlate the
          // probe at opening; the submitted page promise below proves execution
          // resumed after that dialog, avoiding a re-entrant open/closed event race.
          resolveExpectedDialog(true);
        } else {
          resolveExpectedDialog(false);
        }
        return;
      }
      if (!postProfile) return;
      if (method === 'Network.requestWillBeSent') {
        const request = params?.request || {};
        let url;
        try { url = new URL(request.url); } catch { return; }
        if (request.method !== 'POST' && url.pathname !== '/echo') return;
        if (postExchangeCapture || params.redirectResponse || url.origin !== targetOrigin ||
            url.pathname !== '/echo' || url.search || url.hash || request.method !== 'POST' ||
            typeof request.postData !== 'string' || !request.headers ||
            Object.entries(request.headers).find(([key]) => key.toLowerCase() === 'content-type')?.[1]
              ?.split(';', 1)[0].trim().toLowerCase() !== 'application/json') {
          finishPostExchange(null);
          return;
        }
        const requestBody = Buffer.from(request.postData, 'utf8');
        if (!requestBody.length || requestBody.length > 16384) {
          finishPostExchange(null);
          return;
        }
        postExchangeCapture = {
          requestId: params.requestId,
          requestBytes: requestBody.length,
          requestSha256: createHash('sha256').update(requestBody).digest('hex'),
          redirected: false,
          response: null,
        };
        return;
      }
      if (!postExchangeCapture || params?.requestId !== postExchangeCapture.requestId) return;
      if (method === 'Network.responseReceived') {
        const response = params?.response || {};
        let url;
        try { url = new URL(response.url); } catch { finishPostExchange(null); return; }
        const contentType = Object.entries(response.headers || {})
          .find(([key]) => key.toLowerCase() === 'content-type')?.[1];
        postExchangeCapture.response = {
          statusCode: response.status,
          redirected: false,
          urlValid: url.origin === targetOrigin && url.pathname === '/echo' && !url.search && !url.hash,
          contentType: typeof contentType === 'string'
            ? contentType.split(';', 1)[0].trim().toLowerCase() : null,
        };
        return;
      }
      if (method === 'Network.loadingFailed') {
        finishPostExchange(null);
        return;
      }
      if (method === 'Network.loadingFinished') {
        const captured = postExchangeCapture;
        if (!captured || !captured.response) { finishPostExchange(null); return; }
        void debuggerApi.sendCommand('Network.getResponseBody', { requestId: captured.requestId }).then(
          bodyResult => {
            if (!bodyResult || typeof bodyResult.body !== 'string' ||
                captured.response.urlValid !== true || captured.response.statusCode !== 200 ||
                captured.response.redirected !== false || captured.response.contentType !== 'application/json') {
              finishPostExchange(null);
              return;
            }
            const responseBody = Buffer.from(bodyResult.body,
              bodyResult.base64Encoded === true ? 'base64' : 'utf8');
            if (!responseBody.length || responseBody.length > 32768) {
              finishPostExchange(null);
              return;
            }
            finishPostExchange({ state: 'observed', method: 'POST', route: '/echo',
              status_code: 200, redirected: false, content_type: 'application/json',
              request_bytes: captured.requestBytes, response_bytes: responseBody.length,
              request_sha256: captured.requestSha256,
              response_sha256: createHash('sha256').update(responseBody).digest('hex'),
              raw_request_persisted: false, raw_response_persisted: false });
          }, () => finishPostExchange(null));
      }
    };
    debuggerApi.on('message', onDebuggerMessage);

    const setup = JSON.stringify({ origin: targetOrigin, prototype: prototypeProfile });
    const preflightSource = `(async()=>{
      const c=${setup};
      const response=await fetch('/app.js',{method:'GET',cache:'no-store',credentials:'same-origin',redirect:'follow'});
      const bytes=await response.arrayBuffer();
      const digest=await crypto.subtle.digest('SHA-256',bytes);
      const browser_source_sha256=Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,'0')).join('');
      const result=document.querySelector('#result');
      const form=document.querySelector('form#probe');
      const input=document.querySelector('#value');
      const mode=document.querySelector('#sink-mode');
      const prototype_baseline=c.prototype&&typeof window.__bbaReadPrototypeEffect==='function'
        ?window.__bbaReadPrototypeEffect():null;
      return {page_origin:location.origin,page_path:location.pathname+(location.search||'')+(location.hash||''),
        page_ready:document.readyState==='complete',source_response_status:response.status,
        source_response_redirected:response.redirected,browser_source_sha256,
        result_empty:!!result&&result.childNodes.length===0&&result.textContent==='',
        form_present:!!form,input_present:!!input,mode_selector_present:!!mode,
        script_path:[...document.scripts].some(s=>s.getAttribute('src')==='/app.js'),
        prototype_baseline,
        form_mode:mode?mode.value:'not_observed'};
    })()`;
    const baseline = await contents.executeJavaScript(preflightSource, true);
    if (!isActive()) return { ...result('not_started'), failure_class: 'task_state_changed' };
    if (!baseline || baseline.page_origin !== targetOrigin || baseline.page_path !== '/' ||
        baseline.page_ready !== true || baseline.source_response_status !== 200 ||
        baseline.source_response_redirected !== false ||
        baseline.browser_source_sha256 !== command.expected_source_sha256 ||
        baseline.script_path !== true)
      return { ...result('not_started'), failure_class: 'source_hash_mismatch' };
    if (baseline.result_empty !== true || baseline.form_present !== true || baseline.input_present !== true ||
        baseline.mode_selector_present !== true || dialogCounts.total !== 0)
      return { ...result('not_started'), failure_class: 'page_precondition_failed' };
    const effectValid = value => value && (value.state === 'observed' ||
        // Additive: a range whose defect pollutes Object.prototype reports its own state;
        // lanes that mutate only a target object keep emitting 'observed' exactly as before.
        value.state === 'global_prototype_observed') &&
      ['object_prototype_changed', 'canary_inherited', 'canary_own_property',
        'global_prototype_unchanged'].every(key => typeof value[key] === 'boolean') &&
      Object.keys(value).length === 5;
    if (prototypeProfile && (!effectValid(baseline.prototype_baseline) ||
        baseline.prototype_baseline.object_prototype_changed !== false ||
        baseline.prototype_baseline.canary_inherited !== false ||
        baseline.prototype_baseline.canary_own_property !== false ||
        baseline.prototype_baseline.global_prototype_unchanged !== true))
      return { ...result('not_started'), failure_class: 'page_precondition_failed' };

    if (!role.submitted) {
      return result('completed', { ...baseline, result_text_is_canary: false,
        ...(prototypeProfile ? { prototype_effect: { state: 'not_observed',
          object_prototype_changed: null, canary_inherited: null,
          canary_own_property: null, global_prototype_unchanged: null } } : {}) });
    }
    if (!isActive() || !isVisible())
      return { ...result('not_started'), failure_class: 'task_state_changed' };

    // When no probe path is supplied the emitted source is byte-identical to before, because the
    // shipped tests pin that string and older callers must not see any change.
    const prototypeInput = command.probe_path === undefined
      ? 'JSON.stringify({__bba_canary_v1:c.nonce})'
      : 'JSON.stringify({__bba_canary_v1:c.nonce,__bba_path:c.probe_path})';
    const payload = JSON.stringify({ mode: role.mode, pageMode: role.pageMode || role.mode,
      nonce: command.nonce, prototype: prototypeProfile,
      ...(command.probe_path === undefined ? {} : { probe_path: command.probe_path }) });
    const submitSource = `(async()=>{
      const c=${payload};
      const form=document.querySelector('form#probe');
      const input=document.querySelector('#value');
      const mode=document.querySelector('#sink-mode');
      if(!form||!input||!mode)return {submitted:false};
      mode.value=c.pageMode;
      input.value=c.prototype?${prototypeInput}:
        '<img src="/missing" onerror="alert(\\''+c.nonce+'\\')">';
      form.requestSubmit();
      if(${postProfile ? 'true' : 'false'}){
        const deadline=Date.now()+12000;
        await new Promise((resolve,reject)=>{const poll=()=>{
          const state=document.querySelector('#result')?.dataset?.requestState;
          if(state==='complete'){resolve();return;}
          if(Date.now()>=deadline){reject(new Error('post_dom_timeout'));return;}
          setTimeout(poll,20);
        };poll();});
      }else await new Promise(resolve=>requestAnimationFrame(()=>setTimeout(resolve,0)));
      const result=document.querySelector('#result');
      return {submitted:true,result_text_is_canary:!!result&&result.textContent===input.value,
        ...(c.prototype?{prototype_effect:typeof window.__bbaReadPrototypeEffect==='function'
          ?window.__bbaReadPrototypeEffect():null}:{})};
    })()`;
    started = true;
    const submitPromise = contents.executeJavaScript(submitSource, true);
    const expectedDialog = command.form_mode === 'unsafe' && !prototypeProfile
      ? await waitFor(expectedDialogObserved, 5000) : null;
    let afterSubmit = await waitFor(submitPromise, 2000);
    if (!afterSubmit) {
      // Measured: with a modal alert in play the pending evaluation is never delivered, even though
      // the dialog was dismissed and the page's submit path ran.  Re-read the same facts with a
      // fresh evaluation; the dialog is closed by now, so this one settles.
      const observeSource = `(() => {
        const result = document.querySelector('#result');
        const input = document.querySelector('#value');
        return { submitted: true,
          result_text_is_canary: !!result && !!input && result.textContent === input.value,
          ...(document.documentElement.dataset.bbaPrototype === '1' ? {} : {}) };
      })()`;
      const reread = await waitFor(contents.executeJavaScript(observeSource, true), 4000);
      if (!reread) return failure('outcome_unknown', 'browser_execution_unknown');
      afterSubmit = prototypeProfile
        ? {
          ...reread,
          prototype_effect: await waitFor(contents.executeJavaScript(
            "typeof window.__bbaReadPrototypeEffect==='function' ? window.__bbaReadPrototypeEffect() : null",
            true), 4000),
        }
        : reread;
    }
    if (!isActive()) return failure('outcome_unknown', 'browser_execution_unknown');
    const noDialogExpected = !command.submitted || prototypeProfile || command.form_mode === 'safe';
    const dialogContractSatisfied = noDialogExpected
      ? dialogCounts.total === 0
      : dialogCounts.total === 1 && dialogCounts.expected === 1 && expectedDialog === true;
    if (!afterSubmit || afterSubmit.submitted !== true ||
        !dialogContractSatisfied)
      return failure('outcome_unknown', 'browser_execution_unknown');
    if (prototypeProfile && !effectValid(afterSubmit.prototype_effect))
      return failure('outcome_unknown', 'browser_execution_unknown');
    let httpExchange;
    if (postProfile) {
      httpExchange = await waitFor(postExchangeReady, 10000);
      if (!httpExchange) return failure('outcome_unknown', 'browser_execution_unknown');
    }
    return result('completed', { ...baseline, result_text_is_canary: afterSubmit.result_text_is_canary === true,
      ...(prototypeProfile ? { prototype_effect: afterSubmit.prototype_effect } : {}),
      ...(postProfile ? { http_exchange: httpExchange } : {}) });
  } catch (error) {
    const failureClass = ['unsupported_command', 'target_mismatch'].includes(error?.message)
      ? error.message : (isActive() ? 'page_precondition_failed' : 'task_state_changed');
    return failure(started ? 'outcome_unknown' : 'not_started',
      started ? 'browser_execution_unknown' : failureClass);
  } finally {
    if (debuggerApi && onDebuggerMessage) debuggerApi.removeListener('message', onDebuggerMessage);
  }
}

module.exports = { executeVisibleBrowserCommand, validateVisibleBrowserCommand, ROLE, PATHS };
