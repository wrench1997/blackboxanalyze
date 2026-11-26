'use strict';
/**
 * Minimal *visible* browser executor client for the local preflight API.
 *
 * The Python side blocks on an in-process future until something claims the command the API handed
 * out and posts the result back.  Until now only the full desktop app provided that client, so the
 * prototype / active-SQL profiles could never finish under an automated run.
 *
 * Two command families are served, because the two brokers use different endpoints and payloads:
 *
 *   bba-visible-browser-command-v1  -> POST .../browser-executions/{action_id}/claim|result
 *                                      executed by `visible-browser-executor.cjs`
 *   bba-task-browser-http-v1        -> POST .../browser-http-executions/{action_id}/claim|result
 *                                      executed by `task-browser-http.cjs`
 *
 * Every observation comes from the reviewed executors the shipped app uses; this script only carries
 * them to the server.
 */
const { app, BrowserWindow, BrowserView } = require('electron');
const { loadVisibleTargetPage } = require('./visible-page-navigation.cjs');
const { executeVisibleBrowserCommand } = require('./visible-browser-executor.cjs');
const { executeTaskBoundBrowserHttpCommand } = require('./task-browser-http.cjs');
const { freshEvaluatorPartition } = require('./task-browser-session.cjs');

const LOG = 'preflight-visible-executor: ';
const NEWLINE = String.fromCharCode(10);
const HTTP_SCHEMA = 'bba-task-browser-http-v1';

function fail(message) {
  process.stderr.write(LOG + message + NEWLINE);
  app.exit(1);
}

async function postJSON(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const text = await response.text();
  if (!response.ok) throw new Error('http_' + response.status + ':' + text.slice(0, 300));
  return text ? JSON.parse(text) : null;
}

async function getJSON(url) {
  const response = await fetch(url);
  const text = await response.text();
  if (!response.ok) throw new Error('http_' + response.status + ':' + text.slice(0, 300));
  return text ? JSON.parse(text) : null;
}

async function main() {
  const raw = process.argv[2];
  if (!raw) return fail('missing argument');
  const { api, taskId, actionId, commandId, targetOrigin, generation: suppliedGeneration } =
    JSON.parse(raw);
  for (const [name, value] of Object.entries({ api, taskId, actionId, commandId, targetOrigin })) {
    if (typeof value !== 'string' || value.length === 0) return fail('missing ' + name);
  }

  const family = process.argv[3] === 'http' ? 'browser-http-executions' : 'browser-executions';
  const claimed = await postJSON(
    api + '/api/audit/tasks/' + taskId + '/' + family + '/' + actionId + '/claim',
    { command_id: commandId });
  const command = claimed && claimed.command;
  if (!command || command.command_id !== commandId) return fail('claim_returned_no_command');
  const httpCommand = command.schema === HTTP_SCHEMA;
  process.stderr.write(LOG + 'claimed schema=' + String(command.schema) + NEWLINE);

  const partition = freshEvaluatorPartition(taskId, command.browser_context_ref || actionId);
  // The prototype matched-suite oracle requires a *distinct* browser_view_generation per role
  // (`len(set(generations)) == len(generations)`), so the driver tells this client which slot it is.
  const generation = Number.isInteger(suppliedGeneration) && suppliedGeneration >= 1
    ? suppliedGeneration : 1;
  const window = new BrowserWindow({
    show: true,
    width: 1024,
    height: 768,
    webPreferences: { backgroundThrottling: false },
  });
  window.setAlwaysOnTop(true);
  const view = new BrowserView();
  window.setBrowserView(view);
  view.setBounds({ x: 0, y: 0, width: 1024, height: 768 });
  const contents = view.webContents;
  const isActive = () => true;
  const isVisible = () => !window.isDestroyed() && window.isVisible();

  let payload;
  try {
    await loadVisibleTargetPage({
      contents, url: targetOrigin + '/', targetOrigin, isActive, timeoutMs: 15000,
    });

    if (httpCommand) {
      const task = await getJSON(api + '/api/audit/tasks/' + taskId);
      const preflightSha256 = task && task.config && task.config.preflight_sha256;
      if (typeof preflightSha256 !== 'string') throw new Error('preflight_sha256_unavailable');
      const response = await executeTaskBoundBrowserHttpCommand({
        command, taskId, targetOrigin, preflightSha256, contents,
        session: contents.session, isVisible, isActive,
      });
      payload = {
        command_id: command.command_id,
        command_token: command.command_token,
        status: 'completed',
        response: {
          status_code: response.status_code,
          final_url: response.final_url,
          redirected: response.redirected,
          headers: response.headers,
          body_b64: Buffer.from(response.body).toString('base64'),
          body_sha256: response.body_sha256,
          request_sha256: response.request_sha256,
        },
      };
    } else {
      try {
        const dialogDebugger = contents.debugger;
        if (!dialogDebugger.isAttached()) dialogDebugger.attach('1.3');
        await dialogDebugger.sendCommand('Page.enable');
        dialogDebugger.on('message', (_event, method, params) => {
          if (method !== 'Page.javascriptDialogOpening') return;
          process.stderr.write(LOG + 'dialog ' + JSON.stringify({
            type: params && params.type,
            matches_nonce: Boolean(params && params.message === command.nonce),
          }) + NEWLINE);
          dialogDebugger.sendCommand('Page.handleJavaScriptDialog', { accept: false })
            .catch((error) => process.stderr.write(
              LOG + 'dismiss_failed ' + String(error && error.message) + NEWLINE));
        });
      } catch (error) {
        process.stderr.write(LOG + 'dialog_owner_failed ' +
          String(error && error.message) + NEWLINE);
      }
      const browserContext = {
        taskId,
        browserContextRef: command.browser_context_ref,
        partition,
        generation,
        fresh: true,
      };
      const result = await executeVisibleBrowserCommand({
        command, taskId, actionId, targetOrigin, contents, generation, browserContext,
        isVisible, isActive, blockedRequestCount: () => 0,
      });
      payload = {
        command_id: result.command_id || command.command_id,
        command_token: result.command_token || command.command_token,
        status: result.status,
        observation: result.observation === undefined ? null : result.observation,
        failure_class: result.failure_class === undefined ? null : result.failure_class,
      };
      if (payload.status !== 'completed') {
        payload.observation = null;
        payload.failure_class = payload.failure_class || 'browser_execution_unknown';
      } else {
        payload.failure_class = null;
      }
    }
  } catch (error) {
    process.stderr.write(LOG + 'execution_threw ' + String(error && error.message) + NEWLINE);
    if (httpCommand) return fail('http_execution_failed');
    payload = {
      command_id: command.command_id,
      command_token: command.command_token,
      status: 'not_started',
      observation: null,
      failure_class: 'browser_unavailable',
    };
  }

  process.stdout.write(JSON.stringify({ result: payload }) + NEWLINE);
  process.stderr.write(LOG + 'result ' + JSON.stringify({
    status: payload.status,
    has_response: Boolean(payload.response),
  }) + NEWLINE);

  try {
    await postJSON(
      api + '/api/audit/tasks/' + taskId + '/' + family + '/' + actionId + '/result', payload);
  } catch (error) {
    process.stderr.write(LOG + 'result_post_failed ' + String(error && error.message) + NEWLINE);
    app.exit(2);
  }
  window.destroy();
  app.exit(payload.status === 'completed' ? 0 : 3);
}

app.whenReady().then(() => {
  main().catch((error) => fail(String(error && error.stack ? error.stack : error)));
});
