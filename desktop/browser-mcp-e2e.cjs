'use strict';

// Screenshot-free end-to-end acceptance for the app-owned MCP Chromium.
// It starts one loopback fixture and the real lazy-start MCP host, then drives
// the JSON-RPC stdio interface. It never captures screen pixels.

const assert = require('node:assert/strict');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const fs = require('node:fs/promises');
const { spawn } = require('node:child_process');
const { stopProcessTree } = require('./browser-mcp-host.cjs');
const { callBrowserMcpBridge } = require('./browser-mcp-bridge.cjs');

const root = __dirname;
const port = 19791;
const fixtureOrigin = `http://127.0.0.1:${port}`;
const packagedExecutable = process.env.BBA_BROWSER_MCP_PACKAGED_EXECUTABLE
  ? path.resolve(process.env.BBA_BROWSER_MCP_PACKAGED_EXECUTABLE) : null;
// Visible by default (2026-11-03 r92).  Measured cause of the intermittent
// `field_select_all_not_applied`: in hidden mode the synthesised Ctrl+A keystrokes are dropped
// whenever this app is not the OS foreground window, because Chromium delivers Input.* events
// only to a focused renderer (visible runs: 12/12 passed with document.hasFocus()===true;
// hidden runs failed exactly when it was false).  A hidden window cannot acquire foreground,
// so this test must own the foreground to be honest.  Opt out with BBA_MCP_E2E_HIDDEN=1,
// where the fill path is expected to be unreliable.
const visibleMcpE2e = process.env.BBA_MCP_E2E_HIDDEN !== '1';
const tempRoot = path.join(os.tmpdir(), `bba-browser-mcp-e2e-${process.pid}`);
const bridgeConfigPath = path.join(tempRoot, 'bridge', 'browser-mcp-bridge.json');
const evidence = { passed: false, mode: packagedExecutable
  ? 'browser_mcp_packaged_loopback_electron_dom' : 'browser_mcp_loopback_electron_dom', screenshots: 0,
  public_navigation: false, provider_calls: 0, model_forwards: 0, accuracy_evaluated: false,
  browser_visible_e2e: visibleMcpE2e,
  ...(packagedExecutable ? { packaged_executable_path: packagedExecutable } : {}) };

function html(body) {
  return `<!doctype html><html><head><title>Local MCP fixture</title></head><body>
    <h1>Local browser fixture</h1>
    <form method="post" action="/submit">
      <label for="query">Search query</label>
      <input id="query" name="query" type="text" placeholder="Type here" value="stale-value">
      <button type="submit">Submit local fixture</button>
    </form>
    <form method="post" action="/submit">
      <button type="submit" formaction="http://127.0.0.1:9/blocked" formmethod="post">Unsafe form override</button>
    </form>
    <button id="reveal" type="button">Show click result</button>
    <p id="input-state">input:idle</p><p id="click-state">click:idle</p>
    ${body}
    <script>
      // Instrumentation for a real intermittent failure: does a Ctrl+A reach the page at all?
      // Kept off the visible text so no assertion can depend on it.
      window.__bbaKeyCount = 0;
      window.__bbaKeyDetail = [];
      addEventListener('keydown', event => {
        window.__bbaKeyCount += 1;
        if (window.__bbaKeyDetail.length < 8)
          window.__bbaKeyDetail.push({ key: event.key, ctrl: event.ctrlKey, trusted: event.isTrusted });
      });
      document.querySelector('#query').addEventListener('input', event => {
        document.querySelector('#input-state').textContent = event.isTrusted ? 'input:trusted' : 'input:untrusted';
      });
      document.querySelector('#reveal').addEventListener('click', event => {
        document.querySelector('#click-state').textContent = event.isTrusted ? 'click:trusted' : 'click:untrusted';
      });
    </script>
  </body></html>`;
}

function createFixture() {
  let receivedBody = '';
  const server = http.createServer((request, response) => {
    if (request.method === 'POST' && request.url === '/submit') {
      const chunks = [];
      request.on('data', chunk => chunks.push(chunk));
      request.on('end', () => {
        receivedBody = Buffer.concat(chunks).toString('utf8');
        response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        response.end('<!doctype html><title>Submitted</title><h1>Submitted</h1><p>POST received</p>');
      });
      return;
    }
    response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    response.end(html(''));
  });
  return { server, getReceivedBody: () => receivedBody };
}

class McpStdioClient {
  constructor(child) {
    this.child = child;
    this.nextId = 1;
    this.pending = new Map();
    this.buffer = '';
    this.unexpectedOutput = [];
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', chunk => {
      this.buffer += chunk;
      let index;
      while ((index = this.buffer.indexOf('\n')) >= 0) {
        const line = this.buffer.slice(0, index).trim();
        this.buffer = this.buffer.slice(index + 1);
        if (!line) continue;
        let response;
        try { response = JSON.parse(line); }
        catch { this.unexpectedOutput.push(line.slice(0, 160)); continue; }
        const waiter = this.pending.get(response.id);
        if (waiter) { this.pending.delete(response.id); waiter.resolve(response); }
      }
    });
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', chunk => this.unexpectedOutput.push(`stderr:${chunk.trim().slice(0, 120)}`));
    child.on('exit', code => {
      for (const waiter of this.pending.values()) waiter.reject(new Error(
        `MCP process exited: ${code}; output=${this.unexpectedOutput.join(' | ')}`));
      this.pending.clear();
    });
  }

  // The first browser tool call starts Electron lazily; the host allows 45 s
  // for that startup, so the test client must not time out at 20 s first.
  request(method, params = {}, timeoutMs = 60000) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`MCP request timed out: ${method}`));
      }, timeoutMs);
      this.pending.set(id, { resolve: value => { clearTimeout(timer); resolve(value); },
        reject: error => { clearTimeout(timer); reject(error); } });
      this.child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
    });
  }

  async call(name, args = {}) {
    evidence.last_tool = name;
    const response = await this.request('tools/call', { name, arguments: args });
    assert.equal(response.result?.isError, false,
      `${name} blocked: ${response.result?.content?.[0]?.text || response.error?.message}`);
    return JSON.parse(response.result.content[0].text);
  }
}

async function waitFor(predicate, timeoutMs = 5000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await predicate()) return true;
    await new Promise(resolve => setTimeout(resolve, 60));
  }
  return false;
}

function waitForChildExit(child, timeoutMs = 20000) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      child.off('exit', onExit);
      reject(new Error(`owned browser MCP host did not exit (pid=${child.pid ?? 'unknown'})`));
    }, timeoutMs);
    const onExit = () => { clearTimeout(timer); resolve(); };
    child.once('exit', onExit);
  });
}

async function removeOwnedTempRoot() {
  for (let attempt = 0; attempt < 12; attempt++) {
    try { await fs.rm(tempRoot, { recursive: true, force: true }); return; }
    catch (error) {
      if (!['EBUSY', 'EPERM', 'ENOTEMPTY'].includes(error?.code) || attempt === 11) throw error;
      await new Promise(resolve => setTimeout(resolve, 250));
    }
  }
}

async function main() {
  const fixture = createFixture();
  await fs.mkdir(tempRoot, { recursive: true });
  let stdioChild;
  let packagedApp;
  let packagedInstanceId = null;
  let primaryError = null;
  try {
    await new Promise((resolve, reject) => {
      fixture.server.once('error', reject);
      fixture.server.listen(port, '127.0.0.1', resolve);
    });
    const isolatedEnv = {
      ...process.env,
      BBA_DESKTOP_E2E: '1',
      BBA_DESKTOP_TEST_USER_DATA_DIR: path.join(tempRoot, 'profile'),
      BBA_BROWSER_MCP_CONFIG_PATH: bridgeConfigPath,
      BBA_BROWSER_MCP_CLOSE_APP_ON_STDIN_END: '1',
      BBA_TASK_API_ORIGIN: 'http://127.0.0.1:9',
      ELECTRON_DISABLE_SECURITY_WARNINGS: '1',
    };
    if (!visibleMcpE2e) isolatedEnv.BBA_MCP_E2E_HIDDEN = '1';
    else delete isolatedEnv.BBA_MCP_E2E_HIDDEN;
    if (packagedExecutable) {
      const stat = await fs.stat(packagedExecutable).catch(() => null);
      assert.ok(stat?.isFile(), 'BBA_BROWSER_MCP_PACKAGED_EXECUTABLE must name an existing packaged EXE');
      packagedApp = spawn(packagedExecutable, ['--mcp-browser'], {
        cwd: root, windowsHide: true, env: isolatedEnv, stdio: 'ignore',
      });
      const ready = await waitFor(async () => {
        if (packagedApp.exitCode !== null || packagedApp.signalCode !== null)
          throw new Error('packaged_workbench_exited_before_bridge_ready');
        try {
          const status = await callBrowserMcpBridge('browser_status', {},
            { configPath: bridgeConfigPath, timeoutMs: 1500 });
          return status?.status === 'ready';
        } catch { return false; }
      }, 45000);
      assert.equal(ready, true, 'the exact packaged workbench must publish a ready private bridge');
      const config = JSON.parse(await fs.readFile(bridgeConfigPath, 'utf8'));
      packagedInstanceId = config.instance_id;
      evidence.packaged_app_ready_before_mcp_stdio = true;
    }
    stdioChild = spawn(process.execPath, [path.join(root,
      packagedExecutable ? 'browser-mcp-stdio.cjs' : 'browser-mcp-host.cjs')], {
      cwd: root, windowsHide: true, env: isolatedEnv, stdio: ['pipe', 'pipe', 'pipe'],
    });
    const client = new McpStdioClient(stdioChild);
    const initialize = await client.request('initialize', {
      protocolVersion: '2024-11-05', clientInfo: { name: 'browser-mcp-e2e', version: '1' },
    });
    assert.equal(initialize.result?.serverInfo?.name, 'blackboxanalyze-browser');
    await client.request('notifications/initialized').catch(() => {});
    const tools = await client.request('tools/list');
    assert.ok(tools.result.tools.some(tool => tool.name === 'browser_click'));
    assert.ok(!tools.result.tools.some(tool => /screenshot|evaluate|javascript/.test(tool.name)));
    if (packagedExecutable) {
      const config = JSON.parse(await fs.readFile(bridgeConfigPath, 'utf8'));
      assert.equal(config.instance_id, packagedInstanceId,
        'stdio MCP must reuse the exact packaged app instead of replacing its bridge');
      evidence.exact_packaged_app_reused_by_mcp_stdio = true;
    } else {
      assert.equal(await fs.stat(bridgeConfigPath).then(() => true, () => false), false,
        'the GUI app is not launched until the first browser tool call');
    }

    const beforeOpen = await client.call('browser_status');
    assert.equal(beforeOpen.status, 'ready');
    assert.equal(beforeOpen.current_page, null);
    if (!packagedExecutable) evidence.lazy_app_start_passed = true;
    const rejectedPublicTarget = await client.request('tools/call', { name: 'browser_open_local',
      arguments: { url: 'https://example.com/' } });
    assert.equal(rejectedPublicTarget.result?.isError, true);
    assert.equal(JSON.parse(rejectedPublicTarget.result.content[0].text).failure_class,
      'local_fixture_scope_required');

    const opened = await client.call('browser_open_local', { url: `${fixtureOrigin}/` });
    assert.equal(opened.task_id, null);
    const pageReady = await waitFor(async () => {
      const status = await client.call('browser_status');
      return status.current_page === `${fixtureOrigin}/`;
    }, 5000);
    assert.equal(pageReady, true, 'the local page must commit before the first semantic read');
    const initial = await client.call('browser_read_page');
    assert.equal(initial.title, 'Local MCP fixture');
    assert.equal(initial.content_untrusted, true);
    assert.equal(initial.field_values_returned, false);
    assert.ok(initial.fields.some(field => field.label === 'Search query'));
    assert.doesNotMatch(JSON.stringify(initial), /private-probe-value/);

    const rejectedFormOverride = await client.request('tools/call', { name: 'browser_click', arguments: {
      role: 'button', name: 'Unsafe form override', confirm_local_action: true,
    } });
    assert.equal(rejectedFormOverride.result?.isError, true);
    assert.equal(JSON.parse(rejectedFormOverride.result.content[0].text).failure_class,
      'local_fixture_scope_required');
    evidence.external_form_override_rejected_before_dispatch = true;

    const filledResponse = await client.request('tools/call', { name: 'browser_fill_text', arguments: {
      label: 'Search query', value: 'private-probe-value', confirm_local_action: true,
    } });
    if (filledResponse.result?.isError) {
      let failureClass = 'unknown';
      try { failureClass = JSON.parse(filledResponse.result.content?.[0]?.text || '{}').failure_class || failureClass; }
      catch {}
      try {
        const afterFailure=await client.call('browser_read_page');
        evidence.input_event_trusted_after_fill_error=afterFailure.visible_text.includes('input:trusted');
        evidence.input_event_untrusted_after_fill_error=afterFailure.visible_text.includes('input:untrusted');
      } catch {}
      throw new Error(`browser_fill_text_failed:${failureClass}`);
    }
    assert.doesNotMatch(filledResponse.result.content[0].text, /private-probe-value/);
    const trustedInputObserved = await waitFor(async () => {
      const state = await client.call('browser_read_page');
      return state.visible_text.includes('input:trusted');
    }, 3000);
    assert.equal(trustedInputObserved, true, 'the confirmed text entry must reach the page before reporting success');
    const fillState = await client.call('browser_read_page');
    assert.match(fillState.visible_text, /input:trusted/);
    assert.doesNotMatch(JSON.stringify(fillState), /private-probe-value/);
    const cleared = await client.call('browser_fill_text', { label: 'Search query', value: '', confirm_local_action: true });
    assert.equal(cleared.status, 'filled', 'an empty confirmed value clears the selected field');
    evidence.confirmed_field_clear_passed = true;
    await client.call('browser_fill_text', { label: 'Search query', value: 'private-probe-value', confirm_local_action: true });

    await client.call('browser_click', { role: 'button', name: 'Show click result', confirm_local_action: true });
    const clickState = await client.call('browser_read_page');
    assert.match(clickState.visible_text, /click:trusted/);

    await client.call('browser_click', { role: 'button', name: 'Submit local fixture', confirm_local_action: true });
    assert.equal(await waitFor(() => fixture.getReceivedBody() === 'query=private-probe-value'), true,
      'the confirmed Chromium click reaches only the loopback fixture');
    const submitted = await client.call('browser_read_page');
    assert.match(submitted.visible_text, /POST received/);
    assert.doesNotMatch(JSON.stringify(submitted), /private-probe-value/);
    await client.call('browser_back');
    assert.equal(await waitFor(async () => {
      try { return (await client.call('browser_read_page')).title === 'Local MCP fixture'; }
      catch { return false; }
    }), true, 'browser_back returns to the same local fixture');
    assert.equal(client.unexpectedOutput.length, 0, `unexpected MCP stdout/stderr: ${client.unexpectedOutput.join(' | ')}`);
    evidence.passed = true;
    evidence.tools = ['browser_status', 'browser_open_local', 'browser_read_page', 'browser_fill_text', 'browser_click', 'browser_back'];
    evidence.trusted_input_observed = true;
    evidence.trusted_click_observed = true;
    evidence.confirmed_local_post_received = true;
    evidence.external_target_rejected_before_navigation = true;
    evidence.local_back_navigation_passed = true;
    evidence.raw_field_value_in_mcp_results = false;
    evidence.raw_field_value_in_page_projection = false;
    evidence.loopback_fixture = fixtureOrigin;
    stdioChild.stdin.end();
    await waitForChildExit(stdioChild);
  } catch (error) {
    primaryError = error;
  } finally {
    let cleanupError = null;
    if (stdioChild && stdioChild.exitCode === null) {
      stdioChild.stdin.end();
      try { await waitForChildExit(stdioChild, 4000); }
      catch (error) {
        cleanupError = error;
        // This child and any Electron descendant are owned by this isolated E2E.
        // Never leave a loopback listener/profile behind if graceful shutdown regresses.
        await stopProcessTree(stdioChild);
        await waitForChildExit(stdioChild, 4000).catch(() => {});
      }
    }
    if (packagedApp && packagedApp.exitCode === null && packagedApp.signalCode === null) {
      try {
        await callBrowserMcpBridge('__bba_host_close__', {}, { configPath: bridgeConfigPath, timeoutMs: 2000 });
        await waitForChildExit(packagedApp, 8000);
      } catch (error) {
        cleanupError ||= error;
      }
      if (packagedApp.exitCode === null && packagedApp.signalCode === null) {
        await stopProcessTree(packagedApp);
        await waitForChildExit(packagedApp, 4000).catch(() => {});
      }
    }
    try {
      if (await fs.stat(bridgeConfigPath).then(() => true, () => false))
        cleanupError ||= new Error('the owned workbench did not remove its private bridge on MCP shutdown');
      else evidence.owned_workbench_closed_on_test_shutdown = true;
    } finally {
      fixture.server.closeAllConnections?.();
      await new Promise(resolve => fixture.server.close(() => resolve()));
      evidence.fixture_listener_closed = true;
      await removeOwnedTempRoot();
      evidence.temporary_profile_removed = true;
    }
    if (cleanupError) {
      if (primaryError) primaryError.cleanup_error = cleanupError.message;
      else primaryError = cleanupError;
    }
  }
  if (primaryError) throw primaryError;
  const serialized = `${JSON.stringify(evidence, null, 2)}\n`;
  if (process.env.BBA_MCP_E2E_REPORT_PATH) {
    const reportPath = path.resolve(process.env.BBA_MCP_E2E_REPORT_PATH);
    await fs.mkdir(path.dirname(reportPath), { recursive: true });
    await fs.writeFile(reportPath, serialized, 'utf8');
  }
  process.stdout.write(serialized);
}

main().catch(error => {
  evidence.passed = false;
  evidence.failure = String(error?.message || error).slice(0, 200);
  if (process.env.BBA_MCP_E2E_REPORT_PATH) {
    const reportPath = path.resolve(process.env.BBA_MCP_E2E_REPORT_PATH);
    void fs.mkdir(path.dirname(reportPath), { recursive: true })
      .then(() => fs.writeFile(reportPath, `${JSON.stringify(evidence, null, 2)}\n`, 'utf8'))
      .catch(() => {});
  }
  process.stderr.write(`Browser MCP E2E failed: ${error?.stack || error}\n`);
  process.exitCode = 1;
});
