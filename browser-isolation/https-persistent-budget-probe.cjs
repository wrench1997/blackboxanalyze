'use strict';
// Local-only HTTPS experiment. No production admission or global trust changes.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { promisify } = require('node:util');
const { execFile, spawn } = require('node:child_process');
const { randomBytes } = require('node:crypto');
const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
const { generateLoopbackFixtureServerChain } = require('../desktop/loopback-mitm-cert.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const { startFixtureBudgetRelay } = require('./scope-budget-host.cjs');
const { startFixtureLiveObserver } = require('./source-live-host.cjs');
const { startFixtureNavigationGuard } = require('./navigation-depth-fixture-host.cjs');
const { guardedFixtureNavigationBudget } = require('./host.cjs');
const { createIsolatedBrowserService } = require('./host-service.cjs');
const exec = promisify(execFile), ROOT = path.resolve(__dirname, '..');
const suffix = randomBytes(6).toString('hex'), names = {
  internal: `bba-https-in-${suffix}`, egress: `bba-https-out-${suffix}`,
  target: `bba-https-target-${suffix}`, proxy: `bba-host-proxy-${process.pid}-${suffix}`,
  browser: `bba-https-browser-${suffix}`, untrusted: `bba-https-untrusted-${suffix}`,
  badproxy: `bba-host-proxy-${process.pid}-${randomBytes(6).toString('hex')}`, badbrowser: `bba-https-badbrowser-${suffix}`,
  checker: `bba-https-checker-${suffix}` };
const created = [], checks = [];
const docker = async args => (await exec('docker', args, { windowsHide: true, encoding: 'utf8', timeout: 30000, maxBuffer: 2 * 1024 * 1024 })).stdout.trim();
const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
function recordFixtureBundle(capture, work, taskId, current = false) {
  return new Promise((resolve, reject) => {
    const env = { ...process.env, PYTHONPATH: ROOT, PYTHONNOUSERSITE: '1', BBA_FIXTURE_TASK_DATABASE: path.join(work, 'tasks.sqlite'), BBA_FIXTURE_TASK_ID: taskId };
    delete env.PYTHONHOME;
    const child = spawn(process.env.BBA_TEST_PYTHON, [path.join(__dirname, current ? 'source_session_bundle.py' : 'source_fixture_bundle.py')], { cwd: ROOT, env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
    let output = '', tooLarge = false; const timer = setTimeout(() => child.kill(), 30000);
    child.stdout.setEncoding('utf8'); child.stdout.on('data', chunk => { output += chunk; if (output.length > 65536) { tooLarge = true; child.kill(); } });
    child.stderr.resume(); child.stdin.on('error', () => {});
    child.on('error', () => { clearTimeout(timer); reject(Error('fixture_bundle_unavailable')); });
    child.on('close', code => { clearTimeout(timer); try { if (code !== 0 || tooLarge) throw Error(); resolve(JSON.parse(output)); }
      catch { reject(Error('fixture_bundle_failed')); } });
    child.stdin.end(JSON.stringify(current ? capture : { scheme: 'https', dom: capture.dom, external: capture.source, inline: capture.inline, network: capture.network }));
  });
}
async function main() {
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT || !process.env.BBA_ISOLATION_HOST_REPORT) throw Error('fixture_configuration_missing');
  const guardRestart = process.env.BBA_HTTPS_DEPTH_RESTART === '1';
  const depthExhaustion = guardRestart || process.env.BBA_HTTPS_DEPTH_EXHAUSTION === '1';
  const cancelRace = process.env.BBA_HTTPS_CANCEL_RACE === '1';
  if (cancelRace && depthExhaustion) throw Error('fixture_scenario_conflict');
  let releaseRace = () => {};
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-https-fixture-'));
  const certDir = path.join(work, 'certificates'); fs.mkdirSync(certDir);
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(ROOT, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: ROOT, databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  let error = null, relay = null, badRelay = null, service = null, liveObserver = null, navigationGuard = null;
  try {
    const cert = await generateLoopbackFixtureServerChain({ hostname: 'bba-target' });
    const wrongCert = await generateLoopbackFixtureServerChain({ hostname: 'bba-target' });
    for (const [name, content] of [['key.pem', cert.keyPem], ['cert.pem', cert.certPem], ['ca.pem', cert.caPem]])
      fs.writeFileSync(path.join(certDir, name), content, { flag: 'wx' });
    fs.writeFileSync(path.join(certDir, 'wrong-ca.pem'), wrongCert.caPem, { flag: 'wx' });
    for (const [key, internal] of [['internal', true], ['egress', false]]) {
      await docker(['network', 'create', ...(internal ? ['--internal'] : []), names[key]]); created.push(['network', names[key]]);
    }
    await docker(['run', '-d', '--rm', '--name', names.target, '--network', names.egress, '--network-alias', 'bba-target',
      '-e', 'PORT=8443', '-e', 'TLS_CERT=/cert/cert.pem', '-e', 'TLS_KEY=/cert/key.pem',
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, '-v', `${certDir}:/cert:ro`, 'node:22-bookworm-slim', 'node', '/app/target.cjs']);
    created.push(['container', names.target]);
    const pin = await docker(['inspect', names.target, '--format', '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}']);
    const scope = buildPassiveWebScope({ targetUrl: 'https://bba-target:8443/', authorizationReference: 'LOCAL-HTTPS-FIXTURE', dnsPins: [pin], allowPrivateNetwork: true });
    scope.excluded_path_prefixes = ['/private'];
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher);
    const task = await client.create('https://bba-target:8443/', scope, 'website_only');
    const consume = requestId => client.consumeScopeRequest(task.id, scope.scope_id, requestId);
    await docker(['run', '-d', '--rm', '--name', names.proxy, '--network', names.internal, '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(scope)}`,
      '-e', 'BBA_FIXTURE_BUDGET_SOCKET=/tmp/bba-fixture-budget.sock',
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, '-v', `${path.join(ROOT, 'desktop')}:/desktop:ro`, '-v', `${path.join(certDir, 'ca.pem')}:/cert/ca.pem:ro`,
      'node:22-bookworm-slim', 'node', '/app/https-fixture-proxy.cjs']);
    created.push(['container', names.proxy]); await docker(['network', 'connect', names.egress, names.proxy]);
    relay = await startFixtureBudgetRelay(names.proxy, consume);
    let ready = null;
    for (let i = 0; i < 50 && !ready; i++) {
      const logs = await docker(['logs', names.proxy]);
      try { ready = JSON.parse(logs.split(/\r?\n/).find(line => line.startsWith('{')) || 'null'); } catch {}
      if (!ready) await new Promise(resolve => setTimeout(resolve, 100));
    }
    if (!ready?.ready || !/^[A-Za-z0-9+/]{43}=$/.test(ready.spki)) throw Error('fixture_proxy_not_ready');
    async function browser(name, trusted, proxyName = names.proxy, trustedSpki = ready.spki) {
      await docker(['run', '-d', '--rm', '--name', name, '--network', names.internal,
        '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, '-v', `${path.join(ROOT, 'desktop/authorized-web-scope.cjs')}:/desktop/authorized-web-scope.cjs:ro`, 'bba-chromium-isolation:20261106',
        '--headless=new', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage', '--remote-debugging-address=127.0.0.1',
        '--remote-debugging-port=9222', '--user-data-dir=/tmp/bba-profile', '--proxy-server=http://' + proxyName + ':3128',
        '--proxy-bypass-list=<-loopback>', ...(trusted ? [`--ignore-certificate-errors-spki-list=${trustedSpki}`] : []), 'about:blank']);
      created.push(['container', name]);
      for (let i = 0; i < 50; i++) {
        try { await docker(['exec', name, 'node', '-e', "fetch('http://127.0.0.1:9222/json/version').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"]); return; }
        catch { await new Promise(resolve => setTimeout(resolve, 100)); }
      }
      throw Error('fixture_browser_not_ready');
    }
    const navigate = async name => JSON.parse(await docker(['exec', '-e', 'BBA_ACTION={"type":"navigate","url":"https://bba-target:8443/"}', name, 'node', '/app/control-container.cjs']));
    const targetCount = async () => Number(await docker(['exec', names.target, 'node', '-e',
      "const h=require('https'),f=require('fs');h.get({hostname:'127.0.0.1',port:8443,servername:'bba-target',path:'/state',ca:f.readFileSync('/cert/ca.pem')},r=>{let s='';r.on('data',c=>s+=c);r.on('end',()=>process.stdout.write(String(JSON.parse(s).http)))}).on('error',()=>process.exit(1))"]));
    await browser(names.untrusted, false);
    const beforeUntrusted = await targetCount();
    const untrusted = await navigate(names.untrusted);
    const afterUntrusted = await targetCount();
    check('browser without fixture key does not load target', untrusted.title !== 'Container isolation fixture' && afterUntrusted - beforeUntrusted === 1,
      { title: untrusted.title, target_counter_delta: afterUntrusted - beforeUntrusted });
    await browser(names.browser, true);
    const page = await navigate(names.browser);
    check('browser with exact ephemeral fixture key loads HTTPS target', page.url === 'https://bba-target:8443/' && page.title === 'Container isolation fixture', { url: page.url, title: page.title });
    const beforeRequests = await targetCount(), budgetBefore = await client.scopeBudget(task.id, scope.scope_id);
    const statuses = JSON.parse(await docker(['exec', names.browser, 'node', '/app/https-fixture-check.cjs']));
    const afterRequests = await targetCount(), budgetAfter = await client.scopeBudget(task.id, scope.scope_id);
    check('HTTPS in-scope request consumes task budget and excluded path does not', statuses.allowed === 200 && statuses.excluded === 403 &&
      afterRequests - beforeRequests === 2 && budgetAfter.scope_requests_used === budgetBefore.scope_requests_used + 1,
      { ...statuses, target_counter_delta: afterRequests - beforeRequests, used_before: budgetBefore.scope_requests_used, used_after: budgetAfter.scope_requests_used });
    const capture = JSON.parse(await docker(['exec', '-e', 'BBA_FIXTURE_SCHEME=https', '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(scope)}`, names.browser, 'node', '/app/source-fixture-container.cjs']));
    const bundle = await recordFixtureBundle(capture, work, task.id);
    const taskReport = await client.report(task.id);
    const { projectWebObservations } = require('../desktop-tauri/bridge/task-reader.cjs');
    const panel = projectWebObservations(taskReport);
    check('HTTPS page source and network observations reach the same task report', capture.loaded === true &&
      bundle.task_id === task.id && bundle.duplicate === false && bundle.network_duplicate === false &&
      taskReport.revision === bundle.task_revision && taskReport.verdict?.status === 'not_evaluated' &&
      panel.source.state === 'observed' && panel.source.collector === 'container_cdp_dom_and_network_partial' &&
      panel.source.coverage === 'partial' && panel.http.observationCount === 2 && panel.http.rows.length === 2 &&
      !JSON.stringify(taskReport).includes(capture.source) && !JSON.stringify(taskReport).includes(capture.inline) &&
      !JSON.stringify(panel).includes('/app.js'),
      { revision: taskReport.revision, source: panel.source.state, coverage: panel.source.coverage,
        http_count: panel.http.observationCount, verdict: taskReport.verdict?.status });
    await docker(['run', '-d', '--rm', '--name', names.badproxy, '--network', names.internal, '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(scope)}`,
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, '-v', `${path.join(ROOT, 'desktop')}:/desktop:ro`,
      '-e', 'BBA_FIXTURE_BUDGET_SOCKET=/tmp/bba-fixture-budget.sock',
      '-v', `${path.join(certDir, 'wrong-ca.pem')}:/cert/ca.pem:ro`, 'node:22-bookworm-slim', 'node', '/app/https-fixture-proxy.cjs']);
    created.push(['container', names.badproxy]); await docker(['network', 'connect', names.egress, names.badproxy]);
    badRelay = await startFixtureBudgetRelay(names.badproxy, consume);
    let badReady = null;
    for (let i = 0; i < 50 && !badReady; i++) {
      const logs = await docker(['logs', names.badproxy]);
      try { badReady = JSON.parse(logs.split(/\r?\n/).find(line => line.startsWith('{')) || 'null'); } catch {}
      if (!badReady) await new Promise(resolve => setTimeout(resolve, 100));
    }
    if (!badReady?.ready || !/^[A-Za-z0-9+/]{43}=$/.test(badReady.spki)) throw Error('bad_fixture_proxy_not_ready');
    await browser(names.badbrowser, true, names.badproxy, badReady.spki);
    const beforeWrongCa = await targetCount(), budgetBeforeSecond = await client.scopeBudget(task.id, scope.scope_id);
    const wrongCaPage = await navigate(names.badbrowser), afterWrongCa = await targetCount(), budgetAfterSecond = await client.scopeBudget(task.id, scope.scope_id);
    check('second proxy shares durable budget and rejects wrong upstream CA', wrongCaPage.title !== 'Container isolation fixture' &&
      afterWrongCa - beforeWrongCa === 1 && budgetAfterSecond.scope_requests_used > budgetBeforeSecond.scope_requests_used,
      { title: wrongCaPage.title, target_counter_delta: afterWrongCa - beforeWrongCa,
        used_before: budgetBeforeSecond.scope_requests_used, used_after: budgetAfterSecond.scope_requests_used });
    await browser(names.checker, true);
    await navigate(names.checker);
    liveObserver = await startFixtureLiveObserver(names.browser, scope);
    let fixtureHost = null;
    let armRace = false, receiptSignaled;
    const taskReads = [];
    const receiptReady = new Promise(resolve => { receiptSignaled = resolve; });
    const heldReceipt = new Promise(resolve => { releaseRace = resolve; });
    const consumeNavigation = guardedFixtureNavigationBudget({ scope, targetOrigin: 'https://bba-target:8443',
      currentGuard: () => fixtureHost?.fixtureNavigationGuard,
      binding: { taskId: task.id, readTask: async () => { const row = await client.get(task.id); if (armRace) taskReads.push(row.status); return row; },
        consume: async id => { const receipt = await client.consumeScopeNavigation(task.id, scope.scope_id, id); if (armRace) { receiptSignaled(receipt); await heldReceipt; } return receipt; } } });
    navigationGuard = await startFixtureNavigationGuard(names.browser, scope.max_depth,
      () => { void fixtureHost?.close().catch(() => {}); }, { scopeId: scope.scope_id, consumeNavigation });
    let observedCurrent = false;
    fixtureHost = { attestation: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8')),
      workspace: path.join(work, 'session'), started: true, targetOrigin: 'https://bba-target:8443',
      fixtureScopedHttps: true, fixtureScope: scope, fixtureBudgetRelay: relay, fixtureLiveObserver: true, fixtureObserver: liveObserver,
      fixtureNavigationDepth: true, fixtureNavigationGuard: navigationGuard,
      async start() { if (!this.started) throw Error('fixture_host_closed'); },
      async act(action) { return JSON.parse(await docker(['exec', '-e', `BBA_ACTION=${JSON.stringify(action)}`, names.browser, 'node', '/app/control-container.cjs'])); },
      async captureFixture(profile) { if (profile !== 'current' || !this.fixtureObserver?.healthy) throw Error('fixture_capture_unavailable'); return this.fixtureObserver.snapshot(); },
      async close() { if (!this.started) return; this.started = false; await docker(['rm', '-f', names.browser]);
        await this.fixtureNavigationGuard.close(); this.fixtureNavigationGuard = null; navigationGuard = null;
        await this.fixtureObserver.close(); this.fixtureObserver = null; liveObserver = null;
        await docker(['rm', '-f', names.proxy]); } };
    service = createIsolatedBrowserService({ host: fixtureHost, fetchTask: id => client.get(id),
      fixtureAdmission: ({ task: row, url }) => row.id === task.id && url === 'https://bba-target:8443/',
      persistFixtureCapture: async ({ taskId, profile, capture: value }) => {
        observedCurrent = profile === 'current' && value.page_path === '/multi-fixture' && value.sources?.length === 2 && value.inline?.length === 1;
        return recordFixtureBundle(value, work, taskId, true);
      } });
    const session = await service.start();
    const call = async (route, body) => { const response = await fetch(session.origin + route, { method: 'POST', headers: {
      'content-type': 'application/json', 'x-bba-isolation-token': session.token }, body: JSON.stringify(body) });
      return { status: response.status, value: await response.json() }; };
    const opened = await call('/open', { taskId: task.id, url: 'https://bba-target:8443/',
      hostReport: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_HOST_REPORT, 'utf8')) });
    if (opened.status !== 200) throw Error('https_fixture_session_open_failed');
    const navigated = await call('/act', { type: 'navigate', url: 'https://bba-target:8443/multi-fixture' });
    if (navigated.status !== 200) throw Error('https_fixture_navigation_failed');
    const navigationBudget = await client.scopeNavigationBudget(task.id, scope.scope_id);
    check('HTTPS task session consumes durable navigation budget', navigationBudget.scope_navigations_used === 2,
      { used: navigationBudget.scope_navigations_used });
    const beforeCurrent = await targetCount();
    const current = await call('/capture-fixture', { profile: 'current' });
    const afterCurrent = await targetCount(), currentReport = await client.report(task.id);
    const currentPanel = projectWebObservations(currentReport);
    check('HTTPS current page observed in task without refetch', current.status === 200 && observedCurrent && current.value.script_count === 3 &&
      current.value.revision === currentReport.revision && currentPanel.source.coverage === 'partial' &&
      currentPanel.http.rows.some(row => row.type === 'xhr') && currentReport.verdict?.status === 'not_evaluated' &&
      afterCurrent - beforeCurrent === 1 && !JSON.stringify(currentReport).includes('fixture_private_body'),
      { response_status: current.status, response_error: typeof current.value.error === 'string' ? current.value.error.slice(0, 100) : null,
        observed_current: observedCurrent, script_count: current.value.script_count ?? null,
        response_revision: current.value.revision ?? null, report_revision: currentReport.revision,
        xhr_observed: currentPanel.http.rows.some(row => row.type === 'xhr'), target_counter_delta: afterCurrent - beforeCurrent,
        coverage: currentPanel.source.coverage, verdict: currentReport.verdict?.status });
    const targetState = async () => JSON.parse(await docker(['exec', names.target, 'node', '-e', "const h=require('https'),f=require('fs');h.get({hostname:'127.0.0.1',port:8443,servername:'bba-target',path:'/state',ca:f.readFileSync('/cert/ca.pem')},r=>{let s='';r.on('data',c=>s+=c);r.on('end',()=>process.stdout.write(s))})"]));
    await docker(['exec', names.browser, 'node', '/app/popup-trigger-fixture.cjs']);
    const popupDeadline = Date.now() + 5000; let guardStatus;
    do { guardStatus = await navigationGuard.status(); if (guardStatus.popup.blocked && !guardStatus.popup.pending) break; await new Promise(resolve => setTimeout(resolve, 100)); } while (Date.now() < popupDeadline);
    const popupState = await targetState();
    check('HTTPS popup is intercepted before target contact', guardStatus.popup.blocked >= 1 && guardStatus.popup.pending === 0 && !guardStatus.popup.failed &&
      (popupState.fixture_popup_navigation_requests || 0) === 0, { blocked: guardStatus.popup.blocked, target_count: popupState.fixture_popup_navigation_requests || 0 });
    await docker(['exec', names.target, 'node', '-e', "const h=require('https'),f=require('fs');h.get({hostname:'127.0.0.1',port:8443,servername:'bba-target',path:'/ok?from_popup=1',ca:f.readFileSync('/cert/ca.pem')},r=>r.resume()).on('error',()=>process.exit(1))"]);
    const popupControl = await targetState();
    check('HTTPS popup target counter detects a direct control', popupControl.fixture_popup_navigation_requests === 1);
    if (cancelRace) {
      const beforeRace = await targetState();
      armRace = true;
      const pending = call('/act', { type: 'navigate', url: 'https://bba-target:8443/guard-race' });
      const receipt = await Promise.race([receiptReady, new Promise((_, reject) => setTimeout(() => reject(Error('https_race_receipt_timeout')), 10000))]);
      const budget = await client.scopeNavigationBudget(task.id, scope.scope_id);
      const cancel = await api.fetcher(`${api.origin}/api/audit/tasks/${task.id}/cancel`, { method: 'POST',
        headers: { 'content-type': 'application/json' }, body: '{}' });
      releaseRace();
      const interrupted = await pending;
      const afterRace = await targetState();
      check('HTTPS paused navigation rechecks cancelled task after consuming budget', cancel.ok && budget.scope_navigations_used === 3 &&
        taskReads.includes('created') && taskReads.includes('cancelled') && interrupted.status !== 200,
        { used: budget.scope_navigations_used, task_reads: taskReads, action_status: interrupted.status, receipt_received: !!receipt });
      check('HTTPS cancelled paused navigation does not contact target', (beforeRace.fixture_guard_race_requests || 0) === 0 &&
        (afterRace.fixture_guard_race_requests || 0) === 0, { target_count: afterRace.fixture_guard_race_requests || 0 });
      await docker(['exec', names.target, 'node', '-e', "const h=require('https'),f=require('fs');h.get({hostname:'127.0.0.1',port:8443,servername:'bba-target',path:'/guard-race',ca:f.readFileSync('/cert/ca.pem')},r=>r.resume()).on('error',()=>process.exit(1))"]);
      const raceControl = await targetState();
      check('HTTPS race target counter detects a direct control', raceControl.fixture_guard_race_requests === 1);
    } else if (depthExhaustion) {
      for (let i = 0; i < 3; i++) {
        const next = await call('/act', { type: 'navigate', url: 'https://bba-target:8443/ok' });
        if (next.status !== 200) throw Error('https_fixture_depth_navigation_failed');
      }
      const beforeDepth = await targetState(), fullBudget = await client.scopeNavigationBudget(task.id, scope.scope_id);
      if (guardRestart) {
        // Test-only: no navigation is issued while the old guard is down.
        // This does not establish continuous protection during restart.
        await navigationGuard.close(); fixtureHost.fixtureNavigationGuard = null;
        navigationGuard = await startFixtureNavigationGuard(names.browser, scope.max_depth,
          () => { void fixtureHost?.close().catch(() => {}); }, { scopeId: scope.scope_id, consumeNavigation });
        fixtureHost.fixtureNavigationGuard = navigationGuard;
        const fresh = await navigationGuard.status();
        check('HTTPS restarted guard has an empty local count', fresh.navigation.count === 0 && fullBudget.scope_navigations_used === 5,
          { local_count: fresh.navigation.count, used: fullBudget.scope_navigations_used });
      }
      await docker(['exec', names.browser, 'node', '/app/navigation-trigger-fixture.cjs']);
      const depthDeadline = Date.now() + 5000; let depthStatus;
      do { depthStatus = await navigationGuard.status(); if (depthStatus.navigation.blocked) break; await new Promise(resolve => setTimeout(resolve, 100)); } while (Date.now() < depthDeadline);
      const afterDepth = await targetState();
      check('HTTPS exhausted navigation budget blocks script navigation', fullBudget.scope_navigations_used === 5 && fullBudget.scope_navigations_remaining === 0 &&
        depthStatus.navigation.blocked >= 1 && (afterDepth.fixture_script_navigation_requests || 0) === (beforeDepth.fixture_script_navigation_requests || 0),
        { used: fullBudget.scope_navigations_used, blocked: depthStatus.navigation.blocked, target_count: afterDepth.fixture_script_navigation_requests || 0 });
      await docker(['exec', names.target, 'node', '-e', "const h=require('https'),f=require('fs');h.get({hostname:'127.0.0.1',port:8443,servername:'bba-target',path:'/ok?from_script=1',ca:f.readFileSync('/cert/ca.pem')},r=>r.resume()).on('error',()=>process.exit(1))"]);
      const depthControl = await targetState();
      check('HTTPS script target counter detects a direct control', depthControl.fixture_script_navigation_requests === 1);
    } else {
    const pending = call('/act', { type: 'navigate', url: 'https://bba-target:8443/hang-fixture' });
    let hangSeen = false;
    for (let i = 0; i < 50 && !hangSeen; i++) {
      const state = await docker(['exec', names.target, 'node', '-e', "const h=require('https'),f=require('fs');h.get({hostname:'127.0.0.1',port:8443,servername:'bba-target',path:'/state',ca:f.readFileSync('/cert/ca.pem')},r=>{let s='';r.on('data',c=>s+=c);r.on('end',()=>process.stdout.write(s))})"]);
      hangSeen = JSON.parse(state).fixture_hang_requests === 1;
      if (!hangSeen) await new Promise(resolve => setTimeout(resolve, 100));
    }
    if (!hangSeen) throw Error('https_fixture_action_not_observed');
    const cancelStarted = Date.now();
    const cancel = await api.fetcher(`${api.origin}/api/audit/tasks/${task.id}/cancel`, { method: 'POST',
      headers: { 'content-type': 'application/json' }, body: '{}' });
    const cancelledBefore = await targetCount();
    const afterCancel = JSON.parse(await docker(['exec', names.checker, 'node', '/app/https-fixture-check.cjs']));
    const cancelledAfter = await targetCount();
    check('cancelled task denies HTTPS before target contact', cancel.ok && (await client.get(task.id)).status === 'cancelled' &&
      afterCancel.allowed === 403 && afterCancel.excluded === 403 && cancelledAfter - cancelledBefore === 1,
      { ...afterCancel, target_counter_delta: cancelledAfter - cancelledBefore });
    const interrupted = await pending;
    check('HTTPS task cancellation interrupts in-flight browser action', interrupted.value.error === 'browser_task_authorization_changed' &&
      !fixtureHost.started && fixtureHost.fixtureObserver === null && !service.state.opened, { error: interrupted.value.error, after_cancel_ms: Date.now() - cancelStarted });
    }
  } catch (e) { error = String(e.message || 'fixture_failed').slice(0, 150); check('fixture completed', false, { error }); }
  finally {
    releaseRace();
    if (service) await service.close(); if (navigationGuard) await navigationGuard.close(); if (liveObserver) await liveObserver.close(); if (badRelay) await badRelay.close(); if (relay) await relay.close(); await owner.close();
    for (const [kind, name] of created.reverse()) { try { await docker(kind === 'container' ? ['rm', '-f', name] : ['network', 'rm', name]); } catch {} }
    for (const name of ['key.pem', 'cert.pem', 'ca.pem', 'wrong-ca.pem']) { try { fs.unlinkSync(path.join(certDir, name)); } catch {} }
  }
  const out = path.join(ROOT, 'research/browser_isolation_https_20261106'); fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `persistent-budget-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-container-https-budget-fixture-v1', scenario: cancelRace ? 'cancel-paused' : guardRestart ? 'depth-restart' : depthExhaustion ? 'depth-exhaustion' : 'cancel-in-flight', status: checks.length && checks.every(row => row.passed) && !error ? 'passed' : 'failed', checks, error, work,
    boundary: 'Local test only; ephemeral browser key exception and fixture CA with task-backed budget. Not production scope, trusted Internet, or vulnerability evidence.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(() => { console.error('fixture_start_failed'); process.exitCode = 1; });
