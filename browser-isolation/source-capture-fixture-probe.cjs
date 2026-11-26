'use strict';
// Private local fixture: raw source remains in memory and never enters report.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { createHash } = require('node:crypto');
const { execFile, spawn } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const { createIsolatedBrowserService } = require('./host-service.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const ROOT = path.resolve(__dirname, '..'), OUT = path.join(ROOT, 'research/browser_isolation_source_20261106');
const stamp = new Date().toISOString().replace(/[:.]/g, '-'), checks = [];
const check = (name, passed, detail) => { checks.push({ name, passed: Boolean(passed), detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
const execFileAsync = promisify(execFile);
const docker = async args => (await execFileAsync('docker', args, { encoding: 'utf8', windowsHide: true, maxBuffer: 2 * 1024 * 1024, timeout: 30000 })).stdout.trim();
function analyzeFixture(capture, bundle = false, taskBinding = null, multi = false) {
  return new Promise((resolve, reject) => {
    const env = { ...process.env, PYTHONPATH: ROOT, PYTHONNOUSERSITE: '1' };
    delete env.PYTHONHOME;
    delete env.BBA_FIXTURE_TASK_DATABASE; delete env.BBA_FIXTURE_TASK_ID;
    if (taskBinding) { env.BBA_FIXTURE_TASK_DATABASE = taskBinding.database; env.BBA_FIXTURE_TASK_ID = taskBinding.taskId; }
    const child = spawn(process.env.BBA_TEST_PYTHON, [path.join(__dirname, multi ? 'source_session_bundle.py' : bundle ? 'source_fixture_bundle.py' : 'source_fixture_analysis.py')],
      { cwd: ROOT, env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
    let output = '', oversized = false;
    const timer = setTimeout(() => child.kill(), 30000);
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', chunk => { output += chunk; if (output.length > 65536) { oversized = true; child.kill(); } });
    child.stderr.resume();
    child.on('error', () => { clearTimeout(timer); reject(Error('fixture_analysis_unavailable')); });
    child.on('close', code => {
      clearTimeout(timer);
      try { if (code !== 0 || oversized) throw Error(); resolve(JSON.parse(output)); }
      catch { reject(Error('fixture_analysis_failed')); }
    });
    child.stdin.on('error', () => {});
    child.stdin.end(JSON.stringify(bundle ? (multi ? capture : { dom: capture.dom, external: capture.source, inline: capture.inline, network: capture.network })
      : { path: capture.path, source: capture.source }));
  });
}
async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT || !process.env.BBA_ISOLATION_HOST_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-source-fixture-'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON,
    runner: path.join(ROOT, 'desktop-tauri/backend/task_service_runner.py'), cwd: ROOT,
    databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  let host = null, browserService = null, task = null, scope = null, error = null, summary = null;
  try {
    const service = await owner.start(), client = new TaskClient(service.origin, service.fetcher);
    const attestation = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8'));
    host = new IsolatedBrowserHost({ attestation, fixtureScopedHttp: true, workspace: path.join(work, 'actions'),
      fixtureBudgetSetup: async value => { scope = value; task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return requestId => client.consumeScopeRequest(task.id, scope.scope_id, requestId); } });
    await host.start({ url: 'http://bba-target:8080/' });
    const opened = await host.open('http://bba-target:8080/');
    check('local fixture page loaded', opened.url === 'http://bba-target:8080/' && opened.title === 'Container isolation fixture', { url: opened.url, title: opened.title });
    const state = async () => JSON.parse(await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"]));
    const before = await state(), budgetBefore = await client.scopeBudget(task.id, scope.scope_id);
    const capture = JSON.parse(await docker(['exec', '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(scope)}`, host.names.browser, 'node', '/app/source-fixture-container.cjs']));
    const after = await state(), budgetAfter = await client.scopeBudget(task.id, scope.scope_id);
    const expected = 'window.__bbaFixtureScriptLoaded = true;\n';
    const sha = createHash('sha256').update(capture.source, 'utf8').digest('hex');
    summary = { path: '/app.js', bytes: capture.bytes, sha256: sha, loaded: capture.loaded,
      dom_script_elements: capture.dom_script_elements, coverage: 'partial_external_response_fixture_only' };
    check('captured delivered main-frame script without an extra fetch', capture.path === '/app.js' && capture.source === expected &&
      capture.loaded && capture.dom_script_elements >= 2 && after.fixture_script_requests - before.fixture_script_requests === 1,
      { ...summary, target_script_requests_delta: after.fixture_script_requests - before.fixture_script_requests });
    check('observed document and script response metadata', Array.isArray(capture.network) &&
      capture.network.some(row => row.type === 'Document' && row.path === '/' && row.status === 200) &&
      capture.network.some(row => row.type === 'Script' && row.path === '/app.js' && row.status === 200),
      { document: capture.network?.some(row => row.type === 'Document' && row.path === '/' && row.status === 200) === true,
        script: capture.network?.some(row => row.type === 'Script' && row.path === '/app.js' && row.status === 200) === true });
    check('navigation and script consumed task budget', budgetAfter.scope_requests_used >= budgetBefore.scope_requests_used + 2,
      { usedBefore: budgetBefore.scope_requests_used, usedAfter: budgetAfter.scope_requests_used });
    const analysis = await analyzeFixture(capture);
    check('observed script analyzed with explicit container provenance',
      analysis.schema === 'bba-container-source-fixture-analysis-v1' &&
      analysis.collector === 'container_cdp_network_fixture_client_observation' &&
      analysis.attestation_status === 'client_observation_only' && analysis.coverage === 'partial_external_response_fixture_only' &&
      analysis.classification === 'static_surfaces_not_vulnerability_evidence' && analysis.source_sha256 === sha &&
      analysis.byte_length === capture.bytes && analysis.parse_status === 'parsed' && analysis.ast_node_count > 0 &&
      !JSON.stringify(analysis).includes(capture.source), analysis);
    const inlineSha = createHash('sha256').update(capture.inline, 'utf8').digest('hex');
    const inlineAnalysis = await analyzeFixture({ path: '/__fixture_inline__.js', source: capture.inline });
    check('current DOM inline script analyzed separately with partial coverage',
      capture.inline.includes('window.__probe = async function') && inlineAnalysis.source_sha256 === inlineSha &&
      inlineAnalysis.byte_length === Buffer.byteLength(capture.inline, 'utf8') && inlineAnalysis.parse_status === 'parsed' &&
      inlineAnalysis.collector === 'container_cdp_dom_inline_fixture_client_observation' &&
      inlineAnalysis.coverage === 'partial_current_dom_inline_fixture_only' &&
      inlineAnalysis.attestation_status === 'client_observation_only' &&
      !JSON.stringify(inlineAnalysis).includes(capture.inline), inlineAnalysis);
    const combined = await analyzeFixture(capture, true, { database: path.join(work, 'tasks.sqlite'), taskId: task.id });
    check('same page bundle uses container source contract',
      combined.collector === 'container_cdp_dom_and_network_partial' && combined.coverage === 'partial' &&
      combined.attestation_status === 'client_observation_only' && combined.scripts?.length === 2 &&
      combined.scripts[0].source_sha256 === sha && combined.scripts[1].source_sha256 === inlineSha &&
      combined.scripts.every(row => row.parse_status === 'parsed') && combined.inline_event_handler_count === 2 &&
      combined.task_id === task.id && combined.duplicate === false && combined.network_duplicate === false &&
      !JSON.stringify(combined).includes(capture.source) && !JSON.stringify(combined).includes(capture.inline), combined);
    const report = await client.report(task.id);
    const projected = report?.analysis_evidence?.source;
    check('task report preserves container provenance and partial coverage', report?.revision === combined.task_revision &&
      projected?.state === 'observed' && projected.captures?.length === 1 &&
      projected.captures[0].collector === 'container_cdp_dom_and_network_partial' &&
      projected.captures[0].coverage === 'partial' && report.verdict?.status === 'not_evaluated' &&
      !JSON.stringify(report).includes(capture.source) && !JSON.stringify(report).includes(capture.inline),
      { revision: report?.revision, source_state: projected?.state, coverage: projected?.captures?.[0]?.coverage,
        collector: projected?.captures?.[0]?.collector, verdict: report?.verdict?.status });
    const http = report?.analysis_evidence?.http;
    const { projectWebObservations } = require('../desktop-tauri/bridge/task-reader.cjs');
    const panel = projectWebObservations(report).http;
    check('observed network responses reach redacted professional panel projection',
      http?.observation_count === 2 && panel.state === 'observed' && panel.rows?.length === 2 &&
      panel.rows.some(row => row.method === 'GET' && row.status === 200 && row.type === 'script' && row.path === '/{脚本}.js') &&
      !JSON.stringify(panel).includes('/app.js'), { state: panel.state, count: panel.observationCount, rows: panel.rows });
    let multiValid = false, multiDuplicate = false;
    browserService = createIsolatedBrowserService({ host, fetchTask: id => client.get(id),
      fixtureAdmission: ({ task: row, url }) => row.id === task.id && url === 'http://bba-target:8080/',
      persistFixtureCapture: async ({ taskId, profile, capture: value }) => {
        multiValid = profile === 'multi' && value.sources?.length === 2 && value.omitted === 0 &&
          value.sources.some(row => row.path === '/fixture-a.js' && row.source === 'window.__multiA = true;\n') &&
          value.sources.some(row => row.path === '/fixture-b.js' && row.source === 'window.__multiB = true;\n');
        const first = await analyzeFixture(value, true, { database: path.join(work, 'tasks.sqlite'), taskId }, true);
        const second = await analyzeFixture(value, true, { database: path.join(work, 'tasks.sqlite'), taskId }, true);
        multiDuplicate = first.duplicate === false && second.duplicate === true && first.task_revision === second.task_revision;
        return first;
      } });
    const session = await browserService.start();
    const call = async (route, body) => { const response = await fetch(session.origin + route, { method: 'POST', headers: {
      'content-type': 'application/json', 'x-bba-isolation-token': session.token }, body: JSON.stringify(body) });
      return { status: response.status, value: await response.json() }; };
    const openedSession = await call('/open', { taskId: task.id, url: 'http://bba-target:8080/',
      hostReport: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_HOST_REPORT, 'utf8')) });
    if (openedSession.status !== 200) throw Error('fixture_session_open_failed');
    const multiBefore = await state();
    const multiResult = await call('/capture-fixture', { profile: 'multi' });
    const multiAfter = await state();
    check('multiple browser-loaded scripts captured without additional fetches', multiResult.status === 200 && multiValid &&
      (multiAfter.multi_script_requests || 0) - (multiBefore.multi_script_requests || 0) === 2,
      { script_count: multiResult.value.script_count,
        target_script_requests_delta: (multiAfter.multi_script_requests || 0) - (multiBefore.multi_script_requests || 0) });
    const multiReport = await client.report(task.id);
    const latest = multiReport?.analysis_evidence?.source?.captures?.at(-1);
    const multiPanel = projectWebObservations(multiReport).http;
    check('multiple scripts and inline source reach same scoped task as partial observations',
      multiResult.value.task_id === task.id && multiResult.value.script_count === 3 && multiDuplicate &&
      multiReport.revision === multiResult.value.revision && latest?.script_count === 3 && latest.coverage === 'partial' &&
      multiReport.analysis_evidence.http.observation_count === 6 && multiReport.verdict?.status === 'not_evaluated' &&
      multiReport.analysis_evidence.http.recent_observations.some(row => row.resource_type === 'xhr') &&
      multiPanel.rows.some(row => row.type === 'xhr' && row.status === 200) && !JSON.stringify(multiPanel).includes('/fixture-data') &&
      ['window.__multiA = true;', 'window.__multiB = true;', 'window.__multiInline = true;', 'fixture_private_body'].every(source => !JSON.stringify(multiReport).includes(source) && !JSON.stringify(multiResult).includes(source)),
      { script_count: latest?.script_count, http_count: multiReport.analysis_evidence.http.observation_count, duplicate_reused: multiDuplicate,
        coverage: latest?.coverage, verdict: multiReport.verdict?.status });
    const cancelled = await service.fetcher(`${service.origin}/api/audit/tasks/${task.id}/cancel`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' });
    const denied = await call('/capture-fixture', { profile: 'multi' });
    check('cancelled task refuses another capture', cancelled.ok && denied.value.error === 'browser_task_authorization_changed' && !host.started,
      { error: denied.value.error });
  } catch { error = 'source_fixture_failed'; check('fixture completed', false, error); }
  finally { if (browserService) await browserService.close(); if (host) await host.close(); await owner.close(); }
  const report = { schema: 'bba-container-source-fixture-v1', startedAt: stamp, finishedAt: new Date().toISOString(),
    status: checks.length && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error, summary, work,
    boundary: 'Local fixture client observation recorded in a private test task; incomplete coverage, not a vulnerability finding. HTTPS and production browser remain gated.' };
  const reportPath = path.join(OUT, `report-${stamp}.json`);
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), { flag: 'wx' });
  console.log(`report: ${reportPath}`);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(error => { console.error(error); process.exitCode = 1; });
