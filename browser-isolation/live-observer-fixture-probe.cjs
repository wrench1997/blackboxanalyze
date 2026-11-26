'use strict';
// Local fixture only. One browser navigation; observer never navigates.
const fs = require('node:fs'), os = require('node:os'), path = require('node:path'), readline = require('node:readline');
const { spawn, execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const ROOT = path.resolve(__dirname, '..'), docker = promisify(execFile);

async function main() {
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-live-observer-'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(ROOT, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: ROOT, databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  let host, agent, error = null, task, scope; const checks = [];
  const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  try {
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher);
    const attestation = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8'));
    host = new IsolatedBrowserHost({ attestation, fixtureScopedHttp: true, workspace: path.join(work, 'actions'),
      fixtureBudgetSetup: async value => { scope = value; task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return requestId => client.consumeScopeRequest(task.id, scope.scope_id, requestId); } });
    await host.start({ url: 'http://bba-target:8080/' });
    const lines = [], waiting = [];
    agent = spawn('docker', ['exec', '-i', '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(scope)}`, host.names.browser,
      'node', '/app/source-live-fixture-agent.cjs'], { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
    agent.on('error', () => {});
    agent.stderr.resume(); agent.stdin.on('error', () => {});
    const rl = readline.createInterface({ input: agent.stdout, crlfDelay: Infinity });
    rl.on('line', line => { const waiter = waiting.shift(); if (waiter) waiter(line); else lines.push(line); });
    const next = () => new Promise((resolve, reject) => {
      if (lines.length) return resolve(lines.shift());
      const timer = setTimeout(() => reject(Error('fixture_agent_timeout')), 15000);
      waiting.push(line => { clearTimeout(timer); resolve(line); });
    });
    check('observer attached before navigation', JSON.parse(await next()).ready === true);
    const state = async () => JSON.parse((await docker('docker', ['exec', host.names.target, 'node', '-e',
      "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"], { encoding: 'utf8', windowsHide: true })).stdout);
    const before = await state();
    const page = await host.act({ type: 'navigate', url: 'http://bba-target:8080/multi-fixture' });
    const loaded = await state();
    check('user navigation loads two scripts and one XHR', page.url.endsWith('/multi-fixture') &&
      (loaded.multi_script_requests || 0) - (before.multi_script_requests || 0) === 2 &&
      (loaded.fixture_data_requests || 0) - (before.fixture_data_requests || 0) === 1);
    agent.stdin.write('snapshot\n');
    const snapshot = JSON.parse(await next());
    const after = await state();
    check('current page source read without navigation or refetch', snapshot.page_path === '/multi-fixture' && snapshot.coverage === 'partial' &&
      snapshot.sources?.length === 2 && snapshot.sources.some(row => row.path === '/fixture-a.js' && row.source === 'window.__multiA = true;\n') &&
      snapshot.sources.some(row => row.path === '/fixture-b.js' && row.source === 'window.__multiB = true;\n') &&
      snapshot.network?.some(row => row.type === 'XHR' && row.path === '/fixture-data') &&
      snapshot.omitted === 0 && snapshot.inline?.length === 1 &&
      after.multi_script_requests === loaded.multi_script_requests && after.fixture_data_requests === loaded.fixture_data_requests,
      { script_count: snapshot.sources?.length, network_count: snapshot.network?.length,
        extra_script_requests: after.multi_script_requests - loaded.multi_script_requests,
        extra_xhr_requests: after.fixture_data_requests - loaded.fixture_data_requests });
    const saved = await new Promise((resolve, reject) => {
      const env = { ...process.env, PYTHONPATH: ROOT, PYTHONNOUSERSITE: '1', BBA_FIXTURE_TASK_DATABASE: path.join(work, 'tasks.sqlite'), BBA_FIXTURE_TASK_ID: task.id };
      delete env.PYTHONHOME;
      const child = spawn(process.env.BBA_TEST_PYTHON, [path.join(__dirname, 'source_session_bundle.py')], { cwd: ROOT, env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
      let output = ''; const timer = setTimeout(() => child.kill(), 30000);
      child.stdout.setEncoding('utf8'); child.stdout.on('data', chunk => { output += chunk; if (output.length > 65536) child.kill(); });
      child.stderr.resume(); child.stdin.on('error', () => {});
      child.on('error', () => { clearTimeout(timer); reject(Error('fixture_persist_unavailable')); });
      child.on('close', code => { clearTimeout(timer); try { if (code !== 0 || output.length > 65536) throw Error(); resolve(JSON.parse(output)); } catch { reject(Error('fixture_persist_failed')); } });
      child.stdin.end(JSON.stringify(snapshot));
    });
    const report = await client.report(task.id);
    const source = report?.analysis_evidence?.source?.captures?.at(-1);
    const panel = require('../desktop-tauri/bridge/task-reader.cjs').projectWebObservations(report);
    const finalState = await state();
    check('current page observations enter the scoped task without refetch', saved.task_id === task.id && saved.duplicate === false &&
      report.revision === saved.task_revision && source?.script_count === 3 && source.coverage === 'partial' &&
      panel.http.rows.some(row => row.type === 'xhr') && report.verdict?.status === 'not_evaluated' &&
      ['window.__multiA = true;', 'window.__multiB = true;', 'fixture_private_body'].every(marker => !JSON.stringify(report).includes(marker)) &&
      finalState.multi_script_requests === loaded.multi_script_requests && finalState.fixture_data_requests === loaded.fixture_data_requests,
      { script_count: source?.script_count, http_count: panel.http.observationCount, coverage: source?.coverage, verdict: report.verdict?.status });
  } catch { error = 'live_observer_fixture_failed'; check('fixture completed', false); }
  finally {
    if (agent) { const exited = agent.exitCode !== null || agent.signalCode !== null ? Promise.resolve() : new Promise(resolve => agent.once('close', resolve)); agent.stdin.end(); const timer = setTimeout(() => agent.kill(), 5000); await exited; clearTimeout(timer); }
    if (host) await host.close(); await owner.close();
  }
  const out = path.join(ROOT, 'research/browser_isolation_source_20261106'); fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `live-observer-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-live-observer-fixture-v1', status: !error && checks.length === 4 && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error, work,
    boundary: 'Local client observation only; partial coverage and no production admission or vulnerability finding.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(() => { console.error('fixture_start_failed'); process.exitCode = 1; });
