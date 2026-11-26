'use strict';
// Task-bound admission + action service probe. Uses a mock local task API to
// prove the URL must match the task's locked origin and that the service only
// opens after both isolation reports are valid.
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { randomUUID } = require('node:crypto');
const { IsolatedBrowserHost } = require('./host.cjs');
const { createIsolatedBrowserService } = require('./host-service.cjs');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'research/browser_isolation_service_20261106');
const STAMP = new Date().toISOString().replace(/[:.]/g, '-');
const NETWORK_REPORT = path.join(ROOT, 'research/browser_isolation_container_20261106/report-2026-11-05T17-53-23-918Z.json');
const HOST_REPORT = path.join(ROOT, 'research/browser_isolation_host_20261106/report-2026-11-05T18-03-21-446Z.json');
const checks = [];

function check(name, passed, detail = '') {
  checks.push({ name, passed: Boolean(passed), detail: String(detail).slice(0, 800) });
  console.log(`${passed ? 'PASS' : 'FAIL'} ${name}${detail ? ` · ${detail}` : ''}`);
}
function request(origin, token, pathname, body) {
  return fetch(origin + pathname, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? { 'x-bba-isolation-token': token } :
      { 'x-bba-isolation-token': token, 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    redirect: 'error',
  }).then(async response => ({ status: response.status, value: await response.json().catch(() => ({})) }));
}

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const taskId = randomUUID();
  const task = { id: taskId, lane_mode: 'website_only', status: 'created',
    target_origin: 'http://bba-target:8080', revision: 0 };
  const taskApi = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url === `/api/audit/tasks/${taskId}`) {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(task));
      return;
    }
    res.writeHead(404); res.end();
  });
  await new Promise(resolve => taskApi.listen(0, '127.0.0.1', resolve));
  const taskApiOrigin = `http://127.0.0.1:${taskApi.address().port}`;

  const networkReport = JSON.parse(fs.readFileSync(NETWORK_REPORT, 'utf8'));
  const hostReport = JSON.parse(fs.readFileSync(HOST_REPORT, 'utf8'));
  const workspace = path.join(OUT, 'actions-' + STAMP);
  const host = new IsolatedBrowserHost({ attestation: networkReport, workspace });
  const service = createIsolatedBrowserService({ host, taskApiOrigin,
    fixtureAdmission: ({ task, url }) => task.id === taskId && url === 'http://bba-target:8080/',
    receiptsPath: path.join(OUT, 'receipts-' + STAMP + '.jsonl') });
  let running = null;
  try {
    running = await service.start();
    check('task-bound isolation service started', Boolean(running.origin && running.token), running.origin);

    const noToken = await fetch(running.origin + '/status');
    check('service rejects requests without its token', noToken.status === 401, String(noToken.status));

    const noHost = await request(running.origin, running.token, '/open',
      { taskId, url: 'http://bba-target:8080/', hostReport: null });
    check('open without host action attestation is denied', noHost.status === 403 &&
      noHost.value.error === 'external_browser_automation_requires_host_attestation', JSON.stringify(noHost.value));

    const wrongTask = await request(running.origin, running.token, '/open',
      { taskId: randomUUID(), url: 'http://bba-target:8080/', hostReport });
    check('open with an unknown task is denied', wrongTask.status === 403 && /task_/.test(wrongTask.value.error || ''),
      JSON.stringify(wrongTask.value));

    const wrongOrigin = await request(running.origin, running.token, '/open',
      { taskId, url: 'http://other.example:8080/', hostReport });
    check('open with an origin outside the task is denied', wrongOrigin.status === 403 &&
      wrongOrigin.value.error === 'task_origin_mismatch', JSON.stringify(wrongOrigin.value));

    const opened = await request(running.origin, running.token, '/open',
      { taskId, url: 'http://bba-target:8080/', hostReport });
    check('valid task + both attestations open the isolated browser', opened.status === 200 && opened.value.opened === true,
      JSON.stringify({ status: opened.status, value: opened.value }));

    const clicked = await request(running.origin, running.token, '/act',
      { type: 'click', selector: '#click-target' });
    check('click receipt is trusted and task-bound', clicked.status === 200 && clicked.value.trusted?.click === true &&
      clicked.value.task_id === taskId, JSON.stringify(clicked.value.trusted));
    check('click receipt is explicitly not evidence', clicked.value.classification === 'client_control_receipt_not_vulnerability_evidence' &&
      clicked.value.ledger === 'local_receipt_log_not_task_evidence', clicked.value.classification);

    const filled = await request(running.origin, running.token, '/act',
      { type: 'fill', selector: '#fill-target', value: 'service-value' });
    check('fill receipt is trusted', filled.status === 200 && filled.value.trusted?.input === true,
      JSON.stringify(filled.value.trusted));

    const shot = await request(running.origin, running.token, '/act', { type: 'screenshot' });
    check('screenshot receipt carries a hash', typeof shot.value.screenshot_sha256 === 'string' &&
      /^[0-9a-f]{64}$/.test(shot.value.screenshot_sha256) && shot.value.screenshot_bytes > 1000,
      `${shot.value.screenshot_bytes} ${shot.value.screenshot_sha256}`);

    const status = await request(running.origin, running.token, '/status');
    check('service status is task-bound', status.value.open === true && status.value.task_id === taskId,
      JSON.stringify(status.value));

    const receiptFile = service.state.receipts;
    const lines = fs.existsSync(receiptFile) ? fs.readFileSync(receiptFile, 'utf8').trim().split(/\r?\n/).filter(Boolean) : [];
    check('local receipt log was written', lines.length >= 4 && lines.every(line => {
      try { const row = JSON.parse(line); return row.classification === 'client_control_receipt_not_vulnerability_evidence'; }
      catch { return false; }
    }), `${lines.length} lines`);

    const closed = await request(running.origin, running.token, '/close', {});
    check('service closes the container host', closed.status === 200 && closed.value.closed === true, JSON.stringify(closed.value));

    const report = {
      schema: 'bba-browser-isolation-service-v1', startedAt: STAMP, finishedAt: new Date().toISOString(),
      status: checks.every(row => row.passed) ? 'passed' : 'failed',
      task: { id: taskId, target_origin: task.target_origin, lane_mode: task.lane_mode },
      receipt_log: receiptFile,
      checks,
    };
    const reportPath = path.join(OUT, `report-${STAMP}.json`);
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
    console.log(`\n${report.status.toUpperCase()} ${checks.filter(row => row.passed).length}/${checks.length}`);
    console.log(`report: ${reportPath}`);
    process.exitCode = report.status === 'passed' ? 0 : 1;
  } catch (error) {
    console.error(error);
    check('task-bound service probe completed', false, error.message);
    fs.writeFileSync(path.join(OUT, `failed-${STAMP}.json`), JSON.stringify({ schema: 'bba-browser-isolation-service-v1', status: 'failed', error: error.message, checks }, null, 2));
    process.exitCode = 1;
  } finally {
    try { await service.close(); } catch {}
    try { await host.close(); } catch {}
    await new Promise(resolve => taskApi.close(resolve));
  }
}
main();
