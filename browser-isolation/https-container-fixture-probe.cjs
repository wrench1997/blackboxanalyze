'use strict';
// Local-only HTTPS experiment. No production admission or global trust changes.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { promisify } = require('node:util');
const { execFile } = require('node:child_process');
const { randomBytes } = require('node:crypto');
const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
const { generateLoopbackFixtureServerChain } = require('../desktop/loopback-mitm-cert.cjs');
const exec = promisify(execFile), ROOT = path.resolve(__dirname, '..');
const suffix = randomBytes(6).toString('hex'), names = {
  internal: `bba-https-in-${suffix}`, egress: `bba-https-out-${suffix}`,
  target: `bba-https-target-${suffix}`, proxy: `bba-https-proxy-${suffix}`,
  browser: `bba-https-browser-${suffix}`, untrusted: `bba-https-untrusted-${suffix}`,
  badproxy: `bba-https-badproxy-${suffix}`, badbrowser: `bba-https-badbrowser-${suffix}` };
const created = [], checks = [];
const docker = async args => (await exec('docker', args, { windowsHide: true, encoding: 'utf8', timeout: 30000, maxBuffer: 2 * 1024 * 1024 })).stdout.trim();
const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
async function main() {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-https-fixture-'));
  let error = null;
  try {
    const cert = await generateLoopbackFixtureServerChain({ hostname: 'bba-target' });
    const wrongCert = await generateLoopbackFixtureServerChain({ hostname: 'bba-target' });
    for (const [name, content] of [['key.pem', cert.keyPem], ['cert.pem', cert.certPem], ['ca.pem', cert.caPem]])
      fs.writeFileSync(path.join(work, name), content, { flag: 'wx' });
    fs.writeFileSync(path.join(work, 'wrong-ca.pem'), wrongCert.caPem, { flag: 'wx' });
    for (const [key, internal] of [['internal', true], ['egress', false]]) {
      await docker(['network', 'create', ...(internal ? ['--internal'] : []), names[key]]); created.push(['network', names[key]]);
    }
    await docker(['run', '-d', '--rm', '--name', names.target, '--network', names.egress, '--network-alias', 'bba-target',
      '-e', 'PORT=8443', '-e', 'TLS_CERT=/cert/cert.pem', '-e', 'TLS_KEY=/cert/key.pem',
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, '-v', `${work}:/cert:ro`, 'node:22-bookworm-slim', 'node', '/app/target.cjs']);
    created.push(['container', names.target]);
    const pin = await docker(['inspect', names.target, '--format', '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}']);
    const scope = buildPassiveWebScope({ targetUrl: 'https://bba-target:8443/', authorizationReference: 'LOCAL-HTTPS-FIXTURE', dnsPins: [pin], allowPrivateNetwork: true });
    scope.excluded_path_prefixes = ['/private'];
    await docker(['run', '-d', '--rm', '--name', names.proxy, '--network', names.internal, '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(scope)}`,
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, '-v', `${path.join(ROOT, 'desktop')}:/desktop:ro`, '-v', `${path.join(work, 'ca.pem')}:/cert/ca.pem:ro`,
      'node:22-bookworm-slim', 'node', '/app/https-fixture-proxy.cjs']);
    created.push(['container', names.proxy]); await docker(['network', 'connect', names.egress, names.proxy]);
    let ready = null;
    for (let i = 0; i < 50 && !ready; i++) {
      const logs = await docker(['logs', names.proxy]);
      try { ready = JSON.parse(logs.split(/\r?\n/).find(line => line.startsWith('{')) || 'null'); } catch {}
      if (!ready) await new Promise(resolve => setTimeout(resolve, 100));
    }
    if (!ready?.ready || !/^[A-Za-z0-9+/]{43}=$/.test(ready.spki)) throw Error('fixture_proxy_not_ready');
    async function browser(name, trusted, proxyName = names.proxy, trustedSpki = ready.spki) {
      await docker(['run', '-d', '--rm', '--name', name, '--network', names.internal,
        '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, 'bba-chromium-isolation:20261106',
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
    const beforeRequests = await targetCount();
    const statuses = JSON.parse(await docker(['exec', names.browser, 'node', '/app/https-fixture-check.cjs']));
    const afterRequests = await targetCount();
    check('HTTPS proxy permits in-scope and rejects excluded path', statuses.allowed === 200 && statuses.excluded === 403 && afterRequests - beforeRequests === 2,
      { ...statuses, target_counter_delta: afterRequests - beforeRequests });
    await docker(['run', '-d', '--rm', '--name', names.badproxy, '--network', names.internal, '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(scope)}`,
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, '-v', `${path.join(ROOT, 'desktop')}:/desktop:ro`,
      '-v', `${path.join(work, 'wrong-ca.pem')}:/cert/ca.pem:ro`, 'node:22-bookworm-slim', 'node', '/app/https-fixture-proxy.cjs']);
    created.push(['container', names.badproxy]); await docker(['network', 'connect', names.egress, names.badproxy]);
    let badReady = null;
    for (let i = 0; i < 50 && !badReady; i++) {
      const logs = await docker(['logs', names.badproxy]);
      try { badReady = JSON.parse(logs.split(/\r?\n/).find(line => line.startsWith('{')) || 'null'); } catch {}
      if (!badReady) await new Promise(resolve => setTimeout(resolve, 100));
    }
    if (!badReady?.ready || !/^[A-Za-z0-9+/]{43}=$/.test(badReady.spki)) throw Error('bad_fixture_proxy_not_ready');
    await browser(names.badbrowser, true, names.badproxy, badReady.spki);
    const beforeWrongCa = await targetCount(), wrongCaPage = await navigate(names.badbrowser), afterWrongCa = await targetCount();
    check('proxy rejects upstream certificate signed by another CA', wrongCaPage.title !== 'Container isolation fixture' && afterWrongCa - beforeWrongCa === 1,
      { title: wrongCaPage.title, target_counter_delta: afterWrongCa - beforeWrongCa });
  } catch (e) { error = String(e.message || 'fixture_failed').slice(0, 150); check('fixture completed', false, { error }); }
  finally {
    for (const [kind, name] of created.reverse()) { try { await docker(kind === 'container' ? ['rm', '-f', name] : ['network', 'rm', name]); } catch {} }
    for (const name of ['key.pem', 'cert.pem', 'ca.pem', 'wrong-ca.pem']) { try { fs.unlinkSync(path.join(work, name)); } catch {} }
  }
  const out = path.join(ROOT, 'research/browser_isolation_https_20261106'); fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `report-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-container-https-fixture-v1', status: checks.length && checks.every(row => row.passed) && !error ? 'passed' : 'failed', checks, error,
    boundary: 'Local test only; ephemeral browser key exception, local fixture CA, process-local budget. Not production scope, trusted upstream Internet, or vulnerability evidence.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(() => { console.error('fixture_start_failed'); process.exitCode = 1; });
