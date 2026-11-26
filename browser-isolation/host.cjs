'use strict';
/**
 * Container-hosted browser controller.
 *
 * The browser is on an internal network only. The proxy is the only container
 * that also joins an egress network, and it forwards only the configured
 * target. The control channel is `docker exec` + the container-local DevTools
 * endpoint, so no CDP port is exposed to the isolated browser's network.
 */
const fs = require('node:fs');
const path = require('node:path');
const { execFile, execFileSync } = require('node:child_process');
const { promisify } = require('node:util');
const { createHash } = require('node:crypto');
const { isDeepStrictEqual } = require('node:util');
const { decideExternalAutomation } = require('./attestation.cjs');

const IMAGE = process.env.BBA_ISOLATION_IMAGE || 'bba-chromium-isolation:20261106';
const SLEEP = ms => new Promise(resolve => setTimeout(resolve, ms));
const execFileAsync = promisify(execFile);

function docker(args) {
  return execFileSync('docker', args, { encoding: 'utf8', windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] }).trim();
}
async function dockerAsync(args) {
  const result = await execFileAsync('docker', args, { encoding: 'utf8', windowsHide: true, maxBuffer: 4 * 1024 * 1024, timeout: 30000 });
  return result.stdout.trim();
}
function quiet(args) {
  try { execFileSync('docker', args, { windowsHide: true, stdio: 'ignore' }); } catch {}
}

function guardedFixtureNavigationBudget({ binding, scope, currentGuard, targetOrigin = 'http://bba-target:8080' }) {
  if (!binding || typeof binding.taskId !== 'string' || !/^[0-9a-f-]{36}$/i.test(binding.taskId) ||
      typeof binding.consume !== 'function' || typeof binding.readTask !== 'function' || typeof currentGuard !== 'function' ||
      !['http://bba-target:8080', 'https://bba-target:8443'].includes(targetOrigin))
    throw Error('fixture_navigation_budget_configuration_invalid');
  const { validatePassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
  const expected = validatePassiveWebScope(scope);
  const check = async guard => {
    if (!guard?.healthy || currentGuard() !== guard) throw Error('fixture_navigation_guard_unavailable');
    const task = await binding.readTask();
    if (!guard.healthy || currentGuard() !== guard || task?.id !== binding.taskId || task.status !== 'created' ||
        !['website_only', 'joined'].includes(task.lane_mode) || task.target_origin !== targetOrigin ||
        !isDeepStrictEqual(validatePassiveWebScope(task.config?.scope_contract), expected)) throw Error('fixture_navigation_task_changed');
  };
  return async id => {
    const guard = currentGuard(); await check(guard);
    const receipt = await binding.consume(id);
    await check(guard);
    return receipt;
  };
}

class IsolatedBrowserHost {
  constructor({ attestation, workspace, targetHost = 'bba-target', targetPort = 8080,
    targetUdpPort = 9999, mode = 'fixture', fixtureScopedHttp = false, fixtureBudgetSetup = null, fixtureLiveObserver = false, fixtureNavigationDepth = false, fixtureNavigationBudgetSetup = null,
    ignoreCertificateErrors = false } = {}) {
    this.attestation = attestation;
    this.workspace = workspace || path.join(process.cwd(), 'research/browser_isolation_host_actions');
    this.targetHost = targetHost;
    this.targetPort = targetPort;
    this.targetUdpPort = targetUdpPort;
    this.mode = mode;
    this.fixtureScopedHttp = fixtureScopedHttp === true;
    if (fixtureBudgetSetup !== null && (!this.fixtureScopedHttp || typeof fixtureBudgetSetup !== 'function'))
      throw new Error('fixture_budget_setup_invalid');
    this.fixtureBudgetSetup = fixtureBudgetSetup;
    if (fixtureLiveObserver && (!this.fixtureScopedHttp || typeof fixtureBudgetSetup !== 'function'))
      throw new Error('fixture_observer_configuration_invalid');
    this.fixtureLiveObserver = fixtureLiveObserver === true;
    if (fixtureNavigationDepth && (!this.fixtureScopedHttp || typeof fixtureBudgetSetup !== 'function'))
      throw new Error('fixture_navigation_configuration_invalid');
    this.fixtureNavigationDepth = fixtureNavigationDepth === true;
    if (fixtureNavigationBudgetSetup !== null && (!this.fixtureNavigationDepth || typeof fixtureNavigationBudgetSetup !== 'function'))
      throw new Error('fixture_navigation_budget_configuration_invalid');
    this.fixtureNavigationBudgetSetup = fixtureNavigationBudgetSetup;
    this.fixtureNavigationGuard = null;
    this.fixtureNavigationConsume = null;
    this.closing = null;
    this.fixtureObserver = null;
    this.fixtureBudgetRelay = null;
    this.fixtureScope = null;
    // Only an explicit test caller may opt into the legacy TLS probe. An
    // inherited environment variable must never weaken a desktop session.
    this.ignoreCertificateErrors = ignoreCertificateErrors === true;
    this.targetOrigin = null;
    this.suffix = `${process.pid}-${Date.now().toString(36)}`;
    this.names = {
      internal: `bba-host-internal-${this.suffix}`,
      egress: `bba-host-egress-${this.suffix}`,
      target: `bba-host-target-${this.suffix}`,
      proxy: `bba-host-proxy-${this.suffix}`,
      browser: `bba-host-browser-${this.suffix}`,
    };
    this.created = [];
    this.started = false;
    this.targetUdpHostPort = null;
  }

  configure(url) {
    let parsed;
    try { parsed = new URL(url); } catch { throw new Error('browser_host_target_invalid'); }
    if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password || parsed.hash) {
      throw new Error('browser_host_target_invalid');
    }
    const fixture = parsed.hostname === 'bba-target' && Number(parsed.port || 80) === 8080 && parsed.protocol === 'http:';
    this.mode = fixture ? 'fixture' : 'external';
    this.targetHost = parsed.hostname;
    this.targetPort = Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80));
    this.targetOrigin = parsed.origin;
    return this;
  }

  async start(options = {}) {
    if (this.started) {
      if (options.url && this.targetOrigin && new URL(options.url).origin !== this.targetOrigin) {
        throw new Error('browser_host_target_mismatch');
      }
      return this;
    }
    if (this.created.length || this.fixtureBudgetRelay || this.fixtureObserver || this.fixtureNavigationGuard || this.closing) throw new Error('browser_host_cleanup_required');
    if (options.url) this.configure(options.url);
    if (this.fixtureScopedHttp && (this.mode !== 'fixture' || this.targetHost !== 'bba-target' || this.targetPort !== 8080 ||
        (this.targetOrigin && this.targetOrigin !== 'http://bba-target:8080')))
      throw new Error('fixture_scope_requires_local_fixture');
    fs.mkdirSync(this.workspace, { recursive: true });
    docker(['network', 'create', '--internal', this.names.internal]);
    this.created.push({ type: 'network', name: this.names.internal });
    docker(['network', 'create', this.names.egress]);
    this.created.push({ type: 'network', name: this.names.egress });

    if (this.mode === 'fixture') {
      // The target is external-like: it is only on the egress network, so the
      // browser cannot route to it directly; only the proxy can.
      docker(['run', '-d', '--rm', '--name', this.names.target, '--network', this.names.egress,
        '--network-alias', this.targetHost, '-e', 'PORT=' + this.targetPort,
        '-e', 'UDP_PORT=' + this.targetUdpPort,
        '-p', `127.0.0.1::${this.targetUdpPort}/udp`,
        '-v', `${path.join(__dirname)}:/app:ro`, 'node:22-bookworm-slim', 'node', '/app/target.cjs']);
      this.created.push({ type: 'container', name: this.names.target });
    }

    const scopeArgs = [];
    let fixtureConsumeScope = null;
    if (this.fixtureScopedHttp) {
      const address = docker(['inspect', this.names.target, '--format', '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}']);
      const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
      const scope = buildPassiveWebScope({ targetUrl: 'http://bba-target:8080/', authorizationReference: 'LOCAL-CONTAINER-FIXTURE',
        dnsPins: [address], allowPrivateNetwork: true });
      scope.excluded_path_prefixes = ['/private']; scope.max_requests = 20;
      this.fixtureScope = scope;
      if (this.fixtureBudgetSetup) {
        fixtureConsumeScope = await this.fixtureBudgetSetup(scope);
        if (typeof fixtureConsumeScope !== 'function') throw new Error('fixture_budget_setup_invalid');
        if (this.fixtureNavigationDepth) {
          const consume = fixtureConsumeScope;
          fixtureConsumeScope = async id => {
            const guard = this.fixtureNavigationGuard;
            if (!guard?.healthy) throw Error('fixture_navigation_guard_unavailable');
            const receipt = await consume(id);
            if (this.fixtureNavigationGuard !== guard || !guard.healthy) throw Error('fixture_navigation_guard_unavailable');
            return receipt;
          };
        }
        scopeArgs.push('-e', 'BBA_EXPERIMENTAL_BUDGET_SOCKET=/tmp/bba-fixture-budget.sock');
      }
      scopeArgs.push('-e', `BBA_EXPERIMENTAL_HTTP_SCOPE=${JSON.stringify(scope)}`,
        '-v', `${path.join(__dirname, '../desktop/authorized-web-scope.cjs')}:/desktop/authorized-web-scope.cjs:ro`);
    }
    docker(['run', '-d', '--rm', '--name', this.names.proxy, '--network', this.names.internal,
      '--add-host', 'host.docker.internal:host-gateway',
      '-e', 'TARGET_HOST=' + this.targetHost, '-e', 'TARGET_PORT=' + this.targetPort,
      '-e', 'TARGET_SCHEME=' + new URL(this.targetOrigin || 'http://bba-target:8080').protocol.slice(0, -1),
      ...scopeArgs,
      '-v', `${path.join(__dirname)}:/app:ro`, 'node:22-bookworm-slim', 'node', '/app/proxy.cjs']);
    this.created.push({ type: 'container', name: this.names.proxy });
    docker(['network', 'connect', this.names.egress, this.names.proxy]);
    if (fixtureConsumeScope) {
      const { startFixtureBudgetRelay } = require('./scope-budget-host.cjs');
      this.fixtureBudgetRelay = await startFixtureBudgetRelay(this.names.proxy, fixtureConsumeScope);
    }

    const browserArgs = ['--headless=new', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
      '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=9222',
      '--user-data-dir=/tmp/bba-profile', '--proxy-server=http://' + this.names.proxy + ':3128',
      '--proxy-bypass-list=<-loopback>'];
    if (this.ignoreCertificateErrors) browserArgs.push('--ignore-certificate-errors');
    browserArgs.push('about:blank');
    docker(['run', '-d', '--rm', '--name', this.names.browser, '--network', this.names.internal,
      '-v', `${path.join(__dirname)}:/app:ro`, ...(this.fixtureScopedHttp ? ['-v', `${path.join(__dirname, '../desktop/authorized-web-scope.cjs')}:/desktop/authorized-web-scope.cjs:ro`] : []), IMAGE, ...browserArgs]);
    this.created.push({ type: 'container', name: this.names.browser });

    for (let attempt = 0; attempt < 100; attempt += 1) {
      let ready = false;
      try {
        docker(['exec', this.names.browser, 'node', '-e',
          "fetch('http://127.0.0.1:9222/json/version').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"]);
        ready = true;
      } catch { await SLEEP(200); }
      if (ready) {
        this.started = true;
        if (this.mode === 'fixture') {
          const ports = docker(['port', this.names.target, `${this.targetUdpPort}/udp`]);
          const match = /:(\d+)$/.exec(ports);
          this.targetUdpHostPort = match ? Number(match[1]) : null;
        }
        if (this.fixtureLiveObserver) {
          const { startFixtureLiveObserver } = require('./source-live-host.cjs');
          this.fixtureObserver = await startFixtureLiveObserver(this.names.browser, this.fixtureScope);
        }
        if (this.fixtureNavigationDepth) {
          const { startFixtureNavigationGuard } = require('./navigation-depth-fixture-host.cjs');
          const binding = this.fixtureNavigationBudgetSetup ? await this.fixtureNavigationBudgetSetup(this.fixtureScope) : null;
          const consumeNavigation = binding ? guardedFixtureNavigationBudget({ binding, scope: this.fixtureScope, currentGuard: () => this.fixtureNavigationGuard }) : null;
          if (this.fixtureNavigationBudgetSetup && !consumeNavigation) throw Error('fixture_navigation_budget_configuration_invalid');
          this.fixtureNavigationConsume = consumeNavigation;
          this.fixtureNavigationGuard = await startFixtureNavigationGuard(this.names.browser, this.fixtureScope.max_depth,
            () => { void this.close().catch(() => {}); }, { consumeNavigation, scopeId: this.fixtureScope.scope_id });
        }
        return this;
      }
    }
    throw new Error('browser_host_start_timeout');
  }

  async open(url) {
    if (this.targetOrigin && new URL(url).origin !== this.targetOrigin) throw new Error('browser_host_target_mismatch');
    const decision = decideExternalAutomation({ origin: url, attestation: this.attestation, host: 'container_chromium' });
    if (!decision.allowed) {
      const error = new Error(decision.code || 'browser_host_open_denied');
      error.decision = decision;
      throw error;
    }
    // Admission precedes all container/network creation and navigation.
    if (!this.started) await this.start({ url });
    return this.act({ type: 'navigate', url });
  }

  async act(action) {
    if (!this.started) throw new Error('browser_host_not_started');
    const payload = JSON.stringify(action);
    // Keep the event loop available for task-budget reservations while the
    // browser navigation waits on the proxy.
    let output;
    try { output = await dockerAsync(['exec', '-e', `BBA_ACTION=${payload}`, this.names.browser, 'node', '/app/control-container.cjs']); }
    catch (error) {
      if (error?.code === 1 && !error.killed && String(error.stderr || '').trim() === 'action_selector_not_found')
        throw new Error('browser_action_target_not_found');
      throw error;
    }
    let result;
    try { result = JSON.parse(output); } catch { throw new Error('browser_action_receipt_invalid'); }
    if (action.type === 'screenshot') {
      const file = path.join(this.workspace, `action-${Date.now()}.png`);
      await dockerAsync(['cp', `${this.names.browser}:/tmp/bba-action.png`, file]);
      if (!fs.existsSync(file)) throw new Error('browser_screenshot_missing');
      result.screenshot = file;
      result.screenshot_sha256 = createHash('sha256').update(fs.readFileSync(file)).digest('hex');
      result.screenshot_bytes = fs.statSync(file).size;
    }
    return result;
  }

  async snapshot() { return this.act({ type: 'snapshot' }); }
  async screenshot() { return this.act({ type: 'screenshot' }); }

  async captureFixture(profile) {
    if (!this.started || !this.fixtureScopedHttp || !this.fixtureScope || this.fixtureBudgetRelay?.healthy !== true ||
        this.targetOrigin !== 'http://bba-target:8080' || !['single', 'multi', 'current'].includes(profile))
      throw new Error('browser_fixture_capture_unavailable');
    if (profile === 'current') {
      if (this.fixtureObserver?.healthy !== true) throw new Error('browser_fixture_observer_unavailable');
      return this.fixtureObserver.snapshot();
    }
    const multi = profile === 'multi';
    const output = await dockerAsync(['exec', ...(multi ? ['-e', 'BBA_SOURCE_TARGET=http://bba-target:8080/multi-fixture',
      '-e', `BBA_SOURCE_SCOPE=${JSON.stringify(this.fixtureScope)}`] : ['-e', `BBA_FIXTURE_PROFILE=${profile}`,
      '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(this.fixtureScope)}`]), this.names.browser, 'node',
      multi ? '/app/source-session-container.cjs' : '/app/source-fixture-container.cjs']);
    try {
      const value = JSON.parse(output);
      if (!multi) return value;
      if (value.page_path !== '/multi-fixture' || value.coverage !== 'partial' || !Array.isArray(value.inline) || value.inline.length !== 1)
        throw Error('invalid');
      return value;
    } catch { throw new Error('browser_fixture_capture_invalid'); }
  }

  async targetUdpCount() {
    if (this.mode !== 'fixture') throw new Error('browser_host_no_fixture_target');
    return JSON.parse(await dockerAsync(['exec', this.names.target, 'node', '-e',
      `fetch('http://127.0.0.1:${this.targetPort}/state').then(r=>r.text()).then(t=>process.stdout.write(t))`])).udp;
  }

  async browserRoutes() { return dockerAsync(['exec', this.names.browser, 'sh', '-c', 'ip route']); }

  async proxyState() {
    return JSON.parse(await dockerAsync(['exec', this.names.proxy, 'node', '-e',
      "fetch('http://127.0.0.1:3128/__state').then(r=>r.text()).then(t=>process.stdout.write(t))"]));
  }

  // Stop navigations immediately without tearing the browser down. Used when a
  // task is cancelled but the browser is still alive: close() removes the
  // browser first, which is correct for teardown but too slow for a cancel.
  async revoke(reason) {
    if (!this.fixtureNavigationGuard) return { revoked: false, reason: 'no_navigation_guard' };
    await this.fixtureNavigationGuard.revoke(reason);
    return { revoked: true, reason };
  }

  close() {
    if (!this.closing) this.closing = this.closeOwned().finally(() => { this.closing = null; });
    return this.closing;
  }

  async closeOwned() {
    let relayFailed = false;
    if (this.fixtureNavigationGuard) {
      // Remove the browser first: disabling CDP while Chromium still runs
      // would reopen an unguarded navigation window.
      quiet(['rm', '-f', this.names.browser]);
      let remaining;
      try { remaining = new Set(docker(['ps', '-a', '--format', '{{.Names}}']).split(/\r?\n/)); }
      catch { throw Error('browser_cleanup_failed'); }
      if (remaining.has(this.names.browser)) throw Error('browser_cleanup_failed');
      try { await this.fixtureNavigationGuard.close(); this.fixtureNavigationGuard = null; }
      catch { relayFailed = true; }
    }
    if (this.fixtureObserver) {
      try { await this.fixtureObserver.close(); this.fixtureObserver = null; }
      catch { relayFailed = true; }
    }
    if (this.fixtureBudgetRelay) {
      try { await this.fixtureBudgetRelay.close(); this.fixtureBudgetRelay = null; }
      catch { relayFailed = true; }
    }
    for (const item of [...this.created].reverse()) {
      if (item.type === 'container') quiet(['rm', '-f', item.name]);
      if (item.type === 'network') quiet(['network', 'rm', item.name]);
    }
    this.started = false;
    this.fixtureScope = null;
    this.fixtureNavigationConsume = null;
    if (this.created.length) {
      // Removal can fail (including while Docker is unavailable). Only forget
      // resources after querying the daemon, otherwise a later session could
      // start while an old browser or proxy is still alive.
      try {
        const containers = new Set(docker(['ps', '-a', '--format', '{{.Names}}']).split(/\r?\n/));
        const networks = new Set(docker(['network', 'ls', '--format', '{{.Name}}']).split(/\r?\n/));
        this.created = this.created.filter(item => (item.type === 'container' ? containers : networks).has(item.name));
      } catch { throw new Error('browser_host_cleanup_unverified'); }
    }
    if (relayFailed || this.created.length) throw new Error('browser_host_cleanup_unverified');
  }
}

module.exports = { IsolatedBrowserHost, IMAGE, guardedFixtureNavigationBudget };
