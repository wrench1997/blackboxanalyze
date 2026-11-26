'use strict';
// Verifies mid-turn `steer` (next-step) and `followup` (next-turn) against a real DSH runtime
// via `dsh-plugin-bba`'s loopback `/agent/steer` endpoint using an isolated mock LLM server.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { createDshBridge, resolveDsh } = require('./dsh-bridge.cjs');
const { createKernelBridge } = require('./kernel-bridge.cjs');
const { stageManagedProfile } = require('./dsh-managed-profile.cjs');

function postJson(url, token, body) {
  return new Promise((resolve, reject) => {
    const target = new URL(url);
    const payload = JSON.stringify(body);
    const req = http.request({
      hostname: target.hostname,
      port: target.port,
      path: target.pathname,
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        authorization: 'Bearer ' + token,
        'content-length': Buffer.byteLength(payload),
      },
    }, res => {
      let raw = '';
      res.setEncoding('utf8');
      res.on('data', chunk => { raw += chunk; });
      res.on('end', () => {
        try { resolve({ status: res.statusCode, body: JSON.parse(raw) }); }
        catch (err) { reject(err); }
      });
    });
    req.setTimeout(5000, () => req.destroy(new Error('timeout')));
    req.on('error', reject);
    req.end(payload);
  });
}

test('real DSH supports mid-turn steer (next-step) and queued followup (next-turn)', { timeout: 90000 }, async t => {
  if (!resolveDsh(null)) return t.skip('DSH runtime unavailable');
  const root = path.resolve(__dirname, '..');
  const profileDir = fs.mkdtempSync(path.join(os.homedir(), '.dsh', 'profiles', 'bba-steer-fixture-'));
  const pluginDir = path.join(profileDir, 'node_modules', 'dsh-plugin-bba-audit');
  fs.mkdirSync(pluginDir, { recursive: true });
  for (const file of ['package.json', 'index.js']) {
    fs.copyFileSync(path.join(root, 'dsh-plugin-bba', file), path.join(pluginDir, file));
  }
  fs.writeFileSync(path.join(profileDir, 'package.json'), JSON.stringify({
    name: path.basename(profileDir),
    private: true,
    type: 'module',
    dependencies: { 'dsh-plugin-bba-audit': 'file:./node_modules/dsh-plugin-bba-audit' },
    dsh: { profile: { bundles: ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-sdk-app'] } },
  }));
  fs.writeFileSync(path.join(profileDir, 'cordis.yml'), '[]\n');

  const requestBodies = [];
  let releaseDelayedResponse = null;
  let holdNextRequest = false;
  let onHeldRequestArrived = null;

  const model = http.createServer((req, res) => {
    let raw = '';
    req.on('data', chunk => { raw += chunk; });
    req.on('end', async () => {
      const parsed = JSON.parse(raw || '{}');
      requestBodies.push(parsed);
      const stepIndex = requestBodies.length;
      const chunk = (delta, finish = null) =>
        `data: ${JSON.stringify({ id: `s-${stepIndex}`, object: 'chat.completion.chunk', created: 1, model: 'fake-tool-model', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;

      if (holdNextRequest) {
        holdNextRequest = false;
        await new Promise(resolve => {
          releaseDelayedResponse = resolve;
          if (onHeldRequestArrived) {
            const cb = onHeldRequestArrived;
            onHeldRequestArrived = null;
            cb();
          }
        });
      }

      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(chunk({ role: 'assistant', content: '' }));
      res.write(chunk({ content: `reply-${stepIndex}` }));
      res.end(chunk({}, 'stop') + 'data: [DONE]\n\n');
    });
  });
  await new Promise(resolve => model.listen(0, '127.0.0.1', resolve));

  fs.writeFileSync(path.join(profileDir, 'cordis.patch.yml'), `- insert:\n    - id: bba-audit\n      name: dsh-plugin-bba-audit\n- id: llm-pi-ai\n  name: "@deepseek-ai/dsh-llm-pi-ai"\n  config:\n    providers:\n      bba-local:\n        displayName: bba-local\n        api: openai-completions\n        apiKeyEnv: BBA_LOCAL_API_KEY\n        baseURL: http://127.0.0.1:${model.address().port}/v1\n        models:\n          - id: fake-tool-model\n            name: fake-tool-model\n            contextWindow: 128000\n            input:\n              - text\n`);

  const managed = stageManagedProfile(path.dirname(profileDir), path.basename(profileDir), path.join(root, 'dsh-plugin-bba'));
  const kernel = createKernelBridge({ timeoutMs: 1000, handlers: { 'task-current': async () => ({ task_id: null }) } });
  const events = [];
  let commandService = null;
  let bridge = null;

  try {
    await kernel.start();
    bridge = createDshBridge({
      cwd: root,
      profile: managed.profile,
      provider: 'bba-local',
      model: 'fake-tool-model',
      env: { ...kernel.env(), BBA_LOCAL_API_KEY: 'fixture', BBA_DEEPSEEK_PROVIDER: '' },
      timeoutMs: 45000,
    });
    bridge.onEvent(event => {
      events.push(event);
      if (event.type === 'bridge/stderr' && typeof event.text === 'string') {
        const m = /^\[bba-plugin\] command service: url=(http:\/\/127\.0\.0\.1:\d+) token=([a-f0-9]+)$/m.exec(event.text.trim());
        if (m) commandService = { url: m[1], token: m[2] };
      }
    });
    await bridge.start();
    const csDeadline = Date.now() + 10000;
    while (!commandService && Date.now() < csDeadline) {
      await new Promise(r => setTimeout(r, 50));
    }
    assert.ok(commandService, 'command service URL/token must be announced on stderr');

    // 1. Test `steer` (next-step): inject mid-turn while step 1 LLM request is in-flight.
    const steerSession = `steer-${randomUUID()}`;
    holdNextRequest = true;
    const step1Arrived = new Promise(resolve => { onHeldRequestArrived = resolve; });
    await bridge.prompt(steerSession, 'initial turn prompt');
    await step1Arrived;

    const steerReply = await postJson(`${commandService.url}/agent/steer`, commandService.token, {
      session_id: steerSession,
      text: '[STEER-MIDTURN]',
      mode: 'steer',
    });
    assert.equal(steerReply.status, 200);
    assert.equal(steerReply.body.delivered, true);
    assert.equal(steerReply.body.mode, 'steer');

    releaseDelayedResponse();
    const steerDeadline = Date.now() + 20000;
    while (!events.some(e => e.type === 'turn/end' && e.sessionId === steerSession)) {
      assert.ok(Date.now() < steerDeadline, 'steer turn did not end');
      await new Promise(r => setTimeout(r, 50));
    }

    const steerTurnStarts = events.filter(e => e.type === 'turn/start' && e.sessionId === steerSession);
    assert.equal(steerTurnStarts.length, 1, 'steer must execute inside the SAME turn (1 turn/start)');
    assert.ok(requestBodies.length >= 2, 'steer must trigger a second step inside the active turn');
    assert.match(JSON.stringify(requestBodies[1].messages), /\[STEER-MIDTURN\]/,
      'step 2 inside the same turn must see the steered message');

    // 2. Test `followup` (next-turn): inject mid-turn while turn 1 is in-flight; must wait for turn 1 to end.
    const countBeforeFollowup = requestBodies.length;
    const followupSession = `followup-${randomUUID()}`;
    holdNextRequest = true;
    const followupStep1Arrived = new Promise(resolve => { onHeldRequestArrived = resolve; });
    await bridge.prompt(followupSession, 'turn one prompt');
    await followupStep1Arrived;

    const followupReply = await postJson(`${commandService.url}/agent/steer`, commandService.token, {
      session_id: followupSession,
      text: '[FOLLOWUP-NEXTTURN]',
      mode: 'followup',
    });
    assert.equal(followupReply.status, 200);
    assert.equal(followupReply.body.delivered, true);
    assert.equal(followupReply.body.mode, 'followup');

    releaseDelayedResponse();
    const followupDeadline = Date.now() + 20000;
    while (events.filter(e => e.type === 'turn/end' && e.sessionId === followupSession).length < 2) {
      assert.ok(Date.now() < followupDeadline, 'followup second turn did not finish');
      await new Promise(r => setTimeout(r, 50));
    }

    const followupTurnStarts = events.filter(e => e.type === 'turn/start' && e.sessionId === followupSession);
    assert.equal(followupTurnStarts.length, 2, 'followup must run in a separate subsequent turn (2 turn/start events)');
    assert.doesNotMatch(JSON.stringify(requestBodies[countBeforeFollowup].messages), /\[FOLLOWUP-NEXTTURN\]/,
      'turn 1 must not see followup message');
    assert.match(JSON.stringify(requestBodies[countBeforeFollowup + 1].messages), /\[FOLLOWUP-NEXTTURN\]/,
      'turn 2 must receive queued followup message');

    // 3. Test `/agent/queue` actions: queue two items during an active turn, delete one and promote the other via `steer`.
    const countBeforeQueue = requestBodies.length;
    const queueSession = `queue-${randomUUID()}`;
    holdNextRequest = true;
    const queueStep1Arrived = new Promise(resolve => { onHeldRequestArrived = resolve; });
    await bridge.prompt(queueSession, 'queue host turn prompt');
    await queueStep1Arrived;

    const qDelete = await postJson(`${commandService.url}/agent/steer`, commandService.token, {
      session_id: queueSession,
      text: '[QUEUE-DELETE-ME]',
      mode: 'followup',
    });
    const qSteer = await postJson(`${commandService.url}/agent/steer`, commandService.token, {
      session_id: queueSession,
      text: '[QUEUE-PROMOTE-ME]',
      mode: 'followup',
    });
    assert.equal(qDelete.body.delivered, true);
    assert.equal(qSteer.body.delivered, true);

    const removed = await postJson(`${commandService.url}/agent/queue`, commandService.token, {
      session_id: queueSession,
      item_id: qDelete.body.message_id,
      action: 'remove',
    });
    assert.equal(removed.body.ok, true);

    const promoted = await postJson(`${commandService.url}/agent/queue`, commandService.token, {
      session_id: queueSession,
      item_id: qSteer.body.message_id,
      action: 'steer',
    });
    assert.equal(promoted.body.ok, true);

    releaseDelayedResponse();
    const queueDeadline = Date.now() + 20000;
    while (!events.some(e => e.type === 'turn/end' && e.sessionId === queueSession)) {
      assert.ok(Date.now() < queueDeadline, 'queue session turn did not finish');
      await new Promise(r => setTimeout(r, 50));
    }
    const queueTurnStarts = events.filter(e => e.type === 'turn/start' && e.sessionId === queueSession);
    assert.equal(queueTurnStarts.length, 1, 'promoted queue item must run inside the SAME turn');
    assert.ok(requestBodies.length >= countBeforeQueue + 2, 'promoted queue item must trigger step 2');
    assert.match(JSON.stringify(requestBodies[countBeforeQueue + 1].messages), /\[QUEUE-PROMOTE-ME\]/);
    assert.doesNotMatch(JSON.stringify(requestBodies.slice(countBeforeQueue)), /\[QUEUE-DELETE-ME\]/);
  } finally {
    if (releaseDelayedResponse) releaseDelayedResponse();
    if (bridge) await bridge.close();
    await kernel.stop();
    model.closeAllConnections();
    await new Promise(resolve => model.close(resolve));
    fs.rmSync(profileDir, { recursive: true, force: true });
    fs.rmSync(managed.directory, { recursive: true, force: true });
  }
});
