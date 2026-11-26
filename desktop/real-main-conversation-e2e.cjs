'use strict';
// Isolated real product main process + renderer + DSH; loopback model is deterministic.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const { spawn } = require('node:child_process');
const { stageManagedProfile } = require('./dsh-managed-profile.cjs');

(async () => {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-main-dsh-'));
  const project = path.resolve(__dirname, '..');
  const profileDir = fs.mkdtempSync(path.join(os.homedir(), '.dsh', 'profiles', 'bba-main-fixture-'));
  const plugin = path.join(profileDir, 'node_modules', 'dsh-plugin-bba-audit');
  fs.mkdirSync(plugin, { recursive: true });
  for (const file of ['package.json', 'index.js']) fs.copyFileSync(path.join(project, 'dsh-plugin-bba', file), path.join(plugin, file), fs.constants.COPYFILE_EXCL);
  fs.writeFileSync(path.join(profileDir, 'package.json'), JSON.stringify({ name: path.basename(profileDir), private: true, type: 'module', dependencies: { 'dsh-plugin-bba-audit': 'file:./node_modules/dsh-plugin-bba-audit' }, dsh: { profile: { bundles: ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-sdk-app'] } } }));
  fs.writeFileSync(path.join(profileDir, 'cordis.yml'), '[]\n');
  let modelRequests = 0;
  const model = http.createServer((req, res) => {
    modelRequests++;
    let body = ''; req.on('data', chunk => { body += chunk; }); req.on('end', () => {
      const afterTool = JSON.parse(body || '{}').messages?.some(item => item.role === 'tool');
      const chunk = (delta, finish = null) => `data: ${JSON.stringify({ id: 'fixture', object: 'chat.completion.chunk', created: 1, model: 'fixture-model', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(chunk({ role: 'assistant', content: '' }));
      if (afterTool) res.write(chunk({ content: '测试回答已完成。' }));
      else res.write(chunk({ tool_calls: [{ index: 0, id: 'fixture-call', type: 'function', function: { name: 'bba_page_observations', arguments: '{}' } }] }));
      res.end(chunk({}, afterTool ? 'stop' : 'tool_calls') + 'data: [DONE]\n\n');
    });
  });
  await new Promise(resolve => model.listen(0, '127.0.0.1', resolve));
  fs.writeFileSync(path.join(profileDir, 'cordis.patch.yml'), `- insert:\n    - id: bba-audit\n      name: dsh-plugin-bba-audit\n- id: llm-pi-ai\n  name: "@deepseek-ai/dsh-llm-pi-ai"\n  config:\n    providers:\n      bba-local:\n        displayName: bba-local\n        api: openai-completions\n        apiKeyEnv: BBA_LOCAL_API_KEY\n        baseURL: http://127.0.0.1:${model.address().port}/v1\n        models:\n          - id: fixture-model\n            name: fixture-model\n            contextWindow: 128000\n            input:\n              - text\n`);
  const managed = stageManagedProfile(path.dirname(profileDir), path.basename(profileDir), path.join(project, 'dsh-plugin-bba'));
  const env = { ...process.env, BBA_DESKTOP_E2E: '1', BBA_SIMPLE_UI: '1', BBA_SMOKE_NO_SCREENSHOTS: '1', BBA_SMOKE_OFFLINE_BACKEND: '1', BBA_DESKTOP_TEST_USER_DATA_DIR: path.join(temp, 'user-data'), BBA_SMOKE_EVIDENCE_DIR: path.join(temp, 'evidence'), BBA_DSH_PROFILE: managed.profile, BBA_DSH_MODEL: 'fixture-model', BBA_LOCAL_API_KEY: 'fixture', BBA_DEEPSEEK_PROVIDER: '', BBA_TASK_API_ORIGIN: `http://127.0.0.1:${model.address().port}` };
  delete env.ELECTRON_RUN_AS_NODE;
  delete env.BBA_AUDIT_API;
  try {
    const child = spawn(require('electron'), [__dirname, '--smoke', '--smoke-real-conversation'], { cwd: temp, env, windowsHide: true, stdio: 'inherit' });
    const code = await new Promise((resolve, reject) => { child.once('error', reject); child.once('exit', resolve); });
    const result = JSON.parse(fs.readFileSync(path.join(temp, 'evidence', 'real-conversation-smoke.json'), 'utf8'));
    if (code !== 0 || result.status !== 'passed' || modelRequests < 2) throw Error(`real_main_smoke_failed:${JSON.stringify({ ...result, model_requests: modelRequests })}`);
    fs.writeFileSync(path.join(temp, 'evidence', 'model-roundtrip.json'), JSON.stringify({ requests: modelRequests }));
    console.log(`real main conversation verification passed: ${temp}`);
  } finally {
    model.closeAllConnections();
    await new Promise(resolve => model.close(resolve));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
