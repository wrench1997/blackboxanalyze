'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const {
  createCustomizationsStore,
  parseSkillFrontmatter,
  estimateTokens,
} = require('./workbench-customizations.cjs');

function makeTempEnv() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-custom-test-'));
  const userDataDir = path.join(root, 'userData');
  const homeDir = path.join(root, 'home');
  const workspaceDir = path.join(root, 'workspace');
  fs.mkdirSync(userDataDir, { recursive: true });
  fs.mkdirSync(homeDir, { recursive: true });
  fs.mkdirSync(workspaceDir, { recursive: true });
  return { root, userDataDir, homeDir, workspaceDir };
}

test('parseSkillFrontmatter extracts name and description cleanly including YAML folded blocks', () => {
  const md = `---\nname: ida-decompile\ndescription: "Use IDA Pro MCP to inspect binaries"\n---\n# Body\nDetails here.`;
  const parsed = parseSkillFrontmatter(md, 'fallback');
  assert.equal(parsed.name, 'ida-decompile');
  assert.equal(parsed.description, 'Use IDA Pro MCP to inspect binaries');

  const folded = `---\nname: agy-customizations\ndescription: >-\n  Comprehensive guide for\n  customizations.\n---\n# Body`;
  const parsedFolded = parseSkillFrontmatter(folded, 'fallback');
  assert.equal(parsedFolded.name, 'agy-customizations');
  assert.equal(parsedFolded.description, 'Comprehensive guide for customizations.');
  assert.ok(estimateTokens('测试技能描述 hello world') > 0);
});

test('MCP CRUD persists state, exports mcp-servers.json, and validates inputs', () => {
  const env = makeTempEnv();
  const store = createCustomizationsStore({
    userDataDir: env.userDataDir,
    homeDir: env.homeDir,
    getWorkspacePath: () => env.workspaceDir,
  });

  const saved = store.saveMcpServer({
    name: 'ida-mcp',
    transport: 'streamable-http',
    url: 'http://127.0.0.1:13337/mcp',
    description: 'IDA Pro bridge',
  });
  assert.equal(saved.name, 'ida-mcp');
  assert.equal(saved.enabled, true);

  const exported = JSON.parse(fs.readFileSync(store.exportedMcpFile, 'utf8'));
  assert.equal(exported.mcpServers['ida-mcp'].url, 'http://127.0.0.1:13337/mcp');

  store.toggleMcpServer(saved.id, false);
  const exportedAfter = JSON.parse(fs.readFileSync(store.exportedMcpFile, 'utf8'));
  assert.equal(exportedAfter.mcpServers['ida-mcp'], undefined);

  assert.throws(() => store.saveMcpServer({ name: '', transport: 'stdio', command: 'node' }), /mcp_name_required/);
  assert.throws(() => store.saveMcpServer({ name: 'bad', transport: 'sse', url: 'ftp://bad' }), /mcp_url_invalid/);

  const del = store.deleteMcpServer(saved.id);
  assert.equal(del.deleted, true);
  assert.equal(store.listMcpServers().length, 0);
});

test('Skills discovery includes built-in pentest skills, scans Global/Workspace/Custom, and ignores AGY builtins', () => {
  const env = makeTempEnv();
  const globalSkillDir = path.join(env.homeDir, '.bba', 'skills', 'global-recon');
  const agyBuiltinDir = path.join(env.homeDir, '.gemini', 'antigravity', 'builtin', 'skills', 'agy-only');
  const wsSkillDir = path.join(env.workspaceDir, '.bba', 'skills', 'ws-audit');
  fs.mkdirSync(globalSkillDir, { recursive: true });
  fs.mkdirSync(agyBuiltinDir, { recursive: true });
  fs.mkdirSync(wsSkillDir, { recursive: true });
  fs.writeFileSync(path.join(globalSkillDir, 'SKILL.md'), '---\nname: global-recon\ndescription: Global recon skill\n---\nSteps...', 'utf8');
  fs.writeFileSync(path.join(agyBuiltinDir, 'SKILL.md'), '---\nname: agy-only\ndescription: Should not be loaded\n---\nSteps...', 'utf8');
  fs.writeFileSync(path.join(wsSkillDir, 'SKILL.md'), '---\nname: ws-audit\ndescription: Workspace audit skill\n---\nSteps...', 'utf8');

  const store = createCustomizationsStore({
    userDataDir: env.userDataDir,
    homeDir: env.homeDir,
    getWorkspacePath: () => env.workspaceDir,
  });

  const created = store.saveCustomSkill({
    name: 'apk-frida',
    description: 'Frida SSL pinning bypass workflow',
    content: '# APK Frida\nRun frida -U -f pkg',
  });
  assert.equal(created.id, 'Custom:apk-frida');

  const summary = store.getSummary();
  assert.ok(summary.skills.some(s => s.id === 'Builtin:web-recon-surface'));
  assert.ok(summary.skills.some(s => s.id === 'Builtin:bizlogic-idor-race'));
  assert.ok(!summary.skills.some(s => s.slug === 'agy-only'));
  assert.equal(summary.skills.filter(s => s.scope !== 'Builtin').length, 3);
  assert.ok(summary.budget.used > 0);
  assert.equal(summary.budget.limit, 20000);

  const builtinDetail = store.readSkillContent('Builtin:bizlogic-idor-race');
  assert.match(builtinDetail.content, /bba_logic_idor_check/);

  const detail = store.readSkillContent(created.id);
  assert.match(detail.content, /Frida SSL pinning bypass workflow/);

  store.toggleSkill(created.id, false);
  const afterToggle = store.listSkills().find(s => s.id === created.id);
  assert.equal(afterToggle.enabled, false);

  assert.throws(() => store.deleteCustomSkill('Global:global-recon'), /only_custom_skills_deletable/);
  const deleted = store.deleteCustomSkill(created.id);
  assert.equal(deleted.deleted, true);
});

test('RE plugins catalog, custom CRUD, live HTTP probe, and runtime context block work together', async () => {
  const env = makeTempEnv();
  const server = http.createServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ ok: true }));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;

  try {
    const store = createCustomizationsStore({
      userDataDir: env.userDataDir,
      homeDir: env.homeDir,
      getWorkspacePath: () => env.workspaceDir,
    });

    const initial = store.listRePlugins();
    assert.ok(initial.some(p => p.id === 'ida-pro-mcp'));
    assert.ok(initial.some(p => p.id === 'ghidra-mcp'));

    store.saveRePlugin({
      id: 'ida-pro-mcp',
      endpoint: `http://127.0.0.1:${port}/mcp`,
      enabled: true,
    });

    const detected = await store.detectRePlugin('ida-pro-mcp');
    assert.equal(detected.length, 1);
    assert.equal(detected[0].status.state, 'ready');

    const custom = store.saveRePlugin({
      name: 'Capstone Helper',
      category: '反汇编',
      command: 'python',
      description: 'Custom disassembler',
      enabled: true,
    });
    assert.equal(custom.builtin, false);

    const ctx = store.buildRuntimeContextBlock({ mode: 'ssh', alias: 'a800', remoteDir: '/data/re' });
    assert.match(ctx, /SSH Remote Host "a800"/);
    assert.match(ctx, /IDA Pro MCP/);
    assert.match(ctx, /Capstone Helper/);

    assert.throws(() => store.deleteRePlugin('ida-pro-mcp'), /cannot_delete_builtin_plugin/);
    assert.equal(store.deleteRePlugin(custom.id).deleted, true);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

test('Custom prompt persists, reports tokens in summary, and injects into runtime context only when enabled', () => {
  const env = makeTempEnv();
  const store = createCustomizationsStore({
    userDataDir: env.userDataDir,
    homeDir: env.homeDir,
    getWorkspacePath: () => env.workspaceDir,
  });

  assert.deepEqual(store.getCustomPrompt(), { enabled: false, content: '', tokens: 0 });
  assert.doesNotMatch(store.buildRuntimeContextBlock(), /\[Custom Prompt\]/);

  const savedDisabled = store.saveCustomPrompt({ enabled: false, content: 'Always respond with concise bullet points.' });
  assert.equal(savedDisabled.enabled, false);
  assert.equal(savedDisabled.tokens, 0);
  assert.doesNotMatch(store.buildRuntimeContextBlock(), /\[Custom Prompt\]/);

  const savedEnabled = store.saveCustomPrompt({ enabled: true, content: 'Always respond with concise bullet points.' });
  assert.equal(savedEnabled.enabled, true);
  assert.ok(savedEnabled.tokens > 0);
  assert.match(store.buildRuntimeContextBlock(), /\[Custom Prompt\]\nAlways respond with concise bullet points\./);

  const reloaded = createCustomizationsStore({
    userDataDir: env.userDataDir,
    homeDir: env.homeDir,
    getWorkspacePath: () => env.workspaceDir,
  });
  const summary = reloaded.getSummary();
  assert.equal(summary.customPrompt.enabled, true);
  assert.equal(summary.customPrompt.content, 'Always respond with concise bullet points.');
  assert.ok(summary.budget.breakdown.some(item => item.key === 'customPrompt' && item.tokens > 0));
});
