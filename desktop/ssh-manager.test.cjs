'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {
  createSshManager,
  parseSshConfigText,
  buildSshArgs,
} = require('./ssh-manager.cjs');

test('parseSshConfigText parses multi-host ~/.ssh/config and skips wildcards', () => {
  const sample = `
# Global defaults
Host *
    ServerAliveInterval 30

Host a800
    HostName 112.111.7.91
    Port 60228
    User jirongtech
    IdentityFile ~/.ssh/id_ed25519_a800

Host rongji-94
    HostName 192.168.16.94
    User root
    ProxyJump bastion
`;
  const hosts = parseSshConfigText(sample);
  assert.equal(hosts.length, 2);
  assert.equal(hosts[0].alias, 'a800');
  assert.equal(hosts[0].hostName, '112.111.7.91');
  assert.equal(hosts[0].port, 60228);
  assert.equal(hosts[0].user, 'jirongtech');
  assert.equal(hosts[0].identityFile, '~/.ssh/id_ed25519_a800');
  assert.equal(hosts[1].alias, 'rongji-94');
  assert.equal(hosts[1].port, 22);
  assert.equal(hosts[1].proxyJump, 'bastion');
});

test('createSshManager manages custom hosts, ~/.ssh/config append, and active environment switching', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-ssh-test-'));
  const userDataDir = path.join(root, 'userData');
  const homeDir = path.join(root, 'home');
  fs.mkdirSync(path.join(homeDir, '.ssh'), { recursive: true });
  fs.writeFileSync(
    path.join(homeDir, '.ssh', 'config'),
    'Host kylin-109\n    HostName 192.168.166.109\n    Port 40022\n    User root\n',
    'utf8',
  );

  const mgr = createSshManager({ userDataDir, homeDir });
  const initial = mgr.listHosts();
  assert.equal(initial.configHosts.length, 1);
  assert.equal(initial.configHosts[0].alias, 'kylin-109');
  assert.equal(initial.activeEnv.mode, 'local');

  const saved = mgr.saveHost({
    alias: 'lab-box',
    hostName: '10.0.0.5',
    user: 'analyst',
    port: 2222,
    identityFile: '~/.ssh/id_lab',
    remoteDir: '/opt/targets',
    appendToSshConfig: true,
  });
  assert.equal(saved.alias, 'lab-box');
  assert.match(fs.readFileSync(path.join(homeDir, '.ssh', 'config'), 'utf8'), /Host lab-box/);

  const selected = mgr.selectEnvironment({ mode: 'ssh', alias: 'lab-box' });
  assert.equal(selected.mode, 'ssh');
  assert.equal(selected.alias, 'lab-box');
  assert.equal(selected.remoteDir, '/opt/targets');

  const args = buildSshArgs(saved, { batchMode: true, connectTimeout: 5 });
  assert.ok(args.includes('BatchMode=yes'));
  assert.ok(args.includes('-p'));
  assert.ok(args.includes('2222'));
  assert.ok(args.includes('analyst@10.0.0.5'));

  const deleted = mgr.deleteHost(saved.id);
  assert.equal(deleted.deleted, true);
  assert.equal(deleted.activeEnv.mode, 'local');

  assert.throws(() => mgr.saveHost({ alias: '-bad', hostName: '1.2.3.4' }), /ssh_alias_invalid/);
  assert.throws(() => mgr.saveHost({ alias: 'ok', hostName: '1.2.3.4', port: 99999 }), /ssh_port_invalid/);
});
