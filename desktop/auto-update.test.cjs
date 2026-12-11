'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const { normalizeFeedUrl, resolveFeedUrl, createUpdater, DEFAULT_FEED_URL } = require('./auto-update.cjs');

function fakeAutoUpdater() {
  const emitter = new EventEmitter();
  emitter.calls = [];
  emitter.autoDownload = null;
  emitter.autoInstallOnAppQuit = null;
  emitter.allowPrerelease = null;
  emitter.logger = null;
  emitter.feed = null;
  emitter.setFeedURL = url => { emitter.feed = url; };
  emitter.checkForUpdates = async () => { emitter.calls.push('check'); };
  emitter.quitAndInstall = (silent, force) => { emitter.calls.push(['quitAndInstall', silent, force]); };
  return emitter;
}

function fakeApp({ version = '0.1.15', packaged = true } = {}) {
  return { getVersion: () => version, isPackaged: packaged };
}

function noTimers() {
  return {
    setTimeout: () => ({ unref() {} }),
    clearTimeout: () => {},
  };
}

test('feed url is validated: only http(s), trailing slashes trimmed', () => {
  assert.equal(normalizeFeedUrl('http://192.168.166.8:8920/'), 'http://192.168.166.8:8920');
  assert.equal(normalizeFeedUrl('https://dl.example.com/feed'), 'https://dl.example.com/feed');
  assert.equal(normalizeFeedUrl('ftp://host/feed'), '');
  assert.equal(normalizeFeedUrl('file:///c:/feed'), '');
  assert.equal(normalizeFeedUrl('not a url'), '');
  assert.equal(normalizeFeedUrl(''), '');
});

test('env override beats the baked url, which beats the LAN default', () => {
  assert.equal(resolveFeedUrl({ env: { BBA_UPDATE_FEED: 'http://env.example:1' }, baked: 'http://baked.example:2' }),
    'http://env.example:1');
  assert.equal(resolveFeedUrl({ env: {}, baked: 'http://baked.example:2' }), 'http://baked.example:2');
  assert.equal(resolveFeedUrl({ env: {}, baked: '' }), DEFAULT_FEED_URL);
  // A malformed override must not silently win: fall through to the baked value.
  assert.equal(resolveFeedUrl({ env: { BBA_UPDATE_FEED: 'javascript:alert(1)' }, baked: 'http://baked.example:2' }),
    'http://baked.example:2');
});

test('personal edition never phones home', () => {
  const updater = fakeAutoUpdater();
  const u = createUpdater({ app: fakeApp(), autoUpdater: updater, feedUrl: 'http://feed:1',
    edition: 'personal', ...noTimers() });
  const state = u.start();
  assert.equal(state.supported, false);
  assert.equal(state.phase, 'disabled');
  assert.equal(updater.calls.length, 0);
  assert.equal(updater.feed, null);
});

test('unpackaged build stays disabled instead of overwriting the dev tree', () => {
  const updater = fakeAutoUpdater();
  const u = createUpdater({ app: fakeApp({ packaged: false }), autoUpdater: updater,
    feedUrl: 'http://feed:1', edition: 'managed', ...noTimers() });
  const state = u.start();
  assert.equal(state.supported, false);
  assert.equal(state.error, 'not_packaged');
  assert.equal(updater.calls.length, 0);
});

test('managed edition wires the feed and downloads automatically, installing on quit', () => {
  const updater = fakeAutoUpdater();
  const u = createUpdater({ app: fakeApp(), autoUpdater: updater, feedUrl: 'http://192.168.166.8:8920',
    edition: 'managed', ...noTimers() });
  const state = u.start();
  assert.equal(state.supported, true);
  assert.equal(state.current_version, '0.1.15');
  assert.deepEqual(updater.feed, { provider: 'generic', url: 'http://192.168.166.8:8920' });
  assert.equal(updater.autoDownload, true);
  assert.equal(updater.autoInstallOnAppQuit, true);
  assert.equal(updater.allowPrerelease, false);
});

test('phase transitions follow the updater events', async () => {
  const updater = fakeAutoUpdater();
  const u = createUpdater({ app: fakeApp(), autoUpdater: updater, feedUrl: 'http://feed:1',
    edition: 'managed', ...noTimers() });
  u.start();

  updater.emit('checking-for-update');
  assert.equal(u.snapshot().phase, 'checking');

  updater.emit('update-available', { version: '0.1.16' });
  assert.equal(u.snapshot().phase, 'available');
  assert.equal(u.snapshot().available_version, '0.1.16');

  updater.emit('download-progress', { percent: 42.37 });
  assert.equal(u.snapshot().phase, 'downloading');
  assert.equal(u.snapshot().progress_percent, 42.4);

  updater.emit('update-downloaded', { version: '0.1.16' });
  assert.equal(u.snapshot().phase, 'downloaded');
  assert.equal(u.snapshot().progress_percent, 100);

  updater.emit('update-not-available');
  assert.equal(u.snapshot().phase, 'up-to-date');
  assert.equal(u.snapshot().available_version, '');
});

test('a feed error is reported as state, not thrown', () => {
  const updater = fakeAutoUpdater();
  const u = createUpdater({ app: fakeApp(), autoUpdater: updater, feedUrl: 'http://feed:1',
    edition: 'managed', ...noTimers() });
  u.start();
  assert.doesNotThrow(() => updater.emit('error', new Error('latest.yml not found')));
  assert.equal(u.snapshot().phase, 'error');
  assert.match(u.snapshot().error, /latest\.yml/);
});

test('installNow refuses before a build is downloaded, accepts after', () => {
  const updater = fakeAutoUpdater();
  const u = createUpdater({ app: fakeApp(), autoUpdater: updater, feedUrl: 'http://feed:1',
    edition: 'managed', ...noTimers() });
  u.start();

  const early = u.installNow();
  assert.equal(early.ok, false);
  assert.equal(early.error, 'no_update_downloaded');

  updater.emit('update-downloaded', { version: '0.1.16' });
  const late = u.installNow();
  assert.equal(late.ok, true);
});

test('check() on an unsupported edition is a no-op', async () => {
  const updater = fakeAutoUpdater();
  const u = createUpdater({ app: fakeApp(), autoUpdater: updater, feedUrl: 'http://feed:1',
    edition: 'personal', ...noTimers() });
  u.start();
  await u.check();
  assert.equal(updater.calls.length, 0);
});
