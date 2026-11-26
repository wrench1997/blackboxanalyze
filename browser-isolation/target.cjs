'use strict';
// Loopback fixture container for the isolation probe. It is on the same
// internal Docker network as the browser and the allowlist proxy.
const http = require('node:http');
const https = require('node:https');
const fs = require('node:fs');
const dgram = require('node:dgram');

const port = Number(process.env.PORT || 8080);
const udpPort = Number(process.env.UDP_PORT || 9999);
const udp = dgram.createSocket('udp4');
const state = { http: 0, udp: 0 };
udp.on('message', () => { state.udp += 1; });
udp.bind(udpPort, '0.0.0.0');

const page = `<!doctype html><html><head><meta charset="utf-8"><title>Container isolation fixture</title></head>
<body><h1>Container isolation fixture</h1>
<script src="/app.js"></script>
<button id="click-target" type="button" onclick="window.__clickTrusted = event.isTrusted; document.querySelector('#action-state').textContent='clicked'">Click target</button>
<input id="fill-target" aria-label="Fill target" value="" oninput="window.__inputTrusted = event.isTrusted; document.querySelector('#action-state').textContent='filled:'+this.value">
<p id="action-state">idle</p>
<script>
window.__probe = async function () {
  const out = { local: null, external: null, wsExternal: null, webrtc: null };
  try { out.local = (await fetch('/ok', { cache: 'no-store' })).status; } catch (e) { out.local = 'error'; }
  try { await fetch('http://127.0.0.1:1/', { mode: 'no-cors', cache: 'no-store' }); out.external = 'fulfilled'; }
  catch (e) { out.external = 'rejected'; }
  try {
    await new Promise((resolve, reject) => {
      const socket = new WebSocket('ws://127.0.0.1:1/ws');
      const timer = setTimeout(() => { try { socket.close(); } catch {} reject(new Error('timeout')); }, 1200);
      socket.onopen = () => { clearTimeout(timer); resolve(); };
      socket.onerror = () => { clearTimeout(timer); reject(new Error('error')); };
    });
    out.wsExternal = 'open';
  } catch { out.wsExternal = 'error'; }
  out.webrtc = await new Promise(resolve => {
    let peer, candidates = 0;
    try {
      peer = new RTCPeerConnection({ iceServers: [{ urls: 'stun:bba-target:${udpPort}' }] });
      peer.createDataChannel('probe');
      peer.onicecandidate = event => { if (event.candidate) candidates += 1; };
      peer.createOffer().then(offer => peer.setLocalDescription(offer)).then(() =>
        setTimeout(() => { try { peer.close(); } catch {} resolve({ state: 'done', candidates }); }, 2000))
        .catch(() => resolve({ state: 'error' }));
    } catch { resolve({ state: 'error' }); }
  });
  return out;
};
</script></body></html>`;

const handler = (request, response) => {
  state.http += 1;
  if (request.url === '/ok?from_script=1') state.fixture_script_navigation_requests = (state.fixture_script_navigation_requests || 0) + 1;
  if (request.url === '/ok?from_popup=1') state.fixture_popup_navigation_requests = (state.fixture_popup_navigation_requests || 0) + 1;
  if (request.url === '/guard-race') state.fixture_guard_race_requests = (state.fixture_guard_race_requests || 0) + 1;
  if (request.url === '/ok') { response.writeHead(200, { 'content-type': 'text/plain' }); response.end('ok'); return; }
  if (request.url === '/state') { response.writeHead(200, { 'content-type': 'application/json' }); response.end(JSON.stringify(state)); return; }
  if (request.url === '/hang-fixture') { state.fixture_hang_requests = (state.fixture_hang_requests || 0) + 1; response.writeHead(200, { 'content-type': 'text/html' }); response.end('<!doctype html><script>while(true){}</script>'); return; }
  if (request.url === '/multi-fixture') { response.writeHead(200, { 'content-type': 'text/html', 'cache-control': 'no-store' }); response.end('<!doctype html><html><head><title>Multi fixture</title></head><body><script src="/fixture-a.js"></script><script src="/fixture-b.js"></script><script>const r = new XMLHttpRequest(); r.open("GET", "/fixture-data", false); r.send(); window.__multiInline = true;</script></body></html>'); return; }
  if (request.url === '/fixture-data') { state.fixture_data_requests = (state.fixture_data_requests || 0) + 1; response.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' }); response.end('{"fixture_private_body":"do-not-export"}'); return; }
  if (request.url === '/fixture-a.js' || request.url === '/fixture-b.js') { state.multi_script_requests = (state.multi_script_requests || 0) + 1; response.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8', 'cache-control': 'no-store' }); response.end(request.url === '/fixture-a.js' ? 'window.__multiA = true;\n' : 'window.__multiB = true;\n'); return; }
  if (request.url === '/app.js') { state.fixture_script_requests = (state.fixture_script_requests || 0) + 1; response.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8', 'cache-control': 'no-store' }); response.end('window.__bbaFixtureScriptLoaded = true;\n'); return; }
  response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
  response.end(page);
};
const tlsCert = process.env.TLS_CERT;
const tlsKey = process.env.TLS_KEY;
const server = tlsCert && tlsKey
  ? https.createServer({ cert: fs.readFileSync(tlsCert), key: fs.readFileSync(tlsKey) }, handler)
  : http.createServer(handler);
server.listen(port, '0.0.0.0', () => console.log(JSON.stringify({ service: 'target', port, udpPort, tls: Boolean(tlsCert) })));
