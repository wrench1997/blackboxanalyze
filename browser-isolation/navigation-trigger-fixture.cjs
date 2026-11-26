'use strict';
// Fixed, local fixture action; no caller-provided script or URL.
async function main() {
  const pages = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = pages.find(item => item.type === 'page'); if (!page) throw Error('fixture_page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  const result = new Promise((resolve, reject) => socket.addEventListener('message', event => {
    const msg = JSON.parse(event.data); if (msg.id !== 1) return; msg.error ? reject(Error('cdp_error')) : resolve();
  }));
  socket.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression: "setTimeout(() => location.assign('/ok?from_script=1'), 0); 'queued'", returnByValue: true } }));
  await result; socket.close();
}
main().catch(() => { process.stderr.write('fixture_trigger_failed'); process.exitCode = 1; });
