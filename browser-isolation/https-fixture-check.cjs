'use strict';
// Fixed local fixture only: record HTTP status, never response bodies.
async function main() {
  const rows = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = rows.find(row => row.type === 'page');
  if (!page) throw Error('page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  try {
    const result = new Promise((resolve, reject) => {
      socket.addEventListener('message', event => {
        const message = JSON.parse(event.data); if (message.id !== 1) return;
        if (message.error || message.result?.exceptionDetails) reject(Error('fixture_evaluate_failed'));
        else resolve(message.result?.result?.value);
      });
    });
    socket.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: {
      expression: "(async()=>({allowed:(await fetch('/ok')).status,excluded:(await fetch('/private/x')).status}))()",
      awaitPromise: true, returnByValue: true } }));
    process.stdout.write(JSON.stringify(await result));
  } finally { socket.close(); }
}
main().catch(() => { process.stderr.write('fixture_check_failed'); process.exitCode = 1; });
