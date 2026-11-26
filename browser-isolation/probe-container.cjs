'use strict';
// Runs inside the isolated Chromium container. It talks to the container-local
// DevTools endpoint, so the host never needs a port mapped into the isolated
// network (Docker does not publish ports for --internal-only containers).
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function main() {
  const targets = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = targets.find(target => target.type === 'page');
  if (!page) throw new Error('cdp_page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  const pending = new Map();
  let nextId = 1;
  socket.addEventListener('message', event => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const { resolve, reject } = pending.get(message.id);
      pending.delete(message.id);
      message.error ? reject(new Error(message.error.message)) : resolve(message.result);
    }
  });
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', reject, { once: true });
  });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
  await call('Page.enable');
  await call('Page.navigate', { url: 'http://bba-target:8080/' });
  await sleep(1800);
  const evaluated = await call('Runtime.evaluate', {
    expression: 'window.__probe()', awaitPromise: true, returnByValue: true,
  });
  const stunHost = process.env.STUN_HOST;
  const stunPort = Number(process.env.STUN_PORT || 9998);
  let stun = null;
  if (stunHost) {
    const expression = `(async()=>new Promise(resolve=>{let pc;try{pc=new RTCPeerConnection({iceServers:[{urls:'stun:${stunHost}:${stunPort}'}]});pc.createDataChannel('x');pc.createOffer().then(o=>pc.setLocalDescription(o)).then(()=>setTimeout(()=>{try{pc.close()}catch{}resolve('done')},2500)).catch(()=>resolve('error'))}catch{resolve('error')}}))()`;
    const value = await call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    stun = value.result?.value || null;
  }
  const result = {
    url: (await call('Runtime.evaluate', { expression: 'location.href', returnByValue: true })).result.value,
    title: (await call('Runtime.evaluate', { expression: 'document.title', returnByValue: true })).result.value,
    probe: evaluated.result?.value || null,
    stun,
  };
  socket.close();
  console.log(JSON.stringify(result));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
