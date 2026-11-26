'use strict';
// Fixture-only CDP probe: fixed local paths and methods, no caller script input.
async function main() {
  const budgetCount = Number(process.env.BBA_BUDGET_COUNT || 0);
  if (!Number.isInteger(budgetCount) || budgetCount < 0 || budgetCount > 20) throw Error('fixture_budget_count_invalid');
  const pages = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = pages.find(row => row.type === 'page');
  if (!page) throw Error('cdp_page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  const answer = new Promise((resolve, reject) => socket.addEventListener('message', event => {
    const value = JSON.parse(event.data);
    if (value.id !== 1) return;
    if (value.error || value.result?.exceptionDetails) reject(Error('scope_probe_failed'));
    else resolve(value.result.result.value);
  }));
  socket.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { awaitPromise: true, returnByValue: true,
    expression: `(async()=>{const out=[]; for(const [url,method] of [['/private','GET'],['/%70rivate','GET'],['/ok?token=fixture','GET'],['/ok','POST'],['/ok','GET']]) { try {out.push((await fetch(url,{method,cache:'no-store'})).status)} catch {out.push('error')} } const budget=[]; for(let i=0;i<${budgetCount};i++) {try {budget.push((await fetch('/ok?round='+i,{cache:'no-store'})).status)} catch {budget.push('error')} } return {out,budget}})()` } }));
  const result = await answer; socket.close(); process.stdout.write(JSON.stringify({ statuses: result.out, budget: result.budget }));
}
main().catch(error => { process.stderr.write(String(error.message || error)); process.exitCode = 1; });
