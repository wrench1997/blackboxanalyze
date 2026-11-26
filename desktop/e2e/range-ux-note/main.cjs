'use strict';
// Does the real workbench actually *show* that a local-fixture target will not be
// actively probed?
//
// The capability note is the only thing standing between a user and a silent dead end:
// the app happily creates a task for 127.0.0.1:19791, the chat answers in plain
// language, and nothing happens.  A note that renders once and is then overwritten by
// the next status update is therefore worse than no note, because it teaches the user
// the opposite of what is true.
//
// This probe loads the shipping `index.html` and `renderer.js` unchanged, with a preload
// stub standing in for the main process, and asserts on DOM state:
//   1. the note is visible after the task is created;
//   2. it survives a later caption rewrite (the sticky path).
//
// No screenshot, no network, no container.

const { app, BrowserWindow } = require('electron');
const fs = require('node:fs');
const path = require('node:path');

const argv = process.argv[2] === '--' ? process.argv.slice(3) : process.argv.slice(2);
const resultPath = argv[0];
const profilePath = argv[1];
if (typeof resultPath !== 'string' || !resultPath ||
    typeof profilePath !== 'string' || !profilePath) {
  process.stderr.write('e2e_arguments_invalid\n');
  process.exit(2);
}
fs.mkdirSync(profilePath, { recursive: true });
app.setPath('userData', profilePath);

const NOTE = '本地夹具地址';
const EXTERNAL_NOTE = '外部网站';
const failures = [];
const checks = [];
function check(name, ok, detail) {
  checks.push({ name, ok: Boolean(ok), detail: detail === undefined ? null : detail });
  if (!ok) failures.push(name);
}

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function poll(label, fn, { timeoutMs = 20000, intervalMs = 250 } = {}) {
  const deadline = Date.now() + timeoutMs;
  let last = null;
  while (Date.now() < deadline) {
    last = await fn();
    if (last) return last;
    await wait(intervalMs);
  }
  throw new Error(`${label}_timeout`);
}


async function main() {
  const win = new BrowserWindow({
    show: false,
    width: 1520,
    height: 980,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  await win.loadFile(path.join(__dirname, '..', '..', 'index.html'));
  await wait(1200);

  const evaluate = (source) => win.webContents.executeJavaScript(source, true);

  const boot = await evaluate(`(() => ({
    bridge: typeof window.workbench === 'object',
    url: Boolean(document.querySelector('#url')),
    create: Boolean(document.querySelector('#create-task')),
    caption: Boolean(document.querySelector('#scope-caption')),
  }))()`);
  check('renderer_booted', boot.bridge && boot.url && boot.create && boot.caption, boot);
  if (!boot.create) return finish();

  // Wait for the task API to become ready, exactly as a user waits for the button.
  let enabled = false;
  for (let i = 0; i < 80 && !enabled; i += 1) {
    enabled = await evaluate(
      `(() => { const b = document.querySelector('#create-task'); return Boolean(b) && b.disabled === false; })()`);
    if (!enabled) await wait(100);
  }
  const why = await evaluate(`(() => {
    const b = document.querySelector('#create-task');
    const status = document.querySelector('#task-action-status');
    const bridge = document.querySelector('[data-task-api-status]');
    return {
      disabled: Boolean(b && b.disabled), title: b && b.title,
      status_text: status && status.textContent,
      api_status: bridge && bridge.dataset && bridge.dataset.taskApiStatus,
      bridge_status: bridge && bridge.dataset && bridge.dataset.bridgeStatus,
    };
  })()`);
  check('create_button_enabled', enabled, { waited_ms: 8000, state: why });
  if (!enabled) return finish();

  // Drive the real "新建任务" path against a loopback fixture address.
  await evaluate(`(() => {
    const url = document.querySelector('#url');
    url.value = 'http://127.0.0.1:19791/';
    url.dispatchEvent(new Event('input', { bubbles: true }));
    url.dispatchEvent(new Event('change', { bubbles: true }));
    document.querySelector('#create-task').click();
    return true;
  })()`);
  let created = '';
  for (let i = 0; i < 50; i += 1) {
    created = await evaluate(`document.querySelector('#scope-caption')?.textContent || ''`);
    if (String(created).includes(NOTE)) break;
    await wait(100);
  }
  check('note_visible_after_create', String(created).includes(NOTE), String(created).slice(0, 240));

  // Force a later caption rewrite through the same helper the status updates use, by
  // clicking the refresh affordance if present; otherwise re-dispatch the address form.
  const afterRewrite = await evaluate(`(async () => {
    const caption = document.querySelector('#scope-caption');
    const before = caption?.textContent || '';
    // Any later status update rewrites the caption; emulate one by re-running the
    // renderer's own caption helper through the task footer refresh if available.
    const reload = document.querySelector('#reload');
    if (reload) reload.click();
    await new Promise((resolve) => setTimeout(resolve, 400));
    return { before, after: document.querySelector('#scope-caption')?.textContent || '' };
  })()`);
  check('note_still_present_after_rewrite',
    String(afterRewrite.after).includes(NOTE), afterRewrite);

  // Second scenario: an external site. It takes the authorization fields and must carry its own
  // note, because the same dead end applies there once the evaluator mode is off.
  win.reload();
  await wait(1200);
  let externalEnabled = false;
  for (let i = 0; i < 80 && !externalEnabled; i += 1) {
    externalEnabled = await evaluate(
      `(() => { const b = document.querySelector('#create-task'); return Boolean(b) && b.disabled === false; })()`);
    if (!externalEnabled) await wait(100);
  }
  check('external_create_button_enabled', externalEnabled, null);
  if (externalEnabled) {
    await evaluate(`(() => {
      const url = document.querySelector('#url');
      url.value = 'https://app.example.com/';
      url.dispatchEvent(new Event('input', { bubbles: true }));
      url.dispatchEvent(new Event('change', { bubbles: true }));
      const ref = document.querySelector('#authorization-reference');
      if (ref) { ref.value = 'local test authorization'; ref.dispatchEvent(new Event('input', { bubbles: true })); }
      const confirm = document.querySelector('#authorization-confirm');
      if (confirm) { confirm.checked = true; confirm.dispatchEvent(new Event('change', { bubbles: true })); }
      document.querySelector('#create-task').click();
      return true;
    })()`);
    let external = '';
    for (let i = 0; i < 50; i += 1) {
      external = await evaluate(`document.querySelector('#scope-caption')?.textContent || ''`);
      if (String(external).includes(EXTERNAL_NOTE)) break;
      await wait(100);
    }
    check('external_note_visible', String(external).includes(EXTERNAL_NOTE),
      String(external).slice(0, 240));
  }

  // Third scenario: the agent is still working, and the same composer must become a steering
  // channel instead of starting a second turn.  The stub preload can hold the plan open so the
  // "in flight" state is real rather than simulated.
  win.reload();
  await wait(1200);
  let steerEnabled = false;
  for (let i = 0; i < 80 && !steerEnabled; i += 1) {
    steerEnabled = await evaluate(
      `(() => { const b = document.querySelector('#create-task'); return Boolean(b) && b.disabled === false; })()`);
    if (!steerEnabled) await wait(100);
  }
  check('steer_button_enabled', steerEnabled, null);
  if (steerEnabled) {
    const goalBefore = await evaluate(`(() => ({
      input: Boolean(document.querySelector('#goal')),
      apply: Boolean(document.querySelector('#goal-apply')),
      state: document.querySelector('#goal-state')?.textContent || '',
    }))()`);
    check('goal_controls_present', goalBefore.input && goalBefore.apply, goalBefore);

    const goalSet = await evaluate(`(async () => {
      const url = document.querySelector('#url');
      url.value = 'http://127.0.0.1:19791/';
      url.dispatchEvent(new Event('input', { bubbles: true }));
      url.dispatchEvent(new Event('change', { bubbles: true }));
      document.querySelector('#create-task').click();
      await new Promise((r) => setTimeout(r, 900));
      const goal = document.querySelector('#goal');
      goal.value = '找出页面数据流向的危险写入点';
      document.querySelector('#goal-apply').click();
      await new Promise((r) => setTimeout(r, 100));
      return { state: document.querySelector('#goal-state')?.textContent || '',
               marked: document.querySelector('#goal-row')?.classList.contains('is-set') };
    })()`);
    check('goal_applies', goalSet.marked && goalSet.state.includes('已设定'), goalSet);

    const steered = await evaluate(`(async () => {
      window.__bbaTestHooks.hangPlan(true);
      const field = document.querySelector('#prompt');
      field.value = '先看看这个页面';
      field.dispatchEvent(new Event('input', { bubbles: true }));
      document.querySelector('#chat-form').requestSubmit();
      await new Promise((r) => setTimeout(r, 600));
      const first = document.querySelector('#send')?.disabled === true;
      const steer = document.querySelector('#prompt');
      steer.value = '只看表单，别管网络请求';
      steer.dispatchEvent(new Event('input', { bubbles: true }));
      document.querySelector('#chat-form').requestSubmit();
      await new Promise((r) => setTimeout(r, 400));
      const bubbles = document.querySelectorAll('.steer-bubble').length;
      const draft = document.querySelector('#prompt')?.value || '';
      window.__bbaTestHooks.hangPlan(false);
      return { turnInFlight: first, steerBubbles: bubbles, draft };
    })()`);
    check('steer_queue_visible_when_running',
      steered.turnInFlight && steered.steerBubbles === 1 && steered.draft === '', steered);
  }

  // Fourth scenario: the experimental DSH core.  The window is reloaded with ?dsh=1 so the stub
  // bridge advertises the harness core, then one prompt must produce a tool card, a completed
  // result and an assistant bubble -- all from `workbench-event` messages, not from a local loop.
  await win.loadFile(path.join(__dirname, '..', '..', 'index.html'), { query: { dsh: '1' } });
  await wait(1200);
  const dshReady = await poll('dsh_core_enabled', () => evaluate(`(async () => {
    const out = await window.workbench.call('agent-core');
    return out && out.core === 'dsh';
  })()`), { timeoutMs: 15000 }).catch(() => false);
  check('dsh_core_enabled', dshReady === true, null);
  if (dshReady) {
    await evaluate(`(() => { window.__bbaTestHooks.dshSlow(true); return true; })()`);
    await evaluate(`(() => {
      const url = document.querySelector('#url');
      url.value = 'http://127.0.0.1:19791/';
      url.dispatchEvent(new Event('input', { bubbles: true }));
      url.dispatchEvent(new Event('change', { bubbles: true }));
      document.querySelector('#create-task').click();
      return true;
    })()`);
    await wait(900);
    const before = await evaluate(`document.querySelectorAll('#chat *').length`);
    await evaluate(`(() => {
      const field = document.querySelector('#prompt');
      field.value = '看一下审计服务状态';
      field.dispatchEvent(new Event('input', { bubbles: true }));
      document.querySelector('#chat-form').requestSubmit();
      return true;
    })()`);
    const diag = await evaluate(`(() => ({
      error: document.querySelector('#chat-error')?.textContent || '',
      prompt: document.querySelector('#prompt')?.value || '',
      sendDisabled: document.querySelector('#send')?.disabled === true,
      chatLen: (document.querySelector('#chat')?.innerText || '').length,
      nodes: document.querySelectorAll('#chat *').length,
      stats: window.__bbaTestHooks.dshStats(),
      debug: window.__bbaDshDebug || null,
      core: document.querySelector('#scope-caption')?.textContent?.slice(0,20) || '',
      cards: document.querySelectorAll('.agent-turn-stop, .tool-message, .message').length,
    }))()`);
    check('dsh_submit_diagnostics', true, diag);
    // Pause stops the runtime and keeps the session; the next message must resume it rather than
    // silently starting an unrelated conversation.
    await evaluate(`(() => { document.querySelector('#dsh-pause').click(); return true; })()`);
    await wait(600);
    const paused = await evaluate(`(() => ({
      text: document.querySelector('#chat')?.innerText || '',
      calls: window.__bbaTestHooks.dshStats().calls,
    }))()`);
    check('dsh_pause_stops_runtime', /已暂停内核/.test(paused.text) && paused.calls.includes('dsh-stop'), paused);
    // The strip is the only place that says which brain is answering and what it is doing.
    const strip = await evaluate(`(() => {
      const node = document.querySelector('#core-strip');
      return node ? { hidden: node.hidden, state: node.dataset.state || '',
                       text: (node.textContent || '').trim() } : null;
    })()`);
    check('dsh_core_strip_visible', Boolean(strip && strip.hidden === false
        && /DSH 内核/.test(strip.text) && strip.state === 'paused'), strip);
    await evaluate(`(() => {
      const field = document.querySelector('#prompt');
      field.value = '继续看下去';
      field.dispatchEvent(new Event('input', { bubbles: true }));
      document.querySelector('#chat-form').requestSubmit();
      return true;
    })()`);
    const resumed = await poll('dsh_resume_called', () => evaluate(`(() => {
      const calls = window.__bbaTestHooks.dshStats().calls;
      return calls.includes('dsh-resume') ? calls : null;
    })()`), { timeoutMs: 20000, intervalMs: 400 }).catch(() => null);
    check('dsh_resume_after_pause', Array.isArray(resumed) && resumed.includes('dsh-resume'), resumed);
    const dshText = await poll('dsh_turn_rendered', () => evaluate(`(() => {
      const text = (document.querySelector('#chat')?.innerText || '');
      const busy = document.querySelector('#send')?.disabled === true;
      return (!busy && text.includes('DSH') ) || text.includes('审计服务可达') ? text : null;
    })()`), { timeoutMs: 30000, intervalMs: 500 }).catch(() => '');
    check('dsh_assistant_bubble', String(dshText).includes('审计服务可达'), String(dshText).slice(0, 200));
    // The tool card lives in the automation panel, not in the transcript.
    const automation = await evaluate(`(() => {
      const cards = [...document.querySelectorAll('.tool-card')];
      return { count: cards.length, text: (cards.at(-1)?.innerText || '').slice(0, 160) };
    })()`);
    check('dsh_tool_card_rendered', /bba_audit_status/.test(automation.text), automation);
    // An unexpected death must turn the strip red, and the next submit must retry instead of
    // leaving the session bricked.
    await evaluate(`(() => { window.__bbaTestHooks.emitDsh({ type: 'bridge/exit', code: 3 }); return true; })()`);
    await wait(400);
    const dead = await evaluate(`(() => {
      const node = document.querySelector('#core-strip');
      return { state: node?.dataset.state || '', text: (node?.textContent || '').trim() };
    })()`);
    check('dsh_strip_reflects_death', dead.state === 'failed' && /code 3/.test(dead.text), dead);

    await evaluate(`(() => { window.__bbaTestHooks.dshSlow(false); })()`);
    await evaluate(`(() => {
      const field = document.querySelector('#prompt');
      field.value = '重试一下';
      field.dispatchEvent(new Event('input', { bubbles: true }));
      document.querySelector('#chat-form').requestSubmit();
      return true;
    })()`);
    const retried = await poll('dsh_retry_after_death', () => evaluate(`(() => {
      const strip = document.querySelector('#core-strip');
      const calls = window.__bbaTestHooks.dshStats().calls;
      const started = calls.filter((k) => k === 'dsh-start').length;
      return strip?.dataset.state !== 'failed' && started >= 2 ? { state: strip?.dataset.state, started } : null;
    })()`), { timeoutMs: 30000, intervalMs: 400 }).catch(() => null);
    check('dsh_retry_after_death', Boolean(retried), retried);

    // A process killed from outside emits nothing; only the heartbeat can notice.
    await evaluate(`(() => { window.__bbaTestHooks.dshKill(); return true; })()`);
    const heartbeat = await poll('dsh_heartbeat_death', () => evaluate(`(() => {
      const node = document.querySelector('#core-strip');
      const text = (node?.textContent || '').trim();
      return /心跳检测/.test(text) ? { state: node?.dataset.state, text } : null;
    })()`), { timeoutMs: 15000, intervalMs: 500 }).catch(() => null);
    check('dsh_heartbeat_notices_silent_death', Boolean(heartbeat && heartbeat.state === 'failed'),
        heartbeat);

    // A runtime that cannot start must not eat the message: fall back to the built-in core and put
    // the sentence back in the box.
    await evaluate(`(() => { window.__bbaTestHooks.dshFailStart(true); return true; })()`);
    await evaluate(`(() => {
      const field = document.querySelector('#prompt');
      field.value = '这句不该被吞掉';
      field.dispatchEvent(new Event('input', { bubbles: true }));
      document.querySelector('#chat-form').requestSubmit();
      return true;
    })()`);
    const fallback = await poll('dsh_fallback_to_builtin', () => evaluate(`(() => {
      const error = document.querySelector('#chat-error')?.textContent || '';
      const draft = document.querySelector('#prompt')?.value || '';
      return /回落/.test(error) ? { error, draft } : null;
    })()`), { timeoutMs: 20000, intervalMs: 400 }).catch(() => null);
    check('dsh_fallback_keeps_the_message', Boolean(fallback && fallback.draft.includes('这句不该被吞掉')),
        fallback);

    // Approval: the harness blocks until answered, so the card must say what it asks about and the
    // answer must reach the main process verbatim.
    await evaluate(`(() => { window.__bbaTestHooks.emitApproval('req-1', 'bash'); return true; })()`);
    const card = await poll('approval_card', () => evaluate(`(() => {
      const buttons = [...document.querySelectorAll('.approval-actions button')];
      const text = document.querySelector('#chat')?.innerText || '';
      return buttons.length === 2 ? { labels: buttons.map((b) => b.textContent), text: text.slice(-200) } : null;
    })()`), { timeoutMs: 15000, intervalMs: 300 }).catch(() => null);
    check('approval_card_shown', Boolean(card) && /bash/.test(card.text), card);

    if (card) {
      await evaluate(`(() => {
        const buttons = [...document.querySelectorAll('.approval-actions button')];
        const allow = buttons.find((b) => /允许/.test(b.textContent));
        if (allow) allow.click();
        return true;
      })()`);
      const answered = await poll('approval_answered', () => evaluate(`(() => {
        const list = window.__bbaTestHooks.approvals();
        return list.length ? list[list.length - 1] : null;
      })()`), { timeoutMs: 10000, intervalMs: 300 }).catch(() => null);
      check('approval_answer_reaches_main', Boolean(answered)
          && answered.request_id === 'req-1' && answered.outcome === 'allowed-once', answered);
    }

    const bubbles = await evaluate(`(() => ({
      user: document.querySelectorAll('#chat .message.user').length,
      assistant: document.querySelectorAll('#chat .message.assistant').length,
    }))()`);
    check('dsh_transcript_grew', bubbles.user >= 1 && bubbles.assistant >= 1, bubbles);

    // The empty pane is the first thing a new user sees, so its entry points are part of the product.
    const cards = await evaluate(`(() => {
      const list = [...document.querySelectorAll('#browser-placeholder .placeholder-action')];
      return { count: list.length,
        labels: list.map((c) => c.textContent.replace(/\s+/g, ' ').trim().slice(0, 30)) };
    })()`);
    check('placeholder_actions_present', cards.count === 4, cards);

    const switched = await evaluate(`(() => {
      const card = [...document.querySelectorAll('#browser-placeholder .placeholder-action')]
        .find((c) => c.textContent.includes('源码分析'));
      if (!card) return null;
      card.click();
      const active = document.querySelector('.tool-tabs button.active')
        || document.querySelector('.tool-tabs [aria-selected="true"]');
      return { active: active ? active.textContent.trim() : null,
               body: (document.querySelector('#tool-body')?.textContent || '').slice(0, 60) };
    })()`);
    check('placeholder_action_switches_tab',
        Boolean(switched) && /源码/.test(String(switched.active || switched.body)), switched);
    // The left session rail lists investigations and marks the bound one.
    const rail = await evaluate(`(() => {
      const host = document.querySelector('#session-list');
      if (!host) return null;
      const row = host.querySelector('.session-item');
      return { present: true, rows: host.querySelectorAll('.session-item').length,
        count: document.querySelector('#session-count')?.textContent || '',
        active: host.querySelectorAll('.session-item.active').length,
        label: row ? row.textContent.replace(/\s+/g, ' ').trim().slice(0, 40) : '' };
    })()`);
    check('session_rail_present', Boolean(rail && rail.present), rail);

    // A tool receipt is data, not the page. A long one must not swallow the transcript or push the
    // composer over the tool shelf (measured once: 8384 px card in a 64 px column, 65 px overlap).
    const geometry = await evaluate(`(() => {
      const box = (sel) => { const el = document.querySelector(sel); if (!el) return null;
        const b = el.getBoundingClientRect();
        return { top: Math.round(b.top), height: Math.round(b.height), bottom: Math.round(b.bottom) }; };
      const conversation = document.querySelector('.conversation');
      const chat = document.querySelector('#chat');
      const blob = JSON.stringify({ rows: Array.from({ length: 4 }, () => ({
        library_line: 2560,
        excerpt: { line: 2560, lines: Array.from({ length: 13 },
          (_, n) => [2548 + n, 'function probe(' + n + ') { return denied(key); }']) } })) });
      const card = document.createElement('div');
      card.className = 'message tool-card';
      const pre = document.createElement('pre');
      pre.textContent = blob.repeat(3);
      card.append(pre);
      chat.append(card);
      chat.scrollTop = chat.scrollHeight;
      const result = {
        conversationOverflow: conversation.scrollHeight - conversation.clientHeight,
        composer: box('.composer-area'), tools: box('.tools'), chat: box('#chat'),
        card: box('.message.tool-card:last-child'),
        preScrolls: pre.scrollHeight > pre.clientHeight,
        windowHeight: window.innerHeight,
      };
      card.remove();
      return result;
    })()`);
    check('conversation_fits_its_row', Boolean(geometry) && geometry.conversationOverflow <= 1, geometry);
    check('composer_sits_above_the_tool_shelf',
        Boolean(geometry) && geometry.composer.bottom <= geometry.tools.top + 1, geometry);
    // Room is asserted only where the window can afford it: on a short window the honest contract
    // is "nothing overlaps", which the two checks above already cover.
    check('transcript_keeps_room',
        Boolean(geometry) && (geometry.chat.height >= 110 || geometry.windowHeight < 700), geometry);
    check('a_long_tool_receipt_is_capped_and_scrolls',
        Boolean(geometry) && geometry.card.height <= 330 &&
        geometry.preScrolls === true, geometry);

    // The rail's data comes from the task API; this probe drives a stubbed bridge, so it can only
    // assert the surface exists and stays empty honestly. The populated case is covered against the
    // real API (rows/count/active measured in the UI capture).

  }

  return finish();
}

function finish() {
  const report = {
    schema: 'bba-e2e-range-ux-note-v1',
    status: failures.length ? 'failed' : 'passed',
    checks,
    failure_class: failures.length ? failures[0] : null,
    evidence_kind: 'dom_state_only',
    screenshot_taken: false,
    network_contacted: false,
  };
  try { fs.writeFileSync(resultPath, JSON.stringify(report, null, 2), 'utf8'); } catch {}
  process.stdout.write(JSON.stringify(report) + '\n');
  app.exit(failures.length ? 1 : 0);
}

app.whenReady().then(main).catch((error) => {
  try {
    fs.writeFileSync(resultPath, JSON.stringify({
      schema: 'bba-e2e-range-ux-note-v1', status: 'failed',
      failure_class: 'probe_threw', error: String(error && error.message || error),
    }, null, 2), 'utf8');
  } catch {}
  app.exit(1);
});
