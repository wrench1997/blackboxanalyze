'use strict';
// Does the 登录态 section survive the Markdown → HTML export as a real page?
//
// The renderer unit test proves the Markdown text is right; `markdownReportHtml`
// proves escaping separately.  The composition is what a reader actually opens,
// and it is where an escaped `\-` or a swallowed `**` would quietly damage the
// one sentence that keeps a session cookie from reading as a privilege claim.
//
// Runtime DOM assertions only: no screenshot, no network, no task API.

const { app, BrowserWindow } = require('electron');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const exported = require('../../task-report-export.cjs');

const argv = process.argv;
const args = argv[2] === '--' ? argv.slice(3) : argv.slice(2);
const resultPath = args[0];
const profilePath = args[1];

const failures = [];
const report = { schema: 'bba-session-report-html-dom-v1', checks: {}, failures };

function check(name, condition, detail) {
  report.checks[name] = condition === true;
  if (condition !== true) failures.push(detail === undefined ? name : `${name}:${detail}`);
}

const taskId = '12345678-1234-4234-8234-123456789abc';
const task = { id: taskId, target_origin: 'http://127.0.0.1:19793',
  status: 'completed', revision: 12 };

function baseReport(sessionImport) {
  return {
    task_id: taskId, task_status: task.status, revision: task.revision,
    model_receipts: [], browser_candidate_receipts: [], browser_candidate_failures: [],
    deepseek_chat_receipts: [], deepseek_chat_failures: [],
    deepseek_agent_plan_receipts: [], deepseek_agent_plan_failures: [],
    deepseek_agent_tool_receipts: [], deepseek_agent_tool_failures: [],
    abstract_plan_receipts: [], abstract_feedback_plan_receipts: [],
    abstract_feedback_plan_failures: [], oracle_observations: [],
    execution_purpose: 'not_started',
    verdict: { status: 'not_evaluated', reason: 'independent_oracle_pending' },
    session_import: sessionImport,
  };
}

const SESSIONS = {
  not_observed: {
    state: 'not_observed', mode: null, imported_cookie_count: null,
    session_role_class: null, auth_scope_class: null, cookie_count_bucket: null,
    credential_class_present: null, classification_basis: null,
    model_context_effect: 'auth_axis_not_observed',
    claim_boundary: '会话判定来自 cookie 命名的启发式分类，不是权限证明；会话 cookie 也不是漏洞证据。',
  },
  observed_unauthenticated: {
    state: 'observed_unauthenticated', mode: 'browser_profile', imported_cookie_count: 0,
    session_role_class: 'anonymous', auth_scope_class: 'unknown',
    cookie_count_bucket: 'zero', credential_class_present: false,
    classification_basis: 'cookie_name_shape_heuristic_v1',
    model_context_effect: 'auth_axis_observed_no_session',
    claim_boundary: '会话判定来自 cookie 命名的启发式分类，不是权限证明；会话 cookie 也不是漏洞证据。',
  },
  observed_authenticated: {
    state: 'observed_authenticated', mode: 'browser_profile', imported_cookie_count: 4,
    session_role_class: 'authenticated', auth_scope_class: 'single_origin',
    cookie_count_bucket: 'few', credential_class_present: true,
    classification_basis: 'cookie_name_shape_heuristic_v1',
    model_context_effect: 'auth_axis_observed',
    claim_boundary: '会话判定来自 cookie 命名的启发式分类，不是权限证明；会话 cookie 也不是漏洞证据。',
  },
};

async function main() {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-session-report-'));
  const pages = {};
  for (const [name, session] of Object.entries(SESSIONS)) {
    const markdown = exported.buildTaskReportMarkdown(task, baseReport(session),
      new Date('2026-10-31T10:00:00Z'));
    const html = exported.buildTaskReportHtml(task, baseReport(session),
      new Date('2026-10-31T10:00:00Z'));
    const file = path.join(work, `${name}.html`);
    fs.writeFileSync(file, html, 'utf8');
    pages[name] = { markdown, html, file };
  }

  const win = new BrowserWindow({
    show: false, width: 1000, height: 800,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false,
      javascript: true },
  });
  report.screenshot_capture_api_calls = 0;
  report.screenshot_artifact_count = 0;

  const read = async (file) => {
    await win.loadFile(file);
    return win.webContents.executeJavaScript(
      `(() => {
         const text = document.body.innerText;
         const headings = [...document.querySelectorAll('h2')].map(h => h.textContent);
         return { text, headings,
           scriptCount: document.querySelectorAll('script').length,
           imgCount: document.querySelectorAll('img').length };
       })()`, true);
  };

  try {
    // 1. not observed: the sentence that keeps "unchecked" from reading as "anonymous"
    const none = await read(pages.not_observed.file);
    report.not_observed_excerpt = none.text.slice(0, 600);
    check('session_section_rendered', none.headings.includes('登录态'),
      JSON.stringify(none.headings));
    check('not_observed_says_unobserved', /未导入登录态/.test(none.text));
    check('not_observed_warns_not_anonymous', /不等于/.test(none.text));

    // 2. authenticated: role, count, heuristic basis, boundary
    const authed = await read(pages.observed_authenticated.file);
    report.authenticated_excerpt = authed.text.slice(0, 600);
    check('authenticated_reports_mode', /导入本机浏览器配置/.test(authed.text));
    check('authenticated_reports_role', /已登录/.test(authed.text));
    check('authenticated_reports_count', /写入 cookie 4 个/.test(authed.text));
    check('authenticated_names_the_heuristic', /启发式形状/.test(authed.text));
    check('authenticated_carries_the_boundary', /不是权限证明/.test(authed.text));

    // 3. imported but empty: distinguishable from both
    const empty = await read(pages.observed_unauthenticated.file);
    report.empty_excerpt = empty.text.slice(0, 600);
    check('empty_reports_no_usable_cookie', /没有可用 cookie/.test(empty.text));

    // 4. the export stays inert: no script or image survived the conversion
    for (const [name, page] of Object.entries(pages)) {
      const dom = await read(page.file);
      check(`no_script_element_${name}`, dom.scriptCount === 0, String(dom.scriptCount));
      check(`no_img_element_${name}`, dom.imgCount === 0, String(dom.imgCount));
    }

    // 5. the three pages genuinely differ
    const texts = new Set([none.text, empty.text, authed.text]);
    check('three_states_render_differently', texts.size === 3, String(texts.size));

    report.status = failures.length ? 'failed' : 'passed';
  } catch (error) {
    report.status = 'failed';
    report.failure_class = String(error?.message || 'session_report_html_failed').slice(0, 200);
  }

  fs.writeFileSync(resultPath, JSON.stringify(report, null, 2));
  try { win.destroy(); } catch {}
  try {
    fs.rmSync(work, { recursive: true, force: true });
    report.work_dir_removed = true;
  } catch { report.work_dir_removed = false; }
  app.exit(report.status === 'passed' ? 0 : 1);
}

app.disableHardwareAcceleration();
app.setPath('userData', profilePath);
fs.mkdirSync(profilePath, { recursive: true });
app.whenReady().then(main).catch((error) => {
  try {
    fs.writeFileSync(resultPath, JSON.stringify({
      status: 'failed',
      failure_class: String(error?.message || 'e2e_failed').slice(0, 200),
    }, null, 2));
  } catch {}
  app.exit(1);
});
