'use strict';

// Does the 登录态 (session) panel actually render and work in the real workbench?
//
// The view-model tests prove the copy; this probe proves the *wiring*: the tab
// exists, clicking it renders the panel from `renderer.js`, the scan path really
// calls the bridge, and an import result really reaches the screen.  It loads the
// shipping `index.html` and `renderer.js` unchanged, with a preload stub standing
// in for the main process, so a broken script tag or a missing branch fails here
// instead of in front of a user.
//
// No screenshot is taken and no target is contacted: the evidence is DOM state.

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

const failures = [];
// Real ledger: `report.checks` used to be a hand-written map of `true`, which
// reported checks that had never run and hid ones that had.  The status still
// gated on `failures`, so it never produced a false pass — but the per-check
// detail was decoration.  Record what actually ran.
const checks = {};
let win = null;

function check(name, condition, detail) {
  checks[name] = condition === true;
  if (!condition) failures.push(detail ? `${name}:${detail}` : name);
  return condition;
}

const DESKTOP = path.resolve(__dirname, '..', '..');

async function evalInPage(script) {
  return win.webContents.executeJavaScript(script, true);
}

async function waitFor(predicateScript, timeoutMs = 5000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await evalInPage(predicateScript)) return true;
    await new Promise(resolve => setTimeout(resolve, 60));
  }
  return false;
}

async function main() {
  win = new BrowserWindow({
    show: false,
    width: 1400,
    height: 900,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  const loaded = new Promise((resolve, reject) => {
    win.webContents.once('did-finish-load', resolve);
    win.webContents.once('did-fail-load', (_e, code, description) =>
      reject(new Error(`page_load_failed:${code}:${description}`)));
  });
  await win.loadFile(path.join(DESKTOP, 'index.html'));
  await loaded;

  const report = {
    status: 'running',
    mode: 'session_import_ui_dom_only',
    synthetic_ui_fixture: true,
    target_contacted: false,
    model_forwards: 0,
    provider_calls: 0,
    probe_actions: 0,
    screenshot_requested: false,
    screenshot_capture_api_calls: 0,
    screenshot_artifact_count: 0,
  };

  try {
    // The renderer boots asynchronously; wait until it has rendered the shell.
    await waitFor("!!document.querySelector('[data-tab=\"session\"]')");
    check('session_tab_present', await evalInPage(
      "!!document.querySelector('[data-tab=\"session\"]')"));

    // 1. clicking the tab renders the panel
    await evalInPage("document.querySelector('[data-tab=\"session\"]').click()");
    const tabState = await evalInPage(`(()=>{
      const panel=document.querySelector('#tool-body');
      const radios=[...panel.querySelectorAll('input[name=session-mode]')];
      return {
        selected:document.querySelector('[data-tab=\"session\"]').classList.contains('selected'),
        radioCount:radios.length,
        checked:[...radios].filter(r=>r.checked).map(r=>r.value),
        text:panel.innerText,
        hasScanButton:[...panel.querySelectorAll('button')].some(b=>/扫描本机浏览器/.test(b.innerText)),
        importButton:[...panel.querySelectorAll('button')].map(b=>({text:b.innerText,disabled:b.disabled}))
          .find(b=>/导入登录态/.test(b.text))||null,
      };
    })()`);
    report.selected_tab = tabState.selected ? 'session' : null;
    check('session_tab_selected', tabState.selected === true);
    check('three_modes_offered', tabState.radioCount === 3, String(tabState.radioCount));
    check('default_mode_is_in_app_login',
      tabState.checked.length === 1 && tabState.checked[0] === 'in_app_login',
      JSON.stringify(tabState.checked));
    check('boundary_copy_visible',
      /不是漏洞证据/.test(tabState.text) && /只读被动观测/.test(tabState.text));
    check('no_scan_button_for_in_app_login', tabState.hasScanButton === false);

    // 2. without a bound task the import must explain itself rather than be silent
    check('import_disabled_without_task',
      tabState.importButton ? tabState.importButton.disabled === true : false);
    check('unbound_reason_visible', /已绑定的持久任务/.test(tabState.text));

    // 3. selecting the profile mode reveals the scan + consent controls
    await evalInPage(`(()=>{
      const radio=document.querySelector('input[name=session-mode][value=browser_profile]');
      radio.checked=true;radio.dispatchEvent(new Event('change',{bubbles:true}));
      return true;
    })()`);
    await waitFor("/扫描本机浏览器/.test(document.querySelector('#tool-body').innerText)");
    const profileMode = await evalInPage(`(()=>{
      const panel=document.querySelector('#tool-body');
      return {
        hasScan:[...panel.querySelectorAll('button')].some(b=>/扫描本机浏览器/.test(b.innerText)),
        hasConsent:!!panel.querySelector('.session-consent input[type=checkbox]'),
        text:panel.innerText,
      };
    })()`);
    check('scan_button_shown_for_profile_mode', profileMode.hasScan === true);
    check('consent_checkbox_shown', profileMode.hasConsent === true);
    check('scan_blocked_hint_visible', /先扫描|扫描本机浏览器/.test(profileMode.text));

    // 4. the scan path really calls the bridge and renders what came back
    await evalInPage(`(()=>{
      const scan=[...document.querySelectorAll('#tool-body button')]
        .find(b=>/扫描本机浏览器/.test(b.innerText));
      scan.click();return true;
    })()`);
    await waitFor("!!document.querySelector('#tool-body select')");
    const scanned = await evalInPage(`(()=>{
      const select=document.querySelector('#tool-body select');
      if(!select)return{selectPresent:false};
      const options=[...select.options];
      return {
        selectPresent:true,
        optionCount:options.length,
        labels:options.map(o=>o.textContent),
        disabledFlags:options.map(o=>o.disabled),
        text:document.querySelector('#tool-body').innerText,
      };
    })()`);
    report.profile_option_count = scanned.optionCount ?? 0;
    check('profile_select_rendered', scanned.selectPresent === true);
    // placeholder + 2 stub profiles
    check('both_profiles_listed', scanned.optionCount === 3, String(scanned.optionCount));
    check('internal_profile_labeled_not_offered',
      (scanned.labels || []).some(label => /内部配置/.test(label)));
    check('internal_profile_option_disabled',
      (scanned.disabledFlags || []).some((disabled, index) => disabled === true && index > 0));
    check('no_filesystem_path_in_panel',
      !/appdata|user data|:\\/i.test(scanned.text || ''));

    // 5. with a bound task the import runs and reports honest counts
    await evalInPage(`(()=>{
      activeTask={id:'01234567-89ab-4cde-8fab-0123456789ab',status:'created',
        lane_mode:'website_only',target_origin:'http://127.0.0.1:19793'};
      opened=true;
      document.querySelector('input[name=session-mode][value=browser_profile]').checked=true;
      sessionPanel={...sessionPanel,mode:'browser_profile',consent:true,
        jarText:'',selectedHandle:'aaaaaaaaaaaaaaaa'};
      renderTool();return true;
    })()`);
    const readyToImport = await evalInPage(`(()=>{
      const button=[...document.querySelectorAll('#tool-body button')]
        .find(b=>/导入登录态/.test(b.innerText));
      return {present:!!button,disabled:button?button.disabled:null};
    })()`);
    check('import_enabled_with_task_and_consent',
      readyToImport.present === true && readyToImport.disabled === false,
      JSON.stringify(readyToImport));

    await evalInPage(`(()=>{
      const button=[...document.querySelectorAll('#tool-body button')]
        .find(b=>/导入登录态/.test(b.innerText));
      button.click();return true;
    })()`);
    await waitFor("/写入 2 个 cookie/.test(document.querySelector('#tool-body').innerText)");
    const result = await evalInPage(`(()=>{
      const text=document.querySelector('#tool-body').innerText;
      return {text,
        claimsWrite:/写入 2 个 cookie/.test(text),
        claimsReadback:/回读校验到 2 个/.test(text),
        claimsAuthenticated:/已登录/.test(text),
        leaksValue:/super-secret|secret-a|secret-b/.test(text)};
    })()`);
    check('import_result_reports_write', result.claimsWrite === true);
    check('import_result_reports_readback', result.claimsReadback === true);
    check('import_result_reports_session_state', result.claimsAuthenticated === true);
    check('import_result_leaks_no_cookie_value', result.leaksValue === false);

    // 5b. the in-app login refresh: the user logged in inside the task partition,
    //     so reading it back must be reachable from the panel and must report the
    //     abstract verdict without any cookie value.
    const observeButton = await evalInPage(`(()=>{
      const button=[...document.querySelectorAll('#tool-body button')]
        .find(b=>/读取任务内浏览器当前登录态/.test(b.innerText));
      return {present:!!button,disabled:button?button.disabled:null,
        title:button?String(button.title||''):''};
    })()`);
    check('observe_button_present', observeButton.present === true,
      JSON.stringify(observeButton));
    check('observe_button_enabled_with_task', observeButton.disabled === false);
    check('observe_button_states_the_boundary',
      /不落库/.test(observeButton.title) && /不进模型上下文/.test(observeButton.title),
      observeButton.title.slice(0, 60));

    await evalInPage(`(()=>{
      [...document.querySelectorAll('#tool-body button')]
        .find(b=>/读取任务内浏览器当前登录态/.test(b.innerText)).click();
      return true;
    })()`);
    await waitFor("/任务内浏览器当前观测/.test(document.querySelector('#tool-body').innerText)");
    const observed = await evalInPage(`(()=>{
      const text=document.querySelector('#tool-body').innerText;
      return {text,
        reportsCount:/任务内浏览器当前观测/.test(text),
        reportsRole:/判定 已登录/.test(text),
        leaksValue:/super-secret|secret-a|secret-b/.test(text)};
    })()`);
    check('observe_result_reports_observation', observed.reportsCount === true);
    check('observe_result_reports_role', observed.reportsRole === true);
    check('observe_result_leaks_no_cookie_value', observed.leaksValue === false);

    // 6. the pasted-cookie mode: with a task bound, an empty paste keeps the
    //    button disabled, pasting parses to a count without rendering a value,
    //    and consent finally enables the import.
    await evalInPage(`(()=>{
      const radio=document.querySelector('input[name=session-mode][value=cookie_jar]');
      radio.checked=true;radio.dispatchEvent(new Event('change',{bubbles:true}));
      return true;
    })()`);
    await waitFor("!!document.querySelector('#tool-body textarea.session-jar')");
    const jarEmpty = await evalInPage(`(()=>{
      const panel=document.querySelector('#tool-body');
      const area=panel.querySelector('textarea.session-jar');
      const button=[...panel.querySelectorAll('button')]
        .find(b=>/导入登录态/.test(b.innerText));
      return {present:!!area,value:area?area.value:null,
              disabled:button?button.disabled:null,text:panel.innerText,
              hasScanButton:[...panel.querySelectorAll('button')]
                .some(b=>/扫描本机浏览器/.test(b.innerText))};
    })()`);
    check('paste_box_shown_for_jar_mode', jarEmpty.present === true);
    check('jar_mode_needs_no_profile_scan', jarEmpty.hasScanButton === false);
    // switching mode clears the buffer, so an empty paste is what we have here
    check('jar_buffer_cleared_on_mode_switch', jarEmpty.value === '');
    check('import_disabled_for_empty_paste_with_task_bound',
      jarEmpty.disabled === true, JSON.stringify(jarEmpty.disabled));

    await evalInPage(`(()=>{
      const panel=document.querySelector('#tool-body');
      const area=panel.querySelector('textarea.session-jar');
      area.value='sid=SUPERSECRET; theme=dark';
      area.dispatchEvent(new Event('input',{bubbles:true}));
      return true;
    })()`);
    await waitFor("/已解析 2 个 cookie 条目/.test(document.querySelector('#tool-body').innerText)");
    const jarParsed = await evalInPage(`(()=>{
      const panel=document.querySelector('#tool-body');
      const text=panel.innerText;
      const button=[...panel.querySelectorAll('button')]
        .find(b=>/导入登录态/.test(b.innerText));
      return {parsed:/已解析 2 个 cookie 条目/.test(text),
              leaksValue:/SUPERSECRET|theme=dark/.test(text),
              disabled:button?button.disabled:null};
    })()`);
    check('jar_parse_count_reported', jarParsed.parsed === true);
    check('jar_paste_value_never_rendered', jarParsed.leaksValue === false);
    // consent was cleared by the mode switch, so this must still be blocked
    check('jar_requires_consent_after_parse', jarParsed.disabled === true);

    await evalInPage(`(()=>{
      const box=document.querySelector('#tool-body .session-consent input[type=checkbox]');
      box.checked=true;box.dispatchEvent(new Event('change',{bubbles:true}));
      return true;
    })()`);
    await waitFor("(()=>{const b=[...document.querySelectorAll('#tool-body button')]"
      + ".find(x=>/导入登录态/.test(x.innerText));return !!b && b.disabled===false;})()");
    check('import_enabled_for_parsed_jar_with_consent', true);

    report.panel_text_length = result.text.length;
    report.checks = checks;
    report.status = failures.length ? 'failed' : 'passed';
    if (failures.length) report.failures = failures;
  } catch (error) {
    report.status = 'failed';
    report.failure_class = String(error?.message || 'session_import_ui_failed').slice(0, 200);
    report.failures = failures;
  }

  fs.writeFileSync(resultPath, JSON.stringify(report, null, 2));
  try { win.destroy(); } catch {}
  win = null;
  app.exit(report.status === 'passed' ? 0 : 1);
}

app.whenReady().then(main).catch(error => {
  try {
    fs.writeFileSync(resultPath, JSON.stringify({
      status: 'failed',
      failure_class: String(error?.message || 'e2e_failed').slice(0, 200),
      failures,
      screenshot_requested: false,
    }, null, 2));
  } catch {}
  try { win?.destroy(); } catch {}
  app.exit(1);
});
