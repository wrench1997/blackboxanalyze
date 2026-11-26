'use strict';
// Stub of the real preload bridge, sufficient to boot renderer.js.
//
// The renderer touches only two members (`call` and `onEvent`), so the probe can
// stand in for the whole main process and still exercise the real UI code.  The
// canned replies below are declared `synthetic_ui_fixture` in the report: this
// proves rendering and wiring, not a real credential read.

const { contextBridge } = require('electron');

const PROFILES = [
  {
    handle: 'aaaaaaaaaaaaaaaa', family: 'chrome', family_label: 'Google Chrome',
    label: 'Default', display_name: 'Google Chrome · Default', importable: true,
    internal_profile: false, unavailable_reason: null,
    cookies_db_present: true, cookies_size_bucket: 'small',
    cookies_last_write: 'today', dpapi_master_key_present: true,
    path_disclosed: false,
  },
  {
    handle: 'bbbbbbbbbbbbbbbb', family: 'chrome', family_label: 'Google Chrome',
    label: 'System Profile', display_name: 'Google Chrome · System Profile',
    importable: false, internal_profile: true,
    unavailable_reason: 'internal_profile', cookies_db_present: false,
    cookies_size_bucket: 'absent', cookies_last_write: 'unknown',
    dpapi_master_key_present: true, path_disclosed: false,
  },
];

const calls = [];

contextBridge.exposeInMainWorld('workbench', {
  async call(kind, data) {
    calls.push(kind);
    if (kind === 'health') {
      return {
        status: 'ready', online: false, version: '0.1.8',
        planner_contract_version: 'deepseek-plan-json-schema-v1',
        planner_contract_status: 'current',
        deepseek_provider: 'public_gateway', deepseek_provider_status: 'configured',
        task_lane_mode_api_version: 'task-lane-mode-v1', task_lane_schema_status: 'current',
        authorized_passive_scope_api_version: 'authorized-passive-scope-v1',
      };
    }
    if (kind === 'session-profiles') {
      return { schema: 'bba-browser-profile-directory-v1', profiles: PROFILES,
        family_absent: ['brave', 'chromium'], importable_count: 1, path_disclosed: false };
    }
    if (kind === 'task-session-import') {
      return {
        schema: 'bba-task-session-intake-v1.audit',
        mode: data?.request?.mode || 'in_app_login',
        origin: 'http://127.0.0.1:19793',
        installed_cookie_count: 2, verified_cookie_count: 2,
        auth: { auth_state: 'observed', session_role_class: 'authenticated',
          cookie_count_bucket: 'few', classification_basis: 'cookie_name_shape_heuristic_v1' },
        session_secret_persisted: false, raw_cookie_persisted: false,
      };
    }
    if (kind === 'task-session-observe') {
      return {
        task_id: data?.task_id, observed_cookie_count: 3, imported_cookie_count: 3,
        auth_state: 'observed', session_role_class: 'authenticated',
        recorded_event: { kind: 'session_import_observed', duplicate: false },
      };
    }
    if (kind === 'tasks-list') return { tasks: [], next_offset: null };
    return {};
  },
  onEvent() { /* the probe drives state directly */ },
});
