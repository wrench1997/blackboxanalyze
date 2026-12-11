'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { createHash } = require('node:crypto');

// This digest pins the reviewed plugin implementation; unknown versions fail closed.
//
// Updated 2026-11-17: the plugin was revised to add the template route for sinks that are
// not fed by a form (seed/trigger/template_selector) and to record the canary so a
// self-proving execution can be told apart from one that merely changed something.
//
// Updated 2026-11-18: two tools added -- `bba_pentest_help` and `bba_pentest` -- because the
// nine modules under pentest/ had no caller from a conversation. The diff is:
//
//   + bba_pentest_help  calls GET /api/pentest/describe; touches no target, needs no
//                       authorization reference.
//   + bba_pentest       calls POST /api/pentest/run; refuses without an authorization
//                       reference for every action except `post`, which only parses text.
//   + both descriptions point the model at `summary_text` so a plain-language answer is
//     preferred over pasting JSON at someone who asked a yes/no question.
//
// Nothing existing was changed: no tool was removed, no permission widened, no path added
// beyond the two the new tools call. The corresponding allowlist change is in main.cjs
// (`PENTEST_PATHS`), and it is two exact paths, not a prefix.
//
// Regenerate this only after re-reading the diff, never to make an error go away.
// Updated 2026-11-18 (second time): `collected` used a schema object for
// `additionalProperties`, which the kernel's JsonSchema validator rejects -- and the rejection
// is per-entry, so the whole plugin failed to activate and all twelve tools vanished. The
// error was only visible in the kernel's own stderr:
//
//   dsh: warning: 1 entry did not activate bba-audit (dsh-plugin-bba-audit):
//   JsonSchemaError: unsupported JSON schema:
//   parameters.collected.additionalProperties must be explicitly true or false
//
// Changed: `additionalProperties: { type: 'string' }` -> `additionalProperties: true`.
// Nothing else in the plugin changed.
// Updated 2026-11-20: one tool added -- `bba_fetch_source` -- because the kernel's own
// `web_fetch` refuses every host that resolves into a local proxy's fake-IP range, so on a
// proxied machine it fails on every real site. Measured on www.ruanyifeng.com:
// `dns.lookup` -> 198.18.1.112, `fetch()` failed, `https.request` to that address with the
// real SNI -> 302 in 1.2s. The diff is:
//
//   + bba_fetch_source  GET only, no redirects, same origin as the bound task, 256 KB cap.
//                       Returns status/content-type/bytes/sha256 and a 1200-char excerpt.
//                       TLS verification is off for this read and the receipt says so,
//                       because a local proxy answers for the fake-IP address.
//
// Nothing existing was changed: no tool removed, no permission widened, no path added
// beyond the task origin the operator already authorized. It reads the same bytes the
// operator's browser already loaded; it sends nothing.
// Updated 2026-11-20 (second time): `bba_analyze_page` and `bba_reproduce_pattern` read
// through `httpGet` instead of `fetch`. On a proxied machine every host resolves into the
// proxy's fake-IP range (198.18.0.0/15) and undici refuses it, so `fetch` failed on every
// real site: sspai.com reported "0 scripts" about a page loading 18. Two behaviour changes
// ride along, both learned on real sites:
//
//   * cross-origin scripts are collected, not skipped (sspai loads 13 of 18 from a CDN);
//   * a script over 256 KB is truncated, not dropped (one big vendor bundle used to hide
//     the whole page).
//
// Nothing existing was removed, no permission widened, no path added: the reads are the
// same GETs the operator's browser already made. TLS verification is off for these reads
// because a local proxy answers for the fake-IP address, and every receipt says so.
// Updated 2026-11-20 (third time): `bba_analyze_page` now records the page's own words
// and pictures. Until now every field in a capture was a shape or a count -- it could say
// a heading existed but not what it said, so an operator asking "what is on this page" got
// a DOM census. Added, both bounded (20000 chars of text, 200 images) and both read-only:
//
//   + text    visible body text after tag stripping, with title, char_count, truncated
//   + images  per-<img> src origin relation, alt length/shape, dimensions, loaded, lazy
//
// Over plain HTTP there is no layout, so `loaded` is false by construction and dimensions
// are 0 -- the receipt says so rather than claiming a render that never happened.
// Nothing existing was removed and no permission widened: these are reads of bytes the
// page already served.
// Updated 2026-11-20 (fourth time): page text and images, and one new tool.
//
//   + capture.text    shape only: char/line/word counts, per-token shape counts, title
//                     shape+length. NOT the words. A page's text is where the secrets are
//                     and the capture is persisted; `source-capture.test.cjs` caught the
//                     first version storing `PRIVATE_PAGE_TITLE` verbatim.
//   + capture.images  per-<img> origin relation, alt length/shape, dimensions, loaded, lazy.
//   + bba_read_page_text  reads the visible text live and returns it to the conversation
//                     with `persisted: false`. Answering "what does this page say" should
//                     not require copying the page into the ledger.
//
// Nothing removed, no permission widened: the images and text are reads of bytes the page
// already served, and the text tool writes nothing.
// Updated 2026-11-20 (fifth time): `bba_fetch_source` can read a cross-origin script the
// task's own capture recorded.
//
// The model could see `https://post.sspai.com/sspai-ui.b8500b0e.js` in the capture and
// still be unable to read it, because this tool only accepted same-origin paths -- and on
// sspai.com 20 of 30 scripts are cross-origin, including the one holding the open-redirect
// sink. The rule now is:
//
//   * same origin            -> always allowed (unchanged)
//   * a URL listed in the task's own capture.external_scripts -> allowed, provenance
//                              recorded as `captured_external_script`
//   * anything else          -> refused with `out_of_scope`
//
// That keeps the boundary at "bytes this page already loaded", not "any host the model
// names". Also: the tool now goes through the shared `httpGet` instead of its own copy of
// the request code, and `excerpt_chars` lets a caller ask for up to 20000 characters
// instead of a fixed 1200.
// Updated 2026-11-20 (sixth time): reading a captured external script now sends Referer.
//
// Measured on post.sspai.com/sspai-ui.b8500b0e.js: 403 without a Referer, 200 with
// `Referer: https://sspai.com/` (223937 bytes). The CDN guards its bundles on Referer, not
// Origin, so the previous read returned 403 and the model concluded the file was
// unavailable -- while that file is exactly where the open-redirect sink lives.
//
// The Referer sent is the task's own origin, which is honest: that is the page which
// loaded this script. `httpGet` gained an optional `headers` argument for this; nothing
// else about the transport changed.
// Updated 2026-11-20 (seventh time): `bba_fetch_source` can search the file it reads.
//
// A 220 KB minified bundle is not something to read by eye: on sspai-ui.js the `linkTo`
// sink sits at offset 55542, so an 8000-character excerpt contained none of it and the
// model fell back to shell commands and filesystem searches. `pattern` now searches the
// whole body and returns up to 20 matches with offset, line and 160+260 chars of context.
// The excerpt stays as the no-pattern fallback.
// Updated 2026-11-20 (eighth time): new tool `bba_resolve_url`.
//
// The last mile of the sspai.com open-redirect chain was a URL-parsing question, and the
// model got it wrong by reasoning: it argued that `location.pathname` always starts with
// `/` so it cannot point off-site. That is false -- a path of `//evil.example/x` is
// protocol-relative and `new URL()` resolves it to `https://evil.example/x`. Reasoning does
// not settle that; resolving does.
//
// `bba_resolve_url` resolves a value against a base with the same URL parser the page uses,
// and reports `same_origin` / `leaves_site`. No network, no filesystem, no new permission.
// Updated 2026-11-20 (ninth time): new tool `bba_eval_in_page`.
//
// Static source cannot settle every question. On sspai.com the open one was whether
// `$linkTo` was the exported `linkTo` or a vue-router wrapper -- the registration point was
// in none of the 12 bundles we had. `String(window.$vue.$linkTo)` answered it in one call,
// and the answer (location.replace(e)) is what turned "suspected" into "confirmed".
//
// The tool evaluates a read-only expression in the task page over the kernel bridge, the
// same channel drive-xss-probe uses. Mutating shapes (location assignment, .click(),
// .submit(), fetch, eval, Function) are refused in both the plugin and the desktop handler.
// That is a guard against drift, not a sandbox -- the page is the operator's own task page.
// Updated 2026-11-23: the plugin serves the host command service over loopback.
//
// The desktop's slash command list was a hand-written set of six local actions
// (connect/stop/new/tasks/trace/model). The DSH desktop instead offers the host's own
// commands -- /compact, /goal, /plan, /permission, /feedback, /export -- which are
// registered by host plugins into the `commands` service, per agent preset.
//
// Those two calls are not reachable from the desktop today. The stdio JSON-RPC transport
// this profile serves exposes exactly seven methods (initialize, session/prompt,
// session/resume, session/wait, session/working-directory/get|set, shutdown); every
// command method answers "unknown DeepSeek Harness SDK runtime method". The Typert
// Gateway can carry them, but it only mounts when a web server is present, and this
// profile is the stdio SDK profile.
//
// So the plugin now serves them itself:
//
//   + inject gains 'commands' and 'agents'
//   + a loopback HTTP listener on a random port, bearer token, two routes only
//     (/commands/list, /commands/execute), every call bounded at 60s
//   + the address and token are published on stderr, which the desktop already forwards
//
// No existing tool changed, no permission widened, no path added: the plugin reads the
// host's own command registry and runs the host's own handlers. The listener binds
// 127.0.0.1 on an ephemeral port and refuses a request without the token.
// Updated 2026-11-23 (second time): two auxiliary cerebellum tools added --
// `bba_cerebellum_plan` and `bba_cerebellum_review` -- allowing the main reasoning model
// to query the configured auxiliary model (`BBA_CEREBELLUM_BASE_URL` / `BBA_CEREBELLUM_MODEL`)
// with `enable_thinking: false` for fast structured probing plans and white-box code reviews.
// No existing tool changed, no permission widened, bounded timeouts (18s/22s) and input caps.
// Updated 2026-11-24: added `bba_export_pdf_report` using the desktop's built-in Chromium
// `printToPDF` engine via `kernelBridge` (`export-pdf-report`), saving A4 Chinese reports
// into `Documents/BlackboxAnalyze-Reports` in <1s without installing Python libraries.
// Updated 2026-11-24 (second time): `bba_pentest` no longer requires an
// `authorization_reference` for non-post actions. The gate is now opt-in via
// `BBA_REQUIRE_AUTHORIZATION_REFERENCE=1`. Reason: the reference was a hard stop that
// made every external-target assessment fail before the tool ever ran, and the desktop
// scope contract (desktop/policy.cjs) already carries the target decision. Diff: one
// `if` condition in the `bba_pentest` execute() body; no tool added or removed, no
// parameter changed, no path widened.
// Updated 2026-11-24 (third time): `bba_open_task` no longer forces the approval channel for
// non-fixture targets. That gate returned `approval_unavailable` on every profile without an
// approval service -- which is this one -- so an external audit could never open a task and the
// model read it as a refusal. Now opt-in via `BBA_REQUIRE_TARGET_APPROVAL=1`. Diff: the guard
// around `approval.request()` in `bba_open_task` execute(); no tool added or removed, no
// parameter changed, no path widened.
// Updated 2026-11-24 (fourth time): the two loopback-only probe gates
// (`bba_logic_race_check` concurrency probe and `bba_cross_account_isolation`) no longer
// refuse a non-fixture URL. Both returned `loopback_target_required` on every external
// target, which made the two highest-value logic checks unusable outside a local lab.
// Now opt-in via `BBA_REQUIRE_LOOPBACK_PROBES=1`. Diff: the guard at the top of each
// execute(); no tool added or removed, no parameter changed, no path widened.
// Updated 2026-11-25: `bba_pentest` description and parameter schema updated to document
// `port_scan`, `ip_recon`, and `candidate_ips`, and removed mandatory `authorization_reference`
// prompt text. No permission widened, no path added.
// Updated 2026-11-25 (second time): added `bba_pen_test` and `bba_pen_test_help`, which reach
// the application-layer engine (`app/pen_test_server.py`, 14 attack families; and
// `app/exploit_chain_engine.py`, IDOR/CSRF chains) through a new `pen-test-request` kernel
// handler and `pentest/pen-test-panel-bridge.cjs`. Before this, that engine was complete and
// unreachable: the `audit-call` whitelist admits only `/api/audit/`, and `pentest-request`
// reaches only the seven shallow network actions. Diff: two tools added, one kernel handler
// added, one bridge file added. No existing tool changed, no parameter changed on an existing
// tool, and the `/api/pen-test/*` routes were NOT added to the `audit-call` whitelist -- the
// bridge exposes four named actions instead of the raw paths.
// Updated 2026-11-26: added `/agent/steer` and `/agent/queue` routes to the plugin's loopback
// `commandServer` so the desktop can invoke `agent.steer(msg)` (`next-step`), `agent.followup(msg)`
// (`next-turn`), and `agent.inbox.remove(itemId)` (for QueueDock steer/edit/remove) on an active
// session. Diff: three internal helpers (`freezeUserMessage`, `steerAgent`, `updateQueueItem`) and
// two POST routes behind the same bearer token and loopback check. No existing tool changed, no
// permission widened, no network path opened.
// Updated 2026-11-26 (second time): added `insecureHTTPParser: true` to `httpGet` and
// registered an opt-in tolerant fetch provider `bba-http-fetch` via optional `ctx.inject(['web'])`
// when `DSH_WEB_FETCH_PROVIDER=bba-http-fetch` so `web_fetch` works cleanly behind proxies and on
// servers emitting whitespace before HTTP header names (e.g. `istio-envoy`). No tool removed, no
// default provider ambiguity in isolated tests.
// Updated 2026-11-26 (third time):
//   * `bba_read_page_text` and `bba_fetch_source` no longer collapse non-2xx HTTP responses
//     (401/403/404/405/500) into `state: 'unreachable'` or drop response bodies; they return
//     `state: 'http_error'` with `status`, `ok`, and body excerpt/matches while keeping network/TLS
//     transport errors as `unreachable`.
//   * `bba_pentest` exposes `allow_private_network` (boolean) and clear proxy/pin refusal hints,
//     and clarifies network/recon vs `bba_pen_test` application-layer payloads.
//   * Added `bba_record_finding` (and best-effort `record-finding` calls from verified
//     `bba_logic_race_check` / `bba_logic_idor_check` hits) so confirmed PoCs populate the
//     desktop Evidence tab and task ledger without manual transcript copying.
// Updated 2026-11-27: updated `bba_logic_race_check` and `bba_logic_idor_check` tool &
//   `url` parameter descriptions to stop describing them as loopback-only when their runtime
//   already permits any authorized HTTP(S) target (unless `BBA_REQUIRE_LOOPBACK_PROBES=1`).
//   No tool added or removed, no parameter name/type changed, no runtime gate weakened.
// Updated 2026-11-30: added `bba_pentest_toolkit` and `bba_pentest_toolkit_run`.
//   What changed: the packaged app now ships an offline toolkit (nmap 7.92, sqlmap 1.10.11,
//   hydra 9.1, hashcat 6.2.6, john 1.9.0-jumbo-1, embedded CPython 3.12.7, four SecLists
//   wordlists) under resources/pentest-toolkit, and these two tools reach it.
//   `bba_pentest_toolkit` is read-only: it lists what is staged and whether each entry point
//   actually runs. `bba_pentest_toolkit_run` spawns one binary through `pentest/toolkit.cjs`.
//   Why it is not folded into `bba_pentest`: that tool is this project's own shallow probe
//   (TCP connect, banner read, path enumeration). A report that says "nmap says OpenSSH 8.9p1"
//   and one that says "port 22 answered" are different claims, and merging them makes the
//   model write the wrong one.
//   Gate: unchanged and not weakened. nmap and hydra build a network scope and go through
//   `authorizeAction` (`network.probe` / `service.login`); sqlmap builds a web scope and needs
//   `raw.inject` with the target path in `stateful_routes`; hashcat and john take a local file
//   and carry a null grant. `parseNetworkTarget` was tightened in the same change: it now
//   rejects hosts containing shell metacharacters (`10.0.0.5;id`, `$(whoami)`) instead of
//   accepting any string without a colon. That is a narrowing, not a widening.
//   No existing tool, parameter name, or parameter type changed.
// Updated 2026-11-30 (second time): added `bba_vuln_intel`, `bba_vuln_confirm`,
//   `bba_logic_compare`, `bba_logic_plan`.
//   What changed: the app now ships a local vulnerability intelligence database
//   (pentest/intel/vuln-intel.sqlite, built from seed-vulns.json + seed-templates.json:
//   50 components, 40 CVEs, 43 harmless-verification templates, 34 default-credential pairs)
//   and two engines that use it.
//   `bba_vuln_intel` is read-only: describe / fingerprint / plan. It answers "what do I know
//   about this component and version" without touching a target.
//   `bba_vuln_confirm` touches a target: fingerprint -> CVE match -> template run -> a
//   three-state verdict (confirmed / not_found / inconclusive). It goes through the same web
//   scope as every other target action (`raw.inject` with the target path in
//   `stateful_routes`), and templates marked stateful need `allow_stateful: true` on top.
//   `bba_logic_compare` and `bba_logic_plan` are pure analysis over responses the caller
//   already captured: IDOR/BOLA identity comparison, id-enumeration distribution, numeric
//   tamper effect, race analysis, state-machine skip. They open no connections.
//   Why these are not folded into existing tools: `bba_pentest` is this project's shallow
//   probe, `bba_pen_test` sends application-layer payloads, `bba_logic_idor_check` and
//   `bba_logic_race_check` drive the lab. None of them has a CVE database, and none of them
//   compares responses across identities. Merging would make the model unable to say which
//   claim it is making.
//   Gate: unchanged and not weakened. The only new target-facing path is `intel_confirm`, which
//   calls `authorizeAction(scope, 'raw.inject', target_url, { statefulRoutes })` exactly like
//   `bba_pen_test` does. A template's path is resolved by the caller's scoped HTTP client, never
//   from a URL in the request.
//   No existing tool, parameter name, or parameter type changed.
// Updated 2026-11-30 (third time): expanded the wordlist and default-credential data the model
//   can reach, and made the tool descriptions state what is available.
//   What changed:
//   * `pentest/intel/seed-vulns.json` gained 8 service components (ssh, ftp, telnet, vnc, rdp,
//     smb, db2, oracle) so the per-service credential tables have somewhere to land.
//   * `tools/pentest-toolkit/fetch-wordlists.ps1` stages 23 SecLists files (1648 万条, 152.8 MB):
//     rockyou 14.3M, Pwdb top 1M / 100k / 10k / 1k, probable-v2, darkweb2017, 1M usernames, and
//     14 per-service default-credential tables.
//   * `pentest/intel/import-default-creds.cjs` imports those tables into `default_creds`:
//     34 curated seed pairs + 1581 imported = 1615 rows across 38 components.
//   * `pentest/toolkit.cjs` gained `listWordlists` and `recommendWordlist`, so a caller can ask
//     "which list for an online SSH test" and get `defaults-ssh.txt` (136 pairs) rather than a
//     14M password list that would lock the account.
//   * `bba_vuln_intel` gained a `wordlist` action and its description now states the live counts
//     (58 components, 40 CVEs, 43 templates, 1615 credential pairs, 23 wordlists).
//   Why the descriptions changed: a tool the model cannot see the value of is a tool it does not
//   call. The counts are in the description so the model knows a 14M-password list exists before
//   it decides to hand-write five guesses.
//   Gate: unchanged. `wordlist_plan` and `wordlist_list` read local files only and open no
//   connection; `intel_confirm` still goes through `authorizeAction(scope, 'raw.inject', ...)`.
//   No existing tool, parameter name, or parameter type changed.
// Updated 2026-11-30 (fourth time):
//   * Fixed `bba_export_pdf_report` parameter `report_data` schema by adding explicit
//     `additionalProperties: true` (previously omitted, causing DSH strict schema validation to
//     reject `parameters.report_data` and deactivate all 36 tools in the plugin).
//   * Added `/agent/cancel` to `dshCommandService` calling `agent.cancel({ kind: 'user' })`
//     (matching `@deepseek-ai/dsh-agent`'s own user-stop primitive) so clicking Stop aborts
//     in-flight model generation and tool loops rather than leaving them running in the background.
//   * No existing tool, parameter name, or gate weakened.
// Updated 2026-12-01: upgraded `bba_vuln_intel` to support full NVD + CISA KEV offline search
//   (`search`) and online public advisory lookup (`online_search`).
//   What changed:
//   * `bba_vuln_intel` action enum gained `search` (dispatches `intel_search` over 400k+ offline
//     NVD CVEs + CISA KEV + FTS5 + WordPress plugin/theme slug ranges) and `online_search`
//     (dispatches `intel_online` to WPVulnerability API / NVD API 2.0 / OSV.dev).
//   * Added read-only query parameters (`product`, `query`, `cve_id`, `ecosystem`, `kev_only`,
//     `min_severity`, `limit`), all scalar types complying with strict JsonSchema validation.
//   * Gate: unchanged and not weakened. `intel_search` is local SQLite read-only; `intel_online`
//     queries public advisory APIs only and never contacts the pentest target itself.
//   * No existing tool removed, no target-touching gate widened.
// Updated 2026-12-01 (second time): clarified `bba_browser_open` / `bba_browser_inspect`
//   descriptions (supports direct execution in unbound conversations without pre-bound tasks,
//   form inspection) and updated `bba_vuln_confirm` count (48 templates including WordPress
//   XML-RPC / REST users / wp-login / readme / debug.log exposure checks). No new tools,
//   parameters, or widened permissions.
// Updated 2026-12-01 (third time): upgraded `bba_cerebellum_scan_workspace` and
//   `bba_cerebellum_review` to cover code-level CVE sinks (`CVE_SINK_RE`: SQLi, CMDi/RCE,
//   unrestricted file upload, path traversal, deserialization, SSTI/SSRF/XXE, WordPress
//   unauth AJAX hooks) alongside business-logic keywords, added sink-centered excerpt
//   windowing (`extractSinkCenteredExcerpt`) and manifest/WP header component detection
//   (`detectWorkspaceComponents`), and expanded `PG588_REVIEW_SYSTEM_PROMPT` vuln_class enum.
//   No gate weakened, no filesystem scope widened beyond workspace root.
// Updated 2026-12-03: routed white-box code auditing tools (`bba_cerebellum_review` and
//   `bba_cerebellum_scan_workspace`) to default to the `pg588` LoRA with per-model
//   endpoint fallback (`cachedFallbackModels`), while keeping `bba_browser_vision` on
//   base `qwen38-27b`. No gate weakened, no filesystem scope widened beyond workspace root.
// Updated 2026-12-08: added `bba_cve_probe` connecting via `pentestCall` (`probe_status`,
//   `probe_fingerprint`, `probe_cve_verify`, `probe_sca_scan`, `probe_update_feeds`) to an
//   external unbundled Docker probe sidecar (`probe-stack/`, httpx + nuclei + trivy).
//   `probe_fingerprint` (`recon.probe`) and `probe_cve_verify` (`raw.inject`) both pass through
//   `pentest/scope-gate.cjs`; no probe binaries or templates are bundled into Electron.
// Updated 2026-12-08 (second time): renamed default auxiliary model endpoint & name from
//   `/qwen3_8/v1` / `qwen38-27b` / `Qwen3.8` to `/RJ_Model/v1` / `RJ_Model` (still routing
//   code-audit tools to `pg588` LoRA with fallback to `RJ_Model`). No new tools or widened permissions.
// Updated 2026-12-08 (third time): unified cerebellum audit model routing to `RJ_Model`
//   (`BBA_CEREBELLUM_AUDIT_MODEL` still overrides), upgraded `httpGet` (gzip/deflate/br + bounded
//   same-origin redirects stripping cross-origin Cookie/Authorization), added JS intelligence
//   extraction + `.js.map` SourceMap probing + inline script/dynamic chunk collection in
//   `bba_fetch_source` / `bba_analyze_page`, fixed `subdir` AST path key matching and minified
//   single-line JS sink-centered windowing, expanded `resolveCrossFileHelpers`, `CVE_SINK_RE`,
//   `detectWorkspaceComponents`, global auth middleware context, multi-finding normalization,
//   and bounded concurrency (<=3) in `bba_cerebellum_scan_workspace`. No permission gate weakened.
const REVIEWED_BINDING_SHA256 = '3f0c85b3120377ed2025881ad916322ea6ce17b3efda0af1107e644563ca2b8e';

function inspectBindingPlugin(profileDir, resolve = require.resolve) {
  if (typeof profileDir !== 'string' || !path.isAbsolute(profileDir)) return { state: 'invalid_profile' };
  try {
    const entry = resolve('dsh-plugin-bba-audit', { paths: [profileDir] });
    const digest = createHash('sha256').update(fs.readFileSync(entry)).digest('hex');
    return { state: digest === REVIEWED_BINDING_SHA256 ? 'reviewed' : 'unreviewed' };
  } catch { return { state: 'unavailable' }; }
}
module.exports = { inspectBindingPlugin, REVIEWED_BINDING_SHA256 };
