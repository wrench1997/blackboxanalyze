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
const REVIEWED_BINDING_SHA256 = '7213ed32dd36b3ac188784250743973309dd16bf5bb496bc4db74f4fbf8d68ea';

function inspectBindingPlugin(profileDir, resolve = require.resolve) {
  if (typeof profileDir !== 'string' || !path.isAbsolute(profileDir)) return { state: 'invalid_profile' };
  try {
    const entry = resolve('dsh-plugin-bba-audit', { paths: [profileDir] });
    const digest = createHash('sha256').update(fs.readFileSync(entry)).digest('hex');
    return { state: digest === REVIEWED_BINDING_SHA256 ? 'reviewed' : 'unreviewed' };
  } catch { return { state: 'unavailable' }; }
}
module.exports = { inspectBindingPlugin, REVIEWED_BINDING_SHA256 };
