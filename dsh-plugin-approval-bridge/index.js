/**
 * Answer approval requests from the harness through a file bridge the desktop watches.
 *
 * The SDK runtime composes an approver, but with nothing listening on `approval/request` it
 * resolves `unavailable`, and a sandbox escalation then fails closed
 * ("requires approval, but no approval channel is available"). This plugin is that listener: it
 * parks each request in a directory, waits for a response file the desktop writes when the user
 * clicks, and returns the outcome the harness expects.
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

export const name = 'approval-bridge'

const OUTCOMES = new Set(['allowed-once', 'rejected', 'cancelled', 'unavailable'])
const POLL_MS = 200

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function bridgeDir() {
  const configured = process.env.BBA_APPROVAL_DIR
  const dir = configured && configured.trim() ? configured.trim() : path.join(os.tmpdir(), 'bba-approval-bridge')
  fs.mkdirSync(dir, { recursive: true })
  return dir
}

function timeoutMs() {
  const raw = Number(process.env.BBA_APPROVAL_TIMEOUT_MS)
  return Number.isFinite(raw) && raw >= 1000 ? Math.min(raw, 600000) : 120000
}

async function ask(request) {
  const dir = bridgeDir()
  const id = `file-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`
  const requestPath = path.join(dir, `req-${id}.json`)
  const responsePath = path.join(dir, `res-${id}.json`)
  const payload = {
    request_id: id,
    tool_name: String(request?.toolName || 'tool'),
    call_id: request?.callId === undefined ? null : String(request.callId),
    reason: String(request?.reason || ''),
    display_reason: request?.displayReason ?? null,
    asked_at: Date.now(),
  }
  fs.writeFileSync(requestPath, JSON.stringify(payload), 'utf8')
  const deadline = Date.now() + timeoutMs()
  try {
    while (Date.now() < deadline) {
      if (request?.signal?.aborted) return 'cancelled'
      if (fs.existsSync(responsePath)) {
        let outcome = null
        try { outcome = JSON.parse(fs.readFileSync(responsePath, 'utf8'))?.outcome } catch { outcome = null }
        return OUTCOMES.has(outcome) ? outcome : 'cancelled'
      }
      await sleep(POLL_MS)
    }
    // No answer: fail closed, and say so rather than treating silence as consent.
    return 'cancelled'
  } finally {
    for (const file of [requestPath, responsePath]) {
      try { fs.unlinkSync(file) } catch { /* already gone */ }
    }
  }
}

export function apply(ctx) {
  // A load marker: if this file never appears, the bundle was not composed and the listener below
  // could never have run — that is a different bug from "the harness found no answerer".
  try {
    fs.writeFileSync(path.join(bridgeDir(), `loaded-${process.pid}.json`),
      JSON.stringify({ pid: process.pid, at: Date.now() }), 'utf8')
  } catch { /* a missing marker only costs a diagnostic */ }
  ctx.on('approval/request', (request, next) => {
    if (typeof next !== 'function') return ask(request)
    // Nothing to ask about (no call id) is not ours to answer.
    if (request?.callId === undefined) return next()
    return ask(request)
  })
}
