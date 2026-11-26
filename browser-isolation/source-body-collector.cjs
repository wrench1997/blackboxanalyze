'use strict';
const { TextDecoder } = require('node:util');
const MAX_SCRIPT_BYTES = 1_048_576;
const MAX_TOTAL_BYTES = 8_388_608;

// Consumes a previously observed CDP snapshot; getBody must be bound to the
// same browser session. This function never navigates or fetches URLs.
async function collectObservedScripts(snapshot, getBody, { maxScripts = 32, maxTotalBytes = MAX_TOTAL_BYTES } = {}) {
  if (!snapshot || !Array.isArray(snapshot.rows) || snapshot.rows.length > 128 || !Number.isSafeInteger(snapshot.omitted) || snapshot.omitted < 0 ||
      typeof getBody !== 'function' || !Number.isSafeInteger(maxScripts) || maxScripts < 1 || maxScripts > 32 ||
      !Number.isSafeInteger(maxTotalBytes) || maxTotalBytes < 0 || maxTotalBytes > MAX_TOTAL_BYTES) throw Error('source_collector_configuration_invalid');
  const sources = [], omissions = { tracker: snapshot.omitted, unfinished: 0, capacity: 0, unavailable: 0, invalid: 0 };
  let totalBytes = 0;
  for (const row of snapshot.rows) {
    if (row?.type !== 'Script') continue;
    if (!row.finished) { omissions.unfinished++; continue; }
    if (row.status !== 200) { omissions.unavailable++; continue; }
    if (sources.length >= maxScripts) { omissions.capacity++; continue; }
    if (typeof row.requestId !== 'string' || !row.requestId || row.requestId.length > 256 ||
        typeof row.path !== 'string' || !row.path.startsWith('/') || row.path.startsWith('//') || row.path.length > 1024 || /[?#\\\x00-\x1f\x7f]/.test(row.path)) {
      omissions.invalid++; continue;
    }
    let body;
    try { body = await getBody(row.requestId); } catch { omissions.unavailable++; continue; }
    if (!body || typeof body.body !== 'string' || typeof body.base64Encoded !== 'boolean') { omissions.invalid++; continue; }
    if (body.base64Encoded && (body.body.length > Math.ceil(MAX_SCRIPT_BYTES / 3) * 4 ||
        !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(body.body))) { omissions.invalid++; continue; }
    if (!body.base64Encoded && Buffer.byteLength(body.body, 'utf8') > MAX_SCRIPT_BYTES) { omissions.capacity++; continue; }
    const bytes = Buffer.from(body.body, body.base64Encoded ? 'base64' : 'utf8');
    if (bytes.length > MAX_SCRIPT_BYTES || totalBytes + bytes.length > maxTotalBytes) { omissions.capacity++; continue; }
    let source;
    try { source = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); } catch { omissions.invalid++; continue; }
    if (!body.base64Encoded && source !== body.body) { omissions.invalid++; continue; }
    sources.push({ path: row.path, source, bytes: bytes.length });
    totalBytes += bytes.length;
  }
  return { sources, totalBytes, omissions };
}
module.exports = { collectObservedScripts };
