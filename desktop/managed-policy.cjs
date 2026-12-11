'use strict';

/**
 * Shared policy helpers used by both the managed control server and the Electron client:
 * - Semantic version comparison (minClientVersion enforcement)
 * - Target scope allowlist / denylist normalization & evaluation (URL prefix, wildcard domain, exact host, IPv4 CIDR)
 */

function compareSemver(a, b) {
  const parse = raw => {
    const m = /^\s*v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?\s*$/i.exec(String(raw || ''));
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3])];
  };
  const va = parse(a);
  const vb = parse(b);
  if (!va || !vb) return null;
  for (let i = 0; i < 3; i += 1) {
    if (va[i] > vb[i]) return 1;
    if (va[i] < vb[i]) return -1;
  }
  return 0;
}

function normalizeScopeRules(raw) {
  const items = Array.isArray(raw)
    ? raw
    : (typeof raw === 'string' ? raw.split(/[\r\n,;]+/) : []);
  const out = [];
  const seen = new Set();
  for (const item of items) {
    const clean = String(item || '').trim().slice(0, 256);
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
    if (out.length >= 200) break;
  }
  return out;
}

function parseIpv4ToInt(ip) {
  const parts = String(ip || '').trim().split('.');
  if (parts.length !== 4) return null;
  let num = 0;
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) return null;
    const oct = Number(part);
    if (!Number.isInteger(oct) || oct < 0 || oct > 255) return null;
    num = ((num << 8) | oct) >>> 0;
  }
  return num >>> 0;
}

function matchIpv4Cidr(ip, cidr) {
  const m = /^(\d{1,3}(?:\.\d{1,3}){3})\/(\d{1,2})$/.exec(String(cidr || '').trim());
  if (!m) return false;
  const ipInt = parseIpv4ToInt(ip);
  const netInt = parseIpv4ToInt(m[1]);
  const prefix = Number(m[2]);
  if (ipInt === null || netInt === null || !Number.isInteger(prefix) || prefix < 0 || prefix > 32) {
    return false;
  }
  if (prefix === 0) return true;
  const mask = (0xffffffff << (32 - prefix)) >>> 0;
  return ((ipInt & mask) >>> 0) === ((netInt & mask) >>> 0);
}

function extractTargetInfo(target) {
  const raw = String(target || '').trim();
  if (!raw) return null;
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(raw)) {
    try {
      const u = new URL(raw);
      return {
        host: u.hostname.replace(/^\[|\]$/g, '').toLowerCase(),
        origin: u.origin.toLowerCase(),
        url: u.href,
      };
    } catch {
      return null;
    }
  }
  const hostMatch = /^(\[[^\]]+\]|[^:/\s?#]+)(?::(\d+))?(?:[/?#].*)?$/.exec(raw);
  if (!hostMatch) return null;
  const host = hostMatch[1].replace(/^\[|\]$/g, '').toLowerCase();
  if (!host) return null;
  return {
    host,
    origin: '',
    url: raw,
  };
}

function matchScopeRule(targetInfo, rule) {
  if (!targetInfo || !rule) return false;
  const cleanRule = String(rule || '').trim().toLowerCase();
  if (!cleanRule) return false;

  // 1. URL prefix rule (e.g. https://app.example.com/admin)
  if (/^https?:\/\//i.test(cleanRule)) {
    const normalizedRule = cleanRule.replace(/\/+$/, '');
    const candidateUrl = (targetInfo.url || '').toLowerCase();
    if (!candidateUrl) return false;
    if (candidateUrl === normalizedRule || candidateUrl.startsWith(`${normalizedRule}/`)) return true;
    try {
      const ru = new URL(cleanRule);
      if (targetInfo.origin && targetInfo.origin === ru.origin.toLowerCase()) {
        if (!ru.pathname || ru.pathname === '/') return true;
        const tu = new URL(targetInfo.url);
        return tu.pathname.toLowerCase().startsWith(ru.pathname.toLowerCase());
      }
    } catch { /* ignore invalid URL rule */ }
    return false;
  }

  // 2. IPv4 CIDR rule (e.g. 10.0.0.0/8)
  if (cleanRule.includes('/')) {
    return matchIpv4Cidr(targetInfo.host, cleanRule);
  }

  // 3. Wildcard domain rule (e.g. *.example.com)
  if (cleanRule.startsWith('*.')) {
    const suffix = cleanRule.slice(2);
    if (!suffix) return false;
    return targetInfo.host === suffix || targetInfo.host.endsWith(`.${suffix}`);
  }

  // 4. Exact host or IP (strip optional :port on rule)
  const ruleHost = cleanRule.replace(/^\[|\]$/g, '').replace(/:\d+$/, '');
  return targetInfo.host === ruleHost;
}

function evaluateTargetScope(target, scopePolicy) {
  const allowlist = normalizeScopeRules(scopePolicy?.allowlist);
  const denylist = normalizeScopeRules(scopePolicy?.denylist);
  if (!allowlist.length && !denylist.length) {
    return { allowed: true };
  }
  const info = extractTargetInfo(target);
  if (!info) {
    return { allowed: true };
  }

  for (const rule of denylist) {
    if (matchScopeRule(info, rule)) {
      return { allowed: false, reason: 'target_in_denylist', matchedRule: rule };
    }
  }

  if (allowlist.length > 0) {
    for (const rule of allowlist) {
      if (matchScopeRule(info, rule)) {
        return { allowed: true, matchedRule: rule };
      }
    }
    return { allowed: false, reason: 'target_not_in_allowlist', matchedRule: '' };
  }

  return { allowed: true };
}

function normalizeHttpEndpointUrl(raw) {
  const s = String(raw || '').trim();
  if (!s) return '';
  try {
    const u = new URL(s);
    if (u.protocol !== 'http:' && u.protocol !== 'https:') return '';
    return u.toString().replace(/\/+$/, '');
  } catch {
    return '';
  }
}

function normalizeProbeNodeEntry(entry, idx = 0) {
  if (!entry || typeof entry !== 'object') return null;
  const url = normalizeHttpEndpointUrl(entry.url || entry.probe_url || '');
  if (!url) return null;
  const tagsRaw = Array.isArray(entry.tags)
    ? entry.tags
    : String(entry.tags || '').split(',').map(s => s.trim()).filter(Boolean);
  return {
    id: String(entry.id || `probe-${idx + 1}`).trim().slice(0, 48),
    name: String(entry.name || `Probe Node ${idx + 1}`).trim().slice(0, 80),
    url,
    token: String(entry.token || entry.probe_token || '').trim().slice(0, 256),
    tags: tagsRaw.map(t => String(t).trim().toLowerCase()).filter(Boolean).slice(0, 16),
    priority: Number.isFinite(Number(entry.priority)) ? Number(entry.priority) : (idx + 1) * 10,
    enabled: entry.enabled !== false,
  };
}

function normalizeProbeNodePolicy(raw = {}) {
  const src = raw && typeof raw === 'object' ? raw : {};
  const rawNodes = Array.isArray(src.nodes) ? src.nodes : [];
  const nodes = rawNodes
    .map((n, i) => normalizeProbeNodeEntry(n, i))
    .filter(Boolean)
    .sort((a, b) => a.priority - b.priority);
  const defaultUrl = normalizeHttpEndpointUrl(src.default_url ?? src.defaultUrl ?? (nodes[0] ? nodes[0].url : ''));
  const defaultToken = String(src.default_token ?? src.defaultToken ?? (nodes[0] ? nodes[0].token : '') ?? '').trim().slice(0, 256);
  return {
    enabled: Boolean(src.enabled),
    default_url: defaultUrl,
    default_token: defaultToken,
    shared_oob_domain: String(src.shared_oob_domain ?? src.sharedOobDomain ?? '').trim().slice(0, 180),
    allow_oob: Boolean(src.allow_oob ?? src.allowOob),
    allow_client_override: src.allow_client_override !== false && src.allowClientOverride !== false,
    nodes,
  };
}

function selectProbeNode(policyOrProbeCfg = {}, preferredTag = '') {
  const raw = policyOrProbeCfg && (policyOrProbeCfg.probe_node || policyOrProbeCfg.probeNode)
    ? (policyOrProbeCfg.probe_node || policyOrProbeCfg.probeNode)
    : policyOrProbeCfg;
  const pn = normalizeProbeNodePolicy(raw);
  const enabledNodes = pn.nodes.filter(n => n.enabled);
  const tag = String(preferredTag || '').trim().toLowerCase();
  let chosen = null;
  if (tag && enabledNodes.length) {
    chosen = enabledNodes.find(n => n.tags.includes(tag)) || null;
  }
  if (!chosen && enabledNodes.length) {
    chosen = enabledNodes[0];
  }
  return {
    enabled: pn.enabled,
    url: chosen ? chosen.url : pn.default_url,
    token: chosen ? (chosen.token || pn.default_token) : pn.default_token,
    node_id: chosen ? chosen.id : (pn.default_url ? 'default' : ''),
    node_name: chosen ? chosen.name : 'Default Probe',
    shared_oob_domain: pn.shared_oob_domain,
    allow_oob: pn.allow_oob,
    allow_client_override: pn.allow_client_override,
  };
}

function matchSuppressionRule(finding, rules = []) {
  if (!finding || !Array.isArray(rules) || rules.length === 0) return null;
  const fCwe = String(finding.cwe || '').trim().toLowerCase();
  const fFile = String(finding.file || '').trim().replace(/\\/g, '/').toLowerCase();
  const fTitle = String(finding.title || '').trim();
  const fSink = String(finding.sink || finding.code_snippet || '').trim().toLowerCase();
  const fCpg = String(finding.cpg_chain || '').trim().toLowerCase();
  for (const rule of rules) {
    if (!rule || rule.enabled === false) continue;
    let has = false;
    let ok = true;
    if (rule.cwe) {
      has = true;
      if (fCwe !== String(rule.cwe).trim().toLowerCase()) ok = false;
    }
    if (ok && rule.file_glob) {
      has = true;
      try {
        const reStr = String(rule.file_glob).trim().replace(/\\/g, '/').replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*\*/g, '.*').replace(/\*/g, '[^/]*').replace(/\?/g, '.');
        if (!new RegExp(reStr, 'i').test(fFile)) ok = false;
      } catch { ok = false; }
    }
    if (ok && rule.file_contains) {
      has = true;
      if (!fFile.includes(String(rule.file_contains).trim().toLowerCase())) ok = false;
    }
    if (ok && rule.title_contains) {
      has = true;
      if (!fTitle.toLowerCase().includes(String(rule.title_contains).trim().toLowerCase())) ok = false;
    }
    if (ok && rule.sink_contains) {
      has = true;
      if (!fSink.includes(String(rule.sink_contains).trim().toLowerCase())) ok = false;
    }
    if (ok && rule.cpg_contains) {
      has = true;
      if (!fCpg.includes(String(rule.cpg_contains).trim().toLowerCase())) ok = false;
    }
    if (has && ok) return rule;
  }
  return null;
}

const FLYWHEEL_SYSTEM_PROMPT =
  'You are RJ_Model, a strict code security cerebellum. Given source code, CPG taint chains, and framework context, ' +
  'output JSON with { "vulnerable": boolean, "findings": [...], "suppression_reason": string }. Reject sanitized or unreachable sinks.';

function formatFlywheelExport(samples = [], format = 'sft') {
  const fmt = String(format || 'sft').trim().toLowerCase() === 'dpo' ? 'dpo' : 'sft';
  const rows = [];
  for (const s of Array.isArray(samples) ? samples : []) {
    if (!s || typeof s !== 'object') continue;
    const verdict = String(s.verdict || 'uncertain').toLowerCase();
    if (!['tp', 'fp', 'fn'].includes(verdict)) continue;
    const sf = s.static_finding || {};
    const dr = s.dynamic_result || {};
    const userMsg = [
      `Language: ${s.language || 'unknown'}${s.framework ? ` (${s.framework})` : ''}`,
      `File: ${sf.file || 'unknown'}${sf.line ? `:${sf.line}` : ''}`,
      sf.cpg_chain ? `CPG Call Chain: ${sf.cpg_chain}` : '',
      sf.sink ? `Sink Indicator: ${sf.sink}` : '',
      sf.code_snippet ? `Code:\n\`\`\`\n${sf.code_snippet}\n\`\`\`` : '',
    ].filter(Boolean).join('\n');

    const posJson = JSON.stringify({
      vulnerable: true,
      findings: [{
        title: sf.title || 'Security Vulnerability',
        cwe: sf.cwe || 'CWE-20',
        severity: sf.severity || 'HIGH',
        file: sf.file || '',
        line: sf.line || 0,
        sink: sf.sink || '',
        cpg_chain: sf.cpg_chain || '',
        rationale: s.review_note || sf.reason || dr.evidence || 'Reachable taint flow into dangerous sink.',
      }],
      suppression_reason: '',
    });
    const negJson = JSON.stringify({
      vulnerable: false,
      findings: [],
      suppression_reason: s.review_note || dr.evidence || 'Sanitized input or unreachable sink.',
    });

    if (fmt === 'dpo') {
      const isFp = verdict === 'fp';
      rows.push({
        id: s.id,
        verdict,
        model: s.model || 'RJ_Model',
        prompt: [
          { role: 'system', content: FLYWHEEL_SYSTEM_PROMPT },
          { role: 'user', content: userMsg },
        ],
        chosen: [{ role: 'assistant', content: isFp ? negJson : posJson }],
        rejected: [{ role: 'assistant', content: isFp ? posJson : negJson }],
        metadata: { language: s.language, cwe: sf.cwe, source: s.source },
      });
    } else {
      rows.push({
        id: s.id,
        verdict,
        model: s.model || 'RJ_Model',
        messages: [
          { role: 'system', content: FLYWHEEL_SYSTEM_PROMPT },
          { role: 'user', content: userMsg },
          { role: 'assistant', content: verdict === 'fp' ? negJson : posJson },
        ],
        metadata: { language: s.language, cwe: sf.cwe, source: s.source },
      });
    }
  }
  const jsonl = rows.map(r => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : '');
  return { format: fmt, count: rows.length, rows, jsonl };
}

module.exports = {
  compareSemver,
  normalizeScopeRules,
  parseIpv4ToInt,
  matchIpv4Cidr,
  extractTargetInfo,
  matchScopeRule,
  evaluateTargetScope,
  normalizeProbeNodePolicy,
  selectProbeNode,
  matchSuppressionRule,
  formatFlywheelExport,
};
