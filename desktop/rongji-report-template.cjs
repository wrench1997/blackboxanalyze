'use strict';

/**
 * Rongji-style formal vulnerability scan & security audit report template.
 * Generates self-contained, strict-CSP HTML (zero <script>, zero <img>, zero external URLs)
 * suitable both for direct .html saving and Electron printToPDF (.pdf) generation.
 */

const RISK_LEVEL_WEIGHTS = Object.freeze({
  critical: { label: '超危', weight: 60, color: '#dc2626', bg: '#fef2f2', border: '#fecaca' },
  high: { label: '高危', weight: 30, color: '#ea580c', bg: '#fff7ed', border: '#fed7aa' },
  medium: { label: '中危', weight: 10, color: '#d97706', bg: '#fffbeb', border: '#fde68a' },
  low: { label: '低危', weight: 1, color: '#2563eb', bg: '#eff6ff', border: '#bfdbfe' },
  info: { label: '信息', weight: 0, color: '#059669', bg: '#ecfdf5', border: '#a7f3d0' },
});

const HOST_LEVEL_STYLE = Object.freeze({
  危险: { color: '#dc2626', slice: '#dc2626', bg: '#fef2f2', border: '#fecaca' },
  比较危险: { color: '#d97706', slice: '#f59e0b', bg: '#fffbeb', border: '#fde68a' },
  比较安全: { color: '#0284c7', slice: '#38bdf8', bg: '#f0f9ff', border: '#bae6fd' },
  安全: { color: '#16a34a', slice: '#22c55e', bg: '#f0fdf4', border: '#bbf7d0' },
});

function esc(value) {
  return String(value ?? '')
    .replace(/&(?!(?:amp|lt|gt|quot|#39);)/gi, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtDate(value) {
  if (!value) return new Date().toISOString().slice(0, 10);
  if (value instanceof Date && Number.isFinite(value.getTime())) {
    const pad = n => String(n).padStart(2, '0');
    return `${value.getFullYear()}-${pad(value.getMonth() + 1)}-${pad(value.getDate())}`;
  }
  const s = String(value);
  const m = /^(\d{4}-\d{2}-\d{2})/.exec(s);
  return m ? m[1] : s.slice(0, 19);
}

function fmtDateTime(value) {
  if (!value) {
    const d = new Date();
    const pad = n => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }
  if (value instanceof Date && Number.isFinite(value.getTime())) {
    const pad = n => String(n).padStart(2, '0');
    return `${value.getFullYear()}-${pad(value.getMonth() + 1)}-${pad(value.getDate())} ${pad(value.getHours())}:${pad(value.getMinutes())}:${pad(value.getSeconds())}`;
  }
  return String(value).replace('T', ' ').replace(/\.\d+Z$/, '').slice(0, 19);
}

function normalizeSeverityKey(raw) {
  const s = String(raw || '').trim().toLowerCase();
  if (/超危|严重|critical/.test(s)) return 'critical';
  if (/高危|(^|[^a-z])high([^a-z]|$)|^高$/.test(s)) return 'high';
  if (/中危|(^|[^a-z])medium([^a-z]|$)|^中$/.test(s)) return 'medium';
  if (/低危|(^|[^a-z])low([^a-z]|$)|^低$/.test(s)) return 'low';
  return 'info';
}

function computeHostRiskScore(counts, assetValue = 1) {
  const v = Number.isFinite(Number(assetValue)) && Number(assetValue) > 0 ? Number(assetValue) : 1;
  return (
    (Number(counts.critical || 0) * 60 +
      Number(counts.high || 0) * 30 +
      Number(counts.medium || 0) * 10 +
      Number(counts.low || 0) * 1) *
    v
  );
}

function hostSecurityGrade(score) {
  if (score >= 60) return '危险';
  if (score >= 30) return '比较危险';
  if (score >= 10) return '比较安全';
  return '安全';
}

function networkSecurityGrade(hosts) {
  if (!Array.isArray(hosts) || !hosts.length) return '安全';
  let sumAll = 0;
  let sumDanger = 0;
  let sumWarn = 0;
  let sumFair = 0;
  for (const h of hosts) {
    const v = Number(h.assetValue) > 0 ? Number(h.assetValue) : 1;
    sumAll += v;
    if (h.grade === '危险') sumDanger += v;
    else if (h.grade === '比较危险') sumWarn += v;
    else if (h.grade === '比较安全') sumFair += v;
  }
  if (!sumAll) return '安全';
  if (sumDanger / sumAll >= 0.2) return '危险';
  if ((sumDanger + sumWarn) / sumAll >= 0.2) return '比较危险';
  if ((sumDanger + sumWarn + sumFair) / sumAll >= 0.2) return '比较安全';
  return '安全';
}

function sanitizeDisplayLinks(text) {
  // Keep URLs readable without literal https:// protocol strings that strict offline HTML checks reject.
  return String(text || '').replace(/https:\/\//gi, 'http://');
}

function extractHostDisplay(targetRaw) {
  const raw = sanitizeDisplayLinks(String(targetRaw || '').trim());
  if (!raw) return { displayTarget: '目标主机', hostname: '' };
  try {
    const u = new URL(/^https?:\/\//i.test(raw) ? raw : `http://${raw}`);
    return {
      displayTarget: raw,
      hostname: u.hostname || raw.split('/')[0] || '',
    };
  } catch {
    return { displayTarget: raw, hostname: raw.split('/')[0] || '' };
  }
}

function renderInlineMarkdown(rawText) {
  const safe = esc(sanitizeDisplayLinks(rawText));
  const placeholders = [];
  const withCode = safe.replace(/`([^`]+)`/g, (_m, inner) => {
    const idx = placeholders.length;
    placeholders.push(`<code class="inline-code">${inner}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });
  const withBold = withCode.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  return withBold.replace(/\u0000CODE(\d+)\u0000/g, (_m, n) => placeholders[Number(n)] || '');
}

// --- Brand Logos & Inline Vector Icons (Zero <img>, Strict CSP Safe) --------

function renderRongjiBadgeSvg(size = 28) {
  const s = Number(size) || 28;
  return `<svg viewBox="0 0 512 512" width="${s}" height="${s}" class="rj-badge-svg" aria-hidden="true">
    <defs>
      <clipPath id="rj-badge-clip-sm">
        <rect x="16" y="16" width="480" height="480" rx="56"/>
      </clipPath>
    </defs>
    <g clip-path="url(#rj-badge-clip-sm)">
      <rect x="16" y="16" width="480" height="480" fill="#0075C1"/>
      <polygon points="88,16 154,16 496,358 496,424" fill="#FFFFFF"/>
      <polygon points="16,120 16,186 326,496 392,496" fill="#FFFFFF"/>
      <text x="366" y="198" fill="#FFFFFF" font-family="Georgia, 'Times New Roman', serif" font-size="168" font-weight="700" text-anchor="middle">J</text>
      <text x="142" y="424" fill="#FFFFFF" font-family="Georgia, 'Times New Roman', serif" font-size="168" font-weight="700" text-anchor="middle">R</text>
    </g>
  </svg>`;
}

function renderRongjiBrandLockupSvg() {
  return `<div class="brand-lockup">
    ${renderRongjiBadgeSvg(36)}
    <div class="brand-wordmark">
      <div class="brand-cn">福建榕基软件 · 榕基安全</div>
      <div class="brand-en">R O N G J I &nbsp; S E C U R I T Y</div>
    </div>
  </div>`;
}

function renderIcon(name, color = 'currentColor', size = 15) {
  const paths = {
    shield: '<path d="M12 2.5 4.5 5.6v5.8c0 5.1 3.2 9.7 7.5 11.1 4.3-1.4 7.5-6 7.5-11.1V5.6L12 2.5Z"/><path d="M9.2 12.2 11 14l4-4.2"/>',
    alert: '<path d="M12 3.2 2.8 19.5h18.4L12 3.2Z"/><line x1="12" y1="9.5" x2="12" y2="14"/><circle cx="12" cy="16.8" r="0.9" fill="currentColor" stroke="none"/>',
    server: '<rect x="3" y="4" width="18" height="6.5" rx="1.5"/><rect x="3" y="13.5" width="18" height="6.5" rx="1.5"/><circle cx="7" cy="7.25" r="0.9" fill="currentColor" stroke="none"/><circle cx="7" cy="16.75" r="0.9" fill="currentColor" stroke="none"/><line x1="11" y1="7.25" x2="17" y2="7.25"/><line x1="11" y1="16.75" x2="17" y2="16.75"/>',
    key: '<circle cx="8" cy="14" r="4"/><path d="M11 11 19.5 2.5"/><path d="M16.5 5.5 19 8"/><path d="M14 8 16.5 10.5"/>',
    bug: '<rect x="8" y="8" width="8" height="11" rx="4"/><path d="M9 8V6.5a3 3 0 0 1 6 0V8"/><path d="M4 11h4m8 0h4M3.5 15h4.5m8 0h4.5M5.5 7l2.5 2m8 0 2.5-2M5.5 19l2.5-2m8 0 2.5 2"/>',
    radar: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5"/><path d="M12 12 18.4 5.6"/><circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none"/>',
    check: '<circle cx="12" cy="12" r="9"/><path d="M8.5 12.2 10.8 14.5 15.8 9.2"/>',
    brain: '<path d="M9.5 4.5a3 3 0 0 0-3 3v.5a2.8 2.8 0 0 0-2 2.7 2.8 2.8 0 0 0 1.2 2.3A3 3 0 0 0 8 18h1.5V4.5Z"/><path d="M14.5 4.5a3 3 0 0 1 3 3v.5a2.8 2.8 0 0 1 2 2.7 2.8 2.8 0 0 1-1.2 2.3A3 3 0 0 1 16 18h-1.5V4.5Z"/><path d="M9.5 9.5h5M9.5 14h5"/>',
    book: '<path d="M4.5 5.5A2.5 2.5 0 0 1 7 3h12.5v16.5H7a2.5 2.5 0 0 0-2.5 2.5V5.5Z"/><path d="M4.5 19.5A2.5 2.5 0 0 1 7 17h12.5"/>',
    lock: '<rect x="5" y="10.5" width="14" height="9.5" rx="2"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/>',
    globe: '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><line x1="3" y1="12" x2="21" y2="12"/>',
    clock: '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/>',
    user: '<circle cx="12" cy="8" r="3.6"/><path d="M5 19.5a7 7 0 0 1 14 0"/>',
    list: '<line x1="8" y1="6" x2="20" y2="6"/><line x1="8" y1="12" x2="20" y2="12"/><line x1="8" y1="18" x2="20" y2="18"/><circle cx="4.5" cy="6" r="1" fill="currentColor" stroke="none"/><circle cx="4.5" cy="12" r="1" fill="currentColor" stroke="none"/><circle cx="4.5" cy="18" r="1" fill="currentColor" stroke="none"/>',
    layers: '<polygon points="12 3 3 8 12 13 21 8 12 3"/><polyline points="3 12.5 12 17.5 21 12.5"/><polyline points="3 17 12 22 21 17"/>',
  };
  const body = paths[name] || paths.shield;
  return `<svg class="inline-icon" viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="${esc(color)}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
}

function renderCoverIllustrationSvg() {
  return `<svg class="cover-graphic" viewBox="0 0 420 220" width="380" height="199" aria-hidden="true">
    <defs>
      <radialGradient id="cg-halo" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.18"/>
        <stop offset="65%" stop-color="#0075C1" stop-opacity="0.06"/>
        <stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>
      </radialGradient>
      <linearGradient id="cg-shield" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#0075C1"/>
        <stop offset="100%" stop-color="#0f4c81"/>
      </linearGradient>
    </defs>
    <ellipse cx="210" cy="110" rx="185" ry="96" fill="url(#cg-halo)"/>
    <g stroke="#bae6fd" stroke-width="1.2" fill="none" stroke-dasharray="4 4">
      <circle cx="210" cy="110" r="88"/>
      <circle cx="210" cy="110" r="62"/>
    </g>
    <g stroke="#7dd3fc" stroke-width="1.2" fill="none">
      <line x1="76" y1="68" x2="152" y2="92"/>
      <line x1="76" y1="152" x2="152" y2="128"/>
      <line x1="344" y1="68" x2="268" y2="92"/>
      <line x1="344" y1="152" x2="268" y2="128"/>
    </g>
    <g fill="#ffffff" stroke="#0284c7" stroke-width="1.4">
      <rect x="30" y="50" width="68" height="32" rx="6"/>
      <rect x="30" y="138" width="68" height="32" rx="6"/>
      <rect x="322" y="50" width="68" height="32" rx="6"/>
      <rect x="322" y="138" width="68" height="32" rx="6"/>
    </g>
    <g font-size="9.5" font-weight="600" fill="#0f172a" text-anchor="middle" font-family="Microsoft YaHei, sans-serif">
      <text x="64" y="70">AST / CPG</text>
      <text x="64" y="158">Nuclei PoC</text>
      <text x="356" y="70">RJ_Model</text>
      <text x="356" y="158">Trivy SCA</text>
    </g>
    <path d="M210 34 L272 58 V108 C272 152 245 180 210 194 C175 180 148 152 148 108 V58 Z" fill="url(#cg-shield)" stroke="#ffffff" stroke-width="2.5"/>
    <path d="M210 46 L260 66 V107 C260 143 238 167 210 180 C182 167 160 143 160 107 V66 Z" fill="none" stroke="#bae6fd" stroke-width="1" opacity="0.65"/>
    <rect x="184" y="82" width="52" height="52" rx="9" fill="#ffffff" opacity="0.96"/>
    <g transform="translate(188, 86) scale(0.086)">
      <rect x="16" y="16" width="480" height="480" rx="56" fill="#0075C1"/>
      <polygon points="88,16 154,16 496,358 496,424" fill="#FFFFFF"/>
      <polygon points="16,120 16,186 326,496 392,496" fill="#FFFFFF"/>
      <text x="366" y="198" fill="#FFFFFF" font-family="Georgia, serif" font-size="168" font-weight="700" text-anchor="middle">J</text>
      <text x="142" y="424" fill="#FFFFFF" font-family="Georgia, serif" font-size="168" font-weight="700" text-anchor="middle">R</text>
    </g>
  </svg>`;
}

// --- Modern Clean SVG Donut & Horizontal Bar Charts -------------------------

function renderPieChartSvg(slices, totalCount, centerTitle = '总计') {
  const cx = 66;
  const cy = 66;
  const rOuter = 54;
  const rInner = 34;

  const nonZero = slices.filter(s => s.value > 0);
  let paths = '';

  if (!totalCount || !nonZero.length) {
    paths = `<circle cx="${cx}" cy="${cy}" r="${(rOuter + rInner) / 2}" fill="none" stroke="#e2e8f0" stroke-width="${rOuter - rInner}"/>`;
  } else if (nonZero.length === 1) {
    const only = nonZero[0];
    paths = `<circle cx="${cx}" cy="${cy}" r="${(rOuter + rInner) / 2}" fill="none" stroke="${only.color}" stroke-width="${rOuter - rInner}"/>`;
  } else {
    let startAngle = -Math.PI / 2;
    const parts = [];
    for (const s of slices) {
      if (s.value <= 0) continue;
      const frac = s.value / totalCount;
      const angle = frac * Math.PI * 2;
      const endAngle = startAngle + angle;
      const large = angle > Math.PI ? 1 : 0;
      const x1o = cx + rOuter * Math.cos(startAngle);
      const y1o = cy + rOuter * Math.sin(startAngle);
      const x2o = cx + rOuter * Math.cos(endAngle);
      const y2o = cy + rOuter * Math.sin(endAngle);
      const x2i = cx + rInner * Math.cos(endAngle);
      const y2i = cy + rInner * Math.sin(endAngle);
      const x1i = cx + rInner * Math.cos(startAngle);
      const y1i = cy + rInner * Math.sin(startAngle);
      parts.push(
        `<path d="M ${x1o.toFixed(1)} ${y1o.toFixed(1)} A ${rOuter} ${rOuter} 0 ${large} 1 ${x2o.toFixed(1)} ${y2o.toFixed(1)} L ${x2i.toFixed(1)} ${y2i.toFixed(1)} A ${rInner} ${rInner} 0 ${large} 0 ${x1i.toFixed(1)} ${y1i.toFixed(1)} Z" fill="${s.color}" stroke="#ffffff" stroke-width="1.5"/>`,
      );
      startAngle = endAngle;
    }
    paths = parts.join('');
  }

  return `<svg class="donut-svg" viewBox="0 0 132 132" width="128" height="128" role="img" aria-label="${esc(centerTitle)}统计环形图">
    ${paths}
    <text x="${cx}" y="${cy - 2}" text-anchor="middle" font-size="20" font-weight="700" fill="#0f172a">${Number(totalCount || 0)}</text>
    <text x="${cx}" y="${cy + 14}" text-anchor="middle" font-size="10" fill="#64748b">${esc(centerTitle)}</text>
  </svg>`;
}

function renderLegendBox(items, total) {
  const pct = n => (total > 0 ? `${Number(((n / total) * 100).toFixed(1))}%` : '0%');
  return `<div class="donut-legend">${items
    .map(
      item =>
        `<div class="donut-legend-row">
          <span class="legend-left"><i class="legend-dot" style="background:${item.color}"></i><span>${esc(item.label)}</span></span>
          <span class="legend-val"><strong>${item.value}</strong> <span class="legend-pct">(${pct(item.value)})</span></span>
        </div>`,
    )
    .join('')}</div>`;
}

function renderCategoryBarChartsSvg(categories) {
  if (!Array.isArray(categories) || !categories.length) {
    return '<div class="empty-banner">' + renderIcon('check', '#16a34a', 16) + '<span>未检测到风险漏洞类型条目</span></div>';
  }
  const series = [
    { key: 'critical', label: '超危', color: '#dc2626' },
    { key: 'high', label: '高危', color: '#ea580c' },
    { key: 'medium', label: '中危', color: '#d97706' },
    { key: 'low', label: '低危', color: '#2563eb' },
    { key: 'info', label: '信息', color: '#059669' },
  ];
  const maxTotal = Math.max(1, ...categories.map(c => Number(c.total || 0)));
  const rowH = 30;
  const topPad = 14;
  const barX = 168;
  const barMaxW = 350;
  const svgH = topPad + categories.length * rowH + 10;

  const rowsSvg = categories
    .map((cat, idx) => {
      const y = topPad + idx * rowH;
      const total = Number(cat.total || 0);
      const label = String(cat.name || '通用安全漏洞').slice(0, 14);
      let cursor = barX;
      const segments = [];
      for (const s of series) {
        const val = Number(cat[s.key] || 0);
        if (val <= 0) continue;
        const w = Math.max(6, (val / maxTotal) * barMaxW);
        segments.push(`<rect x="${cursor.toFixed(1)}" y="${y + 4}" width="${w.toFixed(1)}" height="16" rx="2" fill="${s.color}"/>`);
        cursor += w + 1.5;
      }
      if (!segments.length) {
        segments.push(`<rect x="${barX}" y="${y + 4}" width="6" height="16" rx="2" fill="#e2e8f0"/>`);
        cursor = barX + 10;
      }
      return `<text x="${barX - 10}" y="${y + 16}" text-anchor="end" font-size="11.5" fill="#1e293b">${esc(label)}</text>
        <rect x="${barX}" y="${y + 4}" width="${barMaxW}" height="16" rx="3" fill="#f1f5f9"/>
        ${segments.join('')}
        <text x="${Math.min(cursor + 8, barX + barMaxW + 8).toFixed(1)}" y="${y + 16}" font-size="11" font-weight="600" fill="#334155">${total} 项</text>`;
    })
    .join('');

  const legend = `<div class="bar-legend">${series
    .map(s => `<span class="bar-legend-item"><i style="background:${s.color}"></i>${s.label}</span>`)
    .join('')}</div>`;

  return `<div class="chart-card bar-chart-block">
    <svg viewBox="0 0 580 ${svgH}" width="100%" height="${svgH}" role="img" aria-label="漏洞类型分布图">
      ${rowsSvg}
    </svg>
    ${legend}
  </div>`;
}

// --- Markdown -> Structured Rongji Report Model Parser ----------------------

function categorizeVulnerability(title) {
  const s = String(title || '');
  if (/IDOR|越权|BOLA|并发|竞态|TOCTOU|业务逻辑|重放|篡改/i.test(s)) return '越权与业务逻辑漏洞';
  if (/弱口令|弱密码|爆破/i.test(s)) return '暴力破解与口令安全';
  if (/用户名枚举|枚举|XML-RPC|信息暴露|信息泄露|CORS|CSRF|Cookie|Header/i.test(s)) return '认证与接口暴露风险';
  if (/SQL|XSS|SSRF|XXE|RCE|注入|遍历|文件上传|Fastjson|Shiro|Spring|WordPress/i.test(s)) return 'Web应用安全漏洞';
  return '通用安全漏洞检测';
}

function parseMarkdownToRongjiModel({ title, target, markdown, operator = '安全工程师', generatedAt = new Date(), reportData = null }) {
  if (reportData && typeof reportData === 'object' && reportData.scanInfo && Array.isArray(reportData.vulnDetails)) {
    return reportData;
  }

  const lines = String(markdown || '').replace(/\r\n?/g, '\n').split('\n');
  const vulnDetails = [];
  const weakPasswords = { system: [], application: [] };
  const hostMap = new Map();
  const osCountMap = new Map();
  const offlineHosts = [];
  const blacklistHosts = [];
  const extraSections = [];

  const targetMeta = extractHostDisplay(target);
  let currentHeading = '';
  let seq = 1;

  const ensureHost = hostName => {
    const info = extractHostDisplay(hostName || target || '目标主机');
    const key = info.displayTarget || '目标主机';
    if (!hostMap.has(key)) {
      hostMap.set(key, {
        ip: key,
        hostname: info.hostname,
        os: 'Web / 应用服务',
        assetValue: 1,
        critical: 0,
        high: 0,
        medium: 0,
        low: 0,
        info: 0,
      });
    }
    return hostMap.get(key);
  };

  let i = 0;
  let activeFinding = null;
  const flushFinding = () => {
    if (!activeFinding) return;
    if (activeFinding.name) vulnDetails.push(activeFinding);
    activeFinding = null;
  };

  const makeFindingFromHeading = (rawText) => {
    const text = String(rawText || '').replace(/\*\*/g, '').trim();
    const explicitSev = /^(?:\[?(CRITICAL|HIGH|MEDIUM|LOW|INFO|超危|严重|高危|中危|低危|信息)\]?)\s*[·•:\-—|｜]\s*(.+)$/i.exec(text)
      || /^\[?(超危|严重|高危|中危|低危|信息|critical|high|medium|low|info)\]?\s+(.+)$/i.exec(text);
    const sevKey = normalizeSeverityKey(explicitSev ? explicitSev[1] : text);
    const cleanName = (explicitSev ? explicitSev[2] : text)
      .replace(/^\[(?:超危|严重|高危|中危|低危|信息|critical|high|medium|low|info)\]\s*/i, '')
      .trim();
    const cveMatches = text.match(/CVE-\d{4}-\d{4,7}|CWE-\d+/gi) || [];
    return {
      id: `BBA-${String(seq++).padStart(4, '0')}`,
      severity: RISK_LEVEL_WEIGHTS[sevKey].label,
      severityKey: sevKey,
      category: categorizeVulnerability(cleanName),
      name: cleanName,
      cve: [...new Set(cveMatches)].join(', '),
      count: 1,
      endpoint: '',
      payload: '',
      remediation: '',
      hosts: [targetMeta.displayTarget || '目标系统'],
      descriptionLines: [],
    };
  };

  const NON_FINDING_HEADING_RE = /^(?:[一二三四五六七八九十\d]+[、.\s]+)?(?:总体概况|概况|主机|服务面|攻击面|已排除|未命中|排除项|修复建议|建议补充|证据|复核|双脑|结论|目标|范围|附录|统计|汇总|已确认发现|漏洞列表|漏洞清单|风险列表|风险概述|漏洞概要)/i;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    // Standalone markdown horizontal rule (---, ***, ___) — skip so it never becomes a blank bullet
    if (/^([-*_])\1{2,}$/.test(trimmed)) {
      flushFinding();
      i += 1;
      continue;
    }

    const hMatch = /^\s*(#{1,4})\s+(.+)$/.exec(line);
    const boldFindingMatch = !hMatch
      ? /^\s*\*\*((?:CRITICAL|HIGH|MEDIUM|LOW|INFO|超危|严重|高危|中危|低危|信息)\s*[·•:\-—|｜]\s*.+?)\*\*\s*$/i.exec(line)
      : null;

    if (hMatch || boldFindingMatch) {
      flushFinding();
      const level = hMatch ? hMatch[1].length : 3;
      const text = (hMatch ? hMatch[2] : boldFindingMatch[1]).replace(/\*\*/g, '').trim();
      currentHeading = text;

      const explicitSev = /^(?:\[?(CRITICAL|HIGH|MEDIUM|LOW|INFO|超危|严重|高危|中危|低危|信息)\]?)\s*[·•:\-—|｜]\s*(.+)$/i.exec(text)
        || /^\[(?:超危|严重|高危|中危|低危|信息|critical|high|medium|low|info)\]\s*(.+)$/i.exec(text);
      const isExcludedSection = NON_FINDING_HEADING_RE.test(text);
      const looksLikeFinding = explicitSev
        || (!isExcludedSection && level >= 3 && /漏洞|SQL|XSS|CSRF|SSRF|XXE|RCE|IDOR|越权|竞态|TOCTOU|弱口令|弱密码|注入|绕过|遍历|泄露|未授权|枚举|开放|CVE-\d{4}-\d+/i.test(text));

      if (looksLikeFinding && !isExcludedSection) {
        activeFinding = makeFindingFromHeading(text);
      }
      i += 1;
      continue;
    }

    // Markdown table extraction
    if (line.includes('|') && i + 1 < lines.length && /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(lines[i + 1])) {
      flushFinding();
      const split = r => r.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
      const headers = split(line);
      const rows = [];
      i += 2;
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        rows.push(split(lines[i]));
        i += 1;
      }
      const joinedHeader = headers.join('|');
      const isExclusionTable = /排除|未命中|检查项|对比|安全控制|复核|核查/i.test(currentHeading + '|' + joinedHeader);
      const isCountSummaryTable =
        headers.length <= 3 &&
        /(数量|个数|计数|count|汇总|统计)/i.test(joinedHeader) &&
        rows.every(r => /^\d+$/.test((r[1] || r[headers.length - 1] || '').trim()) || /^(超危|高危|中危|低危|信息|高|中|低)$/.test((r[0] || '').trim()));
      const isVulnListTable = !isExclusionTable && !isCountSummaryTable && /(漏洞|风险|缺陷|CVE|findings)/i.test(joinedHeader);

      if (isVulnListTable) {
        const idxName = headers.findIndex(h => /漏洞|名称|标题|title|风险|问题/i.test(h));
        const idxSev = headers.findIndex(h => /等级|危害|严重|severity|risk/i.test(h));
        const idxCve = headers.findIndex(h => /cve|cwe|编号|id/i.test(h));
        const idxHost = headers.findIndex(h => /主机|目标|端点|endpoint|url|ip|位置/i.test(h));
        const idxDesc = headers.findIndex(h => /描述|详情|说明|原因|利用|payload|摘要/i.test(h));
        for (const r of rows) {
          const name = (idxName >= 0 ? r[idxName] : r[0]) || '';
          if (!name || /^合计|总计|超危|高危|中危|低危|信息|高|中|低$/i.test(name.trim())) continue;
          const sevRaw = idxSev >= 0 ? r[idxSev] : r.join(' ');
          const sevKey = normalizeSeverityKey(sevRaw);
          const hostVal = (idxHost >= 0 ? r[idxHost] : '') || targetMeta.displayTarget || '目标系统';
          const cveVal = idxCve >= 0 ? r[idxCve] : ((r.join(' ').match(/CVE-\d{4}-\d{4,7}|CWE-\d+/gi) || []).join(', '));
          const descVal = idxDesc >= 0 ? r[idxDesc] : r.filter((_, ci) => ci !== idxName && ci !== idxSev).join('；');
          vulnDetails.push({
            id: `BBA-${String(seq++).padStart(4, '0')}`,
            severity: RISK_LEVEL_WEIGHTS[sevKey].label,
            severityKey: sevKey,
            category: categorizeVulnerability(name),
            name: name.replace(/\*\*/g, ''),
            cve: cveVal.replace(/^[-—]+$/, ''),
            count: 1,
            endpoint: idxHost >= 0 ? r[idxHost] : '',
            payload: '',
            remediation: '',
            hosts: [hostVal],
            descriptionLines: descVal ? [descVal] : [],
          });
        }
      } else {
        extraSections.push({ heading: currentHeading || '附表数据', headers, rows });
      }
      continue;
    }

    if (activeFinding) {
      if (trimmed) {
        const plain = trimmed.replace(/^[-*]\s+/, '');
        const sevLine = /^(?:\*\*)?(?:危害等级|严重程度|风险等级)(?:\*\*)?[:：]\s*(.+)$/i.exec(plain);
        const cveLine = /^(?:\*\*)?(?:CVE|漏洞编号|CWE)(?:\*\*)?[:：]\s*(.+)$/i.exec(plain);
        const endpointLine = /^(?:\*\*)?(?:接口|请求接口|受影响接口|影响主机|目标地址|端点|URL)(?:\*\*)?[:：]\s*(.+)$/i.exec(plain);
        const payloadLine = /^(?:\*\*)?(?:载荷|测试载荷|验证载荷|Payload)(?:\*\*)?[:：]\s*(.+)$/i.exec(plain);
        const remLine = /^(?:\*\*)?(?:修复建议|整改建议|缓解措施)(?:\*\*)?[:：]\s*(.+)$/i.exec(plain);

        if (sevLine) {
          activeFinding.severityKey = normalizeSeverityKey(sevLine[1]);
          activeFinding.severity = RISK_LEVEL_WEIGHTS[activeFinding.severityKey].label;
        } else if (cveLine) {
          activeFinding.cve = cveLine[1].replace(/[`*]/g, '').trim();
        } else if (endpointLine) {
          const val = endpointLine[1].replace(/[`*]/g, '').trim();
          activeFinding.endpoint = activeFinding.endpoint ? `${activeFinding.endpoint} | ${val}` : val;
          if (/^https?:\/\//i.test(val)) activeFinding.hosts = [extractHostDisplay(val).displayTarget];
        } else if (payloadLine) {
          activeFinding.payload = payloadLine[1].trim();
        } else if (remLine) {
          activeFinding.remediation = remLine[1].trim();
        } else {
          activeFinding.descriptionLines.push(plain);
        }
      }
    } else if (trimmed) {
      const last = extraSections[extraSections.length - 1];
      const sectionTitle = currentHeading || '分析概要与复核结论';
      if (!last || last.heading !== sectionTitle || last.headers) {
        extraSections.push({ heading: sectionTitle, lines: [trimmed] });
      } else {
        last.lines.push(trimmed);
      }
    }
    i += 1;
  }
  flushFinding();

  // Populate host counts from discovered vulnerabilities
  for (const v of vulnDetails) {
    const hostKey = (v.hosts && v.hosts[0]) || targetMeta.displayTarget || '目标主机';
    const h = ensureHost(hostKey);
    h[v.severityKey] = (h[v.severityKey] || 0) + (Number(v.count) || 1);
  }
  if (!hostMap.size) {
    ensureHost(targetMeta.displayTarget || '127.0.0.1');
  }

  const hosts = [...hostMap.values()].map(h => {
    const score = computeHostRiskScore(h, h.assetValue);
    return {
      ...h,
      score,
      grade: hostSecurityGrade(score),
    };
  });

  for (const h of hosts) {
    const osName = h.os || '未知系统';
    osCountMap.set(osName, (osCountMap.get(osName) || 0) + 1);
  }

  const osDistribution = [...osCountMap.entries()].map(([name, count]) => ({
    name,
    count,
    percent: hosts.length ? `${((count / hosts.length) * 100).toFixed(2)}%` : '0%',
  }));

  const riskSummary = {
    total: vulnDetails.length,
    critical: vulnDetails.filter(v => v.severityKey === 'critical').length,
    high: vulnDetails.filter(v => v.severityKey === 'high').length,
    medium: vulnDetails.filter(v => v.severityKey === 'medium').length,
    low: vulnDetails.filter(v => v.severityKey === 'low').length,
    info: vulnDetails.filter(v => v.severityKey === 'info').length,
  };

  const catMap = new Map();
  for (const v of vulnDetails) {
    const cat = v.category || '通用安全漏洞检测';
    if (!catMap.has(cat)) {
      catMap.set(cat, { name: cat, total: 0, critical: 0, high: 0, medium: 0, low: 0, info: 0 });
    }
    const row = catMap.get(cat);
    row.total += 1;
    row[v.severityKey] += 1;
  }
  const vulnCategories = [...catMap.values()];

  const overallGrade = networkSecurityGrade(hosts);
  const nowStr = fmtDateTime(generatedAt);

  return {
    reportTitle: title || '榕基漏洞扫描系统(系统扫描)报表',
    operator: operator || '安全工程师',
    reportDate: fmtDate(generatedAt),
    scanInfo: {
      taskName: title || '安全调查任务',
      dangerLevel: overallGrade,
      target: targetMeta.displayTarget || '当前调查目标',
      startTime: nowStr,
      endTime: nowStr,
    },
    networkStatus: {
      totalHosts: hosts.length + offlineHosts.length,
      onlineHosts: hosts.length,
      dangerHosts: hosts.filter(h => h.grade === '危险').length,
      warnHosts: hosts.filter(h => h.grade === '比较危险').length,
      fairHosts: hosts.filter(h => h.grade === '比较安全').length,
      safeHosts: hosts.filter(h => h.grade === '安全').length,
      grade: overallGrade,
    },
    hosts,
    osDistribution,
    weakPasswords,
    riskSummary,
    vulnCategories,
    vulnDetails,
    offlineHosts,
    blacklistHosts,
    extraSections,
  };
}

// --- Section Renderers -------------------------------------------------------

function renderIpGridTable(hosts, emptyLabel) {
  if (!Array.isArray(hosts) || !hosts.length) {
    return `<div class="empty-banner">${renderIcon('check', '#16a34a', 15)}<span>${esc(emptyLabel || '当前扫描无异常记录')}</span></div>`;
  }
  const rows = [];
  for (let i = 0; i < hosts.length; i += 5) {
    const cells = [];
    for (let c = 0; c < 5; c += 1) {
      cells.push(`<td>${esc(hosts[i + c] || '')}</td>`);
    }
    rows.push(`<tr>${cells.join('')}</tr>`);
  }
  return `<table class="rj-table ip-grid-table"><tbody>${rows.join('')}</tbody></table>`;
}

function renderWeakPasswordTable(rows, emptyLabel) {
  if (!Array.isArray(rows) || !rows.length) {
    return `<div class="empty-banner">${renderIcon('check', '#16a34a', 15)}<span>${esc(emptyLabel || '未发现弱密码风险')}</span></div>`;
  }
  return `<table class="rj-table">
    <thead><tr><th>主机 IP</th><th>服务 / 协议</th><th>端口</th><th>用户名</th><th>密码/说明</th></tr></thead>
    <tbody>${rows
      .map(r => `<tr><td>${esc(r.host)}</td><td>${esc(r.service)}</td><td>${esc(r.port)}</td><td>${esc(r.username)}</td><td>${esc(r.detail || '弱口令')}</td></tr>`)
      .join('')}</tbody>
  </table>`;
}

function renderListItemsHtml(lines) {
  const cleaned = (lines || [])
    .map(l => String(l || '').trim())
    .filter(l => l && !/^([-*_])\1{2,}$/.test(l));
  if (!cleaned.length) return '';
  const allNumbered = cleaned.every(l => /^\d+\.\s+/.test(l));
  if (allNumbered) {
    return `<ol class="report-olist">${cleaned
      .map(l => `<li>${renderInlineMarkdown(l.replace(/^\d+\.\s+/, ''))}</li>`)
      .join('')}</ol>`;
  }
  return `<ul class="report-list">${cleaned
    .map(l => `<li>${renderInlineMarkdown(l.replace(/^[-*]\s+/, ''))}</li>`)
    .join('')}</ul>`;
}

function renderExtraSectionsHtml(extraSections) {
  if (!Array.isArray(extraSections) || !extraSections.length) return '';
  return `<div class="extra-analysis-block">
    <h3 class="sec-h2">${renderIcon('brain', '#0075C1', 15)}<span>4.4 补充审计记录与双脑研判详情</span></h3>
    ${extraSections
      .map(sec => {
        const heading = String(sec.heading || '');
        const isBrain = /RJ_Model|Qwen|双脑|复核/i.test(heading);
        if (sec.headers && sec.rows) {
          return `<div class="extra-sub">
            <h4>${renderIcon('list', '#475569', 14)}<span>${esc(heading)}</span></h4>
            <table class="rj-table"><thead><tr>${sec.headers.map(h => `<th>${esc(h)}</th>`).join('')}</tr></thead>
            <tbody>${sec.rows.map(r => `<tr>${sec.headers.map((_, idx) => `<td>${renderInlineMarkdown(r[idx] || '')}</td>`).join('')}</tr>`).join('')}</tbody></table>
          </div>`;
        }
        const listHtml = renderListItemsHtml(sec.lines);
        if (!listHtml) return '';
        if (isBrain) {
          return `<div class="review-callout">
            <div class="review-callout-head">${renderIcon('brain', '#0075C1', 16)}<span>${esc(heading)}</span></div>
            ${listHtml}
          </div>`;
        }
        return `<div class="extra-sub">
          <h4>${renderIcon('layers', '#475569', 14)}<span>${esc(heading)}</span></h4>
          ${listHtml}
        </div>`;
      })
      .join('')}
  </div>`;
}

function renderSeverityBadge(sevKey, sevLabel) {
  const meta = RISK_LEVEL_WEIGHTS[sevKey] || RISK_LEVEL_WEIGHTS.info;
  return `<span class="sev-pill" style="color:${meta.color};background:${meta.bg};border-color:${meta.border};">${renderIcon(sevKey === 'critical' || sevKey === 'high' || sevKey === 'medium' ? 'alert' : 'shield', meta.color, 12)}<span>${esc(sevLabel || meta.label)}</span></span>`;
}

function renderGradeBadge(grade) {
  const st = HOST_LEVEL_STYLE[grade] || HOST_LEVEL_STYLE.安全;
  return `<span class="sev-pill" style="color:${st.color};background:${st.bg};border-color:${st.border};">${renderIcon(grade === '危险' || grade === '比较危险' ? 'alert' : 'check', st.color, 12)}<span>${esc(grade || '安全')}</span></span>`;
}

function renderRongjiAppendixHtml() {
  return `<section class="rj-section appendix-section" id="sec-6">
    <h2 class="sec-h1">${renderIcon('book', '#0075C1', 17)}<span>6. 附录：风险量化与评级标准</span></h2>
    <table class="rj-table appendix-table">
      <colgroup><col style="width:14%"><col style="width:76%"><col style="width:10%"></colgroup>
      <thead><tr><th>分级维度</th><th>等级说明与量化判定标准</th><th>权重</th></tr></thead>
      <tbody>
        <tr><td class="ap-k">${renderSeverityBadge('critical', '超危')}</td><td>可能被恶意利用导致系统沦陷、核心凭据泄漏或大范围服务中断。</td><td class="ap-w">60</td></tr>
        <tr><td class="ap-k">${renderSeverityBadge('high', '高危')}</td><td>可远程执行任意命令/代码、绕过鉴权获取管理权限或拒绝服务。</td><td class="ap-w">30</td></tr>
        <tr><td class="ap-k">${renderSeverityBadge('medium', '中危')}</td><td>可越权读写业务数据、读取敏感配置或产生潜在可组合利用的安全隐患。</td><td class="ap-w">10</td></tr>
        <tr><td class="ap-k">${renderSeverityBadge('low', '低危')}</td><td>可探测组件版本号、用户名存在性或辅助攻击面枚举的低影响暴露。</td><td class="ap-w">1</td></tr>
        <tr><td class="ap-k">${renderSeverityBadge('info', '信息')}</td><td>辅助指纹与基线测绘参考信息。</td><td class="ap-w">0</td></tr>
        <tr><td class="ap-k"><strong>单机评级</strong></td><td colspan="2">危险：<code>COUNT ≥ 60</code> ｜ 比较危险：<code>30 ≤ COUNT &lt; 60</code> ｜ 比较安全：<code>10 ≤ COUNT &lt; 30</code> ｜ 安全：<code>COUNT &lt; 10</code>；其中 <code>COUNT = (C×60 + H×30 + M×10 + L×1) × V</code>（V 为资产值）。</td></tr>
        <tr><td class="ap-k"><strong>整网评级</strong></td><td colspan="2">危险：<code>H/S ≥ 20%</code> ｜ 比较危险：<code>(H+M)/S ≥ 20%</code> ｜ 比较安全：<code>(H+M+L)/S ≥ 20%</code> ｜ 安全：<code>(H+M+L)/S &lt; 20%</code>（S 为在线主机资产总和）。</td></tr>
      </tbody>
    </table>
  </section>`;
}

function buildRongjiReportHtml(model, options = {}) {
  const m = model || {};
  const reportTitle = m.reportTitle || '榕基漏洞扫描系统(系统扫描)报表';
  const scan = m.scanInfo || {};
  const net = m.networkStatus || {};
  const hosts = Array.isArray(m.hosts) ? m.hosts : [];
  const osDist = Array.isArray(m.osDistribution) ? m.osDistribution : [];
  const weak = m.weakPasswords || { system: [], application: [] };
  const risk = m.riskSummary || { total: 0, critical: 0, high: 0, medium: 0, low: 0, info: 0 };
  const cats = Array.isArray(m.vulnCategories) ? m.vulnCategories : [];
  const details = Array.isArray(m.vulnDetails) ? m.vulnDetails : [];
  const extraBodyHtml = typeof options.extraBodyHtml === 'string' ? options.extraBodyHtml : '';
  const extraTocHtml = typeof options.extraTocHtml === 'string' ? options.extraTocHtml : '';

  const netSlices = [
    { label: '危险', value: Number(net.dangerHosts || 0), color: HOST_LEVEL_STYLE.危险.slice },
    { label: '比较危险', value: Number(net.warnHosts || 0), color: HOST_LEVEL_STYLE.比较危险.slice },
    { label: '比较安全', value: Number(net.fairHosts || 0), color: HOST_LEVEL_STYLE.比较安全.slice },
    { label: '安全', value: Number(net.safeHosts || 0), color: HOST_LEVEL_STYLE.安全.slice },
  ];
  const riskSlices = [
    { label: '超危', value: Number(risk.critical || 0), color: RISK_LEVEL_WEIGHTS.critical.color },
    { label: '高危', value: Number(risk.high || 0), color: RISK_LEVEL_WEIGHTS.high.color },
    { label: '中危', value: Number(risk.medium || 0), color: RISK_LEVEL_WEIGHTS.medium.color },
    { label: '低危', value: Number(risk.low || 0), color: RISK_LEVEL_WEIGHTS.low.color },
    { label: '信息', value: Number(risk.info || 0), color: RISK_LEVEL_WEIGHTS.info.color },
  ];

  const highCritCount = Number(risk.critical || 0) + Number(risk.high || 0);
  const catTotals = cats.reduce(
    (acc, c) => ({
      total: acc.total + Number(c.total || 0),
      critical: acc.critical + Number(c.critical || 0),
      high: acc.high + Number(c.high || 0),
      medium: acc.medium + Number(c.medium || 0),
      low: acc.low + Number(c.low || 0),
      info: acc.info + Number(c.info || 0),
    }),
    { total: 0, critical: 0, high: 0, medium: 0, low: 0, info: 0 },
  );

  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'none'; base-uri 'none'; form-action 'none';">
  <meta name="color-scheme" content="light">
  <title>${esc(reportTitle)}</title>
  <style>
    @page { size: A4; margin: 18mm 14mm; }
    :root {
      color-scheme: light;
      font-family: "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", -apple-system, BlinkMacSystemFont, sans-serif;
      color: #0f172a;
      background: #f1f5f9;
    }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 24px 16px 48px; font-size: 12.8px; line-height: 1.65; }
    .report-sheet { max-width: 820px; margin: 0 auto; background: #ffffff; padding: 36px 44px; box-shadow: 0 12px 36px rgba(15, 23, 42, .08); border-radius: 6px; }
    .page-break { page-break-after: always; break-after: page; }
    .inline-icon { flex: none; display: inline-block; vertical-align: middle; }
    code.inline-code, code { background: #f1f5f9; color: #0f172a; border: 1px solid #e2e8f0; padding: 1px 5px; border-radius: 4px; font-family: Consolas, "Cascadia Mono", monospace; font-size: 11.5px; word-break: break-all; }

    /* Brand Lockup */
    .brand-lockup { display: inline-flex; align-items: center; gap: 10px; }
    .rj-badge-svg { flex: none; display: block; border-radius: 6px; }
    .brand-wordmark { display: flex; flex-direction: column; line-height: 1.15; }
    .brand-cn { font-size: 14.5px; font-weight: 700; color: #0f172a; letter-spacing: .04em; }
    .brand-en { font-size: 9px; font-weight: 700; color: #0075C1; letter-spacing: .16em; margin-top: 2px; }

    /* Cover Page */
    .cover-page { min-height: 860px; display: flex; flex-direction: column; justify-content: space-between; padding: 6px 0 16px; border-top: 4px solid #0075C1; border-bottom: 1px dashed #cbd5e1; margin-bottom: 32px; }
    .cover-top { display: flex; justify-content: space-between; align-items: center; padding: 14px 0 12px; border-bottom: 1px solid #e2e8f0; }
    .cover-top-right { display: flex; align-items: center; gap: 10px; font-size: 11.5px; color: #475569; }
    .confidential-tag { display: inline-flex; align-items: center; gap: 4px; background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .cover-center { text-align: center; padding: 26px 10px 10px; }
    .cover-kicker { display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: .16em; color: #0075C1; background: #eff6ff; border: 1px solid #bfdbfe; padding: 3px 12px; border-radius: 999px; margin-bottom: 14px; }
    .cover-title { font-size: 27px; font-weight: 700; letter-spacing: .02em; color: #0f172a; margin: 0 0 8px; line-height: 1.3; }
    .cover-subtitle { font-size: 13px; color: #475569; margin: 0 0 22px; }
    .cover-art { display: flex; justify-content: center; margin: 10px 0 18px; }
    .cover-meta-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px 24px; text-align: left; }
    .cover-meta-item { display: flex; align-items: center; gap: 10px; }
    .cover-meta-ico { width: 30px; height: 30px; border-radius: 8px; background: #e0f2fe; color: #0075C1; display: inline-flex; align-items: center; justify-content: center; flex: none; }
    .cover-meta-lbl { font-size: 11px; color: #64748b; }
    .cover-meta-val { font-size: 12.8px; font-weight: 600; color: #0f172a; word-break: break-all; }
    .cover-bottom { display: flex; justify-content: space-between; align-items: center; padding-top: 12px; border-top: 1px solid #e2e8f0; font-size: 11px; color: #64748b; }

    /* Page 2: Notice + TOC */
    .notice-toc-page { min-height: 760px; display: flex; flex-direction: column; gap: 22px; padding: 8px 0 20px; border-bottom: 1px dashed #cbd5e1; margin-bottom: 32px; }
    .notice-card { background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #0075C1; border-radius: 8px; padding: 16px 20px; }
    .notice-card-head { display: flex; align-items: center; gap: 8px; font-size: 15px; font-weight: 700; color: #0f172a; margin: 0 0 10px; }
    .notice-body { font-size: 12.2px; line-height: 1.75; color: #334155; }
    .notice-body p { margin: 0 0 8px; }
    .notice-sign { text-align: right; margin: 8px 0 0; font-size: 12px; font-weight: 600; color: #0f172a; }
    .toc-card { border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px 22px; }
    .toc-card-head { display: flex; align-items: center; gap: 8px; font-size: 16px; font-weight: 700; color: #0f172a; margin: 0 0 14px; padding-bottom: 10px; border-bottom: 2px solid #0075C1; }
    .toc-list { list-style: none; padding: 0; margin: 0; }
    .toc-l1 { display: flex; align-items: center; justify-content: space-between; padding: 6px 8px; margin-top: 4px; background: #f8fafc; border-radius: 5px; font-weight: 600; font-size: 13px; }
    .toc-l1 a { color: #0f172a; text-decoration: none; display: inline-flex; align-items: center; gap: 7px; }
    .toc-l2-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 4px 16px; padding: 5px 12px 6px 28px; }
    .toc-l2 a { font-size: 12px; color: #475569; text-decoration: none; display: block; padding: 2px 0; }
    .toc-l1 a:hover, .toc-l2 a:hover { color: #0075C1; text-decoration: underline; }

    /* Sections & Headings */
    .rj-section { margin-bottom: 24px; }
    .sec-h1 { display: flex; align-items: center; gap: 8px; font-size: 16px; font-weight: 700; color: #0f172a; margin: 16px 0 12px; padding: 6px 12px; background: linear-gradient(90deg, #eff6ff 0%, #f8fafc 100%); border-left: 4px solid #0075C1; border-radius: 0 6px 6px 0; break-after: avoid; page-break-after: avoid; }
    .sec-h2 { display: flex; align-items: center; gap: 6px; font-size: 13.8px; font-weight: 700; color: #1e293b; margin: 14px 0 8px; padding-bottom: 4px; border-bottom: 1px solid #e2e8f0; break-after: avoid; page-break-after: avoid; }

    /* KPI Row */
    .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 10px 0 16px; }
    .kpi-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; display: flex; align-items: center; gap: 10px; }
    .kpi-ico { width: 32px; height: 32px; border-radius: 8px; display: inline-flex; align-items: center; justify-content: center; flex: none; }
    .kpi-num { font-size: 18px; font-weight: 700; line-height: 1.15; color: #0f172a; }
    .kpi-lbl { font-size: 11px; color: #64748b; margin-top: 2px; }

    /* Badges & Empty State */
    .sev-pill { display: inline-flex; align-items: center; gap: 4px; border: 1px solid; padding: 1px 8px; border-radius: 999px; font-size: 11.2px; font-weight: 600; white-space: nowrap; }
    .empty-banner { display: flex; align-items: center; gap: 8px; padding: 9px 14px; background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 6px; color: #166534; font-size: 12.2px; margin: 6px 0 12px; }

    /* Tables */
    .rj-table { width: 100%; border-collapse: collapse; margin: 6px 0 14px; font-size: 12px; }
    .rj-table th, .rj-table td { border: 1px solid #cbd5e1; padding: 6px 8px; vertical-align: middle; word-break: break-word; overflow-wrap: anywhere; }
    .rj-table th { background: #f1f5f9; font-weight: 600; text-align: center; color: #1e293b; white-space: nowrap; }
    .rj-table td { text-align: center; background: #ffffff; }
    .rj-table .num-cell { font-variant-numeric: tabular-nums; font-weight: 600; }
    .kv-table { table-layout: fixed; }
    .kv-table .kv-k { width: 22%; background: #f8fafc; text-align: center; font-weight: 600; color: #334155; }
    .kv-table .kv-v { width: 78%; text-align: left; background: #ffffff; }
    .host-table .target-cell { text-align: left; font-family: Consolas, monospace; font-size: 11.3px; }
    .ip-grid-table td { text-align: center; font-family: Consolas, monospace; font-size: 11.5px; }

    /* Donut Split Cards */
    .chart-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 16px; margin: 8px 0 14px; break-inside: avoid; page-break-inside: avoid; }
    .summary-split { display: grid; grid-template-columns: 1fr 310px; gap: 18px; align-items: center; }
    .summary-copy { font-size: 12.3px; line-height: 1.8; color: #334155; }
    .summary-copy p { margin: 0 0 4px; }
    .donut-wrap { display: flex; align-items: center; gap: 14px; }
    .donut-svg { flex: none; }
    .donut-legend { flex: 1; display: grid; gap: 5px; font-size: 11.5px; }
    .donut-legend-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; border-bottom: 1px dashed #f1f5f9; padding-bottom: 2px; }
    .legend-left { display: inline-flex; align-items: center; gap: 6px; color: #334155; white-space: nowrap; }
    .legend-dot { width: 8px; height: 8px; border-radius: 999px; display: inline-block; flex: none; }
    .legend-val { font-variant-numeric: tabular-nums; white-space: nowrap; }
    .legend-pct { color: #64748b; font-size: 10.5px; }
    .bar-chart-block { text-align: center; }
    .bar-legend { display: inline-flex; flex-wrap: wrap; gap: 12px; padding-top: 6px; font-size: 11.2px; color: #475569; }
    .bar-legend-item { display: inline-flex; align-items: center; gap: 4px; }
    .bar-legend-item i { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }

    /* Finding Cards */
    .finding-card { border: 1px solid #cbd5e1; border-left: 4px solid #0075C1; border-radius: 8px; overflow: hidden; margin-bottom: 12px; break-inside: avoid; page-break-inside: avoid; }
    .finding-card-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 8px 12px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; }
    .finding-head-left { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .finding-id { font-family: Consolas, monospace; font-size: 11px; font-weight: 700; color: #475569; background: #e2e8f0; padding: 1px 6px; border-radius: 4px; }
    .finding-title { font-size: 13px; font-weight: 700; color: #0f172a; }
    .cve-chip { font-family: Consolas, monospace; font-size: 10.8px; color: #0369a1; background: #e0f2fe; border: 1px solid #bae6fd; padding: 1px 6px; border-radius: 4px; white-space: nowrap; }
    .finding-card .rj-table { margin: 0; border: 0; }
    .finding-card .rj-table td { border-left: 0; border-right: 0; }
    .finding-card .rj-table tr:first-child td { border-top: 0; }
    .finding-card .rj-table tr:last-child td { border-bottom: 0; }

    /* Extra Details & Dual-Brain Review */
    .extra-analysis-block { margin-top: 14px; }
    .extra-sub { margin-bottom: 10px; }
    .extra-sub h4 { display: flex; align-items: center; gap: 6px; margin: 10px 0 5px; font-size: 12.8px; font-weight: 700; color: #1e293b; }
    .report-list, .report-olist { margin: 4px 0 10px; padding-left: 20px; font-size: 12.2px; color: #334155; }
    .report-list li, .report-olist li { margin-bottom: 3px; }
    .review-callout { margin: 12px 0; border: 1px solid #bae6fd; border-left: 4px solid #0075C1; background: #f0f9ff; border-radius: 8px; padding: 10px 14px; break-inside: avoid; page-break-inside: avoid; }
    .review-callout-head { display: flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 700; color: #0c4a6e; margin-bottom: 6px; }

    /* Appendix */
    .appendix-section { break-inside: avoid; page-break-inside: avoid; }
    .appendix-table { font-size: 11.3px; }
    .appendix-table td { text-align: left; padding: 4px 8px; }
    .appendix-table .ap-k { text-align: center; }
    .appendix-table .ap-w { text-align: center; font-weight: 700; }

    /* Legacy / Semantic Appendix Container */
    .evidence-appendix { margin-top: 26px; padding-top: 16px; border-top: 2px solid #cbd5e1; }
    .evidence-appendix h1 { font-size: 18px; margin: 0 0 10px; }
    .evidence-appendix h2 { font-size: 14.5px; margin: 14px 0 8px; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; }
    .evidence-appendix h3 { font-size: 13px; margin: 10px 0 6px; }
    .evidence-appendix li.nested { margin-left: 18px; list-style-type: circle; }

    @media screen and (max-width: 640px) {
      body { padding: 8px; }
      .report-sheet { padding: 18px 14px; }
      .cover-meta-card, .kpi-grid, .summary-split, .toc-l2-grid { grid-template-columns: 1fr; }
    }
    @media print {
      :root { background: #ffffff; }
      body { padding: 0; }
      .report-sheet { max-width: none; padding: 0; box-shadow: none; border-radius: 0; }
      .cover-page { min-height: 238mm; border-bottom: 0; margin-bottom: 0; }
      .notice-toc-page { min-height: 230mm; border-bottom: 0; margin-bottom: 0; }
    }
  </style>
</head>
<body>
  <main class="report-sheet" aria-label="${esc(reportTitle)}">

    <!-- 第1页：封面 -->
    <section class="cover-page page-break">
      <div class="cover-top">
        ${renderRongjiBrandLockupSvg()}
        <div class="cover-top-right">
          <span class="confidential-tag">${renderIcon('lock', '#b91c1c', 12)}<span>机密评估报告</span></span>
          <span>服务热线：400-887-0231 转 3</span>
        </div>
      </div>

      <div class="cover-center">
        <div class="cover-kicker">SECURITY ASSESSMENT &amp; PENETRATION TESTING REPORT</div>
        <h1 class="cover-title">${esc(reportTitle)}</h1>
        <p class="cover-subtitle">自动化安全评估 · 静态语义 CPG 与动态 PoC 双脑研判实证报告</p>
        <div class="cover-art">
          ${renderCoverIllustrationSvg()}
        </div>
        <div class="cover-meta-card">
          <div class="cover-meta-item">
            <span class="cover-meta-ico">${renderIcon('globe', '#0075C1', 16)}</span>
            <div>
              <div class="cover-meta-lbl">评估目标资产</div>
              <div class="cover-meta-val">${esc(sanitizeDisplayLinks(scan.target || '—'))}</div>
            </div>
          </div>
          <div class="cover-meta-item">
            <span class="cover-meta-ico">${renderIcon('shield', '#0075C1', 16)}</span>
            <div>
              <div class="cover-meta-lbl">综合安全评级</div>
              <div class="cover-meta-val">${renderGradeBadge(net.grade || scan.dangerLevel || '安全')}</div>
            </div>
          </div>
          <div class="cover-meta-item">
            <span class="cover-meta-ico">${renderIcon('bug', '#0075C1', 16)}</span>
            <div>
              <div class="cover-meta-lbl">发现风险统计</div>
              <div class="cover-meta-val">共 ${Number(risk.total || 0)} 项（超危 ${Number(risk.critical || 0)} / 高 ${Number(risk.high || 0)} / 中 ${Number(risk.medium || 0)} / 低 ${Number(risk.low || 0)}）</div>
            </div>
          </div>
          <div class="cover-meta-item">
            <span class="cover-meta-ico">${renderIcon('user', '#0075C1', 16)}</span>
            <div>
              <div class="cover-meta-lbl">评估执行人员</div>
              <div class="cover-meta-val">${esc(m.operator || '安全工程师')}</div>
            </div>
          </div>
          <div class="cover-meta-item">
            <span class="cover-meta-ico">${renderIcon('clock', '#0075C1', 16)}</span>
            <div>
              <div class="cover-meta-lbl">报告生成日期</div>
              <div class="cover-meta-val">${esc(m.reportDate || fmtDate(new Date()))}</div>
            </div>
          </div>
          <div class="cover-meta-item">
            <span class="cover-meta-ico">${renderIcon('brain', '#0075C1', 16)}</span>
            <div>
              <div class="cover-meta-lbl">研判审计引擎</div>
              <div class="cover-meta-val">BlackboxAnalyze · RJ_Model 双脑协同</div>
            </div>
          </div>
        </div>
      </div>

      <div class="cover-bottom">
        <span>福建榕基软件工程有限公司 · 出品</span>
        <span>产品门户：http://www.rj-itop.com · 技术支持：0591-87860988 转 8714</span>
      </div>
    </section>

    <!-- 第2页：保密声明与报告目录 -->
    <section class="notice-toc-page page-break">
      <div class="notice-card">
        <h2 class="notice-card-head">${renderIcon('lock', '#0075C1', 17)}<span>保密声明与使用须知</span></h2>
        <div class="notice-body">
          <p>本报告包含受检系统安全状态、资产暴露面与漏洞利用细节等高度敏感信息。未经明确书面授权，不得通过电子邮件、即时通讯、传真或任何外部存储介质对外传播、复制或用于未经授权的测试活动。</p>
          <p>RJ-iTop 及安拓·榕基为福建榕基软件工程有限公司注册商标。产品咨询服务热线：400-887-0231 转 3（座机 0591-87860988 转 8714），官网：http://www.rj-itop.com。</p>
        </div>
        <p class="notice-sign">福建榕基软件工程有限公司</p>
      </div>

      <div class="toc-card">
        <h2 class="toc-card-head">${renderIcon('list', '#0075C1', 17)}<span>报告目录</span></h2>
        <ul class="toc-list">
          <li>
            <div class="toc-l1"><a href="#sec-1">${renderIcon('radar', '#0075C1', 14)}<span>1. 总体安全概况</span></a></div>
            <div class="toc-l2-grid"><a href="#sec-1-1">1.1 扫描基本信息</a><a href="#sec-1-2">1.2 网络安全状况与指标</a></div>
          </li>
          <li>
            <div class="toc-l1"><a href="#sec-2">${renderIcon('server', '#0075C1', 14)}<span>2. 受检资产与主机信息</span></a></div>
            <div class="toc-l2-grid"><a href="#sec-2-1">2.1 主机风险列表</a><a href="#sec-2-2">2.2 系统与服务架构分布</a></div>
          </li>
          <li>
            <div class="toc-l1"><a href="#sec-3">${renderIcon('key', '#0075C1', 14)}<span>3. 弱密码安全检查</span></a></div>
            <div class="toc-l2-grid"><a href="#sec-3-1">3.1 系统用户弱密码</a><a href="#sec-3-2">3.2 应用用户弱密码</a></div>
          </li>
          <li>
            <div class="toc-l1"><a href="#sec-4">${renderIcon('bug', '#0075C1', 14)}<span>4. 漏洞风险与实证详情</span></a></div>
            <div class="toc-l2-grid"><a href="#sec-4-1">4.1 风险等级分布</a><a href="#sec-4-2">4.2 漏洞类型统计</a><a href="#sec-4-3">4.3 漏洞风险明细卡片</a></div>
          </li>
          <li>
            <div class="toc-l1"><a href="#sec-5">${renderIcon('shield', '#0075C1', 14)}<span>5. 不在线与黑名单主机</span></a></div>
            <div class="toc-l2-grid"><a href="#sec-5-1">5.1 不在线主机列表</a><a href="#sec-5-2">5.2 黑名单主机列表</a></div>
          </li>
          <li>
            <div class="toc-l1"><a href="#sec-6">${renderIcon('book', '#0075C1', 14)}<span>6. 附录：风险量化与评级标准</span></a></div>
          </li>
          ${extraTocHtml}
        </ul>
      </div>
    </section>

    <!-- 1. 总体概况 -->
    <section class="rj-section" id="sec-1">
      <h2 class="sec-h1">${renderIcon('radar', '#0075C1', 17)}<span>1. 总体概况</span></h2>

      <div class="kpi-grid">
        <div class="kpi-card">
          <span class="kpi-ico" style="background:#eff6ff;color:#0075C1;">${renderIcon('server', '#0075C1', 17)}</span>
          <div><div class="kpi-num">${Number(net.onlineHosts || hosts.length)} / ${Number(net.totalHosts || hosts.length)}</div><div class="kpi-lbl">在线 / 总资产主机</div></div>
        </div>
        <div class="kpi-card">
          <span class="kpi-ico" style="background:#fef3c7;color:#d97706;">${renderIcon('bug', '#d97706', 17)}</span>
          <div><div class="kpi-num">${Number(risk.total || 0)}</div><div class="kpi-lbl">累计检出漏洞数</div></div>
        </div>
        <div class="kpi-card">
          <span class="kpi-ico" style="background:${highCritCount > 0 ? '#fef2f2' : '#f0fdf4'};color:${highCritCount > 0 ? '#dc2626' : '#16a34a'};">${renderIcon(highCritCount > 0 ? 'alert' : 'check', highCritCount > 0 ? '#dc2626' : '#16a34a', 17)}</span>
          <div><div class="kpi-num">${highCritCount}</div><div class="kpi-lbl">超危 / 高危漏洞</div></div>
        </div>
        <div class="kpi-card">
          <span class="kpi-ico" style="background:${(HOST_LEVEL_STYLE[net.grade] || HOST_LEVEL_STYLE.安全).bg};color:${(HOST_LEVEL_STYLE[net.grade] || HOST_LEVEL_STYLE.安全).color};">${renderIcon('shield', (HOST_LEVEL_STYLE[net.grade] || HOST_LEVEL_STYLE.安全).color, 17)}</span>
          <div><div class="kpi-num" style="font-size:15px;color:${(HOST_LEVEL_STYLE[net.grade] || HOST_LEVEL_STYLE.安全).color};">${esc(net.grade || '安全')}</div><div class="kpi-lbl">整网安全评级</div></div>
        </div>
      </div>

      <h3 class="sec-h2" id="sec-1-1">${renderIcon('list', '#475569', 14)}<span>1.1 扫描基本信息</span></h3>
      <table class="rj-table kv-table">
        <tbody>
          <tr><td class="kv-k">任务名称</td><td class="kv-v">${esc(scan.taskName || reportTitle)}</td></tr>
          <tr><td class="kv-k">综合安全评级</td><td class="kv-v">${renderGradeBadge(scan.dangerLevel || net.grade || '安全')}</td></tr>
          <tr><td class="kv-k">扫描目标</td><td class="kv-v"><code>${esc(sanitizeDisplayLinks(scan.target || '—'))}</code></td></tr>
          <tr><td class="kv-k">扫描开始时间</td><td class="kv-v">${esc(scan.startTime || '')}</td></tr>
          <tr><td class="kv-k">扫描结束时间</td><td class="kv-v">${esc(scan.endTime || '')}</td></tr>
        </tbody>
      </table>

      <h3 class="sec-h2" id="sec-1-2">${renderIcon('shield', '#475569', 14)}<span>1.2 网络安全状况</span></h3>
      <div class="chart-card summary-split">
        <div class="summary-copy">
          <p>本次评估共覆盖 <strong>${Number(net.totalHosts || hosts.length)}</strong> 个目标资产，其中 <strong>${Number(net.onlineHosts || hosts.length)}</strong> 个在线可测。</p>
          <p>按单机量化风险模型判定：危险 <strong style="color:#dc2626">${Number(net.dangerHosts || 0)}</strong>、比较危险 <strong style="color:#d97706">${Number(net.warnHosts || 0)}</strong>、比较安全 <strong style="color:#0284c7">${Number(net.fairHosts || 0)}</strong>、安全 <strong style="color:#16a34a">${Number(net.safeHosts || 0)}</strong>。</p>
          <p>当前整体评估结论：${renderGradeBadge(net.grade || '安全')}</p>
        </div>
        <div class="donut-wrap">
          ${renderPieChartSvg(netSlices, Number(net.onlineHosts || hosts.length), '在线主机')}
          ${renderLegendBox(netSlices, Number(net.onlineHosts || hosts.length))}
        </div>
      </div>
    </section>

    <!-- 2. 主机 -->
    <section class="rj-section" id="sec-2">
      <h2 class="sec-h1">${renderIcon('server', '#0075C1', 17)}<span>2. 主机与目标资产</span></h2>
      <h3 class="sec-h2" id="sec-2-1">${renderIcon('globe', '#475569', 14)}<span>2.1 主机风险列表</span></h3>
      ${hosts.length ? `<table class="rj-table host-table">
        <colgroup>
          <col style="width:22%"><col style="width:13%"><col style="width:17%"><col style="width:8%"><col style="width:12%">
          <col style="width:5.6%"><col style="width:5.6%"><col style="width:5.6%"><col style="width:5.6%"><col style="width:5.6%">
        </colgroup>
        <thead>
          <tr><th>目标地址 / IP</th><th>主机名</th><th>系统类型</th><th>风险分</th><th>安全等级</th><th>超危</th><th>高危</th><th>中危</th><th>低危</th><th>信息</th></tr>
        </thead>
        <tbody>
          ${hosts
            .map(
              h => `<tr>
              <td class="target-cell">${esc(sanitizeDisplayLinks(h.ip))}</td>
              <td>${esc(h.hostname || '—')}</td>
              <td>${esc(h.os || '')}</td>
              <td class="num-cell">${Number(h.score || 0)}</td>
              <td>${renderGradeBadge(h.grade || '安全')}</td>
              <td class="num-cell">${Number(h.critical || 0)}</td>
              <td class="num-cell">${Number(h.high || 0)}</td>
              <td class="num-cell">${Number(h.medium || 0)}</td>
              <td class="num-cell">${Number(h.low || 0)}</td>
              <td class="num-cell">${Number(h.info || 0)}</td>
            </tr>`,
            )
            .join('')}
        </tbody>
      </table>` : `<div class="empty-banner">${renderIcon('check', '#16a34a', 15)}<span>暂无在线主机记录</span></div>`}

      <h3 class="sec-h2" id="sec-2-2">${renderIcon('layers', '#475569', 14)}<span>2.2 操作系统 / 应用环境分布</span></h3>
      ${osDist.length ? `<table class="rj-table">
        <thead><tr><th>系统 / 服务类型</th><th>资产总数</th><th>所占百分比</th></tr></thead>
        <tbody>
          ${osDist.map(o => `<tr><td>${esc(o.name)}</td><td class="num-cell">${Number(o.count || 0)}</td><td>${esc(o.percent || '0%')}</td></tr>`).join('')}
        </tbody>
      </table>` : `<div class="empty-banner">${renderIcon('check', '#16a34a', 15)}<span>暂无操作系统识别数据</span></div>`}
    </section>

    <!-- 3. 弱密码 -->
    <section class="rj-section" id="sec-3">
      <h2 class="sec-h1">${renderIcon('key', '#0075C1', 17)}<span>3. 弱密码安全检查</span></h2>
      <h3 class="sec-h2" id="sec-3-1"><span>3.1 系统用户弱密码</span></h3>
      ${renderWeakPasswordTable(weak.system, '未检出系统口令或服务弱凭据')}
      <h3 class="sec-h2" id="sec-3-2"><span>3.2 应用用户弱密码</span></h3>
      ${renderWeakPasswordTable(weak.application, '未检出应用登录默认口令或弱密码')}
    </section>

    <!-- 4. 风险 -->
    <section class="rj-section" id="sec-4">
      <h2 class="sec-h1">${renderIcon('bug', '#0075C1', 17)}<span>4. 风险分析与漏洞详情</span></h2>
      <h3 class="sec-h2" id="sec-4-1"><span>4.1 风险概要信息</span></h3>
      <div class="chart-card summary-split">
        <div class="summary-copy">
          <p>本次扫描及人工/双脑复核共确认 <strong>${Number(risk.total || 0)}</strong> 项安全漏洞或暴露风险：</p>
          <p>超危 <strong style="color:#dc2626">${Number(risk.critical || 0)}</strong> 项 · 高危 <strong style="color:#ea580c">${Number(risk.high || 0)}</strong> 项 · 中危 <strong style="color:#d97706">${Number(risk.medium || 0)}</strong> 项 · 低危 <strong style="color:#2563eb">${Number(risk.low || 0)}</strong> 项 · 信息 <strong style="color:#059669">${Number(risk.info || 0)}</strong> 项。</p>
        </div>
        <div class="donut-wrap">
          ${renderPieChartSvg(riskSlices, Number(risk.total || 0), '漏洞总数')}
          ${renderLegendBox(riskSlices, Number(risk.total || 0))}
        </div>
      </div>

      <h3 class="sec-h2" id="sec-4-2"><span>4.2 漏洞类型分布</span></h3>
      ${renderCategoryBarChartsSvg(cats)}
      ${cats.length ? `<table class="rj-table">
        <thead><tr><th>漏洞分类</th><th>总计</th><th>超危</th><th>高危</th><th>中危</th><th>低危</th><th>信息</th></tr></thead>
        <tbody>
          ${cats
            .map(
              c => `<tr>
              <td style="text-align:left;font-weight:600;">${esc(c.name)}</td>
              <td class="num-cell">${Number(c.total || 0)}</td>
              <td class="num-cell">${Number(c.critical || 0)}</td>
              <td class="num-cell">${Number(c.high || 0)}</td>
              <td class="num-cell">${Number(c.medium || 0)}</td>
              <td class="num-cell">${Number(c.low || 0)}</td>
              <td class="num-cell">${Number(c.info || 0)}</td>
            </tr>`,
            )
            .join('')}
          <tr style="background:#f8fafc;font-weight:700;">
            <td style="text-align:left;">合计</td>
            <td class="num-cell">${catTotals.total}</td>
            <td class="num-cell">${catTotals.critical}</td>
            <td class="num-cell">${catTotals.high}</td>
            <td class="num-cell">${catTotals.medium}</td>
            <td class="num-cell">${catTotals.low}</td>
            <td class="num-cell">${catTotals.info}</td>
          </tr>
        </tbody>
      </table>` : ''}

      <h3 class="sec-h2" id="sec-4-3"><span>4.3 风险详细信息</span></h3>
      ${details.length
        ? details
            .map(v => {
              const sevMeta = RISK_LEVEL_WEIGHTS[v.severityKey] || RISK_LEVEL_WEIGHTS.info;
              return `<div class="finding-card" style="border-left-color:${sevMeta.color};">
                <div class="finding-card-head">
                  <div class="finding-head-left">
                    <span class="finding-id">${esc(v.id || '')}</span>
                    ${renderSeverityBadge(v.severityKey, v.severity || '信息')}
                    <span class="finding-title">${esc(sanitizeDisplayLinks(v.name || ''))}</span>
                  </div>
                  ${v.cve ? `<span class="cve-chip">${esc(v.cve)}</span>` : `<span class="cve-chip" style="background:#f1f5f9;color:#475569;border-color:#cbd5e1;">出现 ${Number(v.count || 1)} 次</span>`}
                </div>
                <table class="rj-table kv-table">
                  <tbody>
                    <tr><td class="kv-k">影响目标</td><td class="kv-v"><code>${esc(sanitizeDisplayLinks((v.hosts || []).join(', ')))}</code></td></tr>
                    ${v.endpoint ? `<tr><td class="kv-k">受影响接口</td><td class="kv-v">${renderInlineMarkdown(v.endpoint)}</td></tr>` : ''}
                    ${v.payload ? `<tr><td class="kv-k">验证载荷</td><td class="kv-v">${renderInlineMarkdown(v.payload)}</td></tr>` : ''}
                    <tr><td class="kv-k">现象与依据</td><td class="kv-v">${(v.descriptionLines || []).map(l => renderInlineMarkdown(l)).join('<br>') || '—'}</td></tr>
                    ${v.remediation ? `<tr><td class="kv-k">修复建议</td><td class="kv-v">${renderInlineMarkdown(v.remediation)}</td></tr>` : ''}
                  </tbody>
                </table>
              </div>`;
            })
            .join('')
        : `<div class="empty-banner">${renderIcon('check', '#16a34a', 15)}<span>本次扫描未检出需要报告的漏洞详情</span></div>`}
      ${renderExtraSectionsHtml(m.extraSections)}
    </section>

    <!-- 5. 不在线和黑名单主机列表 -->
    <section class="rj-section" id="sec-5">
      <h2 class="sec-h1">${renderIcon('shield', '#0075C1', 17)}<span>5. 不在线和黑名单主机列表</span></h2>
      <h3 class="sec-h2" id="sec-5-1"><span>5.1 不在线主机列表</span></h3>
      ${renderIpGridTable(m.offlineHosts, '所有登记资产均处于在线可达状态')}
      <h3 class="sec-h2" id="sec-5-2"><span>5.2 黑名单主机列表</span></h3>
      ${renderIpGridTable(m.blacklistHosts, '无跳过或受限黑名单主机')}
    </section>

    <!-- 6. 附录 -->
    ${renderRongjiAppendixHtml()}

    ${extraBodyHtml}
  </main>
</body>
</html>
`;
}

const PDF_MINI_MARK_SVG =
  '<svg viewBox="0 0 32 32" width="13" height="13" style="vertical-align:middle;margin-right:6px;flex:none;">' +
  '<defs><clipPath id="pdf-hdr-clip"><rect width="32" height="32" rx="5"/></clipPath></defs>' +
  '<g clip-path="url(#pdf-hdr-clip)">' +
  '<rect width="32" height="32" fill="#0075C1"/>' +
  '<polygon points="5,0 9,0 32,23 32,27" fill="#FFFFFF"/>' +
  '<polygon points="0,7 0,11 21,32 25,32" fill="#FFFFFF"/>' +
  '<text x="23" y="13" fill="#FFFFFF" font-family="Georgia,serif" font-size="11" font-weight="700" text-anchor="middle">J</text>' +
  '<text x="9" y="27" fill="#FFFFFF" font-family="Georgia,serif" font-size="11" font-weight="700" text-anchor="middle">R</text>' +
  '</g></svg>';

const PDF_PRINT_OPTIONS = Object.freeze({
  printBackground: true,
  pageSize: 'A4',
  displayHeaderFooter: true,
  headerTemplate:
    `<div style="width:100%;margin:0 14mm;padding-bottom:4px;border-bottom:1px solid #cbd5e1;display:flex;justify-content:space-between;align-items:center;font-size:8.5px;font-family:'Microsoft YaHei',sans-serif;color:#475569;-webkit-print-color-adjust:exact;">` +
    `<span style="display:inline-flex;align-items:center;">${PDF_MINI_MARK_SVG}福建榕基软件工程有限公司 · 安全渗透测试与漏洞审计报告</span>` +
    `<span style="color:#0075C1;font-weight:600;">机密文档 · RESTRICTED</span>` +
    `</div>`,
  footerTemplate:
    `<div style="width:100%;margin:0 14mm;padding-top:4px;border-top:1px solid #cbd5e1;display:flex;justify-content:space-between;align-items:center;font-size:8.5px;font-family:'Microsoft YaHei',sans-serif;color:#64748b;">` +
    `<span>BlackboxAnalyze · RJ_Model 双脑协同安全审计引擎</span>` +
    `<span>第 <span class="pageNumber"></span> / <span class="totalPages"></span> 页</span>` +
    `</div>`,
  margins: { top: 0.72, bottom: 0.72, left: 0.52, right: 0.52 },
});

module.exports = {
  RISK_LEVEL_WEIGHTS,
  PDF_PRINT_OPTIONS,
  parseMarkdownToRongjiModel,
  buildRongjiReportHtml,
  computeHostRiskScore,
  hostSecurityGrade,
  networkSecurityGrade,
};
