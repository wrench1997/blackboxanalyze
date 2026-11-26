'use strict';

const { inScope, httpTargetURL } = require('./policy.cjs');

const SAFE_SCHEMES = new Set(['http', 'https', 'relative']);
const MAX_OPTIONS = 64;
const MAX_LABEL_CHARS = 96;

function safeNavigationLabel(value) {
  if (typeof value !== 'string') return { label: '', label_state: 'not_observed' };
  let text = value.normalize('NFKC')
    .replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2060-\u206f]/g, ' ')
    .replace(/\bhttps?:\/\/[^\s]+/giu, '[url]')
    .replace(/[?&][^=\s&#]+=[^&#\s]*/gu, '[query]')
    .replace(/(^|\s)\/(?:[^\s?#]+)(?:\?[^\s#]*)?/gu, '$1[path]')
    .replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/giu, '[email]')
    .replace(/(?<!\w)\+?\d[\d ().-]{6,}\d(?!\w)/gu, '[number]')
    .replace(/\b[A-Z0-9_-]{32,}\b/giu, '[identifier]')
    .replace(/\s+/g, ' ').trim();
  if (!text) return { label: '', label_state: 'empty' };
  const chars = Array.from(text);
  const truncated = chars.length > MAX_LABEL_CHARS;
  text = chars.slice(0, MAX_LABEL_CHARS).join('');
  return { label: text, label_state: truncated ? 'truncated' : 'observed' };
}

function boundedOption(link, index) {
  return {
    link_id: `link_${index + 1}`,
    method: 'GET',
    same_origin: true,
    target_shape: link.target_shape,
    query_present: link.query_present,
    fragment_present: link.fragment_present,
    path_segment_count: link.path_segment_count,
    path_segment_shape: [...link.path_segment_shape],
    query_key_count: link.query_key_count,
    query_key_shape: [...link.query_key_shape],
  };
}

class SafeNavigationRegistry {
  constructor() { this.current = null; }

  bind({ taskId, capture, generation, pageUrl, targetUrls, targetLabels = [] }) {
    this.current = null;
    if (!capture || typeof taskId !== 'string' || !Array.isArray(targetUrls) ||
        !Array.isArray(capture.navigation?.links) || capture.navigation.links.length !== targetUrls.length ||
        !Number.isSafeInteger(generation)) return [];
    let origin;
    try { origin = httpTargetURL(String(capture.origin) + '/').origin; }
    catch { return []; }
    let page;
    try { page = httpTargetURL(pageUrl); }
    catch { return []; }
    if (page.origin !== origin || page.pathname !== capture.page_path) return [];

    const targets = new Map();
    const labels = new Map();
    const options = [];
    const seen = new Set();
    for (let index = 0; index < targetUrls.length && options.length < MAX_OPTIONS; index++) {
      const href = targetUrls[index];
      const link = capture.navigation.links[index];
      if (typeof href !== 'string' || !link || link.method !== 'GET' || link.same_origin !== true ||
          !SAFE_SCHEMES.has(link.scheme_class || 'not_observed') || link.fragment_present === true) continue;
      let url;
      try { url = httpTargetURL(href); }
      catch { continue; }
      if (url.origin !== origin || !inScope(url.href, origin) || url.href === page.href || seen.has(url.href)) continue;
      const id = `link_${index + 1}`;
      seen.add(url.href);
      targets.set(id, url.href);
      labels.set(id, safeNavigationLabel(targetLabels[index]));
      options.push(boundedOption(link, index));
    }
    this.current = {
      taskId,
      captureId: capture.capture_id,
      origin,
      generation,
      pageUrl: page.href,
      targets,
      labels,
      consumed: new Set(),
    };
    return options;
  }

  resolve({ taskId, captureId, linkId, origin, generation, pageUrl, currentCaptureId,
            taskStatus, paused, stopped }) {
    const row = this.current;
    if (!row || row.taskId !== taskId || row.captureId !== captureId ||
        row.origin !== origin || row.generation !== generation || row.pageUrl !== pageUrl ||
        currentCaptureId !== captureId || taskStatus !== 'created' || paused || stopped)
      throw new Error('safe_navigation_candidate_stale');
    if (typeof linkId !== 'string' || !/^link_[1-9][0-9]{0,3}$/.test(linkId) ||
        row.consumed.has(linkId) || !row.targets.has(linkId))
      throw new Error('safe_navigation_candidate_unavailable');
    row.consumed.add(linkId);
    const href = row.targets.get(linkId);
    if (!inScope(href, row.origin)) throw new Error('safe_navigation_target_out_of_scope');
    return href;
  }

  agentContext({ taskId, captureId, origin, generation, pageUrl, currentCaptureId,
                 taskStatus, paused, stopped }) {
    const row = this.current;
    if (!row || row.taskId !== taskId || row.captureId !== captureId ||
        row.origin !== origin || row.generation !== generation || row.pageUrl !== pageUrl ||
        currentCaptureId !== captureId || taskStatus !== 'created' || paused || stopped) return null;
    return {
      schema: 'bba-agent-page-navigation-context-v1',
      capture_id: captureId,
      links: [...row.labels].map(([link_id, value]) => ({ link_id, ...value })),
    };
  }

  clear() { this.current = null; }
}

module.exports = { SafeNavigationRegistry, MAX_OPTIONS, MAX_LABEL_CHARS, safeNavigationLabel };
