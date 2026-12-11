'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const STEP_STATUS_LABELS = {
  returned: '已返回',
  missing: '未收到结果',
  received: '已接收',
};

function defaultReadableRoot(userDataDir) {
  return path.join(path.resolve(String(userDataDir || '')), 'readable-transcripts');
}

function sanitizeId(id) {
  const clean = String(id || '').trim().toLowerCase();
  if (!UUID_RE.test(clean)) throw new Error('invalid_transcript_id');
  return clean;
}

function formatIsoAndLocal(ms) {
  const num = Number(ms);
  if (!Number.isFinite(num) || num <= 0) return null;
  try {
    const d = new Date(num);
    const pad = (n) => String(n).padStart(2, '0');
    const local = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
    return `${local} (${d.toISOString()})`;
  } catch {
    return null;
  }
}

function summarizeTranscript(turns, fallbackTitle = '') {
  const rows = Array.isArray(turns) ? turns : [];
  let stepsCount = 0;
  let failedStepsCount = 0;
  let firstUserText = '';
  for (const turn of rows) {
    if (!firstUserText && turn?.role === 'user' && typeof turn.content === 'string' && turn.content.trim()) {
      firstUserText = turn.content.trim().replace(/\s+/g, ' ').slice(0, 80);
    }
    const steps = Array.isArray(turn?.steps) ? turn.steps : [];
    stepsCount += steps.length;
    for (const s of steps) {
      if (s?.failed === true) failedStepsCount++;
    }
  }
  const title = String(fallbackTitle || firstUserText || '新对话').trim().slice(0, 120);
  return {
    title,
    turns_count: rows.length,
    steps_count: stepsCount,
    failed_steps_count: failedStepsCount,
  };
}

function safeFence(text) {
  const raw = String(text || '');
  let fence = '~~~~';
  while (raw.includes(fence)) fence += '~';
  return fence;
}

/**
 * Render one conversation or task transcript into structured, AI-friendly Markdown
 * preserving user messages, chronological tool steps/commands/errors, and assistant outputs.
 */
function formatConversationMarkdown(entry) {
  const record = entry || {};
  const turns = Array.isArray(record.turns) ? record.turns : [];
  const stats = summarizeTranscript(turns, record.title);
  const kindLabel = record.kind === 'task' ? 'task (任务绑定对话)' : 'conversation (独立对话)';
  const lines = [
    `# ${stats.title}`,
    '',
    '## Metadata',
    `- **ID**: \`${record.id || 'unsaved'}\``,
    `- **Kind**: ${kindLabel}`,
    `- **Turns**: ${stats.turns_count}`,
    `- **Tool Steps**: ${stats.steps_count} (failed: ${stats.failed_steps_count})`,
  ];
  const createdStr = formatIsoAndLocal(record.created_at);
  const updatedStr = formatIsoAndLocal(record.updated_at);
  if (createdStr) lines.push(`- **Created**: ${createdStr}`);
  if (updatedStr) lines.push(`- **Updated**: ${updatedStr}`);
  if (record.workspace_path) lines.push(`- **Workspace**: \`${record.workspace_path}\``);
  else if (record.workspace_id) lines.push(`- **Workspace ID**: \`${record.workspace_id}\``);
  if (record.target_url) lines.push(`- **Target URL**: ${record.target_url}`);
  lines.push('');

  turns.forEach((turn, idx) => {
    const roleTitle = turn?.role === 'user' ? 'User' : 'Assistant';
    lines.push(`## Turn ${idx + 1} · ${roleTitle}`);
    const headerMeta = [turn?.header, turn?.meta].filter(Boolean).join(' · ');
    if (headerMeta) {
      lines.push(`> ${headerMeta}`);
      lines.push('');
    }
    const steps = Array.isArray(turn?.steps) ? turn.steps : [];
    if (steps.length) {
      lines.push('### Execution Steps');
      steps.forEach((step, sIdx) => {
        const statusTag = step?.failed ? 'FAILED' : (STEP_STATUS_LABELS[step?.status] || 'OK');
        const stepName = step?.label || step?.command || step?.kind || 'step';
        lines.push(`${sIdx + 1}. **[${statusTag}] [${step?.kind || 'tool'}] ${stepName}**`);
        if (step?.command) lines.push(`   - Command: \`${step.command}\``);
        if (step?.path) lines.push(`   - Path: \`${step.path}\``);
        if (step?.detail && String(step.detail).trim()) {
          const detailText = String(step.detail).trimEnd();
          const fence = safeFence(detailText);
          lines.push(`   ${fence}text`);
          for (const line of detailText.split(/\r?\n/)) lines.push(`   ${line}`);
          lines.push(`   ${fence}`);
        }
      });
      lines.push('');
    }
    const content = typeof turn?.content === 'string' ? turn.content.trimEnd() : '';
    if (content) {
      lines.push(content);
      lines.push('');
    }
  });

  return lines.join('\n').trimEnd() + '\n';
}

async function writeAtomicText(filePath, content) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  const temp = `${filePath}.${randomUUID()}.tmp`;
  try {
    await fs.writeFile(temp, String(content || ''), 'utf8');
    await fs.rename(temp, filePath);
  } catch (error) {
    await fs.rm(temp, { force: true }).catch(() => {});
    throw error;
  }
}

function buildNormalizedEntry(raw) {
  const id = sanitizeId(raw.id);
  const kind = raw.kind === 'task' ? 'task' : 'conversation';
  const turns = Array.isArray(raw.turns) ? raw.turns : [];
  const stats = summarizeTranscript(turns, raw.title);
  const updatedAt = Number.isFinite(Number(raw.updated_at)) ? Number(raw.updated_at) : Date.now();
  const createdAt = Number.isFinite(Number(raw.created_at)) ? Number(raw.created_at) : updatedAt;
  return {
    schema: 'bba-readable-transcript-v1',
    id,
    kind,
    title: stats.title,
    workspace_id: raw.workspace_id || null,
    workspace_path: raw.workspace_path || null,
    target_url: raw.target_url || null,
    created_at: createdAt,
    updated_at: updatedAt,
    created_iso: new Date(createdAt).toISOString(),
    updated_iso: new Date(updatedAt).toISOString(),
    turns_count: stats.turns_count,
    steps_count: stats.steps_count,
    failed_steps_count: stats.failed_steps_count,
    turns,
  };
}

async function syncSingleReadableTranscript(readableRoot, rawEntry) {
  const entry = buildNormalizedEntry(rawEntry);
  const subdir = entry.kind === 'task' ? 'tasks' : 'conversations';
  const dir = path.join(path.resolve(readableRoot), subdir);
  const mdPath = path.join(dir, `${entry.id}.md`);
  const jsonPath = path.join(dir, `${entry.id}.json`);
  const markdown = formatConversationMarkdown(entry);
  await writeAtomicText(jsonPath, JSON.stringify(entry, null, 2) + '\n');
  await writeAtomicText(mdPath, markdown);
  return {
    id: entry.id,
    kind: entry.kind,
    title: entry.title,
    workspace_id: entry.workspace_id,
    workspace_path: entry.workspace_path,
    target_url: entry.target_url,
    created_at: entry.created_at,
    updated_at: entry.updated_at,
    updated_iso: entry.updated_iso,
    turns_count: entry.turns_count,
    steps_count: entry.steps_count,
    failed_steps_count: entry.failed_steps_count,
    md_path: mdPath,
    json_path: jsonPath,
  };
}

async function removeReadableRecord(readableRoot, kind, id) {
  const cleanId = sanitizeId(id);
  const subdir = kind === 'task' ? 'tasks' : 'conversations';
  const base = path.join(path.resolve(readableRoot), subdir, cleanId);
  await Promise.all([
    fs.rm(`${base}.md`, { force: true }).catch(() => {}),
    fs.rm(`${base}.json`, { force: true }).catch(() => {}),
  ]);
}

async function collectIndexEntries(readableRoot) {
  const root = path.resolve(readableRoot);
  const items = [];
  for (const [subdir, kind] of [['conversations', 'conversation'], ['tasks', 'task']]) {
    const dir = path.join(root, subdir);
    let names = [];
    try {
      names = await fs.readdir(dir);
    } catch (error) {
      if (error?.code === 'ENOENT') continue;
      throw error;
    }
    for (const name of names) {
      if (!name.endsWith('.json')) continue;
      const id = name.slice(0, -5);
      if (!UUID_RE.test(id)) continue;
      const jsonPath = path.join(dir, name);
      const mdPath = path.join(dir, `${id}.md`);
      try {
        const parsed = JSON.parse(await fs.readFile(jsonPath, 'utf8'));
        items.push({
          id: parsed.id || id,
          kind: parsed.kind || kind,
          title: parsed.title || '新对话',
          workspace_id: parsed.workspace_id || null,
          workspace_path: parsed.workspace_path || null,
          target_url: parsed.target_url || null,
          created_at: parsed.created_at || parsed.updated_at || 0,
          updated_at: parsed.updated_at || 0,
          updated_iso: parsed.updated_iso || null,
          turns_count: Number(parsed.turns_count) || (Array.isArray(parsed.turns) ? parsed.turns.length : 0),
          steps_count: Number(parsed.steps_count) || 0,
          failed_steps_count: Number(parsed.failed_steps_count) || 0,
          md_path: mdPath,
          json_path: jsonPath,
        });
      } catch {
        /* skip unreadable index fragment */
      }
    }
  }
  items.sort((a, b) => (b.updated_at - a.updated_at) || a.id.localeCompare(b.id));
  return items;
}

async function rebuildReadableIndex(readableRoot) {
  const root = path.resolve(readableRoot);
  await fs.mkdir(root, { recursive: true });
  const items = await collectIndexEntries(root);
  const indexPath = path.join(root, 'index.json');
  const latestPath = path.join(root, 'LATEST.md');
  const readmePath = path.join(root, 'README.md');

  const indexDoc = {
    schema: 'bba-readable-transcript-index-v1',
    generated_at: new Date().toISOString(),
    count: items.length,
    latest_id: items[0]?.id || null,
    latest_md_path: items[0] ? latestPath : null,
    items,
  };
  await writeAtomicText(indexPath, JSON.stringify(indexDoc, null, 2) + '\n');

  if (items.length) {
    try {
      const latestMd = await fs.readFile(items[0].md_path, 'utf8');
      await writeAtomicText(latestPath, latestMd);
    } catch {
      /* ignore missing latest target */
    }
  } else {
    await fs.rm(latestPath, { force: true }).catch(() => {});
  }

  const readme = [
    '# Blackbox Analyze Readable Transcripts',
    '',
    'Plaintext Markdown and JSON mirrors of desktop conversations for offline inspection and analysis by other AI agents.',
    '',
    '- `index.json`: Sorted index (newest first) of all independent conversations and task-bound conversations.',
    '- `LATEST.md`: Full Markdown transcript (including tool steps, commands, and errors) of the most recently updated conversation.',
    '- `conversations/<uuid>.md|json`: Independent conversations.',
    '- `tasks/<uuid>.md|json`: Task-bound conversations.',
    '',
    'You can also read or export from the project CLI (`node desktop/read-conversations.cjs --list` or `--latest`).',
    '',
  ].join('\n');
  await writeAtomicText(readmePath, readme);
  return { dir: root, index_path: indexPath, latest_path: items.length ? latestPath : null, count: items.length, items };
}

/**
 * Backfill / synchronize every encrypted independent conversation and task chat history
 * record into unencrypted `readable-transcripts/` Markdown + JSON files.
 */
async function syncAllReadableTranscripts({
  userDataDir,
  readableRoot = null,
  conversationStore = null,
  taskChatHistoryStore = null,
  readWorkspaces = null,
  taskMetaMap = null,
} = {}) {
  const root = readableRoot ? path.resolve(readableRoot) : defaultReadableRoot(userDataDir);
  const workspaces = typeof readWorkspaces === 'function' ? (readWorkspaces() || []) : [];
  const wsById = new Map(workspaces.filter(w => w && w.id).map(w => [w.id, w]));
  let syncedConversations = 0;
  let syncedTasks = 0;
  let skipped = 0;

  if (conversationStore) {
    let names = [];
    try {
      names = await fs.readdir(conversationStore.root);
    } catch (error) {
      if (error?.code !== 'ENOENT') throw error;
    }
    for (const name of names) {
      if (!name.endsWith('.json')) continue;
      const id = name.slice(0, -5);
      if (!UUID_RE.test(id)) continue;
      const rec = await conversationStore.load(id).catch(() => null);
      if (!rec || rec.state !== 'available') { skipped++; continue; }
      const ws = rec.workspace_id ? wsById.get(rec.workspace_id) : null;
      await syncSingleReadableTranscript(root, {
        id: rec.id,
        kind: 'conversation',
        workspace_id: rec.workspace_id,
        workspace_path: ws?.path || null,
        created_at: rec.created_at,
        updated_at: rec.updated_at,
        turns: rec.turns,
      });
      syncedConversations++;
    }
  }

  if (taskChatHistoryStore) {
    let names = [];
    try {
      names = await fs.readdir(taskChatHistoryStore.root);
    } catch (error) {
      if (error?.code !== 'ENOENT') throw error;
    }
    for (const name of names) {
      if (!name.endsWith('.json')) continue;
      const id = name.slice(0, -5);
      if (!UUID_RE.test(id)) continue;
      const rec = await taskChatHistoryStore.load(id).catch(() => null);
      if (!rec || rec.state !== 'available') { skipped++; continue; }
      let mtime = Date.now();
      let ctime = mtime;
      try {
        const st = await fs.stat(path.join(taskChatHistoryStore.root, name));
        mtime = Math.round(st.mtimeMs || mtime);
        ctime = Math.round(st.birthtimeMs || mtime);
      } catch { /* ignore stat error */ }
      const meta = taskMetaMap?.get?.(id) || {};
      await syncSingleReadableTranscript(root, {
        id,
        kind: 'task',
        title: meta.title || `任务 ${id.slice(0, 8)}`,
        target_url: meta.target_url || null,
        created_at: ctime,
        updated_at: mtime,
        turns: rec.turns,
      });
      syncedTasks++;
    }
  }

  const index = await rebuildReadableIndex(root);
  return {
    dir: root,
    index_path: index.index_path,
    latest_path: index.latest_path,
    synced: syncedConversations + syncedTasks,
    synced_conversations: syncedConversations,
    synced_tasks: syncedTasks,
    skipped,
    count: index.count,
  };
}

module.exports = {
  buildNormalizedEntry,
  collectIndexEntries,
  defaultReadableRoot,
  formatConversationMarkdown,
  rebuildReadableIndex,
  removeReadableRecord,
  sanitizeId,
  summarizeTranscript,
  syncAllReadableTranscripts,
  syncSingleReadableTranscript,
};
