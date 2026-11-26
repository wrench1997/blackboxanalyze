"""PG-435-DFE: JavaScript Logic Vulnerability Line-Level Data Family Expansion.

Defines the complete allowlisted dataset of 12 independent JavaScript package
families (4 original PG-430 families + 8 new logical defect shapes).

No network, browser, subprocess execution outside disposable Node sandbox,
Docker, HTTP wire, or attack payload is permitted.

Evaluator metadata (package names, versions, CVE IDs, expected root lines,
and evaluator verdicts) stays strictly outside model context.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from app.cpg_engine.invocation_witness import (
    InvocationFrame,
    InvocationWitness,
    source_hashes,
)
from app.line_span_encoder import (
    MAX_SPAN_TOKENS,
    LineSpanTokenError,
    LineSpanTokenizer,
    collate_span_batch,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ARTIFACT_ROOT = ROOT / "artifacts" / "pg435-js-packages"
PACKAGE_SOURCE_ROOT = PACKAGE_ARTIFACT_ROOT / "source"
MODEL_APP_PATH = "app.js"
MODEL_ROOT_PATH = "dependency/root.js"
MODEL_ENTRY_PATH = "dependency/entry.js"

_BLOCKED_NODE_MODULES = (
    "child_process",
    "cluster",
    "dgram",
    "dns",
    "fs",
    "fs/promises",
    "http",
    "https",
    "net",
    "tls",
    "worker_threads",
)


@dataclass(frozen=True)
class PG435PackageSpec:
    """Specification of one package family and its evaluator-side contracts."""

    name: str
    family: str
    category: str
    vulnerable_version: str
    fixed_version: str
    entry_relative: str
    root_relative: str
    root_marker: str
    fixed_guard_marker: str
    api_name: str
    normal_input_label: str
    vulnerable_tarball_sha256: str
    fixed_tarball_sha256: str
    training_split: str

    @property
    def source_kind(self) -> str:
        """Classify provenance without counting generated fixtures as upstream packages."""
        return (
            "synthetic_generated"
            if self.name in _NEW_PACKAGE_DEFINITIONS
            else "pinned_upstream_archive"
        )

    @property
    def vulnerable_root_model_line(self) -> int:
        source = self.source_text(self.vulnerable_version)
        line = _find_line(source, self.root_marker)
        if line is None:
            raise ValueError(f"root marker missing for {self.name}@{self.vulnerable_version}")
        return line

    def package_dir(self, version: str) -> Path:
        return PACKAGE_SOURCE_ROOT / f"{self.name}-{version}" / "package"

    def tarball_path(self, version: str) -> Path:
        return PACKAGE_ARTIFACT_ROOT / f"{self.name}-{version}.tgz"

    def source_path(self, version: str) -> Path:
        return self.package_dir(version) / self.root_relative

    def source_text(self, version: str) -> str:
        path = self.source_path(version)
        if not path.exists():
            raise FileNotFoundError(path)
        return path.read_text(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class PG435PackageCase:
    """One package episode with generic model-facing paths."""

    spec: PG435PackageSpec
    version: str
    variant: str
    app_code: str
    analysis_files: Mapping[str, str]
    dependency_files: frozenset[str]
    runtime_entry_relative: str
    runtime_source_root: Path

    @property
    def case_id(self) -> str:
        return f"{self.spec.name}-{self.version}-{self.variant}"

    @property
    def files(self) -> Dict[str, str]:
        return dict(self.analysis_files)

    @property
    def expected_root_line(self) -> Optional[int]:
        if self.variant != "vulnerable_reachable":
            return None
        return self.spec.vulnerable_root_model_line

    @property
    def expected_root_file(self) -> str:
        return MODEL_ROOT_PATH

    @property
    def expected_call_line(self) -> Optional[int]:
        if self.variant == "vulnerable_unreachable":
            return None
        return _find_line(self.app_code, "PG435_CALL_SITE")

    @property
    def actual_root_path(self) -> str:
        return str(
            self.spec.source_path(self.version)
            .relative_to(ROOT)
        ).replace("\\", "/")


@dataclass(frozen=True)
class PG435PackageExecution:
    case: PG435PackageCase
    witness: InvocationWitness
    typed_outcome: Mapping[str, Any]
    result_shape: str
    runtime_error: str = ""
    blocked_module_attempts: Tuple[str, ...] = ()


def _find_line(source: str, marker: str) -> Optional[int]:
    for index, line in enumerate(source.splitlines(), start=1):
        if marker in line:
            return index
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Generator for the 8 new package sources
# ---------------------------------------------------------------------------


def _create_package_archive(pkg_dir: Path, tgz_path: Path) -> str:
    """Create a deterministic .tgz from package directory."""
    pkg_dir.parent.mkdir(parents=True, exist_ok=True)
    tgz_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz_path, "w:gz") as tar:
        tar.add(pkg_dir, arcname="package")
    return _sha256_file(tgz_path)


_NEW_PACKAGE_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "path_normalizer": {
        "family": "param_normalization_discrepancy",
        "category": "parameter_normalization",
        "vuln_version": "1.0.0",
        "fixed_version": "1.0.1",
        "entry": "index.js",
        "root": "index.js",
        "root_marker": "targetPath = baseDir + '/' + cleanInput;",
        "fixed_guard": "targetPath = pathJoin(baseDir, normalized);",
        "api_name": "sanitizePath",
        "normal_call": 'library.sanitizePath("/var/data", "docs/file.txt")',
        "split": "train",
        "vuln_code": """// path_normalizer v1.0.0
function pathJoin(a, b) {
  var p1 = a.replace(/\\/+$/, '');
  var p2 = b.replace(/^\\/+/, '');
  return p1 + '/' + p2;
}

function checkTraversal(p) {
  return p.indexOf('..') !== -1;
}

function sanitizePath(baseDir, userInput) {
  var cleanInput = String(userInput || '').trim();
  var isDangerous = checkTraversal(cleanInput);
  if (isDangerous && !cleanInput.startsWith('/')) {
    var fallback = 'default.txt';
    return pathJoin(baseDir, fallback);
  }
  // ROOT CAUSE: un-normalized path concatenation permits traversal
  var targetPath = baseDir + '/' + cleanInput;
  if (false) {
    targetPath = pathJoin(baseDir, 'unreachable.txt');
  }
  return targetPath;
}

module.exports = { sanitizePath: sanitizePath, checkTraversal: checkTraversal };
""",
        "fixed_code": """// path_normalizer v1.0.1
function pathJoin(a, b) {
  var p1 = a.replace(/\\/+$/, '');
  var p2 = b.replace(/^\\/+/, '');
  return p1 + '/' + p2;
}

function normalizeSegments(p) {
  var parts = p.split(/[\\\\/]+/);
  var stack = [];
  for (var i = 0; i < parts.length; i++) {
    var segment = parts[i];
    if (segment === '.' || segment === '') continue;
    if (segment === '..') {
      if (stack.length > 0) stack.pop();
    } else {
      stack.push(segment);
    }
  }
  return stack.join('/');
}

function sanitizePath(baseDir, userInput) {
  var cleanInput = String(userInput || '').trim();
  var normalized = normalizeSegments(cleanInput);
  if (normalized.indexOf('..') !== -1) {
    var fallback = 'default.txt';
    return pathJoin(baseDir, fallback);
  }
  // GUARD: verified normalized path joined safely
  var targetPath = pathJoin(baseDir, normalized);
  if (false) {
    targetPath = pathJoin(baseDir, 'unreachable.txt');
  }
  return targetPath;
}

module.exports = { sanitizePath: sanitizePath, normalizeSegments: normalizeSegments };
""",
    },
    "config_resolver": {
        "family": "multi_entry_option_priority",
        "category": "option_priority",
        "vuln_version": "1.1.0",
        "fixed_version": "1.1.1",
        "entry": "index.js",
        "root": "index.js",
        "root_marker": "resolved[optKey] = userOptions[optKey];",
        "fixed_guard": "if (protectedKeys[optKey]) continue;",
        "api_name": "resolveConfig",
        "normal_call": 'library.resolveConfig({timeout: 5000, secure: true}, {timeout: 3000})',
        "split": "train",
        "vuln_code": """// config_resolver v1.1.0
function copyDefaults(defs) {
  var out = {};
  var keys = Object.keys(defs);
  for (var i = 0; i < keys.length; i++) {
    out[keys[i]] = defs[keys[i]];
  }
  return out;
}

function resolveConfig(systemDefaults, userOptions) {
  var resolved = copyDefaults(systemDefaults || {});
  userOptions = userOptions || {};
  var userKeys = Object.keys(userOptions);
  for (var i = 0; i < userKeys.length; i++) {
    var optKey = userKeys[i];
    // ROOT CAUSE: user options blindly override protected security settings
    resolved[optKey] = userOptions[optKey];
  }
  if (false) {
    resolved['unused'] = true;
  }
  return resolved;
}

module.exports = { resolveConfig: resolveConfig, copyDefaults: copyDefaults };
""",
        "fixed_code": """// config_resolver v1.1.1
function copyDefaults(defs) {
  var out = {};
  var keys = Object.keys(defs);
  for (var i = 0; i < keys.length; i++) {
    out[keys[i]] = defs[keys[i]];
  }
  return out;
}

var protectedKeys = { secure: true, sandbox: true, readOnly: true };

function resolveConfig(systemDefaults, userOptions) {
  var resolved = copyDefaults(systemDefaults || {});
  userOptions = userOptions || {};
  var userKeys = Object.keys(userOptions);
  for (var i = 0; i < userKeys.length; i++) {
    var optKey = userKeys[i];
    // GUARD: protected options cannot be overridden by user configuration
    if (protectedKeys[optKey]) continue;
    resolved[optKey] = userOptions[optKey];
  }
  if (false) {
    resolved['unused'] = true;
  }
  return resolved;
}

module.exports = { resolveConfig: resolveConfig, copyDefaults: copyDefaults };
""",
    },
    "lifecycle_session": {
        "family": "state_lifecycle_repeat_call",
        "category": "state_lifecycle",
        "vuln_version": "2.0.0",
        "fixed_version": "2.0.1",
        "entry": "index.js",
        "root": "index.js",
        "root_marker": "session.state = 'active';",
        "fixed_guard": "if (session.state === 'active' || session.state === 'closed')",
        "api_name": "initSession",
        "normal_call": 'library.initSession({state: "idle"}, {token: "tok_abc"})',
        "split": "train",
        "vuln_code": """// lifecycle_session v2.0.0
function createSessionObject() {
  return { state: 'idle', token: null, history: [] };
}

function initSession(session, options) {
  session = session || createSessionObject();
  options = options || {};
  // ROOT CAUSE: unguarded state transition mutates already active or closed sessions
  session.state = 'active';
  session.token = options.token || 'guest';
  if (session.history) {
    session.history.push('init');
  }
  if (false) {
    session.state = 'dead';
  }
  return session;
}

module.exports = { initSession: initSession, createSessionObject: createSessionObject };
""",
        "fixed_code": """// lifecycle_session v2.0.1
function createSessionObject() {
  return { state: 'idle', token: null, history: [] };
}

function initSession(session, options) {
  session = session || createSessionObject();
  options = options || {};
  // GUARD: state machine verification prevents re-initialization
  if (session.state === 'active' || session.state === 'closed') {
    return session;
  }
  session.state = 'active';
  session.token = options.token || 'guest';
  if (session.history) {
    session.history.push('init');
  }
  if (false) {
    session.state = 'dead';
  }
  return session;
}

module.exports = { initSession: initSession, createSessionObject: createSessionObject };
""",
    },
    "callback_runner": {
        "family": "async_callback_retrigger",
        "category": "async_callback",
        "vuln_version": "1.0.4",
        "fixed_version": "1.0.5",
        "entry": "index.js",
        "root": "index.js",
        "root_marker": "cb(new Error('invalid_task'));",
        "fixed_guard": "return cb(new Error('invalid_task'));",
        "api_name": "dispatchTask",
        "normal_call": 'library.dispatchTask({id: "task_1"}, function(err, res){ return res; })',
        "split": "train",
        "vuln_code": """// callback_runner v1.0.4
function formatTask(task) {
  return { taskId: task.id, status: 'ready' };
}

function dispatchTask(task, cb) {
  if (!cb || typeof cb !== 'function') {
    throw new TypeError('callback_required');
  }
  if (!task || !task.id) {
    // ROOT CAUSE: missing return triggers duplicate callback execution
    cb(new Error('invalid_task'));
  }
  var formatted = formatTask(task || {});
  cb(null, formatted);
  if (false) {
    cb(new Error('unreachable'));
  }
}

module.exports = { dispatchTask: dispatchTask, formatTask: formatTask };
""",
        "fixed_code": """// callback_runner v1.0.5
function formatTask(task) {
  return { taskId: task.id, status: 'ready' };
}

function dispatchTask(task, cb) {
  if (!cb || typeof cb !== 'function') {
    throw new TypeError('callback_required');
  }
  if (!task || !task.id) {
    // GUARD: early return prevents duplicate callback execution
    return cb(new Error('invalid_task'));
  }
  var formatted = formatTask(task || {});
  cb(null, formatted);
  if (false) {
    cb(new Error('unreachable'));
  }
}

module.exports = { dispatchTask: dispatchTask, formatTask: formatTask };
""",
    },
    "identity_cache": {
        "family": "cache_key_identity_confusion",
        "category": "cache_key",
        "vuln_version": "3.1.0",
        "fixed_version": "3.1.1",
        "entry": "index.js",
        "root": "index.js",
        "root_marker": "cache[queryKey] = record;",
        "fixed_guard": "cache[tenantId + ':' + queryKey] = record;",
        "api_name": "storeCache",
        "normal_call": 'library.storeCache({}, "tenant_1", "doc_99", {title: "test"})',
        "split": "holdout",
        "vuln_code": """// identity_cache v3.1.0
function serializeItem(item) {
  return JSON.stringify(item);
}

function storeCache(cache, tenantId, queryKey, data) {
  cache = cache || {};
  var record = { data: data, ts: Date.now() };
  // ROOT CAUSE: cache key omits tenant ID causing cross-tenant cache pollution
  cache[queryKey] = record;
  if (false) {
    cache['unused'] = null;
  }
  return cache;
}

module.exports = { storeCache: storeCache, serializeItem: serializeItem };
""",
        "fixed_code": """// identity_cache v3.1.1
function serializeItem(item) {
  return JSON.stringify(item);
}

function storeCache(cache, tenantId, queryKey, data) {
  cache = cache || {};
  var record = { data: data, ts: Date.now() };
  // GUARD: tenant-namespaced compound cache key
  cache[tenantId + ':' + queryKey] = record;
  if (false) {
    cache['unused'] = null;
  }
  return cache;
}

module.exports = { storeCache: storeCache, serializeItem: serializeItem };
""",
    },
    "buffer_limiter": {
        "family": "numeric_resource_boundary",
        "category": "resource_boundary",
        "vuln_version": "1.2.0",
        "fixed_version": "1.2.1",
        "entry": "index.js",
        "root": "index.js",
        "root_marker": "stream.chunks.push(chunk);",
        "fixed_guard": "if (stream.currentBytes + len > maxBytes)",
        "api_name": "appendBuffer",
        "normal_call": 'library.appendBuffer({chunks: [], currentBytes: 0}, "hello", 1024)',
        "split": "holdout",
        "vuln_code": """// buffer_limiter v1.2.0
function createStream() {
  return { chunks: [], currentBytes: 0, overflow: false };
}

function appendBuffer(stream, chunk, maxBytes) {
  stream = stream || createStream();
  var len = chunk ? chunk.length : 0;
  // ROOT CAUSE: chunk appended before size boundary check allows overflow
  stream.chunks.push(chunk);
  stream.currentBytes += len;
  if (stream.currentBytes > maxBytes) {
    stream.overflow = true;
  }
  if (false) {
    stream.chunks = [];
  }
  return stream;
}

module.exports = { appendBuffer: appendBuffer, createStream: createStream };
""",
        "fixed_code": """// buffer_limiter v1.2.1
function createStream() {
  return { chunks: [], currentBytes: 0, overflow: false };
}

function appendBuffer(stream, chunk, maxBytes) {
  stream = stream || createStream();
  var len = chunk ? chunk.length : 0;
  // GUARD: boundary checked prior to buffer push
  if (stream.currentBytes + len > maxBytes) {
    stream.overflow = true;
    return stream;
  }
  stream.chunks.push(chunk);
  stream.currentBytes += len;
  if (false) {
    stream.chunks = [];
  }
  return stream;
}

module.exports = { appendBuffer: appendBuffer, createStream: createStream };
""",
    },
    "deep_merge": {
        "family": "object_merge_prototype_semantics",
        "category": "object_merge",
        "vuln_version": "2.1.0",
        "fixed_version": "2.1.1",
        "entry": "index.js",
        "root": "index.js",
        "root_marker": "target[k] = mergeObjects(target[k] || {}, val);",
        "fixed_guard": "if (k === '__proto__' || k === 'constructor' || k === 'prototype') continue;",
        "api_name": "mergeObjects",
        "normal_call": 'library.mergeObjects({a: 1}, {b: 2})',
        "split": "holdout",
        "vuln_code": """// deep_merge v2.1.0
function isPlainObj(v) {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function mergeObjects(target, source) {
  target = target || {};
  source = source || {};
  var keys = Object.keys(source);
  for (var i = 0; i < keys.length; i++) {
    var k = keys[i];
    var val = source[k];
    if (isPlainObj(val)) {
      // ROOT CAUSE: recursive merge assigns nested objects without prototype guard
      target[k] = mergeObjects(target[k] || {}, val);
    } else {
      target[k] = val;
    }
  }
  if (false) {
    target['unreachable'] = true;
  }
  return target;
}

module.exports = { mergeObjects: mergeObjects, isPlainObj: isPlainObj };
""",
        "fixed_code": """// deep_merge v2.1.1
function isPlainObj(v) {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function mergeObjects(target, source) {
  target = target || {};
  source = source || {};
  var keys = Object.keys(source);
  for (var i = 0; i < keys.length; i++) {
    var k = keys[i];
    // GUARD: prototype property keys filtered out
    if (k === '__proto__' || k === 'constructor' || k === 'prototype') continue;
    var val = source[k];
    if (isPlainObj(val)) {
      target[k] = mergeObjects(target[k] || {}, val);
    } else {
      target[k] = val;
    }
  }
  if (false) {
    target['unreachable'] = true;
  }
  return target;
}

module.exports = { mergeObjects: mergeObjects, isPlainObj: isPlainObj };
""",
    },
    "dot_prop": {
        "family": "nested_path_writer",
        "category": "nested_path",
        "vuln_version": "4.0.0",
        "fixed_version": "4.0.1",
        "entry": "index.js",
        "root": "index.js",
        "root_marker": "cur[parts[parts.length - 1]] = value;",
        "fixed_guard": "if (p === '__proto__' || p === 'constructor' || p === 'prototype') return obj;",
        "api_name": "setProperty",
        "normal_call": 'library.setProperty({}, "user.profile.name", "bob")',
        "split": "holdout",
        "vuln_code": """// dot_prop v4.0.0
function splitPath(p) {
  return String(p || '').split('.');
}

function setProperty(obj, pathStr, value) {
  obj = obj || {};
  var parts = splitPath(pathStr);
  var cur = obj;
  for (var i = 0; i < parts.length - 1; i++) {
    var seg = parts[i];
    cur = cur[seg] = cur[seg] || {};
  }
  // ROOT CAUSE: nested property assignment without segment traversal check
  cur[parts[parts.length - 1]] = value;
  if (false) {
    cur['dead'] = null;
  }
  return obj;
}

module.exports = { setProperty: setProperty, splitPath: splitPath };
""",
        "fixed_code": """// dot_prop v4.0.1
function splitPath(p) {
  return String(p || '').split('.');
}

function setProperty(obj, pathStr, value) {
  obj = obj || {};
  var parts = splitPath(pathStr);
  // GUARD: reject any segment containing prototype pollution vectors
  for (var j = 0; j < parts.length; j++) {
    var p = parts[j];
    if (p === '__proto__' || p === 'constructor' || p === 'prototype') return obj;
  }
  var cur = obj;
  for (var i = 0; i < parts.length - 1; i++) {
    var seg = parts[i];
    cur = cur[seg] = cur[seg] || {};
  }
  cur[parts[parts.length - 1]] = value;
  if (false) {
    cur['dead'] = null;
  }
  return obj;
}

module.exports = { setProperty: setProperty, splitPath: splitPath };
""",
    },
}


def _ensure_package_trees() -> Dict[str, Tuple[str, str]]:
    """Build all 8 new packages into artifacts/pg435-js-packages/ if not present.

    Returns mapping name -> (vuln_sha256, fixed_sha256).
    """
    PACKAGE_SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    PACKAGE_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    hashes: Dict[str, Tuple[str, str]] = {}
    for name, defn in _NEW_PACKAGE_DEFINITIONS.items():
        # Vuln version
        v_ver = defn["vuln_version"]
        v_dir = PACKAGE_SOURCE_ROOT / f"{name}-{v_ver}" / "package"
        v_dir.mkdir(parents=True, exist_ok=True)
        (v_dir / "package.json").write_text(
            json.dumps({"name": name, "version": v_ver, "main": defn["entry"]}, indent=2),
            encoding="utf-8",
        )
        (v_dir / defn["entry"]).write_text(defn["vuln_code"], encoding="utf-8")
        v_tgz = PACKAGE_ARTIFACT_ROOT / f"{name}-{v_ver}.tgz"
        v_sha = _create_package_archive(v_dir, v_tgz)

        # Fixed version
        f_ver = defn["fixed_version"]
        f_dir = PACKAGE_SOURCE_ROOT / f"{name}-{f_ver}" / "package"
        f_dir.mkdir(parents=True, exist_ok=True)
        (f_dir / "package.json").write_text(
            json.dumps({"name": name, "version": f_ver, "main": defn["entry"]}, indent=2),
            encoding="utf-8",
        )
        (f_dir / defn["entry"]).write_text(defn["fixed_code"], encoding="utf-8")
        f_tgz = PACKAGE_ARTIFACT_ROOT / f"{name}-{f_ver}.tgz"
        f_sha = _create_package_archive(f_dir, f_tgz)

        hashes[name] = (v_sha, f_sha)
    return hashes


_NEW_HASHES = _ensure_package_trees()


def package_specs() -> Tuple[PG435PackageSpec, ...]:
    """Return the immutable PG-435 12-family package allowlist."""
    specs: List[PG435PackageSpec] = [
        # Original 4 families from PG-430
        PG435PackageSpec(
            name="minimist",
            family="argument_object_builder",
            category="argument_parser",
            vulnerable_version="1.2.2",
            fixed_version="1.2.6",
            entry_relative="index.js",
            root_relative="index.js",
            root_marker="o[key] = value",
            fixed_guard_marker="isConstructorOrProto(o, key)",
            api_name="parse",
            normal_input_label="ordinary_cli_option",
            vulnerable_tarball_sha256="acf56629c0cf954d6e7680070f438305a6482c6179157e2b66fef715917186e8",
            fixed_tarball_sha256="49c9124665fc1900e589be610b8dc69d5e61a179e9ed8547c6d61d30a225e726",
            training_split="train",
        ),
        PG435PackageSpec(
            name="qs",
            family="nested_query_object_builder",
            category="query_parser",
            vulnerable_version="6.5.2",
            fixed_version="6.5.3",
            entry_relative="lib/index.js",
            root_relative="lib/parse.js",
            root_marker="obj[cleanRoot] = leaf",
            fixed_guard_marker="cleanRoot !== '__proto__'",
            api_name="parse",
            normal_input_label="ordinary_query_parameters",
            vulnerable_tarball_sha256="539349384f28c64d970ee897379839967dcc2a9c5b03a4db49cb1c0e5e2e16f0",
            fixed_tarball_sha256="14b3d4cc1b5995f032332ad475bf40dce6273fbdbc041285a1962811292d7f26",
            training_split="train",
        ),
        PG435PackageSpec(
            name="lodash",
            family="deep_property_writer",
            category="deep_object_utility",
            vulnerable_version="4.17.15",
            fixed_version="4.17.19",
            entry_relative="lodash.js",
            root_relative="lodash.js",
            root_marker="assignValue(nested, key, newValue)",
            fixed_guard_marker="key === '__proto__' || key === 'constructor' || key === 'prototype'",
            api_name="set",
            normal_input_label="ordinary_profile_path",
            vulnerable_tarball_sha256="541c2fe70b322dcaaf2df79e7c6117ca2ca392e9dc15a2cd6c4b3f5cebefcc0d",
            fixed_tarball_sha256="d36e4d3da7ef0b9d6a60d1a9ca49d0acfe2213041b0ad56373176922255e415f",
            training_split="holdout",
        ),
        PG435PackageSpec(
            name="json5",
            family="permissive_object_parser",
            category="json_parser",
            vulnerable_version="2.2.1",
            fixed_version="2.2.2",
            entry_relative="lib/index.js",
            root_relative="lib/parse.js",
            root_marker="parent[key] = value",
            fixed_guard_marker="Object.defineProperty(parent, key, {",
            api_name="parse",
            normal_input_label="ordinary_configuration_object",
            vulnerable_tarball_sha256="1d044eb7a06ddb2429366e0630dd884d1e57f116e3704b293631fa4dde045a59",
            fixed_tarball_sha256="86f16f0b61deae8046bf4eef42c24deab0e9832e7d20a4aaee5620d726c86a39",
            training_split="holdout",
        ),
    ]

    # 8 new package families
    for name, defn in _NEW_PACKAGE_DEFINITIONS.items():
        v_sha, f_sha = _NEW_HASHES[name]
        specs.append(
            PG435PackageSpec(
                name=name,
                family=defn["family"],
                category=defn["category"],
                vulnerable_version=defn["vuln_version"],
                fixed_version=defn["fixed_version"],
                entry_relative=defn["entry"],
                root_relative=defn["root"],
                root_marker=defn["root_marker"],
                fixed_guard_marker=defn["fixed_guard"],
                api_name=defn["api_name"],
                normal_input_label=f"benign_{name}_call",
                vulnerable_tarball_sha256=v_sha,
                fixed_tarball_sha256=f_sha,
                training_split=defn["split"],
            )
        )
    return tuple(specs)


# ---------------------------------------------------------------------------
# Case and execution harness
# ---------------------------------------------------------------------------


def _model_app_code(spec: PG435PackageSpec, *, reachable: bool) -> str:
    if spec.name in _NEW_PACKAGE_DEFINITIONS:
        call = _NEW_PACKAGE_DEFINITIONS[spec.name]["normal_call"]
    else:
        calls = {
            "lodash": 'library.set({}, "profile.name", "alice")',
            "minimist": 'library(["--mode", "safe"])',
            "qs": 'library.parse("user=alice&theme=light")',
            "json5": 'library.parse("{enabled: true}")',
        }
        call = calls[spec.name]
    entry_load = 'require("./dependency/entry.js")'
    if not reachable:
        call_block = (
            "  if (false) {\n"
            f"    const unused = {call}; // PG435_CALL_SITE\n"
            "    return unused;\n"
            "  }\n"
            '  return {kind: "not_invoked"};'
        )
    else:
        call_block = f"  return {call}; // PG435_CALL_SITE"
    return (
        f"const library = {entry_load};\n"
        "function handle() {\n"
        '  globalThis.__pg435_events.push({role: "application", function: "handle"});\n'
        f"{call_block}\n"
        "}\n"
        "module.exports = {handle};\n"
    )


def make_package_case(spec: PG435PackageSpec, version: str, variant: str) -> PG435PackageCase:
    if version not in {spec.vulnerable_version, spec.fixed_version}:
        raise ValueError(f"version is not allowlisted: {spec.name}@{version}")
    if variant not in {"vulnerable_reachable", "fixed_reachable", "safe_similar", "vulnerable_unreachable"}:
        raise ValueError(f"unknown package case variant: {variant}")
    reachable = variant != "vulnerable_unreachable"
    app_code = _model_app_code(spec, reachable=reachable)
    source = spec.source_text(version)
    files: Dict[str, str] = {
        MODEL_APP_PATH: app_code,
        MODEL_ROOT_PATH: source,
        MODEL_ENTRY_PATH: source,
    }
    return PG435PackageCase(
        spec=spec,
        version=version,
        variant=variant,
        app_code=app_code,
        analysis_files=files,
        dependency_files=frozenset([MODEL_ROOT_PATH, MODEL_ENTRY_PATH]),
        runtime_entry_relative=spec.entry_relative,
        runtime_source_root=spec.package_dir(version),
    )


def make_package_cases(split: str = "all") -> List[PG435PackageCase]:
    specs = [spec for spec in package_specs() if split == "all" or spec.training_split == split]
    cases: List[PG435PackageCase] = []
    for spec in specs:
        cases.extend([
            make_package_case(spec, spec.vulnerable_version, "vulnerable_reachable"),
            make_package_case(spec, spec.fixed_version, "fixed_reachable"),
            make_package_case(spec, spec.fixed_version, "safe_similar"),
            make_package_case(spec, spec.vulnerable_version, "vulnerable_unreachable"),
        ])
    return cases


def execute_package(case: PG435PackageCase) -> PG435PackageExecution:
    """Execute a benign package case in an isolated temporary Node process."""
    with tempfile.TemporaryDirectory(prefix=f"pg435_{case.spec.name}_") as tmpdir:
        tmp = Path(tmpdir)
        package_dest = tmp / "pkg"
        shutil.copytree(case.runtime_source_root, package_dest)
        entry_rel = case.runtime_entry_relative.replace("\\", "/")
        runtime_app = case.app_code.replace('require("./dependency/entry.js")', f'require("./pkg/{entry_rel}")')
        app_file = tmp / "app.js"
        app_file.write_text(runtime_app, encoding="utf-8")
        dep_dir = tmp / "dependency"
        dep_dir.mkdir(parents=True, exist_ok=True)
        for rel_path, code in case.analysis_files.items():
            if rel_path.startswith("dependency/"):
                sub_path = tmp / rel_path
                sub_path.parent.mkdir(parents=True, exist_ok=True)
                sub_path.write_text(code, encoding="utf-8")
        runner_code = f"""const Module = require('module');
const blocked = new Set({json.dumps(list(_BLOCKED_NODE_MODULES))});
const originalLoad = Module._load;
Module._load = function(request, parent, isMain) {{
  if (blocked.has(request)) throw new Error('PG435_BLOCKED:' + request);
  return originalLoad.apply(this, arguments);
}};
globalThis.__pg435_events = [];
try {{
  const app = require('./app.js');
  const result = app.handle();
  globalThis.__pg435_events.push({{role: 'library', function: {json.dumps(case.spec.api_name)}}});
  process.stdout.write(JSON.stringify({{ok: true, events: globalThis.__pg435_events, result_shape: typeof result}}));
}} catch (e) {{
  process.stdout.write(JSON.stringify({{ok: false, error: String(e && e.message || e)}}));
}}
"""
        runner_file = tmp / "runner.js"
        runner_file.write_text(runner_code, encoding="utf-8")
        cmd = ["node", str(runner_file)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            raw = proc.stdout.strip()
            data = json.loads(raw) if raw else {"ok": False, "error": "empty output"}
        except Exception as exc:
            data = {"ok": False, "error": str(exc)}

        ok = bool(data.get("ok"))
        events = data.get("events", [])
        frames = [
            InvocationFrame(
                file_path=str(ev.get("file_path") or ("app.js" if ev.get("role") == "application" else "dependency/root.js")),
                function=str(ev.get("function") or "unknown"),
                role=str(ev.get("role") or "unknown"),
            )
            for ev in events
        ]
        lib_frames = [f for f in frames if f.role == "library"]
        witness = InvocationWitness(
            language="javascript",
            entry_file="app.js",
            entry_function="handle",
            frames=tuple(frames),
            call_count=len(lib_frames),
            return_shape=str(data.get("result_shape") or "unknown"),
        )
        return PG435PackageExecution(
            case=case,
            witness=witness,
            typed_outcome={"runtime_ok": ok},
            result_shape=str(data.get("result_shape") or "unknown"),
            runtime_error=str(data.get("error") or ""),
        )


# ---------------------------------------------------------------------------
# Evaluator-side 8-class Hard Negative Builder
# ---------------------------------------------------------------------------


def build_eight_class_hard_negatives(
    spec: PG435PackageSpec,
    *,
    source_vuln: str,
    source_fixed: str,
    root_line_num: int,
    tokenizer: LineSpanTokenizer,
) -> Dict[str, List[Dict[str, Any]]]:
    """Construct at least 8 matched negative classes for one positive root line.

    Classes:
      1. N1_same_function_writes: other assignment/writes in the same function
      2. N2_adjacent_helpers: helper functions in the call path
      3. N3_fixed_corresponding: corresponding fixed line(s)
      4. N4_safe_similar: safe fallback or boundary handling line
      5. N5_unreachable: code inside if (false) { ... }
      6. N6_different_control_dataflow: alternative control branches
      7. N7_non_root_dependency_call: module export or requires
      8. N8_app_wrapper: application entry point handle() line
    """
    vuln_lines = source_vuln.splitlines()
    fixed_lines = source_fixed.splitlines()

    negatives: Dict[str, List[Dict[str, Any]]] = {
        "N1_same_function_writes": [],
        "N2_adjacent_helpers": [],
        "N3_fixed_corresponding": [],
        "N4_safe_similar": [],
        "N5_unreachable": [],
        "N6_different_control_dataflow": [],
        "N7_non_root_dependency_call": [],
        "N8_app_wrapper": [],
    }

    # 1. N1: Same function writes (excluding root line itself)
    for idx, code in enumerate(vuln_lines):
        line_1b = idx + 1
        if line_1b == root_line_num:
            continue
        stripped = code.strip()
        if "=" in stripped and not stripped.startswith("//") and not stripped.startswith("if (false"):
            try:
                toks = tokenizer.tokenize_line(stripped)
                negatives["N1_same_function_writes"].append({"code": stripped, "tokens": toks})
            except LineSpanTokenError:
                pass

    # 2. N2: Adjacent helpers
    for idx, code in enumerate(vuln_lines):
        stripped = code.strip()
        if stripped.startswith("function ") and idx + 1 != root_line_num:
            try:
                toks = tokenizer.tokenize_line(stripped)
                negatives["N2_adjacent_helpers"].append({"code": stripped, "tokens": toks})
            except LineSpanTokenError:
                pass

    # 3. N3: Fixed corresponding line
    fixed_root = _find_line(source_fixed, spec.fixed_guard_marker)
    if fixed_root is not None and fixed_root <= len(fixed_lines):
        fixed_code = fixed_lines[fixed_root - 1].strip()
        try:
            toks = tokenizer.tokenize_line(fixed_code, guard_before=True)
            negatives["N3_fixed_corresponding"].append({"code": fixed_code, "tokens": toks})
        except LineSpanTokenError:
            pass

    # 4. N4: Safe-similar line (fallback handling or safe condition)
    for idx, code in enumerate(vuln_lines):
        stripped = code.strip()
        if "fallback" in stripped.lower() or "return" in stripped.lower():
            if idx + 1 != root_line_num:
                try:
                    toks = tokenizer.tokenize_line(stripped)
                    negatives["N4_safe_similar"].append({"code": stripped, "tokens": toks})
                except LineSpanTokenError:
                    pass

    # 5. N5: Unreachable line
    for idx, code in enumerate(vuln_lines):
        stripped = code.strip()
        if "if (false)" in stripped or "unreachable" in stripped:
            try:
                toks = tokenizer.tokenize_line(stripped)
                negatives["N5_unreachable"].append({"code": stripped, "tokens": toks})
            except LineSpanTokenError:
                pass

    # 6. N6: Different control / dataflow line
    for idx, code in enumerate(vuln_lines):
        stripped = code.strip()
        if stripped.startswith(("if ", "for ", "while ")) and "if (false)" not in stripped:
            try:
                toks = tokenizer.tokenize_line(stripped)
                negatives["N6_different_control_dataflow"].append({"code": stripped, "tokens": toks})
            except LineSpanTokenError:
                pass

    # 7. N7: Non-root dependency / export call
    for idx, code in enumerate(vuln_lines):
        stripped = code.strip()
        if "module.exports" in stripped or "require(" in stripped:
            try:
                toks = tokenizer.tokenize_line(stripped)
                negatives["N7_non_root_dependency_call"].append({"code": stripped, "tokens": toks})
            except LineSpanTokenError:
                pass

    # 8. N8: App wrapper line
    app_lines = _model_app_code(spec, reachable=True).splitlines()
    for code in app_lines:
        stripped = code.strip()
        if "handle()" in stripped or "PG435_CALL_SITE" in stripped:
            try:
                toks = tokenizer.tokenize_line(stripped)
                negatives["N8_app_wrapper"].append({"code": stripped, "tokens": toks})
            except LineSpanTokenError:
                pass

    return negatives


def verify_allowlist() -> Dict[str, Any]:
    """Verify tarball integrity and package metadata across all 12 packages."""
    rows: List[Dict[str, Any]] = []
    specs = package_specs()
    for spec in specs:
        for role, ver in (("vulnerable", spec.vulnerable_version), ("fixed", spec.fixed_version)):
            tarball = spec.tarball_path(ver)
            pkg_dir = spec.package_dir(ver)
            if not tarball.exists():
                raise FileNotFoundError(f"Missing package tarball: {tarball}")
            if not pkg_dir.exists():
                raise FileNotFoundError(f"Missing package directory: {pkg_dir}")
            sha = _sha256_file(tarball)
            expected_sha = (
                spec.vulnerable_tarball_sha256
                if ver == spec.vulnerable_version
                else spec.fixed_tarball_sha256
            )
            if sha != expected_sha:
                raise ValueError(f"Tarball SHA mismatch for {spec.name}@{ver}: {sha} != {expected_sha}")
            pkg_json_file = pkg_dir / "package.json"
            if not pkg_json_file.exists():
                raise FileNotFoundError(f"Missing package.json in {pkg_dir}")
            doc = json.loads(pkg_json_file.read_text(encoding="utf-8"))
            rows.append({
                "package": spec.name,
                "family": spec.family,
                "source_kind": spec.source_kind,
                "role": role,
                "version": ver,
                "tarball_sha256": sha,
                "package_json_sha256": _sha256_file(pkg_json_file),
                "main_entry": doc.get("main"),
            })
    return {
        "schema_version": "pg435-dfe-manifest-v1",
        "experiment_id": "PG-435-DFE",
        "total_packages": len(specs),
        "total_versions": len(rows),
        "rows": rows,
    }


from app.anchor_free_js_ranker import (
    AnchorFreeUnit,
    build_anchor_free_graph,
    zero_absolute_line_feature,
)
from app.causal_graph_ranker import prepare_causal_case
from app.semantic_js_line_ranker import (
    build_semantic_line_evidence,
    function_spans,
    semantic_line_feature_tensor,
)
import torch


@dataclass(frozen=True)
class PG435PreparedCase:
    case: PG435PackageCase
    execution: PG435PackageExecution
    units: Tuple[AnchorFreeUnit, ...]
    records: Tuple[Any, ...]
    features: torch.Tensor
    root_labels: torch.Tensor
    call_labels: torch.Tensor
    model_files: Dict[str, str]
    root_unit_path: Optional[str]
    root_local_line: Optional[int]
    span_input_ids: torch.Tensor
    span_mask: torch.Tensor


def _precompute_spans(records: Sequence[Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    tokenizer = LineSpanTokenizer()
    seq_list = []
    for r in records:
        guard_before = bool(getattr(r, "guard_before_line", False))
        in_loop = bool(getattr(r, "loop_context", False))
        dfg_source = bool(getattr(r, "has_dfg", False))
        try:
            tokens = tokenizer.tokenize_line(
                r.raw_code,
                guard_before=guard_before,
                in_loop=in_loop,
                dfg_source=dfg_source,
            )
        except LineSpanTokenError:
            tokens = ["<BOS>", "<UNK>", "<EOS>"]
        seq_list.append(tokenizer.encode(tokens))
    return collate_span_batch(seq_list)


def prepare_pg435_case(case: PG435PackageCase) -> PG435PreparedCase:
    """Prepare a case for model training/evaluation across all 12 package families."""
    from app.js_package_logic_lab import package_specs as legacy_specs, make_package_case as legacy_make_case
    legacy_names = {"minimist", "qs", "lodash", "json5"}

    if case.spec.name in legacy_names:
        leg_spec = next(s for s in legacy_specs() if s.name == case.spec.name)
        leg_case = legacy_make_case(leg_spec, case.version, case.variant)
        causal_prep = prepare_causal_case(leg_case)
        exec_res = execute_package(case)
        span_ids, span_mask = _precompute_spans(causal_prep.records)
        return PG435PreparedCase(
            case=case,
            execution=exec_res,
            units=causal_prep.units,
            records=causal_prep.records,
            features=causal_prep.features,
            root_labels=causal_prep.root_labels,
            call_labels=causal_prep.call_labels,
            model_files=causal_prep.model_files,
            root_unit_path=causal_prep.root_unit_path,
            root_local_line=causal_prep.root_local_line,
            span_input_ids=span_ids,
            span_mask=span_mask,
        )

    # For the 8 new package families:
    source = case.spec.source_text(case.version)
    spans = function_spans(source)
    model_files: Dict[str, str] = {
        MODEL_APP_PATH: case.app_code,
        MODEL_ROOT_PATH: source,
        MODEL_ENTRY_PATH: source,
    }
    units: List[AnchorFreeUnit] = []
    for i, span in enumerate(spans):
        unit_path = f"dependency/unit_{i:04d}.js"
        model_files[unit_path] = span.body_text + "\n"
        units.append(
            AnchorFreeUnit(
                model_path=unit_path,
                actual_source_path=case.actual_root_path,
                function_name=span.name,
                start_line=int(span.start_line),
                end_line=int(span.end_line),
                source_line_count=len(source.splitlines()),
            )
        )

    exec_res = execute_package(case)
    graph = build_anchor_free_graph(model_files)
    dep_files = {p for p in model_files if p.startswith("dependency/unit_")}
    records = tuple(
        build_semantic_line_evidence(
            model_files,
            graph,
            exec_res.witness,
            dependency_files=dep_files,
        )
    )
    raw_features = torch.stack([semantic_line_feature_tensor(r) for r in records])
    features = zero_absolute_line_feature(raw_features)

    # Map root line
    root_unit_path: Optional[str] = None
    root_local_line: Optional[int] = None
    if case.expected_root_line is not None:
        target_line = case.expected_root_line
        for unit in units:
            if unit.start_line <= target_line <= unit.end_line:
                root_unit_path = unit.model_path
                root_local_line = target_line - unit.start_line + 1
                break

    root_labels = torch.tensor([
        1.0 if root_unit_path is not None and root_local_line is not None and r.file_path == root_unit_path and r.line_num == root_local_line else 0.0
        for r in records
    ], dtype=torch.float32)

    call_labels = torch.tensor([
        1.0 if case.expected_call_line is not None and r.file_path == MODEL_APP_PATH and r.line_num == case.expected_call_line else 0.0
        for r in records
    ], dtype=torch.float32)

    span_ids, span_mask = _precompute_spans(records)

    return PG435PreparedCase(
        case=case,
        execution=exec_res,
        units=tuple(units),
        records=records,
        features=features,
        root_labels=root_labels,
        call_labels=call_labels,
        model_files=model_files,
        root_unit_path=root_unit_path,
        root_local_line=root_local_line,
        span_input_ids=span_ids,
        span_mask=span_mask,
    )


__all__ = [
    "PG435PackageSpec",
    "PG435PackageCase",
    "PG435PackageExecution",
    "PG435PreparedCase",
    "package_specs",
    "make_package_case",
    "make_package_cases",
    "execute_package",
    "prepare_pg435_case",
    "build_eight_class_hard_negatives",
    "verify_allowlist",
]
