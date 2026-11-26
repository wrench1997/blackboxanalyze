"""PG-581-NM dataset builder: tokens + CPG fact vectors + weak labels.

Per G1b clean pair (vulnerable tree only for inputs):

* Candidates: PG-434-matched space (property-write or helper-call lines),
  tokenized with LineSpanTokenizer radius-4 shrink-on-overflow windows
  (identical to the D2 eval pipeline, so comparisons are apples-to-apples).
* Fact vector (8, label-free syntax/CPG only):
  [has_dfg, guard_before, in_loop, is_computed, is_dot, is_helper,
   param_tainted, const_index]
  - has_dfg: per-file JavaScriptCPG node with non-empty dfg_sources on the line
    (files >250KB skipped for this flag only, recorded).
  - guard_before / in_loop: same regex-local proxies as PG-434/544 eval.
  - param_tainted: an identifier inside the computed index (or helper-call
    path argument) textually matches a parameter name of the enclosing
    function (lexical-taint proxy, disclosed -- not full DFG).
  - const_index: the index carries no identifier (literal only).
* Labels: candidate within +-3 lines of the FILTERED diff truth (same file),
  minus the G1b extra banner/version-const lines.  Multiple positives kept
  (listwise training handles them).
* Function grouping preserved for same-function margin loss.

No advisory/CVE/version text enters tensors.  Cached per pair under
artifacts/pg581-nm/cache/<cve>__<pkg>.pt.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from app.line_span_encoder import LineSpanTokenError, LineSpanTokenizer
from app.semantic_js_line_ranker import function_spans
from experiments.pg544_blind_predict import (
    _BRACKET_WRITE_RE,
    _DOT_WRITE_RE,
    _HELPER_CALL_RE,
    _LOOP_RE,
    _PROTO_CHECK_RE,
    _audit_context_tokens,
    _is_helper_write_line,
    _is_property_write_line,
)

_TOKENIZER = LineSpanTokenizer()

MAX_FILES = 400
MAX_LINES_PER_FILE = 3000
MAX_LINE_CHARS = 1000
MAX_CANDIDATES = 2000
MAX_FILE_BYTES_FOR_DFG = 250_000

EXTRA_TRUTH_DROP_RES = [
    re.compile(r"version\s*=\s*['\"]v?\d", re.IGNORECASE),
    re.compile(r"^\s*\*\s*[\w\-.]+\s+\d+\.\d+"),
    re.compile(r"^\s*//\s*[\w\-.@]+\s+v?\d+\.\d+"),
]

_FUNC_DEF_RES = [
    # NOTE: anonymous `function (` must match: most real-world callbacks are
    # unnamed, and requiring a name silently zeroed param_tainted (found 2026-09-11).
    re.compile(r"(?:async\s+)?function\s*(?:[A-Za-z_$][\w$]*\s*)?\(([^)]*)\)"),
    re.compile(r"\(\s*([^)]*?)\s*\)\s*=>"),
    re.compile(r"([A-Za-z_$][\w$]*)\s*=>"),
]
_IDENT_RE = re.compile(r"[A-Za-z_$][\w$]*")
_JS_KEYWORDS = frozenset(
    "function return if else for while var let const new typeof instanceof in of "
    "this true false null undefined async await yield class extends super switch case "
    "break continue do try catch finally throw delete void".split()
)


def truth_line_kept(code: str) -> bool:
    return not any(rx.search(code) for rx in EXTRA_TRUTH_DROP_RES)


def _params_of_defline(defline: str) -> List[str]:
    for rx in _FUNC_DEF_RES:
        match = rx.search(defline or "")
        if not match:
            continue
        group = match.group(1) if match.lastindex else match.group(0)
        names = [n.strip().split("=")[0].strip().strip("{}[] ").split(":")[0].strip()
                 for n in group.split(",")]
        names = [n for n in names if n and _IDENT_RE.fullmatch(n) and n not in _JS_KEYWORDS]
        if names:
            return names
    return []


def _index_idents(code: str) -> Tuple[List[str], bool]:
    """Return (identifier list inside computed index / path arg, is_const)."""
    stripped = code.strip()
    bracket = re.search(r"\[\s*([^\]]*)\s*\]", stripped)
    if bracket:
        inner = bracket.group(1).strip()
        idents = [w for w in _IDENT_RE.findall(inner)
                  if w not in _JS_KEYWORDS and not w.startswith(("__",))]
        if re.fullmatch(r"""('[^']*'|"[^"]*"|\d[\w.]*)""", inner):
            return [], True
        return idents, False
    helper = re.search(
        r"\b(?:assign|set|write|put|update|merge|define)\s*\(\s*[^,]+,\s*([^,)]+)",
        stripped, re.IGNORECASE)
    if helper:
        arg = helper.group(1).strip()
        if re.fullmatch(r"""('[^']*'|"[^"]*")""", arg):
            return [], True
        return [w for w in _IDENT_RE.findall(arg) if w not in _JS_KEYWORDS], False
    return [], False


def _dfg_lines_for_file(path: Path) -> Optional[Dict[int, bool]]:
    """Map 1-based line -> has-dfg flag via the native JS CPG. None if skipped."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES_FOR_DFG:
            return None
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder

        graph = JavaScriptCPGBuilder(source, file_path=path.name).build()
    except Exception:
        return None
    flags: Dict[int, bool] = {}
    for node in graph.nodes.values():
        line = int(getattr(node, "line_num", -1) or -1)
        if line <= 0:
            continue
        if getattr(node, "dfg_sources", None):
            flags[line] = True
    return flags


def build_pair_features(
    package_dir: Path,
    filtered_truth: Dict[str, List[int]],
) -> Dict[str, Any]:
    files = sorted(
        p for p in package_dir.rglob("*.js")
        if "node_modules" not in p.parts and not p.name.endswith(".min.js")
    )[:MAX_FILES]
    candidates: List[Dict[str, Any]] = []
    skipped = {"long_lines": 0, "overflow": 0, "truncated_files": 0}
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines() or [""]
        if len(lines) > MAX_LINES_PER_FILE:
            lines = lines[:MAX_LINES_PER_FILE]
        rel = str(path.relative_to(package_dir)).replace("\\", "/")
        try:
            spans = function_spans(text)
        except Exception:
            spans = []
        dfg_flags = _dfg_lines_for_file(path)
        file_cands = 0
        truth_here = set(filtered_truth.get(rel, []))
        # G1b extra filter: drop banner/version-const truth lines (not pairs).
        kept_truth = {t for t in truth_here
                      if 1 <= t <= len(lines) and truth_line_kept(lines[t - 1])}
        for line_num, raw in enumerate(lines, start=1):
            if len(raw) > MAX_LINE_CHARS:
                skipped["long_lines"] += 1
                continue
            is_computed = bool(_BRACKET_WRITE_RE.search(raw.strip()))
            is_dot = bool(_DOT_WRITE_RE.search(raw.strip()))
            is_helper = _is_helper_write_line(raw)
            if not ((_is_property_write_line(raw)) or is_helper):
                continue
            encoded = None
            for radius in range(4, -1, -1):
                try:
                    tokens = _audit_context_tokens(lines, line_num, radius=radius)
                    encoded = _TOKENIZER.encode(tokens)
                    break
                except LineSpanTokenError:
                    continue
            if encoded is None:
                skipped["overflow"] += 1
                continue
            containing = [sp for sp in spans if sp.start_line <= line_num <= sp.end_line]
            span = min(containing,
                       key=lambda s: (s.end_line - s.start_line, s.depth)) if containing else None
            func_id = f"{rel}:{span.start_line}-{span.end_line}" if span else f"{rel}:toplevel"
            params: List[str] = []
            if span:
                try:
                    params = _params_of_defline(lines[span.start_line - 1])
                except IndexError:
                    params = []
            idents, is_const = _index_idents(raw)
            param_tainted = bool(params) and any(i in params for i in idents)
            guard_before = False
            in_loop = False
            if span:
                prior = lines[max(span.start_line - 1, 0):line_num - 1]
                guard_before = any(_PROTO_CHECK_RE.search(p) for p in prior)
                in_loop = any(_LOOP_RE.search(p) for p in prior)
            has_dfg = bool(dfg_flags.get(line_num)) if dfg_flags is not None else False
            label = any(abs(line_num - t) <= 3 for t in kept_truth)
            candidates.append({
                "file": rel, "line": line_num, "func_id": func_id,
                "tokens": encoded.tolist(),
                "facts": [float(has_dfg), float(guard_before), float(in_loop),
                          float(is_computed), float(is_dot), float(is_helper),
                          float(param_tainted), float(is_const)],
                "label": bool(label),
                "dfg_unknown": dfg_flags is None,
            })
            file_cands += 1
            if len(candidates) >= MAX_CANDIDATES:
                break
        if len(candidates) >= MAX_CANDIDATES:
            break
    positives = sum(1 for c in candidates if c["label"])
    return {"candidates": candidates, "skipped": skipped,
            "positive_count": positives, "pool_size": len(candidates)}


def refresh_param_tainted(
    package_dir: Path, files: List[str], lines_1based: List[int]
) -> List[bool]:
    """Recompute the param_tainted bit for existing candidates (no CPG/torch).

    Used to repair facts built before the anonymous-function fix without
    retokenizing or rebuilding CPGs.  Reads each touched file once.
    """
    by_file: Dict[str, List[Tuple[int, int]]] = {}
    for pos, (rel, ln) in enumerate(zip(files, lines_1based)):
        by_file.setdefault(rel, []).append((ln, pos))
    out: List[bool] = [False] * len(files)
    for rel, items in by_file.items():
        try:
            text = (package_dir / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        src_lines = text.splitlines() or [""]
        try:
            spans = function_spans(text)
        except Exception:
            spans = []
        for ln, pos in items:
            if not 1 <= ln <= len(src_lines):
                continue
            raw = src_lines[ln - 1]
            containing = [sp for sp in spans if sp.start_line <= ln <= sp.end_line]
            span = min(containing,
                       key=lambda s: (s.end_line - s.start_line, s.depth)) if containing else None
            params: List[str] = []
            if span and 1 <= span.start_line <= len(src_lines):
                params = _params_of_defline(src_lines[span.start_line - 1])
            idents, _const = _index_idents(raw)
            out[pos] = bool(params) and any(i in params for i in idents)
    return out


__all__ = ["build_pair_features", "refresh_param_tainted", "truth_line_kept"]
