"""PG-583-HRL L1/L2/L3 dataset builders (static-only features, weak diff labels).

L1 (file): 11 static features, NO change/version/advisory info:
  [log_size, lines_k, n_require_out, n_exports, n_candidates,
   tainted_ratio, guard_ratio, is_test, depth, is_entry_like, helper_ratio]
  label = file holds filtered-truth lines.
L2/L3 builders land with the L2 step (same file, extended).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.semantic_js_line_ranker import function_spans
from app.line_span_encoder import LineSpanTokenError, LineSpanTokenizer
from experiments.pg544_blind_predict import (
    _BRACKET_WRITE_RE,
    _DOT_WRITE_RE,
    _HELPER_CALL_RE,
    _LOOP_RE,
    _PROTO_CHECK_RE,
    _audit_context_tokens,
)
from app.nm_dataset import _index_idents, _params_of_defline

_REQUIRE_RE = re.compile(r"""require\s*\(\s*['"][^'"]+['"]\s*\)|import\s+(?:[^'"]+\s+from\s+)?['"][^'"]+['"]""")
_EXPORT_RE = re.compile(r"""module\.exports|exports\.\w|export\s+(?:default|const|function|class|\{|\*)""")
_TEST_RE = re.compile(r"(^|/)(test|tests|spec|__tests__|testing|mock|mocks|fixture|fixtures|bench|benchmark|example|examples|docs?)(/|$|\.)|\.d\.ts$|\.min\.js$", re.IGNORECASE)
_ENTRY_RE = re.compile(r"(^|/)(index|main|app|server|cli)(\.min)?\.(js|cjs|mjs)$|/lib/index\.js$|/dist/index\.js$", re.IGNORECASE)
_COMPLEX_RE = re.compile(r"\b(if|for|while|case|catch)\b|\?.*:|&&|\|\|")
_CALL_TMPL = "CALL_{}"

L1_DIM = 11
L2_DIM = 12
MAX_FUNCS_PER_DIST = 500
MAX_L3_LINES = 1500

_TOKENIZER = LineSpanTokenizer()


def l3_line_rows(package_dir: Path, keep_funcs: List[Tuple[str, int, int]], *, legacy_limits: bool = False) -> List[Dict[str, Any]]:
    """All executable lines inside the given (file, start, end) functions.

    keep_funcs: list of (rel_path, start_line, end_line).  Returns per-line
    token ids + 8 facts + func_id.  No labels (caller joins truth).
    """
    rows: List[Dict[str, Any]] = []
    by_file: Dict[str, List[Tuple[int, int]]] = {}
    for rel, start, end in keep_funcs:
        by_file.setdefault(rel, []).append((start, end))
    for rel, spans in by_file.items():
        path = package_dir / rel
        try:
            if path.stat().st_size > 500_000:
                if legacy_limits:
                    continue
                raise LineSpanTokenError(f"file_capacity_exceeded:{rel}")
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            if legacy_limits:
                continue
            raise
        lines = text.splitlines() or [""]
        try:
            fspans = function_spans(text)
        except Exception:
            fspans = []
        try:
            from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder

            graph = JavaScriptCPGBuilder(text, file_path=path.name).build()
            dfg = {int(n.line_num) for n in graph.nodes.values()
                   if getattr(n, "dfg_sources", None) and int(getattr(n, "line_num", -1) or -1) > 0}
        except Exception:
            if not legacy_limits:
                raise
            dfg = set()
        for start, end in spans:
            for line_num in range(max(start, 1), min(end, len(lines)) + 1):
                raw = lines[line_num - 1]
                s = raw.strip()
                if len(raw) > 1000 and not legacy_limits:
                    raise LineSpanTokenError(f"line_capacity_exceeded:{rel}:{line_num}")
                if not s or len(raw) > 1000 or s.startswith("//") or s.startswith("/*"):
                    continue
                encoded = None
                for radius in (range(4, -1, -1) if legacy_limits else [4]):
                    try:
                        tokens = _audit_context_tokens(lines, line_num, radius=radius)
                        encoded = _TOKENIZER.encode(tokens)
                        break
                    except LineSpanTokenError:
                        continue
                if encoded is None:
                    if legacy_limits:
                        continue
                    raise LineSpanTokenError(f"context_capacity_exceeded:{rel}:{line_num}")
                containing = [sp for sp in fspans if sp.start_line <= line_num <= sp.end_line]
                span = min(containing,
                           key=lambda x: (x.end_line - x.start_line, x.depth)) if containing else None
                params = []
                if span and 1 <= span.start_line <= len(lines):
                    params = _params_of_defline(lines[span.start_line - 1])
                idents, is_const = _index_idents(raw)
                prior = lines[max((span.start_line if span else line_num) - 1, 0):line_num - 1]
                facts = [
                    1.0 if line_num in dfg else 0.0,
                    1.0 if any(_PROTO_CHECK_RE.search(p) for p in prior) else 0.0,
                    1.0 if any(_LOOP_RE.search(p) for p in prior) else 0.0,
                    1.0 if bool(_BRACKET_WRITE_RE.search(s)) else 0.0,
                    1.0 if bool(_DOT_WRITE_RE.search(s)) else 0.0,
                    1.0 if bool(_HELPER_CALL_RE.search(s)) else 0.0,
                    1.0 if (params and any(v in params for v in idents)) else 0.0,
                    1.0 if is_const else 0.0,
                ]
                func_id = f"{rel}:{span.start_line}-{span.end_line}" if span else f"{rel}:toplevel"
                rows.append({"file": rel, "line": line_num, "func_id": func_id,
                             "tokens": encoded.tolist(), "facts": facts})
                if len(rows) >= MAX_L3_LINES:
                    if legacy_limits:
                        return rows
                    raise LineSpanTokenError(f"candidate_capacity_exceeded:{MAX_L3_LINES}")
    return rows


def _candidate_lines(lines: List[str]) -> List[int]:
    out = []
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or len(raw) > 1000 or s.startswith("//") or s.startswith("/*"):
            continue
        if _BRACKET_WRITE_RE.search(s) or _DOT_WRITE_RE.search(s) or _HELPER_CALL_RE.search(s):
            out.append(i)
    return out


def l1_file_features(package_dir: Path) -> List[Dict[str, Any]]:
    """Static L1 features for every .js file.  No labels, no truth."""
    files = sorted(
        p for p in package_dir.rglob("*.js")
        if "node_modules" not in p.parts and not p.name.endswith(".min.js"))
    rows = []
    for path in files:
        try:
            if path.stat().st_size > 500_000:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines() or [""]
        rel = str(path.relative_to(package_dir)).replace("\\", "/")
        try:
            spans = function_spans(text)
        except Exception:
            spans = []
        cands = _candidate_lines(lines)
        tainted = 0
        for idx in cands:
            ln = idx + 1
            containing = [sp for sp in spans if sp.start_line <= ln <= sp.end_line]
            span = min(containing,
                       key=lambda s: (s.end_line - s.start_line, s.depth)) if containing else None
            params = []
            if span and 1 <= span.start_line <= len(lines):
                params = _params_of_defline(lines[span.start_line - 1])
            idents, _ = _index_idents(lines[idx])
            if params and any(v in params for v in idents):
                tainted += 1
        guards = sum(1 for ln in lines if _PROTO_CHECK_RE.search(ln))
        helpers = sum(1 for i in cands if _HELPER_CALL_RE.search(lines[i].strip()))
        feats = [
            math.log10(path.stat().st_size + 1) / 7.0,
            min(len(lines) / 1000.0, 5.0),
            min(len(_REQUIRE_RE.findall(text)) / 20.0, 5.0),
            min(len(_EXPORT_RE.findall(text)) / 20.0, 5.0),
            min(len(cands) / 50.0, 5.0),
            (tainted / len(cands)) if cands else 0.0,
            min(guards / max(len(lines), 1) * 20.0, 1.0),
            1.0 if _TEST_RE.search(rel) else 0.0,
            min(rel.count("/") / 5.0, 1.0),
            1.0 if _ENTRY_RE.search(rel) else 0.0,
            (helpers / len(cands)) if cands else 0.0,
        ]
        rows.append({"file": rel, "features": feats, "n_lines": len(lines)})
    return rows


__all__ = ["L1_DIM", "L2_DIM", "l1_file_features", "l2_function_features",
           "l3_line_rows"]


def l2_function_features(package_dir: Path) -> List[Dict[str, Any]]:
    """Static L2 features per function.  No labels, no truth.

    Features (12): [length_k, n_params, complexity, call_count, n_candidates,
      taint_density, guard_coverage, depth, is_test, is_entry_file,
      is_exported, helper_ratio]
    """
    files = sorted(
        p for p in package_dir.rglob("*.js")
        if "node_modules" not in p.parts and not p.name.endswith(".min.js"))
    texts: Dict[str, List[str]] = {}
    for path in files:
        try:
            if path.stat().st_size > 500_000:
                continue
            texts[str(path.relative_to(package_dir)).replace("\\", "/")] = (
                path.read_text(encoding="utf-8", errors="replace").splitlines() or [""])
        except OSError:
            continue
    corpus = "\n".join("\n".join(lines) for lines in texts.values())
    rows = []
    for rel, lines in texts.items():
        try:
            spans = function_spans("\n".join(lines))
        except Exception:
            spans = []
        for span in spans:
            body = lines[max(span.start_line - 1, 0):span.end_line]
            name = str(span.name or "").split(".")[-1]
            short = name if name and not name.startswith("fn_line_") else ""
            params = []
            if 1 <= span.start_line <= len(lines):
                params = _params_of_defline(lines[span.start_line - 1])
            cands, tainted = 0, 0
            for idx in range(max(span.start_line - 1, 0), min(span.end_line, len(lines))):
                raw = lines[idx]
                s = raw.strip()
                if not s or len(raw) > 1000:
                    continue
                if _BRACKET_WRITE_RE.search(s) or _DOT_WRITE_RE.search(s) or _HELPER_CALL_RE.search(s):
                    cands += 1
                    idents, _ = _index_idents(raw)
                    if params and any(v in params for v in idents):
                        tainted += 1
            span_text = "\n".join(body)
            calls = 0
            if short:
                calls = len(re.findall(r"(?<![\w$.])" + re.escape(short) + r"\s*\(", corpus))
            exported = bool(short) and bool(
                re.search(r"module\.exports\s*=\s*" + re.escape(short) + r"\b|exports\."
                          + re.escape(short) + r"\b|export\s+(?:default\s+)?" + re.escape(short)
                          + r"\b", corpus))
            feats = [
                min(len(body) / 200.0, 5.0),
                min(len(params) / 6.0, 1.0),
                min(len(_COMPLEX_RE.findall(span_text)) / 15.0, 3.0),
                min(calls / 10.0, 3.0),
                min(cands / 20.0, 3.0),
                (tainted / cands) if cands else 0.0,
                min(sum(1 for ln in body if _PROTO_CHECK_RE.search(ln)) / max(len(body), 1) * 10.0, 1.0),
                min(span.depth / 4.0, 1.0),
                1.0 if _TEST_RE.search(rel) else 0.0,
                1.0 if _ENTRY_RE.search(rel) else 0.0,
                1.0 if exported else 0.0,
                (sum(1 for ln in body if _HELPER_CALL_RE.search(ln.strip())) / max(len(body), 1) * 10.0
                 if body else 0.0),
            ]
            rows.append({"file": rel, "function": short or f"anon@{span.start_line}",
                         "start": span.start_line, "end": span.end_line,
                         "features": feats})
            if len(rows) >= MAX_FUNCS_PER_DIST:
                return rows
    return rows
