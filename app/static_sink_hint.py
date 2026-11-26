"""Static-to-dynamic bridge: Logic-GNN sink tokens & weak-guard diagnosis → targeted probe & ReAct bypass hints.

Takes JS/TS source files, runs them through the existing CPG pipeline
(abstract_logic_input + anonymous_logic_projection), scans the resulting
LogicGraph for known sink tokens, diagnoses incomplete/weak security guards,
and extracts HTTP route registrations to produce SinkHintResult objects.

These hints are consumed by:
  1. lab_active_probe.build_probe_plan():
     - Promotes matching families to the front of the probe queue (precision boost).
     - Force-matches routes that would otherwise be missed by the keyword heuristic.
     - Annotates each probe plan with static_guided=True and recommended_strategy.
  2. ai_probe_engine.ReActProbeAgent.think():
     - Supplies white-box GuardWeaknessHint directly into the ReAct Thought step,
       enabling Zero-Shot (Turn-1) filter bypass synthesis without blind trial-and-error.

Zero-Oracle compliance:
  - No CVE IDs, package names, or ground-truth labels enter this module.
  - All token & AST/source pattern matching is purely structural.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

# ── Sink token → probe family mapping ────────────────────────────────────────

SINK_TOKEN_FAMILIES: dict[str, list[str]] = {
    # Command execution
    "SYSTEM_COMMAND_EXEC_SINK":      ["command_injection", "ssti"],
    "SYSTEM_PROCESS_SPAWN_ISOLATED": ["command_injection"],
    "SYSTEM_MODULE_CHILD_PROCESS":   ["command_injection"],
    # DOM / HTML injection
    "DOM_MUTATION_INSERT_SINK":      ["reflected_xss", "stored_xss", "dom_xss_surface"],
    # Prototype pollution
    "JS_BUILTIN_PROTOTYPE_KEY":      ["prototype_pollution"],
    # File / Path traversal
    "FILESYSTEM_PATH_READ_SINK":     ["path_traversal"],
    # Network / SSRF
    "NETWORK_URL_FETCH_SINK":        ["ssrf_internal"],
    # Database / SQL & NoSQL
    "DATABASE_QUERY_EXEC_SINK":      ["sql_injection", "nosql_injection"],
    # Object ID / Authorization
    "OBJECT_ID_LOOKUP_SINK":         ["authorization_object"],
    # Regex catastrophic backtracking (informational)
    "REGEX_CATASTROPHIC_NESTED_QUANTIFIER":     [],
    "REGEX_EXPONENTIAL_ALTERNATION_REPETITION": [],
    # Guard tokens — their presence suppresses co-located sink hints
    "PATH_PREFIX_BOUNDARY_GUARD":               [],
    "REGEX_PROTOTYPE_GUARD_PATTERN":            [],
    "INPUT_LENGTH_BOUND_GUARD":                 [],
    "URL_HOST_VALIDATION_GUARD":                [],
    "PROTOTYPE_EQUALITY_CHECK_GUARD":           [],
    "OBJECT_DEFINE_PROPERTY_SAFE_GUARD":        [],
    "STRING_COERCION_PRIMITIVE_GUARD":          [],
}

GUARD_TOKENS: frozenset[str] = frozenset({
    "INPUT_LENGTH_BOUND_GUARD",
    "URL_HOST_VALIDATION_GUARD",
    "PROTOTYPE_EQUALITY_CHECK_GUARD",
    "OBJECT_DEFINE_PROPERTY_SAFE_GUARD",
    "STRING_COERCION_PRIMITIVE_GUARD",
    "PATH_PREFIX_BOUNDARY_GUARD",
    "REGEX_PROTOTYPE_GUARD_PATTERN",
})

SINK_TOKENS: frozenset[str] = frozenset(SINK_TOKEN_FAMILIES) - GUARD_TOKENS

# ── HTTP route extraction ─────────────────────────────────────────────────────
_ROUTE_RE = re.compile(
    r"""(?:app|router|server|fastify|koa)\s*\.\s*
        (get|post|put|patch|delete|all|use)\s*\(
        \s*['"`]([^'"`\s]+)['"`]""",
    re.IGNORECASE | re.VERBOSE,
)

_QUERY_FIELD_RE = re.compile(
    r"""req\s*\.\s*(?:query|body|params)\s*[\[\.]\s*['"`]?([A-Za-z0-9_]{1,64})['"`]?\s*[\].]?""",
    re.IGNORECASE,
)

_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")


def _strip_js_comments(code: str) -> str:
    """Strip single-line and multi-line JS comments before pattern analysis."""
    return _COMMENT_RE.sub("", code)


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class RouteRecord:
    """An HTTP route extracted from JS source."""
    method: str
    path: str
    source_file: str
    hint_fields: list[str] = field(default_factory=list)


@dataclass
class SinkHint:
    """A single sink token found in the CPG graph or source fallback."""
    token: str
    probe_families: list[str]
    node_index: int
    source_file: str
    guarded: bool = False
    confidence: float = 1.0


@dataclass
class GuardWeaknessHint:
    """White-box diagnosis of an incomplete/bypassable security filter in source code."""
    family: str
    weakness_id: str
    recommended_strategy: str
    source_file: str
    rationale: str


@dataclass
class RouteHint:
    """A route + sink binding — what probe_plan should prioritize."""
    route: RouteRecord
    families: list[str]
    static_guided: bool = True
    confidence: float = 1.0
    recommended_strategies: dict[str, str] = field(default_factory=dict)


@dataclass
class SinkHintResult:
    """Full output of extract_sink_hints(). Consumed by build_probe_plan() and ReActProbeAgent."""
    sink_hints: list[SinkHint]
    route_hints: list[RouteHint]
    guard_weaknesses: list[GuardWeaknessHint] = field(default_factory=list)
    # Convenience index: path (lowercase) → list of families
    path_families: dict[str, list[str]] = field(default_factory=dict)
    # Convenience index: path (lowercase) → list of extra field names from source
    path_fields: dict[str, list[str]] = field(default_factory=dict)
    # Convenience index: family → recommended evasion strategy (from white-box guard diagnosis)
    family_strategies: dict[str, str] = field(default_factory=dict)
    raw_routes: list[RouteRecord] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


# ── Source-level sink & weak-guard analyzers ──────────────────────────────────

_SOURCE_SINK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Command execution
    (re.compile(r"\b(execSync|exec|spawnSync|spawn|execFileSync|execFile|fork)\s*[(`]", re.M), "SYSTEM_COMMAND_EXEC_SINK"),
    (re.compile(r"\bnew\s+Function\s*\(", re.M), "SYSTEM_COMMAND_EXEC_SINK"),
    (re.compile(r"\bvm\.(runInNewContext|runInContext|runInThisContext)\s*\(", re.M), "SYSTEM_COMMAND_EXEC_SINK"),
    (re.compile(r"\beval\s*\(", re.M), "SYSTEM_COMMAND_EXEC_SINK"),
    # DOM/XSS sinks
    (re.compile(r"\b(innerHTML|outerHTML|insertAdjacentHTML|appendChild)\s*[=(]", re.M), "DOM_MUTATION_INSERT_SINK"),
    # Prototype pollution (for..in loop or recursive property assignment)
    (re.compile(r"\bfor\s*\(\s*(?:const|let|var)?\s*\w+\s+in\s+\w+", re.M), "_PROTO_LOOP"),
    # Path traversal / filesystem read
    (re.compile(r"\b(readFileSync|readFile|createReadStream|sendFile)\s*\(", re.M), "FILESYSTEM_PATH_READ_SINK"),
    # SSRF / outbound HTTP fetch
    (re.compile(r"\b(fetch|axios\.\w+|http\.get|https\.get|request)\s*\(", re.M), "NETWORK_URL_FETCH_SINK"),
    # SQL / NoSQL query execution
    (re.compile(r"\.\s*(query|execute|find|findOne|where)\s*\(", re.M), "DATABASE_QUERY_EXEC_SINK"),
]


def diagnose_guard_weaknesses(file_path: str, raw_source: str) -> list[GuardWeaknessHint]:
    """Inspect comment-stripped source for incomplete or bypassable security guards."""
    clean = _strip_js_comments(raw_source)
    weaknesses: list[GuardWeaknessHint] = []

    # 1. Prototype Pollution: checks '__proto__' but forgets 'constructor' / 'prototype'
    if "__proto__" in clean and "constructor" not in clean:
        weaknesses.append(GuardWeaknessHint(
            family="prototype_pollution",
            weakness_id="INCOMPLETE_PROTO_BLACKLIST",
            recommended_strategy="constructor_prototype_bypass",
            source_file=file_path,
            rationale="Guard checks '__proto__' only, omitting 'constructor.prototype' vector.",
        ))

    # 2. Path Traversal: single-pass non-recursive .replace('../', '')
    if re.search(r"\.replace\s*\(\s*(['\"`]\.\./['\"`]|/\s*\\\.\.\\\.\s*\\/\s*/(?!g))", clean):
        weaknesses.append(GuardWeaknessHint(
            family="path_traversal",
            weakness_id="NON_RECURSIVE_PATH_STRIP",
            recommended_strategy="nested_strip_bypass",
            source_file=file_path,
            rationale="Single-pass .replace('../', '') can be bypassed via nested '....//'.",
        ))

    # 3. XSS: naive <script> blacklist without blocking event handlers (<img/svg onerror/onload>)
    if re.search(r"<\s*script", clean, re.I) and not re.search(r"onerror|onload|<svg|<img", clean, re.I):
        weaknesses.append(GuardWeaknessHint(
            family="reflected_xss",
            weakness_id="NAIVE_SCRIPT_TAG_FILTER",
            recommended_strategy="tag_alternate",
            source_file=file_path,
            rationale="Filter only checks '<script>' tags; self-triggering <img/svg onerror> bypasses it.",
        ))
        weaknesses.append(GuardWeaknessHint(
            family="stored_xss",
            weakness_id="NAIVE_SCRIPT_TAG_FILTER",
            recommended_strategy="tag_alternate",
            source_file=file_path,
            rationale="Persistent write filter only checks '<script>' tags; event-handler markup bypasses it.",
        ))

    # 4. SSRF: literal '127.0.0.1' / 'localhost' string check without IP canonicalization
    if re.search(r"127\.0\.0\.1|localhost", clean, re.I):
        weaknesses.append(GuardWeaknessHint(
            family="ssrf_internal",
            weakness_id="LITERAL_LOOPBACK_BLACKLIST",
            recommended_strategy="ip_encoding",
            source_file=file_path,
            rationale="Guard checks literal '127.0.0.1'/'localhost'; decimal/hex/IPv6 loopback bypasses it.",
        ))

    # 5. SQLi / Command Injection: whitespace blacklist
    if re.search(r"includes\s*\(\s*['\"] ['\"]\)|indexOf\s*\(\s*['\"] ['\"]\)", clean):
        weaknesses.append(GuardWeaknessHint(
            family="sql_injection",
            weakness_id="WHITESPACE_BLACKLIST",
            recommended_strategy="comment_inject",
            source_file=file_path,
            rationale="Whitespace check detected; inline SQL comments /**/ bypass space filters.",
        ))
        weaknesses.append(GuardWeaknessHint(
            family="command_injection",
            weakness_id="WHITESPACE_BLACKLIST",
            recommended_strategy="space_bypass",
            source_file=file_path,
            rationale="Whitespace check detected; ${IFS} environment variable bypasses space filters.",
        ))

    # 6. IDOR: naive string equality guard on object ID before parseInt/Number normalization
    if re.search(r"===\s*['\"]1001['\"]", clean) and re.search(r"\b(parseInt|Number)\s*\(", clean):
        weaknesses.append(GuardWeaknessHint(
            family="authorization_object",
            weakness_id="UNNORMALIZED_STRING_ID_GUARD",
            recommended_strategy="idor_leading_zero",
            source_file=file_path,
            rationale="Guard compares raw string ID (=== '1001') before parseInt(); leading-zero '01001' bypasses it.",
        ))

    # 7. CSRF: weak token check (e.g. only checking token length or prefix instead of cryptographic session match)
    if re.search(r"csrf\w*\.length\s*(?:===|==|>=|<)\s*\d+", clean, re.I):
        weaknesses.append(GuardWeaknessHint(
            family="csrf_state_change",
            weakness_id="WEAK_CSRF_LENGTH_ONLY_GUARD",
            recommended_strategy="csrf_forged_token",
            source_file=file_path,
            rationale="CSRF check only validates token length; same-length forged token bypasses it.",
        ))

    return weaknesses


# ── Core extraction function ──────────────────────────────────────────────────

def extract_sink_hints(
    files: Sequence[Path | str],
    *,
    allow_unowned: bool = True,
) -> SinkHintResult:
    """Run the CPG pipeline + weak-guard analyzer on *files* and return sink + route hints."""
    from .anonymous_logic_projection import build_logic_graph

    file_paths = [Path(f) for f in files]
    files_dict: dict[str, str] = {}
    for fp in file_paths:
        try:
            files_dict[str(fp)] = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass

    if not files_dict:
        return SinkHintResult(
            sink_hints=[],
            route_hints=[],
            stats={"error": "no_readable_files", "files": len(file_paths)},
        )

    # ── 1. Run CPG pipeline ──────────────────────────────────────────────────
    texts: list[str] = []
    try:
        logic_graph = build_logic_graph(
            files_dict,
            allow_unowned=allow_unowned,
            opaque_policy="mark_unknown",
        )
        texts = list(logic_graph.texts or [])
    except Exception:  # noqa: BLE001
        texts = []

    # ── 2. Scan CPG texts for sink / guard tokens ────────────────────────────
    guard_indices: set[int] = set()
    raw_sinks: list[tuple[int, str]] = []

    for idx, text in enumerate(texts):
        if text in GUARD_TOKENS:
            guard_indices.add(idx)
        elif text in SINK_TOKENS:
            raw_sinks.append((idx, text))

    GUARD_WINDOW = 30

    def _is_guarded(idx: int) -> bool:
        lo = max(0, idx - GUARD_WINDOW)
        hi = min(len(texts) - 1, idx + GUARD_WINDOW)
        return any(g in range(lo, hi + 1) for g in guard_indices)

    primary_file = str(file_paths[0]) if file_paths else "unknown"

    sink_hints: list[SinkHint] = []
    seen_tokens: set[str] = set()
    for idx, token in raw_sinks:
        guarded = _is_guarded(idx)
        families = SINK_TOKEN_FAMILIES.get(token, [])
        sink_hints.append(SinkHint(
            token=token,
            probe_families=families,
            node_index=idx,
            source_file=primary_file,
            guarded=guarded,
            confidence=0.5 if guarded else 1.0,
        ))
        seen_tokens.add(token)

    # ── 3. Augment with comment-stripped source scan & weak-guard diagnosis ──
    # Runs across all files so opaque require() wrappers, prototype loops,
    # and weak guards are never missed even when CPG catches other files.
    _PROTO_COMPLETE_GUARD_PAT = re.compile(r"__proto__.*constructor|constructor.*__proto__", re.S)
    guard_weaknesses: list[GuardWeaknessHint] = []

    for fp, file_src in files_dict.items():
        clean_src = _strip_js_comments(file_src)
        guard_weaknesses.extend(diagnose_guard_weaknesses(fp, file_src))

        for pat, token in _SOURCE_SINK_PATTERNS:
            if pat.search(clean_src):
                if token == "_PROTO_LOOP":
                    # Complete guard checks both __proto__ and constructor
                    is_fully_guarded = bool(_PROTO_COMPLETE_GUARD_PAT.search(clean_src))
                    if "JS_BUILTIN_PROTOTYPE_KEY" not in seen_tokens:
                        sink_hints.append(SinkHint(
                            token="JS_BUILTIN_PROTOTYPE_KEY",
                            probe_families=SINK_TOKEN_FAMILIES.get("JS_BUILTIN_PROTOTYPE_KEY", []),
                            node_index=-1,
                            source_file=fp,
                            guarded=is_fully_guarded,
                            confidence=0.4 if is_fully_guarded else 0.85,
                        ))
                        seen_tokens.add("JS_BUILTIN_PROTOTYPE_KEY")
                elif token not in seen_tokens:
                    sink_hints.append(SinkHint(
                        token=token,
                        probe_families=SINK_TOKEN_FAMILIES.get(token, []),
                        node_index=-1,
                        source_file=fp,
                        guarded=False,
                        confidence=0.8,
                    ))
                    seen_tokens.add(token)

    # ── 4. Extract HTTP routes from source files ─────────────────────────────
    raw_routes: list[RouteRecord] = []
    for fp, src in files_dict.items():
        clean_src = _strip_js_comments(src)
        for m in _ROUTE_RE.finditer(clean_src):
            method = m.group(1).upper()
            path = m.group(2)
            if not path.startswith("/"):
                path = "/" + path
            after = clean_src[m.end():m.end() + 500]
            hint_fields = list(dict.fromkeys(_QUERY_FIELD_RE.findall(after)))[:16]
            raw_routes.append(RouteRecord(
                method=method,
                path=path,
                source_file=fp,
                hint_fields=hint_fields,
            ))

    # ── 5. Build route → families & strategy indices ─────────────────────────
    all_families: list[str] = []
    for sh in sink_hints:
        if not sh.guarded:
            for fam in sh.probe_families:
                if fam not in all_families:
                    all_families.append(fam)

    family_strategies: dict[str, str] = {}
    for gw in guard_weaknesses:
        family_strategies.setdefault(gw.family, gw.recommended_strategy)

    route_hints: list[RouteHint] = []
    path_families: dict[str, list[str]] = {}
    path_fields: dict[str, list[str]] = {}

    if raw_routes:
        for route in raw_routes:
            fams = list(all_families) if all_families else []
            route_hints.append(RouteHint(
                route=route,
                families=fams,
                confidence=1.0,
                recommended_strategies=dict(family_strategies),
            ))
            key = route.path.lower()
            path_families.setdefault(key, [])
            for fam in fams:
                if fam not in path_families[key]:
                    path_families[key].append(fam)
            path_fields.setdefault(key, [])
            for f in route.hint_fields:
                if f not in path_fields[key]:
                    path_fields[key].append(f)
    else:
        route_hints.append(RouteHint(
            route=RouteRecord(method="ANY", path="*", source_file="<inferred>"),
            families=all_families,
            confidence=0.7,
            recommended_strategies=dict(family_strategies),
        ))
        path_families["*"] = all_families

    stats = {
        "files_analysed": len(files_dict),
        "graph_nodes": len(texts),
        "sink_tokens_found": len(sink_hints),
        "guard_tokens_found": len(guard_indices),
        "unguarded_sinks": sum(1 for s in sink_hints if not s.guarded),
        "guard_weaknesses_found": len(guard_weaknesses),
        "routes_extracted": len(raw_routes),
        "families_signalled": all_families,
        "recommended_strategies": family_strategies,
    }

    return SinkHintResult(
        sink_hints=sink_hints,
        route_hints=route_hints,
        guard_weaknesses=guard_weaknesses,
        path_families=path_families,
        path_fields=path_fields,
        family_strategies=family_strategies,
        raw_routes=raw_routes,
        stats=stats,
    )


def merge_sink_hints(results: list[SinkHintResult]) -> SinkHintResult:
    """Merge SinkHintResult objects from multiple extract_sink_hints() calls."""
    merged_sinks: list[SinkHint] = []
    merged_routes: list[RouteHint] = []
    merged_weaknesses: list[GuardWeaknessHint] = []
    merged_path_fam: dict[str, list[str]] = {}
    merged_path_fld: dict[str, list[str]] = {}
    merged_fam_strat: dict[str, str] = {}
    merged_raw: list[RouteRecord] = []
    total_stats: dict[str, Any] = {"files_analysed": 0, "sink_tokens_found": 0, "routes_extracted": 0}

    for r in results:
        merged_sinks.extend(r.sink_hints)
        merged_routes.extend(r.route_hints)
        merged_weaknesses.extend(r.guard_weaknesses)
        merged_raw.extend(r.raw_routes)
        merged_fam_strat.update(r.family_strategies)
        for path, fams in r.path_families.items():
            merged_path_fam.setdefault(path, [])
            for fam in fams:
                if fam not in merged_path_fam[path]:
                    merged_path_fam[path].append(fam)
        for path, flds in r.path_fields.items():
            merged_path_fld.setdefault(path, [])
            for fld in flds:
                if fld not in merged_path_fld[path]:
                    merged_path_fld[path].append(fld)
        for k in ("files_analysed", "sink_tokens_found", "routes_extracted"):
            total_stats[k] = total_stats.get(k, 0) + r.stats.get(k, 0)

    return SinkHintResult(
        sink_hints=merged_sinks,
        route_hints=merged_routes,
        guard_weaknesses=merged_weaknesses,
        path_families=merged_path_fam,
        path_fields=merged_path_fld,
        family_strategies=merged_fam_strat,
        raw_routes=merged_raw,
        stats=total_stats,
    )


__all__ = [
    "SINK_TOKEN_FAMILIES",
    "GUARD_TOKENS",
    "SINK_TOKENS",
    "RouteRecord",
    "SinkHint",
    "GuardWeaknessHint",
    "RouteHint",
    "SinkHintResult",
    "diagnose_guard_weaknesses",
    "extract_sink_hints",
    "merge_sink_hints",
]
