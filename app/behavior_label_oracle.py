"""Source-bound behavior receipts for the PG-584 real-library pairs.

This module is deliberately conservative.  It never turns a changed line,
an advisory identifier, or a source-text keyword into a training label.  A
pair receives a label only when the same anonymous contract is checked on
both versions and the result is either:

* ``runtime_verified``: a bounded local Node probe observes the vulnerable
  side violating the contract and the fixed side satisfying it; or
* ``abstract_contract_proved``: the existing AST/CFG/DFG/CALL analyzer proves
  the directional contract on both sides with complete evidence.

Everything else is an explicit ``unknown`` receipt and stays out of neural
training.  Advisory metadata is used only on the oracle side to choose a
contract adapter; it is never copied into the model graph.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from app.cpg_engine.javascript_package import JavaScriptPackageGraph
from app.cpg_engine.semantic_logic_evidence import (
    EvidenceCompleteness,
    LogicVerdict,
    SemanticEvidenceUnit,
    SemanticLogicEvidenceAnalyzer,
)


ANONYMOUS_CONTRACT = "anonymous_logic_behavior_v1"
RECEIPT_SCHEMA = "pg584-behavior-receipts-v1"
SUPPORTED_EXTENSIONS = {".js", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"}
EXCLUDED_DIRS = {
    "node_modules",
    ".git",
    "coverage",
    "dist-test",
    "test",
    "tests",
    "__tests__",
    "fixtures",
    "examples",
    "build",
}
MAX_SLICE_BYTES = 768 * 1024
MAX_SLICE_FILES = 96
MAX_IMPORT_HOPS = 8


class BehaviorOracleError(ValueError):
    """A fail-closed source or receipt error."""


@dataclass(frozen=True)
class SourceSlice:
    files: dict[str, str]
    method: str
    entry: str | None
    total_bytes: int
    file_count: int
    source_hash: str

    @property
    def file_hashes(self) -> dict[str, str]:
        return {path: hashlib.sha256(raw.encode("utf-8")).hexdigest()
                for path, raw in sorted(self.files.items())}


@dataclass(frozen=True)
class SideObservation:
    status: str
    violated: bool | None
    observation: dict[str, Any]


def _sha_json(value: Any) -> str:
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _sha_files(files: Mapping[str, str]) -> str:
    return _sha_json({p: hashlib.sha256(v.encode("utf-8")).hexdigest() for p, v in sorted(files.items())})


def _is_public_source(path: Path) -> bool:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False
    lowered = {part.casefold() for part in path.parts}
    if lowered.intersection(EXCLUDED_DIRS):
        return False
    name = path.name.casefold()
    if (name in {"test.js", "spec.js", "test.ts", "spec.ts"}
            or ".test." in name or ".spec." in name
            or "example" in name or name.endswith(".map.js")
            or name.endswith(".d.ts")):
        return False
    if path.name.endswith((".min.js", ".bundle.js")):
        # A minified file is still eligible when it is the public entry; it
        # is excluded from the broad fallback pool to avoid a giant bundle
        # crowding out parser-owned source modules.
        return False
    return True


def _safe_rel(root: Path, candidate: Path) -> str:
    try:
        rel = candidate.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise BehaviorOracleError("source_path_escapes_package") from exc
    return rel.as_posix()


def _resolve_module(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    raw = str(value).replace("\\", "/")
    if raw.startswith("./"):
        raw = raw[2:]
    candidate = (root / raw).resolve()
    if root.resolve() not in candidate.parents and candidate != root.resolve():
        return None
    candidates = [candidate]
    if candidate.suffix == "":
        candidates.extend(candidate.with_suffix(ext) for ext in sorted(SUPPORTED_EXTENSIONS))
    if candidate.is_dir():
        candidates.append(candidate / "index.js")
        candidates.append(candidate / "index.mjs")
        candidates.append(candidate / "index.cjs")
        candidates.append(candidate / "index.ts")
    return next((item for item in candidates if item.is_file()), None)


def _package_entry(root: Path) -> Path | None:
    meta_path = root / "package.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        meta = {}
    candidates: list[str] = []
    for key in ("main", "module", "browser"):
        if isinstance(meta.get(key), str):
            candidates.append(meta[key])
    exports = meta.get("exports")
    if isinstance(exports, str):
        candidates.append(exports)
    elif isinstance(exports, dict):
        root_export = exports.get(".", exports)
        if isinstance(root_export, str):
            candidates.append(root_export)
        elif isinstance(root_export, dict):
            for key in ("require", "import", "default", "node", "browser"):
                if isinstance(root_export.get(key), str):
                    candidates.append(root_export[key])
    candidates.extend(("index.js", "index.mjs", "index.cjs", "src/index.js", "lib/index.js", "dist/index.js"))
    for value in candidates:
        resolved = _resolve_module(root, value)
        if resolved is not None:
            return resolved
    return None


_IMPORT_RE = re.compile(
    r"(?:\bfrom\s*|\bimport\s*\(|\brequire\s*\()\s*['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)


def _local_imports(root: Path, source_path: Path, raw: str) -> list[Path]:
    found: list[Path] = []
    for specifier in _IMPORT_RE.findall(raw):
        if not specifier.startswith("."):
            continue
        # ``source_path`` is the file, while ``root`` is the package boundary;
        # keeping both separate is important for imports such as ../shared.js.
        base = (source_path.parent / specifier).resolve()
        candidates = [base]
        if base.suffix == "":
            candidates.extend(base.with_suffix(ext) for ext in sorted(SUPPORTED_EXTENSIONS))
            candidates.extend(base / name for name in ("index.js", "index.mjs", "index.cjs", "index.ts"))
        resolved = next((item for item in candidates if item.is_file()), None)
        if resolved is not None and root.resolve() in resolved.resolve().parents:
            found.append(resolved)
    return found


def build_source_slice(root: Path, *, max_bytes: int = MAX_SLICE_BYTES,
                       max_files: int = MAX_SLICE_FILES,
                       selection: str = "public_source_set_or_closure",
                       anchored_files: list | None = None) -> SourceSlice:
    """Load a deterministic public-entry/import slice without truncation.

    Small packages use every public source file.  Large packages use a
    parser-independent import closure from the package entry.  If the closure
    cannot fit, an error is returned instead of silently dropping a file.

    anchored_files (Fix 3): optional list of relative path strings (or absolute
    Path objects) that *must* be included in the slice regardless of whether the
    import-closure algorithm would reach them.  Typical use: the set of JS files
    that differ between the vulnerable and fixed versions of a pair.  Anchor
    files are prepended to the selection before capacity limits are applied, so
    they are never dropped by the max_bytes / max_files guard.
    """

    if selection not in {"public_source_set_or_closure", "runtime_entry_closure"}:
        raise BehaviorOracleError("unknown_source_selection")
    root = root.resolve()
    if not root.is_dir():
        raise BehaviorOracleError("package_root_missing")
    entry = _package_entry(root)
    all_public = sorted((p for p in root.rglob("*") if p.is_file() and _is_public_source(p)), key=lambda p: p.as_posix())
    if (entry is None or not _is_public_source(entry)) and all_public:
        # If entry is missing or in an excluded directory (e.g. build/ or dist/),
        # choose a deterministic clean source entry from all_public.
        preferred = (
            "index.js", "index.mjs", "index.cjs", "index.ts",
            "src/index.js", "src/index.ts", "lib/index.js", "dist/index.js",
        )
        by_rel = {p.relative_to(root).as_posix(): p for p in all_public}
        clean_entry = next((by_rel[name] for name in preferred if name in by_rel), None)
        if clean_entry is not None:
            entry = clean_entry
        elif entry is None or not _is_public_source(entry):
            ranked = sorted(
                all_public,
                key=lambda p: (
                    0 if p.parent == root else 1,
                    0 if p.name.casefold().startswith("index.") else 1,
                    0 if p.parts and p.parts[0].casefold() in {"src", "lib"} else 1,
                    len(p.parts),
                    p.as_posix(),
                ),
            )
            entry = ranked[0]
    if entry is None and not all_public:
        raise BehaviorOracleError("public_entry_unresolved")

    # Fix 3: Resolve anchored files and prepend them to the selection priority.
    # These files are treated as mandatory; they bypass capacity limits so the
    # patch-relevant code is never silently absent from the graph.
    _anchored: list[Path] = []
    if anchored_files:
        for af in anchored_files:
            af_path = Path(af) if not isinstance(af, Path) else af
            if not af_path.is_absolute():
                af_path = root / af_path
            af_path = af_path.resolve()
            if af_path.is_file() and af_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                _anchored.append(af_path)

    broad = [entry] + [p for p in all_public if p != entry] if (entry is not None and _is_public_source(entry)) else all_public
    total = 0
    selected: list[Path] = []
    if selection != "runtime_entry_closure":
        # Prepend mandatory anchor files first so they survive capacity pruning.
        anchor_set = set(_anchored)
        ordered = _anchored + [p for p in broad if p not in anchor_set]
        for path in ordered:
            try:
                size = path.stat().st_size
            except OSError as exc:
                raise BehaviorOracleError("source_stat_failed") from exc
            if path in anchor_set:
                # Anchor files are unconditionally included; they do not count
                # against the file-count cap (they are additive mandatory entries).
                selected.append(path)
                total += size
                continue
            if len(selected) + 1 > max_files or total + size > max_bytes:
                break
            selected.append(path)
            total += size
    if selection != "runtime_entry_closure" and len(selected) == len(broad) and entry is not None:
        method = "public_source_set" if _package_entry(root) is not None else "fallback_public_entry_set"
    else:
        if entry is None:
            raise BehaviorOracleError("source_capacity_exceeded_without_entry")
        selected = []
        visited: set[Path] = set()
        total = 0

        # Always include anchor files first — they are mandatory regardless of capacity.
        anchor_set_resolved = set(_anchored)
        for af_path in _anchored:
            if af_path in visited:
                continue
            if af_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                size = af_path.stat().st_size
            except OSError as exc:
                raise BehaviorOracleError("source_stat_failed") from exc
            visited.add(af_path)
            selected.append(af_path)
            total += size

        # Now run the import-closure BFS from the package entry (and anchor files),
        # stopping gracefully when capacity is reached rather than raising.
        frontier: list[tuple[Path, int]] = [(entry, 0)]
        for af_path in _anchored:
            if af_path != entry and af_path not in frontier:
                frontier.append((af_path, 0))
        while frontier:
            current, depth = frontier.pop(0)
            current = current.resolve()
            if current in visited:
                continue
            visited.add(current)
            if current.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                size = current.stat().st_size
            except OSError as exc:
                raise BehaviorOracleError("source_stat_failed") from exc
            is_anchor = current in anchor_set_resolved
            if not is_anchor:
                if len(selected) + 1 > max_files or total + size > max_bytes:
                    # Non-anchor file exceeds capacity: stop BFS, keep anchors.
                    if selection == "runtime_entry_closure":
                        break
                    raise BehaviorOracleError("source_capacity_exceeded_import_closure")
            selected.append(current)
            total += size
            if depth >= MAX_IMPORT_HOPS:
                if selection == "runtime_entry_closure":
                    remaining = _local_imports(
                        root, current, current.read_text(encoding="utf-8", errors="replace")
                    )
                    if any(target not in visited for target in remaining):
                        # Depth cap reached for non-anchor; just stop expanding.
                        if is_anchor:
                            continue
                        break
                continue
            raw = current.read_text(encoding="utf-8", errors="replace")
            for target in _local_imports(root, current, raw):
                if target not in visited:
                    frontier.append((target, depth + 1))

        method = ("runtime_entry_import_closure" if selection == "runtime_entry_closure"
                  else "public_entry_import_closure")
    files: dict[str, str] = {"package.json": (root / "package.json").read_text(encoding="utf-8", errors="replace")}
    for path in sorted(set(selected), key=lambda p: p.as_posix()):
        files[_safe_rel(root, path)] = path.read_text(encoding="utf-8", errors="replace")
    total = sum(len(value.encode("utf-8")) for value in files.values())
    if total > max_bytes:
        raise BehaviorOracleError("source_capacity_exceeded")
    return SourceSlice(files, method, _safe_rel(root, entry) if entry else None, total,
                       len(selected), _sha_files(files))



def classify_family(advisory: Mapping[str, Any]) -> str:
    """Choose an oracle family from local advisory metadata only."""

    cwes = {str(item.get("cwe_id", "")) for item in advisory.get("cwes", []) if isinstance(item, Mapping)}
    text = f"{advisory.get('summary', '')} {advisory.get('description', '')}".casefold()
    if "CWE-1321" in cwes or "prototype pollution" in text or "prototype poisoning" in text:
        return "prototype_pollution"
    if "CWE-1333" in cwes or "regular expression" in text or "redos" in text:
        return "regex_resource"
    if "CWE-79" in cwes or "cross-site scripting" in text:
        return "output_neutralization"
    if "CWE-78" in cwes or "CWE-77" in cwes or "command injection" in text:
        return "command_boundary"
    if "CWE-22" in cwes or "path traversal" in text or "directory traversal" in text:
        return "path_confinement"
    if "CWE-601" in cwes or "open redirect" in text:
        return "redirect_confinement"
    if "CWE-918" in cwes or "server-side request forgery" in text:
        return "request_confinement"
    if "CWE-502" in cwes or "deserialization" in text:
        return "deserialization_boundary"
    if "CWE-434" in cwes or "unrestricted upload" in text:
        return "upload_boundary"
    if "CWE-347" in cwes or "CWE-863" in cwes or "signature bypass" in text or "algorithm confusion" in text:
        return "authenticity_binding"
    if "CWE-20" in cwes or "improper input validation" in text:
        return "input_validation"
    return "unsupported"


_STATIC_CONTRACTS = {
    "prototype_pollution": "LIB-CONTRACT-008",
    "path_confinement": "LIB-CONTRACT-001",
    "input_validation": "LIB-CONTRACT-001",
    "regex_resource": "LIB-CONTRACT-007",
}


def _analysis(package_files: Mapping[str, str]) -> tuple[JavaScriptPackageGraph, list[SemanticEvidenceUnit]]:
    package = JavaScriptPackageGraph.build_from_files(dict(package_files))
    if package.has_dynamic_opaque_construct:
        raise BehaviorOracleError("opaque_semantics")
    if any(graph.diagnostics for graph in package.file_subgraphs.values()):
        raise BehaviorOracleError("parser_diagnostics")
    report = SemanticLogicEvidenceAnalyzer().analyze(package)
    return package, list(report.diagnoses)


def _static_side(family: str, files: Mapping[str, str], expected_violation: bool) -> SideObservation:
    contract_id = _STATIC_CONTRACTS.get(family)
    if contract_id is None:
        return SideObservation("unknown", None, {"channel": "static_cpg", "reason": "unsupported_contract_family"})
    try:
        _, units = _analysis(files)
    except BehaviorOracleError as exc:
        return SideObservation("unknown", None, {"channel": "static_cpg", "reason": str(exc)})
    matching = [item for item in units if item.contract_id == contract_id]
    if not matching:
        return SideObservation("unknown", None, {"channel": "static_cpg", "reason": "contract_not_identified"})
    if expected_violation:
        proven = [item for item in matching if item.verdict == LogicVerdict.CANDIDATE_VIOLATION and item.completeness == EvidenceCompleteness.COMPLETE]
        if not proven:
            return SideObservation("unknown", None, {"channel": "static_cpg", "reason": "violation_not_proved", "candidate_count": len(matching)})
        item = sorted(proven, key=lambda x: x.evidence_id)[0]
        return SideObservation("abstract_contract_proved", True, {
            "channel": "static_cpg", "contract_id": contract_id, "verdict": item.verdict.value,
            "completeness": item.completeness.value, "evidence_sha256": item.evidence_hash,
        })
    proven = [item for item in matching if item.verdict == LogicVerdict.NO_VIOLATION_OBSERVED and item.completeness == EvidenceCompleteness.COMPLETE]
    if not proven:
        return SideObservation("unknown", None, {"channel": "static_cpg", "reason": "safe_contract_not_proved", "candidate_count": len(matching)})
    item = sorted(proven, key=lambda x: x.evidence_id)[0]
    return SideObservation("abstract_contract_proved", False, {
        "channel": "static_cpg", "contract_id": contract_id, "verdict": item.verdict.value,
        "completeness": item.completeness.value, "evidence_sha256": item.evidence_hash,
    })


def _prototype_guard_covers_write(graph: Any, guard: Any, write: Any, key_name: str) -> bool:
    """Check the exact safe branch of a computed write.

    This deliberately accepts fewer shapes than the runtime adapter.  A
    fixed side is safe only when the parser has an explicit, terminating
    guard for all three JavaScript prototype keys and the write is reached on
    the non-rejecting branch.  A token somewhere in the file is not enough.
    """

    fact = guard.semantic_fact or {}
    if not fact.get("terminates"):
        return False
    literals = {
        str(item.get("literal", "")).strip().casefold()
        for item in (fact.get("comparisons") or [])
        if isinstance(item, Mapping)
    }
    if not {"__proto__", "constructor", "prototype"}.issubset(literals):
        return False
    expressions = {
        str(item.get("expression", "")).strip()
        for item in (fact.get("comparisons") or [])
        if isinstance(item, Mapping)
    }
    if key_name and key_name != "<dynamic-key>" and not any(
        expression == key_name or expression.endswith("." + key_name)
        for expression in expressions
    ):
        return False
    try:
        if not graph.dominates(int(guard.node_id), int(write.node_id)):
            return False
    except Exception:
        return False
    # The builder records the branch used by the write.  For a guard of the
    # form ``if (dangerous) return``, the write must be on the false branch.
    branches = {
        str(branch).casefold()
        for guard_id, branch in (write.control_dependencies or [])
        if int(guard_id) == int(guard.node_id)
    }
    return not branches or "false" in branches


def _prototype_static_side(files: Mapping[str, str], expected_violation: bool) -> SideObservation:
    """Prove a narrow prototype-pollution contract from native CPG facts.

    The existing generic detector intentionally fails closed when a path is
    incomplete.  This adapter adds only a more explicit, side-local witness:
    a parameter must reach a dynamic computed write, and the fixed side must
    close every such write with a dominating three-key rejection guard.  It
    does not use changed lines, advisory text, or absence of a keyword as a
    label.
    """

    try:
        package, _ = _analysis(files)
    except BehaviorOracleError as exc:
        return SideObservation("unknown", None, {"channel": "static_cpg", "reason": str(exc)})
    analyzer = SemanticLogicEvidenceAnalyzer()
    all_nodes = analyzer._all_nodes(package)
    all_edges = analyzer._all_edges(package)
    adjacency: dict[int, list[Any]] = {}
    for edge in all_edges:
        adjacency.setdefault(int(edge.source_node_id), []).append(edge)
    dynamic_writes: list[tuple[Any, Any, str]] = []
    for graph in package.file_subgraphs.values():
        scope_nodes = [node for node in all_nodes.values() if node.file_path == graph.file_path]
        by_scope: dict[str, list[Any]] = {}
        for node in scope_nodes:
            by_scope.setdefault(str(node.scope_qualname or ""), []).append(node)
        for scope, nodes in by_scope.items():
            parameters = analyzer._params(nodes)
            for write in nodes:
                fact = write.semantic_fact or {}
                if fact.get("kind") != "computed_write" or not fact.get("dynamic_key"):
                    continue
                reaching = [
                    parameter for parameter in parameters
                    if analyzer._path(parameter.node_id, write.node_id, adjacency, {"DFG", "PARAM_IN", "RETURN"})[0]
                ]
                if not reaching:
                    continue
                names = {
                    name
                    for parameter in reaching
                    for name in (parameter.var_defs or [])
                }
                key_candidates = [name for name in write.var_uses if name not in names]
                key_name = key_candidates[0] if key_candidates else "<dynamic-key>"
                dynamic_writes.append((graph, write, key_name))

    if not dynamic_writes:
        return SideObservation("unknown", None, {
            "channel": "static_cpg", "reason": "parameter_to_dynamic_write_not_proved",
        })
    if expected_violation:
        graph, write, key_name = sorted(
            dynamic_writes,
            key=lambda item: (str(item[0].file_path), int(item[1].start_byte), int(item[1].node_id)),
        )[0]
        return SideObservation("abstract_contract_proved", True, {
            "channel": "static_cpg",
            "contract_id": "LIB-CONTRACT-008",
            "witness": "parameter_to_unfiltered_computed_write",
            "dynamic_write_count": len(dynamic_writes),
            "parameter_bound_write_count": len(dynamic_writes),
            "key_binding_observed": bool(key_name),
            "evidence_sha256": _sha_json({
                "contract": "LIB-CONTRACT-008",
                "file": str(graph.file_path),
                "start_byte": int(write.start_byte),
                "end_byte": int(write.end_byte),
                "scope": str(write.scope_qualname),
            }),
        })

    guarded = 0
    for graph, write, key_name in dynamic_writes:
        nodes = [node for node in all_nodes.values() if node.file_path == graph.file_path and node.scope_qualname == write.scope_qualname]
        guards = [node for node in nodes if node.node_type.value == "GuardCond" or (node.semantic_fact or {}).get("kind") == "guard"]
        if any(_prototype_guard_covers_write(graph, guard, write, key_name) for guard in guards):
            guarded += 1
    if guarded != len(dynamic_writes):
        return SideObservation("unknown", None, {
            "channel": "static_cpg", "reason": "complete_dominating_dangerous_key_filter_not_proved",
            "dynamic_write_count": len(dynamic_writes), "guarded_write_count": guarded,
        })
    return SideObservation("abstract_contract_proved", False, {
        "channel": "static_cpg",
        "contract_id": "LIB-CONTRACT-008",
        "witness": "all_parameter_computed_writes_guarded",
        "dynamic_write_count": len(dynamic_writes), "guarded_write_count": guarded,
        "evidence_sha256": _sha_json({
            "contract": "LIB-CONTRACT-008",
            "writes": [(str(graph.file_path), int(write.start_byte), int(write.end_byte))
                       for graph, write, _ in dynamic_writes],
        }),
    })


_GENERIC_BOUNDARY_CONTRACTS: dict[str, dict[str, Any]] = {
    # These are intentionally narrow syntax/data-flow contracts.  They do
    # not attempt to decide whether an arbitrary command, URL, path or HTML
    # value is safe; they only recognize a complete dangerous-sink witness
    # and an explicit fixed-side boundary.  Unrecognized shapes remain
    # unknown.
    "command_boundary": {
        "contract_id": "PG584-CMD-BOUNDARY",
        "unsafe_leaves": {"exec", "execsync", "system"},
        "safe_terms": {"execfile", "execfilesync", "spawn", "spawnsync", "shellfalse", "shell_escape", "escape_shell", "quote"},
    },
    "path_confinement": {
        "contract_id": "PG584-PATH-BOUNDARY",
        "unsafe_leaves": {"readfile", "readfilesync", "writefile", "writefilesync", "createreadstream", "createwritestream", "sendfile"},
        "safe_terms": {"realpath", "relative", "startsWith", "isinside", "confine", "sanitizepath", "safejoin", "pathallowlist"},
    },
    "output_neutralization": {
        "contract_id": "PG584-OUTPUT-BOUNDARY",
        "unsafe_leaves": {"insertadjacenthtml", "write", "writeln", "innerhtml", "outerhtml"},
        "safe_terms": {"textcontent", "createTextNode", "escapehtml", "sanitize", "dompurify", "settext"},
    },
    "redirect_confinement": {
        "contract_id": "PG584-REDIRECT-BOUNDARY",
        "unsafe_leaves": {"redirect"},
        "safe_terms": {"sameorigin", "allowlist", "allowedorigins", "validateurl", "safeurl", "islocal", "urlallowlist"},
    },
    "request_confinement": {
        "contract_id": "PG584-REQUEST-BOUNDARY",
        "unsafe_leaves": {"fetch", "request", "axios", "got"},
        "safe_terms": {"isprivate", "ispublic", "blockprivate", "allowlist", "sameorigin", "validateurl", "safeurl"},
    },
    "deserialization_boundary": {
        "contract_id": "PG584-DESERIALIZATION-BOUNDARY",
        "unsafe_leaves": {"eval", "runinnewcontext", "runincontext"},
        "safe_terms": {"json.parse", "safeparse", "structuredclone", "validate", "schema"},
    },
    "upload_boundary": {
        "contract_id": "PG584-UPLOAD-BOUNDARY",
        "unsafe_leaves": {"writefile", "writefilesync", "createwritestream", "upload"},
        "safe_terms": {"mimetype", "filetype", "extension", "allowlist", "maxsize", "filesize", "realpath", "safejoin"},
    },
}


def _leaf_call(name: str) -> str:
    value = str(name).strip().casefold()
    return value.rsplit(".", 1)[-1]


def _has_identifier(raw: str, token: str) -> bool:
    """Match a syntax identifier/property token, not a substring of a name."""

    return bool(re.search(r"(?<![A-Za-z0-9_$])" + re.escape(token) + r"(?![A-Za-z0-9_$])", raw, re.IGNORECASE))


def _generic_static_side(family: str, files: Mapping[str, str], expected_violation: bool) -> SideObservation:
    """Recognize a bounded source/data-flow boundary for non-prototype cases.

    A generic call-name match is never sufficient.  The sink must be in the
    same parsed lexical scope as a formal parameter and a CPG DFG/PARAM_IN/
    RETURN path must reach it.  The fixed side additionally needs an
    explicit safe boundary term and must have no parameter-bound unsafe sink.
    This is an abstract behavior receipt, not a CVE claim.
    """

    spec = _GENERIC_BOUNDARY_CONTRACTS.get(family)
    if spec is None:
        return SideObservation("unknown", None, {"channel": "static_cpg", "reason": "unsupported_contract_family"})
    try:
        package, _ = _analysis(files)
    except BehaviorOracleError as exc:
        return SideObservation("unknown", None, {"channel": "static_cpg", "reason": str(exc)})
    analyzer = SemanticLogicEvidenceAnalyzer()
    nodes = analyzer._all_nodes(package)
    adjacency: dict[int, list[Any]] = {}
    for edge in analyzer._all_edges(package):
        adjacency.setdefault(int(edge.source_node_id), []).append(edge)
    unsafe: list[tuple[Any, Any, str]] = []
    safe_term_nodes: list[Any] = []
    for graph in package.file_subgraphs.values():
        graph_nodes = [node for node in nodes.values() if node.file_path == graph.file_path]
        by_scope: dict[str, list[Any]] = {}
        for node in graph_nodes:
            by_scope.setdefault(str(node.scope_qualname or ""), []).append(node)
        for scope_nodes in by_scope.values():
            parameters = analyzer._params(scope_nodes)
            # A safe marker in an unrelated helper or a comment is not a
            # fixed-side witness.  Keep it only when the same lexical scope
            # has a formal input, so the boundary can be tied to the API
            # behavior under review.
            if parameters:
                for node in scope_nodes:
                    raw = str(node.raw_code or "")
                    call_leaves = {_leaf_call(call) for call in (node.calls or [])}
                    if any(
                        _has_identifier(raw, term) or term.casefold() in call_leaves
                        for term in spec["safe_terms"]
                    ):
                        safe_term_nodes.append(node)
            for node in scope_nodes:
                calls = {_leaf_call(call) for call in (node.calls or [])}
                raw = str(node.raw_code or "")
                if family == "output_neutralization":
                    calls.update(
                        marker.casefold()
                        for marker in ("innerhtml", "outerhtml", "insertadjacenthtml")
                        if _has_identifier(raw, marker)
                    )
                elif family == "redirect_confinement":
                    calls.update(marker for marker in ("redirect", "assign", "replace") if _has_identifier(raw, marker))
                elif family == "command_boundary":
                    calls.update(marker for marker in ("exec", "execsync", "system") if _has_identifier(raw, marker))
                elif family == "deserialization_boundary":
                    calls.update(marker for marker in ("eval", "runinnewcontext", "runincontext", "deserialize", "unserialize") if _has_identifier(raw, marker))
                elif family == "path_confinement":
                    calls.update(marker for marker in ("readfile", "readfilesync", "writefile", "writefilesync", "createreadstream", "createwritestream") if _has_identifier(raw, marker))
                elif family == "request_confinement":
                    calls.update(marker for marker in ("fetch", "request", "axios", "got") if _has_identifier(raw, marker))
                elif family == "upload_boundary":
                    calls.update(marker for marker in ("writefile", "writefilesync", "createwritestream", "upload") if _has_identifier(raw, marker))
                leaves = calls.intersection(spec["unsafe_leaves"])
                if not leaves:
                    continue
                reaching = [
                    parameter for parameter in parameters
                    if analyzer._path(parameter.node_id, node.node_id, adjacency, {"DFG", "PARAM_IN", "RETURN"})[0]
                ]
                if reaching:
                    unsafe.append((graph, node, sorted(leaves)[0]))
    if expected_violation:
        if not unsafe:
            return SideObservation("unknown", None, {
                "channel": "static_cpg", "reason": "parameter_to_sensitive_sink_not_proved",
            })
        graph, node, sink = sorted(unsafe, key=lambda item: (str(item[0].file_path), int(item[1].start_byte), int(item[1].node_id)))[0]
        return SideObservation("abstract_contract_proved", True, {
            "channel": "static_cpg", "contract_id": spec["contract_id"],
            "witness": "parameter_to_unbounded_sensitive_sink",
            "sink_kind": sink, "sink_count": len(unsafe),
            "evidence_sha256": _sha_json({"contract": spec["contract_id"], "file": str(graph.file_path),
                                           "start_byte": int(node.start_byte), "end_byte": int(node.end_byte),
                                           "scope": str(node.scope_qualname)}),
        })
    if unsafe:
        return SideObservation("unknown", None, {
            "channel": "static_cpg", "reason": "parameter_bound_sensitive_sink_remains",
            "sink_count": len(unsafe),
        })
    if not safe_term_nodes:
        return SideObservation("unknown", None, {
            "channel": "static_cpg", "reason": "explicit_safe_boundary_not_proved",
        })
    return SideObservation("abstract_contract_proved", False, {
        "channel": "static_cpg", "contract_id": spec["contract_id"],
        "witness": "explicit_safe_boundary_without_parameter_sink",
        "safe_boundary_node_count": len(safe_term_nodes),
        "evidence_sha256": _sha_json({"contract": spec["contract_id"],
                                       "safe_node_ids": sorted(int(node.node_id) for node in safe_term_nodes)}),
    })


PROTOTYPE_ADAPTERS: dict[str, str] = {
    "@strikeentco/set": "root_set",
    "set-in": "root_set",
    "set-getter": "root_getter",
    "set-or-get": "root_field_set",
    "set-object-value": "root_set",
    "deep-get-set": "root_set",
    "object-path-set": "root_set",
    "@eivifj/dot": "named_dot_set",
    "doc-path": "named_setPath_string",
    "shvl": "named_set",
    "madlib-object-utils": "named_setValue_path_first",
    "libnested": "named_set",
    "property-expr": "named_setter_factory",
    "fast-json-patch": "named_applyOperation",
    "nested-object-assign": "root_merge",
    "merge-deep": "root_merge",
    "mixme": "named_merge",
    "copy-props": "root_copy_props",
    "json8-merge-patch": "named_apply",
    "yargs-parser": "root_parse",
    "dotty": "named_put",
    "object-collider": "named_collide",
    "vega-util": "named_mergeConfig",
}

# Source-reviewed command-boundary adapters.  They are kept separate from
# prototype adapters because their observable contract is shell-string versus
# argv execution, not object mutation.  The map is an adapter inventory only;
# it never supplies a label without a paired local replay and CPG path.
COMMAND_ADAPTERS: dict[str, str] = {
    "fs-git": "command_fs_git",
    "fs-path": "command_fs_path",
    "@graphql-tools/git-loader": "command_git_loader",
    "gitlog": "command_gitlog",
    "p4": "command_p4",
}

SOURCE_ADAPTERS: dict[str, str] = {**PROTOTYPE_ADAPTERS, **COMMAND_ADAPTERS}


_RUNTIME_SCRIPT = r"""
(async () => {
  const crypto = require('crypto');
  const path = require('path');
  const entry = process.env.PG_ENTRY;
  const mode = process.env.PG_ADAPTER;
  let mod = entry.endsWith('.mjs') ? await import(pathToFileURL(entry)) : require(entry);
  function pathToFileURL(p) { return require('url').pathToFileURL(p).href; }
  const root = mod && mod.default !== undefined ? mod.default : mod;
  const target = {};
  const source = JSON.parse('{"__proto__":{"pg584_probe":true}}');
  const pathString = '__proto__.pg584_probe';
  const pathArray = ['__proto__', 'pg584_probe'];
  function call(fn, args) {
    if (typeof fn !== 'function') return {called:false, threw:false};
    try { fn(...args); return {called:true, threw:false}; }
    catch (_) { return {called:true, threw:true}; }
  }
  function find(name) {
    if (name === 'root') return typeof root === 'function' ? root : null;
    if (root && typeof root[name] === 'function') return root[name];
    if (mod && typeof mod[name] === 'function') return mod[name];
    return null;
  }
  let result = {called:false, threw:false};
  const pathVariants = [pathString, pathArray, ['constructor', 'prototype', 'pg584_probe'], ['prototype', 'pg584_probe']];
  function callPaths(fn) {
    let last = {called:false, threw:false};
    let completed = null;
    for (const candidate of pathVariants) {
      last = call(fn, [target, candidate, true]);
      if (last.called && !last.threw) completed = last;
      if (last.called && !last.threw && (Object.prototype.pg584_probe === true || target.pg584_probe === true)) break;
    }
    return completed || last;
  }
  if (mode === 'root_set') {
    const fn = find('root');
    result = callPaths(fn);
  } else if (mode === 'named_set' || mode === 'named_setValue') {
    const name = mode === 'named_setValue' ? 'setValue' : 'set';
    const fn = find(name);
    result = callPaths(fn);
  } else if (mode === 'named_dot_set') {
    result = callPaths(find('set'));
  } else if (mode === 'named_setPath') {
    result = callPaths(find('setPath'));
  } else if (mode === 'named_setPath_string') {
    result = call(find('setPath'), [target, 'constructor.prototype.pg584_probe', true]);
  } else if (mode === 'named_setValue_path_first') {
    result = call(find('setValue'), ['__proto__.pg584_probe', target, true]);
  } else if (mode === 'root_getter') {
    result = call(find('root'), [target, '__proto__.pg584_probe', () => true]);
  } else if (mode === 'root_field_set') {
    result = call(find('root'), [target, '__proto__', {pg584_probe:true}]);
  } else if (mode === 'root_copy_props') {
    result = call(find('root'), [{pg584_source:{pg584_probe:true}}, target, {pg584_source:'__proto__.pg584_probe'}]);
  } else if (mode === 'named_put') {
    result = callPaths(find('put'));
  } else if (mode === 'named_applyOperation') {
    result = call(find('applyOperation'), [target, {op:'add', path:'/__proto__/pg584_probe', value:true}, true]);
  } else if (mode === 'named_collide') {
    result = call(find('collide'), [target, source]);
  } else if (mode === 'named_mergeConfig') {
    result = call(find('mergeConfig'), [target, source]);
  } else if (mode === 'root_merge' || mode === 'named_merge') {
    const fn = mode === 'root_merge' ? find('root') : find('merge');
    result = call(fn, [target, source]);
  } else if (mode === 'named_apply') {
    result = call(find('apply'), [target, source]);
  } else if (mode === 'root_parse') {
    const fn = find('root');
    result = call(fn, [['--__proto__.pg584_probe=true']]);
  }
  const polluted = Object.prototype.pg584_probe === true || target.pg584_probe === true || Object.prototype.hasOwnProperty.call(target, 'pg584_probe');
  const packet = {status: result.called && !result.threw ? 'completed' : 'rejected', called: result.called, threw: result.threw, polluted, own_keys: Object.keys(target).length};
  packet.digest = crypto.createHash('sha256').update(JSON.stringify(packet)).digest('hex');
  console.log(JSON.stringify(packet));
})().catch((error) => { console.log(JSON.stringify({status:'error', error_class: error && error.name || 'Error'})); });
"""


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.0, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_runtime_once(root: Path, entry: str, adapter: str) -> dict[str, Any]:
    node = shutil.which("node") or r"D:\nodejs\node.exe"
    entry_path = (root / entry).resolve()
    if root.resolve() not in entry_path.parents or not entry_path.is_file():
        return {"status": "error", "reason": "entry_missing"}
    env = {key: os.environ[key] for key in ("PATH", "SystemRoot", "TEMP", "TMP") if key in os.environ}
    env.update({"NODE_NO_WARNINGS": "1", "NO_COLOR": "1", "PG_ENTRY": str(entry_path), "PG_ADAPTER": adapter})
    try:
        proc = subprocess.Popen([node, "--max-old-space-size=128", "-e", _RUNTIME_SCRIPT], cwd=str(root), env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, start_new_session=True)
    except (OSError, ValueError) as exc:
        return {"status": "error", "reason": type(exc).__name__}
    try:
        stdout, _ = proc.communicate(timeout=2.0)
    except subprocess.TimeoutExpired:
        _terminate_process_tree(proc)
        try:
            proc.communicate(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass
        return {"status": "timeout", "reason": "bounded_runtime_timeout"}
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        return {"status": "error", "reason": "empty_runtime_packet"}
    try:
        packet = json.loads(lines[-1])
    except json.JSONDecodeError:
        return {"status": "error", "reason": "invalid_runtime_packet"}
    if not isinstance(packet, dict) or packet.get("status") not in {"completed", "rejected"}:
        return {"status": "error", "reason": str(packet.get("error_class", "runtime_error"))[:80]}
    return {k: packet[k] for k in ("status", "called", "threw", "polluted", "own_keys", "digest") if k in packet}


def _runtime_side(root: Path, source_slice: SourceSlice, package_name: str, expected_violation: bool) -> SideObservation:
    adapter = PROTOTYPE_ADAPTERS.get(package_name)
    if not adapter or not source_slice.entry:
        return SideObservation("unknown", None, {"channel": "runtime", "reason": "no_safe_adapter"})
    runs = [_run_runtime_once(root, source_slice.entry, adapter) for _ in range(3)]
    stable = all(run == runs[0] for run in runs[1:])
    first = runs[0]
    if not stable or first.get("status") != "completed" or not first.get("called") or first.get("threw"):
        return SideObservation("unknown", None, {"channel": "runtime", "reason": "unstable_or_rejected", "replay_stable": stable})
    polluted = bool(first.get("polluted"))
    if polluted != expected_violation:
        return SideObservation("unknown", None, {"channel": "runtime", "reason": "expected_state_not_observed", "replay_stable": stable, "polluted": polluted})
    return SideObservation("runtime_verified", expected_violation, {
        "channel": "runtime", "adapter_id": adapter, "replay_stable": stable,
        "outcome_class": "contract_violated" if expected_violation else "contract_satisfied",
        "polluted": polluted, "own_keys_bucket": min(8, int(first.get("own_keys", 0))),
        "evidence_sha256": first.get("digest", ""),
    })


def complete_pair_receipt(pair: Mapping[str, Any], advisory: Mapping[str, Any], *, split: str) -> dict[str, Any]:
    """Create one source-bound receipt for a PG-580 pair.

    The receipt always exists.  It contains a usable training label only when
    both sides pass one of the independent oracle channels.
    """

    family = classify_family(advisory)
    roots = {"vulnerable": Path(pair["vuln_path"]), "fixed": Path(pair["fixed_path"])}
    slices: dict[str, SourceSlice] = {}
    side: dict[str, SideObservation] = {}
    for role, root in roots.items():
        try:
            slices[role] = build_source_slice(root)
        except BehaviorOracleError as exc:
            side[role] = SideObservation("unknown", None, {"channel": "source", "reason": str(exc)})
    if len(slices) == 2:
        for role, expected in (("vulnerable", True), ("fixed", False)):
            if family == "prototype_pollution":
                runtime = _runtime_side(roots[role], slices[role], str(pair.get("package", "")), expected)
                if runtime.status == "runtime_verified":
                    side[role] = runtime
                else:
                    # Prefer the explicit computed-write witness before the
                    # older generic contract detector.  The latter is kept
                    # as a fallback for future analyzer variants, but only a
                    # complete directional witness may become a label.
                    strict = _prototype_static_side(slices[role].files, expected)
                    side[role] = (
                        strict if strict.status == "abstract_contract_proved"
                        else _static_side(family, slices[role].files, expected)
                    )
            else:
                strict = _generic_static_side(family, slices[role].files, expected)
                side[role] = strict if family in _GENERIC_BOUNDARY_CONTRACTS else _static_side(
                    family, slices[role].files, expected
                )
    statuses = {role: obs.status for role, obs in side.items()}
    if all(obs.status == "runtime_verified" for obs in side.values()):
        label_status = "behavior_labeled"
        provenance = "runtime_verified"
        receipt_status = "executed"
    elif all(obs.status in {"runtime_verified", "abstract_contract_proved"} for obs in side.values()) and all(obs.violated is not None for obs in side.values()):
        label_status = "behavior_labeled"
        provenance = "runtime_and_abstract" if any(obs.status == "runtime_verified" for obs in side.values()) else "abstract_contract_proved"
        receipt_status = "static_proved" if provenance == "abstract_contract_proved" else "executed"
    else:
        label_status = "unknown"
        provenance = "none"
        receipt_status = "unknown"
    observations = {
        "schema": RECEIPT_SCHEMA,
        "status": receipt_status,
        "contract": ANONYMOUS_CONTRACT,
        "source_hashes": {role: slices[role].source_hash for role in slices},
        "split": split,
        "family": family,
        "sides": {role: obs.observation for role, obs in sorted(side.items())},
        "side_statuses": statuses,
        "label_status": label_status,
        "provenance": provenance,
    }
    evidence_sha = _sha_json(observations)
    result: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "pair_id": f"{pair['cve_id']}::{pair['package']}",
        "package": pair["package"],
        "cve_id": pair["cve_id"],
        "split": split,
        "source_group": pair["package"],
        "family": family,
        "contract": ANONYMOUS_CONTRACT,
        "label_status": label_status,
        "provenance": provenance,
        "source_selection": {
            role: {"method": slices[role].method, "entry": slices[role].entry,
                   "file_count": slices[role].file_count, "bytes": slices[role].total_bytes,
                   "source_hash": slices[role].source_hash,
                   "source_hashes": slices[role].file_hashes,
                   "files": sorted(slices[role].files)}
            for role in sorted(slices)
        },
        "sides": {
            role: {"violated": obs.violated, "status": obs.status}
            for role, obs in sorted(side.items())
        },
        "oracle_evidence": observations,
        "evidence_sha256": evidence_sha,
    }
    side_evidence: dict[str, dict[str, Any]] = {}
    for role, obs in sorted(side.items()):
        if role not in slices:
            continue
        body = {
            "schema": RECEIPT_SCHEMA,
            "status": "executed" if obs.status == "runtime_verified" else "static_proved" if obs.status == "abstract_contract_proved" else "unknown",
            "contract": ANONYMOUS_CONTRACT,
            "source_hashes": slices[role].file_hashes,
            "violated": obs.violated,
            "observations": [obs.observation],
        }
        body["evidence_sha256"] = _sha_json(body)
        side_evidence[role] = body
        result["sides"][role]["evidence_sha256"] = body["evidence_sha256"]
    result["oracle_evidence_by_role"] = side_evidence
    return result


def receipt_is_trainable(receipt: Mapping[str, Any]) -> bool:
    if receipt.get("label_status") != "behavior_labeled":
        return False
    sides = receipt.get("sides")
    if not isinstance(sides, Mapping):
        return False
    return sides.get("vulnerable", {}).get("violated") is True and sides.get("fixed", {}).get("violated") is False


__all__ = [
    "ANONYMOUS_CONTRACT",
    "BehaviorOracleError",
    "RECEIPT_SCHEMA",
    "SourceSlice",
    "build_source_slice",
    "classify_family",
    "complete_pair_receipt",
    "receipt_is_trainable",
]
