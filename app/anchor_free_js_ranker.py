"""Anchor-free source indexing and candidate-aware JS line ranking.

PG-431 selected a complete function using an evaluator-side defect marker.
That made the result useful as a representation smoke test, but not as an
honest package-wide localization test.  This module builds generic candidate
functions from the package source tree without reading a defect marker,
version, advisory, expected line or typed answer.

The resulting units are compact complete functions with generic paths.  The
model ranks semantic candidates; the evaluator alone maps a selected unit
back to its original source span.
"""

from __future__ import annotations

import re
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from app.cpg_engine.ast_dataflow import NodeType
from app.cpg_engine.global_cpg import GlobalCPGGraph
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.js_package_logic_lab import MODEL_APP_PATH, PackageCase
from app.semantic_js_line_ranker import (
    SEMANTIC_FEATURE_DIM,
    SEMANTIC_FEATURE_NAMES,
    FunctionSpan,
    SemanticLineEvidence,
    SemanticReachabilityRanker,
    build_semantic_line_evidence,
    function_spans,
    semantic_line_feature_tensor,
    score_semantic_lines,
    top_semantic_ranked,
)


MODEL_ENTRY_PATH = "dependency/entry.js"
_COMPUTED_WRITE_RE = re.compile(r"\[[A-Za-z_$][A-Za-z0-9_$]*\]\s*=")


def _cpg_parse_source(file_path: str, code: str) -> str:
    """Make extracted anonymous function units parseable without shifting lines.

    The anchor-free view stores a leaf function expression as a standalone
    unit. Anonymous ``function (...) { ... }`` and arrow expressions are
    valid inside a declaration but are parsed as a generic expression at the
    program root, so the CPG visitor records only a shallow call node. A
    same-line assignment wrapper gives the parser a real function scope while
    preserving every original line number and leaving the model text unchanged.
    """

    normalized = str(file_path).replace("\\", "/")
    if not normalized.startswith("dependency/unit_"):
        return str(code)
    stripped = str(code).lstrip()
    anonymous_function = bool(
        re.match(r"^(?:async\s+)?function\s*\*?\s*\(", stripped)
    )
    anonymous_arrow = bool(
        re.match(
            r"^(?:async\s+)?(?:\([^\n]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>",
            stripped,
        )
    )
    if anonymous_function or anonymous_arrow:
        return f"const __pg_unit = {code};"
    return str(code)
_PROPERTY_CALL_RE = re.compile(
    r"\b(?:assign|set|write|put|update|merge|define)[A-Za-z_$0-9]*\s*\("
)
_IMPORT_RE = re.compile(
    r"(?:require|import)\s*\(\s*['\"]([^'\"]+)['\"]\s*\)|"
    r"(?:from|import)\s*['\"]([^'\"]+)['\"]"
)
_STRING_RE = re.compile(r"(['\"])(?:\\.|(?!\1).)*\1")
_EXCLUDED_PARTS = frozenset({"test", "tests", "example", "examples", "benchmark", "benchmarks"})
MAX_CANDIDATE_FUNCTION_LINES = 512


@dataclass(frozen=True)
class AnchorFreeUnit:
    """One generic model unit and its evaluator-only source mapping."""

    model_path: str
    actual_source_path: str
    function_name: str
    start_line: int
    end_line: int
    source_line_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_path": self.model_path,
            "actual_source_path": self.actual_source_path,
            "function_name": self.function_name,
            "start_line": int(self.start_line),
            "end_line": int(self.end_line),
            "source_line_count": int(self.source_line_count),
        }


def _without_strings(line: str) -> str:
    return _STRING_RE.sub("\"\"", line)


def _generic_boundary_lines(span: FunctionSpan) -> Tuple[int, ...]:
    """Return lines with generic computed/property-write syntax only."""

    result: List[int] = []
    for offset, line in enumerate(span.body_text.splitlines(), start=0):
        code = _without_strings(line)
        if _COMPUTED_WRITE_RE.search(code) or _PROPERTY_CALL_RE.search(code):
            result.append(int(span.start_line + offset))
    return tuple(result)


def _leaf_candidate_spans(source: str) -> Tuple[FunctionSpan, ...]:
    """Select semantic functions without any evaluator root marker.

    Nested functions are retained when they own a candidate line outside a
    selected child.  This avoids dropping real helpers while preventing a
    large wrapper function from duplicating every child candidate.
    """

    spans = list(function_spans(source))
    candidates = [(span, _generic_boundary_lines(span)) for span in spans]
    selected: List[FunctionSpan] = []
    for span, candidate_lines in candidates:
        if not candidate_lines:
            continue
        # A monolithic wrapper can contain hundreds of nested functions.  It
        # is not a useful line-local context and would violate the bounded
        # function contract; the child functions remain eligible below.
        if (span.end_line - span.start_line + 1) > MAX_CANDIDATE_FUNCTION_LINES:
            continue
        nested_ranges = [
            (other.start_line, other.end_line)
            for other, other_lines in candidates
            if other is not span
            and other_lines
            and span.start_line <= other.start_line
            and other.end_line <= span.end_line
            and (other.end_line - other.start_line) < (span.end_line - span.start_line)
        ]
        if any(
            not any(start <= line <= end for start, end in nested_ranges)
            for line in candidate_lines
        ):
            selected.append(span)
        elif not nested_ranges:
            selected.append(span)
    unique: Dict[Tuple[int, int, str], FunctionSpan] = {
        (int(span.start_line), int(span.end_line), span.name): span
        for span in selected
    }
    return tuple(sorted(unique.values(), key=lambda item: (item.start_line, item.end_line, item.name)))


def _resolve_module(package_root: Path, base: Path, request: str) -> Optional[Path]:
    if not request.startswith("."):
        return None
    candidate = (base.parent / request).resolve()
    try:
        candidate.relative_to(package_root.resolve())
    except ValueError:
        return None
    options = [candidate]
    if candidate.suffix == "":
        options.extend(candidate.with_suffix(ext) for ext in (".js", ".cjs", ".mjs"))
        options.append(candidate / "index.js")
    for option in options:
        if option.is_file() and option.suffix in {".js", ".cjs", ".mjs"}:
            return option
    return None


def _source_files(package_root: Path) -> Tuple[Tuple[Path, str], ...]:
    """Enumerate the package entry graph, never using defect metadata.

    A package may ship development-only source copies beside its published
    entry.  Following ``package.json``'s main/module entry and static relative
    imports keeps the model view tied to the production module graph without
    selecting a file from the evaluator's root marker.
    """

    metadata_path = package_root / "package.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"package metadata is unreadable: {metadata_path}") from exc
    entry_candidates = [metadata.get("main"), metadata.get("module"), "index.js"]
    entry: Optional[Path] = None
    for raw in entry_candidates:
        if not isinstance(raw, str) or not raw:
            continue
        entry = _resolve_module(package_root, package_root / "package.json", raw) or (package_root / raw)
        if entry.is_file():
            break
        entry = None
    if entry is None:
        raise ValueError(f"package entry is not a local JS file: {package_root}")
    queue: List[Path] = [entry.resolve()]
    seen: Set[Path] = set()
    result: List[Tuple[Path, str]] = []
    while queue:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        try:
            path.relative_to(package_root.resolve())
            relative_parts = {part.casefold() for part in path.relative_to(package_root).parts}
        except ValueError:
            continue
        if relative_parts & _EXCLUDED_PARTS:
            continue
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        result.append((path, source))
        for match in _IMPORT_RE.finditer(source):
            request = match.group(1) or match.group(2)
            resolved = _resolve_module(package_root, path, request)
            if resolved is not None and resolved not in seen:
                queue.append(resolved)
    return tuple(sorted(result, key=lambda item: str(item[0])))


def build_anchor_free_model_files(case: PackageCase) -> Tuple[Dict[str, str], Tuple[AnchorFreeUnit, ...]]:
    """Build generic complete-function units from the whole package tree."""

    files: Dict[str, str] = {
        MODEL_APP_PATH: case.app_code,
        MODEL_ENTRY_PATH: "module.exports = {};\n",
    }
    units: List[AnchorFreeUnit] = []
    unit_index = 0
    for actual_path, source in _source_files(case.runtime_source_root):
        for span in _leaf_candidate_spans(source):
            model_path = f"dependency/unit_{unit_index:04d}.js"
            files[model_path] = span.body_text + "\n"
            units.append(
                AnchorFreeUnit(
                    model_path=model_path,
                    actual_source_path=str(actual_path).replace("\\", "/"),
                    function_name=span.name,
                    start_line=int(span.start_line),
                    end_line=int(span.end_line),
                    source_line_count=len(source.splitlines()),
                )
            )
            unit_index += 1
    if not units:
        raise ValueError(f"no generic semantic candidate functions found for {case.case_id}")
    return files, tuple(units)


def zero_absolute_line_feature(features: Tensor) -> Tensor:
    """Remove the absolute source-line shortcut while keeping output mapping."""

    result = features.clone()
    absolute_index = len(SEMANTIC_FEATURE_NAMES) + 6
    if result.shape[-1] <= absolute_index:
        raise ValueError("semantic feature contract is shorter than expected")
    result[..., absolute_index] = 0.0
    return result


def root_unit_for_case(case: PackageCase, units: Sequence[AnchorFreeUnit]) -> Tuple[Optional[str], Optional[int]]:
    """Evaluator-only mapping from source contract line to a generic unit."""

    if case.expected_root_line is None:
        return None, None
    expected_source = str(case.spec.source_path(case.version).resolve()).replace("\\", "/")
    matches = [
        unit for unit in units
        if unit.actual_source_path == expected_source
        and unit.start_line <= int(case.expected_root_line) <= unit.end_line
    ]
    if not matches:
        return None, None
    unit = min(matches, key=lambda item: (item.end_line - item.start_line, item.start_line))
    return unit.model_path, int(case.expected_root_line) - int(unit.start_line) + 1


@dataclass(frozen=True)
class AnchorFreePreparedCase:
    case: PackageCase
    model_files: Mapping[str, str]
    units: Tuple[AnchorFreeUnit, ...]
    execution: Any
    graph: GlobalCPGGraph
    records: Tuple[SemanticLineEvidence, ...]
    features: Tensor
    root_labels: Tensor
    call_labels: Tensor
    root_unit_path: Optional[str]
    root_local_line: Optional[int]


def build_anchor_free_graph(model_files: Mapping[str, str]) -> GlobalCPGGraph:
    """Build local JS CPGs without the quadratic legacy global resolver.

    PG-432 ranks isolated complete functions.  A global call-edge resolver is
    not needed to establish line-local syntax/CFG/DFG evidence and becomes
    disproportionately expensive for a monolithic bundle's many candidate
    units.  We therefore preserve every native subgraph and explicitly leave
    ``call_edges`` empty rather than fabricating cross-file reachability.
    """

    graph = GlobalCPGGraph()
    next_node_id = 0
    for file_path, code in sorted(model_files.items()):
        normalized = str(file_path).replace("\\", "/")
        if normalized.endswith((".js", ".jsx", ".ts", ".tsx")):
            language = "typescript" if normalized.endswith((".ts", ".tsx")) else "javascript"
            builder = JavaScriptCPGBuilder(
                _cpg_parse_source(normalized, code),
                file_path=normalized,
                language=language,
                start_node_id=next_node_id,
            )
        else:
            continue
        subgraph = builder.build()
        next_node_id = int(builder._node_id_counter)
        graph.file_subgraphs[normalized] = subgraph
        for node_id, node in subgraph.nodes.items():
            graph.global_nodes[node_id] = node
            if node.node_type == NodeType.SOURCE_INPUT or node.is_tainted:
                graph.source_nodes.append(node_id)
            elif node.node_type == NodeType.SINK_OPERATION:
                graph.sink_nodes.append(node_id)
            elif node.node_type == NodeType.GUARD_COND:
                graph.guard_nodes.append(node_id)
            elif node.node_type == NodeType.LOCK_CONTEXT:
                graph.lock_nodes.append(node_id)
        module_prefix = normalized.rsplit(".", 1)[0].replace("/", ".")
        for function_name, function_id in subgraph.function_nodes.items():
            graph.global_functions[f"{module_prefix}.{function_name}"] = function_id
            graph.global_functions[function_name] = function_id
        for class_name, class_id in subgraph.class_nodes.items():
            graph.global_classes[f"{module_prefix}.{class_name}"] = class_id
    return graph


def prepare_anchor_free_case(case: PackageCase) -> AnchorFreePreparedCase:
    model_files, units = build_anchor_free_model_files(case)
    from app.js_package_logic_lab import execute_package

    execution = execute_package(case)
    graph = build_anchor_free_graph(model_files)
    dependency_files = {path for path in model_files if path.startswith("dependency/unit_")}
    records = tuple(build_semantic_line_evidence(
        model_files,
        graph,
        execution.witness,
        dependency_files=dependency_files,
    ))
    if not records:
        raise RuntimeError(f"PG-432 produced no semantic records for {case.case_id}")
    features = zero_absolute_line_feature(torch.stack([
        semantic_line_feature_tensor(record)
        for record in records
    ]))
    root_unit_path, root_local_line = root_unit_for_case(case, units)
    root_labels = torch.tensor([
        float(
            root_unit_path is not None
            and root_local_line is not None
            and record.file_path == root_unit_path
            and record.line_num == int(root_local_line)
        )
        for record in records
    ], dtype=torch.float32)
    call_line = case.expected_call_line
    call_labels = torch.tensor([
        float(record.file_path == MODEL_APP_PATH and call_line is not None and record.line_num == int(call_line))
        for record in records
    ], dtype=torch.float32)
    return AnchorFreePreparedCase(
        case=case,
        model_files=model_files,
        units=units,
        execution=execution,
        graph=graph,
        records=records,
        features=features,
        root_labels=root_labels,
        call_labels=call_labels,
        root_unit_path=root_unit_path,
        root_local_line=root_local_line,
    )


def _group_pair_loss(scores: Tensor, labels: Tensor) -> Tensor:
    positives = scores[labels > 0.5]
    negatives = scores[labels <= 0.5]
    if positives.numel() == 0 or negatives.numel() == 0:
        return scores.new_zeros(())
    return F.softplus(1.0 - positives.mean() + negatives.max())


def train_anchor_free_ranker(
    groups: Sequence[Tuple[Tensor, Tensor, Tensor]],
    *,
    seed: int,
    epochs: int = 120,
    learning_rate: float = 2e-3,
    device: Optional[torch.device] = None,
) -> Tuple[SemanticReachabilityRanker, List[float]]:
    """Train the existing two-slot ranker with candidate-aware listwise loss."""

    if not groups:
        raise ValueError("PG-432 requires at least one training group")
    torch.manual_seed(int(seed))
    target_device = device or groups[0][0].device
    model = SemanticReachabilityRanker(feature_dim=SEMANTIC_FEATURE_DIM).to(target_device)
    prepared = [(x.to(target_device), root.to(target_device).float(), call.to(target_device).float()) for x, root, call in groups]
    root_labels = torch.cat([
        root[(x[:, 0] > 0.5) & (x[:, 12] > 0.5)]
        for x, root, _call in prepared
        if bool(((x[:, 0] > 0.5) & (x[:, 12] > 0.5)).any())
    ])
    call_labels = torch.cat([
        call[x[:, 1] > 0.5]
        for x, _root, call in prepared
        if bool((x[:, 1] > 0.5).any())
    ])
    pos_root = max(float((root_labels > 0.5).sum().item()), 1.0)
    neg_root = max(float((root_labels <= 0.5).sum().item()), 1.0)
    pos_call = max(float((call_labels > 0.5).sum().item()), 1.0)
    neg_call = max(float((call_labels <= 0.5).sum().item()), 1.0)
    root_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg_root / pos_root], device=target_device))
    call_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg_call / pos_call], device=target_device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    history: List[float] = []
    for _epoch in range(max(int(epochs), 1)):
        root_logits: List[Tensor] = []
        root_targets: List[Tensor] = []
        call_logits: List[Tensor] = []
        call_targets: List[Tensor] = []
        listwise_losses: List[Tensor] = []
        pair_losses: List[Tensor] = []
        for features, root, call in prepared:
            output = model(features)
            dependency = features[:, 0] > 0.5
            candidate = features[:, 12] > 0.5
            application = features[:, 1] > 0.5
            candidate_mask = dependency & candidate
            if bool(candidate_mask.any()):
                candidate_scores = output["root_cause_logit"][candidate_mask]
                candidate_labels = root[candidate_mask]
                root_logits.append(candidate_scores)
                root_targets.append(candidate_labels)
                if bool((candidate_labels > 0.5).any()):
                    listwise_losses.append(-F.log_softmax(candidate_scores, dim=0)[candidate_labels > 0.5].mean())
                    pair_losses.append(_group_pair_loss(candidate_scores, candidate_labels))
            if bool(application.any()):
                call_logits.append(output["call_site_logit"][application])
                call_targets.append(call[application])
        root_loss = root_bce(torch.cat(root_logits), torch.cat(root_targets)) if root_logits else features.new_zeros(())
        call_loss = call_bce(torch.cat(call_logits), torch.cat(call_targets)) if call_logits else features.new_zeros(())
        listwise = torch.stack(listwise_losses).mean() if listwise_losses else root_loss.new_zeros(())
        pairwise = torch.stack(pair_losses).mean() if pair_losses else root_loss.new_zeros(())
        loss = root_loss + 0.35 * call_loss + 0.9 * listwise + 0.65 * pairwise
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.detach().item()))
    return model, history


def unit_lookup(units: Sequence[AnchorFreeUnit]) -> Dict[str, AnchorFreeUnit]:
    return {unit.model_path: unit for unit in units}


def map_unit_location(item: Optional[Mapping[str, Any]], units: Sequence[AnchorFreeUnit]) -> Optional[Dict[str, Any]]:
    if not item:
        return None
    result = dict(item)
    unit = unit_lookup(units).get(str(result.get("file_path")))
    if unit is not None:
        local_line = int(result.get("line_num", 0))
        result["actual_source_file"] = unit.actual_source_path
        result["actual_source_line"] = int(unit.start_line) + local_line - 1
        result["function_span"] = unit.to_dict()
    return result


__all__ = [
    "AnchorFreePreparedCase",
    "AnchorFreeUnit",
    "build_anchor_free_graph",
    "build_anchor_free_model_files",
    "map_unit_location",
    "prepare_anchor_free_case",
    "root_unit_for_case",
    "train_anchor_free_ranker",
    "zero_absolute_line_feature",
]
