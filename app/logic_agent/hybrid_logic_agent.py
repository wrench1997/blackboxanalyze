"""PG-429-HLLR hybrid logic-localization agent.

The general agent/orchestrator may use this module to obtain a ranked set of
source locations.  It does not make a vulnerability claim by itself.  A
typed local runtime witness and an independent evaluator are required before a
candidate can be marked as a verified violation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from app.cpg_engine.global_cpg import GlobalCPGGraph, ProjectCPGBuilder
from app.cpg_engine.invocation_witness import InvocationWitness
from app.graph_aware_line_ranker import (
    GraphAwareLineRanker,
    LineEvidence,
    build_line_evidence,
    score_lines,
    top_ranked,
)


@dataclass(frozen=True)
class LogicLocation:
    file_path: str
    line_num: int
    raw_code: str
    score: float
    location_role: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "line_num": self.line_num,
            "raw_code": self.raw_code,
            "score": self.score,
            "location_role": self.location_role,
        }


@dataclass
class LogicCandidate:
    """Model proposal plus graph/runtime evidence, before typed adjudication."""

    language: str
    verdict: str = "candidate"
    library_call_observed: bool = False
    call_path: List[Dict[str, Any]] = field(default_factory=list)
    application_call_sites: List[LogicLocation] = field(default_factory=list)
    library_root_candidates: List[LogicLocation] = field(default_factory=list)
    consequence_class: str = "none"
    observed_effect: str = "none"
    evidence_sha256: str = ""
    model_name: str = "GraphAwareLineRanker"
    model_only: bool = True

    @property
    def top_application_call_site(self) -> Optional[LogicLocation]:
        return self.application_call_sites[0] if self.application_call_sites else None

    @property
    def top_library_root_candidate(self) -> Optional[LogicLocation]:
        return self.library_root_candidates[0] if self.library_root_candidates else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "verdict": self.verdict,
            "library_call_observed": self.library_call_observed,
            "call_path": list(self.call_path),
            "application_call_sites": [item.to_dict() for item in self.application_call_sites],
            "library_root_candidates": [item.to_dict() for item in self.library_root_candidates],
            "top_application_call_site": self.top_application_call_site.to_dict() if self.top_application_call_site else None,
            "top_library_root_candidate": self.top_library_root_candidate.to_dict() if self.top_library_root_candidate else None,
            "consequence_class": self.consequence_class,
            "observed_effect": self.observed_effect,
            "evidence_sha256": self.evidence_sha256,
            "model_name": self.model_name,
            "model_only": self.model_only,
        }


def _location(item: Mapping[str, Any], role: str, score_field: str) -> LogicLocation:
    return LogicLocation(
        file_path=str(item.get("file_path") or ""),
        line_num=int(item.get("line_num") or 0),
        raw_code=str(item.get("raw_code") or ""),
        score=float(item.get(score_field) or 0.0),
        location_role=role,
    )


def _call_path(graph: GlobalCPGGraph, witness: InvocationWitness, dependency_files: Set[str]) -> List[Dict[str, Any]]:
    app_names = {frame.function for frame in witness.app_frames}
    library_names = {frame.function for frame in witness.library_frames}
    result: List[Dict[str, Any]] = []
    for edge in graph.call_edges:
        caller = graph.global_nodes.get(edge.caller_node_id)
        callee = graph.global_nodes.get(edge.callee_function_node_id)
        if caller is None or callee is None:
            continue
        caller_scope = str(caller.scope_qualname or "")
        callee_scope = str(callee.scope_qualname or "")
        if caller.file_path in dependency_files or callee.file_path not in dependency_files:
            continue
        if app_names and not any(caller_scope == name or caller_scope.endswith(f".{name}") for name in app_names):
            continue
        if library_names and not any(callee_scope == name or callee_scope.endswith(f".{name}") for name in library_names):
            continue
        result.append({
            "caller_file": caller.file_path,
            "caller_line": int(caller.line_num),
            "caller_function": caller_scope,
            "call_expression": edge.call_expression,
            "callee_file": callee.file_path,
            "callee_line": int(callee.line_num),
            "callee_function": callee_scope,
            "edge_type": "CALL",
        })
    return result[:8]


class HybridLogicAgent:
    """Orchestrator-facing wrapper around CPG evidence and the learned ranker."""

    def __init__(self, model: GraphAwareLineRanker) -> None:
        self.model = model

    def analyze(
        self,
        files: Mapping[str, str],
        witness: InvocationWitness,
        *,
        dependency_files: Optional[Set[str]] = None,
        graph: Optional[GlobalCPGGraph] = None,
        top_k: int = 5,
    ) -> LogicCandidate:
        deps = {str(path).replace("\\", "/") for path in (dependency_files or set())}
        global_graph = graph or ProjectCPGBuilder().build_from_files(dict(files))
        records = build_line_evidence(files, global_graph, witness, dependency_files=deps)
        scores = score_lines(self.model, records)

        # Runtime evidence identifies the observed function, while the model
        # must rank the specific root line inside it.  This filter does not
        # use evaluator labels or the expected root line.
        library_scope_scores = [
            item for item in scores
            if str(item.get("file_path")) in deps
            and bool((item.get("evidence") or {}).get("is_observed_library_function"))
        ]
        if not library_scope_scores:
            library_scope_scores = [item for item in scores if str(item.get("file_path")) in deps]
        app_scope_scores = [
            item for item in scores
            if str(item.get("file_path")) not in deps
            and bool((item.get("evidence") or {}).get("is_observed_app_function"))
        ]
        if not app_scope_scores:
            app_scope_scores = [item for item in scores if str(item.get("file_path")) not in deps]

        root_items = sorted(library_scope_scores, key=lambda item: (-float(item.get("root_cause_score", 0.0)), str(item.get("file_path")), int(item.get("line_num", 0))))[:max(int(top_k), 1)]
        call_items = sorted(app_scope_scores, key=lambda item: (-float(item.get("call_site_score", 0.0)), str(item.get("file_path")), int(item.get("line_num", 0))))[:max(int(top_k), 1)]
        consequence = root_items[0].get("consequence_class", "none") if root_items else "none"
        if consequence == "none" and witness.observed_effect:
            consequence = witness.observed_effect

        return LogicCandidate(
            language=witness.language,
            verdict="candidate" if witness.library_call_observed else "unknown",
            library_call_observed=witness.library_call_observed,
            call_path=_call_path(global_graph, witness, deps),
            application_call_sites=[_location(item, "application_call_candidate", "call_site_score") for item in call_items],
            library_root_candidates=[_location(item, "library_root_candidate", "root_cause_score") for item in root_items],
            consequence_class=str(consequence),
            observed_effect=witness.observed_effect,
            evidence_sha256=witness.evidence_sha256,
        )


__all__ = ["HybridLogicAgent", "LogicCandidate", "LogicLocation"]
