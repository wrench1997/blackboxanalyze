"""Taint Analysis & Propagation Engine for CPG.

Propagates taint across Data Flow and Control Flow edges:
- Source Identification (Request args, form fields, headers, json)
- Taint Tracking through assignments, transformations, and call arguments
- Sanitizer & Guard Evaluation
- Sink Reachability & Vulnerability Path Extraction
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType


class TaintStatus(str, Enum):
    UNTAINTED = "untainted"
    TAINTED_RAW = "tainted_raw"
    TAINTED_DECODED = "tainted_decoded"
    SANITIZED_WHITELIST = "sanitized_whitelist"
    SANITIZED_ESCAPE = "sanitized_escape"
    SANITIZED_CANONICALIZED = "sanitized_canonicalized"
    FLAWED_FILTER = "flawed_filter"


@dataclass
class TaintPath:
    source_node: CPGNode
    sink_node: CPGNode
    intermediate_nodes: List[CPGNode]
    applied_guards: List[CPGNode]
    flaw_reasons: List[str]
    is_vulnerable: bool
    remediation_suggestion: str


class CPGTaintEngine:
    """Performs inter-procedural and intra-procedural Taint Analysis on CPGGraph."""

    def __init__(self, graph: CPGGraph) -> None:
        self.graph = graph
        self.node_taint: Dict[int, TaintStatus] = {}
        self.taint_paths: List[TaintPath] = []

    def run_analysis(self) -> List[TaintPath]:
        self._initialize_sources()
        self._propagate_taint()
        self._check_sink_vulnerabilities()
        return self.taint_paths

    def _initialize_sources(self) -> None:
        for node_id in self.graph.source_nodes:
            self.node_taint[node_id] = TaintStatus.TAINTED_RAW
            self.graph.nodes[node_id].is_tainted = True

    def _propagate_taint(self) -> None:
        """Propagates taint status along Def-Use DFG edges."""
        changed = True
        iterations = 0
        max_iters = 50

        while changed and iterations < max_iters:
            changed = False
            iterations += 1

            for node_id, node in self.graph.nodes.items():
                cur_taint = self.node_taint.get(node_id, TaintStatus.UNTAINTED)

                # Check if any incoming DFG source is tainted
                source_taints = [self.node_taint.get(src_id, TaintStatus.UNTAINTED) for src_id in node.dfg_sources]
                is_any_source_tainted = any(t in (TaintStatus.TAINTED_RAW, TaintStatus.TAINTED_DECODED, TaintStatus.FLAWED_FILTER) for t in source_taints)

                if is_any_source_tainted and cur_taint == TaintStatus.UNTAINTED:
                    # Determine new taint based on node operations
                    raw_code = node.raw_code.lower()

                    # Check for Sound Whitelist Defenses
                    if "whitelist" in raw_code or "allowed" in raw_code or "valid" in raw_code or "re.fullmatch" in raw_code:
                        self.node_taint[node_id] = TaintStatus.SANITIZED_WHITELIST
                        node.sanitizers_applied.append("whitelist_verification")
                    elif "html.escape" in raw_code or "bleach.clean" in raw_code:
                        self.node_taint[node_id] = TaintStatus.SANITIZED_ESCAPE
                        node.sanitizers_applied.append("html_escape")
                    elif "os.path.realpath" in raw_code or "os.path.abspath" in raw_code:
                        self.node_taint[node_id] = TaintStatus.SANITIZED_CANONICALIZED
                        node.sanitizers_applied.append("path_canonicalization")
                    elif "unquote" in raw_code or "normalize" in raw_code:
                        self.node_taint[node_id] = TaintStatus.TAINTED_DECODED
                        node.decoders_applied.append("decoding_normalization")
                    elif "re.sub" in raw_code or "replace" in raw_code or "in " in raw_code or "re.match" in raw_code:
                        # Flawed naive blacklist or prefix match
                        self.node_taint[node_id] = TaintStatus.FLAWED_FILTER
                        node.sanitizers_applied.append("naive_blacklist_filter")
                    else:
                        self.node_taint[node_id] = TaintStatus.TAINTED_RAW

                    node.is_tainted = True
                    changed = True

    def _check_sink_vulnerabilities(self) -> None:
        """Examines sink nodes and determines if untrusted taint reaches sensitive operations."""
        for sink_id in self.graph.sink_nodes:
            sink_node = self.graph.nodes[sink_id]

            # Trace backward to find origin sources
            path_nodes: List[CPGNode] = []
            applied_guards: List[CPGNode] = []
            visited = set()
            queue = [sink_id]

            while queue:
                curr_id = queue.pop(0)
                if curr_id in visited:
                    continue
                visited.add(curr_id)
                curr_node = self.graph.nodes.get(curr_id)
                if not curr_node:
                    continue

                path_nodes.append(curr_node)
                if curr_node.node_type == NodeType.GUARD_COND:
                    applied_guards.append(curr_node)

                for src_id in curr_node.dfg_sources:
                    if src_id not in visited:
                        queue.append(src_id)

            # Analyze vulnerability conditions
            is_vuln = False
            reasons = []
            remediation = "Enforce strict schema validation and explicit whitelisting."

            # Condition 1: Untrusted taint reaches sink without complete whitelist
            sink_taint = self.node_taint.get(sink_id, TaintStatus.UNTAINTED)
            has_flawed_filter = any(self.node_taint.get(n.node_id) == TaintStatus.FLAWED_FILTER for n in path_nodes)
            has_sound_whitelist = any(self.node_taint.get(n.node_id) in (TaintStatus.SANITIZED_WHITELIST, TaintStatus.SANITIZED_ESCAPE, TaintStatus.SANITIZED_CANONICALIZED) for n in path_nodes)
            has_decoder_after_guard = False

            # Check Desync: Guard occurs BEFORE Decoder
            guard_lines = [g.line_num for g in applied_guards]
            decoder_nodes = [n for n in path_nodes if n.node_type == NodeType.DECODER_CALL or "unquote" in n.raw_code or "normalize" in n.raw_code]
            decoder_lines = [d.line_num for d in decoder_nodes]

            if guard_lines and decoder_lines:
                if min(guard_lines) < max(decoder_lines) and not has_sound_whitelist:
                    has_decoder_after_guard = True
                    reasons.append("Sanitizer/Filter evaluated BEFORE unquote/normalization step (Decoding Desync).")

            if has_flawed_filter and not has_sound_whitelist:
                is_vuln = True
                reasons.append("Naive blacklist or non-recursive replacement used without recursive closure.")
            elif has_decoder_after_guard and not has_sound_whitelist:
                is_vuln = True
            elif (sink_node.is_tainted or sink_taint != TaintStatus.UNTAINTED) and not has_sound_whitelist:
                is_vuln = True
                reasons.append(f"Tainted user input flows into sensitive sink '{sink_node.raw_code}' without validation.")

            if is_vuln:
                # Find matching source
                src = path_nodes[-1] if path_nodes else sink_node
                self.taint_paths.append(
                    TaintPath(
                        source_node=src,
                        sink_node=sink_node,
                        intermediate_nodes=path_nodes,
                        applied_guards=applied_guards,
                        flaw_reasons=reasons,
                        is_vulnerable=True,
                        remediation_suggestion=remediation,
                    )
                )
            else:
                src = path_nodes[-1] if path_nodes else sink_node
                self.taint_paths.append(
                    TaintPath(
                        source_node=src,
                        sink_node=sink_node,
                        intermediate_nodes=path_nodes,
                        applied_guards=applied_guards,
                        flaw_reasons=[],
                        is_vulnerable=False,
                        remediation_suggestion="Code enforces sound defensive invariants.",
                    )
                )
