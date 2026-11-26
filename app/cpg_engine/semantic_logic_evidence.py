"""Evidence-first logic diagnosis for JavaScript/TypeScript libraries.

This module is the boundary between source analysis and a later learned
decision layer.  It does not label a changed line as a root cause.  Instead it
builds a small, directed evidence unit containing:

* a contract/invariant to check;
* parser-owned input, guard and effect nodes;
* real CFG/DFG/CALL/PARAM_IN paths between those nodes;
* exact source pointers for audit and navigation; and
* an explicit ``candidate_violation`` or ``insufficient_evidence`` decision.

The model-facing projection intentionally removes file names, line numbers,
node IDs, source text, package metadata and evaluator answers.  The audit
projection retains exact byte spans so a researcher can inspect the code after
the decision.  A candidate is never a confirmed vulnerability: a bounded
behavioral oracle is still required to establish the stated consequence.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from app.cpg_engine.ast_dataflow import CPGEdge, CPGGraph, CPGNode, NodeType
from app.cpg_engine.javascript_package import InterModuleCallEdge, JavaScriptPackageGraph


EVIDENCE_SCHEMA = "semantic-logic-evidence-v1"
MODEL_SCHEMA = "semantic-logic-model-input-v2"


class LogicVerdict(str, Enum):
    """Source-only status; neither candidate nor clean means a CVE claim."""

    CANDIDATE_VIOLATION = "candidate_violation"
    NO_VIOLATION_OBSERVED = "no_violation_observed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NOT_APPLICABLE = "not_applicable"


class EvidenceCompleteness(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    OPAQUE = "opaque"


@dataclass(frozen=True)
class SourcePointer:
    """Exact parser coordinates; never inferred from a diff or nearby lines."""

    node_id: int
    file_path: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    ast_type: str
    scope_qualname: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": int(self.node_id),
            "file_path": self.file_path,
            "start_line": int(self.start_line),
            "end_line": int(self.end_line),
            "start_byte": int(self.start_byte),
            "end_byte": int(self.end_byte),
            "ast_type": self.ast_type,
            "scope_qualname": self.scope_qualname,
        }


@dataclass(frozen=True)
class EvidenceRelation:
    """One directed relation in the proof/navigation path."""

    source_node_id: int
    target_node_id: int
    relation: str
    variable: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_node_id": int(self.source_node_id),
            "target_node_id": int(self.target_node_id),
            "relation": self.relation,
            "variable": self.variable,
        }


def _json_ready(value: Any) -> Any:
    """Canonicalise parser facts without serialising arbitrary AST objects."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _json_ready(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _sha256(value: Any) -> str:
    body = json.dumps(_json_ready(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _leaf(call_name: str) -> str:
    return str(call_name or "").strip().split(".")[-1].lower()


def _full_call_set(node: CPGNode) -> Set[str]:
    return {str(value).strip().lower() for value in node.calls if str(value).strip()}


def _has_call(node: CPGNode, names: Set[str]) -> bool:
    calls = _full_call_set(node)
    return any(call in names or _leaf(call) in names for call in calls)


def _node_scope_key(node: CPGNode) -> Tuple[str, str]:
    return (str(node.file_path).replace("\\", "/"), str(node.scope_qualname or node.scope_id or ""))


def _normalise_relation(value: str) -> str:
    return str(value or "").strip().upper()


@dataclass
class SemanticEvidenceUnit:
    """A complete audit unit for one invariant and one executable region."""

    evidence_id: str
    contract_id: str
    invariant_key: str
    invariant: str
    verdict: LogicVerdict
    completeness: EvidenceCompleteness
    node_roles: Dict[int, str]
    source_pointers: List[SourcePointer]
    relations: List[EvidenceRelation]
    facts: Dict[str, Any]
    consequence_hypothesis: str
    missing_evidence: List[str] = field(default_factory=list)
    behavior_oracle_status: str = "not_run"
    evidence_hash: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_hash:
            self.evidence_hash = _sha256(self.audit_dict(include_hash=False))

    def audit_dict(self, *, include_hash: bool = True) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "schema_version": EVIDENCE_SCHEMA,
            "evidence_id": self.evidence_id,
            "contract_id": self.contract_id,
            "invariant_key": self.invariant_key,
            "invariant": self.invariant,
            "verdict": self.verdict.value,
            "completeness": self.completeness.value,
            "node_roles": {str(k): v for k, v in sorted(self.node_roles.items())},
            "source_pointers": [pointer.to_dict() for pointer in self.source_pointers],
            "relations": [relation.to_dict() for relation in self.relations],
            "facts": _json_ready(self.facts),
            "consequence_hypothesis": self.consequence_hypothesis,
            "missing_evidence": sorted(set(self.missing_evidence)),
            "behavior_oracle_status": self.behavior_oracle_status,
        }
        if include_hash:
            body["evidence_hash"] = self.evidence_hash
        return body

    def model_projection(self) -> Dict[str, Any]:
        """Return anonymous bounded input for the learned decision layer.

        The verdict, evidence hash, source pointers, coordinates and node IDs
        are deliberately absent.  Roles are translated to stable semantic
        labels so this projection cannot train on a changed-line answer.
        """

        role_by_id = {int(node_id): role for node_id, role in self.node_roles.items()}
        # Local indices preserve topology without leaking parser/global IDs.
        local_ids = {p.node_id: i for i, p in enumerate(self.source_pointers)}
        bindings = {v: i for i, v in enumerate(dict.fromkeys(
            r.variable for r in self.relations if r.variable is not None))}
        nodes = []
        for pointer in self.source_pointers:
            role = role_by_id.get(int(pointer.node_id), "path_context")
            nodes.append({
                "index": local_ids[pointer.node_id],
                "role": role,
                "ast_type": pointer.ast_type,
                "scope_depth": len([part for part in pointer.scope_qualname.split(".") if part]),
            })
        relations = []
        for relation in self.relations:
            relations.append({
                "source": local_ids[relation.source_node_id],
                "target": local_ids[relation.target_node_id],
                "binding": bindings.get(relation.variable),
                "from_role": role_by_id.get(int(relation.source_node_id), "path_context"),
                "to_role": role_by_id.get(int(relation.target_node_id), "path_context"),
                "relation": _normalise_relation(relation.relation),
                "has_variable_binding": relation.variable is not None,
            })
        relations.sort(key=lambda item: (item["from_role"], item["to_role"], item["relation"], item["has_variable_binding"]))
        return {
            "schema_version": MODEL_SCHEMA,
            "nodes": nodes,
            "relations": relations,
            "facts": {k: v for k, v in _json_ready(self.facts).items()
                      if isinstance(v, (bool, int, float)) or v is None},
        }


@dataclass
class SemanticLogicAuditReport:
    """Package-level result with separate audit and model-facing views."""

    schema_version: str
    source_only: bool
    behavior_oracle_required: bool
    source_file_hashes: Dict[str, str]
    opaque_constructs: List[str]
    diagnoses: List[SemanticEvidenceUnit]

    def to_dict(self) -> Dict[str, Any]:
        counts: Dict[str, int] = defaultdict(int)
        for item in self.diagnoses:
            counts[item.verdict.value] += 1
        return {
            "schema_version": self.schema_version,
            "source_only": bool(self.source_only),
            "behavior_oracle_required": bool(self.behavior_oracle_required),
            "source_file_hashes": dict(sorted(self.source_file_hashes.items())),
            "opaque_constructs": list(self.opaque_constructs),
            "counts": dict(sorted(counts.items())),
            "diagnoses": [item.audit_dict() for item in self.diagnoses],
            "model_inputs": [item.model_projection() for item in self.diagnoses],
            "promotion": {
                "training_promotion_allowed": False,
                "memory_promotion_allowed": False,
                "payload_catalog_promotion_allowed": False,
                "vulnerability_claim_allowed": False,
            },
        }


class SemanticLogicEvidenceAnalyzer:
    """Extracts source-grounded logic evidence from a package CPG.

    The implementation intentionally covers a small set of high-value
    structural contracts first.  Unsupported or opaque semantics become
    ``insufficient_evidence``; they are not converted into a positive label.
    """

    _NORMALIZERS = {
        "decodeuri", "decodeuricomponent", "normalize", "normalise",
        "canonicalize", "canonicalise", "realpath", "resolve",
    }
    _FILE_SINKS = {
        "readfile", "readfilesync", "createreadstream", "open", "sendfile",
    }
    _EXEC_SINKS = {"eval", "exec", "spawn", "fork", "query", "execute"}
    _ALLOC_SINKS = {"alloc", "allocate", "arraybuffer", "buffer"}
    _CACHE_GET = {"get", "has", "getorinsert"}
    _CACHE_SET = {"set", "put", "store", "memoize"}
    _SECURITY_PARAM_WORDS = {"user", "role", "tenant", "auth", "token", "context", "principal", "options", "opts", "config"}
    _DANGEROUS_KEYS = {"__proto__", "constructor", "prototype"}

    def __init__(self, *, max_path_hops: int = 16) -> None:
        if int(max_path_hops) < 1:
            raise ValueError("max_path_hops must be positive")
        self.max_path_hops = int(max_path_hops)

    @classmethod
    def analyze_files(cls, files: Mapping[str, str]) -> SemanticLogicAuditReport:
        package = JavaScriptPackageGraph.build_from_files(dict(files))
        return cls().analyze(package)

    def analyze(self, package: JavaScriptPackageGraph) -> SemanticLogicAuditReport:
        nodes = self._all_nodes(package)
        edges = self._all_edges(package)
        adjacency = self._adjacency(edges)
        by_scope: Dict[Tuple[str, str], List[CPGNode]] = defaultdict(list)
        for node in nodes.values():
            by_scope[_node_scope_key(node)].append(node)
        for group in by_scope.values():
            group.sort(key=lambda item: (int(item.start_byte), int(item.node_id)))

        allowed_scopes = self._reachable_public_scopes(package, nodes, adjacency)
        diagnoses: List[SemanticEvidenceUnit] = []
        for scope_key, scope_nodes in sorted(by_scope.items()):
            if allowed_scopes and scope_key not in allowed_scopes:
                continue
            graph = package.file_subgraphs.get(scope_key[0])
            if graph is None:
                continue
            diagnoses.extend(self._validation_units(package, graph, scope_nodes, nodes, adjacency))
            diagnoses.extend(self._object_merge_units(package, graph, scope_nodes, nodes, adjacency))
            diagnoses.extend(self._cache_units(package, graph, scope_nodes, nodes, adjacency))
            diagnoses.extend(self._state_units(package, graph, scope_nodes, nodes, adjacency))
            diagnoses.extend(self._numeric_units(package, graph, scope_nodes, nodes, adjacency))
            diagnoses.extend(self._options_units(package, graph, scope_nodes, nodes, adjacency))
            diagnoses.extend(self._async_units(package, graph, scope_nodes, nodes, adjacency))

        # Stable ordering makes hashes/reports reproducible across processes.
        diagnoses.sort(key=lambda item: (item.contract_id, item.evidence_id))
        source_hashes = {
            path: hashlib.sha256(code.encode("utf-8")).hexdigest()
            for path, code in sorted(package.file_raw_codes.items())
        }
        return SemanticLogicAuditReport(
            schema_version=EVIDENCE_SCHEMA,
            source_only=True,
            behavior_oracle_required=True,
            source_file_hashes=source_hashes,
            opaque_constructs=list(package.dynamic_construct_details),
            diagnoses=diagnoses,
        )

    # ---------- graph and pointer utilities ----------

    @staticmethod
    def _all_nodes(package: JavaScriptPackageGraph) -> Dict[int, CPGNode]:
        result: Dict[int, CPGNode] = {}
        for graph in package.file_subgraphs.values():
            result.update(graph.nodes)
        return result

    @staticmethod
    def _all_edges(package: JavaScriptPackageGraph) -> List[EvidenceRelation]:
        result: List[EvidenceRelation] = []
        seen: Set[Tuple[int, int, str, Optional[str]]] = set()

        def add(source: int, target: int, relation: str, variable: Optional[str] = None) -> None:
            key = (int(source), int(target), _normalise_relation(relation), variable)
            if key in seen:
                return
            seen.add(key)
            result.append(EvidenceRelation(*key))

        for graph in package.file_subgraphs.values():
            for edge in graph.edges:
                add(edge.source_id, edge.target_id, edge.edge_type, edge.variable)
            for node in graph.nodes.values():
                for guard_id, branch in node.control_dependencies:
                    branch_name = str(branch).upper()
                    add(int(guard_id), node.node_id, f"CONTROL_{branch_name}")

        for edge in package.cross_module_dfg_edges:
            add(edge.source_id, edge.target_id, edge.edge_type, edge.variable)
        for edge in package.inter_module_call_edges:
            add(edge.caller_node_id, edge.callee_function_node_id, "CALL", edge.call_expression)
            for binding in edge.argument_bindings:
                if binding.callee_param_node_id is not None:
                    for source_id in binding.source_node_ids:
                        add(source_id, binding.callee_param_node_id, "PARAM_IN", binding.callee_param_name)
            for return_id in edge.return_source_node_ids:
                if edge.return_target_node_id is not None:
                    add(return_id, edge.return_target_node_id, "RETURN", "return")
        result.sort(key=lambda item: (item.source_node_id, item.target_node_id, item.relation, item.variable or ""))
        return result

    @staticmethod
    def _adjacency(edges: Sequence[EvidenceRelation]) -> Dict[int, List[EvidenceRelation]]:
        adjacency: Dict[int, List[EvidenceRelation]] = defaultdict(list)
        for edge in edges:
            adjacency[int(edge.source_node_id)].append(edge)
        for values in adjacency.values():
            values.sort(key=lambda item: (item.target_node_id, item.relation, item.variable or ""))
        return adjacency

    def _path(
        self,
        start: int,
        target: int,
        adjacency: Mapping[int, Sequence[EvidenceRelation]],
        allowed: Optional[Set[str]] = None,
    ) -> Tuple[List[int], List[EvidenceRelation]]:
        if int(start) == int(target):
            return [int(start)], []
        allowed_relations = {_normalise_relation(item) for item in allowed} if allowed else None
        queue: deque[Tuple[int, List[int], List[EvidenceRelation]]] = deque([(int(start), [int(start)], [])])
        visited: Set[int] = {int(start)}
        while queue:
            current, path_nodes, path_edges = queue.popleft()
            if len(path_edges) >= self.max_path_hops:
                continue
            for edge in adjacency.get(current, ()):
                relation = _normalise_relation(edge.relation)
                if allowed_relations is not None and relation not in allowed_relations:
                    continue
                nxt = int(edge.target_node_id)
                if nxt in visited:
                    continue
                next_nodes = path_nodes + [nxt]
                next_edges = path_edges + [edge]
                if nxt == int(target):
                    return next_nodes, next_edges
                visited.add(nxt)
                queue.append((nxt, next_nodes, next_edges))
        return [], []

    @staticmethod
    def _pointer(node: CPGNode) -> SourcePointer:
        return SourcePointer(
            node_id=int(node.node_id),
            file_path=str(node.file_path).replace("\\", "/"),
            start_line=int(node.line_num),
            end_line=int(node.end_line or node.line_num),
            start_byte=int(node.start_byte),
            end_byte=int(node.end_byte),
            ast_type=str(node.ast_type or type(node.ast_node).__name__),
            scope_qualname=str(node.scope_qualname or node.scope_id or ""),
        )

    @staticmethod
    def _reachable_public_scopes(
        package: JavaScriptPackageGraph,
        nodes: Mapping[int, CPGNode],
        adjacency: Mapping[int, Sequence[EvidenceRelation]],
    ) -> Set[Tuple[str, str]]:
        public_ids = {
            int(symbol.defining_node_id)
            for symbol in package.public_api_table.values()
            if symbol.defining_node_id is not None and int(symbol.defining_node_id) in nodes
        }
        if not public_ids:
            return set()
        scopes = {_node_scope_key(node) for node in nodes.values()}
        scope_by_id = {int(node.node_id): _node_scope_key(node) for node in nodes.values()}
        allowed: Set[Tuple[str, str]] = {_node_scope_key(nodes[node_id]) for node_id in public_ids}
        # A public class exposes its method scopes even though the package
        # export points at the ClassDef node rather than an individual method.
        # This is a lexical containment fact, not a line-range heuristic.
        for node_id in public_ids:
            public_node = nodes[node_id]
            if public_node.node_type != NodeType.CLASS_DEF:
                continue
            root = _node_scope_key(public_node)
            for candidate in scopes:
                if candidate[0] != root[0]:
                    continue
                if not root[1] or candidate[1] == root[1] or candidate[1].startswith(root[1] + "."):
                    allowed.add(candidate)
        queue: deque[Tuple[str, str]] = deque(sorted(allowed))
        while queue:
            scope = queue.popleft()
            for node in nodes.values():
                if _node_scope_key(node) != scope:
                    continue
                for edge in adjacency.get(int(node.node_id), ()):
                    if _normalise_relation(edge.relation) != "CALL":
                        continue
                    target_scope = scope_by_id.get(int(edge.target_node_id))
                    if target_scope in scopes and target_scope not in allowed:
                        allowed.add(target_scope)
                        queue.append(target_scope)
        return allowed

    @staticmethod
    def _params(scope_nodes: Sequence[CPGNode]) -> List[CPGNode]:
        return [
            node for node in scope_nodes
            if node.node_type == NodeType.PARAMETER or (node.semantic_fact or {}).get("kind") == "parameter"
        ]

    def _params_reaching(
        self,
        scope_nodes: Sequence[CPGNode],
        target_id: int,
        adjacency: Mapping[int, Sequence[EvidenceRelation]],
    ) -> List[CPGNode]:
        dfg_edges = {"DFG", "PARAM_IN", "RETURN"}
        return [
            parameter for parameter in self._params(scope_nodes)
            if self._path(parameter.node_id, target_id, adjacency, dfg_edges)[0]
        ]

    @staticmethod
    def _guard_nodes(scope_nodes: Sequence[CPGNode]) -> List[CPGNode]:
        return [node for node in scope_nodes if node.node_type == NodeType.GUARD_COND or (node.semantic_fact or {}).get("kind") == "guard"]

    @staticmethod
    def _is_dominating(graph: CPGGraph, guard: CPGNode, target: CPGNode) -> bool:
        if guard.file_path != target.file_path:
            return False
        try:
            return bool(graph.dominates(int(guard.node_id), int(target.node_id)))
        except Exception:
            return False

    def _unit(
        self,
        package: JavaScriptPackageGraph,
        graph: CPGGraph,
        *,
        contract_id: str,
        invariant_key: str,
        invariant: str,
        verdict: LogicVerdict,
        anchors: Mapping[str, Sequence[CPGNode]],
        facts: Mapping[str, Any],
        consequence: str,
        missing: Iterable[str] = (),
        adjacency: Mapping[int, Sequence[EvidenceRelation]],
    ) -> SemanticEvidenceUnit:
        node_roles: Dict[int, str] = {}
        anchor_ids: Dict[str, List[int]] = {}
        for role, role_nodes in anchors.items():
            ids = []
            for node in role_nodes:
                node_roles[int(node.node_id)] = role
                ids.append(int(node.node_id))
            anchor_ids[role] = ids

        path_node_ids: Set[int] = set(node_roles)
        path_relations: List[EvidenceRelation] = []
        source_nodes = [node_id for role, ids in anchor_ids.items() if role in {"input", "normalization", "guard", "key_definition"} for node_id in ids]
        effect_nodes = [node_id for role, ids in anchor_ids.items() if role in {"operation", "effect"} for node_id in ids]
        for source_id in source_nodes:
            for target_id in effect_nodes:
                path_nodes, path_edges = self._path(source_id, target_id, adjacency)
                if not path_nodes:
                    continue
                path_node_ids.update(path_nodes)
                path_relations.extend(path_edges)

        # A guard-to-effect path is separately useful when the input arrives
        # through a caller or a cross-file return edge.
        for source_id in anchor_ids.get("guard", []):
            for target_id in effect_nodes:
                path_nodes, path_edges = self._path(source_id, target_id, adjacency, {"CFG", "CONTROL_TRUE", "CONTROL_FALSE", "CALL", "RETURN"})
                if path_nodes:
                    path_node_ids.update(path_nodes)
                    path_relations.extend(path_edges)

        all_nodes = self._all_nodes(package)

        # Preserve an inter-module binding as evidence even when the generic
        # CPG does not connect a call's argument expression to its CALL node.
        # A common JavaScript shape is therefore represented by two linked
        # facts: caller-argument -> callee-parameter (PARAM_IN/DFG) and
        # caller-call -> callee-function (CALL).  Dropping the second fact
        # would make a real cross-file path look like an isolated local write.
        input_ids = set(anchor_ids.get("input", []))
        for call_edge in package.inter_module_call_edges:
            binding_matches = [
                binding for binding in call_edge.argument_bindings
                if binding.callee_param_node_id is not None
                and int(binding.callee_param_node_id) in input_ids
            ]
            if not binding_matches:
                continue
            path_node_ids.add(int(call_edge.caller_node_id))
            path_node_ids.add(int(call_edge.callee_function_node_id))
            for binding in binding_matches:
                path_node_ids.add(int(binding.callee_param_node_id))
                path_node_ids.update(binding.source_node_ids)

        # Include all direct relations among retained nodes.  The directed
        # path search intentionally returns one shortest relation, but a
        # cross-file binding can have both DFG and PARAM_IN edges between the
        # same endpoints.  Keeping both is important for researcher review
        # and does not invent a path: each edge still comes from the CPG.
        for source_id in sorted(path_node_ids):
            for relation in adjacency.get(source_id, ()):
                if int(relation.target_node_id) in path_node_ids:
                    path_relations.append(relation)

        for node_id in sorted(path_node_ids):
            if node_id in all_nodes and node_id not in node_roles:
                node_roles[node_id] = "path_context"
        pointers = [self._pointer(all_nodes[node_id]) for node_id in sorted(path_node_ids) if node_id in all_nodes]
        unique_relations: Dict[Tuple[int, int, str, Optional[str]], EvidenceRelation] = {}
        for relation in path_relations:
            key = (relation.source_node_id, relation.target_node_id, relation.relation, relation.variable)
            unique_relations[key] = relation
        relations = [unique_relations[key] for key in sorted(unique_relations)]

        missing_values = sorted(set(str(value) for value in missing if value))
        if not pointers:
            missing_values.append("no_source_pointer")
        if effect_nodes and not path_relations and len(set(source_nodes)) > 0:
            missing_values.append("directed_evidence_path_unresolved")
        if package.has_dynamic_opaque_construct:
            missing_values.extend(package.dynamic_construct_details or ["opaque_dynamic_construct"])
            if verdict == LogicVerdict.CANDIDATE_VIOLATION:
                verdict = LogicVerdict.INSUFFICIENT_EVIDENCE
        completeness = EvidenceCompleteness.OPAQUE if package.has_dynamic_opaque_construct else EvidenceCompleteness.PARTIAL if missing_values else EvidenceCompleteness.COMPLETE
        evidence_id = _sha256({
            "contract_id": contract_id,
            "scope": [(pointer.file_path, pointer.scope_qualname) for pointer in pointers],
            "anchors": {role: sorted(ids) for role, ids in anchor_ids.items()},
        })[:24]
        return SemanticEvidenceUnit(
            evidence_id=evidence_id,
            contract_id=contract_id,
            invariant_key=invariant_key,
            invariant=invariant,
            verdict=verdict,
            completeness=completeness,
            node_roles=node_roles,
            source_pointers=pointers,
            relations=relations,
            facts=dict(facts),
            consequence_hypothesis=consequence,
            missing_evidence=missing_values,
        )

    # ---------- contract detectors ----------

    def _validation_units(self, package: JavaScriptPackageGraph, graph: CPGGraph, scope_nodes: Sequence[CPGNode], all_nodes: Mapping[int, CPGNode], adjacency: Mapping[int, Sequence[EvidenceRelation]]) -> List[SemanticEvidenceUnit]:
        sinks = [
            node for node in scope_nodes
            if (node.node_type in {NodeType.SINK_OPERATION, NodeType.RETURN_VAL, NodeType.CALL_EXPR}
                and _has_call(node, self._FILE_SINKS | self._EXEC_SINKS))
        ]
        if not sinks:
            return []
        normalizers = [
            node for node in scope_nodes
            if node.node_type in {NodeType.DECODER_CALL, NodeType.SANITIZER_CALL}
            or _has_call(node, self._NORMALIZERS)
        ]
        guards = self._guard_nodes(scope_nodes)
        result = []
        for sink in sinks:
            params = self._params_reaching(scope_nodes, sink.node_id, adjacency)
            norm_reaching = [node for node in normalizers if self._path(node.node_id, sink.node_id, adjacency, {"DFG", "PARAM_IN", "RETURN"})[0]]
            if not norm_reaching and not params:
                continue
            chosen_norm = norm_reaching[0] if norm_reaching else None
            norm_names = set(chosen_norm.var_defs if chosen_norm else ())
            used_names = norm_names or {name for p in params for name in p.var_defs}
            bound_guards = [guard for guard in guards if used_names.intersection(guard.var_uses)]
            dominating = [guard for guard in bound_guards if self._is_dominating(graph, guard, sink)]
            rejecting = [guard for guard in dominating
                         if self._rejects_path_marker(guard, sink, graph, used_names, adjacency)]
            violated = not rejecting
            verdict = LogicVerdict.CANDIDATE_VIOLATION if violated else LogicVerdict.NO_VIOLATION_OBSERVED
            result.append(self._unit(
                package, graph,
                contract_id="LIB-CONTRACT-001",
                invariant_key="validated_normalized_value_dominates_sink",
                invariant="The value consumed by the sensitive operation must be normalized and validated on every reachable path before use.",
                verdict=verdict,
                anchors={
                    "input": params,
                    "normalization": [chosen_norm] if chosen_norm else [],
                    "guard": bound_guards or guards,
                    "operation": [sink],
                },
                facts={
                    "input_parameter_positions": [int((node.semantic_fact or {}).get("position", -1)) for node in params],
                    "normalization_present": chosen_norm is not None,
                    "normalized_value_reaches_operation": bool(norm_reaching),
                    "guard_binds_to_used_value": bool(bound_guards),
                    "guard_dominates_operation": bool(dominating),
                    "rejected_branch_cannot_reach_operation": bool(rejecting),
                    "operation_kind": "file_or_execution_sink",
                },
                consequence="A caller-controlled value may reach the sensitive operation without the same canonicalization/validation contract; an isolated behavior oracle must verify the impact.",
                missing=(
                    ["normalization_not_proven"] if chosen_norm is None else []
                ) + (["guard_not_bound_to_consumed_value"] if chosen_norm is not None and not bound_guards else []),
                adjacency=adjacency,
            ))
        return result

    def _rejects_path_marker(self, guard, sink, graph, names, adjacency) -> bool:
        """Recognize one explicit predicate; dominance alone never proves rejection.

        Only an exact value.includes('..') true branch is supported here.
        Negation, compound conditions and unrelated validators remain unproved.
        A caught throw is rejected when the CFG can lead back to the operation.
        This checks a bounded path-marker contract, not full path confinement.
        """
        condition = guard.ast_node.child_by_field_name("condition")
        while condition is not None and condition.type == "parenthesized_expression":
            condition = next(iter(condition.named_children), None)
        if condition is None or condition.type != "call_expression":
            return False
        fn = condition.child_by_field_name("function")
        if fn is None or fn.type != "member_expression":
            return False
        receiver = self._tree_text(fn.child_by_field_name("object"), graph)
        method = self._tree_text(fn.child_by_field_name("property"), graph)
        args = self._tree_call_arguments(condition)
        if receiver not in names or method != "includes" or len(args) != 1:
            return False
        if self._tree_text(args[0], graph) not in {"'..'", '".."'}:
            return False
        if not (guard.semantic_fact or {}).get("terminates"):
            return False
        true_nodes = [n for n in graph.nodes.values()
                      if (guard.node_id, "true") in n.control_dependencies]
        return bool(true_nodes) and not any(
            n.node_id == sink.node_id or self._path(n.node_id, sink.node_id, adjacency, {"CFG"})[0]
            for n in true_nodes)

    def _object_merge_units(self, package: JavaScriptPackageGraph, graph: CPGGraph, scope_nodes: Sequence[CPGNode], all_nodes: Mapping[int, CPGNode], adjacency: Mapping[int, Sequence[EvidenceRelation]]) -> List[SemanticEvidenceUnit]:
        writes = [
            node for node in scope_nodes
            if (node.semantic_fact or {}).get("kind") == "computed_write"
            and bool((node.semantic_fact or {}).get("dynamic_key"))
        ]
        result = []
        for write in writes:
            params = self._params_reaching(scope_nodes, write.node_id, adjacency)
            if not params:
                continue
            param_names = {name for node in params for name in node.var_defs}
            key_names = [name for name in write.var_uses if name not in param_names]
            key_name = key_names[0] if key_names else "<dynamic-key>"
            guards = []
            for guard in self._guard_nodes(scope_nodes):
                comparisons = (guard.semantic_fact or {}).get("comparisons") or []
                if any(str(comp.get("expression", "")).strip() == key_name for comp in comparisons):
                    guards.append(guard)
            required = set(self._DANGEROUS_KEYS)
            filtered = []
            for guard in guards:
                literals = {str(comp.get("literal", "")).strip().lower() for comp in ((guard.semantic_fact or {}).get("comparisons") or [])}
                has_terminal_true = any(
                    (guard.node_id, "true") in [(int(gid), str(branch).lower()) for gid, branch in node.control_dependencies]
                    and node.node_type in {NodeType.CONTINUE_STMT, NodeType.RETURN_VAL, NodeType.RAISE_STMT, NodeType.BREAK_STMT}
                    for node in scope_nodes
                )
                if required.issubset(literals) and self._is_dominating(graph, guard, write) and bool((guard.semantic_fact or {}).get("terminates")) and has_terminal_true:
                    filtered.append(guard)
            verdict = LogicVerdict.NO_VIOLATION_OBSERVED if filtered else LogicVerdict.CANDIDATE_VIOLATION
            result.append(self._unit(
                package, graph,
                contract_id="LIB-CONTRACT-008",
                invariant_key="untrusted_keys_cannot_cross_object_merge_boundary",
                invariant="Every externally supplied computed property key must exclude __proto__, constructor and prototype before the target object is mutated.",
                verdict=verdict,
                anchors={"input": params, "guard": guards, "operation": [write]},
                facts={
                    "computed_key": True,
                    "input_parameter_names": sorted(param_names),
                    "key_binding": key_name,
                    "required_exclusions": sorted(required),
                    "dominating_complete_filter": bool(filtered),
                    "target_mutation": True,
                },
                consequence="An externally supplied property key may mutate a target object outside the intended data namespace; a runtime oracle must verify whether the affected object crosses a security boundary.",
                missing=([] if filtered else ["complete_dominating_dangerous_key_filter_not_proven"]),
                adjacency=adjacency,
            ))
        return result

    def _cache_units(self, package: JavaScriptPackageGraph, graph: CPGGraph, scope_nodes: Sequence[CPGNode], all_nodes: Mapping[int, CPGNode], adjacency: Mapping[int, Sequence[EvidenceRelation]]) -> List[SemanticEvidenceUnit]:
        cache_nodes = [
            node for node in scope_nodes
            if any(_leaf(call) in self._CACHE_GET | self._CACHE_SET for call in node.calls)
        ]
        if not cache_nodes:
            return []
        params = self._params(scope_nodes)
        security_params = [
            node for node in params
            if any(word in str(node.var_defs[0] if node.var_defs else "").lower() for word in self._SECURITY_PARAM_WORDS)
        ]
        key_defs = [node for node in scope_nodes if node.var_defs and any(node.var_defs[0] in op.var_uses for op in cache_nodes)]
        if not key_defs:
            return [self._unit(
                package, graph,
                contract_id="LIB-CONTRACT-006",
                invariant_key="cache_identity_binds_security_context",
                invariant="A cache key must include every caller/security dimension that changes the returned data.",
                verdict=LogicVerdict.INSUFFICIENT_EVIDENCE,
                anchors={"input": security_params, "operation": cache_nodes},
                facts={"cache_operation_count": len(cache_nodes), "key_definition_found": False},
                consequence="The cache identity cannot be compared with the caller context from the available graph.",
                missing=["cache_key_definition_unresolved"],
                adjacency=adjacency,
            )]
        key_def = key_defs[0]
        bound = [param for param in security_params if self._path(param.node_id, key_def.node_id, adjacency, {"DFG", "PARAM_IN", "RETURN"})[0]]
        missing_params = [param for param in security_params if param not in bound]
        if not security_params:
            verdict = LogicVerdict.INSUFFICIENT_EVIDENCE
        else:
            verdict = LogicVerdict.CANDIDATE_VIOLATION if missing_params else LogicVerdict.NO_VIOLATION_OBSERVED
        return [self._unit(
            package, graph,
            contract_id="LIB-CONTRACT-006",
            invariant_key="cache_identity_binds_security_context",
            invariant="A cache key must include every caller/security dimension that changes the returned data.",
            verdict=verdict,
            anchors={"input": security_params, "key_definition": [key_def], "operation": cache_nodes},
            facts={
                "cache_operation_count": len(cache_nodes),
                "security_parameter_positions": [int((node.semantic_fact or {}).get("position", -1)) for node in security_params],
                "bound_security_parameter_positions": [int((node.semantic_fact or {}).get("position", -1)) for node in bound],
                "missing_security_parameter_positions": [int((node.semantic_fact or {}).get("position", -1)) for node in missing_params],
                "key_binding_complete": bool(security_params) and not missing_params,
            },
            consequence="Two callers with different security contexts may share a cached result if the omitted dimension changes the result; an oracle must verify cross-context separation.",
            missing=["security_context_contract_not_identifiable"] if not security_params else [],
            adjacency=adjacency,
        )]

    def _state_units(self, package: JavaScriptPackageGraph, graph: CPGGraph, scope_nodes: Sequence[CPGNode], all_nodes: Mapping[int, CPGNode], adjacency: Mapping[int, Sequence[EvidenceRelation]]) -> List[SemanticEvidenceUnit]:
        mutations = [node for node in scope_nodes if (node.semantic_fact or {}).get("kind") == "state_transition"]
        result = []
        for mutation in mutations:
            target = str((mutation.semantic_fact or {}).get("target_entity", "")) + "." + str((mutation.semantic_fact or {}).get("target_field", ""))
            guards = [
                guard for guard in self._guard_nodes(scope_nodes)
                if any(str(comp.get("expression", "")).strip() == target for comp in ((guard.semantic_fact or {}).get("comparisons") or []))
            ]
            dominating = [guard for guard in guards if self._is_dominating(graph, guard, mutation)]
            verdict = LogicVerdict.NO_VIOLATION_OBSERVED if dominating else LogicVerdict.CANDIDATE_VIOLATION
            result.append(self._unit(
                package, graph,
                contract_id="LIB-CONTRACT-004",
                invariant_key="state_precondition_dominates_mutation",
                invariant="A stateful mutation must be dominated by a guard for the same state field and valid predecessor condition.",
                verdict=verdict,
                anchors={"guard": guards, "effect": [mutation]},
                facts={
                    "state_target": target,
                    "matching_guard_count": len(guards),
                    "dominating_matching_guard_count": len(dominating),
                    "target_state": (mutation.semantic_fact or {}).get("target_state"),
                },
                consequence="The operation may be reachable from an invalid lifecycle state; a state-machine oracle must enumerate the affected transition.",
                missing=[] if dominating else ["dominating_state_precondition_not_proven"],
                adjacency=adjacency,
            ))
        return result

    def _numeric_units(self, package: JavaScriptPackageGraph, graph: CPGGraph, scope_nodes: Sequence[CPGNode], all_nodes: Mapping[int, CPGNode], adjacency: Mapping[int, Sequence[EvidenceRelation]]) -> List[SemanticEvidenceUnit]:
        arithmetic = [
            node for node in scope_nodes
            if (node.semantic_fact or {}).get("kind") == "numeric_arithmetic"
            or (node.semantic_fact or {}).get("effect_type") in {"NUMERIC_MUTATION", "BALANCE_DEDUCT"}
            or (
                node.node_type in {NodeType.RETURN_VAL, NodeType.CALL_EXPR, NodeType.SINK_OPERATION, NodeType.ASSIGNMENT, NodeType.STATE_MUTATION}
                and _has_call(node, self._ALLOC_SINKS)
            )
        ]
        result = []
        for operation in arithmetic:
            fact = operation.semantic_fact or {}
            params = self._params_reaching(scope_nodes, operation.node_id, adjacency)
            checked_names = set(str(value) for value in fact.get("checked_variables", []) if value)
            checked_names.update(name for node in params for name in node.var_defs)
            # Recompute per-variable bounds. Legacy aggregate facts can merge
            # bounds of different variables or count an accepting zero bound.
            lower_names, upper_names = set(), set()
            # Allocation calls do not always receive the parser's
            # ``numeric_arithmetic`` fact.  Derive bound facts from the exact
            # dominating guard comparisons when the value is bound to a public
            # parameter; no source-text search is used here.
            matching_guards = [
                guard for guard in self._guard_nodes(scope_nodes)
                if self._is_dominating(graph, guard, operation)
                and bool((guard.semantic_fact or {}).get("terminates"))
                and any(str(comp.get("expression", "")).strip() in checked_names for comp in ((guard.semantic_fact or {}).get("comparisons") or []))
            ]
            for guard in matching_guards:
                condition = guard.ast_node.child_by_field_name("condition")
                while condition is not None and condition.type == "parenthesized_expression":
                    condition = next(iter(condition.named_children), None)
                # Compound boolean predicates need a separate constraint solver.
                comparisons = (guard.semantic_fact or {}).get("comparisons", [])
                if len(comparisons) != 1 or condition is None or condition.type != "binary_expression":
                    continue
                for comp in (guard.semantic_fact or {}).get("comparisons", []):
                    if str(comp.get("expression", "")).strip() not in checked_names:
                        continue
                    operator = str(comp.get("operator", ""))
                    literal = str(comp.get("literal", "")).strip()
                    if (operator == "<=" and literal in {"0", "1"}) or (operator == "<" and literal == "1"):
                        lower_names.add(str(comp.get("expression", "")).strip())
                    if operator in {">", ">="} and literal.replace(".", "", 1).isdigit():
                        upper_names.add(str(comp.get("expression", "")).strip())
            lower = bool(checked_names) and checked_names.issubset(lower_names)
            upper = bool(checked_names) and checked_names.issubset(upper_names)
            if lower and upper:
                verdict = LogicVerdict.NO_VIOLATION_OBSERVED
                missing: List[str] = []
            else:
                verdict = LogicVerdict.CANDIDATE_VIOLATION
                missing = (["strict_positive_lower_bound_not_proven"] if not lower else []) + (["finite_upper_bound_not_proven"] if not upper else [])
            result.append(self._unit(
                package, graph,
                contract_id="LIB-CONTRACT-007",
                invariant_key="numeric_input_has_strict_finite_bounds",
                invariant="A caller-controlled numeric resource parameter must be strictly positive and bounded before arithmetic or allocation.",
                verdict=verdict,
                anchors={"input": params, "operation": [operation]},
                facts={"variable": fact.get("variable"), "strict_positive_bound": lower, "finite_upper_bound": upper, "server_authoritative_source": fact.get("server_price")},
                consequence="An invalid or oversized numeric value may cross the resource boundary; a bounded oracle must verify the actual failure mode.",
                missing=missing,
                adjacency=adjacency,
            ))
        return result

    def _options_units(self, package: JavaScriptPackageGraph, graph: CPGGraph, scope_nodes: Sequence[CPGNode], all_nodes: Mapping[int, CPGNode], adjacency: Mapping[int, Sequence[EvidenceRelation]]) -> List[SemanticEvidenceUnit]:
        result = []
        seen_calls: Set[Tuple[int, int, str]] = set()
        for node in scope_nodes:
            calls = self._tree_calls(node, graph)
            for call in calls:
                call_name = self._tree_call_name(call, graph).lower()
                call_key = (int(getattr(call, "start_byte", -1)), int(getattr(call, "end_byte", -1)), call_name)
                if call_key in seen_calls:
                    continue
                seen_calls.add(call_key)
                if call_name != "object.assign":
                    continue
                arguments = self._tree_call_arguments(call)
                names = [self._tree_identifier_names(argument, graph) for argument in arguments]
                options_index = next((i for i, values in enumerate(names) if values.intersection({"options", "opts", "config"})), None)
                default_index = next((i for i, values in enumerate(names) if values.intersection({"default", "defaults", "defaultoptions"})), None)
                if options_index is None or default_index is None:
                    continue
                params = [param for param in self._params(scope_nodes) if param.var_defs and param.var_defs[0].lower() in {"options", "opts", "config"}]
                violated = options_index < default_index
                result.append(self._unit(
                    package, graph,
                    contract_id="LIB-CONTRACT-002",
                    invariant_key="caller_security_options_override_defaults",
                    invariant="Caller-provided security options must not be overwritten by defaults during normalization.",
                    verdict=LogicVerdict.CANDIDATE_VIOLATION if violated else LogicVerdict.NO_VIOLATION_OBSERVED,
                    anchors={"input": params, "operation": [node]},
                    facts={"merge_call": "Object.assign", "options_argument_index": options_index, "defaults_argument_index": default_index, "caller_options_last": options_index > default_index},
                    consequence="A caller-selected security option may be replaced by a default before the protected operation; a behavior oracle must verify the effective option.",
                    missing=[] if not violated else ["caller_options_overwritten_by_default_order"],
                    adjacency=adjacency,
                ))
        return result

    def _async_units(self, package: JavaScriptPackageGraph, graph: CPGGraph, scope_nodes: Sequence[CPGNode], all_nodes: Mapping[int, CPGNode], adjacency: Mapping[int, Sequence[EvidenceRelation]]) -> List[SemanticEvidenceUnit]:
        callback_params = [
            param for param in self._params(scope_nodes)
            if param.var_defs and _leaf(param.var_defs[0]) in {"cb", "callback", "done", "next"}
        ]
        if not callback_params:
            return []
        names = {param.var_defs[0] for param in callback_params if param.var_defs}
        callback_calls = [node for node in scope_nodes if any(str(call).split(".")[-1] in names for call in node.calls)]
        if len(callback_calls) < 2:
            return []
        duplicates: List[Tuple[CPGNode, CPGNode]] = []
        for first in callback_calls:
            for second in callback_calls:
                if first.node_id >= second.node_id:
                    continue
                if self._path(first.node_id, second.node_id, adjacency, {"CFG", "CONTROL_TRUE", "CONTROL_FALSE"})[0]:
                    duplicates.append((first, second))
        if not duplicates:
            return [self._unit(
                package, graph,
                contract_id="LIB-CONTRACT-005",
                invariant_key="callback_invocation_is_singular",
                invariant="Each public invocation must reach at most one callback completion on every path.",
                verdict=LogicVerdict.NO_VIOLATION_OBSERVED,
                anchors={"input": callback_params, "operation": callback_calls},
                facts={"callback_parameter_count": len(callback_params), "callback_call_count": len(callback_calls), "sequential_callback_path": False},
                consequence="No sequential duplicate callback path was found in the bounded CFG; asynchronous external behavior is still not proven.",
                adjacency=adjacency,
            )]
        first, second = duplicates[0]
        return [self._unit(
            package, graph,
            contract_id="LIB-CONTRACT-005",
            invariant_key="callback_invocation_is_singular",
            invariant="Each public invocation must reach at most one callback completion on every path.",
            verdict=LogicVerdict.CANDIDATE_VIOLATION,
            anchors={"input": callback_params, "operation": [first, second]},
            facts={"callback_parameter_count": len(callback_params), "callback_call_count": len(callback_calls), "sequential_callback_path": True},
            consequence="An error callback and a later success callback may both execute on one path; an asynchronous oracle must confirm duplicate completion.",
            missing=["callback_singularity_not_proven"],
            adjacency=adjacency,
        )]

    # ---------- minimal tree-sitter helpers for typed option facts ----------

    @staticmethod
    def _tree_walk(node: Any) -> Iterable[Any]:
        stack = [node]
        while stack:
            current = stack.pop()
            yield current
            stack.extend(reversed(list(getattr(current, "named_children", ()))))

    @classmethod
    def _tree_calls(cls, node: CPGNode, graph: CPGGraph) -> List[Any]:
        return [candidate for candidate in cls._tree_walk(node.ast_node) if getattr(candidate, "type", "") == "call_expression"]

    @staticmethod
    def _tree_text(node: Any, graph: CPGGraph) -> str:
        if node is None:
            return ""
        try:
            raw = graph.raw_source_code.encode("utf-8")
            return raw[int(node.start_byte):int(node.end_byte)].decode("utf-8", errors="replace")
        except Exception:
            return ""

    @classmethod
    def _tree_call_name(cls, node: Any, graph: CPGGraph) -> str:
        try:
            function = node.child_by_field_name("function")
        except Exception:
            function = None
        return cls._tree_text(function, graph).strip()

    @staticmethod
    def _tree_call_arguments(node: Any) -> List[Any]:
        try:
            arguments = node.child_by_field_name("arguments")
        except Exception:
            arguments = None
        return list(getattr(arguments, "named_children", ())) if arguments is not None else []

    @classmethod
    def _tree_identifier_names(cls, node: Any, graph: CPGGraph) -> Set[str]:
        values: Set[str] = set()
        for current in cls._tree_walk(node):
            if getattr(current, "type", "") in {"identifier", "property_identifier", "shorthand_property_identifier_pattern"}:
                value = cls._tree_text(current, graph).strip().lower()
                if value:
                    values.add(value)
        return values


__all__ = [
    "EVIDENCE_SCHEMA",
    "MODEL_SCHEMA",
    "LogicVerdict",
    "EvidenceCompleteness",
    "SourcePointer",
    "EvidenceRelation",
    "SemanticEvidenceUnit",
    "SemanticLogicAuditReport",
    "SemanticLogicEvidenceAnalyzer",
]
