"""Small learned line-localization model for PG-429-HLLR.

The model is deliberately a ranking component, not a vulnerability oracle.
It consumes parser/CPG features and a label-free invocation projection, then
returns suspicious root-cause and application-call scores.  Static evidence
and the typed local runtime remain responsible for the final verdict.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.cpg_engine.global_cpg import GlobalCPGGraph
from app.cpg_engine.invocation_witness import InvocationWitness


TOKEN_FEATURES = 64
STRUCTURAL_FEATURES = 32
FEATURE_DIM = TOKEN_FEATURES + STRUCTURAL_FEATURES
CONSEQUENCE_CLASSES = (
    "none",
    "state_transition",
    "identity_context",
    "numeric_invariant",
    "async_completion",
    "cache_context",
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|===|!==|==|!=|<=|>=|=>|\+=|-=|\*\*|[{}()\[\].,:;=<>+*/?-]")
_SEMANTIC_WORDS = {
    "state", "status", "transition", "phase", "order", "workflow", "closed", "open",
    "cache", "key", "user", "tenant", "owner", "role", "identity", "auth", "permission",
    "amount", "balance", "stock", "quota", "limit", "count", "length", "size",
    "callback", "promise", "resolve", "reject", "error", "return", "throw", "validate",
    "check", "guard", "normalize", "decode", "merge", "prototype", "set", "get", "save",
}


@dataclass(frozen=True)
class LineEvidence:
    """One source line plus parser, graph and runtime-context facts."""

    file_path: str
    line_num: int
    raw_code: str
    function_scope: str = ""
    node_types: Tuple[str, ...] = ()
    semantic_kinds: Tuple[str, ...] = ()
    is_dependency: bool = False
    is_application: bool = False
    is_observed_app_function: bool = False
    is_observed_library_function: bool = False
    has_call: bool = False
    has_call_edge: bool = False
    is_function_def: bool = False
    is_parameter: bool = False
    is_assignment: bool = False
    is_state_mutation: bool = False
    is_effect: bool = False
    is_guard: bool = False
    guard_dominates_effect: bool = False
    is_return: bool = False
    is_raise: bool = False
    is_import: bool = False
    has_dfg: bool = False
    is_observed_app_call_context: bool = False
    observed_effect_matches: bool = False
    line_fraction: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "line_num": self.line_num,
            "raw_code": self.raw_code,
            "function_scope": self.function_scope,
            "node_types": list(self.node_types),
            "semantic_kinds": list(self.semantic_kinds),
            "is_dependency": self.is_dependency,
            "is_application": self.is_application,
            "is_observed_app_function": self.is_observed_app_function,
            "is_observed_library_function": self.is_observed_library_function,
            "has_call": self.has_call,
            "has_call_edge": self.has_call_edge,
            "is_function_def": self.is_function_def,
            "is_parameter": self.is_parameter,
            "is_assignment": self.is_assignment,
            "is_state_mutation": self.is_state_mutation,
            "is_effect": self.is_effect,
            "is_guard": self.is_guard,
            "guard_dominates_effect": self.guard_dominates_effect,
            "is_return": self.is_return,
            "is_raise": self.is_raise,
            "is_import": self.is_import,
            "has_dfg": self.has_dfg,
            "is_observed_app_call_context": self.is_observed_app_call_context,
            "observed_effect_matches": self.observed_effect_matches,
            "line_fraction": self.line_fraction,
        }


def _bucket_token(token: str) -> str:
    lower = token.lower()
    if lower in _SEMANTIC_WORDS:
        return lower
    if token in {"===", "!==", "==", "!=", "<=", ">=", "=>", "=", "-", "+", "*", "/"}:
        return token
    if lower in {"if", "else", "for", "while", "function", "def", "return", "raise", "throw", "import", "from", "const", "let", "var", "async", "await", "class", "try", "except"}:
        return lower
    if token[:1].isdigit():
        return "NUMBER"
    return "IDENT"


def _stable_bucket(value: str, size: int = TOKEN_FEATURES) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % size


def _node_function_scope(node: CPGNode) -> str:
    return str(node.scope_qualname or "")


def _effect_kind(node: CPGNode) -> str:
    fact = node.semantic_fact or {}
    kind = str(fact.get("kind") or fact.get("effect_type") or "")
    if kind:
        return kind.lower()
    if node.node_type == NodeType.STATE_MUTATION:
        return "state_mutation"
    return ""


def _graph_line_nodes(graph: CPGGraph) -> Dict[int, List[CPGNode]]:
    result: Dict[int, List[CPGNode]] = {}
    for node in graph.nodes.values():
        result.setdefault(int(node.line_num), []).append(node)
    return result


def build_line_evidence(
    files: Mapping[str, str],
    graph: GlobalCPGGraph,
    witness: InvocationWitness,
    *,
    dependency_files: Optional[Set[str]] = None,
) -> List[LineEvidence]:
    """Build parser-backed line records without evaluator labels."""
    dependency_set = {str(path).replace("\\", "/") for path in (dependency_files or set())}
    app_functions = {frame.function for frame in witness.app_frames}
    library_functions = {frame.function for frame in witness.library_frames}
    call_lines: Set[Tuple[str, int]] = set()
    edge_lines: Set[Tuple[str, int]] = set()

    for edge in graph.call_edges:
        caller = graph.global_nodes.get(edge.caller_node_id)
        if caller is not None:
            edge_lines.add((caller.file_path, int(caller.line_num)))
            if caller.file_path not in dependency_set and edge.call_expression:
                call_lines.add((caller.file_path, int(caller.line_num)))

    records: List[LineEvidence] = []
    for file_path, code in sorted(files.items()):
        normalized_path = str(file_path).replace("\\", "/")
        subgraph = graph.file_subgraphs.get(file_path) or graph.file_subgraphs.get(normalized_path)
        nodes_by_line = _graph_line_nodes(subgraph) if subgraph else {}
        lines = str(code).splitlines() or [""]
        for line_num, raw_code in enumerate(lines, start=1):
            nodes = nodes_by_line.get(line_num, [])
            node_types = tuple(sorted({node.node_type.value for node in nodes}))
            semantic_kinds = tuple(sorted({kind for kind in (_effect_kind(node) for node in nodes) if kind}))
            scopes = tuple(sorted({scope for scope in (_node_function_scope(node) for node in nodes) if scope}))
            scope = scopes[0] if scopes else ""
            observed_app = any(scope == name or scope.endswith(f".{name}") for name in app_functions for _ in (0,))
            observed_library = any(scope == name or scope.endswith(f".{name}") for name in library_functions for _ in (0,))

            is_effect = any(
                node.node_type in {NodeType.STATE_MUTATION, NodeType.SINK_OPERATION}
                or bool((node.semantic_fact or {}).get("effect_type"))
                or (node.semantic_fact or {}).get("kind") in {"state_transition", "numeric_arithmetic"}
                for node in nodes
            )
            is_state = any(
                node.node_type == NodeType.STATE_MUTATION
                or (node.semantic_fact or {}).get("kind") == "state_transition"
                or any(word in raw_code.lower() for word in (".state", ".status", "['state']", "['status']"))
                for node in nodes
            )
            is_guard = any(node.node_type == NodeType.GUARD_COND for node in nodes)
            guard_dominates = False
            if is_effect and subgraph:
                for node in nodes:
                    if not (node.node_type == NodeType.STATE_MUTATION or (node.semantic_fact or {}).get("effect_type") or (node.semantic_fact or {}).get("kind") in {"state_transition", "numeric_arithmetic"}):
                        continue
                    if any(guard.node_type == NodeType.GUARD_COND and subgraph.dominates(guard.node_id, node.node_id) for guard in subgraph.nodes.values()):
                        guard_dominates = True
                        break

            has_call = bool(any(node.calls for node in nodes) or re.search(r"\b[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*\s*\(", raw_code))
            has_dfg = bool(any(node.dfg_sources for node in nodes))
            observed_effect_matches = (
                witness.observed_effect == "none"
                or not is_effect
                or any(
                    witness.observed_effect.lower() in value
                    or value in witness.observed_effect.lower()
                    for value in semantic_kinds
                )
            )
            records.append(LineEvidence(
                file_path=normalized_path,
                line_num=line_num,
                raw_code=raw_code.strip(),
                function_scope=scope,
                node_types=node_types,
                semantic_kinds=semantic_kinds,
                is_dependency=normalized_path in dependency_set,
                is_application=normalized_path not in dependency_set,
                is_observed_app_function=observed_app,
                is_observed_library_function=observed_library,
                has_call=has_call,
                has_call_edge=(normalized_path, line_num) in edge_lines,
                is_function_def=NodeType.FUNCTION_DEF.value in node_types,
                is_parameter=NodeType.PARAMETER.value in node_types,
                is_assignment=NodeType.ASSIGNMENT.value in node_types,
                is_state_mutation=is_state,
                is_effect=is_effect,
                is_guard=is_guard,
                guard_dominates_effect=guard_dominates,
                is_return=NodeType.RETURN_VAL.value in node_types,
                is_raise=NodeType.RAISE_STMT.value in node_types,
                is_import=NodeType.IMPORT_STMT.value in node_types,
                has_dfg=has_dfg,
                is_observed_app_call_context=(normalized_path, line_num) in call_lines,
                observed_effect_matches=observed_effect_matches,
                line_fraction=float(line_num) / max(len(lines), 1),
            ))
    return records


def line_feature_tensor(record: LineEvidence, *, device: Optional[torch.device] = None) -> Tensor:
    """Encode source text and CPG facts into a fixed, name-robust feature vector."""
    features = torch.zeros(FEATURE_DIM, dtype=torch.float32, device=device)
    for token in _TOKEN_RE.findall(record.raw_code):
        bucket = _stable_bucket(_bucket_token(token))
        features[bucket] += 1.0
    if record.raw_code.strip():
        features[:TOKEN_FEATURES] /= max(float(len(_TOKEN_RE.findall(record.raw_code))), 1.0)

    flags = [
        record.is_dependency,
        record.is_application,
        record.is_observed_app_function,
        record.is_observed_library_function,
        record.has_call,
        record.has_call_edge,
        record.is_function_def,
        record.is_parameter,
        record.is_assignment,
        record.is_state_mutation,
        record.is_effect,
        record.is_guard,
        record.guard_dominates_effect,
        record.is_effect and not record.guard_dominates_effect,
        record.is_return,
        record.is_raise,
        record.is_import,
        record.has_dfg,
        record.is_observed_app_call_context,
        record.observed_effect_matches,
        bool(record.semantic_kinds),
        bool(record.node_types),
        "error" in record.raw_code.lower(),
        "cache" in record.raw_code.lower(),
        "callback" in record.raw_code.lower() or "promise" in record.raw_code.lower(),
        "tenant" in record.raw_code.lower() or "owner" in record.raw_code.lower(),
        "amount" in record.raw_code.lower() or "balance" in record.raw_code.lower(),
        "state" in record.raw_code.lower() or "status" in record.raw_code.lower(),
        record.line_fraction,
        min(len(record.raw_code), 256) / 256.0,
        min(len(record.node_types), 8) / 8.0,
        not bool(record.raw_code.strip()),
    ]
    features[TOKEN_FEATURES:] = torch.tensor([float(value) for value in flags], device=device)
    return features


class GraphAwareLineRanker(nn.Module):
    """Learned root-cause/call-site scorer over parser-backed line features."""

    def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = 64) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
        )
        self.root_head = nn.Linear(self.hidden_dim // 2, 1)
        self.call_head = nn.Linear(self.hidden_dim // 2, 1)
        self.consequence_head = nn.Linear(self.hidden_dim // 2, len(CONSEQUENCE_CLASSES))

    def forward(self, features: Tensor) -> Dict[str, Tensor]:
        hidden = self.encoder(features)
        return {
            "root_cause_logit": self.root_head(hidden).squeeze(-1),
            "call_site_logit": self.call_head(hidden).squeeze(-1),
            "consequence_logits": self.consequence_head(hidden),
        }


def _pairwise_margin_loss(scores: Tensor, labels: Tensor) -> Tensor:
    positives = scores[labels > 0.5]
    negatives = scores[labels <= 0.5]
    if positives.numel() == 0 or negatives.numel() == 0:
        return scores.new_zeros(())
    max_negative = negatives.max().detach()
    return F.relu(1.0 - positives.mean() + max_negative)


def train_line_ranker(
    features: Tensor,
    root_labels: Tensor,
    call_labels: Tensor,
    *,
    consequence_labels: Optional[Tensor] = None,
    seed: int = 42901,
    epochs: int = 80,
    learning_rate: float = 2e-3,
    device: Optional[torch.device] = None,
) -> Tuple[GraphAwareLineRanker, List[float]]:
    """Train only on fixture-train rows and return loss history."""
    torch.manual_seed(int(seed))
    target_device = device or features.device
    model = GraphAwareLineRanker().to(target_device)
    x = features.to(target_device)
    y_root = root_labels.to(target_device).float()
    y_call = call_labels.to(target_device).float()
    if consequence_labels is None:
        y_consequence = torch.full((x.shape[0],), -1, dtype=torch.long, device=target_device)
    else:
        y_consequence = consequence_labels.to(target_device).long()

    positive_root = max(float((y_root > 0.5).sum().item()), 1.0)
    negative_root = max(float((y_root <= 0.5).sum().item()), 1.0)
    positive_call = max(float((y_call > 0.5).sum().item()), 1.0)
    negative_call = max(float((y_call <= 0.5).sum().item()), 1.0)
    root_weight = torch.tensor([negative_root / positive_root], device=target_device)
    call_weight = torch.tensor([negative_call / positive_call], device=target_device)
    root_loss_fn = nn.BCEWithLogitsLoss(pos_weight=root_weight)
    call_loss_fn = nn.BCEWithLogitsLoss(pos_weight=call_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    history: List[float] = []

    for _ in range(max(int(epochs), 1)):
        model.train()
        output = model(x)
        root_loss = root_loss_fn(output["root_cause_logit"], y_root)
        call_loss = call_loss_fn(output["call_site_logit"], y_call)
        pair_loss = _pairwise_margin_loss(output["root_cause_logit"], y_root)
        valid_consequence = y_consequence >= 0
        consequence_loss = output["root_cause_logit"].new_zeros(())
        if bool(valid_consequence.any()):
            consequence_loss = F.cross_entropy(output["consequence_logits"][valid_consequence], y_consequence[valid_consequence])
        loss = root_loss + 0.7 * call_loss + 0.5 * pair_loss + 0.35 * consequence_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.detach().item()))
    return model, history


def score_lines(model: GraphAwareLineRanker, records: Sequence[LineEvidence]) -> List[Dict[str, Any]]:
    """Return bounded learned scores aligned to source records."""
    if not records:
        return []
    device = next(model.parameters()).device
    features = torch.stack([line_feature_tensor(record, device=device) for record in records])
    model.eval()
    with torch.no_grad():
        output = model(features)
        root = torch.sigmoid(output["root_cause_logit"]).detach().cpu().tolist()
        call = torch.sigmoid(output["call_site_logit"]).detach().cpu().tolist()
        consequence = torch.softmax(output["consequence_logits"], dim=-1).argmax(dim=-1).detach().cpu().tolist()
    ranked = []
    for index, record in enumerate(records):
        ranked.append({
            "file_path": record.file_path,
            "line_num": record.line_num,
            "raw_code": record.raw_code,
            "root_cause_score": round(float(root[index]), 8),
            "call_site_score": round(float(call[index]), 8),
            "consequence_class": CONSEQUENCE_CLASSES[int(consequence[index])],
            "evidence": record.to_dict(),
        })
    return ranked


def top_ranked(scores: Sequence[Mapping[str, Any]], field: str, k: int = 5) -> List[Dict[str, Any]]:
    return [dict(item) for item in sorted(scores, key=lambda item: (-float(item.get(field, 0.0)), str(item.get("file_path")), int(item.get("line_num", 0))))[:max(int(k), 1)]]


def resolve_training_device(*, force_cuda: bool = False) -> torch.device:
    if force_cuda and not torch.cuda.is_available():
        raise RuntimeError("PG-429 requires CUDA but torch.cuda.is_available() is false")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


__all__ = [
    "CONSEQUENCE_CLASSES",
    "FEATURE_DIM",
    "GraphAwareLineRanker",
    "LineEvidence",
    "build_line_evidence",
    "line_feature_tensor",
    "resolve_training_device",
    "score_lines",
    "top_ranked",
    "train_line_ranker",
]
