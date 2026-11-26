"""PG-431 semantic, function-aware line localization for JavaScript.

The PG-430 pilot proved that the runtime and typed contract could identify a
candidate, but the learned ranker mostly selected wrappers and export lines.
This module adds a compact representation of *why a line can be a dangerous
boundary*: a computed property write, the data-like key, its function scope,
local control context, and whether a reserved-key guard or safe property
boundary is present.

All features are derived from source syntax/CPG structure and the label-free
invocation witness.  Package names, versions, CVE/advisory identifiers,
expected lines and evaluator verdicts are not accepted by the API.  The
ranker is a candidate localizer only; independent contracts still decide
whether a finding is supportable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

import tree_sitter
import tree_sitter_javascript

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.cpg_engine.global_cpg import GlobalCPGGraph
from app.cpg_engine.invocation_witness import InvocationWitness


SEMANTIC_FEATURE_NAMES: Tuple[str, ...] = (
    "is_dependency",
    "is_application",
    "is_observed_app_call",
    "is_observed_library_function",
    "has_cpg_node",
    "is_function_header",
    "is_assignment",
    "is_call",
    "direct_computed_write",
    "dynamic_property_call",
    "dynamic_key_like",
    "object_receiver_like",
    "property_write_candidate",
    "strong_reserved_guard",
    "guard_before_line",
    "partial_prototype_check",
    "safe_define_property",
    "null_prototype_boundary",
    "own_property_check",
    "function_has_export",
    "recursive_path_context",
    "loop_context",
    "has_dfg",
    "has_cfg_predecessor",
    "has_control_dependency",
    "guard_dominates_effect",
    "line_after_guard",
    "is_return",
    "is_throw",
    "is_import",
    "uses_key_like_name",
    "uses_value_like_name",
    "uses_object_like_name",
    "likely_helper_function",
    "is_blank",
    "inline_conditional_write",
    "aggregate_write",
    "value_passthrough_write",
    "constant_initializer_write",
    "leaf_write_like",
    "unguarded_dynamic_write",
    "dynamic_leaf_write_interaction",
)

SEMANTIC_FEATURE_DIM = len(SEMANTIC_FEATURE_NAMES) + 8

_FUNCTION_TYPES = frozenset({
    "function_declaration",
    "function_expression",
    "arrow_function",
    "method_definition",
    "generator_function_declaration",
})
_KEY_WORDS = ("key", "prop", "property", "name", "field", "root", "path", "chain")
_OBJECT_WORDS = ("obj", "object", "parent", "target", "nested", "holder", "receiver")
_VALUE_WORDS = ("value", "val", "leaf", "newvalue", "data", "input")
_RESERVED = ("__proto__", "constructor", "prototype")
_CALL_NAME_RE = re.compile(r"(?:^|\s|[.;])([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*\(")
_BRACKET_ASSIGN_RE = re.compile(
    r"\[\s*([A-Za-z_$][\w$]*)\s*\]\s*(?:\[[^\]]+\]\s*)?(?:\+=|-=|\*=|/=|=)"
)
_STRONG_GUARD_RE = re.compile(
    r"(?:isConstructorOrProto|(?:key|prop|property|name|path|root|cleanRoot)\s*(?:!==|===|!=|==)\s*['\"](?:__proto__|constructor|prototype)['\"]|['\"](?:__proto__|constructor|prototype)['\"]\s*(?:!==|===|!=|==)\s*(?:key|prop|property|name|path|root|cleanRoot))"
)
_PARTIAL_PROTO_RE = re.compile(r"\b(?:__proto__|prototype)\b|\{\}\s*\.\s*__proto__")
_SAFE_DEFINE_RE = re.compile(r"\bObject\s*\.\s*defineProperty\s*\(")
_NULL_PROTO_RE = re.compile(r"\bObject\s*\.\s*create\s*\(\s*null\s*\)")
_OWN_CHECK_RE = re.compile(r"(?:hasOwnProperty|Object\s*\.\s*hasOwn|Object\s*\.\s*keys)\s*\(")
_PROPERTY_CALL_RE = re.compile(
    r"\b([A-Za-z_$][\w$]*)\s*\([^;\n]*\b(?:key|prop|property|name|path|root|cleanRoot)\b[^;\n]*\)"
)


def _strip_js_strings(line: str) -> str:
    """Remove quoted literals before looking for data-role identifiers."""

    return re.sub(r"(['\"])(?:\\.|(?!\1).)*\1", "", line)


@dataclass(frozen=True)
class FunctionSpan:
    name: str
    start_line: int
    end_line: int
    depth: int
    body_text: str


@dataclass(frozen=True)
class SemanticLineEvidence:
    """Label-free semantic facts for one source line."""

    file_path: str
    line_num: int
    raw_code: str
    function_scope: str = ""
    function_start_line: int = 0
    function_end_line: int = 0
    function_depth: int = 0
    is_dependency: bool = False
    is_application: bool = False
    is_observed_app_call: bool = False
    is_observed_library_function: bool = False
    has_cpg_node: bool = False
    is_function_header: bool = False
    is_assignment: bool = False
    is_call: bool = False
    direct_computed_write: bool = False
    dynamic_property_call: bool = False
    dynamic_key_like: bool = False
    object_receiver_like: bool = False
    property_write_candidate: bool = False
    strong_reserved_guard: bool = False
    guard_before_line: bool = False
    partial_prototype_check: bool = False
    safe_define_property: bool = False
    null_prototype_boundary: bool = False
    own_property_check: bool = False
    function_has_export: bool = False
    recursive_path_context: bool = False
    loop_context: bool = False
    has_dfg: bool = False
    has_cfg_predecessor: bool = False
    has_control_dependency: bool = False
    guard_dominates_effect: bool = False
    line_after_guard: bool = False
    is_return: bool = False
    is_throw: bool = False
    is_import: bool = False
    uses_key_like_name: bool = False
    uses_value_like_name: bool = False
    uses_object_like_name: bool = False
    likely_helper_function: bool = False
    is_blank: bool = False
    inline_conditional_write: bool = False
    aggregate_write: bool = False
    value_passthrough_write: bool = False
    constant_initializer_write: bool = False
    leaf_write_like: bool = False
    unguarded_dynamic_write: bool = False
    dynamic_leaf_write_interaction: bool = False
    relative_position: float = 0.0
    function_length: float = 0.0
    cfg_out_degree: float = 0.0
    dfg_count: float = 0.0
    guard_distance: float = 0.0
    semantic_tags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        result = {name: getattr(self, name) for name in SEMANTIC_FEATURE_NAMES}
        result.update({
            "file_path": self.file_path,
            "line_num": self.line_num,
            "raw_code": self.raw_code,
            "function_scope": self.function_scope,
            "function_start_line": self.function_start_line,
            "function_end_line": self.function_end_line,
            "function_depth": self.function_depth,
            "relative_position": self.relative_position,
            "function_length": self.function_length,
            "cfg_out_degree": self.cfg_out_degree,
            "dfg_count": self.dfg_count,
            "guard_distance": self.guard_distance,
            "semantic_tags": list(self.semantic_tags),
        })
        return result


def _javascript_parser() -> tree_sitter.Parser:
    return tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))


def _node_text(source: str, node: tree_sitter.Node) -> str:
    return source.encode("utf-8")[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _first_identifier(source: str, node: tree_sitter.Node) -> str:
    try:
        name = node.child_by_field_name("name")
    except Exception:
        name = None
    if name is not None:
        text = _node_text(source, name).strip()
        if text:
            return text
    for child in node.named_children:
        if child.type in {"identifier", "property_identifier"}:
            value = _node_text(source, child).strip()
            if value:
                return value
    return f"fn_line_{node.start_point[0] + 1}"


def function_spans(source: str) -> Tuple[FunctionSpan, ...]:
    """Extract complete function spans from a full source snapshot.

    Tree-sitter parses the full file, but only compact function spans are
    later handed to the CPG/model.  This avoids starting a graph in the middle
    of an outer function, which was the source of the PG-430 lodash failure.
    """

    tree = _javascript_parser().parse(source.encode("utf-8"))
    spans: List[FunctionSpan] = []

    def walk(node: tree_sitter.Node, depth: int) -> None:
        next_depth = depth
        if node.type in _FUNCTION_TYPES:
            start = int(node.start_point[0]) + 1
            end = int(node.end_point[0]) + 1
            spans.append(FunctionSpan(
                name=_first_identifier(source, node),
                start_line=start,
                end_line=end,
                depth=depth,
                body_text=_node_text(source, node),
            ))
            next_depth += 1
        for child in node.named_children:
            walk(child, next_depth)

    walk(tree.root_node, 0)
    return tuple(sorted(spans, key=lambda item: (item.start_line, item.end_line - item.start_line, item.depth)))


def extract_complete_function_slice(
    source: str,
    target_line: int,
    *,
    context_before: int = 0,
    context_after: int = 0,
) -> Tuple[str, FunctionSpan]:
    """Return a balanced function slice with original line numbers."""

    lines = source.splitlines()
    target = int(target_line)
    containing = [
        span for span in function_spans(source)
        if span.start_line <= target <= span.end_line
    ]
    if containing:
        span = min(containing, key=lambda item: (item.end_line - item.start_line, item.depth))
    else:
        start = max(1, target - max(int(context_before), 0))
        end = min(len(lines), target + max(int(context_after), 0))
        span = FunctionSpan("unknown", start, end, 0, "\n".join(lines[start - 1:end]))
    start = max(1, span.start_line - max(int(context_before), 0))
    end = min(len(lines), span.end_line + max(int(context_after), 0))
    compact = "\n" * (start - 1) + "\n".join(lines[start - 1:end]) + "\n"
    return compact, FunctionSpan(span.name, start, end, span.depth, span.body_text)


def _line_nodes(graph: GlobalCPGGraph, file_path: str) -> Dict[int, List[CPGNode]]:
    subgraph = graph.file_subgraphs.get(file_path) or graph.file_subgraphs.get(file_path.replace("\\", "/"))
    if subgraph is None:
        return {}
    result: Dict[int, List[CPGNode]] = {}
    for node in subgraph.nodes.values():
        result.setdefault(int(node.line_num), []).append(node)
    return result


def _function_for_line(spans: Sequence[FunctionSpan], line_num: int) -> Optional[FunctionSpan]:
    matches = [span for span in spans if span.start_line <= line_num <= span.end_line]
    return min(matches, key=lambda item: (item.end_line - item.start_line, item.depth)) if matches else None


def _is_strong_guard(line: str) -> bool:
    lower = line.lower()
    if "isconstructororproto" in lower:
        return True
    return bool(_STRONG_GUARD_RE.search(line))


def _is_partial_proto_check(line: str) -> bool:
    # ``{}.__proto__`` in the old minimist code is a partial comparison, not a
    # proof that the incoming key itself is reserved and rejected.
    if "{}.__proto__" in line.replace(" ", ""):
        return True
    return bool(_PARTIAL_PROTO_RE.search(line))


def _guard_node_is_strong(node: CPGNode) -> bool:
    """Recognize a reserved-key guard from parsed comparison facts."""

    if _is_strong_guard(node.raw_code):
        return True
    fact = node.semantic_fact or {}
    for comparison in fact.get("comparisons", []):
        expression = str(comparison.get("expression") or "").lower()
        literal = str(comparison.get("literal") or "").lower()
        if literal in _RESERVED and any(word in expression for word in _KEY_WORDS):
            return True
        if expression in _RESERVED and any(word in literal for word in _KEY_WORDS):
            return True
    return False


def _call_name(line: str) -> str:
    match = _CALL_NAME_RE.search(line)
    return match.group(1).split(".")[-1].lower() if match else ""


def _dynamic_property_call(line: str) -> bool:
    if _SAFE_DEFINE_RE.search(line):
        return False
    identifier_only = _strip_js_strings(line)
    prefix = identifier_only.split("(", 1)[0].lower()
    if "function " in prefix or prefix.lstrip().startswith(("if ", "for ", "while ")):
        return False
    match = _PROPERTY_CALL_RE.search(identifier_only)
    if not match:
        return False
    callee = match.group(1).lower()
    return any(token in callee for token in ("assign", "set", "write", "put", "update", "merge", "define"))


def _semantic_line_flags(
    *,
    line: str,
    function_text: str,
    prior_lines: Sequence[str],
    function_start: int,
    line_num: int,
    node_list: Sequence[CPGNode],
    witness: InvocationWitness,
) -> Dict[str, Any]:
    lower = line.lower()
    key_match = _BRACKET_ASSIGN_RE.search(line)
    direct_write = bool(key_match)
    key_name = key_match.group(1).lower() if key_match else ""
    identifier_only = _strip_js_strings(line)
    object_like = any(word in lower for word in _OBJECT_WORDS)
    dynamic_call = _dynamic_property_call(line)
    dynamic_key = bool(
        (key_match and (key_name in {"p", "k"} or any(word in key_name for word in _KEY_WORDS)))
        or (dynamic_call and any(re.search(rf"\b{re.escape(word)}\b", identifier_only) for word in _KEY_WORDS))
    )
    property_candidate = (direct_write and dynamic_key) or dynamic_call
    safe_define = bool(_SAFE_DEFINE_RE.search(line))
    null_proto = bool(_NULL_PROTO_RE.search(line))
    prior_guard_lines = [candidate for candidate in prior_lines if _is_strong_guard(candidate)]
    strong_guard = bool(_is_strong_guard(line))
    guard_before = bool(prior_guard_lines)
    guard_distance = float(line_num - max(function_start, line_num - 1 - len(prior_guard_lines))) if guard_before else 0.0
    inline_conditional = property_candidate and bool(re.match(r"^(?:if|else|while|for)\b", lower))
    aggregate_write = property_candidate and bool(re.search(r"=\s*(?:\[|new\s+|.*\.concat\s*\(|.*\.push\s*\()", line))
    value_passthrough = property_candidate and bool(
        re.search(r"=\s*(?:value|val|leaf|newValue|new_value)\b", line)
        or (dynamic_call and re.search(r"\b(?:value|val|leaf|newValue|new_value)\b", identifier_only))
    )
    constant_initializer = property_candidate and bool(re.search(r"=\s*(?:\{\}|\[\])", line))
    node = node_list[0] if node_list else None
    scope = str(node.scope_qualname or "") if node else ""
    observed_app = any(
        (frame.definition_line is not None and frame.definition_line == line_num)
        or frame.function == scope.rsplit(".", 1)[-1]
        for frame in witness.app_frames
    )
    observed_library = any(frame.function == scope.rsplit(".", 1)[-1] for frame in witness.library_frames)
    has_cfg = bool(node and (node.cfg_prev or node.cfg_next))
    has_dfg = bool(node and node.dfg_sources)
    control_deps = bool(node and node.control_dependencies)
    # The actual dominator relation is computed below in the builder where the
    # subgraph is available.  Keep this local flag false here rather than infer
    # a proof from line ordering.
    return {
        "is_observed_app_call": observed_app,
        "is_observed_library_function": observed_library,
        "is_function_header": bool(re.search(r"\bfunction\b|=>", line)),
        "is_assignment": bool(node and node.node_type in {NodeType.ASSIGNMENT, NodeType.STATE_MUTATION}) or "=" in line,
        "is_call": bool(_CALL_NAME_RE.search(line)),
        "direct_computed_write": direct_write,
        "dynamic_property_call": dynamic_call,
        "dynamic_key_like": dynamic_key,
        "object_receiver_like": object_like,
        "property_write_candidate": property_candidate,
        "inline_conditional_write": inline_conditional,
        "aggregate_write": aggregate_write,
        "value_passthrough_write": value_passthrough,
        "constant_initializer_write": constant_initializer,
        "leaf_write_like": property_candidate and value_passthrough and not inline_conditional and not aggregate_write,
        "unguarded_dynamic_write": property_candidate and not guard_before and not safe_define and not null_proto,
        "dynamic_leaf_write_interaction": property_candidate
        and dynamic_key
        and value_passthrough
        and not inline_conditional
        and not aggregate_write
        and not guard_before
        and not safe_define
        and not null_proto,
        "strong_reserved_guard": strong_guard,
        "guard_before_line": guard_before,
        "partial_prototype_check": _is_partial_proto_check(line) or any(_is_partial_proto_check(x) for x in prior_lines),
        "safe_define_property": safe_define,
        "null_prototype_boundary": null_proto,
        "own_property_check": bool(_OWN_CHECK_RE.search(line)),
        "function_has_export": "module.exports" in function_text or "exports." in function_text,
        "recursive_path_context": any(token in function_text.lower() for token in ("path", "chain", "nested", "cleanroot", "tokey", "keys")),
        "loop_context": any(re.search(r"\b(?:while|for)\b", x) for x in prior_lines),
        "has_dfg": has_dfg,
        "has_cfg_predecessor": has_cfg,
        "has_control_dependency": control_deps,
        "guard_dominates_effect": False,
        "line_after_guard": guard_before and line_num > function_start,
        "is_return": lower.lstrip().startswith("return ") or lower.lstrip() == "return",
        "is_throw": lower.lstrip().startswith("throw "),
        "is_import": lower.lstrip().startswith(("import ", "require(")),
        "uses_key_like_name": any(re.search(rf"\b{re.escape(word)}\b", lower) for word in _KEY_WORDS),
        "uses_value_like_name": any(re.search(rf"\b{re.escape(word)}\b", lower) for word in _VALUE_WORDS),
        "uses_object_like_name": object_like,
        "likely_helper_function": bool(scope and "." not in scope and scope.lower() not in {"handle", "parse", "set"}),
        "is_blank": not bool(line.strip()),
        "guard_distance": guard_distance,
    }


def build_semantic_line_evidence(
    files: Mapping[str, str],
    graph: GlobalCPGGraph,
    witness: InvocationWitness,
    *,
    dependency_files: Optional[Set[str]] = None,
) -> List[SemanticLineEvidence]:
    """Build semantic line records without evaluator-side labels."""

    dependency_set = {str(item).replace("\\", "/") for item in (dependency_files or set())}
    result: List[SemanticLineEvidence] = []
    for file_path, source in sorted(files.items()):
        normalized_path = str(file_path).replace("\\", "/")
        lines = source.splitlines() or [""]
        spans = function_spans(source)
        nodes_by_line = _line_nodes(graph, normalized_path)
        for line_num, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            span = _function_for_line(spans, line_num)
            node_list = nodes_by_line.get(line_num, [])
            function_start = span.start_line if span else line_num
            function_end = span.end_line if span else line_num
            function_text = span.body_text if span else ""
            prior = lines[max(function_start - 1, 0):max(line_num - 1, 0)] if span else lines[:max(line_num - 1, 0)]
            flags = _semantic_line_flags(
                line=line,
                function_text=function_text,
                prior_lines=prior,
                function_start=function_start,
                line_num=line_num,
                node_list=node_list,
                witness=witness,
            )
            subgraph = graph.file_subgraphs.get(normalized_path) or graph.file_subgraphs.get(file_path)
            if subgraph and node_list:
                effect_ids = [node.node_id for node in node_list if node.node_type in {NodeType.STATE_MUTATION, NodeType.SINK_OPERATION}]
                guard_ids = [node.node_id for node in subgraph.nodes.values() if node.node_type == NodeType.GUARD_COND]
                flags["guard_dominates_effect"] = bool(any(
                    subgraph.dominates(guard_id, effect_id)
                    for guard_id in guard_ids
                    for effect_id in effect_ids
                ))
                controlling_guards = [
                    subgraph.nodes.get(guard_id)
                    for node in node_list
                    for guard_id, _branch in node.control_dependencies
                ]
                controlling_guards = [node for node in controlling_guards if node is not None]
                strong_controlling = [node for node in controlling_guards if _guard_node_is_strong(node)]
                lexical_guard_lines = [candidate for candidate in prior if _is_strong_guard(candidate)]
                # A guard only protects the write when the parser placed it on
                # the candidate's actual control-dependency chain.  Merely
                # seeing ``Object.create(null)`` or ``__proto__`` somewhere
                # earlier in the function is intentionally insufficient.
                flags["guard_before_line"] = bool(strong_controlling or lexical_guard_lines)
                guard_lines = [int(node.line_num) for node in strong_controlling]
                if lexical_guard_lines:
                    guard_lines.append(max(function_start, line_num - len(lexical_guard_lines)))
                flags["guard_distance"] = min(
                    float(max(line_num - guard_line, 0)) for guard_line in guard_lines
                ) if guard_lines else 0.0
            semantic_tags = tuple(sorted({
                tag for tag, enabled in {
                    "computed_write": flags["direct_computed_write"],
                    "property_call": flags["dynamic_property_call"],
                    "dynamic_key": flags["dynamic_key_like"],
                    "property_write": flags["property_write_candidate"],
                    "leaf_write": flags["leaf_write_like"],
                    "unguarded_boundary": flags["unguarded_dynamic_write"],
                    "dynamic_leaf_write": flags["dynamic_leaf_write_interaction"],
                    "reserved_guard": flags["strong_reserved_guard"] or flags["guard_before_line"],
                    "safe_boundary": flags["safe_define_property"] or flags["null_prototype_boundary"],
                    "recursive_context": flags["recursive_path_context"],
                    "control_context": flags["has_control_dependency"],
                }.items() if enabled
            }))
            function_length = max(function_end - function_start + 1, 1)
            result.append(SemanticLineEvidence(
                file_path=normalized_path,
                line_num=line_num,
                raw_code=line,
                function_scope=(span.name if span else (str(node_list[0].scope_qualname or "") if node_list else "")),
                function_start_line=function_start,
                function_end_line=function_end,
                function_depth=span.depth if span else 0,
                is_dependency=normalized_path in dependency_set,
                is_application=normalized_path not in dependency_set,
                has_cpg_node=bool(node_list),
                semantic_tags=semantic_tags,
                relative_position=float(line_num - function_start) / float(function_length),
                function_length=min(float(function_length) / 256.0, 1.0),
                cfg_out_degree=min(float(sum(len(node.cfg_next) for node in node_list)) / 4.0, 1.0),
                dfg_count=min(float(sum(len(node.dfg_sources) for node in node_list)) / 8.0, 1.0),
                **flags,
            ))
    return result


def semantic_line_feature_tensor(record: SemanticLineEvidence, *, device: Optional[torch.device] = None) -> Tensor:
    """Encode semantic categories and bounded structural values."""

    values = [float(bool(getattr(record, name))) for name in SEMANTIC_FEATURE_NAMES]
    values.extend([
        float(record.relative_position),
        float(record.function_length),
        float(record.cfg_out_degree),
        float(record.dfg_count),
        min(float(record.function_depth) / 8.0, 1.0),
        min(float(record.guard_distance) / 32.0, 1.0),
        min(float(record.line_num) / 10000.0, 1.0),
        min(float(len(record.raw_code)) / 256.0, 1.0),
    ])
    return torch.tensor(values, dtype=torch.float32, device=device)


class SemanticReachabilityRanker(nn.Module):
    """Small learned ranker over semantic line representations."""

    def __init__(self, feature_dim: int = SEMANTIC_FEATURE_DIM, hidden_dim: int = 96) -> None:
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

    def forward(self, features: Tensor) -> Dict[str, Tensor]:
        hidden = self.encoder(features)
        return {
            "root_cause_logit": self.root_head(hidden).squeeze(-1),
            "call_site_logit": self.call_head(hidden).squeeze(-1),
        }


def _group_pair_loss(scores: Tensor, labels: Tensor) -> Tensor:
    positives = scores[labels > 0.5]
    negatives = scores[labels <= 0.5]
    if positives.numel() == 0 or negatives.numel() == 0:
        return scores.new_zeros(())
    # Every positive line must outrank the hardest negative in its own file
    # group.  This is a ranking objective, not a post-hoc hard rule.
    return F.softplus(1.0 - positives.mean() + negatives.max())


def train_semantic_ranker(
    groups: Sequence[Tuple[Tensor, Tensor, Tensor]],
    *,
    seed: int,
    epochs: int = 120,
    learning_rate: float = 2e-3,
    device: Optional[torch.device] = None,
) -> Tuple[SemanticReachabilityRanker, List[float]]:
    """Train on grouped source cases; labels stay outside model context."""

    if not groups:
        raise ValueError("PG-431 requires at least one training group")
    torch.manual_seed(int(seed))
    target_device = device or groups[0][0].device
    model = SemanticReachabilityRanker().to(target_device)
    prepared = [(x.to(target_device), root.to(target_device).float(), call.to(target_device).float()) for x, root, call in groups]
    all_root = torch.cat([root for _, root, _ in prepared])
    all_call = torch.cat([call for _, _, call in prepared])
    root_training_labels = torch.cat([
        root[x[:, 0] > 0.5]
        for x, root, _call in prepared
        if bool((x[:, 0] > 0.5).any())
    ])
    call_training_labels = torch.cat([
        call[x[:, 1] > 0.5]
        for x, _root, call in prepared
        if bool((x[:, 1] > 0.5).any())
    ])
    pos_root = max(float((root_training_labels > 0.5).sum().item()), 1.0)
    neg_root = max(float((root_training_labels <= 0.5).sum().item()), 1.0)
    pos_call = max(float((call_training_labels > 0.5).sum().item()), 1.0)
    neg_call = max(float((call_training_labels <= 0.5).sum().item()), 1.0)
    root_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg_root / pos_root], device=target_device))
    call_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg_call / pos_call], device=target_device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    history: List[float] = []
    for _ in range(max(int(epochs), 1)):
        model.train()
        root_logits: List[Tensor] = []
        call_logits: List[Tensor] = []
        root_labels: List[Tensor] = []
        call_labels: List[Tensor] = []
        pair_losses: List[Tensor] = []
        for features, root, call in prepared:
            output = model(features)
            # Root localization and application-call localization are two
            # typed candidate spaces.  Sharing the hidden representation is
            # useful, but making the root objective compete with an app call
            # teaches the root head the wrong task.  The role bit is parser /
            # harness metadata, not an evaluator answer.
            dependency_mask = features[:, 0] > 0.5
            application_mask = features[:, 1] > 0.5
            if bool(dependency_mask.any()):
                root_logits.append(output["root_cause_logit"][dependency_mask])
                root_labels.append(root[dependency_mask])
                pair_losses.append(_group_pair_loss(output["root_cause_logit"][dependency_mask], root[dependency_mask]))
            if bool(application_mask.any()):
                call_logits.append(output["call_site_logit"][application_mask])
                call_labels.append(call[application_mask])
        root_loss = root_bce(torch.cat(root_logits), torch.cat(root_labels)) if root_logits else all_root.new_zeros(())
        call_loss = call_bce(torch.cat(call_logits), torch.cat(call_labels)) if call_logits else all_call.new_zeros(())
        pair_loss = torch.stack(pair_losses).mean() if pair_losses else root_loss.new_zeros(())
        loss = root_loss + 0.35 * call_loss + 0.85 * pair_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.detach().item()))
    return model, history


def score_semantic_lines(model: SemanticReachabilityRanker, records: Sequence[SemanticLineEvidence]) -> List[Dict[str, Any]]:
    if not records:
        return []
    device = next(model.parameters()).device
    features = torch.stack([semantic_line_feature_tensor(record, device=device) for record in records])
    model.eval()
    with torch.no_grad():
        output = model(features)
        root = torch.sigmoid(output["root_cause_logit"]).detach().cpu().tolist()
        call = torch.sigmoid(output["call_site_logit"]).detach().cpu().tolist()
    result: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        result.append({
            "file_path": record.file_path,
            "line_num": record.line_num,
            "raw_code": record.raw_code,
            "root_cause_score": round(float(root[index]), 8),
            "call_site_score": round(float(call[index]), 8),
            "semantic_tags": list(record.semantic_tags),
            "evidence": record.to_dict(),
        })
    return result


def top_semantic_ranked(scores: Sequence[Mapping[str, Any]], field: str, k: int = 5) -> List[Dict[str, Any]]:
    return [
        dict(item)
        for item in sorted(
            scores,
            key=lambda item: (-float(item.get(field, 0.0)), str(item.get("file_path")), int(item.get("line_num", 0))),
        )[:max(int(k), 1)]
    ]


__all__ = [
    "FunctionSpan",
    "SEMANTIC_FEATURE_DIM",
    "SEMANTIC_FEATURE_NAMES",
    "SemanticLineEvidence",
    "SemanticReachabilityRanker",
    "build_semantic_line_evidence",
    "extract_complete_function_slice",
    "function_spans",
    "score_semantic_lines",
    "semantic_line_feature_tensor",
    "top_semantic_ranked",
    "train_semantic_ranker",
]
