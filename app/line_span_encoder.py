"""PG-434-LSI Line Span Encoder.

Replaces the flat numeric feature-vector representation layer used in
PG-432/PG-433 with a normalized AST/CPG role-token sequence encoder.

Key design constraints (from PG-434-LSI specification):

* Max 96 span tokens; exceeding that is a hard failure (no silent truncation).
* All identifiers projected to role tokens: KEY_VAR, OBJECT_VAR, VALUE_VAR,
  INDEX_VAR, HELPER_VAR, ARGV_VAR, CONFIG_VAR.
* String / numeric constants normalised: LITERAL_STR, LITERAL_NUM,
  LITERAL_BOOL, LITERAL_NULL.
* No absolute line numbers in the encoded sequence.
* Forbidden from model context: package name, version, CVE/advisory, absolute
  file path, root marker, expected line, vulnerable/fixed role, evaluator
  answer.
* No post-inference projectors, hard-coded repairs, or rule patches.

Architecture:

  normalized AST/CPG span tokens
      → token embedding  (d_model=96)
      → 2-layer BiGRU    (hidden=48 each direction → 96 concat)
      → max-pool over sequence
      → LayerNorm + Linear  → 96-d line representation
      → existing root_cause / call_site heads  (unchanged from PG-433)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Token vocabulary
# ---------------------------------------------------------------------------

MAX_SPAN_TOKENS: int = 96
SPAN_EMBED_DIM: int = 96

ROLE_TOKENS: Dict[str, int] = {
    "<PAD>": 0,
    "<UNK>": 1,
    "<BOS>": 2,
    "<EOS>": 3,
    # Identifier role tokens
    "OBJECT_VAR": 4,
    "KEY_VAR": 5,
    "VALUE_VAR": 6,
    "INDEX_VAR": 7,
    "HELPER_VAR": 8,
    "ARGV_VAR": 9,
    "CONFIG_VAR": 10,
    # Literal role tokens
    "LITERAL_STR": 11,
    "LITERAL_NUM": 12,
    "LITERAL_BOOL": 13,
    "LITERAL_NULL": 14,
    # Operator role tokens
    "OP_ASSIGN": 15,
    "OP_COMPUTED_ASSIGN": 16,
    "OP_EQ": 17,
    "OP_NEQ": 18,
    "OP_STRICT_EQ": 19,
    "OP_STRICT_NEQ": 20,
    "OP_LOGICAL_AND": 21,
    "OP_LOGICAL_OR": 22,
    "OP_PROP_ACCESS": 23,
    "OP_COMPUTED_ACCESS": 24,
    "OP_CALL": 25,
    "OP_ARRAY_PUSH": 26,
    "OP_SPREAD": 27,
    "OP_CONCAT": 28,
    # Keyword role tokens
    "KEYWORD_IF": 29,
    "KEYWORD_ELSE": 30,
    "KEYWORD_RETURN": 31,
    "KEYWORD_THROW": 32,
    "KEYWORD_FUNCTION": 33,
    "KEYWORD_FOR": 34,
    "KEYWORD_WHILE": 35,
    "KEYWORD_VAR": 36,
    # Guard / structural role tokens
    "GUARD_PROTO_CHECK": 37,
    "GUARD_TYPEOF_CHECK": 38,
    "GUARD_ARRAY_CHECK": 39,
    "GUARD_BOUNDS_CHECK": 40,
    "GUARD_OWN_PROP_CHECK": 41,
    "SAFE_DEFINE_PROPERTY": 42,
    "NULL_PROTO_BOUNDARY": 43,
    # CFG / DFG structural tokens
    "CFG_JOIN": 44,
    "DFG_SOURCE": 45,
    "DFG_SINK": 46,
    # Function-local structural tokens
    "FUNC_ENTRY": 47,
    "FUNC_EXIT": 48,
    "LOOP_BODY": 49,
    "CONDITIONAL_BODY": 50,
    # Value shape tokens (distinguish constant-init from passthrough writes)
    "OP_CONST_INIT": 51,   # = {} or = [] (constant object/array initializer)
    # Context markers.  They identify relative sequence structure only; no
    # absolute source line or evaluator-side target identity is encoded.
    "SPAN_CONTEXT": 52,
    "SPAN_TARGET": 53,
    "SPAN_FUNCTION_START": 54,
    "SPAN_FUNCTION_END": 55,
}

VOCAB_SIZE: int = len(ROLE_TOKENS)

# ---------------------------------------------------------------------------
# Private patterns (no package/version identifiers; pure syntax)
# ---------------------------------------------------------------------------

_BRACKET_ASSIGN = re.compile(r"\[\s*[^\]]+\s*\]\s*=")
_DOT_ASSIGN = re.compile(r"\.\w+\s*=")
_PUSH = re.compile(r"\.push\s*\(")
_SPREAD = re.compile(r"\.\.\.")
_CONCAT = re.compile(r"\.concat\s*\(")
_DEFINE_PROP = re.compile(r"\bObject\s*\.\s*defineProperty\s*\(")
_NULL_PROTO = re.compile(r"\bObject\s*\.\s*create\s*\(\s*null\s*\)")
_OWN_PROP = re.compile(r"\bhasOwnProperty\b|\bObject\s*\.\s*hasOwn\b")
_TYPEOF = re.compile(r"\btypeof\s+")
_ARRAY_IS_ARRAY = re.compile(r"\bArray\s*\.\s*isArray\s*\(")
_CALL_EXPR = re.compile(r"\b[A-Za-z_$][\w$]*\s*\(")
_LITERAL_BOOL = re.compile(r"\btrue\b|\bfalse\b")
_LITERAL_NULL = re.compile(r"\bnull\b|\bundefined\b")
_LITERAL_STR = re.compile(r"""(['"])(?:\\.|(?!\1).)*\1|`(?:[^`\\]|\\.)*`""")
_LITERAL_NUM = re.compile(r"\b\d+(?:\.\d+)?\b")
# Constant initializer RHS: = {} or = [] (object/array literal with no variable)
_CONST_INIT = re.compile(r"=\s*(?:\{\s*\}|\[\s*\])")
# Proto-pollution guard markers
_PROTO_CHECK = re.compile(
    r"__proto__|constructor|prototype|isConstructorOrProto",
    re.IGNORECASE,
)


class LineSpanTokenError(ValueError):
    """Raised when a span exceeds MAX_SPAN_TOKENS (hard failure)."""


class LineSpanTokenizer:
    """Converts a raw JavaScript source line into a normalized role-token sequence.

    The tokenizer operates at the syntax/role level only.  It never emits
    absolute line numbers, package names, versions, CVE identifiers, or any
    evaluator-side verdict label.

    Identifier role assignment follows a conservative heuristic based on the
    common naming conventions observed in the four PG-430 package families.
    """

    # Name-based role heuristics (applied to lower-cased identifiers)
    _KEY_WORDS: Tuple[str, ...] = (
        "key", "prop", "property", "name", "field", "root", "path",
        "chain", "cleanroot",
    )
    _OBJECT_WORDS: Tuple[str, ...] = (
        "obj", "object", "parent", "target", "nested", "holder",
        "receiver", "acc", "result",
    )
    _VALUE_WORDS: Tuple[str, ...] = (
        "value", "val", "leaf", "newvalue", "data", "input", "replacement",
    )
    _ARGV_WORDS: Tuple[str, ...] = ("argv", "args", "arg", "opts", "options")
    _CONFIG_WORDS: Tuple[str, ...] = ("config", "conf", "settings", "params")
    _INDEX_WORDS: Tuple[str, ...] = ("i", "j", "k", "idx", "index")

    def _id_role(self, name: str) -> str:
        """Map a normalised identifier to its semantic role token."""
        low = name.lower()
        if any(w in low for w in self._KEY_WORDS):
            return "KEY_VAR"
        if any(w in low for w in self._OBJECT_WORDS):
            return "OBJECT_VAR"
        if any(w in low for w in self._VALUE_WORDS):
            return "VALUE_VAR"
        if any(w in low for w in self._ARGV_WORDS):
            return "ARGV_VAR"
        if any(w in low for w in self._CONFIG_WORDS):
            return "CONFIG_VAR"
        if any(w in low for w in self._INDEX_WORDS):
            return "INDEX_VAR"
        return "HELPER_VAR"

    def tokenize_line(
        self,
        raw_code: str,
        *,
        guard_before: bool = False,
        in_loop: bool = False,
        in_function: bool = True,
        dfg_source: bool = False,
        cfg_successor_types: Sequence[str] = (),
    ) -> List[str]:
        """Tokenize one source line into normalized role tokens.

        Parameters
        ----------
        raw_code:
            Stripped source text of the target line (no absolute line number).
        guard_before:
            True when a proto-pollution guard precedes this line within the
            same function scope (CFG predecessor context).
        in_loop:
            True when the line is inside a loop construct.
        in_function:
            True when the line is inside any function body.
        dfg_source:
            True when a DFG edge marks this line as a data source for a
            downstream sink.
        cfg_successor_types:
            Sequence of CFG successor node type strings for the current line.

        Returns
        -------
        List[str]
            Sequence of role token strings starting with ``<BOS>`` and ending
            with ``<EOS>``.  Never longer than MAX_SPAN_TOKENS.

        Raises
        ------
        LineSpanTokenError
            If the generated sequence would exceed MAX_SPAN_TOKENS.
        """
        code = raw_code.strip()
        tokens: List[str] = ["<BOS>"]

        # -- structural context tokens --
        if in_function:
            tokens.append("FUNC_ENTRY")
        if in_loop:
            tokens.append("LOOP_BODY")

        # -- guard / structural safety tokens --
        if _PROTO_CHECK.search(code):
            tokens.append("GUARD_PROTO_CHECK")
        if _TYPEOF.search(code):
            tokens.append("GUARD_TYPEOF_CHECK")
        if _ARRAY_IS_ARRAY.search(code):
            tokens.append("GUARD_ARRAY_CHECK")
        if _OWN_PROP.search(code):
            tokens.append("GUARD_OWN_PROP_CHECK")
        if _DEFINE_PROP.search(code):
            tokens.append("SAFE_DEFINE_PROPERTY")
        if _NULL_PROTO.search(code):
            tokens.append("NULL_PROTO_BOUNDARY")

        # -- guard-before context (CFG predecessor summary) --
        if guard_before:
            tokens.append("GUARD_BOUNDS_CHECK")

        # -- DFG / CFG structural tokens --
        if dfg_source:
            tokens.append("DFG_SOURCE")
        if any("return" in t.lower() for t in cfg_successor_types):
            tokens.append("DFG_SINK")

        # -- keyword tokens --
        stripped = code.lstrip()
        if stripped.startswith(("if ", "if(")):
            tokens.append("KEYWORD_IF")
        elif stripped.startswith(("else ", "} else")):
            tokens.append("KEYWORD_ELSE")
        if stripped.startswith(("for ", "for(")):
            tokens.append("KEYWORD_FOR")
        if stripped.startswith(("while ", "while(")):
            tokens.append("KEYWORD_WHILE")
        if re.match(r"^\s*\breturn\b", code):
            tokens.append("KEYWORD_RETURN")
        if re.match(r"^\s*\bthrow\b", code):
            tokens.append("KEYWORD_THROW")
        if re.search(r"\bfunction\b|=>", code):
            tokens.append("KEYWORD_FUNCTION")
        if re.match(r"^\s*(?:var|let|const)\b", code):
            tokens.append("KEYWORD_VAR")

        # -- assignment pattern tokens --
        is_const_init = bool(_CONST_INIT.search(code))
        rhs_token = "OP_CONST_INIT" if is_const_init else "VALUE_VAR"
        if _BRACKET_ASSIGN.search(code):
            # Computed-property write: obj[key] = value  OR  obj[key] = {}
            tokens.extend(["OBJECT_VAR", "OP_COMPUTED_ACCESS", "KEY_VAR", "OP_COMPUTED_ASSIGN", rhs_token])
        elif _DOT_ASSIGN.search(code):
            # Dot-property write: obj.key = value
            tokens.extend(["OBJECT_VAR", "OP_PROP_ACCESS", "KEY_VAR", "OP_ASSIGN", rhs_token])
        elif _PUSH.search(code):
            tokens.extend(["OBJECT_VAR", "OP_ARRAY_PUSH", "VALUE_VAR"])
        elif _CONCAT.search(code):
            tokens.extend(["OBJECT_VAR", "OP_CONCAT", "VALUE_VAR"])
        elif re.search(r"\b\w+\s*=\s*", code):
            # Simple variable assignment
            tokens.extend(["HELPER_VAR", "OP_ASSIGN", rhs_token])

        # -- call expression --
        if _CALL_EXPR.search(code) and "OP_ARRAY_PUSH" not in tokens and "OP_CONCAT" not in tokens:
            tokens.extend(["HELPER_VAR", "OP_CALL", "VALUE_VAR"])


        # -- spread / rest operator --
        if _SPREAD.search(code):
            tokens.append("OP_SPREAD")

        # -- literal tokens --
        if _LITERAL_BOOL.search(code):
            tokens.append("LITERAL_BOOL")
        if _LITERAL_NULL.search(code):
            tokens.append("LITERAL_NULL")
        if _LITERAL_STR.search(code):
            tokens.append("LITERAL_STR")
        if _LITERAL_NUM.search(code):
            tokens.append("LITERAL_NUM")

        # -- comparison operator tokens --
        if "!==" in code:
            tokens.append("OP_STRICT_NEQ")
        elif "!=" in code:
            tokens.append("OP_NEQ")
        if "===" in code:
            tokens.append("OP_STRICT_EQ")
        elif "==" in code:
            tokens.append("OP_EQ")
        if "&&" in code:
            tokens.append("OP_LOGICAL_AND")
        if "||" in code:
            tokens.append("OP_LOGICAL_OR")

        tokens.append("<EOS>")

        if len(tokens) > MAX_SPAN_TOKENS:
            raise LineSpanTokenError(
                f"Span exceeded MAX_SPAN_TOKENS: got {len(tokens)}, max is {MAX_SPAN_TOKENS}.  "
                f"Source line (first 80 chars): {raw_code[:80]!r}"
            )
        return tokens

    def encode(self, tokens: Sequence[str]) -> Tensor:
        """Map role token strings to integer indices.

        Unknown tokens map to ``<UNK>`` (index 1).  The returned tensor has
        dtype ``torch.long`` and shape ``(len(tokens),)``.
        """
        indices = [ROLE_TOKENS.get(t, ROLE_TOKENS["<UNK>"]) for t in tokens]
        return torch.tensor(indices, dtype=torch.long)

    def tokenize_and_encode(self, raw_code: str, **kwargs: Any) -> Tensor:
        """Convenience: tokenize then encode in one call."""
        return self.encode(self.tokenize_line(raw_code, **kwargs))

    def tokenize_context(
        self,
        lines: Sequence[str],
        target_index: int,
        *,
        guard_before: Optional[Sequence[bool]] = None,
        in_loop: Optional[Sequence[bool]] = None,
        dfg_source: Optional[Sequence[bool]] = None,
        max_tokens: Optional[int] = None,
    ) -> List[str]:
        """Encode a bounded, line-ordered local span around one target.

        ``target_index`` is a relative position inside the supplied window,
        not an absolute source line.  The caller chooses the window; this
        helper refuses a resulting sequence over the requested capacity
        rather than silently dropping context.  The default remains the
        historical single-span capacity so existing PG-434 callers retain
        their contract; long-context experiments must pass an explicit
        ``max_tokens``.
        """

        if not lines:
            raise LineSpanTokenError("context span must contain at least one line")
        if not 0 <= int(target_index) < len(lines):
            raise LineSpanTokenError("target_index is outside the context span")
        guard_values = list(guard_before or [False] * len(lines))
        loop_values = list(in_loop or [False] * len(lines))
        dfg_values = list(dfg_source or [False] * len(lines))
        if not (len(guard_values) == len(loop_values) == len(dfg_values) == len(lines)):
            raise LineSpanTokenError("context metadata length does not match lines")

        tokens: List[str] = ["<BOS>", "SPAN_FUNCTION_START"]
        for index, line in enumerate(lines):
            tokens.append("SPAN_TARGET" if index == int(target_index) else "SPAN_CONTEXT")
            line_tokens = self.tokenize_line(
                line,
                guard_before=bool(guard_values[index]),
                in_loop=bool(loop_values[index]),
                in_function=False,
                dfg_source=bool(dfg_values[index]),
            )
            # Keep one enclosing BOS/EOS pair for the complete span.
            tokens.extend(line_tokens[1:-1])
        tokens.extend(["SPAN_FUNCTION_END", "<EOS>"])
        capacity = MAX_SPAN_TOKENS if max_tokens is None else int(max_tokens)
        if capacity <= 0:
            raise LineSpanTokenError("context capacity must be positive")
        if len(tokens) > capacity:
            raise LineSpanTokenError(
                f"Span context exceeded MAX_SPAN_TOKENS: got {len(tokens)}, "
                f"max is {capacity}"
            )
        return tokens


# ---------------------------------------------------------------------------
# Span encoder neural module
# ---------------------------------------------------------------------------


class LineSpanEncoder(nn.Module):
    """Bidirectional-GRU line representation encoder.

    Architecture
    ------------
    input_ids  : (B, S) long tensor of role-token indices
    mask       : (B, S) bool tensor (True = valid position)

    embedding  : (B, S, d_model)
    bi-GRU     : d_model → d_model (hidden = d_model // 2 per direction × 2)
    max-pool   : (B, d_model)
    LayerNorm + Linear : (B, d_model)

    The two output heads (root_cause, call_site) are attached externally by
    ``LineSpanRanker`` so that the PG-433 training loop can be reused
    without modification.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = SPAN_EMBED_DIM,
        num_layers: int = 2,
        graph_feature_dim: int = 0,
    ) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for BiGRU; got {d_model}")
        self.d_model = int(d_model)
        self.graph_feature_dim = int(graph_feature_dim)
        self.embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=ROLE_TOKENS["<PAD>"]
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, input_ids: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Encode a batch of token sequences.

        Parameters
        ----------
        input_ids : (B, S) long
        mask      : (B, S) bool, True for valid positions (optional)

        Returns
        -------
        Tensor : (B, d_model)
        """
        emb = self.embedding(input_ids)             # (B, S, d)
        out, _ = self.gru(emb)                      # (B, S, d)
        if mask is not None:
            out = out.masked_fill(~mask.unsqueeze(-1), -1e4)
        pooled = torch.max(out, dim=1)[0]           # (B, d)
        return self.norm(self.proj(pooled))         # (B, d)


# ---------------------------------------------------------------------------
# Collation helper
# ---------------------------------------------------------------------------


def collate_span_batch(
    sequences: Sequence[Tensor],
    *,
    device: Optional[torch.device] = None,
    max_tokens: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Pad a list of 1-D token index tensors to a (B, S_max) batch.

    Parameters
    ----------
    sequences : list of 1-D long tensors, each of length S_i ≤ capacity
    device    : optional target device
    max_tokens: optional batch capacity.  When omitted, the historical
        ``MAX_SPAN_TOKENS`` capacity is used.

    Returns
    -------
    input_ids : (B, S_max) long
    mask      : (B, S_max) bool  (True = valid)

    Raises
    ------
    LineSpanTokenError
        If any sequence is longer than MAX_SPAN_TOKENS.
    """
    capacity = MAX_SPAN_TOKENS if max_tokens is None else int(max_tokens)
    if capacity <= 0:
        raise LineSpanTokenError("batch capacity must be positive")
    for i, seq in enumerate(sequences):
        if seq.shape[0] > capacity:
            raise LineSpanTokenError(
                f"sequences[{i}] has length {seq.shape[0]} > capacity={capacity}"
            )
    max_len = max(seq.shape[0] for seq in sequences)
    batch_size = len(sequences)
    pad_id = ROLE_TOKENS["<PAD>"]
    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    for i, seq in enumerate(sequences):
        length = seq.shape[0]
        input_ids[i, :length] = seq
        mask[i, :length] = True
    if device is not None:
        input_ids = input_ids.to(device)
        mask = mask.to(device)
    return input_ids, mask


# ---------------------------------------------------------------------------
# Full ranker: span encoder + existing output heads
# ---------------------------------------------------------------------------


class LineSpanRanker(nn.Module):
    """Full PG-434 ranker: LineSpanEncoder + root_cause + call_site heads.

    Drop-in replacement for ``SemanticReachabilityRanker`` (PG-431/PG-432/
    PG-433).  Same two scalar output logits; different representation layer.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = SPAN_EMBED_DIM,
        num_layers: int = 2,
        graph_feature_dim: int = 0,
    ) -> None:
        super().__init__()
        self.graph_feature_dim = int(graph_feature_dim)
        self.encoder = LineSpanEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            graph_feature_dim=self.graph_feature_dim,
        )
        hidden = d_model // 2
        self.shared_proj = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
        )
        self.graph_proj = (
            nn.Linear(self.graph_feature_dim, d_model)
            if self.graph_feature_dim > 0
            else None
        )
        self.root_head = nn.Linear(hidden, 1)
        self.call_head = nn.Linear(hidden, 1)

    def forward(
        self,
        input_ids: Tensor,
        mask: Optional[Tensor] = None,
        graph_features: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Forward pass.

        Parameters
        ----------
        input_ids : (B, S) long
        mask      : (B, S) bool optional

        Returns
        -------
        dict with keys:
            "root_cause_logit" : (B,)
            "call_site_logit"  : (B,)
        """
        encoded = self.encoder(input_ids, mask)       # (B, d)
        if graph_features is not None:
            if self.graph_proj is None:
                raise ValueError("graph_features supplied to a graph-disabled ranker")
            if graph_features.shape[-1] != self.graph_feature_dim:
                raise ValueError(
                    f"graph feature width mismatch: got {graph_features.shape[-1]}, "
                    f"expected {self.graph_feature_dim}"
                )
            encoded = encoded + self.graph_proj(graph_features.to(encoded.dtype))
        elif self.graph_proj is not None:
            raise ValueError("graph-enabled ranker requires graph_features")
        hidden = self.shared_proj(encoded)            # (B, d//2)
        return {
            "root_cause_logit": self.root_head(hidden).squeeze(-1),
            "call_site_logit": self.call_head(hidden).squeeze(-1),
        }


__all__ = [
    "MAX_SPAN_TOKENS",
    "SPAN_EMBED_DIM",
    "VOCAB_SIZE",
    "ROLE_TOKENS",
    "LineSpanTokenError",
    "LineSpanTokenizer",
    "LineSpanEncoder",
    "LineSpanRanker",
    "collate_span_batch",
]
