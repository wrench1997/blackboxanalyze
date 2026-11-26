"""Alpha-normalised JavaScript tokens for long-context source localisation.

PG-438 proved that context length and positional encoding were not the main
limitation.  The historical role tokenizer also discarded identifier
identity: two different variables and repeated uses of the same variable were
projected to the same coarse role tokens.  That makes source-level dataflow
unobservable to a sequence model.

This module keeps identifiers anonymous while preserving equality inside one
function.  Variables and static properties are assigned deterministic slots
in first-occurrence order.  Consistent alpha-renaming therefore leaves the
token sequence unchanged, while changing which value reaches a computed write
changes the sequence.  Raw identifier text, package names, versions, advisory
text, paths, labels and evaluator answers never enter the vocabulary.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor

from app.line_span_encoder import ROLE_TOKENS, LineSpanTokenError, collate_span_batch
from app.sliding_transformer_span_encoder import (
    DEFAULT_WINDOW_STRIDE,
    DEFAULT_WINDOW_TOKENS,
    MAX_LONG_CONTEXT_TOKENS,
    LongCodeContextBuilder,
    LongContextMetadata,
)


MAX_VARIABLE_SLOTS = 64
MAX_PROPERTY_SLOTS = 32


def _extended_vocabulary() -> Dict[str, int]:
    vocabulary = dict(ROLE_TOKENS)

    def add(name: str) -> None:
        if name not in vocabulary:
            vocabulary[name] = len(vocabulary)

    for name in (
        "PAREN_OPEN",
        "PAREN_CLOSE",
        "BRACE_OPEN",
        "BRACE_CLOSE",
        "BRACKET_OPEN",
        "BRACKET_CLOSE",
        "COMMA",
        "SEMICOLON",
        "COLON",
        "QUESTION",
        "OP_ADD",
        "OP_SUB",
        "OP_MUL",
        "OP_DIV",
        "OP_MOD",
        "OP_LT",
        "OP_GT",
        "OP_LTE",
        "OP_GTE",
        "OP_NOT",
        "OP_INCREMENT",
        "OP_DECREMENT",
        "OP_ARROW",
        "OP_OPTIONAL_CHAIN",
        "KEYWORD_SWITCH",
        "KEYWORD_CASE",
        "KEYWORD_BREAK",
        "KEYWORD_CONTINUE",
        "KEYWORD_NEW",
        "KEYWORD_TYPEOF",
        "KEYWORD_IN",
        "KEYWORD_OF",
        "KEYWORD_DELETE",
        "KEYWORD_AWAIT",
        "KEYWORD_ASYNC",
        "BUILTIN_OBJECT",
        "BUILTIN_ARRAY",
        "BUILTIN_PRIMITIVE",
        "RESERVED_KEY_LITERAL",
        "IDENTIFIER_OVERFLOW",
        "PROPERTY_OVERFLOW",
    ):
        add(name)
    for index in range(MAX_VARIABLE_SLOTS):
        add(f"VAR_{index:02d}")
    for index in range(MAX_PROPERTY_SLOTS):
        add(f"PROP_{index:02d}")
    return vocabulary


IDENTIFIER_ROLE_TOKENS: Dict[str, int] = _extended_vocabulary()
IDENTIFIER_VOCAB_SIZE = len(IDENTIFIER_ROLE_TOKENS)


_TOKEN_RE = re.compile(
    r"""
    (?P<SPACE>\s+)
  | (?P<LINE_COMMENT>//[^\n]*)
  | (?P<BLOCK_COMMENT>/\*.*?\*/)
  | (?P<TEMPLATE>`(?:\\.|[^`\\])*`)
  | (?P<STRING>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")
  | (?P<NUMBER>\b(?:0[xX][0-9A-Fa-f]+|0[bB][01]+|\d+(?:\.\d+)?)\b)
  | (?P<IDENT>[A-Za-z_$][A-Za-z0-9_$]*)
  | (?P<OP>===|!==|=>|\?\.|\+\+|--|&&|\|\||==|!=|<=|>=|\*\*|\+=|-=|\*=|/=|\.\.\.)
  | (?P<PUNCT>[(){}\[\],;:.?=+\-*/%<>!])
  | (?P<OTHER>.)
    """,
    re.DOTALL | re.VERBOSE,
)


_KEYWORDS: Mapping[str, str] = {
    "if": "KEYWORD_IF",
    "else": "KEYWORD_ELSE",
    "return": "KEYWORD_RETURN",
    "throw": "KEYWORD_THROW",
    "function": "KEYWORD_FUNCTION",
    "for": "KEYWORD_FOR",
    "while": "KEYWORD_WHILE",
    "var": "KEYWORD_VAR",
    "let": "KEYWORD_VAR",
    "const": "KEYWORD_VAR",
    "switch": "KEYWORD_SWITCH",
    "case": "KEYWORD_CASE",
    "break": "KEYWORD_BREAK",
    "continue": "KEYWORD_CONTINUE",
    "new": "KEYWORD_NEW",
    "typeof": "KEYWORD_TYPEOF",
    "in": "KEYWORD_IN",
    "of": "KEYWORD_OF",
    "delete": "KEYWORD_DELETE",
    "await": "KEYWORD_AWAIT",
    "async": "KEYWORD_ASYNC",
    "true": "LITERAL_BOOL",
    "false": "LITERAL_BOOL",
    "null": "LITERAL_NULL",
    "undefined": "LITERAL_NULL",
}

_BUILTINS: Mapping[str, str] = {
    "Object": "BUILTIN_OBJECT",
    "Array": "BUILTIN_ARRAY",
    "String": "BUILTIN_PRIMITIVE",
    "Number": "BUILTIN_PRIMITIVE",
    "Boolean": "BUILTIN_PRIMITIVE",
}

_OPERATORS: Mapping[str, str] = {
    "=": "OP_ASSIGN",
    "===": "OP_STRICT_EQ",
    "!==": "OP_STRICT_NEQ",
    "==": "OP_EQ",
    "!=": "OP_NEQ",
    "&&": "OP_LOGICAL_AND",
    "||": "OP_LOGICAL_OR",
    ".": "OP_PROP_ACCESS",
    "?.": "OP_OPTIONAL_CHAIN",
    "(": "PAREN_OPEN",
    ")": "PAREN_CLOSE",
    "{": "BRACE_OPEN",
    "}": "BRACE_CLOSE",
    "[": "BRACKET_OPEN",
    "]": "BRACKET_CLOSE",
    ",": "COMMA",
    ";": "SEMICOLON",
    ":": "COLON",
    "?": "QUESTION",
    "+": "OP_ADD",
    "-": "OP_SUB",
    "*": "OP_MUL",
    "/": "OP_DIV",
    "%": "OP_MOD",
    "<": "OP_LT",
    ">": "OP_GT",
    "<=": "OP_LTE",
    ">=": "OP_GTE",
    "!": "OP_NOT",
    "++": "OP_INCREMENT",
    "--": "OP_DECREMENT",
    "=>": "OP_ARROW",
    "...": "OP_SPREAD",
    "+=": "OP_ASSIGN",
    "-=": "OP_ASSIGN",
    "*=": "OP_ASSIGN",
    "/=": "OP_ASSIGN",
    "**": "OP_MUL",
}

_RESERVED_KEYS = frozenset({"__proto__", "prototype", "constructor"})


@dataclass(frozen=True)
class _Lexeme:
    kind: str
    value: str
    line_index: int


@dataclass(frozen=True)
class IdentifierSlots:
    variables: Mapping[str, int]
    properties: Mapping[str, int]


class AlphaIdentifierTokenizer:
    """Lex JavaScript and emit alpha-normalised, line-ordered tokens."""

    vocabulary = IDENTIFIER_ROLE_TOKENS

    @staticmethod
    def _lex(lines: Sequence[str]) -> List[_Lexeme]:
        source = "\n".join(str(line) for line in lines)
        lexemes: List[_Lexeme] = []
        line_index = 0
        cursor = 0
        for match in _TOKEN_RE.finditer(source):
            if match.start() > cursor:
                line_index += source[cursor : match.start()].count("\n")
            kind = str(match.lastgroup or "OTHER")
            value = match.group(0)
            start_line = line_index
            line_index += value.count("\n")
            cursor = match.end()
            if kind not in {"SPACE", "LINE_COMMENT", "BLOCK_COMMENT"}:
                lexemes.append(_Lexeme(kind=kind, value=value, line_index=start_line))
        return lexemes

    @staticmethod
    def _is_property(lexemes: Sequence[_Lexeme], index: int) -> bool:
        previous = lexemes[index - 1].value if index > 0 else ""
        following = lexemes[index + 1].value if index + 1 < len(lexemes) else ""
        return previous in {".", "?."} or following == ":"

    def build_identifier_slots(self, lines: Sequence[str]) -> IdentifierSlots:
        lexemes = self._lex(lines)
        variables: Dict[str, int] = {}
        properties: Dict[str, int] = {}
        for index, lexeme in enumerate(lexemes):
            if lexeme.kind != "IDENT":
                continue
            if lexeme.value in _KEYWORDS or lexeme.value in _BUILTINS:
                continue
            target = properties if self._is_property(lexemes, index) else variables
            if lexeme.value not in target:
                target[lexeme.value] = len(target)
        return IdentifierSlots(variables=variables, properties=properties)

    @staticmethod
    def _identifier_token(name: str, *, property_name: bool, slots: IdentifierSlots) -> str:
        mapping = slots.properties if property_name else slots.variables
        slot = mapping.get(name)
        if slot is None:
            return "PROPERTY_OVERFLOW" if property_name else "IDENTIFIER_OVERFLOW"
        limit = MAX_PROPERTY_SLOTS if property_name else MAX_VARIABLE_SLOTS
        if int(slot) >= limit:
            return "PROPERTY_OVERFLOW" if property_name else "IDENTIFIER_OVERFLOW"
        return f"PROP_{int(slot):02d}" if property_name else f"VAR_{int(slot):02d}"

    @staticmethod
    def _literal_token(value: str) -> str:
        if value.startswith(("'", '"')) and value.endswith(("'", '"')):
            content = value[1:-1].lower()
            if content in _RESERVED_KEYS:
                return "RESERVED_KEY_LITERAL"
        return "LITERAL_STR"

    def tokenize_context(
        self,
        lines: Sequence[str],
        target_index: int,
        *,
        guard_before: Optional[Sequence[bool]] = None,
        in_loop: Optional[Sequence[bool]] = None,
        dfg_source: Optional[Sequence[bool]] = None,
        max_tokens: Optional[int] = None,
        identifier_slots: Optional[IdentifierSlots] = None,
    ) -> List[str]:
        if not lines:
            raise LineSpanTokenError("context span must contain at least one line")
        if not 0 <= int(target_index) < len(lines):
            raise LineSpanTokenError("target_index is outside context span")
        guards = list(guard_before or [False] * len(lines))
        loops = list(in_loop or [False] * len(lines))
        dfg = list(dfg_source or [False] * len(lines))
        if not (len(guards) == len(loops) == len(dfg) == len(lines)):
            raise LineSpanTokenError("context metadata length does not match lines")

        slots = identifier_slots or self.build_identifier_slots(lines)
        lexemes = self._lex(lines)
        by_line: List[List[Tuple[int, _Lexeme]]] = [[] for _ in lines]
        for index, lexeme in enumerate(lexemes):
            if 0 <= lexeme.line_index < len(by_line):
                by_line[lexeme.line_index].append((index, lexeme))

        tokens: List[str] = ["<BOS>", "SPAN_FUNCTION_START"]
        for line_index in range(len(lines)):
            tokens.append("SPAN_TARGET" if line_index == int(target_index) else "SPAN_CONTEXT")
            if guards[line_index]:
                tokens.append("GUARD_BOUNDS_CHECK")
            if loops[line_index]:
                tokens.append("LOOP_BODY")
            if dfg[line_index]:
                tokens.append("DFG_SOURCE")
            for global_index, lexeme in by_line[line_index]:
                if lexeme.kind == "IDENT":
                    if lexeme.value in _KEYWORDS:
                        tokens.append(_KEYWORDS[lexeme.value])
                    elif lexeme.value in _BUILTINS:
                        tokens.append(_BUILTINS[lexeme.value])
                    else:
                        tokens.append(
                            self._identifier_token(
                                lexeme.value,
                                property_name=self._is_property(lexemes, global_index),
                                slots=slots,
                            )
                        )
                elif lexeme.kind in {"STRING", "TEMPLATE"}:
                    tokens.append(self._literal_token(lexeme.value))
                elif lexeme.kind == "NUMBER":
                    tokens.append("LITERAL_NUM")
                elif lexeme.kind in {"OP", "PUNCT"}:
                    tokens.append(_OPERATORS.get(lexeme.value, "<UNK>"))
                else:
                    tokens.append("<UNK>")
        tokens.extend(["SPAN_FUNCTION_END", "<EOS>"])
        capacity = MAX_LONG_CONTEXT_TOKENS if max_tokens is None else int(max_tokens)
        if len(tokens) > capacity:
            raise LineSpanTokenError(
                f"identifier-aware context exceeded capacity: {len(tokens)} > {capacity}"
            )
        return tokens

    def encode(self, tokens: Sequence[str]) -> Tensor:
        unknown = IDENTIFIER_ROLE_TOKENS["<UNK>"]
        return torch.tensor(
            [IDENTIFIER_ROLE_TOKENS.get(token, unknown) for token in tokens],
            dtype=torch.long,
        )


class IdentifierAwareLongContextBuilder(LongCodeContextBuilder):
    """Build long contexts with stable alpha slots under order interventions."""

    def __init__(
        self,
        *,
        max_context_tokens: int = MAX_LONG_CONTEXT_TOKENS,
        window_tokens: int = DEFAULT_WINDOW_TOKENS,
        window_stride: int = DEFAULT_WINDOW_STRIDE,
    ) -> None:
        super().__init__(
            tokenizer=AlphaIdentifierTokenizer(),
            max_context_tokens=max_context_tokens,
            window_tokens=window_tokens,
            window_stride=window_stride,
        )

    def build_one(
        self,
        records: Sequence[object],
        target_index: int,
        *,
        shuffle_non_target: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, LongContextMetadata]:
        if not records:
            raise LineSpanTokenError("cannot build long context for empty records")
        if not 0 <= int(target_index) < len(records):
            raise LineSpanTokenError("target_index is outside records")

        canonical = list(self._scope_indices(records, int(target_index)))
        target_position = canonical.index(int(target_index))
        canonical_lines = [str(getattr(records[index], "raw_code", "")) for index in canonical]
        slots = self.tokenizer.build_identifier_slots(canonical_lines)
        scoped = list(canonical)
        if shuffle_non_target and len(scoped) > 2:
            others = [index for position, index in enumerate(scoped) if position != target_position]
            permutation = torch.randperm(len(others), generator=generator).tolist()
            shuffled = [others[index] for index in permutation]
            iterator = iter(shuffled)
            scoped = [
                index if position == target_position else next(iterator)
                for position, index in enumerate(scoped)
            ]

        lines = [str(getattr(records[index], "raw_code", "")) for index in scoped]
        tokens = self.tokenizer.tokenize_context(
            lines,
            target_position,
            guard_before=[bool(getattr(records[index], "guard_before_line", False)) for index in scoped],
            in_loop=[bool(getattr(records[index], "loop_context", False)) for index in scoped],
            dfg_source=[bool(getattr(records[index], "has_dfg", False)) for index in scoped],
            max_tokens=self.max_context_tokens,
            identifier_slots=slots,
        )
        encoded = self.tokenizer.encode(tokens)
        token_count = int(encoded.shape[0])
        windows = 1 if token_count <= self.window_tokens else 1 + math.ceil(
            (token_count - self.window_tokens) / self.window_stride
        )
        return encoded, LongContextMetadata(
            target_record_index=int(target_index),
            record_count=len(scoped),
            token_count=token_count,
            estimated_window_count=windows,
        )


__all__ = [
    "AlphaIdentifierTokenizer",
    "IDENTIFIER_ROLE_TOKENS",
    "IDENTIFIER_VOCAB_SIZE",
    "IdentifierAwareLongContextBuilder",
    "IdentifierSlots",
    "MAX_PROPERTY_SLOTS",
    "MAX_VARIABLE_SLOTS",
]
