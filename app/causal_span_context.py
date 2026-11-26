"""Bounded causal source context for line-level JavaScript ranking.

PG-435 accidentally fed the span ranker one normalized source line at a
time.  This module keeps the evaluator-only target index outside the model
content while constructing a deterministic, ordered context window around
each candidate line.  It is deliberately small: it does not add a rule
head, execute package code, or expose paths, versions, defect markers, or
answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor

from app.line_span_encoder import (
    LineSpanTokenError,
    LineSpanTokenizer,
    collate_span_batch,
)


MAX_CONTEXT_TOKENS = 512
DEFAULT_CONTEXT_RADIUS = 12


@dataclass(frozen=True)
class CausalContextWindow:
    """Evaluator-side description of the selected context window."""

    target_record_index: int
    record_indices: Tuple[int, ...]
    radius: int
    token_count: int

    def to_dict(self) -> dict:
        return {
            "target_record_index": int(self.target_record_index),
            "record_count": len(self.record_indices),
            "radius": int(self.radius),
            "token_count": int(self.token_count),
        }


class CausalSpanContextBuilder:
    """Build deterministic ordered function-local contexts.

    The builder accepts semantic records but only reads label-free fields.
    The target marker identifies which line is being scored; it does not
    encode whether that line is vulnerable or where the evaluator answer is.
    """

    def __init__(
        self,
        *,
        tokenizer: Optional[LineSpanTokenizer] = None,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
        radius: int = DEFAULT_CONTEXT_RADIUS,
    ) -> None:
        if int(max_context_tokens) <= 0:
            raise ValueError("max_context_tokens must be positive")
        if int(radius) < 0:
            raise ValueError("radius must be non-negative")
        self.tokenizer = tokenizer or LineSpanTokenizer()
        self.max_context_tokens = int(max_context_tokens)
        self.radius = int(radius)

    @staticmethod
    def _scope_indices(records: Sequence[object], target_index: int) -> Tuple[int, ...]:
        target = records[int(target_index)]
        target_file = str(getattr(target, "file_path", ""))
        target_start = int(getattr(target, "function_start_line", 0) or 0)
        target_end = int(getattr(target, "function_end_line", 0) or 0)

        scoped = [
            index
            for index, record in enumerate(records)
            if str(getattr(record, "file_path", "")) == target_file
            and int(getattr(record, "function_start_line", 0) or 0) == target_start
            and int(getattr(record, "function_end_line", 0) or 0) == target_end
        ]
        if int(target_index) not in scoped:
            scoped = [int(target_index)]
        scoped.sort(key=lambda index: (int(getattr(records[index], "line_num", 0)), index))
        return tuple(scoped)

    def _try_window(
        self,
        records: Sequence[object],
        scoped: Sequence[int],
        target_position: int,
        radius: int,
    ) -> Tuple[Tensor, CausalContextWindow]:
        start = max(0, int(target_position) - int(radius))
        end = min(len(scoped), int(target_position) + int(radius) + 1)
        selected = tuple(int(index) for index in scoped[start:end])
        lines = [str(getattr(records[index], "raw_code", "")) for index in selected]
        target_local = int(target_position) - start
        tokens = self.tokenizer.tokenize_context(
            lines,
            target_local,
            guard_before=[bool(getattr(records[index], "guard_before_line", False)) for index in selected],
            in_loop=[bool(getattr(records[index], "loop_context", False)) for index in selected],
            dfg_source=[bool(getattr(records[index], "has_dfg", False)) for index in selected],
            max_tokens=self.max_context_tokens,
        )
        encoded = self.tokenizer.encode(tokens)
        return encoded, CausalContextWindow(
            target_record_index=int(scoped[target_position]),
            record_indices=selected,
            radius=int(radius),
            token_count=len(tokens),
        )

    def build_one(
        self,
        records: Sequence[object],
        target_index: int,
        *,
        device: Optional[torch.device] = None,
    ) -> Tuple[Tensor, CausalContextWindow]:
        if not records:
            raise LineSpanTokenError("cannot build context for empty records")
        if not 0 <= int(target_index) < len(records):
            raise LineSpanTokenError("target_index is outside records")

        scoped = self._scope_indices(records, int(target_index))
        target_position = scoped.index(int(target_index))
        last_error: Optional[LineSpanTokenError] = None

        # Reducing the complete window is explicit and recorded in the
        # returned metadata; no token slicing or silent truncation occurs.
        for radius in range(self.radius, -1, -1):
            try:
                encoded, metadata = self._try_window(
                    records, scoped, target_position, radius
                )
                if device is not None:
                    encoded = encoded.to(device)
                return encoded, metadata
            except LineSpanTokenError as exc:
                last_error = exc
        raise last_error or LineSpanTokenError("unable to fit causal context")

    def build_batch(
        self,
        records: Sequence[object],
        *,
        device: Optional[torch.device] = None,
    ) -> Tuple[Tensor, Tensor, Tuple[CausalContextWindow, ...]]:
        sequences = []
        metadata = []
        for index in range(len(records)):
            encoded, window = self.build_one(records, index)
            sequences.append(encoded)
            metadata.append(window)
        input_ids, mask = collate_span_batch(
            sequences,
            device=device,
            max_tokens=self.max_context_tokens,
        )
        return input_ids, mask, tuple(metadata)


__all__ = [
    "MAX_CONTEXT_TOKENS",
    "DEFAULT_CONTEXT_RADIUS",
    "CausalContextWindow",
    "CausalSpanContextBuilder",
]
