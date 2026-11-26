"""Sliding-window Transformer representations for long JavaScript contexts.

PG-438-TPE keeps the existing normalized role-token vocabulary and the
existing root/call output slots, but replaces the BiGRU span representation
with a hierarchical Transformer:

1. Build one complete, function-local candidate context (hard maximum 4096
   tokens; overflow fails rather than truncating).
2. Encode overlapping 128-token windows with stride 64.
3. Add global token positions, so overlapping windows agree on the source
   position of the same token.
4. Aggregate window summaries with a second Transformer using window-start
   positions and an explicit target-window marker.

No package name, version, advisory, absolute path, expected line, or evaluator
answer is introduced by this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from app.line_span_encoder import (
    ROLE_TOKENS,
    VOCAB_SIZE,
    LineSpanTokenError,
    LineSpanTokenizer,
    collate_span_batch,
)


MAX_LONG_CONTEXT_TOKENS = 4096
DEFAULT_WINDOW_TOKENS = 128
DEFAULT_WINDOW_STRIDE = 64
DEFAULT_MAX_RELATIVE_DISTANCE = 256

POSITION_MODES = frozenset({"none", "sinusoidal", "sinusoidal_target_relative"})


def sinusoidal_position_encoding(
    position_ids: Tensor,
    d_model: int,
    *,
    dtype: torch.dtype,
) -> Tensor:
    """Return deterministic sinusoidal encodings for arbitrary positions."""

    if int(d_model) <= 0 or int(d_model) % 2 != 0:
        raise ValueError("d_model must be a positive even integer")
    positions = position_ids.to(dtype=torch.float32).unsqueeze(-1)
    frequencies = torch.exp(
        torch.arange(0, int(d_model), 2, device=position_ids.device, dtype=torch.float32)
        * (-math.log(10000.0) / float(d_model))
    )
    angles = positions * frequencies
    output = torch.zeros(
        (*position_ids.shape, int(d_model)),
        device=position_ids.device,
        dtype=torch.float32,
    )
    output[..., 0::2] = torch.sin(angles)
    output[..., 1::2] = torch.cos(angles)
    return output.to(dtype=dtype)


@dataclass(frozen=True)
class LongContextMetadata:
    target_record_index: int
    record_count: int
    token_count: int
    estimated_window_count: int

    def to_dict(self) -> dict:
        return {
            "target_record_index": int(self.target_record_index),
            "record_count": int(self.record_count),
            "token_count": int(self.token_count),
            "estimated_window_count": int(self.estimated_window_count),
        }


class LongCodeContextBuilder:
    """Build complete function-local contexts for every candidate line."""

    def __init__(
        self,
        *,
        tokenizer: Optional[LineSpanTokenizer] = None,
        max_context_tokens: int = MAX_LONG_CONTEXT_TOKENS,
        window_tokens: int = DEFAULT_WINDOW_TOKENS,
        window_stride: int = DEFAULT_WINDOW_STRIDE,
    ) -> None:
        if int(max_context_tokens) <= 0:
            raise ValueError("max_context_tokens must be positive")
        if int(window_tokens) <= 0:
            raise ValueError("window_tokens must be positive")
        if not 0 < int(window_stride) <= int(window_tokens):
            raise ValueError("window_stride must be in [1, window_tokens]")
        self.tokenizer = tokenizer or LineSpanTokenizer()
        self.max_context_tokens = int(max_context_tokens)
        self.window_tokens = int(window_tokens)
        self.window_stride = int(window_stride)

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

    def _window_count(self, token_count: int) -> int:
        if int(token_count) <= self.window_tokens:
            return 1
        return 1 + math.ceil((int(token_count) - self.window_tokens) / self.window_stride)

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

        scoped = list(self._scope_indices(records, int(target_index)))
        target_position = scoped.index(int(target_index))
        if shuffle_non_target and len(scoped) > 2:
            others = [index for position, index in enumerate(scoped) if position != target_position]
            permutation = torch.randperm(len(others), generator=generator).tolist()
            shuffled_others = [others[index] for index in permutation]
            iterator = iter(shuffled_others)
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
        )
        encoded = self.tokenizer.encode(tokens)
        return encoded, LongContextMetadata(
            target_record_index=int(target_index),
            record_count=len(scoped),
            token_count=int(encoded.shape[0]),
            estimated_window_count=self._window_count(int(encoded.shape[0])),
        )

    def build_batch(
        self,
        records: Sequence[object],
        *,
        shuffle_seed: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[Tensor, Tensor, Tuple[LongContextMetadata, ...]]:
        generator = None
        if shuffle_seed is not None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(shuffle_seed))
        sequences: List[Tensor] = []
        metadata: List[LongContextMetadata] = []
        for index in range(len(records)):
            encoded, item_metadata = self.build_one(
                records,
                index,
                shuffle_non_target=shuffle_seed is not None,
                generator=generator,
            )
            sequences.append(encoded)
            metadata.append(item_metadata)
        input_ids, mask = collate_span_batch(
            sequences,
            device=device,
            max_tokens=self.max_context_tokens,
        )
        return input_ids, mask, tuple(metadata)


class SlidingWindowTransformerEncoder(nn.Module):
    """Hierarchical Transformer with global and target-relative positions."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        num_heads: int = 4,
        token_layers: int = 2,
        window_layers: int = 1,
        window_tokens: int = DEFAULT_WINDOW_TOKENS,
        window_stride: int = DEFAULT_WINDOW_STRIDE,
        max_context_tokens: int = MAX_LONG_CONTEXT_TOKENS,
        position_mode: str = "sinusoidal_target_relative",
        max_relative_distance: int = DEFAULT_MAX_RELATIVE_DISTANCE,
    ) -> None:
        super().__init__()
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if position_mode not in POSITION_MODES:
            raise ValueError(f"unsupported position_mode: {position_mode}")
        if not 0 < int(window_stride) <= int(window_tokens):
            raise ValueError("window_stride must be in [1, window_tokens]")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.window_tokens = int(window_tokens)
        self.window_stride = int(window_stride)
        self.max_context_tokens = int(max_context_tokens)
        self.position_mode = str(position_mode)
        self.max_relative_distance = int(max_relative_distance)
        self.pad_id = int(ROLE_TOKENS["<PAD>"])
        self.target_id = int(ROLE_TOKENS["SPAN_TARGET"])
        self.bos_id = int(ROLE_TOKENS["<BOS>"])

        self.embedding = nn.Embedding(vocab_size, self.d_model, padding_idx=self.pad_id)
        self.relative_embedding = (
            nn.Embedding(2 * self.max_relative_distance + 1, self.d_model)
            if self.position_mode == "sinusoidal_target_relative"
            else None
        )
        self.target_window_embedding = nn.Embedding(2, self.d_model)

        token_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=self.d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        window_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=self.d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        # Nested-tensor fast paths are allowed to trim the padded sequence
        # dimension.  That is useful for throughput, but it breaks the exact
        # padding/mask contract required by the sliding-window assembler below.
        # Keep the rectangular representation so every encoded token remains
        # aligned with its global position and target-relative position.
        self.token_encoder = nn.TransformerEncoder(
            token_layer,
            num_layers=int(token_layers),
            enable_nested_tensor=False,
        )
        self.window_encoder = nn.TransformerEncoder(
            window_layer,
            num_layers=int(window_layers),
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(self.d_model)

    def _starts(self, length: int) -> List[int]:
        if int(length) <= self.window_tokens:
            return [0]
        starts = list(range(0, int(length) - self.window_tokens + 1, self.window_stride))
        final_start = int(length) - self.window_tokens
        if starts[-1] != final_start:
            starts.append(final_start)
        return starts

    def forward(self, input_ids: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        if input_ids.shape[1] > self.max_context_tokens:
            raise LineSpanTokenError(
                f"long context length {input_ids.shape[1]} exceeds {self.max_context_tokens}"
            )
        if mask is None:
            mask = input_ids.ne(self.pad_id)
        if mask.shape != input_ids.shape or mask.dtype != torch.bool:
            raise ValueError("mask must be bool and match input_ids")
        lengths = mask.sum(dim=1).tolist()
        if any(int(length) <= 0 for length in lengths):
            raise LineSpanTokenError("every long context must contain at least one token")

        all_ids: List[Tensor] = []
        all_masks: List[Tensor] = []
        all_positions: List[Tensor] = []
        all_relative: List[Tensor] = []
        sample_indices: List[int] = []
        window_starts: List[int] = []
        target_locals: List[int] = []

        for sample_index, raw_length in enumerate(lengths):
            length = int(raw_length)
            valid_ids = input_ids[sample_index, :length]
            targets = torch.nonzero(valid_ids.eq(self.target_id), as_tuple=False).flatten()
            target_position = int(targets[0].item()) if targets.numel() else 0
            for start in self._starts(length):
                end = min(start + self.window_tokens, length)
                valid = end - start
                window_ids = input_ids.new_full((self.window_tokens,), self.pad_id)
                window_mask = torch.zeros(self.window_tokens, dtype=torch.bool, device=input_ids.device)
                positions = input_ids.new_zeros((self.window_tokens,))
                relative = input_ids.new_zeros((self.window_tokens,))
                window_ids[:valid] = valid_ids[start:end]
                window_mask[:valid] = True
                positions[:valid] = torch.arange(start, end, device=input_ids.device)
                relative[:valid] = torch.arange(start, end, device=input_ids.device) - target_position
                all_ids.append(window_ids)
                all_masks.append(window_mask)
                all_positions.append(positions)
                all_relative.append(relative)
                sample_indices.append(sample_index)
                window_starts.append(start)
                target_locals.append(target_position - start if start <= target_position < end else -1)

        window_ids = torch.stack(all_ids)
        window_masks = torch.stack(all_masks)
        position_ids = torch.stack(all_positions)
        relative_ids = torch.stack(all_relative)
        encoded = self.embedding(window_ids)
        if self.position_mode != "none":
            encoded = encoded + sinusoidal_position_encoding(
                position_ids,
                self.d_model,
                dtype=encoded.dtype,
            )
        if self.relative_embedding is not None:
            relative_ids = relative_ids.clamp(
                -self.max_relative_distance,
                self.max_relative_distance,
            ) + self.max_relative_distance
            encoded = encoded + self.relative_embedding(relative_ids)

        encoded = self.token_encoder(encoded, src_key_padding_mask=~window_masks)
        masked_sum = (encoded * window_masks.unsqueeze(-1)).sum(dim=1)
        pooled = masked_sum / window_masks.sum(dim=1, keepdim=True).clamp_min(1)
        target_flags = torch.tensor(
            [int(position >= 0) for position in target_locals],
            device=input_ids.device,
            dtype=torch.long,
        )
        # Avoid an in-place write into a value derived from ``encoded``.  The
        # stacked selection preserves autograd history for both mean-pooled and
        # target-token-pooled windows.
        pooled = torch.stack(
            [
                encoded[row, int(local_position)]
                if local_position >= 0
                else pooled[row]
                for row, local_position in enumerate(target_locals)
            ]
        )
        pooled = pooled + self.target_window_embedding(target_flags)

        batch_size = input_ids.shape[0]
        counts = [sample_indices.count(index) for index in range(batch_size)]
        max_windows = max(counts)
        window_batch = pooled.new_zeros((batch_size, max_windows, self.d_model))
        window_mask = torch.zeros((batch_size, max_windows), dtype=torch.bool, device=input_ids.device)
        target_window_mask = torch.zeros_like(window_mask)
        window_position_ids = input_ids.new_zeros((batch_size, max_windows))
        offsets = [0] * batch_size
        for row, sample_index in enumerate(sample_indices):
            slot = offsets[sample_index]
            offsets[sample_index] += 1
            window_batch[sample_index, slot] = pooled[row]
            window_mask[sample_index, slot] = True
            target_window_mask[sample_index, slot] = target_locals[row] >= 0
            window_position_ids[sample_index, slot] = int(window_starts[row])

        if self.position_mode != "none":
            window_batch = window_batch + sinusoidal_position_encoding(
                window_position_ids,
                self.d_model,
                dtype=window_batch.dtype,
            )
        window_encoded = self.window_encoder(
            window_batch,
            src_key_padding_mask=~window_mask,
        )
        target_weights = target_window_mask.unsqueeze(-1).to(window_encoded.dtype)
        result = (window_encoded * target_weights).sum(dim=1)
        result = result / target_weights.sum(dim=1).clamp_min(1.0)
        return self.output_norm(result)


class SlidingTransformerSpanRanker(nn.Module):
    """Keep the two historical output slots on the Transformer representation."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        num_heads: int = 4,
        token_layers: int = 2,
        window_layers: int = 1,
        window_tokens: int = DEFAULT_WINDOW_TOKENS,
        window_stride: int = DEFAULT_WINDOW_STRIDE,
        max_context_tokens: int = MAX_LONG_CONTEXT_TOKENS,
        position_mode: str = "sinusoidal_target_relative",
    ) -> None:
        super().__init__()
        self.encoder = SlidingWindowTransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            token_layers=token_layers,
            window_layers=window_layers,
            window_tokens=window_tokens,
            window_stride=window_stride,
            max_context_tokens=max_context_tokens,
            position_mode=position_mode,
        )
        hidden = int(d_model) // 2
        self.shared_proj = nn.Sequential(nn.Linear(int(d_model), hidden), nn.GELU())
        self.root_head = nn.Linear(hidden, 1)
        self.call_head = nn.Linear(hidden, 1)

    def forward(self, input_ids: Tensor, mask: Optional[Tensor] = None) -> dict[str, Tensor]:
        hidden = self.shared_proj(self.encoder(input_ids, mask))
        return {
            "root_cause_logit": self.root_head(hidden).squeeze(-1),
            "call_site_logit": self.call_head(hidden).squeeze(-1),
        }


__all__ = [
    "DEFAULT_MAX_RELATIVE_DISTANCE",
    "DEFAULT_WINDOW_STRIDE",
    "DEFAULT_WINDOW_TOKENS",
    "LongCodeContextBuilder",
    "LongContextMetadata",
    "MAX_LONG_CONTEXT_TOKENS",
    "POSITION_MODES",
    "SlidingTransformerSpanRanker",
    "SlidingWindowTransformerEncoder",
    "sinusoidal_position_encoding",
]
