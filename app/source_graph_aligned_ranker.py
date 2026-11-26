"""PG-511 source/graph alignment ranker.

The parser keeps the complete source and CPG in audit-side artifacts.  This
module consumes two bounded, label-free projections:

* a parser-owned effect-centred AST/CPG token sequence; and
* ordered relation-window representations whose order is retained by a
  second Transformer instead of being reduced to an unordered mean.

The ranker reuses the historical root/call output slots.  It does not expose
package names, source paths, line numbers, labels, advisories, payloads or
verdicts and it does not execute package code.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn

from app.graph_trace_ranker import GraphTraceRanker
from app.logic_region_projection import VOCAB
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


EVENT_DIM = 48
VOCAB_SIZE = len(VOCAB)
SOURCE_WINDOW_TOKENS = 128
SOURCE_WINDOW_STRIDE = 64
MAX_EFFECT_TOKENS = 16384


def _starts(length: int, window: int, stride: int) -> list[int]:
    if int(length) <= 0:
        raise ValueError("sequence length must be positive")
    if int(window) <= 0 or not 0 < int(stride) <= int(window):
        raise ValueError("invalid source window contract")
    if int(length) <= int(window):
        return [0]
    values = list(range(0, int(length) - int(window) + 1, int(stride)))
    final = int(length) - int(window)
    if values[-1] != final:
        values.append(final)
    covered: set[int] = set()
    for start in values:
        covered.update(range(start, min(start + int(window), int(length))))
    if covered != set(range(int(length))):
        raise AssertionError("source windows do not cover the complete sequence")
    return values


class EffectTokenEncoder(nn.Module):
    """Encode all effect tokens with local and global window positions.

    Every input token is included in at least one local window.  The encoder
    has no global truncation path: exceeding ``max_tokens`` raises instead of
    silently dropping the tail.
    """

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        num_heads: int = 4,
        token_layers: int = 1,
        window_layers: int = 1,
        window_tokens: int = SOURCE_WINDOW_TOKENS,
        window_stride: int = SOURCE_WINDOW_STRIDE,
        max_tokens: int = MAX_EFFECT_TOKENS,
    ) -> None:
        super().__init__()
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if int(token_layers) <= 0 or int(window_layers) <= 0:
            raise ValueError("encoder layers must be positive")
        if int(window_tokens) <= 0 or not 0 < int(window_stride) <= int(window_tokens):
            raise ValueError("invalid source window contract")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.window_tokens = int(window_tokens)
        self.window_stride = int(window_stride)
        self.max_tokens = int(max_tokens)
        self.embedding = nn.Embedding(self.vocab_size, self.d_model)
        token_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(num_heads),
            dim_feedforward=self.d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        window_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(num_heads),
            dim_feedforward=self.d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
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
        self.window_query = nn.Linear(self.d_model, 1)
        # A constant added to every valid window cancels in the softmax, so
        # this bias is intentionally non-trainable rather than being a
        # misleading zero-gradient parameter in the preflight contract.
        self.window_query.bias.requires_grad_(False)
        self.output_norm = nn.LayerNorm(self.d_model)

    def _validate(self, sequences: Sequence[Sequence[int]]) -> list[Tensor]:
        if not sequences:
            raise ValueError("effect token batch is empty")
        converted: list[Tensor] = []
        for sequence in sequences:
            values = [int(value) for value in sequence]
            if not values or len(values) > self.max_tokens:
                raise ValueError("effect token sequence exceeds the capacity contract")
            if min(values) < 0 or max(values) >= self.vocab_size:
                raise ValueError("effect token is outside the frozen vocabulary")
            converted.append(torch.tensor(values, dtype=torch.long))
        return converted

    def forward(self, sequences: Sequence[Sequence[int]], *, device: torch.device) -> Tensor:
        converted = self._validate(sequences)
        # First encode all fixed-size source chunks together.  ``owners`` and
        # ``starts`` retain the global order after this flat batching step.
        chunks: list[Tensor] = []
        masks: list[Tensor] = []
        positions: list[Tensor] = []
        owners: list[int] = []
        chunk_starts: list[int] = []
        group_counts: list[int] = []
        for owner, sequence in enumerate(converted):
            starts = _starts(len(sequence), self.window_tokens, self.window_stride)
            group_counts.append(len(starts))
            for start in starts:
                end = min(start + self.window_tokens, len(sequence))
                chunk = torch.zeros(self.window_tokens, dtype=torch.long)
                mask = torch.zeros(self.window_tokens, dtype=torch.bool)
                position = torch.zeros(self.window_tokens, dtype=torch.float32)
                chunk[: end - start] = sequence[start:end]
                mask[: end - start] = True
                position[: end - start] = torch.arange(end - start, dtype=torch.float32) + float(start)
                chunks.append(chunk)
                masks.append(mask)
                positions.append(position)
                owners.append(owner)
                chunk_starts.append(start)
        chunk_ids = torch.stack(chunks).to(device=device)
        chunk_mask = torch.stack(masks).to(device=device)
        position_ids = torch.stack(positions).to(device=device)
        hidden = self.embedding(chunk_ids)
        hidden = hidden + sinusoidal_position_encoding(
            position_ids, self.d_model, dtype=hidden.dtype
        )
        hidden = self.token_encoder(hidden, src_key_padding_mask=~chunk_mask)
        token_sum = (hidden * chunk_mask.to(hidden.dtype).unsqueeze(-1)).sum(1)
        token_mean = token_sum / chunk_mask.sum(1, keepdim=True).clamp_min(1).to(hidden.dtype)

        max_chunks = max(group_counts)
        batch = token_mean.new_zeros((len(converted), max_chunks, self.d_model))
        valid = torch.zeros((len(converted), max_chunks), dtype=torch.bool, device=device)
        global_positions = torch.zeros((len(converted), max_chunks), dtype=torch.float32, device=device)
        offsets = [0] * len(converted)
        for index, owner in enumerate(owners):
            slot = offsets[owner]
            offsets[owner] += 1
            batch[owner, slot] = token_mean[index]
            valid[owner, slot] = True
            global_positions[owner, slot] = float(chunk_starts[index])
        batch = batch + sinusoidal_position_encoding(
            global_positions, self.d_model, dtype=batch.dtype
        )
        encoded = self.window_encoder(batch, src_key_padding_mask=~valid)
        logits = self.window_query(encoded).squeeze(-1).masked_fill(~valid, -torch.inf)
        weights = logits.softmax(-1)
        pooled = (encoded * weights.unsqueeze(-1)).sum(1)
        return self.output_norm(pooled)


class OrderedCausalPathEncoder(nn.Module):
    """Preserve relation-window order and make it query-dependent."""

    def __init__(self, base: GraphTraceRanker, *, d_model: int = 128, num_heads: int = 4) -> None:
        super().__init__()
        if int(base.d_model) != int(d_model):
            raise ValueError("path and graph dimensions must match")
        self.base = base
        self.d_model = int(d_model)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=int(num_heads),
                dim_feedforward=self.d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.query = nn.Linear(self.d_model * 2, 1)
        # The same softmax invariance applies to the path-window query bias.
        self.query.bias.requires_grad_(False)
        self.output_norm = nn.LayerNorm(self.d_model)

    def forward(self, groups: Sequence[Sequence[Tensor]], features: Tensor, *, device: torch.device) -> Tensor:
        if len(groups) != int(features.shape[0]) or not groups:
            raise ValueError("causal path/feature batch mismatch")
        flat: list[Tensor] = []
        sizes: list[int] = []
        for group in groups:
            if not group:
                raise ValueError("causal path group is empty")
            sizes.append(len(group))
            flat.extend(group)
        with torch.no_grad():
            window_hidden = self.base._encode_windows(flat, device=device)
            structure_hidden = self.base.encode_structure(features.float())
        max_windows = max(sizes)
        batch = window_hidden.new_zeros((len(groups), max_windows, self.d_model))
        valid = torch.zeros((len(groups), max_windows), dtype=torch.bool, device=device)
        offset = 0
        for row, size in enumerate(sizes):
            batch[row, :size] = window_hidden[offset:offset + size]
            valid[row, :size] = True
            offset += size
        positions = torch.arange(max_windows, device=device, dtype=torch.float32)[None, :].expand(len(groups), -1)
        batch = batch + sinusoidal_position_encoding(positions, self.d_model, dtype=batch.dtype)
        encoded = self.encoder(batch, src_key_padding_mask=~valid)
        query_input = torch.cat((encoded, structure_hidden[:, None, :].expand(-1, max_windows, -1)), dim=-1)
        scores = self.query(query_input).squeeze(-1).masked_fill(~valid, -torch.inf)
        weights = scores.softmax(-1)
        pooled = (encoded * weights.unsqueeze(-1)).sum(1)
        return self.output_norm(pooled)


class SourceGraphAlignedRanker(nn.Module):
    """Fuse effect-centred source structure and ordered CPG paths."""

    MODES = frozenset({"source", "path", "joint"})

    def __init__(
        self,
        base: GraphTraceRanker,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        mode: str = "joint",
        max_effect_tokens: int = MAX_EFFECT_TOKENS,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError("mode must be source, path or joint")
        if int(base.d_model) != int(d_model):
            raise ValueError("source and graph dimensions must match")
        self.base = base
        self.mode = mode
        self.d_model = int(d_model)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.source_encoder = (
            EffectTokenEncoder(vocab_size=int(vocab_size), d_model=self.d_model, max_tokens=int(max_effect_tokens))
            if mode in {"source", "joint"} else None
        )
        self.path_encoder = (
            OrderedCausalPathEncoder(self.base, d_model=self.d_model)
            if mode in {"path", "joint"} else None
        )
        if mode == "source":
            input_dim = self.d_model
        elif mode == "path":
            input_dim = self.d_model
        else:
            input_dim = self.d_model * 4
        self.adapter = nn.Sequential(
            nn.Linear(input_dim, self.d_model * 2 if mode == "joint" else self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model * 2 if mode == "joint" else self.d_model),
            nn.Linear(self.d_model * 2 if mode == "joint" else self.d_model, self.d_model),
        )
        nn.init.normal_(self.adapter[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.adapter[-1].bias)

    def train(self, mode: bool = True) -> "SourceGraphAlignedRanker":
        super().train(mode)
        self.base.eval()
        return self

    def _base_hidden(self, groups: Sequence[Sequence[Tensor]], features: Tensor, *, device: torch.device) -> Tensor:
        if features.ndim != 2 or int(features.shape[1]) != self.base.structural_feature_dim:
            raise ValueError("invalid structural feature shape")
        if len(groups) != int(features.shape[0]) or not groups:
            raise ValueError("graph/feature batch mismatch")
        flat: list[Tensor] = []
        sizes: list[int] = []
        for group in groups:
            if not group:
                raise ValueError("graph candidate has no windows")
            sizes.append(len(group))
            flat.extend(group)
        with torch.no_grad():
            window_hidden = self.base._encode_windows(flat, device=device)
            rows: list[Tensor] = []
            offset = 0
            for size in sizes:
                rows.append(window_hidden[offset:offset + size].mean(0))
                offset += size
            trace_hidden = torch.stack(rows, dim=0)
            structure_hidden = self.base.encode_structure(features.float())
            return self.base.fuse_hidden(trace_hidden, structure_hidden)

    def forward_candidates(
        self,
        graph_windows: Sequence[Sequence[Tensor]],
        features: Tensor,
        effect_token_sequences: Sequence[Sequence[int]],
    ) -> dict[str, Tensor]:
        if len(effect_token_sequences) != len(graph_windows):
            raise ValueError("source/graph candidate batch mismatch")
        device = features.device
        base_hidden = self._base_hidden(graph_windows, features, device=device)
        source_hidden: Tensor | None = None
        path_hidden: Tensor | None = None
        if self.source_encoder is not None:
            source_hidden = self.source_encoder(effect_token_sequences, device=device)
        if self.path_encoder is not None:
            path_hidden = self.path_encoder(graph_windows, features, device=device)
        if self.mode == "source":
            assert source_hidden is not None
            delta = self.adapter(source_hidden)
        elif self.mode == "path":
            assert path_hidden is not None
            delta = self.adapter(path_hidden)
        else:
            assert source_hidden is not None and path_hidden is not None
            delta = self.adapter(torch.cat((
                source_hidden,
                path_hidden,
                source_hidden * path_hidden,
                source_hidden - path_hidden,
            ), dim=-1))
        return self.base._heads(base_hidden + delta)


__all__ = [
    "EffectTokenEncoder",
    "MAX_EFFECT_TOKENS",
    "OrderedCausalPathEncoder",
    "SOURCE_WINDOW_STRIDE",
    "SOURCE_WINDOW_TOKENS",
    "SourceGraphAlignedRanker",
]
