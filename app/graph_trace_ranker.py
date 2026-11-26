"""Candidate rankers that consume detailed, source-derived CPG traces.

The aggregate structural vector remains a baseline, not the representation
used by the graph arms.  Graph arms encode ordered AST/CFG/DFG/CALL events in
bounded overlapping windows with sinusoidal local positions, pool the windows
back to a candidate, and reuse the existing root/call output slots.

This module does not accept package names, CVE labels, source text, raw
responses, payloads, or evaluator answers.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn

from app.sliding_transformer_span_encoder import sinusoidal_position_encoding
from app.structure_aligned_span_ranker import StructureAlignedSpanRanker


class AggregateStructureRanker(StructureAlignedSpanRanker):
    """Aggregate-only control using the existing structure and output slots."""

    def __init__(self, *, structural_feature_dim: int = 32, d_model: int = 128) -> None:
        super().__init__(
            structural_feature_dim=int(structural_feature_dim),
            d_model=int(d_model),
            num_heads=4,
            token_layers=1,
            window_layers=1,
            window_tokens=128,
            window_stride=64,
            max_context_tokens=4096,
            position_mode="sinusoidal",
        )

    def forward_candidates(self, features: Tensor) -> dict[str, Tensor]:
        return self.forward_structure(features)


class GraphTraceRanker(StructureAlignedSpanRanker):
    """Encode a candidate's complete lossless event-window cover."""

    def __init__(
        self,
        *,
        structural_feature_dim: int = 32,
        event_dim: int = 48,
        d_model: int = 128,
        num_heads: int = 4,
        trace_layers: int = 1,
        max_window_events: int = 256,
    ) -> None:
        super().__init__(
            structural_feature_dim=int(structural_feature_dim),
            d_model=int(d_model),
            num_heads=int(num_heads),
            token_layers=1,
            window_layers=1,
            window_tokens=128,
            window_stride=64,
            max_context_tokens=4096,
            position_mode="sinusoidal",
        )
        if int(event_dim) <= 0 or int(max_window_events) <= 0:
            raise ValueError("event_dim and max_window_events must be positive")
        if int(trace_layers) <= 0:
            raise ValueError("trace_layers must be positive")
        self.event_dim = int(event_dim)
        self.max_window_events = int(max_window_events)
        self.event_projection = nn.Sequential(
            nn.Linear(self.event_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(num_heads),
            dim_feedforward=self.d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.trace_encoder = nn.TransformerEncoder(layer, num_layers=int(trace_layers))
        self.trace_output_norm = nn.LayerNorm(self.d_model)
        self.window_query = nn.Linear(self.d_model, 1)

    def _encode_windows(self, windows: Sequence[Tensor], *, device: torch.device) -> Tensor:
        if not windows:
            raise ValueError("candidate trace has no windows")
        lengths = []
        converted: list[Tensor] = []
        for window in windows:
            if window.ndim != 2 or window.shape[1] != self.event_dim:
                raise ValueError("invalid graph trace window shape")
            if window.shape[0] <= 0 or window.shape[0] > self.max_window_events:
                raise ValueError("graph trace window exceeds the capacity contract")
            value = window.to(device=device, dtype=torch.float32)
            if not bool(torch.isfinite(value).all()):
                raise ValueError("graph trace window is nonfinite")
            converted.append(value)
            lengths.append(int(value.shape[0]))
        max_length = max(lengths)
        batch = torch.zeros((len(converted), max_length, self.event_dim), device=device)
        valid = torch.zeros((len(converted), max_length), device=device, dtype=torch.bool)
        for index, value in enumerate(converted):
            length = int(value.shape[0])
            batch[index, :length] = value
            valid[index, :length] = True
        hidden = self.event_projection(batch)
        positions = torch.arange(max_length, device=device, dtype=torch.float32)
        hidden = hidden + sinusoidal_position_encoding(positions, self.d_model, dtype=hidden.dtype)[None, :, :]
        hidden = self.trace_encoder(hidden, src_key_padding_mask=~valid)
        hidden = self.trace_output_norm(hidden)
        pooled = (hidden * valid.to(hidden.dtype).unsqueeze(-1)).sum(1)
        pooled = pooled / valid.sum(1, keepdim=True).clamp(min=1).to(hidden.dtype)
        return pooled

    def forward_candidates(
        self,
        trace_windows: Sequence[Sequence[Tensor]],
        features: Tensor,
    ) -> dict[str, Tensor]:
        if features.ndim != 2 or features.shape[1] != self.structural_feature_dim:
            raise ValueError("invalid graph candidate structural feature shape")
        if len(trace_windows) != int(features.shape[0]) or not trace_windows:
            raise ValueError("candidate trace/feature batch mismatch")
        flat: list[Tensor] = []
        group_sizes: list[int] = []
        for candidate_windows in trace_windows:
            if not candidate_windows:
                raise ValueError("candidate has no graph trace windows")
            group_sizes.append(len(candidate_windows))
            flat.extend(candidate_windows)
        window_hidden = self._encode_windows(flat, device=features.device)
        candidate_hidden: list[Tensor] = []
        offset = 0
        for size in group_sizes:
            group = window_hidden[offset:offset + size]
            # Mean pooling keeps overlapping windows lossless and does not
            # introduce a candidate-specific label or rule projection.
            candidate_hidden.append(group.mean(0))
            offset += size
        trace_hidden = torch.stack(candidate_hidden, dim=0)
        structure_hidden = self.encode_structure(features.float())
        fused = self.fuse_hidden(trace_hidden, structure_hidden)
        return self._heads(fused)


__all__ = ["AggregateStructureRanker", "GraphTraceRanker"]
