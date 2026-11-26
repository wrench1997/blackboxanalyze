"""Hierarchical candidate context for long-source CPG retrieval.

PG-507 showed that an ordered CPG trace reaches the model, but a very large
file can still contain hundreds of competing parser regions.  This module
adds only a candidate-context adapter: source-derived contiguous groups are
pooled before the existing ``root_cause_logit`` and ``call_site_logit`` heads.
The group boundaries are supplied as sizes, never as scope names, paths,
labels, spans, CVE data or evaluator answers.

The class is deliberately small and can be initialized from a frozen PG-507
``GraphTraceRanker`` checkpoint.  Its new parameters are an input/readout
adapter; it does not create a public output or rule head.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from app.graph_trace_ranker import GraphTraceRanker


class HierarchicalTraceRanker(nn.Module):
    """Candidate trace ranker with a bounded, source-derived group context."""

    def __init__(
        self,
        *,
        structural_feature_dim: int = 32,
        event_dim: int = 48,
        d_model: int = 128,
        num_heads: int = 4,
        trace_layers: int = 1,
        max_window_events: int = 128,
    ) -> None:
        super().__init__()
        self.base = GraphTraceRanker(
            structural_feature_dim=int(structural_feature_dim),
            event_dim=int(event_dim),
            d_model=int(d_model),
            num_heads=int(num_heads),
            trace_layers=int(trace_layers),
            max_window_events=int(max_window_events),
        )
        # The final projection is zero initialized so loading a PG-507
        # checkpoint starts exactly at the parent function, before group
        # context is learned.
        self.group_adapter = nn.Sequential(
            nn.Linear(int(d_model) * 2, int(d_model)),
            nn.GELU(),
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), int(d_model)),
        )
        nn.init.zeros_(self.group_adapter[-1].weight)
        nn.init.zeros_(self.group_adapter[-1].bias)

    @property
    def d_model(self) -> int:
        return self.base.d_model

    @property
    def event_dim(self) -> int:
        return self.base.event_dim

    def load_parent_state(self, state: dict[str, Tensor]) -> None:
        """Load a PG-507 GraphTraceRanker state without changing the adapter."""

        expected = self.base.state_dict()
        if set(state) != set(expected):
            missing = sorted(set(expected) - set(state))[:4]
            extra = sorted(set(state) - set(expected))[:4]
            raise ValueError(f"PG-507 parent state mismatch missing={missing} extra={extra}")
        self.base.load_state_dict(state, strict=True)

    @staticmethod
    def _group_context(hidden: Tensor, group_sizes: Sequence[int]) -> Tensor:
        if hidden.ndim != 2 or not group_sizes:
            raise ValueError("invalid candidate hidden/group sizes")
        if any(int(size) <= 0 for size in group_sizes):
            raise ValueError("group sizes must be positive")
        if sum(int(size) for size in group_sizes) != int(hidden.shape[0]):
            raise ValueError("group sizes do not cover candidate batch")
        contexts: list[Tensor] = []
        offset = 0
        for size_value in group_sizes:
            size = int(size_value)
            group = hidden[offset:offset + size]
            contexts.extend([group.mean(0)] * size)
            offset += size
        return torch.stack(contexts, dim=0)

    def encode_candidates(
        self,
        trace_windows: Sequence[Sequence[Tensor]],
        features: Tensor,
        group_sizes: Sequence[int],
    ) -> Tensor:
        if features.ndim != 2 or not trace_windows:
            raise ValueError("invalid hierarchical candidate batch")
        if len(trace_windows) != int(features.shape[0]):
            raise ValueError("candidate trace/feature mismatch")
        flat: list[Tensor] = []
        window_group_sizes: list[int] = []
        for candidate_windows in trace_windows:
            if not candidate_windows:
                raise ValueError("candidate has no graph trace windows")
            window_group_sizes.append(len(candidate_windows))
            flat.extend(candidate_windows)
        window_hidden = self.base._encode_windows(flat, device=features.device)
        candidate_hidden: list[Tensor] = []
        offset = 0
        for size in window_group_sizes:
            candidate_hidden.append(window_hidden[offset:offset + size].mean(0))
            offset += size
        trace_hidden = torch.stack(candidate_hidden, dim=0)
        structure_hidden = self.base.encode_structure(features.float())
        fused = self.base.fuse_hidden(trace_hidden, structure_hidden)
        context = self._group_context(fused, group_sizes)
        adapted = self.base.output_norm(fused + self.group_adapter(torch.cat([fused, context], dim=-1)))
        return adapted

    def forward_candidates(
        self,
        trace_windows: Sequence[Sequence[Tensor]],
        features: Tensor,
        group_sizes: Sequence[int],
    ) -> dict[str, Tensor]:
        return self.base._heads(self.encode_candidates(trace_windows, features, group_sizes))


__all__ = ["HierarchicalTraceRanker"]
