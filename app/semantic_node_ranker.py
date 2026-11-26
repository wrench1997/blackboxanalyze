"""PG-492 semantic-node channel over the existing causal graph readout."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.aligned_binding_ranker import sinusoidal
from app.causal_path_ranker import CausalPathAlignedRanker
from app.pg488_deterministic_ranker import deterministic_destination_degree
from app.semantic_context_projection import SEMANTIC_KINDS


class SemanticNodeAlignedRanker(CausalPathAlignedRanker):
    """Add source-derived semantic kinds before the existing graph rounds.

    This is an input representation adapter only.  The inherited root/call
    logits remain the public output schema; no rule or vulnerability head is
    introduced.
    """

    def __init__(self, *, binding_edges: bool = True):
        super().__init__(binding_edges=binding_edges)
        self.semantic_type = nn.Embedding(len(SEMANTIC_KINDS), self.d_model)

    def forward_nodes(
        self,
        encoded: Tensor,
        node_types: Tensor,
        semantic_ids: Tensor,
        own: Tensor,
        positions: Tensor,
        edges: Tensor,
        features: Tensor,
        *,
        focus_mask: Tensor | None = None,
        focus_mode: str = "path_only",
    ) -> dict[str, Tensor]:
        if focus_mode not in {"owned", "path_query", "path_only"}:
            raise ValueError("unknown semantic focus mode")
        if (
            encoded.ndim != 2
            or len(encoded) != len(node_types)
            or len(encoded) != len(semantic_ids)
            or not bool(own.gt(0).any())
        ):
            raise ValueError("invalid semantic source-aligned node input")
        if semantic_ids.ndim != 1 or semantic_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("semantic kind schema")
        if semantic_ids.min() < 0 or semantic_ids.max() >= len(SEMANTIC_KINDS):
            raise ValueError("semantic kind outside fixed vocabulary")
        hidden = (
            self.code_projection(encoded)
            + self.node_type(node_types)
            + self.semantic_type(semantic_ids)
        )
        hidden = self.node_norm(hidden + sinusoidal(positions, self.d_model))
        if edges.ndim != 2 or edges.shape[1] != 4:
            raise ValueError("edge schema")
        active = edges if self.binding_edges else edges[edges[:, 2] < 2]
        if not len(active):
            raise ValueError("no AST topology")
        src, dst, kind, slot = active.T
        if src.min() < 0 or dst.min() < 0 or src.max() >= len(hidden) or dst.max() >= len(hidden):
            raise ValueError("edge endpoint outside candidate")
        edge_hidden = self.relation_type(kind) + sinusoidal((slot + 1).float(), self.d_model)
        degree = deterministic_destination_degree(dst, len(hidden), hidden.dtype).clamp(min=1)[:, None]
        for _ in range(3):
            values = torch.tanh(self.message(hidden[src] + edge_hidden))
            aggregate = torch.zeros_like(hidden).index_add(0, dst, values) / degree
            hidden = self.update(aggregate, hidden)

        focus = own if focus_mask is None else focus_mask
        if focus.ndim != 1 or len(focus) != len(hidden) or not bool(focus.gt(0).any()):
            raise ValueError("semantic focus must select at least one node")
        query = (hidden * focus[:, None]).sum(0) / focus.sum()
        score = (self.page_key(hidden) * self.page_query(query)[None, :]).sum(-1)
        score = score / math.sqrt(self.d_model)
        if focus_mode == "path_only":
            score = score.masked_fill(focus <= 0, float("-inf"))
        text = (hidden * score.softmax(0)[:, None]).sum(0, keepdim=True)
        return self._heads(self.fuse_hidden(text, self.encode_structure(features.reshape(1, -1))))


__all__ = ["SemanticNodeAlignedRanker"]
