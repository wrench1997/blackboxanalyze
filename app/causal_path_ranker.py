"""PG-489 path-aware pooling over the frozen aligned graph.

This class changes only which already-encoded graph nodes form the evidence
query and, for the strict arm, which nodes receive the final readout weight.
It inherits the existing root/call heads and adds no trainable parameters.
"""
from __future__ import annotations

import math

import torch

from app.aligned_binding_ranker import sinusoidal
from app.pg488_deterministic_ranker import (
    DeterministicAlignedBindingRanker,
    deterministic_destination_degree,
)


class CausalPathAlignedRanker(DeterministicAlignedBindingRanker):
    """Existing d128 ranker with a source-derived evidence focus mask."""

    def forward_nodes(self, encoded, node_types, own, positions, edges, features, *,
                      focus_mask=None, focus_mode="owned"):
        if focus_mode not in {"owned", "path_query", "path_only"}:
            raise ValueError("unknown causal path focus mode")
        if encoded.ndim != 2 or len(encoded) != len(node_types) or not bool(own.gt(0).any()):
            raise ValueError("invalid source-aligned node input")
        hidden = self.code_projection(encoded) + self.node_type(node_types)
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
            raise ValueError("causal path focus must select at least one node")
        query = (hidden * focus[:, None]).sum(0) / focus.sum()
        score = (self.page_key(hidden) * self.page_query(query)[None, :]).sum(-1) / math.sqrt(self.d_model)
        if focus_mode == "path_only":
            score = score.masked_fill(focus <= 0, float("-inf"))
        text = (hidden * score.softmax(0)[:, None]).sum(0, keepdim=True)
        return self._heads(self.fuse_hidden(text, self.encode_structure(features.reshape(1, -1))))


def trainable_parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
