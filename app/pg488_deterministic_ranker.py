"""PG-488 deterministic implementation of the frozen aligned ranker.

The PG-486/487 baseline uses ``torch.bincount`` for destination degrees.
CUDA 11.8 on the permitted GTX 980 rejects that operator when strict
deterministic algorithms are enabled.  This subclass keeps the exact parent
topology and parameter set, replacing only the label-free degree reduction
with a deterministic one-hot reduction.  It is a runtime reproducibility
repair, not a new output head or a semantic rule.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from app.aligned_binding_ranker import AlignedBindingRanker, sinusoidal


def deterministic_destination_degree(dst: torch.Tensor, count: int, dtype: torch.dtype) -> torch.Tensor:
    """Count edge destinations without CUDA bincount/scatter atomics."""
    if dst.ndim != 1 or dst.dtype not in (torch.int32, torch.int64):
        raise ValueError("destination index schema")
    if count < 1 or (len(dst) and (int(dst.min()) < 0 or int(dst.max()) >= count)):
        raise ValueError("destination index outside node range")
    # one_hot followed by a reduction is deterministic under the strict CUDA
    # contract used by PG-488.  The bounded source candidates are small; the
    # explicit capacity check belongs to the caller, not silent truncation.
    return F.one_hot(dst.to(torch.int64), num_classes=count).to(dtype).sum(0)


class DeterministicAlignedBindingRanker(AlignedBindingRanker):
    """Parameter-compatible AlignedBindingRanker with deterministic degree math."""

    def forward_nodes(self, encoded, node_types, own, positions, edges, features):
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
        query = (hidden * own[:, None]).sum(0) / own.sum()
        score = (self.page_key(hidden) * self.page_query(query)[None, :]).sum(-1) / math.sqrt(self.d_model)
        text = (hidden * score.softmax(0)[:, None]).sum(0, keepdim=True)
        return self._heads(self.fuse_hidden(text, self.encode_structure(features.reshape(1, -1))))

