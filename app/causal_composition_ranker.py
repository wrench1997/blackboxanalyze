"""PG-490 source-grounded causal-composition readout.

The aligned graph and the evidence path are produced by the source projector;
this module does not infer a vulnerability rule and never receives labels or
evaluator metadata.  It adds one small order-sensitive composition adapter to
the existing PG-489 ranker.  The public outputs remain the existing root/call
slots; there is no new rule head.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from app.aligned_binding_ranker import sinusoidal
from app.causal_path_ranker import CausalPathAlignedRanker
from app.pg488_deterministic_ranker import deterministic_destination_degree


COMPOSITION_MODES = frozenset({
    "query",
    "residual",
    "path_only",
})


class CausalCompositionAlignedRanker(CausalPathAlignedRanker):
    """Existing graph ranker plus a bounded ordered-path composer.

    ``path_records`` contains only source-derived node and relation IDs.  Each
    path is consumed in source order by a GRUCell.  The resulting summary is a
    query for the already-existing page readout; it is not an independent
    output or a post-hoc safety rule.
    """

    def __init__(self, *, binding_edges: bool = True, composition_mode: str = "residual"):
        if composition_mode not in COMPOSITION_MODES:
            raise ValueError("unknown composition mode")
        super().__init__(binding_edges=binding_edges)
        self.composition_mode = composition_mode
        self.composition_input = nn.Linear(self.d_model, self.d_model)
        self.composition_cell = nn.GRUCell(self.d_model, self.d_model)
        self.composition_norm = nn.LayerNorm(self.d_model)
        self.composition_fuse = nn.Linear(self.d_model * 2, self.d_model)
        if composition_mode != "residual":
            # Keep the state schema comparable, but do not count an unused
            # residual projection as a trainable parameter in query-only arms.
            for parameter in self.composition_fuse.parameters():
                parameter.requires_grad_(False)

    def _graph_hidden(
        self,
        encoded: Tensor,
        node_types: Tensor,
        positions: Tensor,
        edges: Tensor,
    ) -> Tensor:
        if encoded.ndim != 2 or len(encoded) != len(node_types):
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
        return hidden

    @staticmethod
    def _validate_path(path: dict[str, Any], node_count: int) -> tuple[list[int], list[int]]:
        node_ids = [int(value) for value in path.get("node_ids", [])]
        relation_ids = [int(value) for value in path.get("relation_ids", [])]
        if not node_ids or len(relation_ids) != len(node_ids) - 1:
            raise ValueError("causal composition path length mismatch")
        if any(value < 0 or value >= node_count for value in node_ids):
            raise ValueError("causal composition path node outside candidate")
        if any(value < 0 or value >= self_relation_count() for value in relation_ids):
            raise ValueError("causal composition relation outside vocabulary")
        if len(node_ids) > 32:
            raise ValueError("causal composition path exceeds explicit capacity")
        return node_ids, relation_ids

    def _compose_paths(
        self,
        hidden: Tensor,
        path_records: Sequence[dict[str, Any]],
    ) -> Tensor:
        if not path_records:
            raise ValueError("causal composition requires source-derived paths")
        summaries = []
        for record in path_records:
            node_ids, relation_ids = self._validate_path(record, len(hidden))
            state = hidden.new_zeros((1, self.d_model))
            for step, node_id in enumerate(node_ids):
                relation_id = relation_ids[step] if step < len(relation_ids) else 0
                node = hidden[node_id].unsqueeze(0)
                relation = self.relation_type(hidden.new_tensor([relation_id], dtype=torch.long))
                step_position = hidden.new_tensor([float(step)])
                value = self.composition_input(
                    node + relation + sinusoidal(step_position, self.d_model)
                )
                state = self.composition_cell(value, state)
            summaries.append(self.composition_norm(state.squeeze(0)))
        return torch.stack(summaries, dim=0).mean(dim=0)

    def forward_nodes(
        self,
        encoded: Tensor,
        node_types: Tensor,
        own: Tensor,
        positions: Tensor,
        edges: Tensor,
        features: Tensor,
        *,
        focus_mask: Tensor | None = None,
        focus_mode: str = "path_only",
        path_records: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Tensor]:
        if focus_mode not in {"path_only", "path_query", "owned"}:
            raise ValueError("unknown base focus mode")
        if encoded.ndim != 2 or len(encoded) != len(node_types) or not bool(own.gt(0).any()):
            raise ValueError("invalid source-aligned node input")
        hidden = self._graph_hidden(encoded, node_types, positions, edges)
        focus = own if focus_mask is None else focus_mask
        if focus.ndim != 1 or len(focus) != len(hidden) or not bool(focus.gt(0).any()):
            raise ValueError("causal composition focus must select at least one node")
        base_query = (hidden * focus[:, None]).sum(0) / focus.sum()
        composition = self._compose_paths(hidden, path_records or [])
        if self.composition_mode == "query":
            query = composition
        elif self.composition_mode == "path_only":
            query = composition
        else:
            query = self.composition_fuse(torch.cat([base_query, composition], dim=0).unsqueeze(0)).squeeze(0)
        score = (self.page_key(hidden) * self.page_query(query)[None, :]).sum(-1) / math.sqrt(self.d_model)
        if self.composition_mode == "path_only":
            score = score.masked_fill(focus <= 0, float("-inf"))
        text = (hidden * score.softmax(0)[:, None]).sum(0, keepdim=True)
        return self._heads(self.fuse_hidden(text, self.encode_structure(features.reshape(1, -1))))


def self_relation_count() -> int:
    # Keep the check local and independent of any package/evaluator metadata.
    from app.aligned_source_graph import RELATIONS

    return len(RELATIONS)


__all__ = ["CausalCompositionAlignedRanker", "COMPOSITION_MODES"]
