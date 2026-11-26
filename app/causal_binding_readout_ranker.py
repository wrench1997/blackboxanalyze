"""PG-493 source-grounded condition-to-effect binding readout."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.aligned_binding_ranker import sinusoidal
from app.causal_path_ranker import CausalPathAlignedRanker
from app.pg488_deterministic_ranker import deterministic_destination_degree
from app.semantic_context_projection import SEMANTIC_KINDS


BINDING_MODES = frozenset({"effect_only", "condition_effect"})


class CausalBindingReadoutRanker(CausalPathAlignedRanker):
    """Compose a source-derived condition summary with an effect summary.

    The adapter changes only the representation delivered to the inherited
    root/call slots.  ``condition_mask`` and ``effect_mask`` are projected from
    AST control subtrees and source write nodes; no vulnerability label or
    evaluator answer is used to build them.
    """

    def __init__(
        self,
        *,
        binding_edges: bool = True,
        binding_mode: str = "condition_effect",
        semantic_channel: bool = False,
    ):
        if binding_mode not in BINDING_MODES:
            raise ValueError("unknown causal binding mode")
        super().__init__(binding_edges=binding_edges)
        self.binding_mode = binding_mode
        self.semantic_channel = bool(semantic_channel)
        if self.semantic_channel:
            self.semantic_type = nn.Embedding(len(SEMANTIC_KINDS), self.d_model)
        self.binding_adapter = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.binding_gate = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Sigmoid(),
        )
        self.binding_norm = nn.LayerNorm(self.d_model)

    def forward_nodes(
        self,
        encoded: Tensor,
        node_types: Tensor,
        own: Tensor,
        positions: Tensor,
        edges: Tensor,
        features: Tensor,
        *,
        focus_mask: Tensor,
        condition_mask: Tensor,
        effect_mask: Tensor,
        semantic_ids: Tensor | None = None,
        focus_mode: str = "path_only",
    ) -> dict[str, Tensor]:
        if focus_mode not in {"owned", "path_query", "path_only"}:
            raise ValueError("unknown causal binding focus mode")
        node_count = len(node_types)
        if (
            encoded.ndim != 2
            or node_count != len(encoded)
            or not bool(own.gt(0).any())
            or any(mask.ndim != 1 or len(mask) != node_count or not bool(mask.gt(0).any())
                   for mask in (focus_mask, effect_mask))
        ):
            raise ValueError("invalid causal binding input")
        if self.semantic_channel:
            if semantic_ids is None or semantic_ids.ndim != 1 or len(semantic_ids) != node_count:
                raise ValueError("semantic channel input is required")
            if semantic_ids.min() < 0 or semantic_ids.max() >= len(SEMANTIC_KINDS):
                raise ValueError("semantic kind outside fixed vocabulary")
        hidden = self.code_projection(encoded) + self.node_type(node_types)
        if self.semantic_channel:
            hidden = hidden + self.semantic_type(semantic_ids)
        hidden = self.node_norm(hidden + sinusoidal(positions, self.d_model))
        if edges.ndim != 2 or edges.shape[1] != 4:
            raise ValueError("edge schema")
        active = edges if self.binding_edges else edges[edges[:, 2] < 2]
        if not len(active):
            raise ValueError("no AST topology")
        src, dst, kind, slot = active.T
        if src.min() < 0 or dst.min() < 0 or src.max() >= node_count or dst.max() >= node_count:
            raise ValueError("edge endpoint outside candidate")
        edge_hidden = self.relation_type(kind) + sinusoidal((slot + 1).float(), self.d_model)
        degree = deterministic_destination_degree(dst, node_count, hidden.dtype).clamp(min=1)[:, None]
        for _ in range(3):
            values = torch.tanh(self.message(hidden[src] + edge_hidden))
            aggregate = torch.zeros_like(hidden).index_add(0, dst, values) / degree
            hidden = self.update(aggregate, hidden)

        condition_denominator = condition_mask.sum().clamp(min=1)
        condition = (hidden * condition_mask[:, None]).sum(0) / condition_denominator
        effect = (hidden * effect_mask[:, None]).sum(0) / effect_mask.sum().clamp(min=1)
        if self.binding_mode == "effect_only":
            condition = torch.zeros_like(condition)
        binding_input = torch.cat(
            [condition, effect, condition * effect, condition - effect], dim=0
        ).unsqueeze(0)
        binding = self.binding_adapter(binding_input).squeeze(0)
        gate = self.binding_gate(torch.cat([effect, binding], dim=0).unsqueeze(0)).squeeze(0)
        conditioned = hidden + effect_mask[:, None] * gate[None, :] * binding[None, :]

        query = (conditioned * focus_mask[:, None]).sum(0) / focus_mask.sum().clamp(min=1)
        score = (self.page_key(conditioned) * self.page_query(query)[None, :]).sum(-1)
        score = score / math.sqrt(self.d_model)
        if focus_mode == "path_only":
            score = score.masked_fill(focus_mask <= 0, float("-inf"))
        text = (conditioned * score.softmax(0)[:, None]).sum(0, keepdim=True)
        text = self.binding_norm(text + binding.unsqueeze(0))
        return self._heads(self.fuse_hidden(text, self.encode_structure(features.reshape(1, -1))))


__all__ = ["BINDING_MODES", "CausalBindingReadoutRanker"]
