"""Ordered AST condition composition for PG-494.

This is a representation/readout intervention only.  It reuses PG-493's
condition-to-effect binding and the existing root/call output slots; no new
vulnerability or rule head is introduced.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.aligned_binding_ranker import sinusoidal
from app.causal_binding_readout_ranker import CausalBindingReadoutRanker
from app.pg488_deterministic_ranker import deterministic_destination_degree
from app.semantic_context_projection import SEMANTIC_KINDS


class OrderedConditionBindingRanker(CausalBindingReadoutRanker):
    """Compose Boolean condition nodes in source AST post-order."""

    def __init__(self, *, semantic_channel: bool = False):
        super().__init__(
            binding_edges=True,
            binding_mode="condition_effect",
            semantic_channel=semantic_channel,
        )
        self.condition_cell = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.condition_norm = nn.LayerNorm(self.d_model)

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
        condition_sequence: Tensor,
        condition_depth: Tensor,
        condition_child_slots: Tensor,
        condition_root_flags: Tensor,
        semantic_ids: Tensor | None = None,
        focus_mode: str = "path_only",
    ) -> dict[str, Tensor]:
        if focus_mode not in {"owned", "path_query", "path_only"}:
            raise ValueError("unknown ordered condition focus mode")
        node_count = len(node_types)
        masks = (focus_mask, condition_mask, effect_mask)
        if (
            encoded.ndim != 2
            or node_count != len(encoded)
            or not bool(own.gt(0).any())
            or any(mask.ndim != 1 or len(mask) != node_count or not bool(mask.gt(0).any()) for mask in masks)
        ):
            raise ValueError("invalid ordered condition input")
        if self.semantic_channel:
            if semantic_ids is None or semantic_ids.ndim != 1 or len(semantic_ids) != node_count:
                raise ValueError("semantic channel input is required")
            if semantic_ids.min() < 0 or semantic_ids.max() >= len(SEMANTIC_KINDS):
                raise ValueError("semantic kind outside fixed vocabulary")
        if (
            condition_sequence.ndim != 1
            or condition_depth.ndim != 1
            or condition_child_slots.ndim != 1
            or condition_root_flags.ndim != 1
            or not len(condition_sequence)
            or any(len(item) != len(condition_sequence) for item in (
                condition_depth, condition_child_slots, condition_root_flags
            ))
        ):
            raise ValueError("ordered condition sequence schema")
        if (
            condition_sequence.min() < 0
            or condition_sequence.max() >= node_count
            or len(torch.unique(condition_sequence)) != len(condition_sequence)
            or not bool(condition_mask[condition_sequence].gt(0).all())
            or not bool(condition_root_flags.ge(0).all())
        ):
            raise ValueError("ordered condition sequence endpoint or membership")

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

        sequence_hidden = hidden[condition_sequence]
        order = torch.arange(len(condition_sequence), device=hidden.device, dtype=hidden.dtype)
        sequence_hidden = sequence_hidden + sinusoidal(order, self.d_model)
        sequence_hidden = sequence_hidden + sinusoidal(condition_depth.to(hidden.dtype), self.d_model)
        sequence_hidden = sequence_hidden + sinusoidal(
            (condition_child_slots.to(hidden.dtype) + 1).clamp(min=0), self.d_model
        )
        state = torch.zeros(self.d_model, device=hidden.device, dtype=hidden.dtype)
        states: list[Tensor] = []
        for item in sequence_hidden:
            state = self.condition_cell(torch.cat([state, item, state * item, item - state], dim=0).unsqueeze(0)).squeeze(0)
            states.append(state)
        ordered_states = torch.stack(states, dim=0)
        roots = condition_root_flags.to(hidden.dtype).unsqueeze(1)
        condition = (ordered_states * roots).sum(0) / roots.sum().clamp(min=1)
        condition = self.condition_norm(condition)

        effect = (hidden * effect_mask[:, None]).sum(0) / effect_mask.sum().clamp(min=1)
        binding_input = torch.cat([condition, effect, condition * effect, condition - effect], dim=0).unsqueeze(0)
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


__all__ = ["OrderedConditionBindingRanker"]
