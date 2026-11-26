"""PG-491 source-grounded relational walk readout.

PG-490 showed that a single recurrent path summary can be ignored by the
existing page readout even when the summary is order-sensitive in isolation.
This module keeps the full graph outside the model and writes each ordered
walk state back to the corresponding source-derived node.  The existing
root/call outputs are retained; the walk is a representation adapter, not a
new vulnerability rule or output head.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from app.aligned_binding_ranker import sinusoidal
from app.causal_path_ranker import CausalPathAlignedRanker
from app.pg488_deterministic_ranker import deterministic_destination_degree


WALK_MODES = frozenset({"final", "transition", "transition_strong"})


class CausalRelationalWalkRanker(CausalPathAlignedRanker):
    """Condition graph nodes with an ordered source-derived relation walk.

    ``path_records`` contains only source-projected node/relation IDs.  Every
    consumed walk step is accumulated at its source node, so changing the
    order changes the node states used by the existing readout.  The optional
    ``return_walk_states`` method output is an internal training diagnostic;
    the normal public output remains exactly the two inherited logit slots.
    """

    def __init__(self, *, binding_edges: bool = True, walk_mode: str = "transition"):
        if walk_mode not in WALK_MODES:
            raise ValueError("unknown relational walk mode")
        super().__init__(binding_edges=binding_edges)
        self.walk_mode = walk_mode
        self.walk_input = nn.Linear(self.d_model, self.d_model)
        self.walk_cell = nn.GRUCell(self.d_model, self.d_model)
        self.walk_value = nn.Linear(self.d_model, self.d_model)
        self.walk_gate = nn.Linear(self.d_model * 2, self.d_model)
        self.walk_norm = nn.LayerNorm(self.d_model)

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
        if len(node_ids) < 2 or len(relation_ids) != len(node_ids) - 1:
            raise ValueError("relational walk path length mismatch")
        if any(value < 0 or value >= node_count for value in node_ids):
            raise ValueError("relational walk node outside candidate")
        if any(value < 0 or value >= self_relation_count() for value in relation_ids):
            raise ValueError("relational walk relation outside vocabulary")
        if len(node_ids) > 32:
            raise ValueError("relational walk path exceeds explicit capacity")
        return node_ids, relation_ids

    def _walk_condition(
        self,
        hidden: Tensor,
        path_records: Sequence[dict[str, Any]],
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not path_records:
            raise ValueError("relational walk requires source-derived paths")
        update_nodes: list[int] = []
        update_values: list[Tensor] = []
        transition_states: list[Tensor] = []
        transition_targets: list[Tensor] = []
        for record in path_records:
            node_ids, relation_ids = self._validate_path(record, len(hidden))
            state = hidden.new_zeros((1, self.d_model))
            for step, node_id in enumerate(node_ids):
                relation_id = relation_ids[step] if step < len(relation_ids) else 0
                relation = self.relation_type(hidden.new_tensor([relation_id], dtype=torch.long))
                step_position = hidden.new_tensor([float(step)])
                value = self.walk_input(
                    hidden[node_id].unsqueeze(0)
                    + relation
                    + sinusoidal(step_position, self.d_model)
                )
                state = self.walk_cell(value, state)
                node_state = hidden[node_id].unsqueeze(0)
                gate = torch.sigmoid(self.walk_gate(torch.cat([node_state, state], dim=-1)))
                update_nodes.append(node_id)
                update_values.append((gate * self.walk_value(state)).squeeze(0))
                if step < len(node_ids) - 1:
                    transition_states.append(state.squeeze(0))
                    target_relation = self.relation_type(
                        hidden.new_tensor([relation_ids[step]], dtype=torch.long)
                    ).squeeze(0)
                    # The target is source-derived structure only.  Detaching
                    # it prevents the pretext task from collapsing both sides.
                    transition_targets.append(
                        (hidden[node_ids[step + 1]] + target_relation).detach()
                    )
        node_index = hidden.new_tensor(update_nodes, dtype=torch.long)
        values = torch.stack(update_values, dim=0)
        assignment = F.one_hot(node_index, num_classes=len(hidden)).to(hidden.dtype).T
        accumulated = assignment @ values
        counts = assignment.sum(dim=1).clamp(min=1).unsqueeze(1)
        conditioned = self.walk_norm(hidden + accumulated / counts)
        states = torch.stack(transition_states, dim=0)
        targets = torch.stack(transition_targets, dim=0)
        return conditioned, states, targets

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
        output, _states, _targets = self._forward_nodes(
            encoded,
            node_types,
            own,
            positions,
            edges,
            features,
            focus_mask=focus_mask,
            focus_mode=focus_mode,
            path_records=path_records,
            return_walk_states=True,
        )
        return {key: value for key, value in output.items() if not key.startswith("_")}

    def forward_nodes_with_walk_states(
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
        output, states, targets = self._forward_nodes(
            encoded,
            node_types,
            own,
            positions,
            edges,
            features,
            focus_mask=focus_mask,
            focus_mode=focus_mode,
            path_records=path_records,
            return_walk_states=True,
        )
        output["_walk_states"] = states
        output["_walk_targets"] = targets
        return output

    def _forward_nodes(
        self,
        encoded: Tensor,
        node_types: Tensor,
        own: Tensor,
        positions: Tensor,
        edges: Tensor,
        features: Tensor,
        *,
        focus_mask: Tensor | None,
        focus_mode: str,
        path_records: Sequence[dict[str, Any]] | None,
        return_walk_states: bool,
    ) -> tuple[dict[str, Tensor], Tensor, Tensor]:
        if focus_mode not in {"path_only", "path_query", "owned"}:
            raise ValueError("unknown base focus mode")
        if encoded.ndim != 2 or len(encoded) != len(node_types) or not bool(own.gt(0).any()):
            raise ValueError("invalid source-aligned node input")
        hidden = self._graph_hidden(encoded, node_types, positions, edges)
        focus = own if focus_mask is None else focus_mask
        if focus.ndim != 1 or len(focus) != len(hidden) or not bool(focus.gt(0).any()):
            raise ValueError("relational walk focus must select at least one node")
        conditioned, states, targets = self._walk_condition(hidden, path_records or [])
        query = (conditioned * focus[:, None]).sum(0) / focus.sum()
        score = (self.page_key(conditioned) * self.page_query(query)[None, :]).sum(-1)
        score = score / math.sqrt(self.d_model)
        if focus_mode == "path_only":
            score = score.masked_fill(focus <= 0, float("-inf"))
        text = (conditioned * score.softmax(0)[:, None]).sum(0, keepdim=True)
        result = self._heads(self.fuse_hidden(text, self.encode_structure(features.reshape(1, -1))))
        if return_walk_states:
            return result, states, targets
        return result, states, targets


def transition_alignment_loss(output: dict[str, Tensor]) -> Tensor:
    """Label-free alignment of each walk state to its next source edge."""
    states = output.get("_walk_states")
    targets = output.get("_walk_targets")
    if states is None or targets is None or states.shape != targets.shape or not len(states):
        raise ValueError("relational walk transition tensors are missing")
    return (1.0 - F.cosine_similarity(states, targets.detach(), dim=-1)).mean()


def self_relation_count() -> int:
    from app.aligned_source_graph import RELATIONS

    return len(RELATIONS)


__all__ = [
    "CausalRelationalWalkRanker",
    "WALK_MODES",
    "transition_alignment_loss",
]
