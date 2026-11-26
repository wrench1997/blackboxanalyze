"""Source-aligned sliding-window memory for long JavaScript evidence streams.

The module deliberately keeps the graph and the source pointer separate from
the learned memory.  A window is only a routing unit: the exact token/node
spans and AST/CFG/DFG edges remain in the audited sidecar and can be rendered
for a human reviewer.  The ranker reuses the existing root/call outputs and
does not add a vulnerability-rule or payload head.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
from torch import Tensor, nn

from app.aligned_binding_ranker import sinusoidal
from app.causal_binding_readout_ranker import CausalBindingReadoutRanker
from app.pg488_deterministic_ranker import deterministic_destination_degree


def overlapping_windows(count: int, window_size: int, stride: int) -> list[tuple[int, ...]]:
    """Return an ordered, overlapping cover without silently dropping nodes."""

    count = int(count)
    window_size = int(window_size)
    stride = int(stride)
    if count <= 0 or window_size <= 0 or stride <= 0 or stride > window_size:
        raise ValueError("invalid source window contract")
    result: list[tuple[int, ...]] = []
    start = 0
    while start < count:
        end = min(start + window_size, count)
        result.append(tuple(range(start, end)))
        if end == count:
            break
        start += stride
    covered = {index for window in result for index in window}
    if covered != set(range(count)):
        raise ValueError("source window cover dropped an event")
    return result


class SourceAlignedMemoryRanker(CausalBindingReadoutRanker):
    """Existing source graph readout with a bounded, source-aligned memory.

    The parent graph message passing remains intact.  The new adapter reads
    graph-enriched node states in source order, updates a small matrix once per
    overlapping window, and injects only the final read vector before the
    inherited ``root_cause_logit``/``call_site_logit`` heads.
    """

    def __init__(
        self,
        *,
        slot_count: int = 8,
        window_size: int = 16,
        window_stride: int = 8,
        d_model: int = 128,
    ) -> None:
        if int(slot_count) <= 0 or int(slot_count) > 64:
            raise ValueError("slot_count must be in 1..64")
        if int(window_size) <= 0 or int(window_stride) <= 0 or int(window_stride) > int(window_size):
            raise ValueError("invalid source window contract")
        super().__init__(binding_edges=True, binding_mode="condition_effect")
        if self.d_model != int(d_model):
            raise ValueError("source-aligned memory requires the inherited d128 ranker")
        self.slot_count = int(slot_count)
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self.memory_init = nn.Parameter(torch.empty(self.slot_count, self.d_model))
        nn.init.normal_(self.memory_init, mean=0.0, std=0.02)
        self.slot_embedding = nn.Embedding(self.slot_count, self.d_model)
        self.role_projection = nn.Linear(4, self.d_model)
        self.window_projection = nn.Linear(self.d_model, self.d_model)
        self.write_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.slot_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.memory_cell = nn.GRUCell(self.d_model, self.d_model)
        self.memory_norm = nn.LayerNorm(self.d_model)
        self.read_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.read_key = nn.Linear(self.d_model, self.d_model, bias=False)

    def _graph_hidden(
        self,
        encoded: Tensor,
        node_types: Tensor,
        positions: Tensor,
        edges: Tensor,
    ) -> Tensor:
        hidden = self.code_projection(encoded) + self.node_type(node_types)
        hidden = self.node_norm(hidden + sinusoidal(positions, self.d_model))
        if edges.ndim != 2 or edges.shape[1] != 4 or not len(edges):
            raise ValueError("source graph edge schema")
        src, dst, kind, slot = edges.T
        count = len(hidden)
        if int(src.min()) < 0 or int(dst.min()) < 0 or int(src.max()) >= count or int(dst.max()) >= count:
            raise ValueError("source graph edge endpoint outside node capacity")
        edge_hidden = self.relation_type(kind) + sinusoidal((slot + 1).float(), self.d_model)
        degree = deterministic_destination_degree(dst, count, hidden.dtype).clamp(min=1)[:, None]
        for _ in range(3):
            values = torch.tanh(self.message(hidden[src] + edge_hidden))
            aggregate = torch.zeros_like(hidden).index_add(0, dst, values) / degree
            hidden = self.update(aggregate, hidden)
        return hidden

    def encode_memory(
        self,
        hidden: Tensor,
        own: Tensor,
        positions: Tensor,
        focus_mask: Tensor,
        condition_mask: Tensor,
        effect_mask: Tensor,
    ) -> tuple[Tensor, Tensor, list[tuple[int, ...]], Tensor]:
        count = len(hidden)
        roles = torch.stack((own, focus_mask, condition_mask, effect_mask), dim=-1).to(hidden.dtype)
        events = hidden + self.role_projection(roles) + sinusoidal(positions, self.d_model)
        slots = self.memory_init + self.slot_embedding.weight
        windows = overlapping_windows(count, self.window_size, self.window_stride)
        window_states: list[Tensor] = []
        for indexes in windows:
            index = torch.tensor(indexes, device=hidden.device, dtype=torch.long)
            window = events.index_select(0, index)
            # Every source window contributes exactly once in order.  Overlap
            # is intentional and is recorded by the sidecar pointer.
            summary = self.window_projection(window.mean(0))
            write_logits = (self.slot_key(slots) * self.write_query(summary)[None, :]).sum(-1)
            write_weights = torch.softmax(write_logits / math.sqrt(self.d_model), dim=0)
            updated = self.memory_cell(summary.expand(self.slot_count, -1), slots)
            slots = self.memory_norm(slots + write_weights[:, None] * (updated - slots))
            window_states.append(summary)
        window_matrix = torch.stack(window_states)
        query = (events * focus_mask[:, None]).sum(0) / focus_mask.sum().clamp(min=1.0)
        read_logits = (self.read_key(slots) * self.read_query(query)[None, :]).sum(-1)
        read_weights = torch.softmax(read_logits / math.sqrt(self.d_model), dim=0)
        read = (slots * read_weights[:, None]).sum(0)
        return slots, read, windows, read_weights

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
        return_memory_diagnostics: bool = False,
    ) -> dict[str, Tensor | list[tuple[int, ...]]]:
        if focus_mode not in {"owned", "path_query", "path_only"}:
            raise ValueError("unknown source-aligned memory focus mode")
        count = len(node_types)
        if (
            encoded.ndim != 2
            or encoded.shape[0] != count
            or not bool(own.gt(0).any())
            or any(mask.ndim != 1 or len(mask) != count or not bool(mask.gt(0).any())
                   for mask in (focus_mask, effect_mask))
        ):
            raise ValueError("invalid source-aligned memory input")
        if semantic_ids is not None:
            raise ValueError("semantic ids are not part of the frozen SAM contract")
        hidden = self._graph_hidden(encoded, node_types, positions, edges)
        slots, memory, windows, read_weights = self.encode_memory(
            hidden, own, positions, focus_mask, condition_mask, effect_mask
        )
        condition = (hidden * condition_mask[:, None]).sum(0) / condition_mask.sum().clamp(min=1.0)
        effect = (hidden * effect_mask[:, None]).sum(0) / effect_mask.sum().clamp(min=1.0)
        binding_input = torch.cat([condition, effect, condition * effect, condition - effect], dim=0).unsqueeze(0)
        binding = self.binding_adapter(binding_input).squeeze(0)
        gate = self.binding_gate(torch.cat([effect, binding], dim=0).unsqueeze(0)).squeeze(0)
        conditioned = hidden + effect_mask[:, None] * gate[None, :] * binding[None, :]
        query = (conditioned * focus_mask[:, None]).sum(0) / focus_mask.sum().clamp(min=1.0)
        query = query + memory
        score = (self.page_key(conditioned) * self.page_query(query)[None, :]).sum(-1)
        score = score / math.sqrt(self.d_model)
        if focus_mode == "path_only":
            score = score.masked_fill(focus_mask <= 0, float("-inf"))
        text = (conditioned * score.softmax(0)[:, None]).sum(0, keepdim=True)
        text = self.binding_norm(text + binding.unsqueeze(0) + memory.unsqueeze(0))
        output = self._heads(self.fuse_hidden(text, self.encode_structure(features.reshape(1, -1))))
        if return_memory_diagnostics:
            output = dict(output)
            output["memory_matrix"] = slots
            output["memory_read"] = memory
            output["memory_read_weights"] = read_weights
            output["window_count"] = torch.tensor(len(windows), device=hidden.device)
            output["window_pointer_count"] = torch.tensor(sum(len(w) for w in windows), device=hidden.device)
            output["window_indices"] = windows
        return output


__all__ = ["SourceAlignedMemoryRanker", "overlapping_windows"]
