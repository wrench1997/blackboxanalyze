"""Full-source page memory with a parser-derived candidate anchor.

The module keeps the complete source page stream and a reversible anchor mask
separate.  The anchor is produced by the source/CPG projection, not by a
vulnerability label.  A bounded memory matrix summarizes the page stream and
is injected before the inherited ``root_cause_logit`` and ``call_site_logit``
outputs.  No rule, payload, CVE or new decision head is introduced.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.ordered_page_logic_ranker import OrderedPageLogicRanker


def overlapping_page_windows(count: int, window_size: int, stride: int) -> list[tuple[int, ...]]:
    """Return a complete ordered cover of pages without silent truncation."""

    count = int(count)
    window_size = int(window_size)
    stride = int(stride)
    if count <= 0 or window_size <= 0 or stride <= 0 or stride > window_size:
        raise ValueError("invalid full-source page window contract")
    windows: list[tuple[int, ...]] = []
    start = 0
    while start < count:
        end = min(start + window_size, count)
        windows.append(tuple(range(start, end)))
        if end == count:
            break
        start += stride
    covered = {index for window in windows for index in window}
    if covered != set(range(count)):
        raise ValueError("full-source page windows dropped a page")
    return windows


class FullSourceAnchorMemoryRanker(OrderedPageLogicRanker):
    """Read a full source page stream through a bounded anchor-aware memory."""

    def __init__(
        self,
        *,
        slot_count: int = 8,
        window_pages: int = 32,
        window_stride: int = 16,
        d_model: int = 128,
    ) -> None:
        if int(slot_count) <= 0 or int(slot_count) > 64:
            raise ValueError("slot_count must be in 1..64")
        if int(window_pages) <= 0 or int(window_stride) <= 0 or int(window_stride) > int(window_pages):
            raise ValueError("invalid full-source page window contract")
        super().__init__(position_mode="absolute", d_model=int(d_model))
        self.slot_count = int(slot_count)
        self.window_pages = int(window_pages)
        self.window_stride = int(window_stride)
        self.memory_init = nn.Parameter(torch.empty(self.slot_count, self.d_model))
        nn.init.normal_(self.memory_init, mean=0.0, std=0.02)
        self.slot_embedding = nn.Embedding(self.slot_count, self.d_model)
        self.anchor_projection = nn.Linear(1, self.d_model)
        self.window_projection = nn.Linear(self.d_model, self.d_model)
        self.write_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.slot_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.memory_cell = nn.GRUCell(self.d_model, self.d_model)
        self.memory_norm = nn.LayerNorm(self.d_model)
        self.read_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.read_key = nn.Linear(self.d_model, self.d_model, bias=False)

    def encode_memory(
        self,
        hidden: Tensor,
        anchor_mask: Tensor,
        page_lengths: Tensor,
    ) -> tuple[Tensor, Tensor, list[tuple[int, ...]], Tensor]:
        if hidden.ndim != 2 or len(hidden) != len(anchor_mask) or len(hidden) != len(page_lengths):
            raise ValueError("full-source memory metadata mismatch")
        if not bool(anchor_mask.gt(0).any()):
            raise ValueError("full-source memory has no parser-derived anchor")
        anchor = anchor_mask.to(hidden.dtype).clamp(0.0, 1.0)
        events = hidden + self.anchor_projection(anchor[:, None])
        slots = self.memory_init + self.slot_embedding.weight
        windows = overlapping_page_windows(len(hidden), self.window_pages, self.window_stride)
        for indexes in windows:
            index = torch.tensor(indexes, device=hidden.device, dtype=torch.long)
            window = events.index_select(0, index)
            # Length is a source-derived feature, not a package or label token.
            length_weight = page_lengths.index_select(0, index).to(hidden.dtype)
            summary = (window * length_weight[:, None]).sum(0) / length_weight.sum().clamp(min=1.0)
            summary = self.window_projection(summary)
            write_logits = (self.slot_key(slots) * self.write_query(summary)[None, :]).sum(-1)
            write_weights = torch.softmax(write_logits / math.sqrt(self.d_model), dim=0)
            updated = self.memory_cell(summary.expand(self.slot_count, -1), slots)
            slots = self.memory_norm(slots + write_weights[:, None] * (updated - slots))
        query = (events * anchor[:, None]).sum(0) / anchor.sum().clamp(min=1.0)
        read_logits = (self.read_key(slots) * self.read_query(query)[None, :]).sum(-1)
        read_weights = torch.softmax(read_logits / math.sqrt(self.d_model), dim=0)
        read = (slots * read_weights[:, None]).sum(0)
        return slots, read, windows, read_weights

    def forward_evidence(
        self,
        code_pages: Tensor,
        anchor_mask: Tensor,
        positions: Tensor,
        page_lengths: Tensor,
        features: Tensor,
        *,
        return_memory_diagnostics: bool = False,
    ) -> dict[str, Tensor | list[tuple[int, ...]]]:
        if code_pages.ndim != 2 or code_pages.shape[1] != self.code_projection.in_features:
            raise ValueError("invalid full-source page representation")
        page_count = int(code_pages.shape[0])
        if page_count == 0:
            raise ValueError("full-source page stream is empty")
        if any(value.ndim != 1 or len(value) != page_count for value in (anchor_mask, positions, page_lengths)):
            raise ValueError("full-source page metadata mismatch")
        if not torch.isfinite(code_pages).all() or not torch.isfinite(features).all():
            raise ValueError("full-source page representation is nonfinite")
        if not torch.isfinite(anchor_mask).all() or not torch.isfinite(positions).all() or not torch.isfinite(page_lengths).all():
            raise ValueError("full-source page metadata is nonfinite")
        if not bool(anchor_mask.gt(0).any()) or not bool(page_lengths.gt(0).all()):
            raise ValueError("full-source page stream lacks anchor/positive lengths")

        # Keep the same explicit positional path as the parent reader.  Full
        # source pages are all part of one file, so absolute source positions
        # are the correct coordinates; the candidate anchor is a separate
        # routing mask and must not change the coordinates.
        from app.sliding_transformer_span_encoder import sinusoidal_position_encoding

        hidden = self.code_projection(code_pages.float())
        hidden = hidden + sinusoidal_position_encoding(
            positions.float(), self.d_model, dtype=hidden.dtype
        )
        hidden = hidden + self.owner_embedding(torch.ones(page_count, device=hidden.device, dtype=torch.long))
        hidden = hidden + self.length_projection(torch.log1p(page_lengths.float()).unsqueeze(-1))
        hidden = self.page_encoder(hidden.unsqueeze(0)).squeeze(0)
        hidden = self.page_output_norm(hidden)

        slots, memory, windows, read_weights = self.encode_memory(hidden, anchor_mask, page_lengths)
        anchor = anchor_mask.to(hidden.dtype).clamp(0.0, 1.0)
        query = (hidden * anchor[:, None]).sum(0) / anchor.sum().clamp(min=1.0)
        query = query + memory
        score = (self.page_key(hidden) * self.page_query(query)[None, :]).sum(-1)
        score = score / math.sqrt(self.d_model)
        score = score.masked_fill(anchor <= 0, float("-inf"))
        text = (hidden * score.softmax(0)[:, None]).sum(0, keepdim=True)
        # The anchor is a routing mask.  With a single anchor page, the
        # masked softmax is exactly one and the memory-to-page-score path is
        # mathematically constant, which can leave the memory parameters
        # disconnected from the inherited output heads.  Feed the bounded
        # readout into the existing text residual before fusion so every
        # anchored source, including one-page candidates, has a real gradient
        # path without adding a rule/output head or a post-hoc repair rule.
        text = text + memory.unsqueeze(0)
        structure = self.encode_structure(features.reshape(1, -1))
        output = self._heads(self.fuse_hidden(text, structure))
        if return_memory_diagnostics:
            output = dict(output)
            output["memory_matrix"] = slots
            output["memory_read"] = memory
            output["memory_read_weights"] = read_weights
            output["window_count"] = torch.tensor(len(windows), device=hidden.device)
            output["window_pointer_count"] = torch.tensor(sum(len(window) for window in windows), device=hidden.device)
            output["window_indices"] = windows
        return output


__all__ = ["FullSourceAnchorMemoryRanker", "overlapping_page_windows"]
