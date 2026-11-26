"""Continuous vector memory for bounded long-context logic experiments.

The memory is intentionally opaque: it is a small ``slot_count x d_model``
matrix updated one page at a time.  Exact source/graph evidence remains
outside the matrix for audit and human review.  The class reuses the existing
root/call outputs and adds no decision head.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.pretrained_logic_ranker import PretrainedLogicRanker
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class TailWindowLogicRanker(PretrainedLogicRanker):
    """Explicit local-context control; the dataset itself is never truncated."""

    def __init__(self, *, window_pages: int = 8, d_model: int = 128, code_dim: int = 32) -> None:
        if int(window_pages) <= 0:
            raise ValueError("window_pages must be positive")
        super().__init__(pool_mode="length_mean", d_model=d_model, code_dim=code_dim)
        self.window_pages = int(window_pages)

    def forward_evidence(self, code_pages, own_mask, positions, lengths, features):
        if len(code_pages) <= self.window_pages:
            return super().forward_evidence(code_pages, own_mask, positions, lengths, features)
        start = len(code_pages) - self.window_pages
        return super().forward_evidence(
            code_pages[start:], own_mask[start:], positions[start:], lengths[start:], features
        )


class ContinuousMemoryLogicRanker(PretrainedLogicRanker):
    """Stream all pages into a bounded recurrent memory before the old heads."""

    def __init__(
        self,
        *,
        slot_count: int = 8,
        d_model: int = 128,
        code_dim: int = 32,
    ) -> None:
        if int(slot_count) <= 0 or int(slot_count) > 64:
            raise ValueError("slot_count must be in 1..64")
        super().__init__(pool_mode="owned_query", d_model=d_model, code_dim=code_dim)
        self.slot_count = int(slot_count)
        self.memory_init = nn.Parameter(torch.empty(self.slot_count, self.d_model))
        nn.init.normal_(self.memory_init, mean=0.0, std=0.02)
        self.slot_embedding = nn.Embedding(self.slot_count, self.d_model)
        self.page_value = nn.Linear(self.d_model, self.d_model)
        self.metadata_projection = nn.Linear(2, self.d_model)
        self.write_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.slot_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.memory_cell = nn.GRUCell(self.d_model, self.d_model)
        self.memory_norm = nn.LayerNorm(self.d_model)
        for parameter in self.call_head.parameters():
            parameter.requires_grad_(False)

    def _validate(self, code_pages, own_mask, positions, lengths, features) -> None:
        if code_pages.ndim != 2 or code_pages.shape[1] != self.code_projection.in_features:
            raise ValueError("invalid continuous-memory page shape")
        page_count = int(code_pages.shape[0])
        if page_count == 0 or any(value.ndim != 1 or len(value) != page_count for value in (own_mask, positions, lengths)):
            raise ValueError("continuous-memory page metadata mismatch")
        if not torch.isfinite(code_pages).all() or not torch.isfinite(features).all():
            raise ValueError("continuous-memory page evidence is nonfinite")
        if not torch.isfinite(own_mask).all() or not torch.isfinite(positions).all() or not torch.isfinite(lengths).all():
            raise ValueError("continuous-memory page metadata is nonfinite")
        if not bool(own_mask.gt(0).any()) or not bool(lengths.gt(0).all()):
            raise ValueError("continuous-memory evidence lacks owned/positive pages")

    def encode_memory(self, code_pages, own_mask, positions, lengths) -> tuple[Tensor, Tensor]:
        hidden = self.code_projection(code_pages.float())
        position = sinusoidal_position_encoding(positions.float(), self.d_model, dtype=hidden.dtype)
        owner_ids = own_mask.gt(0).long().clamp_(0, 1)
        hidden = hidden + position
        # Length is source-derived metadata; its log scale prevents large files
        # from dominating solely because they contain more bytes.
        length_bias = torch.log1p(lengths.float()).unsqueeze(-1)
        metadata = torch.cat([length_bias / 8.0, owner_ids.to(hidden.dtype).unsqueeze(-1)], dim=-1)
        # Keep source ownership and page size explicit without introducing an
        # output head; both are available from the audited source projection.
        hidden = hidden + self.metadata_projection(metadata)

        slots = self.memory_init + self.slot_embedding.weight
        for page in hidden:
            write_logits = (self.slot_key(slots) * self.write_query(page)[None, :]).sum(-1)
            write_weights = torch.softmax(write_logits / math.sqrt(self.d_model), dim=0)
            value = self.page_value(page).expand(self.slot_count, -1)
            updated = self.memory_cell(value, slots)
            slots = self.memory_norm(slots + write_weights[:, None] * (updated - slots))
        return hidden, slots

    def forward_evidence(
        self,
        code_pages: Tensor,
        own_mask: Tensor,
        positions: Tensor,
        lengths: Tensor,
        features: Tensor,
    ) -> dict[str, Tensor]:
        self._validate(code_pages, own_mask, positions, lengths, features)
        hidden, slots = self.encode_memory(code_pages, own_mask, positions, lengths)
        owned_weights = own_mask.float() * lengths.float()
        query = (hidden * owned_weights[:, None]).sum(0) / owned_weights.sum().clamp(min=1.0)
        read_logits = (self.page_key(slots) * self.page_query(query)[None, :]).sum(-1)
        read_weights = torch.softmax(read_logits / math.sqrt(self.d_model), dim=0)
        text = (slots * read_weights[:, None]).sum(0, keepdim=True)
        structure = self.encode_structure(features.reshape(1, -1))
        return self._heads(self.fuse_hidden(text, structure))

    def memory_matrix(
        self,
        code_pages: Tensor,
        own_mask: Tensor,
        positions: Tensor,
        lengths: Tensor,
    ) -> Tensor:
        """Return the opaque matrix for an audit/diagnostic, never a label."""
        self._validate(code_pages, own_mask, positions, lengths, torch.zeros(1, device=code_pages.device))
        return self.encode_memory(code_pages, own_mask, positions, lengths)[1]


__all__ = ["ContinuousMemoryLogicRanker", "TailWindowLogicRanker"]
