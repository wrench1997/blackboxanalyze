"""Vectorized full-source memory for candidate-level structural ranking.

This is the PG-506 extension of the audited PG-505 reader.  It keeps the
complete source page stream and the existing ``root_cause_logit`` /
``call_site_logit`` heads, but scores many parser/CPG candidates from one
source file in a batch.  Candidate-local and file-global structural vectors
are passed through the existing structure channel; no new rule or verdict
head is introduced.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.full_source_anchor_memory import FullSourceAnchorMemoryRanker, overlapping_page_windows
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class CandidateStructureMemoryRanker(FullSourceAnchorMemoryRanker):
    """Score all source-file candidates while sharing one page encoding."""

    def __init__(
        self,
        *,
        structural_feature_dim: int = 32,
        slot_count: int = 8,
        window_pages: int = 32,
        window_stride: int = 16,
        d_model: int = 128,
    ) -> None:
        if int(structural_feature_dim) <= 0:
            raise ValueError("structural_feature_dim must be positive")
        super().__init__(
            slot_count=int(slot_count),
            window_pages=int(window_pages),
            window_stride=int(window_stride),
            d_model=int(d_model),
        )
        self.structural_feature_dim = int(structural_feature_dim)
        self.structure_encoder = nn.Sequential(
            nn.Linear(self.structural_feature_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )

    def encode_pages(self, code_pages: Tensor, positions: Tensor, page_lengths: Tensor) -> Tensor:
        """Encode one complete source page stream once for all candidates."""

        if code_pages.ndim != 2 or code_pages.shape[1] != self.code_projection.in_features:
            raise ValueError("invalid candidate source page representation")
        page_count = int(code_pages.shape[0])
        if page_count <= 0 or positions.ndim != 1 or page_lengths.ndim != 1:
            raise ValueError("invalid candidate page metadata")
        if len(positions) != page_count or len(page_lengths) != page_count:
            raise ValueError("candidate page metadata length mismatch")
        if not torch.isfinite(code_pages).all() or not torch.isfinite(positions).all() or not torch.isfinite(page_lengths).all():
            raise ValueError("candidate page representation is nonfinite")
        if not bool(page_lengths.gt(0).all()):
            raise ValueError("candidate page lengths must be positive")

        hidden = self.code_projection(code_pages.float())
        hidden = hidden + sinusoidal_position_encoding(
            positions.float(), self.d_model, dtype=hidden.dtype
        )
        hidden = hidden + self.owner_embedding(
            torch.ones(page_count, device=hidden.device, dtype=torch.long)
        )
        hidden = hidden + self.length_projection(torch.log1p(page_lengths.float()).unsqueeze(-1))
        hidden = self.page_encoder(hidden.unsqueeze(0)).squeeze(0)
        return self.page_output_norm(hidden)

    def encode_memory_batch(self, hidden: Tensor, anchor_masks: Tensor, page_lengths: Tensor) -> Tensor:
        """Write B candidate anchor streams into one BxS memory batch."""

        if hidden.ndim != 2 or anchor_masks.ndim != 2:
            raise ValueError("candidate memory tensors must be rank two")
        batch, page_count = anchor_masks.shape
        if hidden.shape[0] != page_count or page_lengths.ndim != 1 or len(page_lengths) != page_count:
            raise ValueError("candidate memory metadata mismatch")
        if batch <= 0 or not bool(anchor_masks.gt(0).any(dim=1).all()):
            raise ValueError("every candidate must have a parser-derived anchor")
        anchor = anchor_masks.to(hidden.dtype).clamp(0.0, 1.0)
        events = hidden.unsqueeze(0) + self.anchor_projection(anchor.unsqueeze(-1))
        slots = (self.memory_init.unsqueeze(0) + self.slot_embedding.weight.unsqueeze(0)).expand(
            batch, -1, -1
        )
        windows = overlapping_page_windows(page_count, self.window_pages, self.window_stride)
        for indexes in windows:
            index = torch.tensor(indexes, device=hidden.device, dtype=torch.long)
            window = events.index_select(1, index)
            length_weight = page_lengths.index_select(0, index).to(hidden.dtype)
            summary = (window * length_weight[None, :, None]).sum(1)
            summary = summary / length_weight.sum().clamp(min=1.0)
            summary = self.window_projection(summary)
            write_query = self.write_query(summary)
            write_logits = (self.slot_key(slots) * write_query[:, None, :]).sum(-1)
            write_weights = torch.softmax(write_logits / math.sqrt(self.d_model), dim=1)
            slot_input = summary[:, None, :].expand(-1, self.slot_count, -1).reshape(-1, self.d_model)
            slot_state = slots.reshape(-1, self.d_model)
            updated = self.memory_cell(slot_input, slot_state).reshape(batch, self.slot_count, self.d_model)
            slots = self.memory_norm(slots + write_weights[:, :, None] * (updated - slots))
        query = (events * anchor[:, :, None]).sum(1) / anchor.sum(1, keepdim=True).clamp(min=1.0)
        read_logits = (self.read_key(slots) * self.read_query(query)[:, None, :]).sum(-1)
        read_weights = torch.softmax(read_logits / math.sqrt(self.d_model), dim=1)
        return (slots * read_weights[:, :, None]).sum(1)

    def forward_candidates(
        self,
        code_pages: Tensor,
        anchor_masks: Tensor,
        positions: Tensor,
        page_lengths: Tensor,
        features: Tensor,
    ) -> dict[str, Tensor]:
        """Return existing output slots for B candidates in one source file."""

        if features.ndim != 2 or features.shape[1] != self.structural_feature_dim:
            raise ValueError("candidate structural feature shape mismatch")
        if anchor_masks.ndim != 2 or anchor_masks.shape[1] != len(code_pages):
            raise ValueError("candidate anchor matrix shape mismatch")
        hidden = self.encode_pages(code_pages, positions, page_lengths)
        memory = self.encode_memory_batch(hidden, anchor_masks, page_lengths)
        anchor = anchor_masks.to(hidden.dtype).clamp(0.0, 1.0)
        query = (hidden.unsqueeze(0) * anchor[:, :, None]).sum(1) / anchor.sum(1, keepdim=True).clamp(min=1.0)
        query = query + memory
        page_key = self.page_key(hidden).unsqueeze(0)
        page_query = self.page_query(query).unsqueeze(1)
        score = (page_key * page_query).sum(-1) / math.sqrt(self.d_model)
        score = score.masked_fill(anchor <= 0, float("-inf"))
        text = (hidden.unsqueeze(0) * score.softmax(1).unsqueeze(-1)).sum(1)
        structure = self.encode_structure(features.float())
        fused = self.fuse_hidden(text, structure)
        output = self._heads(fused)
        output["memory_read"] = memory
        return output


__all__ = ["CandidateStructureMemoryRanker"]
