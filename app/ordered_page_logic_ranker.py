"""PG-501 ordered page reader over frozen code-page evidence.

PG-485 already preserves every source page and computes a frozen CodeBERT
representation for each page.  Its final reader reduced those page vectors to
one length-weighted average, so a 248-page lodash region had no cross-page
attention.  This module keeps the same two output slots and structural
features, but lets an order-aware page encoder read the complete page sequence
before the existing evidence query.

The page sequence is still source-derived: page positions, lengths and
ownership come from the audited source projection.  Package names, versions,
labels and evaluator answers are not accepted here.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.pretrained_logic_ranker import PretrainedLogicRanker
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


POSITION_MODES = frozenset({"absolute", "target_relative"})


class OrderedPageLogicRanker(PretrainedLogicRanker):
    """Existing root/call readout with cross-page causal context."""

    def __init__(
        self,
        *,
        position_mode: str = "target_relative",
        d_model: int = 128,
        code_dim: int = 768,
        page_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        if position_mode not in POSITION_MODES:
            raise ValueError(f"unknown page position mode: {position_mode}")
        if int(d_model) <= 0 or int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        if int(page_layers) <= 0:
            raise ValueError("page_layers must be positive")
        # The inherited query/key and structural/root/call modules are retained
        # so this is a representation-only intervention with the same outputs.
        super().__init__(pool_mode="owned_query", d_model=d_model, code_dim=code_dim)
        self.position_mode = str(position_mode)
        self.page_layers = int(page_layers)
        self.page_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=int(d_model),
                nhead=int(num_heads),
                dim_feedforward=int(d_model) * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            ),
            num_layers=int(page_layers),
            enable_nested_tensor=False,
        )
        self.owner_embedding = nn.Embedding(2, int(d_model))
        self.length_projection = nn.Linear(1, int(d_model), bias=False)
        self.page_output_norm = nn.LayerNorm(int(d_model))

    def _position_ids(self, positions: Tensor, own_mask: Tensor, lengths: Tensor) -> Tensor:
        if self.position_mode == "absolute":
            return positions
        weights = own_mask * lengths
        if not bool(weights.gt(0).any()):
            raise ValueError("ordered page evidence has no owned page")
        center = (positions * weights).sum() / weights.sum().clamp(min=1.0)
        return positions - center

    def forward_evidence(
        self,
        code_pages: Tensor,
        own_mask: Tensor,
        positions: Tensor,
        lengths: Tensor,
        features: Tensor,
    ) -> dict[str, Tensor]:
        if code_pages.ndim != 2 or code_pages.shape[1] != self.code_projection.in_features:
            raise ValueError("invalid ordered code-page shape")
        page_count = int(code_pages.shape[0])
        if page_count == 0:
            raise ValueError("ordered page evidence is empty")
        if any(value.ndim != 1 or len(value) != page_count for value in (own_mask, positions, lengths)):
            raise ValueError("ordered page metadata mismatch")
        if not torch.isfinite(code_pages).all() or not torch.isfinite(features).all():
            raise ValueError("ordered page evidence is nonfinite")
        if not torch.isfinite(own_mask).all() or not torch.isfinite(positions).all() or not torch.isfinite(lengths).all():
            raise ValueError("ordered page metadata is nonfinite")
        if not bool(own_mask.gt(0).any()) or not bool(lengths.gt(0).all()):
            raise ValueError("ordered page evidence lacks owned/positive pages")

        hidden = self.code_projection(code_pages.float())
        position_ids = self._position_ids(positions.float(), own_mask.float(), lengths.float())
        position = sinusoidal_position_encoding(
            position_ids,
            self.d_model,
            dtype=hidden.dtype,
        )
        owner_ids = own_mask.gt(0).long().clamp_(0, 1)
        owner = self.owner_embedding(owner_ids)
        length_value = torch.log1p(lengths.float()).unsqueeze(-1)
        hidden = hidden + position + owner + self.length_projection(length_value)
        hidden = self.page_encoder(hidden.unsqueeze(0)).squeeze(0)
        hidden = self.page_output_norm(hidden)

        # Keep the inherited source-owned query mechanism.  It now queries the
        # order-aware page states rather than independently pooled page means.
        owned_weights = own_mask.float() * lengths.float()
        query = (hidden * owned_weights[:, None]).sum(0) / owned_weights.sum().clamp(min=1.0)
        score = (self.page_key(hidden) * self.page_query(query)[None, :]).sum(-1)
        score = score / math.sqrt(self.d_model)
        weights = score.softmax(0)
        text = (hidden * weights[:, None]).sum(0, keepdim=True)
        structure = self.encode_structure(features.reshape(1, -1))
        return self._heads(self.fuse_hidden(text, structure))


__all__ = ["POSITION_MODES", "OrderedPageLogicRanker"]
