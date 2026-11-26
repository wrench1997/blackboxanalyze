"""Structure-aligned long-context ranker for JavaScript source localization.

The model keeps exactly the historical ``root_cause`` and ``call_site``
outputs, but fixes the representation/objective mismatch diagnosed after
PG-438:

* every dependency line can be scored cheaply by a source-derived structural
  encoder, so full-package listwise supervision is practical;
* parser candidates additionally receive the PG-438 sliding-window
  Transformer representation;
* a learned interaction gate fuses code text with AST/CFG/DFG and verified
  package-call-graph facts.

No package name, version, advisory, expected line, evaluator answer, or raw
runtime response is accepted by this module.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor, nn

from app.causal_graph_ranker import CAUSAL_FEATURE_DIM
from app.line_span_encoder import VOCAB_SIZE
from app.sliding_transformer_span_encoder import (
    DEFAULT_WINDOW_STRIDE,
    DEFAULT_WINDOW_TOKENS,
    MAX_LONG_CONTEXT_TOKENS,
    SlidingWindowTransformerEncoder,
)


class StructureAlignedSpanRanker(nn.Module):
    """Sparse text + dense structural ranker with two existing output slots."""

    def __init__(
        self,
        *,
        structural_feature_dim: int = CAUSAL_FEATURE_DIM,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        num_heads: int = 4,
        token_layers: int = 2,
        window_layers: int = 1,
        window_tokens: int = DEFAULT_WINDOW_TOKENS,
        window_stride: int = DEFAULT_WINDOW_STRIDE,
        max_context_tokens: int = MAX_LONG_CONTEXT_TOKENS,
        position_mode: str = "sinusoidal_target_relative",
    ) -> None:
        super().__init__()
        if int(structural_feature_dim) <= 0:
            raise ValueError("structural_feature_dim must be positive")
        if int(d_model) <= 0:
            raise ValueError("d_model must be positive")
        self.structural_feature_dim = int(structural_feature_dim)
        self.d_model = int(d_model)
        self.text_encoder = SlidingWindowTransformerEncoder(
            vocab_size=vocab_size,
            d_model=self.d_model,
            num_heads=num_heads,
            token_layers=token_layers,
            window_layers=window_layers,
            window_tokens=window_tokens,
            window_stride=window_stride,
            max_context_tokens=max_context_tokens,
            position_mode=position_mode,
        )
        self.structure_encoder = nn.Sequential(
            nn.Linear(self.structural_feature_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )
        self.interaction = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Sigmoid(),
        )
        self.output_norm = nn.LayerNorm(self.d_model)
        hidden = max(self.d_model // 2, 1)
        self.shared_proj = nn.Sequential(nn.Linear(self.d_model, hidden), nn.GELU())
        self.root_head = nn.Linear(hidden, 1)
        self.call_head = nn.Linear(hidden, 1)

    def encode_structure(self, structural_features: Tensor) -> Tensor:
        if structural_features.ndim != 2:
            raise ValueError("structural_features must have shape (batch, feature)")
        if structural_features.shape[1] != self.structural_feature_dim:
            raise ValueError(
                f"expected {self.structural_feature_dim} structural features, "
                f"got {structural_features.shape[1]}"
            )
        return self.structure_encoder(structural_features.float())

    def fuse_hidden(self, text_hidden: Tensor, structure_hidden: Tensor) -> Tensor:
        if text_hidden.shape != structure_hidden.shape:
            raise ValueError("text and structure hidden tensors must have the same shape")
        interaction = self.interaction(
            torch.cat(
                [
                    text_hidden,
                    structure_hidden,
                    text_hidden * structure_hidden,
                    text_hidden - structure_hidden,
                ],
                dim=-1,
            )
        )
        gate = self.fusion_gate(torch.cat([text_hidden, structure_hidden], dim=-1))
        return self.output_norm(structure_hidden + gate * interaction)

    def _heads(self, hidden: Tensor) -> Dict[str, Tensor]:
        projected = self.shared_proj(hidden)
        return {
            "root_cause_logit": self.root_head(projected).squeeze(-1),
            "call_site_logit": self.call_head(projected).squeeze(-1),
        }

    def forward_structure(self, structural_features: Tensor) -> Dict[str, Tensor]:
        """Score any source line from bounded structural facts only."""

        return self._heads(self.output_norm(self.encode_structure(structural_features)))

    def forward(
        self,
        input_ids: Tensor,
        mask: Optional[Tensor],
        structural_features: Tensor,
    ) -> Dict[str, Tensor]:
        """Score text-eligible rows with learned text/structure interaction."""

        text_hidden = self.text_encoder(input_ids, mask)
        structure_hidden = self.encode_structure(structural_features)
        return self._heads(self.fuse_hidden(text_hidden, structure_hidden))


__all__ = ["StructureAlignedSpanRanker"]
