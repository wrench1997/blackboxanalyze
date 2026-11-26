"""A small source-token adapter for the existing native graph ranker."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from app.token_span_encoder import TokenSpanPooler


class TokenPreservingNativeAdapter(nn.Module):
    """Keep token order/boundaries before the unchanged graph readout.

    The wrapped model supplies the already-audited ranker and final CodeBERT
    layer.  No output head is added; ``encode_native`` still returns one
    768-dimensional vector per existing AST node.
    """

    def __init__(self, base: nn.Module, *, mode: str) -> None:
        super().__init__()
        self.ranker = base.ranker
        self.final_layer = base.final_layer
        self.pooler = TokenSpanPooler(hidden_size=768, mode=mode)
        self.pool_mode = str(mode)

    def train(self, mode: bool = True):
        super().train(mode)
        # Preserve the parent experiment's deterministic no-dropout contract.
        self.final_layer.eval()
        return self

    def encode_native(self, penultimate: Tensor, ranges) -> Tensor:
        if penultimate.ndim != 3 or penultimate.shape[0] != 1:
            raise ValueError("native microbatch must equal one")
        if not 2 < penultimate.shape[1] <= 512:
            raise ValueError("native pretrained context capacity")
        attention = penultimate.new_zeros((1, 1, 1, penultimate.shape[1]))
        hidden = self.final_layer(penultimate, attention_mask=attention)[0]
        token_states = hidden[0, 1:-1]
        return self.pooler(token_states, ranges)

    def forward(self, encoded: Tensor, graph: dict, context: dict):
        return self.ranker.forward_nodes(
            encoded,
            graph["node_types"],
            graph["own"],
            graph["positions"],
            graph["edges"],
            graph["features"],
            focus_mask=context["causal_focus_mask"],
            condition_mask=context["condition_mask"],
            effect_mask=context["effect_mask"],
            focus_mode="path_only",
        )


__all__ = ["TokenPreservingNativeAdapter"]
