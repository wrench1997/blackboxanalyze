"""Minimal direct text bridge for the offline localization experiments.

The existing structure-aligned ranker lets text affect the output only through
an interaction block.  That is a valid architecture, but it can learn to
route almost all ranking signal through the structural residual.  This module
adds one scalar, direct residual path from the already encoded text context to
the same historical output slots.

It deliberately does not add a rule head, a payload head, a post-inference
projector, or any target/evaluator metadata.  The class exists as a separate
candidate so the PG-441 checkpoint and source hashes remain immutable.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from app.structure_aligned_span_ranker import StructureAlignedSpanRanker


class CausalTextBridgeRanker(StructureAlignedSpanRanker):
    """Structure-aligned ranker with a trainable direct text residual."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        # Zero initialization keeps the untrained bridge exactly equal to the
        # parent fusion for a fair paired comparison.  The scalar still has a
        # non-zero gradient because the existing root/call heads consume the
        # fused representation.
        self.text_bridge_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))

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
        return self.output_norm(
            structure_hidden
            + gate * interaction
            + self.text_bridge_scale * text_hidden
        )


__all__ = ["CausalTextBridgeRanker"]
