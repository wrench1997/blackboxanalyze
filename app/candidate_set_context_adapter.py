"""Permutation-invariant candidate-set context adapter for PG-472.

The existing ranker scores each source candidate independently.  PG-471
showed that this leaves a hard case unresolved even when the correct row is in
the candidate pool.  This adapter lets a candidate compare its hidden state
with the other candidates in the same source unit, without adding an output
head, a rule, a label-derived feature, or a post-inference repair.

The attention block has no positional embedding and therefore cannot use the
candidate list order as a shortcut.  It is a representation adapter only;
the existing root/call heads remain the sole outputs.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class CandidateSetContextAdapter(nn.Module):
    """Encode each candidate relative to the unordered candidate set."""

    def __init__(self, d_model: int = 128, *, num_heads: int = 4) -> None:
        super().__init__()
        if int(d_model) <= 0 or int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.attention = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.update = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
        )
        # Start as an exact identity so the parent checkpoint is a valid A0
        # reference.  Only the adapter is trainable in PG-472 A1.
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, hidden: Tensor) -> Tensor:
        if hidden.ndim != 2 or int(hidden.shape[1]) != self.d_model:
            raise ValueError("hidden must have shape (candidate_count, d_model)")
        if hidden.shape[0] == 0:
            return hidden
        sequence = hidden.unsqueeze(0)
        context, _weights = self.attention(
            sequence,
            sequence,
            sequence,
            need_weights=False,
        )
        context = context.squeeze(0)
        delta = self.update(torch.cat((hidden, context, hidden - context), dim=-1))
        result = hidden + delta
        if not bool(torch.isfinite(result).all()):
            raise RuntimeError("candidate-set adapter produced non-finite values")
        return result


__all__ = ["CandidateSetContextAdapter"]
