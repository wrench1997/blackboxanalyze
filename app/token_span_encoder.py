"""Token-preserving pooling for source-aligned AST spans.

The existing native adapter averages every AST span before the graph ranker
sees it.  That is a linear, lossy operation: a decisive operator or literal
can disappear among otherwise identical tokens.  This module keeps the same
768-dimensional interface and only changes how an already-encoded span is
reduced.  It does not add an output head, read a label, or infer a security
property.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from app.aligned_binding_ranker import sinusoidal


POOL_MODES = frozenset({"mean", "endpoint", "token_attention", "token_attention_relative"})


def _validate_ranges(tokens: Tensor, ranges) -> None:
    if tokens.ndim != 2 or not ranges:
        raise ValueError("expected two-dimensional token states and nonempty spans")
    if any(not 0 <= int(start) < int(end) <= len(tokens) for start, end in ranges):
        raise ValueError("token span outside encoded source capacity")


class TokenSpanPooler(nn.Module):
    """Reduce token states without changing the graph ranker's input width.

    ``mean`` is the frozen historical control.  ``endpoint`` is deterministic
    and parameter-free.  The two attention modes are small encoder-side
    adapters; their outputs remain 768-dimensional and are consumed by the
    existing code projection and existing root/call heads.
    """

    def __init__(self, hidden_size: int = 768, *, mode: str = "mean") -> None:
        super().__init__()
        if mode not in POOL_MODES:
            raise ValueError(f"unknown token span pooling mode: {mode}")
        self.hidden_size = int(hidden_size)
        self.mode = str(mode)
        self.token_score = (
            nn.Linear(self.hidden_size, 1)
            if self.mode in {"token_attention", "token_attention_relative"}
            else None
        )

    def forward(self, tokens: Tensor, ranges) -> Tensor:
        _validate_ranges(tokens, ranges)
        values = []
        for start, end in ranges:
            segment = tokens[int(start):int(end)]
            if self.mode == "mean":
                pooled = segment.mean(dim=0)
            elif self.mode == "endpoint":
                pooled = (segment[0] + segment[-1]) * 0.5
            else:
                scored = segment
                if self.mode == "token_attention_relative":
                    relative = torch.arange(
                        len(segment), device=segment.device, dtype=segment.dtype
                    )
                    scored = scored + sinusoidal(relative, self.hidden_size)
                weights = self.token_score(scored).squeeze(-1).softmax(dim=0)
                pooled = (segment * weights[:, None]).sum(dim=0)
            values.append(pooled)
        return torch.stack(values)


__all__ = ["POOL_MODES", "TokenSpanPooler"]
