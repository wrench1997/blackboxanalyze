"""Fixed candidate-set readouts for PG-526.

The parent model already exposes one generic logit per parser candidate.  Its
whole-row root score used ``amax``, which lets one isolated candidate dominate
the row decision.  This module compares that frozen baseline with fixed
top-k means.  It adds no parameter, output slot, rule head, label or source
feature; the only change is the differentiable aggregation of existing
candidate logits.
"""
from __future__ import annotations

import torch
from torch import Tensor

from app.continuous_memory_candidate_ranker import ContinuousMemoryCandidateRanker


class RobustCandidateReadout(ContinuousMemoryCandidateRanker):
    """Continuous-memory ranker with a pre-registered root aggregation."""

    AGGREGATIONS = frozenset({"amax", "top2_mean", "top4_mean", "top8_mean"})

    def __init__(self, *, aggregation: str, **kwargs: object) -> None:
        if aggregation not in self.AGGREGATIONS:
            raise ValueError(f"unknown PG-526 aggregation: {aggregation}")
        super().__init__(**kwargs)
        self.aggregation = str(aggregation)

    def _aggregate(self, logits: Tensor) -> Tensor:
        if logits.ndim != 2:
            raise ValueError("PG-526 candidate logits must be rank 2")
        finite = torch.isfinite(logits)
        if not bool(finite.any(dim=1).all()):
            raise ValueError("PG-526 row has no finite candidate logit")
        if self.aggregation == "amax":
            return logits.masked_fill(~finite, -torch.inf).amax(dim=1)
        requested = int(self.aggregation.removeprefix("top").removesuffix("_mean"))
        width = min(requested, int(logits.shape[1]))
        values = logits.masked_fill(~finite, -torch.inf).topk(width, dim=1).values
        valid = torch.isfinite(values)
        safe_values = torch.where(valid, values, torch.zeros_like(values))
        return safe_values.sum(dim=1) / valid.sum(dim=1).clamp_min(1).to(safe_values.dtype)

    def forward_stream(self, *args: object, **kwargs: object) -> dict[str, Tensor]:
        output = super().forward_stream(*args, **kwargs)
        output["root_cause_logit"] = self._aggregate(output["candidate_logits"])
        return output


__all__ = ["RobustCandidateReadout"]
