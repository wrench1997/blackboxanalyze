"""Losses for the existing binding-to-output representation route.

The module deliberately contains no prediction head. It measures and trains
only tensors already emitted by the PG497 ranker, with source-equivalent forms
supplied by the evaluator-side experiment.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


STAGES = ("binding_norm", "output_norm")


def _check_pair(left: torch.Tensor, right: torch.Tensor) -> None:
    if left.ndim != 2 or left.shape[0] != 2 or left.shape != right.shape:
        raise ValueError("route objective expects equal two-role representations")
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("route objective received nonfinite representation")


def cosine_gap(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    _check_pair(left, right)
    return (1.0 - F.cosine_similarity(left, right, dim=-1)).mean()


def route_objective(original: dict[str, torch.Tensor], renamed: dict[str, torch.Tensor],
                    *, stages: tuple[str, ...], direct: dict[str, torch.Tensor] | None = None,
                    double_not: dict[str, torch.Tensor] | None = None,
                    include_equivalent_forms: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if not stages or any(stage not in STAGES for stage in stages):
        raise ValueError("route objective requires registered representation stages")
    total = next(iter(original.values())).new_zeros(())
    terms: dict[str, torch.Tensor] = {}
    for stage in stages:
        if stage not in original or stage not in renamed:
            raise ValueError("missing existing representation stage")
        separation = F.relu(
            F.cosine_similarity(original[stage][0:1], original[stage][1:2], dim=-1) - .5
        ).mean()
        consistency = cosine_gap(original[stage], renamed[stage])
        terms[f"{stage}_behavior"] = separation
        terms[f"{stage}_name"] = consistency
        total = total + separation + consistency
        if include_equivalent_forms:
            if direct is None or double_not is None:
                raise ValueError("equivalent-form route requires direct and double-not views")
            direct_gap = cosine_gap(original[stage], direct[stage])
            double_gap = cosine_gap(original[stage], double_not[stage])
            terms[f"{stage}_direct_form"] = direct_gap
            terms[f"{stage}_double_form"] = double_gap
            total = total + direct_gap + double_gap
    return total, terms


__all__ = ["STAGES", "cosine_gap", "route_objective"]
