"""Loss-only whole-row pair contract for PG-525.

The existing model already exposes a generic root score equal to the maximum
candidate score.  PG-524 supervised the target candidate, but not the fact
that the whole vulnerable row must outrank its fixed partner and that every
fixed candidate must remain below the negative boundary.  This module adds
those constraints to training only; it adds no head and no inference-time
repair rule.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def _pairs(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        pairs[str(row["pair_id"])][str(row["variant"])] = row
    if any(set(value) != {"vulnerable", "fixed"} for value in pairs.values()):
        raise ValueError("PG-525 incomplete pair")
    return dict(pairs)


def paired_root_bundle_loss(
    outputs: dict[str, Tensor],
    rows: list[dict[str, Any]],
    *,
    root_margin: float = 0.50,
    fixed_boundary: float = 0.10,
    suppress_fixed_pool: bool = True,
) -> tuple[Tensor, dict[str, float]]:
    """Return root-pair and fixed-pool losses over existing logits."""

    root = outputs.get("root_cause_logit")
    candidates = outputs.get("candidate_logits")
    if root is None or candidates is None or root.ndim != 1 or candidates.ndim != 2 or root.shape[0] != len(rows):
        raise ValueError("PG-525 root-bundle outputs are incomplete")
    if not bool(torch.isfinite(root).all()):
        raise ValueError("PG-525 root logits are nonfinite")
    by_episode = {str(row["episode_id"]): index for index, row in enumerate(rows)}
    root_terms: list[Tensor] = []
    fixed_terms: list[Tensor] = []
    for pair in _pairs(rows).values():
        vulnerable, fixed = pair["vulnerable"], pair["fixed"]
        vi = by_episode[str(vulnerable["episode_id"])]
        fi = by_episode[str(fixed["episode_id"])]
        root_terms.append(F.softplus(torch.tensor(root_margin, device=root.device) - root[vi] + root[fi]))
        if suppress_fixed_pool:
            fixed_logits = candidates[fi][torch.isfinite(candidates[fi])]
            if fixed_logits.numel():
                fixed_terms.append(F.softplus(fixed_logits + float(fixed_boundary)).mean())
    root_loss = torch.stack(root_terms).mean() if root_terms else root.new_zeros(())
    fixed_loss = torch.stack(fixed_terms).mean() if fixed_terms else root.new_zeros(())
    total = root_loss + (0.50 * fixed_loss if suppress_fixed_pool else 0.0)
    return total, {
        "root_pair_margin": float(root_loss.detach()),
        "fixed_candidate_pool": float(fixed_loss.detach()),
        "pair_bundle_total": float(total.detach()),
    }


__all__ = ["paired_root_bundle_loss"]
