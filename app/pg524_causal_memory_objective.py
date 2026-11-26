"""Loss-only causal-chain alignment for PG-524.

This module deliberately adds no prediction head.  It aligns the existing
candidate-time memory read with the existing parser-derived path representation
at the evaluator-side target candidate.  The aligned matrix remains opaque;
human-readable source spans stay in the audit sidecar.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def causal_chain_alignment_loss(
    outputs: dict[str, Tensor],
    pointers: Tensor,
    *,
    temperature: float = 0.20,
) -> tuple[Tensor, dict[str, float]]:
    """Return an auxiliary loss over the already-existing memory read.

    ``pointers`` is evaluator-side supervision used during training, never a
    model input.  All rows are aligned to the parser-owned candidate path,
    while positive rows additionally receive a small contrastive separation
    from their non-target candidate memories.  The contrastive term is only a
    loss; no new output head or inference rule is introduced.
    """

    memory = outputs.get("memory_read")
    path = outputs.get("path_representation")
    if memory is None or path is None or memory.ndim != 3 or path.ndim != 3:
        raise ValueError("PG-524 causal chain outputs are incomplete")
    if memory.shape != path.shape or pointers.ndim != 1 or pointers.shape[0] != memory.shape[0]:
        raise ValueError("PG-524 causal chain output/pointer shape mismatch")
    if not bool(torch.isfinite(memory).all()) or not bool(torch.isfinite(path).all()):
        raise ValueError("PG-524 causal chain output is nonfinite")
    indices = pointers.long().clamp_min(0)
    if int(indices.max()) >= memory.shape[1]:
        raise ValueError("PG-524 causal target pointer is out of range")

    target_memory = memory[torch.arange(memory.shape[0], device=memory.device), indices]
    target_path = path[torch.arange(path.shape[0], device=path.device), indices].detach()
    target_memory = F.normalize(target_memory, dim=-1, eps=1e-6)
    target_path = F.normalize(target_path, dim=-1, eps=1e-6)
    alignment = (1.0 - (target_memory * target_path).sum(dim=-1)).mean()

    # Keep the pointer target bound to its own candidate.  A target-vs-hardest
    # candidate contrast is useful when several candidate paths are structurally
    # similar, but it is bounded and does not alter inference semantics.
    candidate_memory = F.normalize(memory, dim=-1, eps=1e-6)
    candidate_path = F.normalize(path.detach(), dim=-1, eps=1e-6)
    similarity = (candidate_memory * candidate_path).sum(dim=-1)
    target_similarity = similarity.gather(1, indices[:, None]).squeeze(1)
    if similarity.shape[1] > 1:
        mask = torch.ones_like(similarity, dtype=torch.bool)
        mask.scatter_(1, indices[:, None], False)
        hardest = similarity.masked_fill(~mask, -torch.inf).amax(dim=1)
        contrast = F.softplus((hardest - target_similarity) / float(temperature)).mean()
    else:
        contrast = alignment.new_zeros(())
    total = alignment + 0.15 * contrast
    return total, {
        "chain_alignment": float(alignment.detach()),
        "chain_contrast": float(contrast.detach()),
        "chain_total": float(total.detach()),
    }


__all__ = ["causal_chain_alignment_loss"]
