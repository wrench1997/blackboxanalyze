"""Loss-only objectives for the PG-527 iterative memory trajectory."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def iterative_refinement_alignment_loss(
    outputs: dict[str, Tensor], pointers: Tensor, *, margin: float = 0.02
) -> tuple[Tensor, dict[str, float]]:
    """Align the final memory read and reward useful refinement progress.

    The parser-owned path representation is a detached training target.  It is
    never included in the model context or emitted by the model.  The loss is
    intentionally small and has no new prediction head.
    """

    trace = outputs.get("memory_refinement_trace")
    path = outputs.get("path_representation")
    if trace is None or path is None or trace.ndim != 4 or path.ndim != 3:
        raise ValueError("PG-527 refinement outputs are incomplete")
    if pointers.ndim != 1 or trace.shape[:2] != path.shape[:2] or pointers.shape[0] != trace.shape[0]:
        raise ValueError("PG-527 refinement output/pointer shape mismatch")
    if trace.shape[-1] != path.shape[-1] or not bool(torch.isfinite(trace).all() and torch.isfinite(path).all()):
        raise ValueError("PG-527 refinement output is nonfinite or has wrong width")
    indices = pointers.long().clamp_min(0)
    if int(indices.max()) >= trace.shape[1]:
        raise ValueError("PG-527 refinement target pointer is out of range")
    target = path[torch.arange(path.shape[0], device=path.device), indices].detach()
    target = F.normalize(target, dim=-1, eps=1e-6)
    selected = trace[torch.arange(trace.shape[0], device=trace.device), indices]
    cosine = F.cosine_similarity(F.normalize(selected, dim=-1, eps=1e-6), target[:, None, :], dim=-1)
    final_alignment = (1.0 - cosine[:, -1]).mean()
    if cosine.shape[1] > 1:
        progress = F.relu(cosine[:, 0].detach() + float(margin) - cosine[:, -1]).mean()
        monotonic = F.relu(cosine[:, :-1].detach() - cosine[:, 1:] + float(margin)).mean()
    else:
        progress = final_alignment.new_zeros(())
        monotonic = final_alignment.new_zeros(())
    total = final_alignment + 0.15 * progress + 0.05 * monotonic
    return total, {
        "refinement_alignment": float(final_alignment.detach()),
        "refinement_progress_penalty": float(progress.detach()),
        "refinement_monotonic_penalty": float(monotonic.detach()),
        "refinement_total": float(total.detach()),
        "refinement_initial_cosine": float(cosine[:, 0].mean().detach()),
        "refinement_final_cosine": float(cosine[:, -1].mean().detach()),
    }


__all__ = ["iterative_refinement_alignment_loss"]
