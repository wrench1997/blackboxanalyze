"""Train-only source-derived objective for the PG-504 memory experiment.

The target is made from parser-provided condition/effect masks and the graph
message-passing state.  It contains no package name, vulnerability label,
advisory, evaluator answer, or runtime result.  The objective supervises the
existing memory read vector only; it creates no output or rule head.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def chain_target(model, row: dict[str, Tensor]) -> Tensor:
    """Build a detached source-chain target from AST/CFG/DFG-derived masks."""

    with torch.no_grad():
        hidden = model._graph_hidden(
            row["encoded"], row["node_types"], row["positions"], row["edges"]
        )
        condition = (hidden * row["condition"][:, None]).sum(0) / row["condition"].sum().clamp(min=1.0)
        effect = (hidden * row["effect"][:, None]).sum(0) / row["effect"].sum().clamp(min=1.0)
        target = F.normalize(condition + effect, dim=0)
    if not torch.isfinite(target).all():
        raise ValueError("nonfinite source causal-chain target")
    return target.detach()


def chain_contrastive_loss(model, rows: list[dict[str, Tensor]], *, temperature: float = 0.20) -> tuple[Tensor, Tensor]:
    """Make the memory read retrieve its own source-derived chain target.

    Rows in one batch are required to come from different visible source
    identities.  The diagonal is the only positive; all off-diagonal targets
    are matched negatives.  The returned second tensor is the detached target
    matrix for diagnostics and does not introduce a prediction head.
    """

    if len(rows) < 2:
        raise ValueError("causal-chain contrast needs at least two rows")
    reads = []
    targets = []
    for row in rows:
        output = model.forward_nodes(
            row["encoded"], row["node_types"], row["own"], row["positions"], row["edges"], row["features"],
            focus_mask=row["focus"], condition_mask=row["condition"], effect_mask=row["effect"],
            focus_mode="path_only", return_memory_diagnostics=True,
        )
        reads.append(F.normalize(output["memory_read"], dim=0))
        targets.append(chain_target(model, row))
    read_matrix = torch.stack(reads)
    target_matrix = torch.stack(targets)
    logits = read_matrix @ target_matrix.T / float(temperature)
    labels = torch.arange(len(rows), device=logits.device, dtype=torch.long)
    loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite causal-chain contrastive loss")
    return loss, target_matrix


def chain_retrieval(reads: Tensor, targets: Tensor) -> dict[str, float]:
    """Return a bounded top-1/top-5 retrieval diagnostic."""

    if reads.ndim != 2 or targets.ndim != 2 or reads.shape != targets.shape or len(reads) < 1:
        raise ValueError("invalid causal-chain retrieval matrix")
    scores = F.normalize(reads, dim=1) @ F.normalize(targets, dim=1).T
    order = scores.argsort(dim=1, descending=True)
    truth = torch.arange(len(reads), device=reads.device)[:, None]
    top1 = (order[:, :1] == truth).any(dim=1).float().mean()
    top5 = (order[:, : min(5, len(reads))] == truth).any(dim=1).float().mean()
    return {"top1": float(top1.detach()), "top5": float(top5.detach())}


__all__ = ["chain_contrastive_loss", "chain_retrieval", "chain_target"]
