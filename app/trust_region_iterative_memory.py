"""Trust-region variants of the PG-527 iterative memory refiner.

The PG-527 result showed that the refinement path is connected, but an
unbounded update can move the final read far enough to change a decision in a
wrong way.  This module keeps the same fixed K x D bank and the same generic
prediction slots.  It only limits the norm of each bank/query update and
interpolates the final read toward the initial candidate-time read.

This is a local offline representation experiment.  It does not emit source,
payloads, CVE identifiers or rule-specific outputs.
"""
from __future__ import annotations

import torch
from torch import Tensor

from app.iterative_memory_refiner import IterativeMemoryRefiner


def _limit_update(update: Tensor, reference: Tensor, ratio: float) -> Tensor:
    """Limit an update to ``ratio`` times the detached reference norm."""

    if ratio <= 0.0:
        raise ValueError("trust-region update ratio must be positive")
    limit = reference.detach().norm(dim=-1, keepdim=True).clamp_min(1.0) * float(ratio)
    norm = update.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    scale = (limit / norm).clamp(max=1.0)
    return update * scale


class TrustRegionIterativeMemoryRefiner(IterativeMemoryRefiner):
    """Bounded iterative refinement with a baseline-preserving final read."""

    def __init__(
        self,
        *,
        bank_delta_ratio: float,
        query_delta_ratio: float,
        read_damping: float,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.bank_delta_ratio = float(bank_delta_ratio)
        self.query_delta_ratio = float(query_delta_ratio)
        self.read_damping = float(read_damping)
        if not 0.0 < self.bank_delta_ratio <= 1.0:
            raise ValueError("bank_delta_ratio must be in (0, 1]")
        if not 0.0 < self.query_delta_ratio <= 1.0:
            raise ValueError("query_delta_ratio must be in (0, 1]")
        if not 0.0 <= self.read_damping <= 1.0:
            raise ValueError("read_damping must be in [0, 1]")

    def _damped_read(self, initial: Tensor, candidate: Tensor) -> Tensor:
        return initial + float(self.read_damping) * (candidate - initial)

    def _refine(
        self,
        query: Tensor,
        bank: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Refine while bounding every learned state transition."""

        initial_read, initial_weights = self._read_memory(query, bank)
        reads: list[Tensor] = [initial_read]
        weights = initial_weights
        for step in range(self.refinement_steps):
            step_ids = torch.full(
                query.shape[:2], step, device=query.device, dtype=torch.long
            )
            step_vector = self.refinement_step_embedding(step_ids)
            query_slots = query.unsqueeze(2).expand_as(bank)
            read_slots = reads[-1].unsqueeze(2).expand_as(bank)
            step_slots = step_vector.unsqueeze(2).expand_as(bank)
            condition = torch.cat((bank, query_slots, read_slots, step_slots), dim=-1)

            raw_delta = self.refinement_delta(condition)
            delta = _limit_update(raw_delta, bank, self.bank_delta_ratio)
            gate = torch.sigmoid(self.refinement_gate(condition).squeeze(-1))
            bank = self.refinement_bank_norm(bank + gate.unsqueeze(-1) * delta)

            raw_query_delta = self.refinement_query(
                torch.cat((query, reads[-1], step_vector), dim=-1)
            )
            query_delta = _limit_update(raw_query_delta, query, self.query_delta_ratio)
            query = self.refinement_query_norm(query + query_delta)

            raw_read, weights = self._read_memory(query, bank)
            read = self._damped_read(initial_read, raw_read)
            reads.append(read)

        return reads[-1], weights, torch.stack(reads, dim=2), bank


__all__ = ["TrustRegionIterativeMemoryRefiner"]
