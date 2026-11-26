"""PG-573 high-granularity graph-note memory ranker.

The model receives only anonymous numeric parser facts.  A complete candidate
stream is reduced by the evaluator into a small ordered note matrix; the
ranker writes those notes into a fixed memory bank and reads the bank with a
candidate-conditioned query.  The output is a generic candidate score only.

This is deliberately a diagnostic model, not a CVE, vulnerability, payload or
rule head.  The source/fixed label used by the experiment is kept in the
training/evaluation harness and is never a model input.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class HighGranularityGraphMemoryRanker(nn.Module):
    """Score graph candidates after fixed-size ordered-note compression."""

    def __init__(
        self,
        *,
        feature_dim: int = 30,
        note_dim: int | None = None,
        d_model: int = 96,
        memory_slots: int = 16,
        read_steps: int = 1,
    ) -> None:
        super().__init__()
        if int(feature_dim) <= 0 or int(d_model) <= 0:
            raise ValueError("PG-573 dimensions must be positive")
        if int(memory_slots) < 2 or int(memory_slots) > 32:
            raise ValueError("PG-573 memory_slots must be in [2, 32]")
        if int(d_model) % 4:
            raise ValueError("PG-573 d_model must be divisible by four")
        if int(read_steps) < 1 or int(read_steps) > 4:
            raise ValueError("PG-573 read_steps must be in [1, 4]")
        self.feature_dim = int(feature_dim)
        self.note_dim = int(note_dim or (self.feature_dim * 3))
        self.d_model = int(d_model)
        self.memory_slots = int(memory_slots)
        self.read_steps = int(read_steps)

        self.candidate_projection = nn.Sequential(
            nn.Linear(self.feature_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.position_projection = nn.Linear(1, self.d_model, bias=False)
        self.note_projection = nn.Sequential(
            nn.Linear(self.note_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.note_position_projection = nn.Linear(1, self.d_model, bias=False)

        self.memory_init = nn.Parameter(torch.empty(self.memory_slots, self.d_model))
        self.slot_embedding = nn.Parameter(torch.empty(self.memory_slots, self.d_model))
        self.write_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.slot_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.memory_cell = nn.GRUCell(self.d_model, self.d_model)
        self.write_gate = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        self.memory_norm = nn.LayerNorm(self.d_model)

        self.read_query = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.read_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.read_value = nn.Linear(self.d_model, self.d_model, bias=False)
        self.read_gate = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        self.read_norm = nn.LayerNorm(self.d_model)
        self.decision = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.score = nn.Sequential(
            nn.Linear(self.d_model, max(32, self.d_model // 2)),
            nn.GELU(),
            nn.Linear(max(32, self.d_model // 2), 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.memory_init, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_embedding, mean=0.0, std=0.02)

    def _validate_candidate(self, features: Tensor, positions: Tensor | None) -> Tensor:
        if features.ndim != 2 or int(features.shape[1]) != self.feature_dim:
            raise ValueError("PG-573 candidate features must have shape [candidate, feature_dim]")
        if int(features.shape[0]) <= 0 or not bool(torch.isfinite(features).all()):
            raise ValueError("PG-573 candidate features must be finite and non-empty")
        if positions is None:
            positions = torch.linspace(
                0.0,
                1.0,
                int(features.shape[0]),
                device=features.device,
                dtype=features.dtype,
            )
        if positions.ndim != 1 or int(positions.shape[0]) != int(features.shape[0]):
            raise ValueError("PG-573 candidate positions must match candidates")
        if not bool(torch.isfinite(positions).all()):
            raise ValueError("PG-573 candidate positions must be finite")
        return positions.float().clamp(0.0, 1.0)

    def _validate_notes(self, notes: Tensor) -> None:
        if notes.ndim != 2 or notes.shape != (self.memory_slots, self.note_dim):
            raise ValueError("PG-573 note matrix shape mismatch")
        if not bool(torch.isfinite(notes).all()):
            raise ValueError("PG-573 note matrix must be finite")

    def write_memory(self, notes: Tensor, *, note_positions: Tensor | None = None) -> Tensor:
        """Write the persisted anonymous notes into a fixed matrix."""

        self._validate_notes(notes)
        if note_positions is None:
            note_positions = torch.linspace(
                0.0,
                1.0,
                self.memory_slots,
                device=notes.device,
                dtype=notes.dtype,
            )
        if note_positions.ndim != 1 or int(note_positions.shape[0]) != self.memory_slots:
            raise ValueError("PG-573 note positions must cover all slots")
        if not bool(torch.isfinite(note_positions).all()):
            raise ValueError("PG-573 note positions must be finite")
        encoded = self.note_projection(notes.float())
        encoded = encoded + self.note_position_projection(note_positions.float().unsqueeze(-1))
        slots = self.memory_init + self.slot_embedding
        for index in range(self.memory_slots):
            note = encoded[index]
            query = self.write_query(note)
            weights = torch.softmax(
                (self.slot_key(slots) * query.unsqueeze(0)).sum(dim=-1)
                / math.sqrt(self.d_model),
                dim=0,
            )
            repeated = note.unsqueeze(0).expand(self.memory_slots, -1)
            updated = self.memory_cell(repeated, slots)
            gate = torch.sigmoid(
                self.write_gate(torch.cat((slots, updated), dim=-1)
                ).squeeze(-1)
            )
            slots = self.memory_norm(slots + weights.unsqueeze(-1) * gate.unsqueeze(-1) * (updated - slots))
        return slots

    def _candidate_hidden(self, features: Tensor, positions: Tensor | None) -> Tensor:
        pos = self._validate_candidate(features, positions)
        hidden = self.candidate_projection(features.float())
        return hidden + self.position_projection(pos.unsqueeze(-1))

    def read_memory(
        self,
        candidate_hidden: Tensor,
        memory: Tensor,
        *,
        read_steps: int | None = None,
        memory_permutation: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if candidate_hidden.ndim != 2 or candidate_hidden.shape[1] != self.d_model:
            raise ValueError("PG-573 candidate hidden shape mismatch")
        if memory.shape != (self.memory_slots, self.d_model):
            raise ValueError("PG-573 memory shape mismatch")
        if not bool(torch.isfinite(candidate_hidden).all()) or not bool(torch.isfinite(memory).all()):
            raise ValueError("PG-573 read inputs must be finite")
        bank = memory
        if memory_permutation is not None:
            if memory_permutation.ndim != 1 or int(memory_permutation.numel()) != self.memory_slots:
                raise ValueError("PG-573 memory permutation shape mismatch")
            expected = torch.arange(self.memory_slots, device=memory.device, dtype=torch.long)
            if not bool(torch.sort(memory_permutation.long()).values.eq(expected).all()):
                raise ValueError("PG-573 memory permutation must be bijective")
            bank = bank.index_select(0, memory_permutation.long())
        steps = int(read_steps or self.read_steps)
        if steps < 1 or steps > 4:
            raise ValueError("PG-573 read_steps out of range")
        read = torch.zeros_like(candidate_hidden)
        final_weights = candidate_hidden.new_zeros((int(candidate_hidden.shape[0]), self.memory_slots))
        for _ in range(steps):
            query = self.read_query(torch.cat((candidate_hidden, read), dim=-1))
            weights = torch.softmax(
                (self.read_key(bank).unsqueeze(0) * query.unsqueeze(1)).sum(dim=-1)
                / math.sqrt(self.d_model),
                dim=-1,
            )
            update = weights @ self.read_value(bank)
            gate = torch.sigmoid(self.read_gate(torch.cat((candidate_hidden, update), dim=-1)))
            read = self.read_norm(read + gate * update)
            final_weights = weights
        return read, final_weights, bank

    def score_candidates(
        self,
        features: Tensor,
        notes: Tensor,
        *,
        positions: Tensor | None = None,
        disable_memory: bool = False,
        read_steps: int | None = None,
        memory_permutation: Tensor | None = None,
        memory_override: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> dict[str, Tensor]:
        hidden = self._candidate_hidden(features, positions)
        if disable_memory:
            read = torch.zeros_like(hidden)
            weights = hidden.new_empty((int(hidden.shape[0]), 0))
            memory = hidden.new_empty((0, self.d_model))
        else:
            memory = memory_override if memory_override is not None else self.write_memory(notes)
            read, weights, memory = self.read_memory(
                hidden,
                memory,
                read_steps=read_steps,
                memory_permutation=memory_permutation,
            )
        decision = self.decision(torch.cat((hidden, read), dim=-1))
        logits = self.score(decision).squeeze(-1)
        result = {"candidate_logits": logits, "root_cause_logit": logits.max()}
        if return_diagnostics:
            result.update({
                "candidate_hidden": hidden,
                "memory_matrix": memory,
                "memory_read_weights": weights,
                "memory_read": read,
            })
        return result


__all__ = ["HighGranularityGraphMemoryRanker"]
