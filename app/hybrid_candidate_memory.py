"""PG-566 fixed-slot memory readout for anonymous CPG candidate features.

This module is intentionally small.  It does not parse source, execute a
package, or produce a vulnerability/CVE verdict.  A caller supplies only a
bounded numeric candidate matrix and a slot assignment produced by the
parser-owned candidate layer.  The writer compresses an arbitrary candidate
sequence into a fixed number of opaque slots; a candidate query then reads the
slots before emitting one generic ranking logit.

The implementation is useful as a controlled diagnostic because the memory
path can be disabled or permuted without changing the candidate universe.
Those interventions are evidence about representation use, not proof of a
security property.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class FixedSlotCandidateMemoryRanker(nn.Module):
    """Rank candidates from anonymous features with optional fixed memory."""

    def __init__(
        self,
        *,
        feature_dim: int,
        d_model: int = 64,
        memory_slots: int = 16,
        use_memory: bool = True,
    ) -> None:
        super().__init__()
        if int(feature_dim) <= 0 or int(d_model) <= 0:
            raise ValueError("PG-566 dimensions must be positive")
        if int(memory_slots) < 2 or int(memory_slots) > 64:
            raise ValueError("PG-566 memory_slots must be in [2, 64]")
        self.feature_dim = int(feature_dim)
        self.d_model = int(d_model)
        self.memory_slots = int(memory_slots)
        self.use_memory = bool(use_memory)

        self.candidate_projection = nn.Sequential(
            nn.Linear(self.feature_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.position_projection = nn.Linear(1, self.d_model, bias=False)
        self.slot_embedding = nn.Parameter(torch.empty(self.memory_slots, self.d_model))
        self.memory_init = nn.Parameter(torch.empty(self.memory_slots, self.d_model))
        self.memory_cell = nn.GRUCell(self.d_model, self.d_model)
        self.write_gate = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        self.memory_norm = nn.LayerNorm(self.d_model)
        self.candidate_norm = nn.LayerNorm(self.d_model)
        self.read_projection = nn.Linear(self.d_model, self.d_model, bias=False)
        self.decision = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.score = nn.Sequential(
            nn.Linear(self.d_model, max(16, self.d_model // 2)),
            nn.GELU(),
            nn.Linear(max(16, self.d_model // 2), 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.slot_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.memory_init, mean=0.0, std=0.02)

    def _validate(
        self,
        features: Tensor,
        slot_ids: Tensor,
        query_indices: Tensor,
    ) -> None:
        if features.ndim != 2 or int(features.shape[1]) != self.feature_dim:
            raise ValueError("PG-566 features must have shape [candidate, feature_dim]")
        if slot_ids.ndim != 1 or int(slot_ids.shape[0]) != int(features.shape[0]):
            raise ValueError("PG-566 slot_ids shape mismatch")
        if query_indices.ndim != 1 or query_indices.numel() <= 0:
            raise ValueError("PG-566 requires at least one query index")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("PG-566 features must be finite")
        if int(slot_ids.min()) < 0 or int(slot_ids.max()) >= self.memory_slots:
            raise ValueError("PG-566 slot index out of range")
        if int(query_indices.min()) < 0 or int(query_indices.max()) >= int(features.shape[0]):
            raise ValueError("PG-566 query index out of range")

    def _compress(self, candidates: Tensor, slot_ids: Tensor) -> Tensor:
        """Write all candidates to a fixed-size opaque memory matrix."""

        slots = [
            self.memory_init[index] + self.slot_embedding[index]
            for index in range(self.memory_slots)
        ]
        for slot in range(self.memory_slots):
            mask = slot_ids.eq(slot)
            if not bool(mask.any()):
                continue
            pooled = candidates[mask].mean(dim=0)
            updated = self.memory_cell(pooled.unsqueeze(0), slots[slot].unsqueeze(0)).squeeze(0)
            gate = torch.sigmoid(
                self.write_gate(torch.cat((slots[slot], updated), dim=0).unsqueeze(0)).squeeze()
            )
            slots[slot] = self.memory_norm(slots[slot] + gate * (updated - slots[slot]))
        return torch.stack(slots, dim=0)

    def _compress_slot_features(self, slot_features: Tensor) -> Tensor:
        """Write a pre-aggregated fixed slot matrix to memory.

        The caller must have computed each slot from the complete candidate
        stream.  This path is used by PG-566 after a one-time lossless
        ``candidate -> slot`` reduction, so training does not rescan a
        1M-candidate corpus on every epoch.
        """

        if slot_features.ndim != 2 or int(slot_features.shape[0]) != self.memory_slots:
            raise ValueError("PG-566 slot feature shape mismatch")
        if int(slot_features.shape[1]) != self.feature_dim:
            raise ValueError("PG-566 slot feature width mismatch")
        if not bool(torch.isfinite(slot_features).all()):
            raise ValueError("PG-566 slot features must be finite")
        slots = [
            self.memory_init[index] + self.slot_embedding[index]
            for index in range(self.memory_slots)
        ]
        encoded = self.candidate_projection(slot_features.float())
        for slot in range(self.memory_slots):
            updated = self.memory_cell(
                encoded[slot].unsqueeze(0), slots[slot].unsqueeze(0)
            ).squeeze(0)
            gate = torch.sigmoid(
                self.write_gate(torch.cat((slots[slot], updated), dim=0).unsqueeze(0)).squeeze()
            )
            slots[slot] = self.memory_norm(slots[slot] + gate * (updated - slots[slot]))
        return torch.stack(slots, dim=0)

    def forward_compressed(
        self,
        slot_features: Tensor,
        query_features: Tensor,
        *,
        query_positions: Tensor | None = None,
        memory_permutation: Tensor | None = None,
        disable_memory: bool = False,
        return_diagnostics: bool = False,
    ) -> dict[str, Tensor]:
        """Score queries against slots made from the complete candidate stream."""

        if slot_features.ndim != 2 or query_features.ndim != 2:
            raise ValueError("PG-566 compressed inputs must be rank two")
        if int(slot_features.shape[0]) != self.memory_slots or int(slot_features.shape[1]) != self.feature_dim:
            raise ValueError("PG-566 compressed slot shape mismatch")
        if int(query_features.shape[1]) != self.feature_dim or int(query_features.shape[0]) <= 0:
            raise ValueError("PG-566 compressed query shape mismatch")
        if not bool(torch.isfinite(slot_features).all()) or not bool(torch.isfinite(query_features).all()):
            raise ValueError("PG-566 compressed features must be finite")
        if query_positions is None:
            query_positions = torch.linspace(
                0.0,
                1.0,
                int(query_features.shape[0]),
                device=query_features.device,
                dtype=query_features.dtype,
            )
        if query_positions.ndim != 1 or int(query_positions.shape[0]) != int(query_features.shape[0]):
            raise ValueError("PG-566 query position shape mismatch")

        queried = self.candidate_projection(query_features.float())
        queried = self.candidate_norm(queried + self.position_projection(query_positions.float().unsqueeze(-1)))
        if self.use_memory and not disable_memory:
            memory = self._compress_slot_features(slot_features)
            if memory_permutation is not None:
                permutation = memory_permutation.long()
                if permutation.ndim != 1 or int(permutation.numel()) != self.memory_slots:
                    raise ValueError("PG-566 memory permutation shape mismatch")
                memory = memory.index_select(0, permutation)
            query = self.read_projection(queried)
            weights = torch.softmax(query @ memory.transpose(0, 1) / math.sqrt(self.d_model), dim=-1)
            read = weights @ memory
        else:
            memory = query_features.new_empty((0, self.d_model))
            weights = query_features.new_empty((int(query_features.shape[0]), 0))
            read = torch.zeros_like(queried)
        decision = self.decision(torch.cat((queried, read), dim=-1))
        logits = self.score(decision).squeeze(-1)
        result = {"logits": logits}
        if return_diagnostics:
            result.update(
                {
                    "memory_matrix": memory,
                    "memory_read_weights": weights,
                    "read_vectors": read,
                }
            )
        return result

    def forward(
        self,
        features: Tensor,
        slot_ids: Tensor,
        query_indices: Tensor | None = None,
        *,
        memory_permutation: Tensor | None = None,
        disable_memory: bool = False,
        return_diagnostics: bool = False,
    ) -> dict[str, Tensor]:
        if query_indices is None:
            query_indices = torch.arange(features.shape[0], device=features.device, dtype=torch.long)
        query_indices = query_indices.long()
        self._validate(features, slot_ids, query_indices)

        candidate = self.candidate_projection(features.float())
        positions = torch.linspace(
            0.0,
            1.0,
            max(int(features.shape[0]), 1),
            device=features.device,
            dtype=features.dtype,
        ).unsqueeze(-1)
        candidate = self.candidate_norm(candidate + self.position_projection(positions))
        queried = candidate.index_select(0, query_indices)

        if self.use_memory and not disable_memory:
            memory = self._compress(candidate, slot_ids)
            if memory_permutation is not None:
                permutation = memory_permutation.long()
                if permutation.ndim != 1 or int(permutation.numel()) != self.memory_slots:
                    raise ValueError("PG-566 memory permutation shape mismatch")
                memory = memory.index_select(0, permutation)
            query = self.read_projection(queried)
            weights = torch.softmax(query @ memory.transpose(0, 1) / math.sqrt(self.d_model), dim=-1)
            read = weights @ memory
        else:
            memory = candidate.new_empty((0, self.d_model))
            weights = candidate.new_empty((int(query_indices.numel()), 0))
            read = torch.zeros_like(queried)

        decision = self.decision(torch.cat((queried, read), dim=-1))
        logits = self.score(decision).squeeze(-1)
        result = {"logits": logits}
        if return_diagnostics:
            result.update(
                {
                    "memory_matrix": memory,
                    "memory_read_weights": weights,
                    "candidate_vectors": candidate,
                    "read_vectors": read,
                }
            )
        return result


__all__ = ["FixedSlotCandidateMemoryRanker"]
