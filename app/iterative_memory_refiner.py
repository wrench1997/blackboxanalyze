"""Bounded iterative refinement over the existing causal memory matrix.

This is a deliberately small, deterministic experiment for PG-527.  The
parser event stream is still written to the lossless sidecar and the model
still exposes only the generic candidate/root/call scores inherited from the
parent ranker.  A candidate reads its causal ``K x D`` memory bank, performs a
fixed number of query-conditioned refinement steps, and feeds the final read
to the existing decision projection.

The module is "diffusion-like" only in the narrow experimental sense of an
iterative denoising/refinement trajectory.  It is not a generative model and
does not emit payloads, source text, CVE identifiers or rule-specific heads.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from app.robust_candidate_readout import RobustCandidateReadout


class IterativeMemoryRefiner(RobustCandidateReadout):
    """Refine a fixed-size candidate-time memory read before scoring."""

    MAX_REFINEMENT_STEPS = 6

    def __init__(self, *, refinement_steps: int, **kwargs: object) -> None:
        steps = int(refinement_steps)
        if steps < 0 or steps > self.MAX_REFINEMENT_STEPS:
            raise ValueError("PG-527 refinement steps must be in [0, 6]")
        super().__init__(**kwargs)
        self.refinement_steps = steps

        # The state remains a fixed K x D bank.  These adapters only transform
        # that bank and the candidate query; they do not add a prediction head.
        self.refinement_step_embedding = nn.Embedding(
            self.MAX_REFINEMENT_STEPS, self.d_model
        )
        self.refinement_delta = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.refinement_gate = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        self.refinement_query = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.refinement_bank_norm = nn.LayerNorm(self.d_model)
        self.refinement_query_norm = nn.LayerNorm(self.d_model)

    def _refine(
        self,
        query: Tensor,
        bank: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return final read, attention weights, read trajectory and bank."""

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
            delta = self.refinement_delta(condition)
            gate = torch.sigmoid(self.refinement_gate(condition).squeeze(-1))
            bank = self.refinement_bank_norm(bank + gate.unsqueeze(-1) * delta)

            query_delta = self.refinement_query(
                torch.cat((query, reads[-1], step_vector), dim=-1)
            )
            query = self.refinement_query_norm(query + query_delta)
            read, weights = self._read_memory(query, bank)
            reads.append(read)

        return reads[-1], weights, torch.stack(reads, dim=2), bank

    def forward_stream(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
        candidate_indices: Tensor,
        paths: Tensor,
        path_mask: Tensor,
        *,
        return_diagnostics: bool = False,
        disable_memory: bool = False,
        memory_step_permutation: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Score candidates after bounded query-conditioned memory refinement."""

        self._validate(
            events,
            event_mask,
            note_mask,
            candidate_indices,
            paths,
            path_mask,
            memory_step_permutation,
        )
        if self.mode != "causal_prefix_memory":
            raise ValueError("PG-527 requires causal_prefix_memory mode")

        notes, event_hidden = self.encode_notes(events, event_mask, note_mask)
        batch, note_count, events_per_note, _ = event_hidden.shape
        path_repr = self._path_features(event_hidden, paths, path_mask)
        flat_hidden = event_hidden.reshape(batch, note_count * events_per_note, self.d_model)
        flat_events = events.reshape(
            batch, note_count * events_per_note, self.event_dim
        ).float()
        safe_indices = candidate_indices.clamp_min(0).long()
        candidate_mask = candidate_indices.ge(0)
        candidate_vectors = flat_hidden.gather(
            1, safe_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        )
        raw_candidates = flat_events.gather(
            1, safe_indices.unsqueeze(-1).expand(-1, -1, self.event_dim)
        )
        candidate_vectors = self.candidate_norm(
            candidate_vectors + self.candidate_projection(raw_candidates)
        )
        anchor_indices = (safe_indices // self.events_per_note).clamp(0, note_count - 1)
        anchor = notes.gather(
            1, anchor_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        )

        memory_matrix, memory_trace, write_history = self._causal_memory(
            notes, note_mask
        )
        trace_for_read = memory_trace
        if memory_step_permutation is not None:
            trace_for_read = trace_for_read.index_select(
                1, memory_step_permutation.long()
            )
        bank = trace_for_read.gather(
            1,
            anchor_indices[:, :, None, None].expand(
                -1, -1, self.memory_slots, self.d_model
            ),
        )

        if disable_memory:
            read = torch.zeros_like(path_repr)
            read_weights = candidate_vectors.new_empty(
                (batch, candidate_vectors.shape[1], 0)
            )
            refinement_trace = read.unsqueeze(2)
            initial_read = read
            refined_bank = bank
        else:
            initial_read, _ = self._read_memory(path_repr + anchor, bank)
            read, read_weights, refinement_trace, refined_bank = self._refine(
                path_repr + anchor, bank
            )
            # _refine recomputes the initial read by design.  Keep the explicit
            # value above as the diagnostic anchor and assert shape agreement.
            if initial_read.shape != read.shape:
                raise ValueError("PG-527 refinement read shape drift")

        decision = self.decision_projection(
            torch.cat((path_repr, candidate_vectors, anchor, read), dim=-1)
        )
        candidate_logits = self.candidate_score(decision).squeeze(-1).masked_fill(
            ~candidate_mask, -torch.inf
        )
        call_logits = self.call_score(decision).squeeze(-1).masked_fill(
            ~candidate_mask, -torch.inf
        )
        output: dict[str, Tensor] = {
            "root_cause_logit": self._aggregate(candidate_logits),
            "call_site_logit": call_logits.amax(1),
            "candidate_logits": candidate_logits,
        }
        if return_diagnostics:
            output.update(
                {
                    "note_matrix": notes,
                    "memory_matrix": memory_matrix,
                    "memory_trace": memory_trace,
                    "memory_write_history": write_history,
                    "memory_read": read,
                    "memory_read_initial": initial_read,
                    "memory_read_weights": read_weights,
                    "memory_refinement_trace": refinement_trace,
                    "memory_refined_bank": refined_bank,
                    "memory_refinement_steps": torch.tensor(
                        self.refinement_steps, device=events.device, dtype=torch.long
                    ),
                    "path_representation": path_repr,
                    "candidate_vectors": candidate_vectors,
                    "candidate_anchor_note_indices": anchor_indices,
                }
            )
        return output


__all__ = ["IterativeMemoryRefiner"]
