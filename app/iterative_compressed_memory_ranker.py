"""Iterative generic readout over a fixed continuous memory matrix.

This module is deliberately a small extension of the PG-519 continuous
memory ranker.  The memory writer, event encoder and generic candidate scores
remain the same; only the candidate-conditioned read is repeated a bounded
number of times.  The extra state is an opaque representation, not a rule,
vulnerability, CVE, payload or exploitability head.

The class is used by the real-source PG-559 experiment.  It receives only the
anonymous numeric event stream and parser-derived candidate indices.  Source
spans and labels stay in the evaluator-side package record.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from app.continuous_compressed_memory_ranker import ContinuousCompressedMemoryRanker


class IterativeCompressedMemoryRanker(ContinuousCompressedMemoryRanker):
    """Candidate-conditioned bounded iterative decompression of memory."""

    def __init__(self, *, decompression_steps: int = 3, **kwargs: object) -> None:
        if int(decompression_steps) < 2 or int(decompression_steps) > 4:
            raise ValueError("PG-559 decompression steps must be in [2, 4]")
        kwargs = dict(kwargs)
        kwargs["mode"] = "causal_memory"
        super().__init__(**kwargs)
        self.decompression_steps = int(decompression_steps)
        self.decompression_query = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.decompression_gate = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        self.decompression_norm = nn.LayerNorm(self.d_model)

    def _iterative_read(
        self,
        candidate_vectors: Tensor,
        memory_matrix: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch, candidate_count, _ = candidate_vectors.shape
        bank = memory_matrix[:, None, :, :].expand(
            -1, candidate_count, -1, -1
        )
        query_seed = self.memory_query(candidate_vectors)
        read = torch.zeros_like(candidate_vectors)
        traces: list[Tensor] = []
        final_weights = candidate_vectors.new_empty((batch, candidate_count, self.memory_slots))
        for _ in range(self.decompression_steps):
            query = self.decompression_query(
                torch.cat((candidate_vectors, read), dim=-1)
            ) + query_seed
            query_flat = query.reshape(batch * candidate_count, 1, self.d_model)
            bank_flat = bank.reshape(batch * candidate_count, self.memory_slots, self.d_model)
            update, weights = self.memory_read(
                query_flat,
                bank_flat,
                bank_flat,
                need_weights=True,
                average_attn_weights=True,
            )
            update = update.reshape(batch, candidate_count, self.d_model)
            final_weights = weights.reshape(batch, candidate_count, self.memory_slots)
            gate = torch.sigmoid(
                self.decompression_gate(
                    torch.cat((candidate_vectors, update), dim=-1)
                )
            )
            read = self.decompression_norm(read + gate * update)
            traces.append(read)
        return read, final_weights, torch.stack(traces, dim=2)

    def forward_stream(self, *args: object, **kwargs: object) -> dict[str, Tensor]:
        return_diagnostics = bool(kwargs.get("return_diagnostics", False))
        disable_memory = bool(kwargs.get("disable_memory", False))
        if disable_memory:
            return super().forward_stream(*args, **kwargs)  # type: ignore[arg-type]

        # Ask the parent for the exact parser/event validation, local encoder,
        # continuous writer and candidate vectors.  Its single read is
        # replaced below; no new semantic output head is introduced.
        parent_kwargs = dict(kwargs)
        parent_kwargs["return_diagnostics"] = True
        base = super().forward_stream(*args, **parent_kwargs)  # type: ignore[arg-type]
        memory_matrix = base.get("memory_matrix")
        candidate_vectors = base.get("candidate_vectors")
        if memory_matrix is None or candidate_vectors is None:
            raise RuntimeError("PG-559 iterative read requires causal memory diagnostics")
        read, read_weights, read_trace = self._iterative_read(
            candidate_vectors,
            memory_matrix,
        )
        # The positional arguments are known by the parent contract; the
        # candidate mask is obtained from the candidate-index tensor so that
        # padded rows cannot become finite generic scores.
        if not args:
            raise ValueError("PG-559 forward_stream requires event tensors")
        candidate_indices = args[3]
        if not isinstance(candidate_indices, Tensor):
            raise TypeError("PG-559 candidate indices must be a tensor")
        candidate_mask = candidate_indices.ge(0)
        decision = self.decision_projection(
            torch.cat((candidate_vectors, read), dim=-1)
        )
        candidate_logits = self.candidate_score(decision).squeeze(-1)
        call_logits = self.call_score(decision).squeeze(-1)
        candidate_logits = candidate_logits.masked_fill(~candidate_mask, -torch.inf)
        call_logits = call_logits.masked_fill(~candidate_mask, -torch.inf)
        result: dict[str, Tensor] = {
            "root_cause_logit": candidate_logits.amax(1),
            "call_site_logit": call_logits.amax(1),
            "candidate_logits": candidate_logits,
        }
        if return_diagnostics:
            result.update(base)
            result.update(
                {
                    "root_cause_logit": candidate_logits.amax(1),
                    "call_site_logit": call_logits.amax(1),
                    "candidate_logits": candidate_logits,
                    "memory_read": read,
                    "memory_read_weights": read_weights,
                    "memory_decompression_trace": read_trace,
                }
            )
        return result


__all__ = ["IterativeCompressedMemoryRanker"]
