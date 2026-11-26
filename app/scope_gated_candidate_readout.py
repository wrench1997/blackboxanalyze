"""Existing candidate readout with parser-owned scope-gated memory writes."""
from __future__ import annotations

from torch import Tensor

from app.robust_candidate_readout import RobustCandidateReadout


class ScopeGatedCandidateReadout(RobustCandidateReadout):
    """Let only anonymous analysis-scope notes update causal memory.

    Channel 128 is a parser-owned anonymous role bit emitted by PG-531.  It
    is not a vulnerability label, and candidate scoring remains the parent's
    existing top-k readout.
    """

    def forward_stream(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
        candidate_indices: Tensor,
        paths: Tensor,
        path_mask: Tensor,
        **kwargs: object,
    ) -> dict[str, Tensor]:
        if events.ndim != 4 or int(events.shape[-1]) <= 128:
            raise ValueError("PG-533 scope role channel is missing")
        if "memory_write_mask" in kwargs:
            raise ValueError("PG-533 memory write mask is model-owned")
        scope_note_mask = events[..., 128].amax(dim=2).gt(0.5) & note_mask
        return super().forward_stream(
            events,
            event_mask,
            note_mask,
            candidate_indices,
            paths,
            path_mask,
            memory_write_mask=scope_note_mask,
            **kwargs,
        )


__all__ = ["ScopeGatedCandidateReadout"]
