"""Structural tests for the fixed-size continuous memory path.

These tests intentionally do not claim vulnerability capability.  They only
protect the representation contract used by the gated PG-561/PG-562 runs.
"""

from __future__ import annotations

import pytest
import torch

from app.continuous_causal_note_dataset import EVENT_DIM
from app.continuous_compressed_memory_ranker import ContinuousCompressedMemoryRanker


def _example() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(5621)
    events = torch.randn(1, 8, 16, EVENT_DIM, generator=generator)
    event_mask = torch.ones(1, 8, 16, dtype=torch.bool)
    note_mask = torch.ones(1, 8, dtype=torch.bool)
    candidates = torch.tensor([[0, 17, 63, 95]], dtype=torch.long)
    return events, event_mask, note_mask, candidates


def _model() -> ContinuousCompressedMemoryRanker:
    torch.manual_seed(5620)
    return ContinuousCompressedMemoryRanker(
        mode="causal_memory",
        event_dim=EVENT_DIM,
        events_per_note=16,
        max_notes=8,
        d_model=96,
        memory_slots=8,
        num_heads=4,
    )


def test_memory_matrix_has_fixed_shape_finite_values_and_gradient() -> None:
    model = _model()
    events, event_mask, note_mask, candidates = _example()
    events.requires_grad_(True)
    output = model.forward_stream(
        events,
        event_mask,
        note_mask,
        candidates,
        return_diagnostics=True,
    )
    output["root_cause_logit"].sum().backward()

    memory = output["memory_matrix"]
    assert tuple(memory.shape) == (1, 8, 96)
    assert bool(torch.isfinite(memory).all())
    assert sum(float(parameter.grad.abs().sum()) for parameter in model.parameters() if parameter.grad is not None) > 0.0


def test_memory_changes_when_note_order_changes() -> None:
    model = _model()
    events, event_mask, note_mask, candidates = _example()
    base = model.forward_stream(
        events,
        event_mask,
        note_mask,
        candidates,
        return_diagnostics=True,
    )
    order = torch.arange(7, -1, -1, dtype=torch.long)
    reversed_output = model.forward_stream(
        events.index_select(1, order),
        event_mask.index_select(1, order),
        note_mask.index_select(1, order),
        candidates,
        return_diagnostics=True,
    )

    assert float((base["memory_matrix"] - reversed_output["memory_matrix"]).abs().mean()) > 1e-6
    assert float((base["candidate_logits"] - reversed_output["candidate_logits"]).abs().mean()) > 1e-8


def test_memory_rejects_capacity_overflow_instead_of_truncating() -> None:
    model = _model()
    events, event_mask, note_mask, candidates = _example()
    overflow_events = torch.cat((events, events[:, :1]), dim=1)
    overflow_event_mask = torch.cat((event_mask, event_mask[:, :1]), dim=1)
    overflow_note_mask = torch.cat((note_mask, note_mask[:, :1]), dim=1)
    with pytest.raises(ValueError, match="capacity exceeded"):
        model.forward_stream(
            overflow_events,
            overflow_event_mask,
            overflow_note_mask,
            candidates,
        )
