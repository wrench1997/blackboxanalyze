"""Contracts for R3c-1b: collapsing never-supervised rows to the ``[UNK]`` vector.

The dangerous failure modes are subtle: silently altering a trained row, altering a
frozen old row, or leaving an unsupervised row holding an arbitrary value while the
receipt claims it was collapsed.  Each of those has a negative test here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from scripts.run_r3c1b_collapse_unexercised_rows import (  # noqa: E402
    TIED_KEYS,
    audit_collapse,
    exercised_row_ids,
)

TRAINABLE_START = 5
VOCAB_SIZE = 12
UNK_ID = 1


def _embedding(rows: int, dim: int = 4) -> "torch.Tensor":
    # Deterministic, row-distinct values so any accidental row swap is visible.
    return torch.arange(rows * dim, dtype=torch.float32).reshape(rows, dim)


def _state(embedding: "torch.Tensor") -> dict:
    return {
        "backbone.token_embedding.weight": embedding,
        "backbone.lm_head.weight": embedding,
        "backbone.norm.weight": torch.ones(4),
    }


def _collapse(candidate_embedding: "torch.Tensor", exercised: set[int]) -> "torch.Tensor":
    collapsed = candidate_embedding.clone()
    unexercised = [i for i in range(TRAINABLE_START, VOCAB_SIZE) if i not in exercised]
    if unexercised:
        collapsed[torch.tensor(unexercised)] = collapsed[UNK_ID].unsqueeze(0).expand(
            len(unexercised), -1)
    return collapsed


def _audit(candidate_embedding, collapsed_embedding, parent_embedding, exercised):
    return audit_collapse(_state(candidate_embedding), _state(collapsed_embedding),
                          _state(parent_embedding), exercised, TRAINABLE_START, UNK_ID,
                          VOCAB_SIZE)


def test_exercised_row_ids_only_counts_new_rows():
    vocabulary = {f"tok_{index}": index for index in range(VOCAB_SIZE)}
    rows = [{"context_tokens": ["tok_0", "tok_6", "tok_7", "tok_6"]},
            {"context_tokens": ["tok_2", "tok_11"]}]

    exercised = exercised_row_ids(rows, vocabulary, TRAINABLE_START)

    assert exercised == {6, 7, 11}


def test_exercised_row_ids_ignores_unknown_tokens():
    vocabulary = {f"tok_{index}": index for index in range(VOCAB_SIZE)}
    rows = [{"context_tokens": ["tok_6", "not_in_vocabulary"]}]

    assert exercised_row_ids(rows, vocabulary, TRAINABLE_START) == {6}


def test_correct_collapse_passes_every_gate():
    parent = _embedding(VOCAB_SIZE)
    # Candidate: old rows untouched, exercised rows trained (perturbed).
    candidate = parent.clone()
    exercised = {6, 7}
    candidate[6] += 10.0
    candidate[7] += 20.0
    collapsed = _collapse(candidate, exercised)

    audit = _audit(candidate, collapsed, parent, exercised)

    assert audit["passed"] is True, audit["gates"]
    assert audit["counts"]["collapsed_rows"] == VOCAB_SIZE - TRAINABLE_START - 2
    assert audit["counts"]["exercised_rows"] == 2


def test_unexercised_row_left_unmodified_fails_the_gate():
    parent = _embedding(VOCAB_SIZE)
    candidate = parent.clone()
    exercised = {6}
    candidate[6] += 10.0
    collapsed = _collapse(candidate, exercised)
    # Sabotage: one unexercised row keeps its arbitrary migration value.
    collapsed[9] = candidate[9]

    audit = _audit(candidate, collapsed, parent, exercised)

    assert audit["gates"]["unexercised_rows_equal_unk"] is False
    assert audit["passed"] is False


def test_altering_a_trained_row_fails_the_gate():
    parent = _embedding(VOCAB_SIZE)
    candidate = parent.clone()
    exercised = {6}
    candidate[6] += 10.0
    collapsed = _collapse(candidate, exercised)
    collapsed[6] += 1.0

    audit = _audit(candidate, collapsed, parent, exercised)

    assert audit["gates"]["exercised_rows_unchanged_from_candidate"] is False
    assert audit["passed"] is False


def test_altering_a_frozen_old_row_fails_both_old_row_gates():
    parent = _embedding(VOCAB_SIZE)
    candidate = parent.clone()
    exercised = {6}
    candidate[6] += 10.0
    collapsed = _collapse(candidate, exercised)
    collapsed[0] += 5.0

    audit = _audit(candidate, collapsed, parent, exercised)

    assert audit["gates"]["old_rows_bitwise_equal_to_parent"] is False
    assert audit["gates"]["old_rows_unchanged_from_candidate"] is False
    assert audit["passed"] is False


def test_breaking_tied_weights_fails_the_gate():
    parent = _embedding(VOCAB_SIZE)
    candidate = parent.clone()
    exercised = {6}
    candidate[6] += 10.0
    collapsed = _collapse(candidate, exercised)
    state = _state(collapsed)
    state["backbone.lm_head.weight"] = collapsed.clone()

    audit = audit_collapse(_state(candidate), state, _state(parent), exercised,
                           TRAINABLE_START, UNK_ID, VOCAB_SIZE)

    assert audit["gates"]["tied_shared_storage"] is False
    assert audit["gates"]["tied_values_equal"] is True
    assert audit["passed"] is False


def test_missing_key_fails_the_gate():
    parent = _embedding(VOCAB_SIZE)
    candidate = parent.clone()
    exercised = {6}
    candidate[6] += 10.0
    collapsed = _collapse(candidate, exercised)
    state = _state(collapsed)
    state.pop("backbone.norm.weight")

    audit = audit_collapse(_state(candidate), state, _state(parent), exercised,
                           TRAINABLE_START, UNK_ID, VOCAB_SIZE)

    assert audit["gates"]["key_sets_equal"] is False


def test_unk_must_be_an_old_row():
    parent = _embedding(VOCAB_SIZE)
    candidate = parent.clone()
    exercised = {6}
    collapsed = _collapse(candidate, exercised)

    audit = audit_collapse(_state(candidate), _state(collapsed), _state(parent),
                           exercised, TRAINABLE_START, unk_id=8, vocab_size=VOCAB_SIZE)

    assert audit["gates"]["unk_is_an_old_row"] is False


def test_no_exercised_rows_collapses_every_new_row():
    parent = _embedding(VOCAB_SIZE)
    candidate = parent.clone()
    exercised: set[int] = set()
    collapsed = _collapse(candidate, exercised)

    audit = _audit(candidate, collapsed, parent, exercised)

    assert audit["counts"]["exercised_rows"] == 0
    assert audit["counts"]["collapsed_rows"] == VOCAB_SIZE - TRAINABLE_START
    assert audit["gates"]["unexercised_rows_equal_unk"] is True
    # An empty exercised set must not be treated as a failure.
    assert audit["gates"]["exercised_rows_unchanged_from_candidate"] is True


def test_tied_keys_cover_both_embedding_uses():
    assert TIED_KEYS == ("backbone.token_embedding.weight", "backbone.lm_head.weight")
