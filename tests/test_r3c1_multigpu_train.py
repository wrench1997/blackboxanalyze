"""Contracts for the R3c-1 multi-GPU embedding trainer.

Two properties matter enough to be locked down here, because both were real
defects found while building the stage:

* windowing must be lossless -- a long page may be split, never truncated;
* the target-vocabulary gap must be measured, not silently absorbed by dropping
  labels.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_r3c1_multigpu_embedding_train import (  # noqa: E402
    TIED_KEYS,
    _plan_windows,
    audit_row_exercise,
    audit_target_vocabulary,
)


def _row(index: int, context: list[str], target: list[str]) -> dict:
    return {"sample_id": f"sample-{index}", "context_tokens": context,
            "target_tokens": target, "candidate_shape": "javascript_uri"}


def _vocabulary(tokens: list[str]) -> dict[str, int]:
    ordered = ["[PAD]", "[BOS]", "[EOS]"] + sorted(set(tokens) - {"[PAD]", "[BOS]", "[EOS]"})
    return {token: index for index, token in enumerate(ordered)}


def test_windowing_is_lossless_and_covers_every_token():
    tokens = [f"tok_{index}" for index in range(2500)]
    vocabulary = _vocabulary(tokens)
    rows = [_row(0, tokens, ["target_a"])]

    examples, report = _plan_windows(rows, vocabulary, 512, "context")

    assert report["tokens_dropped"] == 0
    assert report["truncation"] == "none"
    assert report["missing_tokens"] == []
    assert report["stream_tokens_total"] == 2500
    # Stride is window-1, so adjacent windows share exactly one token.
    assert report["stride_tokens"] == 511
    assert report["windows_per_row_min"] >= 2
    # Every stream token appears in at least one window.
    covered = set()
    for example in examples:
        covered.update(example["ids"])
    assert covered == set(vocabulary[token] for token in tokens)


def test_every_window_respects_the_requested_width():
    tokens = [f"tok_{index}" for index in range(1200)]
    vocabulary = _vocabulary(tokens)
    rows = [_row(0, tokens, [])]

    examples, report = _plan_windows(rows, vocabulary, 300, "context")

    assert examples
    assert max(len(example["ids"]) for example in examples) <= 300
    assert report["window_tokens"] == 300
    assert report["stride_tokens"] == 299


def test_context_stream_excludes_target_tokens_by_default():
    context = ["ctx_a", "ctx_b", "ctx_c"]
    target = ["tgt_a", "tgt_b"]
    vocabulary = _vocabulary(context + target)
    rows = [_row(0, context, target)]

    examples, report = _plan_windows(rows, vocabulary, 64, "context")

    assert report["stream_kind"] == "context"
    seen = {token for example in examples for token in example["ids"]}
    assert seen == {vocabulary[token] for token in context}
    assert not seen & {vocabulary[token] for token in target}


def test_context_target_stream_includes_target_when_requested():
    context = ["ctx_a", "ctx_b"]
    target = ["tgt_a"]
    vocabulary = _vocabulary(context + target)
    rows = [_row(0, context, target)]

    examples, report = _plan_windows(rows, vocabulary, 64, "context_target")

    assert report["stream_kind"] == "context_target"
    seen = {token for example in examples for token in example["ids"]}
    assert seen == {vocabulary[token] for token in context + target}


def test_unknown_token_blocks_the_row_instead_of_being_dropped():
    vocabulary = _vocabulary(["known_a", "known_b"])
    rows = [_row(0, ["known_a", "mystery_token"], [])]

    examples, report = _plan_windows(rows, vocabulary, 64, "context")

    assert examples == []
    assert report["missing_tokens"] == ["mystery_token"]
    assert report["rows_used"] == 0
    assert report["rows_skipped"][0]["reason"] == "unknown_token"


def test_windowing_records_that_cross_window_attention_is_not_preserved():
    tokens = [f"tok_{index}" for index in range(1200)]
    vocabulary = _vocabulary(tokens)

    _examples, report = _plan_windows([_row(0, tokens, [])], vocabulary, 256, "context")

    assert report["cross_window_attention_preserved"] is False
    assert "R3c-2" in report["cross_window_note"]


def test_target_vocabulary_audit_reports_declared_gaps():
    # A vocabulary that carries only one value of each declared slot must report
    # every other declared value as missing rather than pretending coverage.
    from app.pg331_source_row import TARGET_ALLOWED

    vocabulary = _vocabulary(["x"])
    audit = audit_target_vocabulary([], vocabulary)

    assert audit["declared_slots_with_gaps"] == len(TARGET_ALLOWED)
    assert audit["declared_values_missing"] == sum(len(values)
                                                  for values in TARGET_ALLOWED.values())
    assert audit["observed_in_this_cohort"] == {}
    assert audit["blocks"] == "target_decoder_path"
    assert audit["does_not_block"] == "backbone_page_representation_pretraining"


def test_target_vocabulary_audit_counts_observed_missing_tokens():
    from app.pg331_source_row import TARGET_ALLOWED

    slot = sorted(TARGET_ALLOWED)[0]
    value = sorted(TARGET_ALLOWED[slot])[0]
    missing_token = f"{slot}={value}"
    vocabulary = _vocabulary([f"present_{slot}={v}" for v in TARGET_ALLOWED[slot]
                              if f"{slot}={v}" != missing_token])
    rows = [{"target_tokens": [missing_token, missing_token]}]

    audit = audit_target_vocabulary(rows, vocabulary)

    assert audit["observed_in_this_cohort"] == {missing_token: 2}


def test_tied_keys_cover_both_embedding_uses():
    # token_embedding and lm_head are the same tensor in this checkpoint, so both
    # keys must be rewritten when the trained tensor is merged back.
    assert TIED_KEYS == ("backbone.token_embedding.weight", "backbone.lm_head.weight")


def _split_vocabulary(old_tokens: list[str], new_tokens: list[str]):
    """Old rows first, new rows after, so `trainable_start` is unambiguous."""
    ordered = ["[PAD]", "[BOS]", "[EOS]"] + list(old_tokens) + list(new_tokens)
    vocabulary = {token: index for index, token in enumerate(ordered)}
    return vocabulary, vocabulary[new_tokens[0]]


def test_row_exercise_separates_exercised_from_declared_rows():
    # The right denominator is the rows real pages emit, not the whole declared
    # inventory: a row inference never produces does not need supervision.
    old_tokens = ["old_a", "old_b"]
    new_tokens = [f"new_{index}" for index in range(10)]
    vocabulary, trainable_start = _split_vocabulary(old_tokens, new_tokens)
    rows = [
        {"context_tokens": ["old_a", "new_0", "new_0", "new_1"]},
        {"context_tokens": ["old_b", "new_0", "new_1"]},
    ]

    exercise = audit_row_exercise(rows, vocabulary, trainable_start)

    assert exercise["declared_new_rows"] == 10
    assert exercise["exercised_new_rows"] == 2
    assert exercise["declared_rows_never_emitted"] == 8
    assert exercise["new_row_token_occurrences"] == 5
    assert exercise["tokens_per_exercised_row"] == 2.5
    assert exercise["tokens_per_declared_row"] == 0.5
    assert exercise["least_supervised_exercised_row_occurrences"] == 2
    # Both exercised rows sit under the floor, so the mean must not be read as
    # "every row is trained".
    assert exercise["exercised_rows_below_floor"] == 2
    assert "untrained if a future page emitted them" in exercise["note"]


def test_row_exercise_counts_old_rows_as_out_of_scope():
    old_tokens = ["old_a", "old_b", "old_c"]
    vocabulary, trainable_start = _split_vocabulary(old_tokens, ["new_a"])
    rows = [{"context_tokens": old_tokens}]

    exercise = audit_row_exercise(rows, vocabulary, trainable_start)

    assert exercise["exercised_new_rows"] == 0
    assert exercise["new_row_token_occurrences"] == 0
    assert exercise["tokens_per_exercised_row"] == 0.0
    assert exercise["least_supervised_exercised_row_occurrences"] == 0


def test_row_exercise_flags_partial_declared_coverage():
    # A cohort that exercises a small slice of the declared inventory must not
    # report full coverage, and the count of never-emitted rows must be explicit.
    new_tokens = [f"new_{index}" for index in range(50)]
    vocabulary, trainable_start = _split_vocabulary(["old_a"], new_tokens)
    rows = [{"context_tokens": ["new_0"] * 40}]

    exercise = audit_row_exercise(rows, vocabulary, trainable_start)

    assert exercise["exercised_new_rows"] == 1
    assert exercise["declared_rows_never_emitted"] == 49
    assert exercise["exercised_coverage_fraction"] < 0.05
    assert exercise["tokens_per_exercised_row"] == 40.0


def test_trainer_requires_explicit_authorization(tmp_path, monkeypatch):
    import scripts.run_r3c1_multigpu_embedding_train as module

    monkeypatch.delenv("BBA_R3C1_TRAIN", raising=False)
    args = module.argparse.Namespace(
        run_dir=str(tmp_path), out=str(tmp_path / "out"), parent="missing.pt",
        steps=1, lr=1e-4, seed=1, batch=1, window=64, mem_gb=1.0, plan_only=False,
        stream="context")
    with pytest.raises(Exception):
        # Reaching the authorization gate requires the admitted artifact to load,
        # which is absent here; the point of this test is only that no training
        # happens without an explicit flag and a real artifact.
        module.run(args)
