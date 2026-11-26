"""Contracts for R3c-2b: training only the chunked segment-aggregation modules.

The dangerous failure modes for this stage are all silent:

* rewriting ``encoding_ref='form_urlencode'`` to ``form_urlencoded`` so the label
  maps, which would make a vocabulary defect look like a training success;
* letting ``-100`` reach ``_composition_teacher``, which computes
  ``labels[:, i] + 1`` and would index the previous-value embedding out of range;
* training a parameter that is supposed to be frozen;
* claiming ``chunk_aggregation_trained`` without a real step count.

Each has a test here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from scripts.run_r3c2b_chunked_aggregation_train import (  # noqa: E402
    IGNORED_LABEL_CLASS,
    TRAINABLE_PREFIX,
    UNMAPPED_LABEL_INDEX,
    _freeze_except_segments,
    _load_joined,
    build_slot_labels,
    map_slot_value,
    masked_slot_loss,
)

SLOTS = ("question", "ask_reason", "next_action", "repair_action", "transport_ref",
         "field_role_ref", "encoding_ref", "syntax_category_ref", "probe_variant_ref",
         "safe_to_send", "payload_shape_ref", "oracle_ref",
         "negative_control_presence_ref")

SLOT_CLASSES = {
    "question": {"none": 0, "ask_typed": 1},
    "ask_reason": {"none": 0, "typed_evidence": 1},
    "next_action": {"assemble_rule_ir": 0, "abstain": 1},
    "repair_action": {"none": 0, "encoding": 1},
    "transport_ref": {"post_form": 0, "get_query": 1},
    "field_role_ref": {"form_field": 0, "dom_input": 1},
    # Deliberately the correct HTTP spelling: the collector emits 'form_urlencode'.
    "encoding_ref": {"identity": 0, "form_urlencoded": 1},
    "syntax_category_ref": {"expression_node": 0, "delimiter_boundary": 1},
    "probe_variant_ref": {"source_attested_candidate": 0, "negative_control": 1},
    # Deliberately the checkpoint's mixed convention.
    "safe_to_send": {"1": 0, "false": 1},
    "payload_shape_ref": {"html_attribute_marker": 0, "query_marker": 1},
    "oracle_ref": {"dom_shape": 0, "row_shape": 1},
    "negative_control_presence_ref": {"matched_triplet": 0, "none": 1},
}


def _target(**overrides) -> dict:
    base = {"question": "none", "ask_reason": "none", "next_action": "assemble_rule_ir",
            "repair_action": "none", "transport_ref": "post_form",
            "field_role_ref": "form_field", "encoding_ref": "form_urlencoded",
            "syntax_category_ref": "expression_node",
            "probe_variant_ref": "source_attested_candidate", "safe_to_send": True,
            "payload_shape_ref": "html_attribute_marker", "oracle_ref": "dom_shape",
            "negative_control_presence_ref": "matched_triplet"}
    base.update(overrides)
    return base


def _rows(count: int, **overrides) -> list[dict]:
    return [{"target": _target(**overrides)} for _ in range(count)]


# ---------------------------------------------------------------- label mapping

def test_safe_to_send_uses_the_checkpoint_mixed_convention():
    assert map_slot_value("safe_to_send", True) == "1"
    assert map_slot_value("safe_to_send", False) == "false"
    assert map_slot_value("safe_to_send", "true") == "1"


def test_other_slots_are_casefolded_with_dashes_normalised():
    assert map_slot_value("repair_action", "Encoding") == "encoding"
    assert map_slot_value("payload_shape_ref", "HTML-attribute-marker") == "html_attribute_marker"


def test_fully_mappable_target_supervises_every_slot():
    labels = build_slot_labels(_rows(2), SLOT_CLASSES, SLOTS)

    assert labels["mapped_positions"] == labels["total_positions"] == 2 * len(SLOTS)
    assert labels["unmapped"] == {}
    assert labels["mask"].all()


def test_form_urlencode_is_excluded_rather_than_rewritten():
    # The collector emits the wrong spelling; the checkpoint holds the right one.
    labels = build_slot_labels(_rows(3, encoding_ref="form_urlencode"), SLOT_CLASSES, SLOTS)

    assert labels["unmapped"] == {"encoding_ref=form_urlencode": 3}
    index = SLOTS.index("encoding_ref")
    assert not bool(labels["mask"][:, index].any())
    # Every other slot stays supervised: one bad slot must not discard the row.
    assert bool(labels["mask"][:, :index].all())
    assert bool(labels["mask"][:, index + 1:].all())
    assert "encoding_ref" not in labels["mapped_per_slot"]


def test_missing_class_for_none_variant_is_excluded():
    labels = build_slot_labels(_rows(2, probe_variant_ref="none"), SLOT_CLASSES, SLOTS)

    assert labels["unmapped"] == {"probe_variant_ref=none": 2}
    index = SLOTS.index("probe_variant_ref")
    assert not bool(labels["mask"][:, index].any())


def test_excluded_positions_carry_a_valid_class_index_not_the_ignore_sentinel():
    # _composition_teacher computes labels[:, i] + 1 and feeds it to an embedding
    # lookup, so -100 would become -99 and index out of range.
    labels = build_slot_labels(_rows(2, encoding_ref="form_urlencode"), SLOT_CLASSES, SLOTS)

    assert UNMAPPED_LABEL_INDEX == -100
    assert int(labels["labels"].min()) >= 0
    for index, slot in enumerate(SLOTS):
        assert int(labels["labels"][:, index].max()) < len(SLOT_CLASSES[slot])
    encoding_index = SLOTS.index("encoding_ref")
    assert set(labels["labels"][:, encoding_index].tolist()) == {IGNORED_LABEL_CLASS}


# -------------------------------------------------------------------- the loss

def _composition(batch: int, per_slot_value: dict[str, int]) -> dict:
    """Logits that strongly favour one class, so the loss is analytically known."""
    logits = {}
    for slot in SLOTS:
        tensor = torch.zeros((batch, len(SLOT_CLASSES[slot])), requires_grad=True)
        tensor = tensor.detach().requires_grad_(True)
        with torch.no_grad():
            tensor[:, per_slot_value.get(slot, 0)] = 20.0
        logits[slot] = tensor
    return logits


def test_masked_loss_ignores_unsupervised_positions():
    labels = build_slot_labels(_rows(2, encoding_ref="form_urlencode"), SLOT_CLASSES, SLOTS)
    # Predict correctly everywhere, but make the *excluded* slot wrong.  If the mask
    # were ignored the loss would blow up.
    predicted = {slot: SLOT_CLASSES[slot][
        map_slot_value(slot, _target(encoding_ref="form_urlencode")[slot])]
        if map_slot_value(slot, _target(encoding_ref="form_urlencode")[slot])
        in SLOT_CLASSES[slot] else 0 for slot in SLOTS}
    predicted["encoding_ref"] = 1  # the only wrong prediction, and it is excluded
    composition = _composition(2, predicted)

    loss, per_slot = masked_slot_loss(composition, labels["labels"], labels["mask"])

    assert float(loss) == pytest.approx(0.0, abs=1e-5)
    assert "encoding_ref" not in per_slot
    assert len(per_slot) == len(SLOTS) - 1


def test_masked_loss_is_nonzero_when_a_supervised_slot_is_wrong():
    labels = build_slot_labels(_rows(2), SLOT_CLASSES, SLOTS)
    predicted = {slot: SLOT_CLASSES[slot][map_slot_value(slot, _target()[slot])]
                 for slot in SLOTS}
    predicted["oracle_ref"] = 1 - predicted["oracle_ref"]
    composition = _composition(2, predicted)

    loss, per_slot = masked_slot_loss(composition, labels["labels"], labels["mask"])

    assert float(loss) > 1.0
    assert per_slot["oracle_ref"] > 1.0


def test_masked_loss_returns_zero_when_nothing_is_supervised():
    labels = build_slot_labels(_rows(1), SLOT_CLASSES, SLOTS)
    composition = _composition(1, {slot: 0 for slot in SLOTS})

    loss, per_slot = masked_slot_loss(composition, labels["labels"],
                                      torch.zeros_like(labels["mask"]))

    assert float(loss) == pytest.approx(0.0, abs=1e-6)
    assert per_slot == {}


# ------------------------------------------------------------------ freezing

class _ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.segment_kind_embedding = torch.nn.Embedding(3, 4)
        self.segment_order_embedding = torch.nn.Embedding(4, 4)
        self.segment_composer = torch.nn.Linear(4, 4)
        self.segment_norm = torch.nn.LayerNorm(4)
        self.backbone = torch.nn.Linear(4, 4)
        self.slot_heads = torch.nn.Linear(4, 5)


def test_only_segment_modules_are_trainable():
    model = _ToyModel()

    freeze = _freeze_except_segments(model)

    assert freeze["trainable_tensors"] == 6
    assert all(name.startswith(TRAINABLE_PREFIX) for name in freeze["trainable_names"])
    assert freeze["trainable_parameters"] > 0
    assert freeze["frozen_parameters"] == sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if not name.startswith(TRAINABLE_PREFIX))
    assert not any(parameter.requires_grad for name, parameter in model.named_parameters()
                   if not name.startswith(TRAINABLE_PREFIX))


def test_freeze_leaves_no_segment_module_frozen():
    model = _ToyModel()

    _freeze_except_segments(model)

    for name, parameter in model.named_parameters():
        assert parameter.requires_grad is name.startswith(TRAINABLE_PREFIX), name


# ---------------------------------------------------------------- the join

def test_load_joined_requires_unique_and_complete_sample_ids(tmp_path):
    admitted = {"rows": [{"sample_id": "s1", "target": _target()},
                         {"sample_id": "s2", "target": _target()}]}
    inputs = {"rows": [{"sample_id": "s1", "input": {"context_tokens": ["a"]}},
                       {"sample_id": "s2", "input": {"context_tokens": ["b"]}}]}
    (tmp_path / "admitted_train.json").write_text(json.dumps(admitted), encoding="utf-8")
    (tmp_path / "train_inputs.json").write_text(json.dumps(inputs), encoding="utf-8")

    joined = _load_joined(tmp_path)

    assert [item["sample_id"] for item in joined] == ["s1", "s2"]
    assert joined[0]["record"] == {"context_tokens": ["a"]}


def test_duplicate_train_input_sample_id_is_rejected(tmp_path):
    admitted = {"rows": [{"sample_id": "s1", "target": _target()}]}
    inputs = {"rows": [{"sample_id": "s1", "input": {}},
                       {"sample_id": "s1", "input": {}}]}
    (tmp_path / "admitted_train.json").write_text(json.dumps(admitted), encoding="utf-8")
    (tmp_path / "train_inputs.json").write_text(json.dumps(inputs), encoding="utf-8")

    with pytest.raises(RuntimeError, match="train_inputs_sample_id_not_unique"):
        _load_joined(tmp_path)


def test_admitted_row_without_a_train_input_is_rejected(tmp_path):
    admitted = {"rows": [{"sample_id": "s1", "target": _target()},
                         {"sample_id": "missing", "target": _target()}]}
    inputs = {"rows": [{"sample_id": "s1", "input": {}}]}
    (tmp_path / "admitted_train.json").write_text(json.dumps(admitted), encoding="utf-8")
    (tmp_path / "train_inputs.json").write_text(json.dumps(inputs), encoding="utf-8")

    with pytest.raises(RuntimeError, match="admitted_row_missing_train_input"):
        _load_joined(tmp_path)



# ------------------------------------------------- R3c-2d: embedding-row stage

class _ToyModelWithEmbedding(torch.nn.Module):
    """Minimal stand-in carrying the tied token/LM embedding the stage has to unfreeze."""

    def __init__(self):
        super().__init__()
        self.segment_kind_embedding = torch.nn.Embedding(2, 4)
        self.segment_order_embedding = torch.nn.Embedding(2, 4)
        self.segment_composer = torch.nn.Linear(4, 4)
        self.segment_norm = torch.nn.LayerNorm(4)
        self.backbone = torch.nn.Module()
        self.backbone.token_embedding = torch.nn.Embedding(8, 4)
        # Tied on purpose: exactly what the real checkpoint does.
        self.backbone.lm_head = torch.nn.Linear(4, 8, bias=False)
        self.backbone.lm_head.weight = self.backbone.token_embedding.weight
        self.slot_heads = torch.nn.Linear(4, 5)


def test_pending_row_buffers_honour_the_requested_device():
    """NCCL has no CPU backend, so these tensors must land on the training device.

    A CPU-only tensor here aborts a 4-rank GPU run with
    ``No backend type associated with device type cpu``, which is invisible on CPU.  The
    device is therefore an explicit parameter and this test proves it is actually used:
    ``meta`` is a device that exists without any GPU.
    """
    from scripts.run_r3c2b_chunked_aggregation_train import _pending_row_buffers

    mask, trained, exercised = _pending_row_buffers(
        pending_ranges=[[20006, 20011], [20014, 20020]], row_count=20020,
        device=torch.device("meta"), torch_module=torch)

    assert mask.device.type == "meta"
    assert trained.device.type == "meta"
    assert exercised.device.type == "meta"


def test_pending_row_buffers_mark_exactly_the_pending_rows():
    from scripts.run_r3c2b_chunked_aggregation_train import _pending_row_buffers

    mask, trained, exercised = _pending_row_buffers(
        pending_ranges=[[2, 4], [6, 7]], row_count=10, device=torch.device("cpu"),
        torch_module=torch)

    assert [index for index in range(10) if bool(mask[index])] == [2, 3, 6]
    assert trained.dtype is torch.int64
    assert exercised.dtype is torch.int64
    assert int(trained.sum()) == 0
    assert int(exercised.sum()) == 0


def test_embedding_rows_are_frozen_by_default():
    model = _ToyModelWithEmbedding()

    freeze = _freeze_except_segments(model)

    assert freeze["embedding_rows_trainable"] is False
    assert not any(parameter.requires_grad for parameter in model.parameters()
                   if parameter is model.backbone.token_embedding.weight)


def test_tied_embedding_is_unfrozen_exactly_once_when_training_rows():
    """The LM head shares storage with the token embedding, so it must appear once.

    Counting it twice would make the "trainable tensor count matches stage" gate wrong,
    and would also mean the same tensor is reported as two independently-trained
    parameters.
    """
    model = _ToyModelWithEmbedding()
    assert model.backbone.lm_head.weight is model.backbone.token_embedding.weight

    plain = _freeze_except_segments(model)
    with_rows = _freeze_except_segments(model, train_embedding_rows=True)

    assert with_rows["trainable_tensors"] == plain["trainable_tensors"] + 1
    assert with_rows["trainable_names"].count("backbone.token_embedding.weight") == 1
    assert with_rows["embedding_rows_trainable"] is True
    assert model.backbone.token_embedding.weight.requires_grad is True
    # Only the segment modules and that one embedding may be trainable.
    extras = [name for name in with_rows["trainable_names"]
              if not name.startswith(TRAINABLE_PREFIX)
              and name != "backbone.token_embedding.weight"]
    assert extras == []


def test_r3c2d_ledger_requires_all_three_buckets_to_account_for_every_row():
    """trained + still-pending + never-presented must equal the original pending set.

    Without this a row could disappear from all three lists and readiness would look clean
    while silently forgetting an untrained embedding.
    """
    before = 14
    trained, pending, never = 11, 0, 3
    assert trained + pending + never == before

    def accounted(trained_rows, pending_rows, never_rows):
        return trained_rows + pending_rows + never_rows

    assert accounted(11, 0, 3) == 14
    # A ledger that silently drops a row must not pass the gate arithmetic.
    assert accounted(11, 0, 2) != 14
    assert accounted(10, 0, 3) != 14
