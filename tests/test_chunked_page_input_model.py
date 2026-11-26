import pytest
import torch

from app.audit_policy_supervision import AXES
from app.audit_web_observation import encode_successor
from app.chunked_axis_composed_model import ARCHITECTURE, ChunkedAxisComposedModel
from app.chunked_page_input import build_chunked_page_plan, pack_chunked_page_plans
from app.pg295_causal_moe import CausalMoEConfig, MoEFeedForward
from scripts.run_pg375_composed_rule_ir_candidate import SLOTS


def _record(element_count):
    axes = [
        "method", "surface_context", "surface_family", "parameter_role", "encoding_observed",
        "filter_state", "filter_class", "surface_syntax_observed", "surface_shape_observed",
        "response_shape_observed", "history_action", "belief_state", "step_budget",
    ]
    core = {axis: {"state": "not_observed", "value": "not_observed", "provenance": "no_measurement"}
            for axis in axes}
    core["method"] = {"state": "observed", "value": "get", "provenance": "test_fixture"}
    core["step_budget"] = {"state": "observed", "value": "12", "provenance": "test_fixture"}
    observations = {"document_structure": {"elements": [
        {"tag": "div", "depth": index % 8, "sibling_count": 3,
         "role": "not_observed", "id_shape": "empty", "class_shape": "word_mixed",
         "text_shape": "alpha", "text_length": index % 32, "attribute_presence": ["class"]}
        for index in range(element_count)
    ]}}
    return encode_successor(observations, core)


def _vocabulary(records):
    values = sorted({token for record in records for token in record["context_tokens"]})
    return {token: index for index, token in enumerate(values)}


def _model(vocabulary, *, max_length=300, max_segments=128):
    torch.manual_seed(7)
    config = CausalMoEConfig(d_model=8, n_heads=2, n_layers=1, experts=2,
        expert_hidden=16, top_k=1, dropout=0.0, max_length=max_length)
    classes = {slot: {"a": 0, "b": 1} for slot in SLOTS}
    return ChunkedAxisComposedModel(vocabulary=vocabulary, config=config,
        slot_classes=classes, slot_decoder_layers=1, max_segments=max_segments).eval()


def test_page_plan_preserves_every_token_and_keeps_axis_block_whole():
    record = _record(80)
    plan = build_chunked_page_plan(record, max_segment_tokens=262)
    assert len(plan.context_tokens) > 262
    assert len(plan.segments) > 2
    assert tuple(token for segment in plan.segments for token in segment.tokens) == tuple(record["context_tokens"])
    assert plan.segments[plan.axis_segment_index].kind == "core_axes"
    assert max(len(segment.tokens) for segment in plan.segments) <= 262
    assert plan.context_token_count == len(record["context_tokens"])
    assert plan.lossless is True


def test_chunk_packer_rejects_oov_and_never_truncates():
    record = _record(80)
    plan = build_chunked_page_plan(record, max_segment_tokens=262)
    packed = pack_chunked_page_plans([plan], _vocabulary([record]), max_length=300)
    assert packed["input_ids"].ndim == 3
    assert packed["truncated"] is False
    assert packed["unknown_replacement"] is False
    assert packed["unknown_token_count"] == 0
    incomplete = _vocabulary([record])
    incomplete.pop(next(iter(incomplete)))
    incomplete = {token: index for index, token in enumerate(incomplete)}
    with pytest.raises(ValueError, match="vocabulary_oov"):
        pack_chunked_page_plans([plan], incomplete, max_length=300)
    with pytest.raises(ValueError, match="page_chunk_exceeds_model_capacity"):
        build_chunked_page_plan(record, max_segment_tokens=16)


def test_hierarchical_page_model_runs_all_segments_and_has_trainable_path():
    records = [_record(80), _record(18)]
    plans = [build_chunked_page_plan(record, max_segment_tokens=262) for record in records]
    packed = pack_chunked_page_plans(plans, _vocabulary(records), max_length=300)
    model = _model(_vocabulary(records))
    output = model(packed, decode_composition=False, return_axis_features=True)
    assert output["architecture"] == ARCHITECTURE
    assert output["page_segment_count"].tolist() == [len(plan.segments) for plan in plans]
    assert output["page_context_token_count"].tolist() == [len(record["context_tokens"]) for record in records]
    assert output["axis_features"].shape == (2, 8 * 26)
    assert all(torch.isfinite(value).all() for value in output["slot_aux"].values())
    assert torch.isfinite(output["ask"]).all()
    loss = output["ask"].square().mean() + output["axis_features"].square().mean()
    loss.backward()
    assert model.segment_order_embedding.weight.grad is not None
    assert model.segment_order_embedding.weight.grad.abs().sum() > 0
    assert model.backbone.token_embedding.weight.grad is not None
    assert model.backbone.token_embedding.weight.grad.abs().sum() > 0


def test_chunked_batch_is_bound_to_exact_model_vocabulary_assignment():
    record = _record(18)
    vocabulary = _vocabulary([record])
    plan = build_chunked_page_plan(record, max_segment_tokens=262)
    packed = pack_chunked_page_plans([plan], vocabulary, max_length=300)
    assert packed["vocabulary_sha256"]

    # Same vocabulary size and tensor shapes, but different embedding IDs.
    # The model must reject this instead of silently reading unrelated rows.
    permuted = {token: len(vocabulary) - 1 - index for token, index in vocabulary.items()}
    mismatched_model = _model(permuted)
    with pytest.raises(ValueError, match="vocabulary_binding_mismatch"):
        mismatched_model(packed, decode_composition=False)
    trained_contract = _model(vocabulary).state_dict()
    assert trained_contract["_extra_state"]["vocabulary_sha256"] == packed["vocabulary_sha256"]
    with pytest.raises((RuntimeError, ValueError), match="checkpoint_contract_mismatch"):
        mismatched_model.load_state_dict(trained_contract)

    out_of_range = dict(packed)
    out_of_range["input_ids"] = packed["input_ids"].clone()
    out_of_range["input_ids"][0, 0, 0] = len(vocabulary)
    with pytest.raises(ValueError, match="token_id_out_of_vocabulary"):
        _model(vocabulary)(out_of_range, decode_composition=False)


def test_page_model_fails_closed_on_unordered_segments_or_wrong_axis_kind():
    record = _record(80)
    plan = build_chunked_page_plan(record, max_segment_tokens=262)
    batch = pack_chunked_page_plans([plan], _vocabulary([record]), max_length=300)
    model = _model(_vocabulary([record]))
    bad_order = dict(batch)
    bad_order["segment_mask"] = batch["segment_mask"].clone()
    bad_order["segment_mask"][0, 0] = False
    with pytest.raises(ValueError, match="segment_order_invalid"):
        model(bad_order, decode_composition=False)
    bad_axis = dict(batch)
    bad_axis["segment_kind_ids"] = batch["segment_kind_ids"].clone()
    bad_axis["segment_kind_ids"][0, plan.axis_segment_index] = 0
    with pytest.raises(ValueError, match="axis_segment_kind_invalid"):
        model(bad_axis, decode_composition=False)

    bad_schema = dict(batch, schema="different-plan-contract")
    with pytest.raises(ValueError, match="schema_mismatch"):
        model(bad_schema, decode_composition=False)


def test_routing_balance_mask_preserves_legacy_and_ignores_padding_gradients():
    torch.manual_seed(71)
    config = CausalMoEConfig(d_model=8, experts=3, expert_hidden=16, top_k=2, dropout=0.0)
    moe = MoEFeedForward(config).eval()
    original = torch.randn(2, 3, 8, requires_grad=True)
    padded = torch.cat((original.detach(), torch.randn(2, 5, 8) * 7), dim=1).requires_grad_()
    valid = torch.ones((2, 3), dtype=torch.bool)
    padded_valid = torch.nn.functional.pad(valid, (0, 5), value=False)
    legacy_output, legacy_balance = moe(original)
    output, balance = moe(original, valid_mask=valid)
    padded_output, padded_balance = moe(padded, valid_mask=padded_valid)
    torch.testing.assert_close(legacy_output, output)
    torch.testing.assert_close(legacy_balance, balance)
    torch.testing.assert_close(output, padded_output[:, :3])
    torch.testing.assert_close(balance, padded_balance)
    balance.backward()
    padded_balance.backward()
    torch.testing.assert_close(original.grad, padded.grad[:, :3])
    assert torch.count_nonzero(padded.grad[:, 3:]) == 0
    for invalid in (torch.zeros_like(valid), valid.float(), valid[:, :2]):
        with pytest.raises(ValueError, match="balance mask"):
            moe(original, valid_mask=invalid)


def test_chunked_routing_objective_and_gradients_are_right_padding_invariant():
    record = _record(18)
    vocabulary = _vocabulary([record])
    plan = build_chunked_page_plan(record, max_segment_tokens=262)
    batch = pack_chunked_page_plans([plan], vocabulary, max_length=300)
    padded = dict(batch)
    padded["input_ids"] = torch.nn.functional.pad(batch["input_ids"], (0, 20), value=0)
    padded["token_mask"] = torch.nn.functional.pad(batch["token_mask"], (0, 20), value=False)
    model = _model(vocabulary)
    model.zero_grad(set_to_none=True)
    output = model(batch, decode_composition=False)
    output["balance"].backward()
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                 if parameter.grad is not None}
    model.zero_grad(set_to_none=True)
    padded_output = model(padded, decode_composition=False)
    padded_output["balance"].backward()
    torch.testing.assert_close(output["balance"], padded_output["balance"])
    torch.testing.assert_close(output["ask"], padded_output["ask"])
    for name, parameter in model.named_parameters():
        if name in gradients:
            assert torch.isfinite(parameter.grad).all(), name
            torch.testing.assert_close(gradients[name], parameter.grad, atol=1e-6, rtol=1e-4)

    # Historical chunked states do not declare the changed training objective.
    state = model.state_dict()
    assert state["_extra_state"]["routing_balance_scope"] == "valid_tokens_only-v1"
    state["_extra_state"].pop("routing_balance_scope")
    with pytest.raises((ValueError, RuntimeError), match="checkpoint_contract_mismatch"):
        _model(vocabulary).load_state_dict(state)

