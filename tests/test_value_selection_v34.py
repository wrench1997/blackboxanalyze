from __future__ import annotations

import importlib.util
import pathlib

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
V34_PATH = (
    ROOT / "research" / "website_hybrid_plan_execution_v1"
    / "whole_goal_value_selected_v34_1" / "model.py"
)
SPEC = importlib.util.spec_from_file_location("bba_v34_test_model", V34_PATH)
v34 = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(v34)

from app.audit_entry_occurrence_model import model_projection


def graph_for(source: str):
    build = v34._V33.validate.__globals__["build"]
    return model_projection(build({"input.js": source}))


ALIAS_ONLY_SOURCE = (
    "class Holder{constructor(value){this.kept=value;}"
    "assign(x){this.kept=x;}take(){return {entry:this.kept};}}"
    "const h=new Holder('neutral');h.assign('input');"
    "function collect(){const saved=h.take();return {cargo:saved};}"
    "const out=collect().cargo.entry;"
)

DIRECT_VALUE_SOURCE = (
    "class Holder{constructor(value){this.kept=value;}"
    "assign(x){this.kept=x;}take(){return {entry:this.kept};}}"
    "const h=new Holder('neutral');h.assign('input');"
    "function collect(){return {cargo:h.take()};}"
    "const out=collect().cargo.entry;"
)


def _models_with_nonzero_readout_bias():
    torch.manual_seed(3401)
    config = {"d_model": 64, "window": 128, "microbatch": 8, "dropout": 0.0}
    parent = v34._V33.ReturnReadModel(**config).eval()
    candidate = v34.ReturnReadModel(**config).eval()
    candidate.load_state_dict(parent.state_dict(), strict=True)
    with torch.no_grad():
        for model in (parent, candidate):
            model.chain_readout[-1].weight.zero_()
            model.chain_readout[-1].bias.fill_(0.25)
    return parent, candidate


def test_no_selected_value_relation_contributes_exact_zero_and_preserves_parent():
    graph = graph_for(ALIAS_ONLY_SOURCE)
    parent, candidate = _models_with_nonzero_readout_bias()
    fused = torch.zeros((len(graph.texts), candidate.d_model))

    old_delta, old_stats = parent.correction_chain(graph, fused, return_metadata=True)
    new_delta, new_stats = candidate.correction_chain(graph, fused, return_metadata=True)

    assert old_stats == {"contexts": 0, "pairs": 0}
    assert torch.equal(old_delta, torch.tensor(0.25))  # v33's unsupported global fallback
    assert new_stats == {"contexts": 0, "pairs": 0}
    assert torch.equal(new_delta, torch.tensor(0.0))

    with torch.inference_mode():
        output = candidate(graph)
    assert output["value_selection_contexts"] == 0
    assert output["value_selection_pairs"] == 0
    assert torch.equal(output["chain_delta"], output["logic_logit"] - output["parent_logit"])
    assert torch.equal(output["logic_logit"], output["parent_logit"])


def test_selected_return_read_pair_still_activates_the_value_residual():
    graph = graph_for(DIRECT_VALUE_SOURCE)
    _, candidate = _models_with_nonzero_readout_bias()
    fused = torch.zeros((len(graph.texts), candidate.d_model))

    delta, stats = candidate.correction_chain(graph, fused, return_metadata=True)

    assert stats["contexts"] == 1
    assert stats["pairs"] >= 1
    assert torch.equal(delta, torch.tensor(0.25))


def test_all_chain_ablation_modes_fail_closed_without_a_selected_pair():
    graph = graph_for(ALIAS_ONLY_SOURCE)
    _, candidate = _models_with_nonzero_readout_bias()
    fused = torch.zeros((len(graph.texts), candidate.d_model))

    for mode in ("no_new_relations", "no_method_returns", "no_member_reads"):
        delta, stats = candidate.correction_chain(graph, fused, mode, return_metadata=True)
        assert stats == {"contexts": 0, "pairs": 0}
        assert torch.equal(delta, torch.tensor(0.0))
