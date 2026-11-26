from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "research" / "website_hybrid_plan_execution_v1"
V21 = PLAN / "relation_consumer_v21"
V32 = PLAN / "whole_goal_value_conditioned_v32"
V33_TRAIN = PLAN / "whole_goal_value_conditioned_v33_train"
V34_2 = PLAN / "whole_goal_value_selected_v34_2"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


paths = _load("bba_v34_2_test_paths", V34_2 / "value_paths.py")
builder = _load("bba_v34_2_test_graph", V34_2 / "graph.py")
model_module = _load("bba_v34_2_test_model", V34_2 / "model.py")
source_module = _load("bba_v21_test_sources", V21 / "sources.py")

from app.audit_entry_occurrence_model import model_projection
def graph_for(source: str):
    return model_projection(builder.build({"input.js": source}))


def source_for(ref: str) -> str:
    return source_module.case_source(ref)


def test_returned_member_through_const_alias_joins_same_instance_field_write():
    graph = graph_for(source_for("train_third_dom:candidate"))
    overlay = graph.projection_stats["return_member_path_overlay"]

    assert overlay["schema"] == paths.SCHEMA
    assert len(overlay["paths"]) == 1
    path = overlay["paths"][0]
    assert path["resolution"] == "single_direct_return_via_const_alias_to_instance_field"
    assert path["returned_member_read_occurrence"] == 83
    assert path["instance_field_read_occurrence"] == 79
    assert path["selected_write_call"] == 101
    assert path["runtime_identity_proved"] is False
    assert path["runtime_execution_proved"] is False
    assert len(paths.selected_value_contexts(graph)) == 1


def test_wrong_receiver_is_not_joined_and_overwrite_selects_latest_matching_field():
    wrong = graph_for(source_for("train_third_dom:wrong_receiver"))
    assert wrong.projection_stats["return_member_path_overlay"]["paths"]
    assert paths.selected_value_contexts(wrong) == []

    overwritten = graph_for(source_for("train_third_dom:overwritten"))
    selected = paths.selected_value_contexts(overwritten)
    assert len(selected) == 1
    assert selected[0]["write_call"] == 110
    assert selected[0]["consumer_call"] == 123


def test_matching_is_by_field_not_only_receiver():
    source = (
        "class Box{constructor(seed){this.slot=seed;}put(v){this.slot=v;}"
        "read(){const value=this.other;return value.value;}}"
        "const box=new Box({value:'neutral'});box.put({value:'candidate'});"
        "function use(){return box.read();}const result=use();"
    )
    graph = graph_for(source)
    overlay = graph.projection_stats["return_member_path_overlay"]
    assert len(overlay["paths"]) == 1
    assert overlay["paths"][0]["selected_write_call"] is None
    assert overlay["rejections"]["no_prior_same_receiver_class_field_write"] == 1
    assert paths.selected_value_contexts(graph) == []


def test_mutable_alias_and_non_const_alias_fail_closed():
    mutable = (
        "class Box{constructor(seed){this.slot=seed;}put(v){this.slot=v;}"
        "read(){let value=this.slot;value={value:'changed'};return value.value;}}"
        "const box=new Box({value:'neutral'});box.put({value:'candidate'});"
        "function use(){return box.read();}const result=use();"
    )
    graph = graph_for(mutable)
    assert graph.projection_stats["return_member_path_overlay"]["paths"] == []
    assert paths.selected_value_contexts(graph) == []


def _models_with_shared_weights():
    torch.manual_seed(3421)
    config = {"d_model": 64, "window": 128, "microbatch": 8, "dropout": 0.0}
    parent = model_module._V34_1.ReturnReadModel(**config).eval()
    candidate = model_module.ReturnReadModel(**config).eval()
    candidate.load_state_dict(parent.state_dict(), strict=True)
    with torch.no_grad():
        for model in (parent, candidate):
            model.chain_readout[-1].weight.zero_()
            model.chain_readout[-1].bias.fill_(0.25)
    return parent, candidate


def test_new_path_activates_candidate_and_ablation_keeps_exact_zero_fallback():
    source = source_for("train_third_dom:candidate")
    graph = graph_for(source)
    base_graph = model_module._V33.validate.__globals__["build"]({"input.js": source})
    base_graph = model_projection(base_graph)
    parent, candidate = _models_with_shared_weights()
    fused = torch.zeros((len(graph.texts), candidate.d_model))

    old_delta, old_stats = parent.correction_chain(base_graph, fused, return_metadata=True)
    new_delta, new_stats = candidate.correction_chain(graph, fused, return_metadata=True)

    assert old_stats == {"contexts": 0, "pairs": 0}
    assert torch.equal(old_delta, torch.tensor(0.0))
    assert new_stats["contexts"] == 1
    assert new_stats["pairs"] == 1
    assert new_stats["return_member_path_contexts"] == 1
    assert torch.equal(new_delta, torch.tensor(0.25))

    for mode in ("no_new_relations", "no_method_returns", "no_member_reads"):
        delta, stats = candidate.correction_chain(graph, fused, mode, return_metadata=True)
        assert stats["pairs"] == 0
        assert torch.equal(delta, torch.tensor(0.0))


def test_train_role_paths_preserve_receiver_and_transport_axes():
    refs = (
        "train_third_dom:candidate",
        "train_first_json:hard_constant",
        "train_middle_form:repaired",
        "train_third_dom:overwritten",
        "train_third_dom:wrong_receiver",
    )
    seen = []
    for ref in refs:
        graph = graph_for(source_for(ref))
        overlay = graph.projection_stats["return_member_path_overlay"]
        selected = paths.selected_value_contexts(graph)
        seen.append((ref.split(":")[-1], bool(overlay["paths"]), bool(selected)))
    assert seen == [
        ("candidate", True, True),
        ("hard_constant", True, True),
        ("repaired", True, True),
        ("overwritten", True, True),
        ("wrong_receiver", True, False),
    ]
