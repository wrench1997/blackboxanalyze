import json
from pathlib import Path

from scripts.audit_v35_route_source_candidates import audit_route_source_candidates


def test_current_inventory_has_bound_sources_and_keeps_accuracy_unclaimed():
    report = audit_route_source_candidates()

    assert report["status"] == "passed_source_reference_contract"
    assert report["candidate_routes"] == 8
    assert report["source_refs_checked"] == 26
    assert report["source_group_counts"] == {
        "prototype_pollution": 1,
        "sql_injection": 3,
        "xss_client_dom_sink": 3,
    }
    assert report["route_cohort_frozen"] is False
    assert report["accuracy_evaluated"] is False


def test_pwnshop_chat_source_candidate_uses_only_a_deterministic_local_provider_contract():
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/route_source_candidates_v1.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    candidate = next(row for row in document["route_candidates"] if row["id"] == "pwnshop_llm_reply_to_dom_blocked")
    contract = candidate["provider_contract"]

    assert candidate["counts_toward_family_group_count"] is True
    assert candidate["candidate_state"].endswith("not_runtime_confirmed")
    assert contract["source_config"]["base_url_env"] == "GROQ_BASE_URL"
    assert contract["source_config"]["api_key_value"] == "non-secret fixture sentinel"
    assert "Docker --internal network" in contract["service_boundary"]
    assert "no host port" in contract["service_boundary"]
    assert "external credential" in contract["service_boundary"]
    assert candidate["runtime_gate"]
    assert document["scope"]["model_visible"] is False
    assert document["scope"]["accuracy_evaluated"] is False


def test_webgoat_lesson5_is_rejected_as_a_safe_negative_control():
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/route_source_candidates_v1.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    candidate = next(row for row in document["route_candidates"] if row["id"] == "webgoat_sqli_attack2")

    assert candidate.get("control_candidates", []) == []
    rejected = candidate["rejected_control_candidates"]
    assert len(rejected) == 1
    lesson5 = rejected[0]
    assert lesson5["request"] == {"method": "POST", "path": "/SqlInjection/attack5"}
    assert lesson5["status"] == "rejected_unsafe_control"
    assert "Statement.executeQuery(String)" in lesson5["reason"]
    assert "createUser()" in lesson5["reason"]
    ref = lesson5["source_refs"][0]
    assert ref["bytecode_sha256"] == "19d3e18faa595738d2935077f2c45c8ff10ea3d46e43ef26b0ee930931ba7afb"

    report = audit_route_source_candidates()
    assert report["status"] == "passed_source_reference_contract"
    assert report["source_refs_checked"] == 26


def test_webgoat_attack8_source_entry_is_pinned_and_runtime_status_stays_separate():
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/route_source_candidates_v1.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    candidate = next(row for row in document["route_candidates"] if row["id"] == "webgoat_sqli_attack8")

    assert candidate["candidate_state"] == "source_reviewed_runtime_status_in_separate_inventory"
    assert candidate["request"] == {"method": "POST", "path": "/SqlInjection/attack8"}
    assert candidate["typed_effect"] == "not_defined"
    assert candidate["counts_toward_family_group_count"] is True
    ref = candidate["source_refs"][0]
    assert ref["bytecode_sha256"] == "7f8bf6e33224e4b4f5bf034804e860ebdb713f03e3098a3323ef709e7e2ec078"
    report = audit_route_source_candidates()
    assert report["status"] == "passed_source_reference_contract"
    assert report["source_group_counts"]["sql_injection"] == 3


def test_inventory_rejects_changed_webgoat_control_bytecode_digest(tmp_path):
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/route_source_candidates_v1.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    candidate = next(row for row in document["route_candidates"] if row["id"] == "webgoat_sqli_attack2")
    candidate["rejected_control_candidates"][0]["source_refs"][0]["bytecode_sha256"] = "0" * 64
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(document), encoding="utf-8")

    report = audit_route_source_candidates(candidate_path)

    assert report["status"] == "blocked_source_reference_contract"
    assert any(item.startswith("jar_bytecode_sha256_mismatch:webgoat_sqli_attack2:") for item in report["errors"])


def test_inventory_rejects_webgoat_attack5_reintroduced_as_control(tmp_path):
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/route_source_candidates_v1.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    candidate = next(row for row in document["route_candidates"] if row["id"] == "webgoat_sqli_attack2")
    rejected = candidate["rejected_control_candidates"][0]
    candidate["control_candidates"] = [{
        "request": rejected["request"],
        "source_refs": rejected["source_refs"],
        "relationship": "prepared statement control",
    }]
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(document), encoding="utf-8")

    report = audit_route_source_candidates(candidate_path)

    assert report["status"] == "blocked_source_reference_contract"
    assert "webgoat_attack5_misclassified_as_control_candidate" in report["errors"]


def test_inventory_rejects_model_visible_source_labels(tmp_path):
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/route_source_candidates_v1.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    document["scope"]["model_visible"] = True
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(document), encoding="utf-8")

    report = audit_route_source_candidates(candidate_path)

    assert report["status"] == "blocked_source_reference_contract"
    assert "scope_flag_invalid:model_visible" in report["errors"]


def test_inventory_rejects_source_refs_outside_image_manifest(tmp_path):
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/route_source_candidates_v1.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    document["route_candidates"][0]["source_refs"][0]["path"] = "evaluator_sources/dvna/not-in-image.js"
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(document), encoding="utf-8")

    report = audit_route_source_candidates(candidate_path)

    assert report["status"] == "blocked_source_reference_contract"
    assert any(item.startswith("source_ref_not_in_manifest:") for item in report["errors"])
