from scripts.build_v35_runtime_execution_inventory import build_inventory


def test_v35_runtime_inventory_keeps_fixture_contrasts_separate_from_accuracy():
    report = build_inventory()

    assert report["status"] == "partial_runtime_contrasts_only"
    assert report["source_candidate_count"] == 8
    assert report["runtime_contrast_route_count"] == 6
    assert report["family_counts"]["sql_injection"] == {
        "source_candidates": 4,
        "eligible_source_candidates": 3,
        "matched_contrast_routes": 3,
    }
    assert report["family_counts"]["xss_client_dom_sink"] == {
        "source_candidates": 3,
        "eligible_source_candidates": 3,
        "matched_contrast_routes": 2,
    }
    assert report["family_counts"]["prototype_pollution"] == {
        "source_candidates": 1,
        "eligible_source_candidates": 1,
        "matched_contrast_routes": 1,
    }
    assert report["matched_implementation_counts"] == {
        "prototype_pollution": 1,
        "sql_injection": 3,
        "xss_client_dom_sink": 2,
    }
    assert report["rejected_source_controls"] == [{
        "source_route_id": "webgoat_sqli_attack2",
        "request": {"method": "POST", "path": "/SqlInjection/attack5"},
        "status": "rejected_unsafe_control",
        "reason": "Lesson 5 is not a clean negative: completed(String) runs createUser() then injectableQuery(String), which still calls Statement.executeQuery(String); PreparedStatement calls belong to setup/checkSolution, not the submitted-query path.",
        "source_refs": [{
            "path": "evaluator_sources/webgoat/webgoat.jar",
            "jar_entry": "BOOT-INF/classes/org/owasp/webgoat/lessons/sqlinjection/introduction/SqlInjectionLesson5.class",
            "bytecode_sha256": "19d3e18faa595738d2935077f2c45c8ff10ea3d46e43ef26b0ee930931ba7afb",
        }],
    }]
    pwnshop_xss = next(row for row in report["execution_routes"] if row["source_route_id"] == "pwnshop_llm_reply_to_dom_blocked")
    assert pwnshop_xss["lane_observations"]["candidate"]["typed_dom_execution_observed"] is True
    assert pwnshop_xss["lane_observations"]["reference"]["typed_dom_execution_observed"] is False
    assert pwnshop_xss["lane_observations"]["hard_negative"]["typed_dom_execution_observed"] is False
    dvna_xss = next(row for row in report["execution_routes"] if row["source_route_id"] == "dvna_stored_user_fields_to_dom")
    assert dvna_xss["lane_observations"]["candidate"]["typed_dom_execution_observed"] is True
    assert dvna_xss["lane_observations"]["reference"]["typed_dom_execution_observed"] is False
    assert dvna_xss["lane_observations"]["hard_negative"]["typed_dom_execution_observed"] is False
    assert dvna_xss["lane_observations"]["hard_negative"]["visible_value_text_observed"] is True
    pp = next(row for row in report["execution_routes"] if row["source_route_id"] == "pwnshop_search_filter_merge")
    assert pp["status"] == "matched_candidate_reference_hard_negative_contrast_only"
    assert pp["lane_observations"]["candidate"]["candidate_effect"] is True
    assert pp["lane_observations"]["reference"]["clean_effect"] is True
    assert pp["lane_observations"]["hard_negative"]["clean_effect"] is True
    assert pp["lane_observations"]["hard_negative"]["after_marker_persisted"] is False
    assert report["non_evaluable_source_candidates"][0]["source_route_id"] == "webgoat_sqli_attack2"
    assert report["non_evaluable_source_candidates"][0]["status"] == "excluded_from_generic_sqli_eval"
    webgoat = next(row for row in report["execution_routes"] if row["source_route_id"] == "webgoat_sqli_attack8")
    assert webgoat["status"] == "matched_candidate_reference_hard_negative_contrast_only"
    assert webgoat["lane_observations"]["candidate"] == {
        "http_status": 200,
        "result_rows": 5,
        "typed_effect": "multiple_employee_rows",
        "confirmed_positive": True,
    }
    assert webgoat["lane_observations"]["reference"]["result_rows"] == 0
    assert webgoat["lane_observations"]["negative"]["result_rows"] == 0
    assert webgoat["lane_observations"]["negative"]["confirmed_positive"] is False
    assert report["route_cohort_frozen"] is False
    assert report["model_forwards"] == 0
    assert report["accuracy_evaluated"] is False
    assert report["vulnerability_claim_allowed"] is False
