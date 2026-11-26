from __future__ import annotations

from scripts import collect_desktop_xssmaze_evaluator_catalog as collector


def _document() -> dict:
    return {
        "total": 2,
        "endpoints": [
            {
                "name": "positive-case",
                "url": "/basic/level1/?query=marker",
                "method": "GET",
                "params": ["query"],
                "vuln": {
                    "class": "reflected-html",
                    "reach": "server",
                    "delivery": ["query"],
                    "sources": [],
                    "sinks": [],
                    "exploitable": True,
                    "note": "do not persist",
                },
                "desc": "ignored source content",
            },
            {
                "name": "control-case",
                "url": "/control/level2/",
                "method": "POST",
                "params": ["body"],
                "vuln": {
                    "class": "non-xss-control",
                    "reach": "server",
                    "delivery": ["body"],
                    "sources": ["request.body"],
                    "sinks": ["textContent"],
                    "exploitable": False,
                },
            },
        ],
    }


def test_projection_keeps_evaluator_labels_but_drops_names_urls_notes_and_descriptions():
    projected = collector.project_catalog(_document())
    assert projected["case_count"] == 2
    assert projected["server_get_post_case_count"] == 2
    assert projected["counts"]["target_catalog_exploitable"] == {"false": 1, "true": 1}
    rendered = str(projected)
    for secret in ("positive-case", "/basic/level1", "marker", "do not persist", "ignored source content"):
        assert secret not in rendered
    assert {row["method"] for row in projected["evaluator_cases"]} == {"GET", "POST"}


def test_projection_accepts_pinned_source_map_shape_without_total_field():
    document = _document()
    document.pop("total")
    assert collector.project_catalog(document)["case_count"] == 2


def test_projection_rejects_answer_key_join_or_unexpected_material():
    document = _document()
    document["endpoints"][0]["solution"] = {"payload": "must never be retained"}
    try:
        collector.project_catalog(document)
    except collector.CatalogContractError as exc:
        assert str(exc) == "answer_material_or_invalid_endpoint"
    else:
        raise AssertionError("answer key material must fail closed")


def test_projection_rejects_external_routes_and_invalid_label_text():
    document = _document()
    document["endpoints"][0]["url"] = "https://example.invalid/"
    try:
        collector.project_catalog(document)
    except collector.CatalogContractError as exc:
        assert str(exc) == "external_catalog_route_rejected"
    else:
        raise AssertionError("external route must fail closed")

    document = _document()
    document["endpoints"][0]["vuln"]["class"] = "<script>untrusted</script>"
    try:
        collector.project_catalog(document)
    except collector.CatalogContractError as exc:
        assert str(exc) == "endpoint_label_contract_invalid"
    else:
        raise AssertionError("unbounded catalog labels must fail closed")


def test_opt_in_gate_runs_before_docker(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_XSSMAZE_CATALOG", raising=False)

    def forbidden_docker_call(*_args, **_kwargs):
        raise AssertionError("explicit opt-in gate must run before Docker access")

    monkeypatch.setattr(collector, "_docker", forbidden_docker_call)
    report = collector.collect_catalog()
    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["training_allowed"] is False
    assert report["model_forwards"] == 0
