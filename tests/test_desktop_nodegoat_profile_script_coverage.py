from __future__ import annotations

from scripts.diagnose_desktop_nodegoat_profile_script_coverage import (
    _cpg_gap_diagnostics, _cpg_known_gap_counts, _cpg_lexical_coverage_counts, _script_inventory,
)


class _Page:
    def evaluate(self, _script):
        return [
            {"src": "http://127.0.0.1:39001/assets/app.js", "inline_nonempty": False, "inline_bytes": 0},
            {"src": "https://cdn.invalid/vendor.js", "inline_nonempty": False, "inline_bytes": 0},
            {"src": "", "inline_nonempty": True, "inline_bytes": 12},
        ]


class _Response:
    status = 200

    def body(self):
        return b"local script"


class _Requester:
    def __init__(self):
        self.urls = []

    def get(self, url, *, timeout):
        self.urls.append((url, timeout))
        return _Response()


def test_script_inventory_keeps_external_source_unobserved_and_never_fetches_it():
    requester = _Requester()
    result = _script_inventory(_Page(), requester, "http://127.0.0.1:39001")

    assert requester.urls == [("http://127.0.0.1:39001/assets/app.js", 8_000)]
    assert result["script_element_count"] == 3
    assert result["helper_equivalent_included_count"] == 2
    assert result["helper_equivalent_omitted_count"] == 1
    assert result["reason_counts"]["external_origin_omitted"] == 1
    assert result["raw_script_sources_persisted"] is False
    assert result["raw_script_bodies_persisted"] is False
    assert "cdn.invalid" not in str(result)


def test_cpg_coverage_summary_does_not_promote_unavailable_scripts():
    result = _cpg_lexical_coverage_counts({"scripts": [
        {"cpg": {"status": "projected", "lexical_coverage": "complete"}},
        {"cpg": {"status": "projected", "lexical_coverage": "partial"}},
        {"cpg": {"status": "unavailable", "reason": "timeout"}},
    ]})

    assert result == {"complete": 1, "not_projected": 1, "partial": 1}


def test_cpg_gap_summary_keeps_only_bounded_gap_categories():
    result = _cpg_known_gap_counts({"scripts": [
        {"cpg": {"status": "projected", "known_gaps": ["unowned_lexical_regions"]}},
        {"cpg": {"status": "projected", "known_gaps": ["unsafe-secret-value"]}},
        {"cpg": {"status": "unavailable", "reason": "not persisted here"}},
    ]})

    assert result == {"cpg_unavailable": 1, "unowned_lexical_regions": 1,
        "unknown_gap_class": 1}
    assert "unsafe-secret-value" not in str(result)


def test_cpg_gap_diagnostic_records_only_offsets_and_syntax_kinds():
    capture = {"scripts": [{"source": "privateA ? privateB : 'secret';"}]}
    analysis = {"scripts": [{"cpg": {"status": "projected", "lexical_coverage": "partial"}}]}
    result = _cpg_gap_diagnostics(capture, analysis)
    assert result and result[0]["script_index"] == 1
    assert result[0]["byte_length"] == len(capture["scripts"][0]["source"].encode())
    serialized = str(result)
    assert "privateName" not in serialized and "secret" not in serialized
    assert "start_byte" in serialized and "syntax_path" in serialized
    assert result[0]["unowned_terminal_count"] == 2
    assert all(item["syntax_path"] for item in result[0]["unowned_terminal_preview"])
