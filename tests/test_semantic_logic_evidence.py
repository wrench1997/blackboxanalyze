"""Regression tests for evidence-first logic diagnosis.

These tests deliberately use matched source variants.  No diff coordinates are
passed to the analyzer, so a passing result demonstrates a semantic path and
contract comparison rather than proximity-to-change-line ranking.
"""

from __future__ import annotations

from app.cpg_engine.javascript_package import JavaScriptPackageGraph
from app.cpg_engine.semantic_logic_evidence import (
    EvidenceCompleteness,
    LogicVerdict,
    SemanticLogicEvidenceAnalyzer,
)
from app.cpg_engine.library_contract_solver import LibraryContractSolver


def _package(code: str, *, name: str = "evidence-fixture") -> JavaScriptPackageGraph:
    return JavaScriptPackageGraph.build_from_files({
        "package.json": '{"name":"%s","main":"index.js"}' % name,
        "index.js": code,
    })


def _one(report, contract_id: str):
    matches = [item for item in report.diagnoses if item.contract_id == contract_id]
    assert len(matches) == 1
    return matches[0]


def test_object_merge_uses_directed_cpg_evidence_not_changed_line_proximity() -> None:
    vulnerable = _package(
        """export function merge(target, source) {
  for (const key of Object.keys(source)) {
    target[key] = source[key];
  }
  return target;
}
"""
    )
    result = _one(vulnerable.analyze_logic_evidence(), "LIB-CONTRACT-008")

    assert result.verdict == LogicVerdict.CANDIDATE_VIOLATION
    assert result.facts["computed_key"] is True
    assert result.facts["dominating_complete_filter"] is False
    assert result.behavior_oracle_status == "not_run"
    assert any(pointer.ast_type == "assignment_expression" for pointer in result.source_pointers)
    assert any(relation.relation == "DFG" for relation in result.relations)
    assert all(pointer.start_byte >= 0 for pointer in result.source_pointers)


def test_object_merge_fixed_variant_is_not_called_proved_safe() -> None:
    fixed = _package(
        """export function merge(target, source) {
  for (const key of Object.keys(source)) {
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') continue;
    target[key] = source[key];
  }
  return target;
}
"""
    )
    result = _one(fixed.analyze_logic_evidence(), "LIB-CONTRACT-008")

    assert result.verdict == LogicVerdict.NO_VIOLATION_OBSERVED
    assert result.completeness == EvidenceCompleteness.COMPLETE
    assert result.facts["dominating_complete_filter"] is True
    assert result.missing_evidence == []


def test_validation_vs_use_compares_the_value_checked_with_the_value_consumed() -> None:
    vulnerable = _package(
        """import fs from 'fs';
export function read(raw) {
  const decoded = decodeURIComponent(raw);
  if (raw.includes('..')) throw new Error('bad');
  return fs.readFileSync(decoded);
}
"""
    )
    fixed = _package(
        """import fs from 'fs';
export function read(raw) {
  const decoded = decodeURIComponent(raw);
  if (decoded.includes('..')) throw new Error('bad');
  return fs.readFileSync(decoded);
}
"""
    )

    bad = _one(vulnerable.analyze_logic_evidence(), "LIB-CONTRACT-001")
    good = _one(fixed.analyze_logic_evidence(), "LIB-CONTRACT-001")
    assert bad.verdict == LogicVerdict.CANDIDATE_VIOLATION
    assert bad.facts["guard_binds_to_used_value"] is False
    assert good.verdict == LogicVerdict.NO_VIOLATION_OBSERVED
    assert good.facts["guard_binds_to_used_value"] is True
    assert bad.evidence_hash != good.evidence_hash


def test_cache_identity_requires_security_parameter_to_reach_key_definition() -> None:
    vulnerable = _package(
        """const cache = new Map();
export function fetch(url, user) {
  const key = url;
  if (cache.has(key)) return cache.get(key);
  const data = load(url, user);
  cache.set(key, data);
  return data;
}
"""
    )
    fixed = _package(
        """const cache = new Map();
export function fetch(url, user) {
  const key = url + ':' + user;
  if (cache.has(key)) return cache.get(key);
  const data = load(url, user);
  cache.set(key, data);
  return data;
}
"""
    )
    bad = _one(vulnerable.analyze_logic_evidence(), "LIB-CONTRACT-006")
    good = _one(fixed.analyze_logic_evidence(), "LIB-CONTRACT-006")
    assert bad.verdict == LogicVerdict.CANDIDATE_VIOLATION
    assert bad.facts["key_binding_complete"] is False
    assert good.verdict == LogicVerdict.NO_VIOLATION_OBSERVED
    assert good.facts["key_binding_complete"] is True


def test_model_projection_has_no_source_coordinates_or_verdict() -> None:
    report = SemanticLogicEvidenceAnalyzer.analyze_files({
        "package.json": '{"name":"projection-fixture","main":"index.js"}',
        "index.js": "export function merge(target, source) { for (const key of Object.keys(source)) target[key] = source[key]; }",
    })
    assert report.diagnoses
    projection = report.diagnoses[0].model_projection()
    assert "verdict" not in projection
    assert "source_pointers" not in projection
    assert "file_path" not in str(projection)
    assert "start_line" not in str(projection)
    assert "target[key] = source[key]" not in str(projection)


def test_opaque_dynamic_module_semantics_are_insufficient_not_positive() -> None:
    package = _package(
        """export function load(name) {
  return import(`./plugins/${name}.js`);
}
""",
        name="dynamic-fixture",
    )
    report = package.analyze_logic_evidence()
    assert report.opaque_constructs
    assert all(item.verdict != LogicVerdict.CANDIDATE_VIOLATION for item in report.diagnoses)


def test_legacy_solver_exposes_evidence_first_path_explicitly() -> None:
    package = _package(
        """export function merge(target, source) {
  for (const key of Object.keys(source)) target[key] = source[key];
  return target;
}
"""
    )
    report = LibraryContractSolver.solve_source_evidence(package)
    assert report.schema_version == "semantic-logic-evidence-v1"
    assert any(item.contract_id == "LIB-CONTRACT-008" for item in report.diagnoses)


def test_cross_file_evidence_retains_call_and_parameter_binding_edges() -> None:
    package = JavaScriptPackageGraph.build_from_files({
        "package.json": '{"name":"cross-evidence","main":"index.js"}',
        "index.js": "import { merge } from './merge.js'; export function api(target, source) { return merge(target, source); }",
        "merge.js": "export function merge(target, source) { for (const key of Object.keys(source)) target[key] = source[key]; return target; }",
    })
    result = _one(package.analyze_logic_evidence(), "LIB-CONTRACT-008")

    assert {pointer.file_path for pointer in result.source_pointers} == {"index.js", "merge.js"}
    assert "CALL" in {relation.relation for relation in result.relations}
    assert "PARAM_IN" in {relation.relation for relation in result.relations}
