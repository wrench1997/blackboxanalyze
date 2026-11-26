"""Task-scoped, de-identified projection of repository analysis evidence.

This is a read-only projection. It does not associate a repository with a
deployed service, grant tool authority, or promote a static candidate.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import PurePosixPath
import re
import uuid

from . import repository_whitebox as whitebox
from . import repository_route_analysis as route_analysis

MAX_CANDIDATE_REFS = 32
MAX_QUERY_CANDIDATES = 8
MAX_QUERY_OFFSET = 192
MAX_ROUTE_CPG_ASSOCIATIONS = 64
MAX_BUSINESS_CPG_ASSOCIATIONS = 64
MAX_BUSINESS_COORDINATE_MATCHES = 128
MAX_FIXTURE_CPG_ASSOCIATIONS = 64
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_FAILURES = frozenset({
    "analysis_worker_timeout", "analysis_worker_unavailable",
    "analysis_worker_failed", "analysis_worker_invalid_receipt",
})


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def _canonical_uuid(value):
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except (ValueError, AttributeError):
        return False


def prove_latest_source_event_window(task, event_rows, *, window_limit):
    """Prove a contiguous task-event suffix reaches the requested revision.

    This is safe for the store's append-only revision==event-sequence contract.
    It proves that no newer source-selection event was omitted from the suffix;
    it does not prove that the whole task history is present when it exceeds the
    requested window.
    """
    if (not isinstance(task, Mapping) or not _canonical_uuid(task.get("id")) or
            type(task.get("revision")) is not int or task["revision"] < 0 or
            not isinstance(event_rows, (list, tuple)) or type(window_limit) is not int or
            window_limit < 1):
        return {"state": "unproven", "reason": "invalid_window_input",
            "event_window_complete": False, "latest_source_event_coverage_proven": False}
    task_id, revision = task["id"], task["revision"]
    if any(not isinstance(row, Mapping) or row.get("task_id") != task_id or
            type(row.get("sequence")) is not int or row["sequence"] < 1 for row in event_rows):
        return {"state": "unproven", "reason": "invalid_or_cross_task_event_row",
            "event_window_complete": False, "latest_source_event_coverage_proven": False}
    sequences = sorted(row["sequence"] for row in event_rows if row["sequence"] <= revision)
    expected_count = min(revision, window_limit)
    expected_start = revision - expected_count + 1 if expected_count else 1
    expected = list(range(expected_start, revision + 1))
    proven = sequences == expected
    complete = revision <= window_limit and proven
    return {"state": "proven" if proven else "unproven",
        "reason": None if proven else "event_sequence_gap_or_window_truncation",
        "event_window_complete": complete,
        "latest_source_event_coverage_proven": proven,
        "expected_event_count": expected_count,
        "observed_event_count": len(sequences)}


def _valid_binding(binding, task_id):
    if (not isinstance(binding, dict) or set(binding) != {
            "schema", "task_id", "selection_id", "files", "selection_sha256"} or
            binding["schema"] != "bba-repository-selection-v1" or
            binding["task_id"] != task_id or not _canonical_uuid(binding["selection_id"]) or
            not isinstance(binding["selection_sha256"], str) or
            not _HASH.fullmatch(binding["selection_sha256"])):
        return False
    files = binding["files"]
    if not isinstance(files, list) or not 1 <= len(files) <= whitebox.MAX_FILES:
        return False
    names, total = [], 0
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "sha256", "bytes"}:
            return False
        path, digest, size = item["path"], item["sha256"], item["bytes"]
        if (not isinstance(path, str) or not path or len(path) > 512 or
                "\\" in path or ":" in path or re.search(r"[\x00-\x1f\x7f]", path) or
                PurePosixPath(path).is_absolute() or PurePosixPath(path).suffix not in whitebox.EXTENSIONS or
                any(part in {"", ".", ".."} for part in path.split("/")) or
                not isinstance(digest, str) or not _HASH.fullmatch(digest) or
                type(size) is not int or not 0 <= size <= whitebox.MAX_FILE_BYTES):
            return False
        names.append(path)
        total += size
    if (names != sorted(names) or len({name.casefold() for name in names}) != len(names) or
            total > whitebox.MAX_TOTAL_BYTES):
        return False
    base = {key: binding[key] for key in ("schema", "task_id", "selection_id", "files")}
    try:
        return _digest(base) == binding["selection_sha256"]
    except (UnicodeError, TypeError, ValueError):
        return False


def _valid_source_authorization(value, task_id, binding):
    required_v1 = {
        "schema", "authorization_id", "task_id", "selection_id", "selection_sha256",
        "file_count", "confirmed", "scope", "source_retention", "confirmation_surface",
        "attestation",
    }
    required_v2 = required_v1 | {"repository_root_binding_sha256", "root_binding_basis"}
    if not isinstance(value, dict) or frozenset(value) not in {frozenset(required_v1), frozenset(required_v2)}:
        return False
    is_v2 = value.get("schema") == "bba-repository-source-authorization-v2"
    if (is_v2 != (set(value) == required_v2) or
        value.get("schema") not in {"bba-repository-source-authorization-v1",
                                    "bba-repository-source-authorization-v2"}):
        return False
    common_valid = (
        _canonical_uuid(value.get("authorization_id")) and
        value.get("task_id") == task_id == binding.get("task_id") and
        value.get("selection_id") == binding.get("selection_id") and
        value.get("selection_sha256") == binding.get("selection_sha256") and
        type(value.get("file_count")) is int and value["file_count"] == len(binding["files"]) and
        value.get("confirmed") is True and value.get("scope") == "local_static_analysis" and
        value.get("source_retention") == "transient_worker_only" and
        value.get("confirmation_surface") == "native_main_dialog" and
        value.get("attestation") == "desktop_confirmation_claim_not_cryptographic"
    )
    if not common_valid:
        return False
    if not is_v2:
        return True
    return (isinstance(value.get("repository_root_binding_sha256"), str) and
            _HASH.fullmatch(value["repository_root_binding_sha256"]) is not None and
            value.get("root_binding_basis") == "native_explicit_directory_selection")


def _candidate_refs(task_id, binding, sequence, payload):
    file_refs = {item["path"]: _digest([task_id, binding["selection_sha256"], item["path"], item["sha256"]])
                 for item in binding["files"]}
    candidates_by_kind = {"taint_path": [], "logic_rule": []}
    for kind, key in (("taint_path", "taint_paths"), ("logic_rule", "logic_candidates")):
        for index, item in enumerate(payload[key]):
            source = item["source_file"] if kind == "taint_path" else item["entry_file"]
            sink = item["sink_file"]
            if kind == "taint_path":
                evidence_state = item["evidence_state"]
                evidence_ref = item["evidence_hash"]
                ordered_dataflow = ("ordered_directed_cpg_path" if item["evidence_kind"] == "ordered_cpg_path"
                                    else "not_proven")
                guard_coverage = item["guard_coverage"]
            else:
                evidence_state = "incomplete"
                evidence_ref = _digest([task_id, binding["selection_sha256"], sequence, kind, index, item])
                ordered_dataflow = "not_proven"
                guard_coverage = "not_evaluated"
            candidate = {
                "candidate_ref": _digest([task_id, binding["selection_sha256"], sequence, kind, index, item]),
                "snapshot_binding": {"task_id": task_id,
                    "selection_sha256": binding["selection_sha256"],
                    "source_event_sequence": sequence},
                "kind": kind, "classification": "static_candidate",
                "origin_semantics": "unverified_heuristic", "evidence_state": evidence_state,
                "evidence_ref": evidence_ref, "ordered_dataflow": ordered_dataflow,
                "guard_coverage": guard_coverage,
                "source_file_ref": file_refs[source], "sink_file_ref": file_refs[sink],
                "source_line": (item["source_line"] or None) if kind == "taint_path" else None,
                "sink_line": (item["sink_line"] or None) if kind == "taint_path" else None,
                "source_scope_depth": (item["path_nodes"][0]["scope_depth"]
                    if kind == "taint_path" and item["evidence_kind"] == "ordered_cpg_path" else None),
                "sink_scope_depth": (item["path_nodes"][-1]["scope_depth"]
                    if kind == "taint_path" and item["evidence_kind"] == "ordered_cpg_path" else None),
            }
            if (kind == "taint_path" and payload.get("schema") == "bba-repository-whitebox-candidate-v4" and
                    item["evidence_kind"] == "ordered_cpg_path"):
                guards = item["guard_relations"]
                relation_counts = {name: sum(row["path_definition_relation"] == value for row in guards)
                    for name, value in (("shared_definition", "shared_path_definition"),
                        ("no_shared_definition", "no_shared_path_definition"), ("unknown", "unknown"))}
                candidate["guard_structure"] = {
                    "reported_relation_count": len(guards),
                    "predicate_shapes": sorted({row["predicate_shape"] for row in guards}),
                    "path_definition_relations": relation_counts,
                    "relations_truncated": "guard_relations_truncated" in item["missing_evidence"],
                    "mitigation_assessment": "not_evaluated",
                }
            candidates_by_kind[kind].append(candidate)
    business_evidence = payload.get("business_contract_evidence")
    if isinstance(business_evidence, dict):
        candidates_by_kind["business_contract"] = []
        for index, item in enumerate(business_evidence["candidates"]):
            spans = item["evidence_spans"]
            evidence_span_refs = [{"file_ref": span["file_ref"],
                                   "start_line": span["start_line"],
                                   "end_line": span["end_line"]} for span in spans]
            candidates_by_kind["business_contract"].append({
                "candidate_ref": _digest([task_id, binding["selection_sha256"], sequence,
                    "business_contract", index, item]),
                "snapshot_binding": {"task_id": task_id,
                    "selection_sha256": binding["selection_sha256"],
                    "source_event_sequence": sequence},
                "kind": "business_contract", "classification": "static_candidate",
                "origin_semantics": "unverified_static_contract_engine",
                "evidence_state": "incomplete", "evidence_ref": item["evidence_hash"],
                "ordered_dataflow": "not_proven", "guard_coverage": "not_evaluated",
                "coordinate_binding": "unordered_evidence_span_set",
                "evidence_span_refs": evidence_span_refs,
            })
    candidates = []
    for index in range(max(map(len, candidates_by_kind.values()), default=0)):
        for kind in candidates_by_kind:
            if index < len(candidates_by_kind[kind]):
                candidates.append(candidates_by_kind[kind][index])
    return candidates


def project_route_candidate_scope_associations(repository_evidence):
    """Link route handlers to CPG endpoints by exact snapshot file and lexical scope.

    This is only a source-coordinate adapter. It does not establish that a route
    was registered at runtime, that the CPG path is reachable from an HTTP
    request, or that the candidate is exploitable.
    """
    base = {
        "schema": "bba-route-cpg-scope-association-v1",
        "state": "not_established",
        "basis": "same_snapshot_file_ref_line_range_and_top_level_scope_depth",
        "relation": "handler_scope_contains_cpg_endpoint",
        "candidate_ref_count": 0,
        "route_ref_count": 0,
        "association_count": 0,
        "associations_omitted": 0,
        "association_output_truncated": False,
        "associations": [],
        "candidate_lookup_truncated": False,
        "route_inventory_truncated": False,
        "runtime_reachability": "not_established",
        "finding_authority": False,
        "execution_authority": False,
    }
    if not isinstance(repository_evidence, Mapping) or repository_evidence.get("state") != "static_candidates":
        return {**base, "reason": "static_source_candidates_unavailable"}
    route_inventory = repository_evidence.get("route_inventory")
    candidates = repository_evidence.get("candidate_refs")
    if (not isinstance(route_inventory, Mapping) or
            route_inventory.get("schema") != route_analysis.SCHEMA or
            not isinstance(route_inventory.get("routes"), list) or
            not isinstance(candidates, list)):
        return {**base, "state": "incomplete", "reason": "route_or_candidate_projection_invalid"}

    links = []
    direct_routes = 0
    for route in route_inventory["routes"]:
        if (not isinstance(route, Mapping) or route.get("state") != "static_candidate" or
                route.get("registration_state") != "direct_fastapi_app_decorator" or
                not _HASH.fullmatch(str(route.get("route_ref", ""))) or
                not _HASH.fullmatch(str(route.get("handler_ref", "")))):
            continue
        direct_routes += 1
        file_ref = route.get("cpg_file_ref")
        start_line, end_line = route.get("handler_line"), route.get("handler_end_line")
        if (not _HASH.fullmatch(str(file_ref or "")) or type(start_line) is not int or
                type(end_line) is not int or start_line < 1 or end_line < start_line):
            continue
        for candidate in candidates:
            if (not isinstance(candidate, Mapping) or candidate.get("kind") != "taint_path" or
                    candidate.get("ordered_dataflow") != "ordered_directed_cpg_path" or
                    not _HASH.fullmatch(str(candidate.get("candidate_ref", "")))):
                continue
            site_roles = []
            for role, file_field, line_field, depth_field in (
                    ("source_endpoint", "source_file_ref", "source_line", "source_scope_depth"),
                    ("sink_endpoint", "sink_file_ref", "sink_line", "sink_scope_depth")):
                line = candidate.get(line_field)
                if (candidate.get(file_field) == file_ref and type(line) is int and
                        start_line <= line <= end_line and candidate.get(depth_field) == 1):
                    site_roles.append(role)
            if site_roles:
                links.append({
                    "route_ref": route["route_ref"],
                    "handler_ref": route["handler_ref"],
                    "candidate_ref": candidate["candidate_ref"],
                    "candidate_kind": candidate["kind"],
                    "evidence_state": candidate.get("evidence_state"),
                    "site_roles": site_roles,
                    "relation": "handler_scope_contains_cpg_endpoint",
                    "scope_basis": "same_snapshot_file_ref_line_range_and_top_level_scope_depth",
                    "runtime_reachability": "not_established",
                })
    links.sort(key=lambda row: (row["route_ref"], row["candidate_ref"], row["site_roles"]))
    omitted_candidate_refs = repository_evidence.get("candidate_refs_omitted")
    omitted_candidates = repository_evidence.get("analysis_candidates_omitted")
    omitted_routes = route_inventory.get("routes_omitted")
    truncated_candidates = (type(omitted_candidate_refs) is not int or omitted_candidate_refs > 0 or
        type(omitted_candidates) is not int or omitted_candidates > 0)
    truncated_routes = type(omitted_routes) is not int or omitted_routes > 0
    association_output_truncated = len(links) > MAX_ROUTE_CPG_ASSOCIATIONS
    state = ("partial" if truncated_candidates or truncated_routes or association_output_truncated else
        "observed_scope_matches" if links else "no_match_in_scanned_references")
    return {
        **base,
        "state": state,
        "candidate_ref_count": len(candidates),
        "route_ref_count": direct_routes,
        "association_count": len(links),
        "associations_omitted": max(0, len(links) - MAX_ROUTE_CPG_ASSOCIATIONS),
        "association_output_truncated": association_output_truncated,
        "associations": links[:MAX_ROUTE_CPG_ASSOCIATIONS],
        "candidate_lookup_truncated": truncated_candidates,
        "route_inventory_truncated": truncated_routes,
    }


def project_business_contract_path_associations(repository_evidence):
    """Find exact coordinate overlaps without turning span sets into dataflow.

    Both sides must be references from the same projected source snapshot. The
    result is a coordinate relationship only: it does not validate the
    contract engine, establish ordering, or prove a business/security effect.
    """
    base = {
        "schema": "bba-business-contract-cpg-coordinate-association-v1",
        "state": "not_established",
        "relation": "SAME_SNAPSHOT_COORDINATE_OVERLAP",
        "basis": "same_selection_file_ref_and_endpoint_line_within_span",
        "business_contract_candidate_ref_count": 0,
        "path_candidate_ref_count": 0,
        "association_count": 0,
        "associations_omitted": 0,
        "associations": [],
        "candidate_lookup_truncated": False,
        "coordinate_matches_truncated": False,
        "semantic_dataflow_relation": "not_established",
        "runtime_reachability": "not_established",
        "independent_oracle": "not_evaluated",
        "finding_authority": False,
    }
    if (not isinstance(repository_evidence, Mapping) or
            repository_evidence.get("state") != "static_candidates"):
        return {**base, "reason": "static_source_candidates_unavailable"}
    if "business_contract_analysis" not in repository_evidence:
        return {**base, "state": "not_observed", "reason": "business_contract_evidence_not_projected"}
    if (repository_evidence.get("business_contract_analysis") !=
            "static_candidates_only_not_evaluated"):
        return {**base, "state": "incomplete", "reason": "business_contract_projection_invalid"}
    task_id = repository_evidence.get("task_id")
    revision = repository_evidence.get("task_revision")
    selection_sha256 = repository_evidence.get("selection_sha256")
    source_event_sequence = repository_evidence.get("source_event_sequence")
    if (not _canonical_uuid(task_id) or type(revision) is not int or revision < 0 or
            not isinstance(selection_sha256, str) or not _HASH.fullmatch(selection_sha256) or
            type(source_event_sequence) is not int or source_event_sequence < 1 or
            repository_evidence.get("latest_source_event_coverage") != "proven"):
        return {**base, "state": "incomplete", "reason": "snapshot_binding_missing"}
    candidates = repository_evidence.get("candidate_refs")
    if not isinstance(candidates, list):
        return {**base, "state": "incomplete", "reason": "candidate_projection_invalid"}

    contracts, paths = [], []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            return {**base, "state": "incomplete", "reason": "candidate_projection_invalid"}
        kind = candidate.get("kind")
        if kind == "business_contract":
            spans = candidate.get("evidence_span_refs")
            candidate_binding = candidate.get("snapshot_binding")
            if (not _HASH.fullmatch(str(candidate.get("candidate_ref", ""))) or
                    not _HASH.fullmatch(str(candidate.get("evidence_ref", ""))) or
                    not isinstance(candidate_binding, Mapping) or
                    candidate_binding.get("task_id") != task_id or
                    candidate_binding.get("selection_sha256") != selection_sha256 or
                    candidate_binding.get("source_event_sequence") != source_event_sequence or
                    candidate.get("coordinate_binding") != "unordered_evidence_span_set" or
                    not isinstance(spans, list)):
                return {**base, "state": "incomplete", "reason": "business_span_projection_invalid"}
            for span in spans:
                if (not isinstance(span, Mapping) or
                        not _HASH.fullmatch(str(span.get("file_ref", ""))) or
                        type(span.get("start_line")) is not int or
                        type(span.get("end_line")) is not int or span["start_line"] < 1 or
                        span["end_line"] < span["start_line"]):
                    return {**base, "state": "incomplete", "reason": "business_span_projection_invalid"}
            contracts.append(candidate)
        elif kind == "taint_path" and candidate.get("ordered_dataflow") == "ordered_directed_cpg_path":
            candidate_binding = candidate.get("snapshot_binding")
            if (not _HASH.fullmatch(str(candidate.get("candidate_ref", ""))) or
                    not _HASH.fullmatch(str(candidate.get("evidence_ref", ""))) or
                    not isinstance(candidate_binding, Mapping) or
                    candidate_binding.get("task_id") != task_id or
                    candidate_binding.get("selection_sha256") != selection_sha256 or
                    candidate_binding.get("source_event_sequence") != source_event_sequence or
                    not all(_HASH.fullmatch(str(candidate.get(field, ""))) for field in (
                        "source_file_ref", "sink_file_ref")) or
                    type(candidate.get("source_line")) is not int or candidate["source_line"] < 1 or
                    type(candidate.get("sink_line")) is not int or candidate["sink_line"] < 1):
                return {**base, "state": "incomplete", "reason": "ordered_path_projection_invalid"}
            paths.append(candidate)

    omitted_candidate_refs = repository_evidence.get("candidate_refs_omitted")
    omitted_analysis = repository_evidence.get("analysis_candidates_omitted")
    omitted_contracts = repository_evidence.get("business_contract_candidate_omitted")
    if any(type(value) is not int or value < 0 for value in (
            omitted_candidate_refs, omitted_analysis, omitted_contracts)):
        return {**base, "state": "incomplete", "reason": "candidate_completeness_fields_missing"}
    truncated = (type(omitted_candidate_refs) is not int or omitted_candidate_refs > 0 or
        type(omitted_analysis) is not int or omitted_analysis > 0 or
        type(omitted_contracts) is not int or omitted_contracts > 0)
    if not contracts:
        state = "partial" if truncated else "no_business_contract_candidates"
        return {**base, "state": state, "candidate_lookup_truncated": truncated,
            "path_candidate_ref_count": len(paths)}

    associations = []
    coordinate_matches_truncated = False
    for contract in contracts:
        spans = contract["evidence_span_refs"]
        for path in paths:
            matches = []
            for role, file_field, line_field in (
                    ("source_endpoint", "source_file_ref", "source_line"),
                    ("sink_endpoint", "sink_file_ref", "sink_line")):
                file_ref, line_number = path[file_field], path[line_field]
                for span_index, span in enumerate(spans):
                    if (span["file_ref"] == file_ref and
                            span["start_line"] <= line_number <= span["end_line"]):
                        matches.append({"span_index": span_index, "endpoint_role": role,
                            "line": line_number})
            if not matches:
                continue
            matches.sort(key=lambda row: (row["span_index"], row["endpoint_role"], row["line"]))
            matches_omitted = max(0, len(matches) - MAX_BUSINESS_COORDINATE_MATCHES)
            coordinate_matches_truncated = coordinate_matches_truncated or bool(matches_omitted)
            bounded_matches = matches[:MAX_BUSINESS_COORDINATE_MATCHES]
            association_ref = _digest([task_id, revision, selection_sha256, source_event_sequence,
                contract["candidate_ref"], path["candidate_ref"], bounded_matches, matches_omitted])
            associations.append({
                "association_ref": association_ref,
                "task_id": task_id,
                "task_revision": revision,
                "selection_sha256": selection_sha256,
                "source_event_sequence": source_event_sequence,
                "producer_id": "repository_evidence_projection",
                "validity": "current_source_snapshot",
                "scope_ref": selection_sha256,
                "business_contract_candidate_ref": contract["candidate_ref"],
                "business_contract_evidence_ref": contract.get("evidence_ref"),
                "path_candidate_ref": path["candidate_ref"],
                "path_evidence_ref": path.get("evidence_ref"),
                "supporting_evidence_refs": [contract["evidence_ref"], path["evidence_ref"]],
                "coordinate_matches": bounded_matches,
                "coordinate_matches_count": len(matches),
                "coordinate_matches_omitted": matches_omitted,
                "relation": "SAME_SNAPSHOT_COORDINATE_OVERLAP",
                "basis": "same_selection_file_ref_and_endpoint_line_within_span",
                "semantic_dataflow_relation": "not_established",
                "runtime_reachability": "not_established",
                "independent_oracle": "not_evaluated",
                "limitations": ["span_set_unordered", "coordinate_overlap_not_causality",
                    "business_contract_engine_not_independently_validated"],
            })
    associations.sort(key=lambda row: (row["business_contract_candidate_ref"],
        row["path_candidate_ref"], row["association_ref"]))
    state = ("partial" if truncated or coordinate_matches_truncated or
        len(associations) > MAX_BUSINESS_CPG_ASSOCIATIONS else
        "observed_coordinate_overlaps" if associations else
        "no_coordinate_overlap_in_scanned_candidates")
    return {**base, "state": state,
        "business_contract_candidate_ref_count": len(contracts),
        "path_candidate_ref_count": len(paths),
        "association_count": len(associations),
        "associations_omitted": max(0, len(associations) - MAX_BUSINESS_CPG_ASSOCIATIONS),
        "associations": associations[:MAX_BUSINESS_CPG_ASSOCIATIONS],
        "candidate_lookup_truncated": truncated,
        "coordinate_matches_truncated": coordinate_matches_truncated}


def project_fixture_dispatch_candidate_associations(route_dispatch_evidence, repository_evidence):
    """Join verified fixture dispatches to exact route-scope candidates.

    A dispatch proves a fixture handler returned a response. The separate
    source-coordinate association identifies CPG endpoints lexically contained
    in that handler. Their join still does not prove the path or value flow ran.
    """
    base = {
        "schema": "bba-fixture-dispatch-cpg-scope-association-v1",
        "state": "not_established",
        "relation": "fixture_dispatch_matches_static_cpg_candidate_scope",
        "basis": "exact_route_ref_handler_ref_and_snapshot_scope_association",
        "association_count": 0,
        "associations_omitted": 0,
        "associations": [],
        "candidate_lookup_truncated": False,
        "path_execution": "not_established",
        "value_flow": "not_established",
        "finding_authority": False,
        "execution_authority": False,
    }
    if (not isinstance(route_dispatch_evidence, Mapping) or
            route_dispatch_evidence.get("state") != "verified_for_disposable_fixture"):
        return {**base, "reason": "verified_fixture_dispatch_unavailable"}
    if (not isinstance(repository_evidence, Mapping) or
            repository_evidence.get("state") != "static_candidates"):
        return {**base, "reason": "static_source_candidates_unavailable"}
    scopes = repository_evidence.get("route_candidate_associations")
    candidates = repository_evidence.get("candidate_refs")
    dispatches = route_dispatch_evidence.get("dispatches")
    task_id = repository_evidence.get("task_id")
    revision = repository_evidence.get("task_revision")
    selection_sha256 = repository_evidence.get("selection_sha256")
    if (not _canonical_uuid(task_id) or type(revision) is not int or revision < 0 or
            task_id != route_dispatch_evidence.get("task_id") or
            revision != route_dispatch_evidence.get("task_revision") or
            not isinstance(selection_sha256, str) or not _HASH.fullmatch(selection_sha256) or
            route_dispatch_evidence.get("source_selection_sha256") != selection_sha256 or
            repository_evidence.get("latest_source_event_coverage") != "proven"):
        return {**base, "state": "incomplete", "reason": "task_revision_or_selection_mismatch"}
    if (not isinstance(scopes, Mapping) or not isinstance(scopes.get("associations"), list) or
            not isinstance(candidates, list) or not isinstance(dispatches, list)):
        return {**base, "state": "incomplete", "reason": "association_projection_invalid"}
    if (scopes.get("schema") != "bba-route-cpg-scope-association-v1" or
            type(scopes.get("association_count")) is not int or scopes["association_count"] < 0 or
            type(scopes.get("associations_omitted")) is not int or scopes["associations_omitted"] < 0 or
            scopes["association_count"] != len(scopes["associations"]) + scopes["associations_omitted"]):
        return {**base, "state": "incomplete", "reason": "static_scope_completeness_invalid"}
    dispatch_count = route_dispatch_evidence.get("dispatch_count")
    dispatches_omitted = route_dispatch_evidence.get("dispatches_omitted")
    if (type(dispatch_count) is not int or dispatch_count < 1 or
            type(dispatches_omitted) is not int or dispatches_omitted < 0 or
            dispatch_count != len(dispatches) + dispatches_omitted):
        return {**base, "state": "incomplete", "reason": "dispatch_completeness_invalid"}
    candidate_by_ref = {}
    for row in candidates:
        if (not isinstance(row, Mapping) or row.get("kind") != "taint_path" or
                row.get("ordered_dataflow") != "ordered_directed_cpg_path"):
            continue
        if (not _HASH.fullmatch(str(row.get("candidate_ref", ""))) or
                not _HASH.fullmatch(str(row.get("evidence_ref", ""))) or
                not isinstance(row.get("snapshot_binding"), Mapping) or
                row["snapshot_binding"].get("task_id") != task_id or
                row["snapshot_binding"].get("selection_sha256") != selection_sha256 or
                row["snapshot_binding"].get("source_event_sequence") !=
                    repository_evidence.get("source_event_sequence")):
            return {**base, "state": "incomplete", "reason": "ordered_path_projection_invalid"}
        candidate_by_ref[row["candidate_ref"]] = row
    links = []
    for dispatch in dispatches:
        if (not isinstance(dispatch, Mapping) or
                not _HASH.fullmatch(str(dispatch.get("attestation_sha256", ""))) or
                not _HASH.fullmatch(str(dispatch.get("route_ref", ""))) or
                not _HASH.fullmatch(str(dispatch.get("handler_ref", ""))) or
                type(dispatch.get("event_sequence")) is not int or dispatch["event_sequence"] < 1):
            return {**base, "state": "incomplete", "reason": "dispatch_projection_invalid"}
        for scope in scopes["associations"]:
            if (not isinstance(scope, Mapping) or
                    scope.get("route_ref") != dispatch["route_ref"] or
                    scope.get("handler_ref") != dispatch["handler_ref"]):
                continue
            candidate_ref = scope.get("candidate_ref")
            candidate = candidate_by_ref.get(candidate_ref)
            site_roles = scope.get("site_roles")
            if (candidate is None or not _HASH.fullmatch(str(candidate_ref or "")) or
                    scope.get("scope_basis") !=
                        "same_snapshot_file_ref_line_range_and_top_level_scope_depth" or
                    not isinstance(site_roles, list) or not site_roles or
                    any(role not in {"source_endpoint", "sink_endpoint"} for role in site_roles)):
                return {**base, "state": "incomplete", "reason": "static_scope_binding_invalid"}
            scope_evidence_ref = _digest([selection_sha256, repository_evidence.get("source_event_sequence"),
                dispatch["route_ref"], dispatch["handler_ref"], candidate_ref,
                sorted(set(site_roles)), scope.get("scope_basis")])
            association_ref = _digest([
                task_id, revision, selection_sha256, dispatch["attestation_sha256"],
                dispatch["route_ref"], dispatch["handler_ref"], candidate_ref,
                sorted(set(site_roles)), scope.get("scope_basis")])
            links.append({
                "association_ref": association_ref,
                "task_id": task_id,
                "task_revision": revision,
                "selection_sha256": selection_sha256,
                "producer_id": "repository_evidence_projection",
                "validity": "current_fixture_dispatch_and_source_snapshot",
                "scope_ref": selection_sha256,
                "dispatch_attestation_sha256": dispatch["attestation_sha256"],
                "dispatch_event_sequence": dispatch["event_sequence"],
                "observation_ref": dispatch.get("observation_ref"),
                "route_ref": dispatch["route_ref"],
                "handler_ref": dispatch["handler_ref"],
                "path_candidate_ref": candidate_ref,
                "path_evidence_ref": candidate.get("evidence_ref"),
                "scope_association_ref": scope_evidence_ref,
                "supporting_evidence_refs": [dispatch["attestation_sha256"],
                    scope_evidence_ref, candidate.get("evidence_ref")],
                "site_roles": sorted(set(site_roles)),
                "scope_basis": scope.get("scope_basis"),
                "relation": "fixture_dispatch_matches_static_cpg_candidate_scope",
                "path_execution": "not_established",
                "value_flow": "not_established",
                "limitations": ["fixture_handler_dispatch_only", "static_scope_is_lexical",
                    "path_execution_not_established", "value_flow_not_established"],
            })
    links.sort(key=lambda row: (row["dispatch_attestation_sha256"], row["path_candidate_ref"]))
    omitted_route_scopes = scopes.get("associations_omitted")
    omitted_dispatches = route_dispatch_evidence.get("dispatches_omitted")
    omitted_candidate_refs = repository_evidence.get("candidate_refs_omitted")
    omitted_analysis = repository_evidence.get("analysis_candidates_omitted")
    if any(type(value) is not int or value < 0 for value in (
            omitted_route_scopes, omitted_dispatches, omitted_candidate_refs, omitted_analysis)):
        return {**base, "state": "incomplete", "reason": "association_completeness_fields_missing"}
    truncated = (type(omitted_route_scopes) is not int or omitted_route_scopes > 0 or
        type(omitted_dispatches) is not int or omitted_dispatches > 0 or
        scopes.get("candidate_lookup_truncated") is not False or
        scopes.get("route_inventory_truncated") is not False or
        omitted_candidate_refs > 0 or omitted_analysis > 0)
    state = ("partial" if truncated or len(links) > MAX_FIXTURE_CPG_ASSOCIATIONS else
        "observed_fixture_scope_matches" if links else
        "no_static_scope_match_in_scanned_evidence")
    return {**base, "state": state,
        "task_id": task_id, "task_revision": revision,
        "selection_sha256": selection_sha256, "scope_ref": selection_sha256,
        "association_count": len(links),
        "associations_omitted": max(0, len(links) - MAX_FIXTURE_CPG_ASSOCIATIONS),
        "associations": links[:MAX_FIXTURE_CPG_ASSOCIATIONS],
        "candidate_lookup_truncated": truncated}


def _project_cross_file_call_bindings(payload):
    """De-identified aggregate of the worker's cross-file call bindings.

    The worker emits up to 200 rows of `cross_file_call_bindings`; this drops every
    filename, node id and per-row value and keeps only counts.  A binding is an
    *argument-matching observation on the CPG*: `parameter_edges` counts DFG edges the
    builder attached, not a proof that attacker-controlled data travels along them.
    """
    rows = payload.get("cross_file_call_bindings")
    rows = rows if isinstance(rows, list) else []
    coverage = payload.get("coverage") or {}
    state_counts = {"parsed": 0, "incomplete": 0}
    reason_counts = {}
    with_parameter_edges = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        state_counts[row.get("state")] = state_counts.get(row.get("state"), 0) + 1
        reason_counts[row.get("reason")] = reason_counts.get(row.get("reason"), 0) + 1
        if isinstance(row.get("parameter_edges"), int) and row["parameter_edges"] > 0:
            with_parameter_edges += 1
    return {
        "schema": "bba-repository-cross-file-bindings-v1",
        "state": "observed" if rows else "not_observed",
        "binding_count": len(rows),
        "bindings_omitted": coverage.get("cross_file_calls_omitted", 0),
        "bindings_incomplete": coverage.get("cross_file_calls_incomplete", 0),
        "bindings_with_parameter_edges": with_parameter_edges,
        "state_counts": state_counts,
        "reason_counts": reason_counts,
        "binding_semantics": "argument_binding_observation_not_dataflow_proof",
        "dataflow": "not_proven",
        "finding_authority": False,
        "execution_authority": False,
        "accuracy_evaluated": False,
    }


def project_repository_evidence(task, event_rows, *, window_complete=True,
        event_window_limit=None):
    """Project the latest selected snapshot without exposing source or path text.

    A malformed latest record fails closed. Missing records in a truncated
    window remain unknown rather than being described as no source.
    """
    if type(window_complete) is not bool or (event_window_limit is not None and
            (type(event_window_limit) is not int or event_window_limit < 1)):
        raise ValueError("invalid_window_completeness")
    if not isinstance(task, Mapping) or not _canonical_uuid(task.get("id")) or type(task.get("revision")) is not int or task["revision"] < 0:
        raise ValueError("invalid_task_snapshot")
    if not isinstance(event_rows, (list, tuple)):
        raise ValueError("invalid_event_rows")
    task_id = task["id"]
    result = {
        "schema": "bba-repository-evidence-projection-v1",
        "task_id": task_id,
        "task_revision": task["revision"],
        "state": "not_observed" if window_complete else "unknown_window_truncated",
        "classification": "repository_static_candidates_not_vulnerability_evidence",
        "source_authorization": "not_attested",
        "repository_root_binding": {"state": "not_provided", "sha256": None,
            "basis": "not_established"},
        "worker_isolation": "not_attested",
        "deployment_binding": "not_established",
        "website_association": "not_established",
        "coverage": "not_evaluated",
        "finding_authority": False,
        "execution_authority": False,
        "accuracy_evaluated": False,
        "candidate_lookup_available": False,
        "event_window_complete": window_complete,
        "latest_source_event_coverage": "proven" if window_complete else "not_proven",
        "candidate_refs": [],
        "route_inventory": route_analysis.public_route_inventory(None),
    }
    result["route_candidate_associations"] = project_route_candidate_scope_associations(result)
    result["business_contract_path_associations"] = project_business_contract_path_associations(result)
    source_rows = [row for row in event_rows if isinstance(row, Mapping) and
                   row.get("type") == "repository_source_analysis" and row.get("task_id") == task_id]
    if any(type(row.get("sequence")) is not int or row["sequence"] < 1 for row in source_rows):
        return {**result, "state": "incomplete", "reason": "invalid_event_sequence"}
    rows = [row for row in source_rows if row["sequence"] <= task["revision"]]
    if not rows:
        return result
    if not window_complete:
        coverage = (prove_latest_source_event_window(task, event_rows,
            window_limit=event_window_limit) if event_window_limit is not None else None)
        if not isinstance(coverage, Mapping) or not coverage.get("latest_source_event_coverage_proven"):
            return {**result, "state": "incomplete",
                "reason": "event_window_latest_source_unproven"}
        result["latest_source_event_coverage"] = "proven"
    latest_sequence = max(row["sequence"] for row in rows)
    latest_rows = [row for row in rows if row["sequence"] == latest_sequence]
    if len(latest_rows) != 1:
        return {**result, "state": "incomplete", "reason": "ambiguous_source_event"}
    latest = latest_rows[0]
    payload = latest.get("payload")
    binding = payload.get("binding") if isinstance(payload, dict) else None
    if not _valid_binding(binding, task_id):
        return {**result, "state": "incomplete", "reason": "invalid_source_binding"}
    if not _valid_source_authorization(payload.get("source_authorization"), task_id, binding):
        return {**result, "state": "incomplete", "reason": "source_authorization_missing_or_invalid"}
    result["source_authorization"] = "native_confirmation_recorded_unverified"
    source_auth = payload.get("source_authorization")
    if source_auth.get("schema") == "bba-repository-source-authorization-v2":
        result["repository_root_binding"] = {
            "state": "native_explicit_directory_selection_asserted",
            "sha256": source_auth["repository_root_binding_sha256"],
            "basis": source_auth["root_binding_basis"],
            "cryptographic": False,
        }
    result.update(selection_sha256=binding["selection_sha256"], source_event_sequence=latest["sequence"],
                  selected_file_count=len(binding["files"]))
    route_inventory = payload.get("route_inventory")
    if route_analysis.validate_route_inventory_receipt(route_inventory, task_id=task_id,
            selection_sha256=binding["selection_sha256"]):
        result["route_inventory"] = route_analysis.public_route_inventory(route_inventory)
    elif route_inventory is not None:
        return {**result, "state": "incomplete", "reason": "invalid_route_inventory"}
    if payload.get("status") == "incomplete":
        reason = payload.get("reason")
        return {**result, "state": "incomplete", "reason": reason if isinstance(reason, str) and reason in _FAILURES else "analysis_incomplete"}
    worker_payload = {key: value for key, value in payload.items()
                      if key not in {"source_authorization", "route_inventory"}}
    if not whitebox._valid_receipt(worker_payload, binding):
        return {**result, "state": "incomplete", "reason": "invalid_analysis_receipt"}
    if any(value > 1_000_000 for value in payload["graph"].values()) or any(
            payload[key] > 1_000_000 for key in ("taint_paths_omitted", "logic_candidates_omitted")) or any(
            item[key] > 1_000_000 for item in payload["taint_paths"] for key in ("source_line", "sink_line")):
        return {**result, "state": "incomplete", "reason": "analysis_count_out_of_bounds"}
    business_evidence = payload.get("business_contract_evidence")
    if (isinstance(business_evidence, dict) and
            (business_evidence["candidate_count"] > 1_000_000 or
             business_evidence["candidates_omitted"] > 1_000_000)):
        return {**result, "state": "incomplete", "reason": "analysis_count_out_of_bounds"}
    candidates = []
    try:
        candidates = _candidate_refs(task_id, binding, latest["sequence"], worker_payload)
    except (UnicodeError, TypeError, ValueError):
        return {**result, "state": "incomplete", "reason": "invalid_analysis_receipt"}
    included = candidates[:MAX_CANDIDATE_REFS]
    reported_kinds = ("taint_path", "logic_rule", "business_contract") \
        if business_evidence is not None else ("taint_path", "logic_rule")
    included_by_kind = {kind: sum(row["kind"] == kind for row in included) for kind in reported_kinds}
    candidate_kinds = {kind: [row for row in candidates if row["kind"] == kind]
                       for kind in reported_kinds}
    omitted_by_kind = {kind: len(values) - included_by_kind.get(kind, 0)
                       for kind, values in candidate_kinds.items()}
    # Preserve the v1 projection shape when reading legacy v2 receipts.
    if business_evidence is None:
        omitted_by_kind = {kind: omitted_by_kind.get(kind, 0)
                           for kind in ("taint_path", "logic_rule")}
    analysis_omitted = worker_payload["taint_paths_omitted"] + worker_payload["logic_candidates_omitted"]
    if business_evidence is not None:
        analysis_omitted += business_evidence["candidates_omitted"]
    projected = {**result, "state": "static_candidates", "coverage": payload["coverage"]["state"],
            "graph_counts": dict(payload["graph"]),
            "taint_candidate_count": len(payload["taint_paths"]),
            "logic_candidate_count": len(payload["logic_candidates"]),
            "ordered_evidence_path_count": payload["evidence_path_count"],
            "complete_evidence_path_count": payload["complete_path_count"],
            "incomplete_ordered_path_count": payload["incomplete_path_count"],
            "incomplete_hint_count": payload["incomplete_hint_count"],
            "file_state_counts": {
                state: sum(row["state"] == state for row in payload["file_coverage"])
                for state in ("parsed", "partial", "failed", "unsupported")
            },
            "path_search_truncated": payload["coverage"]["path_search_truncated"],
            "candidate_refs": included,
            "candidate_refs_omitted_by_kind": omitted_by_kind,
            "candidate_refs_omitted": max(0, len(candidates) - MAX_CANDIDATE_REFS),
            "analysis_candidates_omitted": analysis_omitted,
            "candidate_lookup_available": len(candidates) > MAX_CANDIDATE_REFS}
    if business_evidence is not None:
        projected["business_contract_candidate_count"] = business_evidence["candidate_count"]
        projected["business_contract_candidate_omitted"] = business_evidence["candidates_omitted"]
        projected["business_contract_analysis"] = business_evidence["state"]
    projected["cross_file_call_bindings"] = _project_cross_file_call_bindings(payload)
    projected["route_candidate_associations"] = project_route_candidate_scope_associations(projected)
    projected["business_contract_path_associations"] = project_business_contract_path_associations(projected)
    return projected


def query_repository_candidate_page(task, event_rows, *, selection_sha256, offset, limit=MAX_QUERY_CANDIDATES):
    """Return one bounded page of de-identified candidates from the current authorized snapshot."""
    if (not isinstance(selection_sha256, str) or not _HASH.fullmatch(selection_sha256) or
            type(offset) is not int or not MAX_CANDIDATE_REFS <= offset <= MAX_QUERY_OFFSET or
            type(limit) is not int or limit != MAX_QUERY_CANDIDATES):
        raise ValueError("invalid_candidate_query")
    evidence = project_repository_evidence(task, event_rows)
    if evidence.get("state") != "static_candidates" or evidence.get("selection_sha256") != selection_sha256:
        raise ValueError("source_candidates_stale_or_unavailable")
    latest_sequence = evidence["source_event_sequence"]
    latest_rows = [row for row in event_rows if isinstance(row, Mapping) and
                   row.get("type") == "repository_source_analysis" and
                   row.get("task_id") == task["id"] and row.get("sequence") == latest_sequence]
    if len(latest_rows) != 1:
        raise ValueError("source_candidates_stale_or_unavailable")
    payload = latest_rows[0].get("payload")
    binding = payload.get("binding") if isinstance(payload, dict) else None
    worker_payload = {key: value for key, value in payload.items()
                      if key not in {"source_authorization", "route_inventory"}} \
        if isinstance(payload, dict) else {}
    if not _valid_binding(binding, task["id"]) or not whitebox._valid_receipt(worker_payload, binding):
        raise ValueError("source_candidates_stale_or_unavailable")
    candidates = _candidate_refs(task["id"], binding, latest_sequence, worker_payload)
    if offset >= len(candidates):
        raise ValueError("source_candidates_stale_or_unavailable")
    page = candidates[offset:offset + limit]
    return {
        "schema": "bba-repository-candidate-query-v1",
        "selection_sha256": selection_sha256,
        "source_event_sequence": latest_sequence,
        "offset": offset,
        "limit": limit,
        "candidate_count": len(candidates),
        "returned_count": len(page),
        "has_more": offset + len(page) < len(candidates),
        "candidate_refs": page,
        "classification": "deidentified_static_candidates_not_vulnerability_evidence",
        "execution_authority": False,
        "finding_authority": False,
    }


def project_repository_graph(task, event_rows, *, window_complete=True,
        event_window_limit=None):
    """Construct source-only graph facts; no edge asserts a website binding."""
    evidence = project_repository_evidence(task, event_rows, window_complete=window_complete,
        event_window_limit=event_window_limit)
    graph = {
        "schema": "bba-repository-evidence-graph-v1", "task_id": task["id"],
        "revision": task["revision"], "state": evidence["state"],
        "classification": "static_candidates_not_vulnerability_evidence",
        "source_authorization": evidence["source_authorization"],
        "repository_root_binding": evidence.get("repository_root_binding"),
        "worker_isolation": evidence["worker_isolation"],
        "deployment_binding": "not_established", "website_association": "not_established",
        "event_window_complete": evidence["event_window_complete"],
        "selection_sha256": evidence.get("selection_sha256"),
        "source_event_sequence": evidence.get("source_event_sequence"),
        "selected_file_count": evidence.get("selected_file_count"),
        "coverage": evidence.get("coverage"),
        "route_inventory": evidence.get("route_inventory"),
        "route_candidate_associations": evidence.get("route_candidate_associations"),
        "business_contract_path_associations": evidence.get("business_contract_path_associations"),
        "latest_source_event_coverage": evidence.get("latest_source_event_coverage"),
        "candidate_refs_omitted": None, "candidate_refs_omitted_by_kind": None,
        "analysis_candidates_omitted": None,
        "nodes": [], "edges": [],
    }
    selection_hash = evidence.get("selection_sha256")
    if selection_hash is None:
        return graph
    sequence = evidence["source_event_sequence"]
    snapshot_id = "repository-snapshot:" + selection_hash
    nodes = {snapshot_id: {"id": snapshot_id, "type": "RepositorySnapshot",
                          "selected_file_count": evidence["selected_file_count"],
                          "analysis_state": evidence["state"], "coverage": evidence["coverage"]}}
    edges = [{"source": "task:" + task["id"], "target": snapshot_id,
              "relation": "SELECTED_REPOSITORY_SNAPSHOT", "event_sequence": sequence}]
    for candidate in evidence["candidate_refs"]:
        candidate_id = "repository-candidate:" + candidate["candidate_ref"]
        candidate_node = {"id": candidate_id, "type": "RepositoryCandidate",
                               "kind": candidate["kind"], "classification": "static_candidate",
                               "origin_semantics": candidate["origin_semantics"],
                               "evidence_state": candidate["evidence_state"],
                               "evidence_ref": candidate["evidence_ref"],
                               "snapshot_binding": candidate["snapshot_binding"],
                               "ordered_dataflow": candidate["ordered_dataflow"],
                               "guard_coverage": candidate["guard_coverage"],
                               "evidence_span_refs": candidate.get("evidence_span_refs"),
                               "guard_structure": candidate.get("guard_structure")}
        if candidate["kind"] == "business_contract":
            candidate_node["coordinate_binding"] = candidate["coordinate_binding"]
        else:
            candidate_node.update({
                "source_line": candidate["source_line"], "sink_line": candidate["sink_line"],
                "source_scope_depth": candidate.get("source_scope_depth"),
                "sink_scope_depth": candidate.get("sink_scope_depth"),
            })
        nodes[candidate_id] = candidate_node
        edges.append({"source": snapshot_id, "target": candidate_id,
                      "relation": "HAS_STATIC_CANDIDATE", "event_sequence": sequence})
        if candidate["kind"] == "business_contract":
            for span_index, span in enumerate(candidate["evidence_span_refs"]):
                file_id = "repository-file:" + span["file_ref"]
                nodes.setdefault(file_id, {"id": file_id, "type": "RepositoryFileRef"})
                edges.append({"source": candidate_id, "target": file_id,
                    "relation": "CANDIDATE_EVIDENCE_SPAN_FILE", "span_index": span_index,
                    "start_line": span["start_line"], "end_line": span["end_line"],
                    "event_sequence": sequence})
        else:
            for relation, field in (("CANDIDATE_REPORTED_ORIGIN_FILE", "source_file_ref"),
                    ("CANDIDATE_SINK_FILE", "sink_file_ref")):
                file_id = "repository-file:" + candidate[field]
                nodes.setdefault(file_id, {"id": file_id, "type": "RepositoryFileRef"})
                edges.append({"source": candidate_id, "target": file_id,
                              "relation": relation, "event_sequence": sequence})
    business_associations = evidence.get("business_contract_path_associations", {})
    for association in (business_associations.get("associations", [])
            if isinstance(business_associations, Mapping) else []):
        if (not isinstance(association, Mapping) or
                not _HASH.fullmatch(str(association.get("association_ref", ""))) or
                not _HASH.fullmatch(str(association.get("business_contract_candidate_ref", ""))) or
                not _HASH.fullmatch(str(association.get("path_candidate_ref", ""))) or
                not isinstance(association.get("supporting_evidence_refs"), list) or
                len(association["supporting_evidence_refs"]) != 2 or
                any(not _HASH.fullmatch(str(ref)) for ref in association["supporting_evidence_refs"])):
            continue
        source_id = "repository-candidate:" + association["business_contract_candidate_ref"]
        target_id = "repository-candidate:" + association["path_candidate_ref"]
        if source_id not in nodes or target_id not in nodes:
            continue
        edges.append({
            "source": source_id, "target": target_id,
            "relation": "SAME_SNAPSHOT_COORDINATE_OVERLAP",
            "relation_id": association["association_ref"],
            "task_id": task["id"], "revision": task["revision"],
            "scope_ref": selection_hash,
            "source_event_sequence": sequence,
            "supporting_evidence_refs": association["supporting_evidence_refs"],
            "producer_id": association["producer_id"],
            "validity": association["validity"],
            "basis": association["basis"],
            "coordinate_matches": association["coordinate_matches"],
            "semantic_dataflow_relation": "not_established",
            "runtime_reachability": "not_established",
            "independent_oracle": "not_evaluated",
            "limitations": association["limitations"],
            "finding_authority": False,
        })
    route_inventory = evidence.get("route_inventory", {})
    for route in route_inventory.get("routes", []) if isinstance(route_inventory, dict) else []:
        if (not isinstance(route, dict) or not _HASH.fullmatch(str(route.get("route_ref", ""))) or
                not _HASH.fullmatch(str(route.get("handler_ref", "")))):
            continue
        route_id = "repository-route:" + route["route_ref"]
        handler_id = "repository-handler:" + route["handler_ref"]
        nodes[route_id] = {"id": route_id, "type": "StaticRouteCandidate",
            "classification": "static_candidate", "framework": route.get("framework"),
            "methods": route.get("methods"), "path_shape": route.get("path_shape"),
            "registration_state": route.get("registration_state"), "state": route.get("state"),
            "route_ref": route["route_ref"], "cpg_file_ref": route.get("cpg_file_ref")}
        nodes[handler_id] = {"id": handler_id, "type": "FunctionHandlerRef",
            "classification": "static_candidate", "file_ref": route.get("file_ref"),
            "cpg_file_ref": route.get("cpg_file_ref"),
            "source_line": route.get("handler_line"), "end_line": route.get("handler_end_line"),
            "handler_ref": route["handler_ref"]}
        if (route.get("state") == "static_candidate" and
                route.get("registration_state") == "direct_fastapi_app_decorator"):
            edges.append({"source": route_id, "target": handler_id,
                "relation": "STATIC_DECORATOR_BINDS_HANDLER", "event_sequence": sequence,
                "runtime_dispatch": "not_established"})
    associations = evidence.get("route_candidate_associations", {})
    for association in associations.get("associations", []) if isinstance(associations, dict) else []:
        if (not isinstance(association, dict) or
                not _HASH.fullmatch(str(association.get("route_ref", ""))) or
                not _HASH.fullmatch(str(association.get("handler_ref", ""))) or
                not _HASH.fullmatch(str(association.get("candidate_ref", "")))):
            continue
        edges.append({"source": "repository-handler:" + association["handler_ref"],
            "target": "repository-candidate:" + association["candidate_ref"],
            "relation": "HANDLER_SCOPE_CONTAINS_CPG_ENDPOINT",
            "route_ref": association["route_ref"],
            "site_roles": association["site_roles"],
            "scope_basis": association["scope_basis"],
            "runtime_reachability": "not_established",
            "event_sequence": sequence})
    graph.update(nodes=list(nodes.values()), edges=edges,
                 candidate_refs_omitted=evidence.get("candidate_refs_omitted"),
                 candidate_refs_omitted_by_kind=evidence.get("candidate_refs_omitted_by_kind"),
                 analysis_candidates_omitted=evidence.get("analysis_candidates_omitted"))
    return graph
