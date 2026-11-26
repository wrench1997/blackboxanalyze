"""Pin the two whitebox asset classes that the live acceptance had never exercised.

`repository_evidence` has three candidate kinds and, since worker schema v4, per-path
`guard_structure`.  Earlier live runs only produced `taint_path` and `logic_rule`, so the
guard/control half and the business-contract span set had no end-to-end evidence: the
projection function was unit-tested, but nothing proved those fields survive the **real
worker -> task store -> report() -> build_task_context()** path.

Two things here are load-bearing and easy to break silently:

* a guard relation is *control context*, never a mitigation verdict -- `assessment` and the
  projected `mitigation_assessment` must both stay `not_evaluated`, and an unrelated guard
  must land on `no_shared_path_definition`;
* the business-contract evidence is an **unordered** coordinate set, so it must keep
  `coordinate_binding=unordered_evidence_span_set` and `ordered_dataflow=not_proven` even
  though its spans touch several files in a plausible order.
"""
from __future__ import annotations

import json

import pytest

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.audit_task_store import AuditTaskStore, metadata
from app.deepseek_task_chat import build_task_context

TASK_ID = "11111111-1111-4111-8111-111111111111"
SELECTION = "44444444-4444-4444-8444-444444444444"
AUTHORIZATION = {"authorization_id": "55555555-5555-4555-8555-555555555555",
                 "confirmed": True, "confirmation_surface": "native_main_dialog"}
MARKER = "SYNTHETIC_PRIVATE_MARKER"

GUARDED = {"path": "jobs/reconcile_job.py", "source": """
def run(request):
    if request:
        return db.execute(request)
    return None
"""}
UNRELATED_GUARD = {"path": "jobs/unrelated_job.py", "source": """
def run(request, feature_enabled):
    if feature_enabled:
        return db.execute(request)
    return None
"""}
BUSINESS_FILES = [
    {"path": "controllers/wallet_api.py", "source": """
# SYNTHETIC_PRIVATE_MARKER
from services.wallet_service import WalletService
def handle_withdraw(user_request, user_id, amount):
    service = WalletService()
    return service.withdraw(user_request, user_id, amount)
"""},
    {"path": "services/wallet_service.py", "source": """
from repos.account_repo import AccountRepo
class WalletService:
    def withdraw(self, user_request, user_id, amount):
        if user_request:
            return AccountRepo().deduct_balance(user_id, amount)
        return None
"""},
    {"path": "repos/account_repo.py", "source": """
class AccountRepo:
    def deduct_balance(self, user_id, amount):
        doc = db.fetch_object(user_id)
        doc.balance -= amount
        db.save(doc)
"""},
]
COMBINED_FILES = BUSINESS_FILES + [GUARDED, UNRELATED_GUARD]


def _seeded(files):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create(max_actions=10, lane_mode="source_only")
    assert task["id"] != TASK_ID  # the store mints its own id; we only use it for short paths
    store.record_repository_source(task["id"], SELECTION, files,
                                   source_authorization=AUTHORIZATION)
    fresh = store.get(task["id"])
    return store, fresh


def _guard_structures(candidates):
    return [cand["guard_structure"] for cand in candidates
            if isinstance(cand.get("guard_structure"), dict)]


def _contracts(candidates):
    return [cand for cand in candidates if cand.get("kind") == "business_contract"]


def test_real_worker_guard_and_business_contract_reach_report_and_model_context():
    store, task = _seeded(COMBINED_FILES)

    report = store.report(task["id"])
    repo = report["analysis_evidence"]["repository"]
    candidates = repo["candidate_refs"]
    assert repo["state"] == "static_candidates"
    assert {"taint_path", "logic_rule", "business_contract"} <= {
        cand["kind"] for cand in candidates}

    # ---- guard half: present, both relation kinds, never a mitigation verdict ----------
    structures = _guard_structures(candidates)
    assert structures, "schema v4 guard structure must survive into the report"
    relations = {"shared_definition": 0, "no_shared_definition": 0, "unknown": 0}
    for structure in structures:
        assert structure["mitigation_assessment"] == "not_evaluated"
        assert structure["relations_truncated"] is False
        for key, value in structure["path_definition_relations"].items():
            relations[key] += value
    # The guarded sink's condition *is* its source; the unrelated guard's condition is not.
    # Both must appear, otherwise the overlap check is unfalsifiable.
    assert relations["shared_definition"] > 0
    assert relations["no_shared_definition"] > 0
    assert relations["unknown"] == 0
    assert any("identifier_or_truthiness" in structure["predicate_shapes"]
               for structure in structures)

    # ---- business-contract half: unordered coordinates, never a dataflow path ---------
    contracts = _contracts(candidates)
    assert len(contracts) == 1
    contract = contracts[0]
    assert contract["coordinate_binding"] == "unordered_evidence_span_set"
    assert contract["ordered_dataflow"] == "not_proven"
    assert contract["guard_coverage"] == "not_evaluated"
    assert contract["evidence_state"] == "incomplete"
    assert len({span["file_ref"] for span in contract["evidence_span_refs"]}) >= 2
    assert all("source" not in span for span in contract["evidence_span_refs"])

    # ---- nothing was upgraded ---------------------------------------------------------
    assert repo["deployment_binding"] == "not_established"
    assert repo["website_association"] == "not_established"
    assert repo["finding_authority"] is False
    assert report["verdict"]["status"] == "not_evaluated"

    # ---- the same facts, and the same refusals, in the model context -------------------
    context = build_task_context(store, task)
    ctx_repo = context["repository_evidence"]
    ctx_candidates = ctx_repo["candidate_refs"]
    assert ctx_repo["state"] == "static_candidates"
    ctx_structures = _guard_structures(ctx_candidates)
    assert [structure["mitigation_assessment"] for structure in ctx_structures] == \
        ["not_evaluated"] * len(ctx_structures)
    ctx_contracts = _contracts(ctx_candidates)
    assert len(ctx_contracts) == 1
    assert ctx_contracts[0]["coordinate_binding"] == "unordered_evidence_span_set"
    assert ctx_contracts[0]["ordered_dataflow"] == "not_proven"
    assert ctx_repo["deployment_binding"] == "not_established"
    assert ctx_repo["website_association"] == "not_established"
    assert ctx_repo["finding_authority"] is False
    assert ctx_repo["execution_authority"] is False
    assert ctx_repo["accuracy_evaluated"] is False

    # ---- context firewall on the serialized artefacts ---------------------------------
    for blob in (json.dumps(report, ensure_ascii=False),
                 json.dumps(context, ensure_ascii=False)):
        assert MARKER not in blob
        assert not any(row["path"] in blob for row in COMBINED_FILES)


def test_unrelated_guard_alone_never_reads_as_mitigation():
    """A negative control: a guard that does not control the path is still just context."""
    store, task = _seeded([UNRELATED_GUARD])
    report = store.report(task["id"])
    candidates = report["analysis_evidence"]["repository"]["candidate_refs"]
    structures = _guard_structures(candidates)
    assert structures, "the worker still reports the guard relation"
    assert all(structure["mitigation_assessment"] == "not_evaluated"
               for structure in structures)
    assert all(structure["path_definition_relations"]["shared_definition"] == 0
               for structure in structures)
    assert sum(structure["path_definition_relations"]["no_shared_definition"]
               for structure in structures) > 0
    # No business-contract signal in this repo, and the absence must not be a verdict.
    assert _contracts(candidates) == []
    assert report["analysis_evidence"]["repository"]["business_contract_analysis"] == \
        "static_candidates_only_not_evaluated"
    assert report["verdict"]["status"] == "not_evaluated"


def test_business_contract_ordered_dataflow_stays_unproven_even_with_three_file_spans():
    """Span order across files must not be promoted to a dataflow path."""
    store, task = _seeded(BUSINESS_FILES)
    context = build_task_context(store, task)
    contracts = _contracts(context["repository_evidence"]["candidate_refs"])
    assert len(contracts) == 1
    contract = contracts[0]
    assert len({span["file_ref"] for span in contract["evidence_span_refs"]}) == 3
    assert contract["ordered_dataflow"] == "not_proven"
    assert contract["coordinate_binding"] == "unordered_evidence_span_set"
    # `business_contract_path_associations` is a coordinate-overlap adapter, not semantics.
    associations = context["repository_evidence"].get("business_contract_path_associations") or {}
    assert associations.get("state") in {"observed_coordinate_overlaps",
                                         "no_coordinate_overlap_in_scanned_candidates",
                                         "partial"}
    for row in associations.get("associations") or []:
        assert row["semantic_dataflow_relation"] == "not_established"
        assert row["runtime_reachability"] == "not_established"
        assert row["independent_oracle"] == "not_evaluated"
        assert "span_set_unordered" in row["limitations"]
        assert "coordinate_overlap_not_causality" in row["limitations"]
    # The graph edge that exposes those overlaps must also refuse finding authority.
    from app.repository_evidence_projection import project_repository_graph
    graph = project_repository_graph(task, store.event_list(task["id"], 0, 100))
    overlap_edges = [edge for edge in graph["edges"]
                     if edge["relation"] == "SAME_SNAPSHOT_COORDINATE_OVERLAP"]
    for edge in overlap_edges:
        assert edge["finding_authority"] is False
        assert edge["semantic_dataflow_relation"] == "not_established"
        assert edge["runtime_reachability"] == "not_established"



def test_cross_file_call_bindings_reach_report_and_model_context_as_counts():
    """The worker computes exact cross-file argument bindings; the projection must keep
    them as de-identified counts through the real store -> report -> context path, and
    must never upgrade a parameter edge to a dataflow proof."""
    store, task = _seeded(COMBINED_FILES)
    report = store.report(task["id"])
    bindings = report["analysis_evidence"]["repository"]["cross_file_call_bindings"]
    assert bindings["schema"] == "bba-repository-cross-file-bindings-v1"
    assert bindings["state"] == "observed"
    assert bindings["binding_count"] >= 1
    assert bindings["bindings_with_parameter_edges"] >= 1
    assert bindings["binding_semantics"] == "argument_binding_observation_not_dataflow_proof"
    assert bindings["dataflow"] == "not_proven"
    assert bindings["finding_authority"] is False
    assert bindings["execution_authority"] is False
    assert sum(bindings["reason_counts"].values()) == bindings["binding_count"]
    assert sum(bindings["state_counts"].values()) == bindings["binding_count"]
    encoded = json.dumps(bindings)
    for name in ("controllers/wallet_api.py", "services/wallet_service.py",
                 "repos/account_repo.py", "jobs/reconcile_job.py", "jobs/unrelated_job.py"):
        assert name not in encoded

    # The model context must expose the *same* aggregate (single derivation chain).
    context = build_task_context(store, task)
    assert context["repository_evidence"]["cross_file_call_bindings"] == bindings


ROUTED_FILES = [
    {"path": "controllers/wallet_api.py", "source": """
# SYNTHETIC_PRIVATE_MARKER
from fastapi import FastAPI
from services.wallet_service import WalletService

app = FastAPI()


@app.get("/wallets")
def list_wallets():
    return []


@app.post("/wallets/withdraw")
def withdraw_wallet(user_request, user_id, amount):
    return WalletService().withdraw(user_request, user_id, amount)
"""},
    {"path": "services/wallet_service.py", "source": """
from repos.account_repo import AccountRepo
class WalletService:
    def withdraw(self, user_request, user_id, amount):
        if user_request:
            return AccountRepo().deduct_balance(user_id, amount)
        return None
"""},
    {"path": "repos/account_repo.py", "source": """
class AccountRepo:
    def deduct_balance(self, user_id, amount):
        doc = db.fetch_object(user_id)
        doc.balance -= amount
        db.save(doc)
"""},
]


def test_route_inventory_reaches_report_and_context_without_literal_leakage():
    """A static FastAPI route is not a deployment binding; the projection must keep it
    de-identified (no route literal, no source path) through report -> context, and must
    never upgrade `deployment_binding`."""
    store, task = _seeded(ROUTED_FILES)
    report = store.report(task["id"])
    routes = report["analysis_evidence"]["repository"]["route_inventory"]
    assert routes["schema"] == "bba-python-fastapi-route-inventory-v1"
    assert routes["state"] == "observed"
    assert routes["candidate_count"] >= 1
    assert routes["static_candidate_count"] >= 1
    assert routes["coverage"] in {"complete_for_python_fastapi_direct_decorators", "partial"}
    assert report["analysis_evidence"]["repository"]["deployment_binding"] == "not_established"
    assert report["analysis_evidence"]["repository"]["website_association"] == "not_established"

    context = build_task_context(store, task)
    assert context["repository_evidence"]["route_inventory"] == routes

    # Route literals and source paths never survive into either serialized artefact.
    for blob in (json.dumps(report, ensure_ascii=False),
                 json.dumps(context, ensure_ascii=False)):
        assert MARKER not in blob
        assert "/wallets" not in blob
        assert "withdraw_wallet" not in blob
        assert not any(row["path"] in blob for row in ROUTED_FILES)
