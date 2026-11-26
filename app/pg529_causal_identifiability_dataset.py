"""Fresh PostgreSQL-first data contract for PG-529 causal identifiability.

The model-facing view is unchanged in kind: anonymous lossless CPG event
vectors, candidate indices and parser path indices.  New causal evidence is
kept only in the audit sidecar so this experiment can tell whether the
representation contains a fact without leaking that fact as a feature.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json

from app.cpg_engine.ast_dataflow import ASTCPGBuilder
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.causal_evidence_projection import project_candidate_evidence
from app.db.research_store import persist_json_then_write
from app.pg520_causal_path_dataset import _choose_path
from app.pg523_candidate_binding_dataset import (
    ALLOWED_MODEL_KEYS,
    EVENTS_PER_NOTE,
    FORBIDDEN_MODEL_KEYS,
    MAX_PATH_EVENTS,
    MAX_STREAM_EVENTS,
    MAX_STREAM_NOTES,
    PROMOTION,
    _event_entry,
    _fresh_row as _pg523_fresh_row,
    _source_entry,
)


EXPERIMENT_ID = "PG-529-CEI-R1"
ROOT = Path(__file__).resolve().parents[1]
PAIRS_PER_GROUP = 8

TRAIN_GROUPS = (
    "js_linear_529", "py_linear_529", "js_chain_529", "py_chain_529",
)
DEV_GROUPS = ("js_branch_529", "py_branch_529")
HOLDOUT_GROUPS = (
    "js_nested_529", "py_nested_529", "js_reordered_529", "py_reordered_529",
)
OOD_GROUPS = ("js_async_529", "py_async_529")
ALL_GROUPS = TRAIN_GROUPS + DEV_GROUPS + HOLDOUT_GROUPS + OOD_GROUPS
GROUP_SPLIT = {
    **{group: "train" for group in TRAIN_GROUPS},
    **{group: "dev" for group in DEV_GROUPS},
    **{group: "holdout" for group in HOLDOUT_GROUPS},
    **{group: "ood" for group in OOD_GROUPS},
}


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict[str, Any], *, kind: str) -> dict[str, Any]:
    document = dict(value)
    document.pop("content_sha256", None)
    document["content_sha256"] = digest(document)
    persist_json_then_write(path, document, experiment_id=EXPERIMENT_ID, artifact_kind=kind)
    return document


def read_verified(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    recorded = document.pop("content_sha256", None)
    if not recorded or digest(document) != recorded:
        raise ValueError(f"PG-529 artifact internal hash mismatch: {path}")
    document["content_sha256"] = recorded
    return document


def _opaque_stream_key(seed: int, group: str, pair_index: int, variant: str, salt: int) -> str:
    material = f"{EXPERIMENT_ID}|{int(seed)}|{group}|{int(pair_index)}|{variant}|{int(salt)}".encode("utf-8")
    return "stream_" + hashlib.sha256(material).hexdigest()


def _fresh_row(seed: int, group: str, pair_index: int, variant: str, salt: int) -> dict[str, Any]:
    row = _pg523_fresh_row(seed, group, pair_index, variant, salt)
    source_payload = row.get("_source_payload")
    if not isinstance(source_payload, dict):
        raise ValueError("PG-529 source sidecar missing before causal projection")
    source = str(source_payload.get("source", ""))
    language = str(source_payload.get("language", ""))
    if language == "python":
        graph = ASTCPGBuilder(source, file_path=f"{group}.py").build()
    elif language == "javascript":
        graph = JavaScriptCPGBuilder(source, file_path=f"{group}.js").build()
    else:
        raise ValueError(f"PG-529 unsupported parser language: {language}")
    if graph.diagnostics:
        raise ValueError(f"PG-529 parser diagnostics: {graph.diagnostics}")
    model_input = row["model_input"]
    candidates = [int(value) for value in model_input["candidate_event_indices"]]
    evidence = project_candidate_evidence(
        graph,
        pointers=list(source_payload["pointers"]),
        candidate_event_indices=candidates,
        target_function="process",
    )
    if int(evidence["candidate_count"]) != len(candidates) or not all(
        bool(item.get("evidence_complete")) for item in evidence["candidates"]
    ):
        raise ValueError("PG-529 causal evidence completeness drift")
    source_payload["causal_evidence"] = evidence
    source_payload["causal_evidence_sha256"] = digest(evidence)
    row["_source_payload"] = source_payload
    model_input["stream_key"] = _opaque_stream_key(seed, group, pair_index, variant, salt)
    if set(model_input) - set(ALLOWED_MODEL_KEYS) or set(model_input) & set(FORBIDDEN_MODEL_KEYS):
        raise ValueError("PG-529 model context firewall drift")
    row["context_sha256"] = digest(model_input)
    row["causal_evidence_sha256"] = digest(evidence)
    return row


def build_dataset(output_path: Path, sidecar_dir: Path, *, seed: int = 52900) -> dict[str, Any]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "holdout": [], "ood": []}
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_contexts: set[str] = set()
    seen_sources: set[str] = set()
    for group in ALL_GROUPS:
        split = GROUP_SPLIT[group]
        for pair_index in range(PAIRS_PER_GROUP):
            salt = 0
            while True:
                pair = tuple(
                    _fresh_row(seed, group, pair_index, variant, salt)
                    for variant in ("vulnerable", "fixed")
                )
                contexts = [str(item["context_sha256"]) for item in pair]
                sources = [str(item["human_annotation"]["source_sha256"]) for item in pair]
                if (
                    len(set(contexts)) == 2
                    and not set(contexts) & seen_contexts
                    and len(set(sources)) == 2
                    and not set(sources) & seen_sources
                ):
                    break
                salt += 1
                if salt > 64:
                    raise ValueError(f"PG-529 could not create fresh pair: {group}:{pair_index}")
            seen_contexts.update(contexts)
            seen_sources.update(sources)
            pairs.append(pair)  # type: ignore[arg-type]
            splits[split].extend(pair)

    event_dir = sidecar_dir
    source_dir = sidecar_dir.parent / "pg529_cei_source_audit_sidecars_v1"
    event_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    event_paths: list[str] = []
    source_paths: list[str] = []
    rows = [row for split_rows in splits.values() for row in split_rows]
    for shard_index, pair in enumerate(pairs):
        event_relative = (Path("research") / event_dir.name / f"shard_{shard_index:03d}.json").as_posix()
        source_relative = (Path("research") / source_dir.name / f"shard_{shard_index:03d}.json").as_posix()
        event_rows: dict[str, Any] = {}
        source_rows: dict[str, Any] = {}
        for row in pair:
            episode_id = str(row["episode_id"])
            stream_key = str(row["model_input"]["stream_key"])
            row["model_input"]["stream_sidecar"] = event_relative
            row["audit_source_sidecar"] = {
                "path": source_relative,
                "key": episode_id,
                "source_sha256": str(row["human_annotation"]["source_sha256"]),
            }
            row["context_sha256"] = digest(row["model_input"])
            event_rows[stream_key] = _event_entry(row)
            source_entry = _source_entry(row)
            causal_evidence = source_entry["source_sidecar"]["causal_evidence"]
            row["causal_fact_stats"] = {
                "candidate_count": int(causal_evidence["candidate_count"]),
                "all_complete": bool(all(item.get("evidence_complete") for item in causal_evidence["candidates"])),
                "has_alias_predicate": bool(any(
                    guard.get("predicate_source_node_ids")
                    for item in causal_evidence["candidates"]
                    for guard in item.get("guards", [])
                )),
            }
            source_entry["causal_identifiability_contract"] = {
                "parser_facts_audit_only": True,
                "model_view_unchanged": True,
                "target_in_model_context": False,
                "new_rule_heads": 0,
                "human_reviewable": True,
            }
            source_rows[episode_id] = source_entry
            for key in ("_events", "_paths", "_source_payload", "_review"):
                row.pop(key, None)
        event_doc = _write(
            event_dir / f"shard_{shard_index:03d}.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "schema_version": "pg529-cei-event-sidecar-v1",
                "local_only": True,
                "shard_index": shard_index,
                "rows": event_rows,
                "model_view": {
                    "contains_only": ["anonymous_event_floats", "candidate_event_indices", "parser_path_indices", "bounded_counts"],
                    "source_text": False,
                    "coordinates": False,
                    "labels": False,
                    "evaluator_answer": False,
                },
                "promotion": PROMOTION,
            },
            kind="event_sidecar",
        )
        source_doc = _write(
            source_dir / f"shard_{shard_index:03d}.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "schema_version": "pg529-cei-source-audit-sidecar-v1",
                "local_only": True,
                "shard_index": shard_index,
                "rows": source_rows,
                "model_view": {
                    "readable_by_model": False,
                    "source_text": False,
                    "coordinates": False,
                    "labels": False,
                    "evaluator_answer": False,
                },
                "audit_view": {
                    "raw_source_and_pointers": True,
                    "causal_evidence": True,
                    "human_review_path": True,
                },
                "promotion": PROMOTION,
            },
            kind="source_audit_sidecar",
        )
        event_paths.append((event_dir / f"shard_{shard_index:03d}.json").relative_to(ROOT).as_posix())
        source_paths.append((source_dir / f"shard_{shard_index:03d}.json").relative_to(ROOT).as_posix())

    counts: dict[str, Any] = {
        "train_rows": len(splits["train"]),
        "dev_rows": len(splits["dev"]),
        "holdout_rows": len(splits["holdout"]),
        "ood_rows": len(splits["ood"]),
        "total_rows": len(rows),
        "pair_count": len(pairs),
        "source_group_count": len(ALL_GROUPS),
        "source_group_overlap": 0,
        "source_hash_overlap": 0,
        "exact_context_overlap": 0,
        "unknown_node_type": 0,
        "unknown_relation": 0,
        "implicit_truncation": 0,
        "capacity_overflow": 0,
        "holdout_fit_count": 0,
        "event_sidecar_shards": len(event_paths),
        "source_audit_sidecar_shards": len(source_paths),
        "causal_candidate_facts": sum(
            int(row["causal_fact_stats"]["candidate_count"])
            for row in rows
        ),
        "causal_fact_complete": sum(
            bool(row["causal_fact_stats"]["all_complete"])
            for row in rows
        ),
        "alias_predicate_rows": sum(
            bool(row["causal_fact_stats"]["has_alias_predicate"])
            for row in rows
        ),
    }
    source_hashes = {
        group: digest([row["human_annotation"]["source_sha256"] for row in rows if row["source_group"] == group])
        for group in ALL_GROUPS
    }
    # Sidecar rows are intentionally removed from the public dataset rows;
    # counts above were computed before that removal.
    document = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": "pg529-causal-identifiability-dataset-v1",
        "local_only": True,
        "sampling_seed": int(seed),
        "event_dim": 112,
        "events_per_note": EVENTS_PER_NOTE,
        "max_events": MAX_STREAM_EVENTS,
        "max_notes": MAX_STREAM_NOTES,
        "max_path_events": MAX_PATH_EVENTS,
        "source_groups": {group: GROUP_SPLIT[group] for group in ALL_GROUPS},
        "source_group_hashes": source_hashes,
        "splits": splits,
        "sidecars": {"event_paths": event_paths, "source_audit_paths": source_paths},
        "counts": counts,
        "model_context": {
            "allowed_keys": sorted(ALLOWED_MODEL_KEYS),
            "forbidden_keys": sorted(FORBIDDEN_MODEL_KEYS),
            "contains": ["anonymous_event_floats", "candidate_indices", "parser_path_indices", "bounded_counts"],
            "excludes": ["family", "route", "url", "payload", "raw_response", "label", "bug_kind", "source", "coordinates", "evaluator_answer"],
        },
        "causal_evidence_contract": {
            "facts_in_model_context": False,
            "parser_owned": True,
            "dfg_alias_resolution": True,
            "cfg_dominance": True,
            "effect_parameter_binding": True,
            "return_cfg_reachability": True,
        },
        "promotion": PROMOTION,
    }
    return _write(output_path, document, kind="dataset")
