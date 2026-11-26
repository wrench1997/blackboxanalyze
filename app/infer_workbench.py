"""PG-581-INFER: inference workbench backend (read-only evidence + verdicts).

Serves the frozen blind-eval evidence (PG-544 D2, PG-545 CCMR) and the PG-580
mining pairs to researchers with full detail:

* overview / targets / target detail (Top-K, per-seed spread, diff stats);
* bounded source windows from the local extracted trees (allowlisted roots,
  no execution, caps enforced);
* researcher verdicts (confirm/challenge/unsure + note) appended to a
  sha-chained local JSONL ledger (opinions, not evidence claims).

Nothing here runs models, executes package code, or mutates experiment
artifacts.  The 100 blind-eval CVEs stay evaluation-only; the workbench only
reads their frozen predictions.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"


def logic_repair_status() -> Dict[str, Any]:
    """Bounded status for the evidence/paired-model successor, not a fake run."""
    path = RESEARCH / "pg584_logic_pairs_report_v1.json"
    behavior_path = RESEARCH / "pg584_behavior_label_completion_report_v1.json"
    behavior_audit_path = RESEARCH / "pg584_behavior_label_completion_audit_v1.json"
    behavior_queue_path = RESEARCH / "pg584_behavior_review_queue_v1.json"
    reannotation_path = RESEARCH / "pg584_behavior_reannotation_report_v1.json"
    acquisition_path = RESEARCH / "pg584_behavior_witness_acquisition_report_v1.json"
    independent_path = RESEARCH / "pg584_independent_behavior_v3.json"
    observation_report_path = RESEARCH / "pg584_behavior_observations_report_v1.json"
    independent = {}
    if independent_path.exists():
        try:
            independent = json.loads(independent_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            independent = {"status": "independent_report_unreadable"}
    report = {}
    error = None
    if path.exists():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            error = "report_unreadable"
    behavior_report = {}
    behavior_error = None
    if behavior_path.exists():
        try:
            behavior_report = json.loads(behavior_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            behavior_error = "behavior_report_unreadable"
    behavior_audit = {}
    if behavior_audit_path.exists():
        try:
            behavior_audit = json.loads(behavior_audit_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            behavior_audit = {"status": "audit_unreadable"}
    behavior_queue = {}
    if behavior_queue_path.exists():
        try:
            behavior_queue = json.loads(behavior_queue_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            behavior_queue = {"status": "queue_unreadable"}
    reannotation = {}
    if reannotation_path.exists():
        try:
            reannotation = json.loads(reannotation_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            reannotation = {"status": "reannotation_unreadable"}
    acquisition = {}
    if acquisition_path.exists():
        try:
            acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            acquisition = {"status": "acquisition_unreadable"}
    observation_report = {}
    if observation_report_path.exists():
        try:
            observation_report = json.loads(observation_report_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            observation_report = {"status": "observation_report_unreadable"}
    observation_count = observation_report.get(
        "behavior_annotation_count", acquisition.get("behavior_observation_count", 0)
    )
    observation_coverage = observation_report.get(
        "behavior_annotation_coverage", acquisition.get("behavior_observation_coverage", 0.0)
    )
    checks = dict(report.get("repair_checks", {}))
    if behavior_report:
        checks.update({
            "behavior_label_coverage": behavior_report.get("behavior_label_coverage", 0.0),
            "behavior_oracle_gate": behavior_report.get("behavior_oracle_gate", False),
            "model_input_gate": behavior_report.get("model_input_gate", False),
            "real_pair_training_ready": behavior_report.get("training_ready", False),
            "behavior_review_queue_count": behavior_queue.get("unknown_count", 0),
            "behavior_review_queue_ready": behavior_queue.get("status") == "queue_empty",
            "code_behavior_annotation_coverage": reannotation.get("code_behavior_annotation_coverage", 0.0),
            "code_behavior_annotation_gate": reannotation.get("training_ready", False),
            "source_adapter_scope_count": acquisition.get("adapter_scope_count", 0),
            "source_behavior_witness_count": acquisition.get("behavior_witness_count", 0),
            "behavior_observation_count": observation_count,
            "behavior_observation_coverage": observation_coverage,
            "behavior_observation_status": observation_report.get("status", "not_run"),
            "source_behavior_witness_coverage": acquisition.get("behavior_witness_coverage", 0.0),
            "source_behavior_witness_status": acquisition.get("status", "not_run"),
        })
    status = behavior_report.get("status") if behavior_report else (error or report.get("status", "not_run"))
    architecture = ["源码（仅解析与审计侧）", "匿名语法：算子／分支／局部引用", "有序逻辑窗口记忆",
                     "CFG/DFG/CALL 与变量绑定", "逻辑二分类＋漏洞/修复对比", "独立行为证据核验"]
    if behavior_report:
        architecture.insert(-1, "293 对独立行为 evidence receipt")
    if behavior_queue.get("unknown_count", 0):
        architecture.insert(-1, f"{behavior_queue['unknown_count']} 条行为证据待补")
    if reannotation:
        architecture.insert(-1, f"代码级双侧 witness {reannotation.get('code_behavior_annotation_count', 0)}/293")
    if acquisition:
        architecture.insert(-1, f"source-first adapter witness {acquisition.get('behavior_witness_count', 0)}/293")
    if independent:
        architecture = ["源码（仅解析与审计侧）", "匿名语法＋CFG/DFG/CALL绑定",
                        "独立容器双版本执行＋正常功能对照",
                        f"双观测核验 {independent.get('verified_count', 0)}/293",
                        "行为标签与根因监督分开", "293对完成后A800训练"]
    return {
        "experiment_id": "PG-584-LOGIC-PAIRS",
        "status": independent.get("status") or behavior_error or status,
        "input_contract": "anonymous-logic-syntax-v1",
        "legacy_checkpoint_compatible": False,
        "checks": checks,
        "trained": bool(report.get("trained", False)),
        "diagnostic_training": {k: report.get("diagnostic_training", {}).get(k)
                                for k in ("device", "iterations", "pairs", "initial_loss", "final_loss", "checkpoint_sha256")},
        "holdout": report.get("holdout"),
        "total_pairs": behavior_report.get("pair_count", report.get("total_pairs")),
        "real_pair_training_ready": behavior_report.get("training_ready", report.get("real_pair_training_ready", False)),
        "behavior_label_completion": {
            "independent_verified_count": independent.get("verified_count", 0),
            "independent_processed_count": independent.get("processed_count", 0),
            "independent_pending_count": independent.get("pending_count", 293),
            "independent_status": independent.get("status", "not_run"),
            "experiment_id": behavior_report.get("experiment_id", "PG-584-BEHAVIOR-LABELS-R1"),
            "status": behavior_report.get("status", "not_run"),
            "pair_count": behavior_report.get("pair_count"),
            "behavior_trainable_pair_count": behavior_report.get("behavior_trainable_pair_count"),
            "model_compatible_pair_count": behavior_report.get("trainable_pair_count"),
            "coverage": behavior_report.get("behavior_label_coverage"),
            "unknown_count": (behavior_report.get("pair_count") or 0) - (behavior_report.get("behavior_trainable_pair_count") or 0),
            "training_ready": bool(behavior_report.get("training_ready", False)),
            "training_started": bool(behavior_report.get("training_started", False)),
            "review_queue_count": behavior_queue.get("unknown_count"),
            "review_queue_status": behavior_queue.get("status", "not_run"),
            "review_queue_high_priority_count": (behavior_queue.get("priority_counts") or {}).get("high", 0),
            "code_behavior_annotation_count": reannotation.get("code_behavior_annotation_count", 0),
            "code_behavior_annotation_coverage": reannotation.get("code_behavior_annotation_coverage", 0.0),
            "code_behavior_annotation_status": reannotation.get("status", "not_run"),
            "code_behavior_annotation_gate": reannotation.get("training_ready", False),
            "source_adapter_scope_count": acquisition.get("adapter_scope_count", 0),
            "source_behavior_witness_count": acquisition.get("behavior_witness_count", 0),
            "behavior_observation_count": observation_count,
            "behavior_observation_coverage": observation_coverage,
            "behavior_observation_status": observation_report.get("status", "not_run"),
            "source_behavior_witness_coverage": acquisition.get("behavior_witness_coverage", 0.0),
            "source_behavior_witness_status": acquisition.get("status", "not_run"),
            "source_behavior_witness_report_sha256": hashlib.sha256(acquisition_path.read_bytes()).hexdigest() if acquisition_path.exists() else None,
            "audit_status": behavior_audit.get("status", "not_run"),
            "report_sha256": hashlib.sha256(behavior_path.read_bytes()).hexdigest() if behavior_path.exists() else None,
            "audit_sha256": hashlib.sha256(behavior_audit_path.read_bytes()).hexdigest() if behavior_audit_path.exists() else None,
            "review_queue_sha256": hashlib.sha256(behavior_queue_path.read_bytes()).hexdigest() if behavior_queue_path.exists() else None,
        },
        "architecture": architecture,
        "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
        "behavior_report_sha256": hashlib.sha256(behavior_path.read_bytes()).hexdigest() if behavior_path.exists() else None,
        "review_queue_sha256": hashlib.sha256(behavior_queue_path.read_bytes()).hexdigest() if behavior_queue_path.exists() else None,
        "reannotation_report_sha256": hashlib.sha256(reannotation_path.read_bytes()).hexdigest() if reannotation_path.exists() else None,
        "acquisition_report_sha256": hashlib.sha256(acquisition_path.read_bytes()).hexdigest() if acquisition_path.exists() else None,
        "behavior_observation_report_sha256": hashlib.sha256(observation_report_path.read_bytes()).hexdigest() if observation_report_path.exists() else None,
        "legacy_note": "当前模型输入仅匿名逻辑与图关系，名称、源码字节和CVE不入模；旧字节输入检查点不兼容。双侧行为核验与根因定位分别计数，当前数据尚未补齐，A800训练未启动。",
    }

EXPERIMENT = "PG-581-INFER"

CODE_ROOTS = {
    "dist": ROOT / "artifacts" / "pg543-js-dist",
    "fixed": ROOT / "artifacts" / "pg543-js-fixed",
    "mine_vuln": ROOT / "artifacts" / "pg580-train-pairs" / "vuln",
    "mine_fixed": ROOT / "artifacts" / "pg580-train-pairs" / "fixed",
}
TEXT_EXTENSIONS = {".js", ".cjs", ".mjs", ".ts", ".tsx", ".json", ".md", ".txt"}
MAX_FILE_BYTES = 500 * 1024
MAX_RADIUS = 30

VERDICTS_PATH = RESEARCH / "pg581_infer_verdicts.jsonl"

LANES = {
    "d2": {
        "title": "PG-544 D2 LineSpan (9 ckpts)",
        "predictions": "pg544_blind_predictions_v1.json",
        "fixed_scores": "pg544_fixed_scores_v1.json",
        "truth": "pg544_diff_truth_v1.json",
        "report": "pg544_score_report_v1.json",
        "audit": "pg544_score_audit_v1.json",
        "folds": ["json5", "lodash", "minimist"],
    },
    "ccmr": {
        "title": "PG-545 CCMR-A1 (3 seeds)",
        "predictions": "pg545_ccmr_predictions_v1.json",
        "fixed_scores": None,
        "truth": "pg545_ccmr_truth_v1.json",
        "report": "pg545_ccmr_score_report_v1.json",
        "audit": "pg545_ccmr_score_audit_v1.json",
        "folds": ["A1"],
    },
    "nm": {
        "title": "PG-581 NM hierarchical (1 seed)",
        "predictions": "pg581_nm_g3_predictions_v1.json",
        "fixed_scores": "pg581_nm_g3_fixed_scores_v1.json",
        "truth": "pg581_nm_g3_truth_v1.json",
        "report": "pg581_nm_g3_report_v1.json",
        "audit": "pg581_nm_g3_audit_v1.json",
        "folds": ["NM"],
    },
    "hrl": {
        "title": "PG-583 HRL cascade L1-L2-L3",
        "predictions": "pg583_hrl_g3_predictions_v1.json",
        "fixed_scores": "pg581_nm_g3_fixed_scores_v1.json",
        "truth": "pg583_hrl_g3_truth_v1.json",
        "report": "pg583_hrl_g3_report_v1.json",
        "audit": "pg583_hrl_g3_audit_v1.json",
        "folds": ["HRL"],
    },
}


def _read(name: str) -> Dict[str, Any]:
    return json.loads((RESEARCH / name).read_text(encoding="utf-8"))


def _sha6(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _doc_sha(name: str) -> Optional[str]:
    path = RESEARCH / name
    return _sha6(path) if path.exists() else None


def _device_name(device: Any) -> Optional[str]:
    if isinstance(device, dict):
        return device.get("name")
    return device if isinstance(device, str) else None


def overview() -> Dict[str, Any]:
    lanes: Dict[str, Any] = {}
    for lane, spec in LANES.items():
        report = _read(spec["report"])
        predictions = _read(spec["predictions"])
        lanes[lane] = {
            "title": spec["title"],
            "status": report.get("status"),
            "counts": report.get("counts"),
            "metrics": report.get("metrics"),
            "limitation": report.get("limitation"),
            "evidence": {
                "checkpoint_sha256": predictions.get("checkpoint_sha256"),
                "forbidden_paths_opened": predictions.get("forbidden_paths_opened", []),
                "created_at": predictions.get("created_at"),
                "device": _device_name(predictions.get("device")),
                "candidate_definition": predictions.get("candidate_definition"),
            },
            "shas": {k: _doc_sha(v) for k, v in spec.items() if k in (
                "predictions", "fixed_scores", "truth", "report", "audit") and v},
        }
    mining_report = _read("pg580_mining_report_v1.json")
    mining_audit = _read("pg580_mining_audit_v1.json")
    verdicts = _verdicts()
    return {
        "experiment_id": EXPERIMENT,
        "lanes": lanes,
        "mining": {
            "counts": mining_report.get("counts"),
            "target_met": mining_report.get("target_met"),
            "audit_status": mining_audit.get("status"),
            "label_precision": mining_audit.get("estimated_label_precision"),
            "shas": {
                "pairs": _doc_sha("pg580_mined_pairs_v1.json"),
                "report": _doc_sha("pg580_mining_report_v1.json"),
                "audit": _doc_sha("pg580_mining_audit_v1.json"),
                "pool": _doc_sha("pg580_mining_pool_v1.json"),
            },
        },
        "verdicts": {"count": len(verdicts), "head_sha": _verdicts_head()},
    }


def targets(lane: str) -> List[Dict[str, Any]]:
    if lane == "mine":
        pairs = _read("pg580_mined_pairs_v1.json")["pairs"]
        audit = _read("pg580_mining_audit_v1.json").get("verdicts", {})
        return [{
            "target_id": f"M{i:03d}",
            "cve_id": p["cve_id"],
            "package": p["package"],
            "vulnerable_version": p.get("vulnerable_version"),
            "fixed_version": p.get("fixed_version"),
            "removed_lines": p.get("removed_lines"),
            "changed_files": p.get("changed_files"),
            "regex_candidates": p.get("regex_candidates"),
            "audit_verdict": audit.get(p["cve_id"]),
        } for i, p in enumerate(pairs)]
    spec = LANES[lane]
    predictions = _read(spec["predictions"])["targets"]
    report_rows = {r["target_id"]: r for r in _read(spec["report"])["rows"]}
    out = []
    for t in predictions:
        row = report_rows.get(t["target_id"], {})
        out.append({
            "target_id": t["target_id"],
            "cve_id": t["cve_id"],
            "package": t["package"],
            "version": t.get("version"),
            "candidate_count": t.get("candidate_count"),
            "slices_kept": t.get("slices_kept"),
            "status": row.get("status", "predicted"),
            "scored": bool(row.get("scored")),
            "per_fold": row.get("per_fold"),
            "diff_stats": row.get("diff_stats"),
        })
    return out


def _slug_of(manifest_name: str, key: tuple, field: str) -> Optional[str]:
    try:
        rows = _read(manifest_name)["rows"]
    except (OSError, KeyError):
        return None
    for r in rows:
        if (r.get("cve_id"), r.get("package")) == key:
            path = str(r.get(field, ""))
            parts = path.replace("\\", "/").split("/")
            return parts[-2] if len(parts) >= 2 else None
    return None


def target_detail(lane: str, target_id: str) -> Dict[str, Any]:
    if lane == "mine":
        pairs = _read("pg580_mined_pairs_v1.json")["pairs"]
        index = int(target_id[1:])
        p = pairs[index]
        audit = _read("pg580_mining_audit_v1.json")
        return {
            "lane": lane, "target_id": target_id, "pair": p,
            "audit_verdict": audit.get("verdicts", {}).get(p["cve_id"]),
            "code_roots": {"vuln": "mine_vuln", "fixed": "mine_fixed"},
            "slug": p["vuln_path"].split("/")[-2],
            "fixed_slug": p["fixed_path"].split("/")[-2],
        }
    spec = LANES[lane]
    predictions = {t["target_id"]: t for t in _read(spec["predictions"])["targets"]}
    t = predictions[target_id]
    report_rows = {r["target_id"]: r for r in _read(spec["report"])["rows"]}
    truth_rows = {r["target_id"]: r for r in _read(spec["truth"])["records"]}
    row = report_rows.get(target_id, {})
    truth = (truth_rows.get(target_id) or {}).get("truth", {})
    detail: Dict[str, Any] = {
        "lane": lane,
        "target_id": target_id,
        "cve_id": t["cve_id"],
        "package": t["package"],
        "version": t.get("version"),
        "candidate_count": t.get("candidate_count"),
        "status": row.get("status", "predicted"),
        "diff_stats": row.get("diff_stats"),
        "per_fold": row.get("per_fold"),
        "fold_mean_top": t.get("fold_mean_top"),
        "per_checkpoint_top": {
            k: v[:5] for k, v in (t.get("per_checkpoint_top") or {}).items()
        },
        "score_max": t.get("score_max"),
        "truth": truth,
        "code_root": "dist",
        "slug": _slug_of("pg543_dist_manifest_v1.json", (t["cve_id"], t["package"]), "extracted_path"),
        "fixed_slug": _slug_of("pg544_fixed_manifest_v1.json", (t["cve_id"], t["package"]), "extracted_path"),
    }
    return detail


def code_window(root: str, slug: str, rel: str, center: int, radius: int = 8) -> Dict[str, Any]:
    base = CODE_ROOTS.get(root)
    if base is None:
        raise ValueError("unknown code root")
    pkg = (base / slug / "package").resolve()
    try:
        pkg.relative_to(base.resolve())
    except ValueError:
        raise ValueError("path escapes code root")
    if not rel:
        listed = sorted(
            str(p.relative_to(pkg)).replace("\\", "/")
            for p in pkg.rglob("*.js")
            if "node_modules" not in p.parts and not p.name.endswith(".min.js")
        )[:200]
        return {"root": root, "slug": slug, "listing": listed, "total": len(listed)}
    if os.path.isabs(rel):
        raise ValueError("relative path required")
    radius = max(1, min(int(radius), MAX_RADIUS))
    candidate = (base / slug / "package" / rel).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        raise ValueError("path escapes code root")
    if candidate.suffix not in TEXT_EXTENSIONS:
        raise ValueError("unsupported file type")
    if not candidate.is_file() or candidate.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("file unavailable or too large")
    lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    center = max(1, min(int(center), max(total, 1)))
    start = max(1, center - radius)
    end = min(total, center + radius)
    return {
        "root": root, "slug": slug, "rel": rel,
        "center": center, "start": start, "end": end, "total_lines": total,
        "truncated": total > 0 and (start > 1 or end < total),
        "lines": [{"n": n, "code": lines[n - 1][:500]} for n in range(start, end + 1)],
    }


def _verdicts() -> List[Dict[str, Any]]:
    if not VERDICTS_PATH.exists():
        return []
    rows = []
    for line in VERDICTS_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _verdicts_head() -> Optional[str]:
    rows = _verdicts()
    return rows[-1]["sha"][:12] if rows else None


def append_verdict(payload: Dict[str, Any]) -> Dict[str, Any]:
    lane = str(payload.get("lane", ""))
    target_id = str(payload.get("target_id", ""))
    verdict = str(payload.get("verdict", ""))
    note = str(payload.get("note", ""))[:500]
    rank = payload.get("rank")
    if lane not in ("d2", "ccmr", "mine", "nm", "hrl"):
        raise ValueError("unknown lane")
    if verdict not in ("confirm", "challenge", "unsure"):
        raise ValueError("verdict must be confirm|challenge|unsure")
    if not target_id:
        raise ValueError("target_id required")
    rows = _verdicts()
    prev = rows[-1]["sha"] if rows else "GENESIS"
    record = {
        "seq": len(rows) + 1,
        "ts": datetime.now(timezone.utc).isoformat(),
        "lane": lane, "target_id": target_id, "rank": rank,
        "verdict": verdict, "note": note, "prev_sha": prev,
    }
    record["sha"] = hashlib.sha256(
        json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    VERDICTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with VERDICTS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


__all__ = ["CODE_ROOTS", "append_verdict", "code_window", "overview", "target_detail", "targets"]
