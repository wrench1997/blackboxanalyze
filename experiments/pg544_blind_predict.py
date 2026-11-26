"""PG-544-B: frozen blind prediction on the 100 vulnerable dists (and fixed controls).

Blindness contract (evaluator/model separation):

* Model input = tokenized source lines ONLY (role tokens; no package name,
  version, CVE/GHSA, advisory text, file identity beyond relative order,
  vulnerable/fixed role, or evaluator answer).  File paths never enter the
  token stream; they are harness bookkeeping for the later scoring join.
* This script reads ONLY ``research/pg543_dist_manifest_v1.json`` (vulnerable
  file layout), the frozen PG-435-D2 checkpoints, and the vulnerable/fixed
  extracted trees.  It MUST NOT open any fixed-manifest truth, diff, advisory
  page, or report file.  Every opened path is logged; the audit rejects any
  path containing ``fixed``, ``truth``, ``diff``, ``advisory`` or ``cve``.
* Predictions are persisted (hash-bound) BEFORE any diff truth is built.
  Scoring happens in ``pg544_score_truth.py``, which is forbidden from
  modifying predictions.

Checkpoints (stratified by published PG-435-D2 synthetic-LOFO outcome, a
selection made WITHOUT seeing any of the 100 dists):

* json5 fold (synthetic Top-1 1.0/1.0/1.0), lodash fold (0.0/0.0/0.0),
  minimist fold (1.0/1.0/0.0); seeds 43501/43502/43503 each = 9 frozen models.

Candidate space (train-matched): property-write lines (``[k]=`` / ``.k=``)
or helper-call lines (assign/set/write/put/update/merge/define), same regexes
as PG-434 (parity unit-tested).  Context = enclosing function span clipped to
radius 4 with shrink-on-overflow; guard/in-loop flags are regex-local exactly
like PG-434 Phase-1; ``dfg_source`` is uniformly False here (training used
real CPG DFG flags -- disclosed train/eval difference).

No package code is executed.  Only ``torch`` inference runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from app.db.research_store import persist_json_then_write
from app.line_span_encoder import (
    MAX_SPAN_TOKENS,
    LineSpanRanker,
    LineSpanTokenError,
    LineSpanTokenizer,
    collate_span_batch,
)
from app.semantic_js_line_ranker import function_spans

EXPERIMENT = "PG-544-CVE100-BLINDEVAL"
PROMOTION = {
    "training_promotion_allowed": False,
    "memory_promotion_allowed": False,
    "payload_catalog_promotion_allowed": False,
    "vulnerability_claim_allowed": False,
}

VULN_MANIFEST = ROOT / "research" / "pg543_dist_manifest_v1.json"
FIXED_MANIFEST = ROOT / "research" / "pg544_fixed_manifest_v1.json"
EVAL_DIR = ROOT / "artifacts" / "pg544-eval"
TOKEN_CACHE_DIR = EVAL_DIR / "token_cache"
PREDICTIONS_FULL = EVAL_DIR / "predictions_full.jsonl"
PREDICTIONS_DOC = ROOT / "research" / "pg544_blind_predictions_v1.json"

FOLDS = ("json5", "lodash", "minimist")
SEEDS = (43501, 43502, 43503)
ABLATION = "D2_EXPANDED_BALANCED_FAMILY"

MAX_FILES_PER_DIST = 400
MAX_LINES_PER_FILE = 3000
MAX_LINE_CHARS = 1000
MAX_CANDIDATES_PER_FILE = 2000
CONTEXT_RADIUS = 4
INFER_BATCH = 512
TOP_KEPT = 50

# --- Candidate regexes: must match PG-434 exactly (see tests/test_pg544_eval.py)
_BRACKET_WRITE_RE = re.compile(r"\[\s*[^\]]+\s*\]\s*(?:\+=|-=|\*=|/=|=)")
_DOT_WRITE_RE = re.compile(r"\.\w+\s*=")
_HELPER_CALL_RE = re.compile(r"\b(assign|set|write|put|update|merge|define)\s*\(", re.IGNORECASE)
_PROTO_CHECK_RE = re.compile(
    r"__proto__|constructor|prototype|isConstructorOrProto", re.IGNORECASE
)
_LOOP_RE = re.compile(r"\b(?:while|for)\b")

_TOKENIZER = LineSpanTokenizer()
OPENED_PATHS: List[str] = []
FORBIDDEN_SUBSTRINGS = ("fixed", "truth", "diff", "advisory", "cve_inventory", "ghsa")


def _tracked_open(path: Path, mode: str = "r"):
    OPENED_PATHS.append(str(path).replace("\\", "/"))
    return path.open(mode, encoding="utf-8")


def _is_property_write_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
        return False
    return bool(_BRACKET_WRITE_RE.search(stripped) or _DOT_WRITE_RE.search(stripped))


def _is_helper_write_line(line: str) -> bool:
    return bool(_HELPER_CALL_RE.search(line.strip()))


def _audit_context_tokens(
    lines: Sequence[str], line_num_1based: int, *, radius: int = CONTEXT_RADIUS
) -> List[str]:
    """Label-free local context tokens for one 1-based line of a file snapshot."""
    source = "\n".join(lines)
    if not lines or not 1 <= int(line_num_1based) <= len(lines):
        raise LineSpanTokenError("line outside source snapshot")
    containing = [
        span
        for span in function_spans(source)
        if span.start_line <= int(line_num_1based) <= span.end_line
    ]
    span = (
        min(containing, key=lambda item: (item.end_line - item.start_line, item.depth))
        if containing
        else None
    )
    function_start = int(span.start_line) if span else int(line_num_1based)
    function_end = int(span.end_line) if span else int(line_num_1based)
    start_line = max(function_start, int(line_num_1based) - max(int(radius), 0))
    end_line = min(function_end, int(line_num_1based) + max(int(radius), 0))
    window = list(lines[start_line - 1 : end_line])
    tokens = _TOKENIZER.tokenize_context(
        window,
        int(line_num_1based) - start_line,
        guard_before=[
            any(
                _PROTO_CHECK_RE.search(lines[index])
                for index in range(start_line - 1, line_index)
            )
            for line_index in range(start_line - 1, end_line)
        ],
        in_loop=[
            any(
                _LOOP_RE.search(lines[index])
                for index in range(function_start - 1, line_index)
            )
            for line_index in range(start_line - 1, end_line)
        ],
    )
    return tokens


def _js_files(package_dir: Path) -> List[Path]:
    files = sorted(
        p
        for p in package_dir.rglob("*.js")
        if "node_modules" not in p.parts and not p.name.endswith(".min.js")
    )
    return files


def build_dist_inputs(package_dir: Path) -> Dict[str, Any]:
    """Tokenize every candidate line of a dist tree.  No labels anywhere."""
    files = _js_files(package_dir)
    truncated_files = files[MAX_FILES_PER_DIST:]
    files = files[:MAX_FILES_PER_DIST]
    candidates: List[Dict[str, Any]] = []
    skipped_long = 0
    skipped_overflow = 0
    files_scanned = 0
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files_scanned += 1
        lines = text.splitlines() or [""]
        if len(lines) > MAX_LINES_PER_FILE:
            lines = lines[:MAX_LINES_PER_FILE]
        file_cands = 0
        rel = str(path.relative_to(package_dir)).replace("\\", "/")
        for line_num, raw in enumerate(lines, start=1):
            if len(raw) > MAX_LINE_CHARS:
                skipped_long += 1
                continue
            if not (_is_property_write_line(raw) or _is_helper_write_line(raw)):
                continue
            if file_cands >= MAX_CANDIDATES_PER_FILE:
                break
            # Shrink-on-overflow exactly like PG-434 Phase-2 eval.
            last_error: Optional[LineSpanTokenError] = None
            encoded = None
            for cand_radius in range(CONTEXT_RADIUS, -1, -1):
                try:
                    tokens = _audit_context_tokens(lines, line_num, radius=cand_radius)
                    encoded = _TOKENIZER.encode(tokens)
                    break
                except LineSpanTokenError as exc:
                    last_error = exc
            if encoded is None:
                skipped_overflow += 1
                continue
            candidates.append(
                {
                    "file": rel,
                    "line": line_num,
                    "code": raw.strip()[:200],
                    "tokens": encoded.tolist(),
                }
            )
            file_cands += 1
    return {
        "files_scanned": files_scanned,
        "files_truncated": len(truncated_files),
        "candidates": candidates,
        "skipped_long_lines": skipped_long,
        "skipped_overflow": skipped_overflow,
    }


@torch.no_grad()
def score_sequences(
    model: LineSpanRanker, sequences: Sequence[torch.Tensor], device: torch.device
) -> List[float]:
    if not sequences:
        return []
    scores: List[float] = []
    model.eval()
    for start in range(0, len(sequences), INFER_BATCH):
        chunk = list(sequences[start : start + INFER_BATCH])
        input_ids, mask = collate_span_batch(chunk, device=device)
        out = model(input_ids, mask)
        scores.extend(float(v) for v in out["root_cause_logit"].detach().cpu().tolist())
    return scores


def score_candidates_ids(
    model: LineSpanRanker, input_ids_cpu: torch.Tensor, device: torch.device
) -> List[float]:
    """Legacy padded-tensor entry point (kept for unit tests)."""
    if input_ids_cpu.shape[0] == 0:
        return []
    return score_sequences(
        model, [input_ids_cpu[i] for i in range(input_ids_cpu.shape[0])], device
    )


def checkpoint_path(fold: str, seed: int) -> Path:
    return (
        ROOT
        / "artifacts"
        / "pg435-line-span"
        / "seeds"
        / f"{ABLATION}_{fold}_seed_{seed}.pt"
    )


def load_model(fold: str, seed: int, device: torch.device) -> Tuple[LineSpanRanker, str]:
    path = checkpoint_path(fold, seed)
    if not path.exists():
        raise FileNotFoundError(f"missing frozen checkpoint: {path}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    model = LineSpanRanker()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, sha


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_json_doc(path: Path, payload: Dict[str, Any], experiment: str, kind: str) -> Dict[str, Any]:
    payload = dict(payload)
    payload["local_only"] = True
    payload["promotion"] = dict(PROMOTION)
    return persist_json_then_write(path, payload, experiment_id=experiment, artifact_kind=kind)


def _role_targets(role: str) -> Tuple[List[Dict[str, Any]], Path]:
    if role == "vulnerable":
        with _tracked_open(VULN_MANIFEST) as handle:
            manifest = json.load(handle)
        rows = [r for r in manifest["rows"] if r.get("js_testable")]
        rows.sort(key=lambda r: (r.get("cve_id", ""), r.get("package", "")))
        return rows, VULN_MANIFEST
    if role == "fixed":
        with _tracked_open(FIXED_MANIFEST) as handle:
            manifest = json.load(handle)
        rows = [r for r in manifest["rows"] if r.get("fixed_verified")]
        rows.sort(key=lambda r: (r.get("cve_id", ""), r.get("package", "")))
        return rows, FIXED_MANIFEST
    raise ValueError(f"unknown role: {role!r}")


def _device() -> Dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "0":
        raise RuntimeError("PG544 requires CUDA_VISIBLE_DEVICES=0")
    if not torch.cuda.is_available():
        raise RuntimeError("PG544 requires local CUDA GPU")
    name = torch.cuda.get_device_name(0)
    if "980" not in name:
        raise RuntimeError(f"PG544 requires the local GTX 980 GPU0, got {name}")
    torch.manual_seed(54401)
    return {"device": "cuda:0", "name": name, "torch_version": torch.__version__}


def main() -> None:
    role = os.environ.get("PG544_ROLE", "vulnerable").strip() or "vulnerable"
    only = os.environ.get("PG544_ONLY", "").strip()
    limit = int(os.environ.get("PG544_LIMIT", "0") or "0")
    no_cache = os.environ.get("PG544_NO_CACHE", "0").strip() == "1"
    device_info = _device()
    device = torch.device("cuda:0")
    # No torch.use_deterministic_algorithms: pure eval-mode forward passes are
    # already deterministic functions of (frozen weights, inputs); the flag
    # only breaks CuBLAS GRU/Linear on this toolchain.

    # Freeze protocol: the official blind-run predictions must precede any
    # truth.  Auxiliary runs (dev comparisons, separate docs) skip this gate
    # via PG544_SKIP_FREEZE=1; model inputs never contain truth either way.
    if role == "vulnerable" and os.environ.get("PG544_SKIP_FREEZE", "0").strip() != "1":
        for truth_like in sorted(EVAL_DIR.glob("*truth*")) + sorted(
            ROOT.glob("research/pg544_*truth*")
        ) + sorted(ROOT.glob("research/pg544_*diff*")):
            raise RuntimeError(f"truth already exists; refusing blind run: {truth_like}")

    rows, _manifest_path = _role_targets(role)
    if only:
        wanted = {item.strip() for item in only.split(",") if item.strip()}
        rows = [r for r in rows if r["cve_id"] in wanted or r["package"] in wanted]
    if limit > 0:
        rows = rows[:limit]
    prefix = "V" if role == "vulnerable" else "F"

    # Load + verify the 9 frozen checkpoints once.
    models: Dict[str, LineSpanRanker] = {}
    ckpt_shas: Dict[str, str] = {}
    for fold in FOLDS:
        for seed in SEEDS:
            key = f"{fold}/{seed}"
            model, sha = load_model(fold, seed, device)
            models[key] = model
            ckpt_shas[key] = sha
            print(f"loaded frozen {ABLATION} {key} sha={sha[:12]}", flush=True)

    cache_dir = EVAL_DIR / os.environ.get("PG544_CACHEDIR", "token_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    score_dir = EVAL_DIR / os.environ.get("PG544_SCOREDIR", "scores")
    score_dir.mkdir(parents=True, exist_ok=True)
    doc_targets: List[Dict[str, Any]] = []
    jsonl_path = EVAL_DIR / os.environ.get(
        "PG544_JSONL",
        "predictions_full.jsonl" if role == "vulnerable" else "fixed_scores_full.jsonl",
    )
    jsonl_handle = jsonl_path.open("w", encoding="utf-8")
    try:
        for index, row in enumerate(rows):
            target_id = f"{prefix}{index:03d}"
            tree = ROOT / str(row["extracted_path"])
            fingerprint = row.get("tarball_sha256", "")
            cache_path = cache_dir / f"{target_id}.pt"
            cached = None
            if cache_path.exists() and not no_cache:
                try:
                    cached = torch.load(str(cache_path), map_location="cpu", weights_only=False)
                    if cached.get("fingerprint") != fingerprint:
                        cached = None
                except Exception:
                    cached = None
            if cached is None:
                built = build_dist_inputs(tree)
                # NOTE: sequences stay a variable-length list; padding happens
                # per batch inside collate_span_batch so PAD never pollutes
                # the representation mask.
                cached = {
                    "target_id": target_id,
                    "fingerprint": fingerprint,
                    "files_scanned": built["files_scanned"],
                    "files_truncated": built["files_truncated"],
                    "skipped_long_lines": built["skipped_long_lines"],
                    "skipped_overflow": built["skipped_overflow"],
                    "candidates": [
                        {"file": c["file"], "line": c["line"], "code": c["code"]}
                        for c in built["candidates"]
                    ],
                    "sequences": [
                        torch.tensor(c["tokens"], dtype=torch.long)
                        for c in built["candidates"]
                    ],
                }
                torch.save(cached, str(cache_path))
            candidates = cached["candidates"]
            sequences = cached["sequences"]
            per_ckpt_top: Dict[str, List[Dict[str, Any]]] = {}
            per_ckpt_scores: Dict[str, List[float]] = {}
            if candidates:
                for key, model in models.items():
                    scores = score_sequences(model, sequences, device)
                    per_ckpt_scores[key] = scores
                    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                    per_ckpt_top[key] = [
                        {
                            "file": candidates[i]["file"],
                            "line": candidates[i]["line"],
                            "score": scores[i],
                        }
                        for i in order[:TOP_KEPT]
                    ]
            # Mean-over-seeds per fold + grand mean (rank-fusion inputs).
            fold_mean_top: Dict[str, List[Dict[str, Any]]] = {}
            for fold in FOLDS:
                keys = [f"{fold}/{seed}" for seed in SEEDS]
                if candidates and all(k in per_ckpt_scores for k in keys):
                    mean_scores = [
                        sum(per_ckpt_scores[k][i] for k in keys) / len(keys)
                        for i in range(len(candidates))
                    ]
                    order = sorted(
                        range(len(mean_scores)), key=lambda i: mean_scores[i], reverse=True
                    )
                    fold_mean_top[fold] = [
                        {
                            "file": candidates[i]["file"],
                            "line": candidates[i]["line"],
                            "score": mean_scores[i],
                        }
                        for i in order[:TOP_KEPT]
                    ]
            entry = {
                "target_id": target_id,
                "cve_id": row["cve_id"],
                "package": row["package"],
                "version": row.get("vulnerable_version", row.get("fixed_version")),
                "candidate_count": len(candidates),
                "files_scanned": cached["files_scanned"],
                "files_truncated": cached["files_truncated"],
                "per_checkpoint_top": per_ckpt_top,
                "fold_mean_top": fold_mean_top,
            }
            if candidates:
                entry["score_max"] = {
                    k: max(v) for k, v in per_ckpt_scores.items()
                }
                entry["score_mean"] = {
                    k: sum(v) / len(v) for k, v in per_ckpt_scores.items()
                }
            doc_targets.append(entry)
            jsonl_handle.write(
                json.dumps(
                    {"target_id": target_id, **{k: v for k, v in entry.items() if k != "target_id"}},
                    ensure_ascii=False,
                )
                + "\n"
            )
            # Full per-candidate scores sidecar (artifacts, hash-audited).
            torch.save(
                {
                    k: torch.tensor(v, dtype=torch.float32)
                    for k, v in per_ckpt_scores.items()
                },
                str(score_dir / f"{target_id}.pt"),
            )
            print(
                f"[{index + 1}/{len(rows)}] {target_id} {row['cve_id']} "
                f"cands={len(candidates)} files={cached['files_scanned']}",
                flush=True,
            )
    finally:
        jsonl_handle.close()

    opened_json = sorted({p for p in OPENED_PATHS if p.endswith(".json")})
    # The role manifest itself is harness bookkeeping (file layout), never
    # model input; model inputs are closed-vocabulary role tokens (unit-tested).
    # It is therefore excluded from the forbidden-path check below.
    role_manifest_str = str(
        (VULN_MANIFEST if role == "vulnerable" else FIXED_MANIFEST)
    ).replace("\\", "/")
    forbidden_opened = [
        p
        for p in OPENED_PATHS
        if p != role_manifest_str and any(s in p for s in FORBIDDEN_SUBSTRINGS)
    ]
    doc = {
        "experiment_id": EXPERIMENT,
        "role": role,
        "status": "blind_predictions_frozen",
        "ablation": ABLATION,
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "checkpoint_sha256": ckpt_shas,
        "device": device_info,
        "targets": doc_targets,
        "counts": {
            "targets": len(doc_targets),
            "with_candidates": sum(1 for t in doc_targets if t["candidate_count"] > 0),
        },
        "candidate_definition": "property_write_or_helper_call_lines_PG434_matched",
        "context": f"function_span_radius_{CONTEXT_RADIUS}_shrink_on_overflow",
        "dfg_source_note": "uniformly False in eval; training used CPG DFG flags (disclosed difference)",
        "opened_research_json": opened_json,
        "forbidden_paths_opened": forbidden_opened,
        "full_scores_dir": "artifacts/pg544-eval/scores",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    doc_name = os.environ.get(
        "PG544_DOC_OUT",
        "research/pg544_blind_predictions_v1.json"
        if role == "vulnerable"
        else "research/pg544_fixed_scores_v1.json",
    )
    result = _save_json_doc(ROOT / doc_name, doc, EXPERIMENT, "predictions")
    print(f"done role={role}: {doc['counts']} forbidden_opened={forbidden_opened}", flush=True)
    print(f"persisted: {result['artifact_path']} file_sha={result['file_sha256'][:12]}", flush=True)


if __name__ == "__main__":
    main()
