"""Audit integrity and image binding of the frozen v35 evaluator source bundle.

This audit verifies only that the extracted, evaluator-only files still match
their manifest and pinned container images. It does not attest an upstream Git
commit, establish vulnerability labels, contact a target, or create TRAIN data.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import re
from pathlib import Path, PurePosixPath


EXPECTED_IMAGES = {
    "dvna": "appsecco/dvna@sha256:2657051b73ac8f879d3a3b419b4618d98e4596a0fe27f8e91582c403541ef1b0",
    "webgoat": "webgoat/webgoat@sha256:070c2c307ca0fa581ed93cff8ff0338a423fd285ee82c4894719971a55702198",
    "pwnshop": "ghcr.io/ctfsec/pwnshop@sha256:ab639c128e220670d8af209401fc534ad5cf1904f286ab028a17986355eea4df",
}
EXPECTED_SOURCE_FILE_COUNTS = {"dvna": 66, "webgoat": 1, "pwnshop": 42}
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
GIT_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")


def _json_file(path: Path, errors: list[str], label: str):
    try:
        raw = path.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest()
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        errors.append(f"{label}_unreadable_or_invalid")
        return None, None


def _safe_manifest_path(root: Path, target: str, value: object) -> Path | None:
    if not isinstance(value, str):
        return None
    relative = PurePosixPath(value)
    expected_prefix = PurePosixPath("evaluator_sources") / target
    if (relative.is_absolute() or ".." in relative.parts or "\\" in value or
            ":" in value or "\x00" in value or
            relative.parts[:2] != expected_prefix.parts or len(relative.parts) < 3):
        return None
    candidate = root.joinpath(*relative.parts)
    try:
        resolved_root = root.resolve(strict=True)
        # Reject symlinks in every path component, not just the final file.
        current = root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                return None
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(resolved_root)
    except (OSError, ValueError):
        return None
    if candidate.is_symlink() or not resolved.is_file():
        return None
    return resolved


def audit_v35_source_inventory(root: Path) -> dict:
    """Verify the frozen source bundle against its manifest and pinned image names."""
    root = Path(root)
    errors: list[str] = []
    target_path = root / "target_inventory.json"
    source_path = root / "embedded_source_inventory.json"
    target_doc, target_digest = _json_file(target_path, errors, "target_inventory")
    source_doc, source_digest = _json_file(source_path, errors, "embedded_source_inventory")

    target_rows = target_doc.get("targets") if isinstance(target_doc, dict) else None
    if not isinstance(target_rows, list):
        errors.append("target_inventory_targets_invalid")
        target_rows = []
    targets: dict[str, dict] = {}
    for row in target_rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            errors.append("target_inventory_row_invalid")
            continue
        if row["name"] in targets:
            errors.append("target_inventory_duplicate_name")
            continue
        targets[row["name"]] = row
    if set(targets) != set(EXPECTED_IMAGES):
        errors.append("target_inventory_target_set_mismatch")
    for name, image in EXPECTED_IMAGES.items():
        row = targets.get(name)
        expected_id = "sha256:" + image.rsplit("@sha256:", 1)[-1]
        if not row or row.get("image") != image or row.get("image_id") != expected_id:
            errors.append(f"target_image_pin_mismatch:{name}")

    expected_source_keys = {"target", "image", "extraction", "source_binding",
                            "upstream_commit", "files", "missing_paths", "status"}
    source_rows = source_doc.get("sources") if isinstance(source_doc, dict) else None
    if (not isinstance(source_doc, dict) or source_doc.get("schema") != "bba-v35-embedded-source-v1" or
            source_doc.get("evaluator_only") is not True or source_doc.get("training_allowed") is not False or
            source_doc.get("model_forwards") != 0):
        errors.append("embedded_source_scope_contract_invalid")
    if (not isinstance(target_doc, dict) or target_doc.get("model_forwards") != 0 or
            target_doc.get("accuracy_evaluated") is not False):
        errors.append("target_inventory_evaluation_scope_invalid")
    if not isinstance(source_rows, list):
        errors.append("embedded_source_rows_invalid")
        source_rows = []

    seen_targets: set[str] = set()
    all_declared_paths: set[str] = set()
    target_summaries = []
    upstream_attested = True
    for row in source_rows:
        if not isinstance(row, dict) or set(row) != expected_source_keys:
            errors.append("embedded_source_row_invalid")
            continue
        name = row["target"]
        if name not in EXPECTED_IMAGES or name in seen_targets:
            errors.append("embedded_source_target_duplicate_or_unknown")
            continue
        seen_targets.add(name)
        if (row.get("image") != EXPECTED_IMAGES[name] or
                row.get("source_binding") != "exact_image_embedded_bytes" or
                row.get("extraction") != "stopped_container_docker_cp" or
                row.get("status") != "extracted"):
            errors.append(f"embedded_source_binding_mismatch:{name}")
        commit_value = row.get("upstream_commit")
        if not isinstance(commit_value, str) or not GIT_COMMIT_RE.fullmatch(commit_value):
            upstream_attested = False
        if row.get("missing_paths") != []:
            errors.append(f"embedded_source_missing_paths:{name}")
        files = row.get("files")
        if not isinstance(files, list) or not files:
            errors.append(f"embedded_source_files_invalid:{name}")
            files = []
        elif len(files) != EXPECTED_SOURCE_FILE_COUNTS[name]:
            errors.append(f"embedded_source_file_count_mismatch:{name}")
        declared_for_target: set[str] = set()
        checked = 0
        for record in files:
            if (not isinstance(record, dict) or set(record) != {"path", "size", "sha256"} or
                    type(record.get("size")) is not int or record["size"] < 0 or
                    not isinstance(record.get("sha256"), str) or not SHA256_RE.fullmatch(record["sha256"])):
                errors.append(f"embedded_source_file_record_invalid:{name}")
                continue
            rel = record["path"]
            if rel in declared_for_target or rel in all_declared_paths:
                errors.append(f"embedded_source_duplicate_path:{name}")
                continue
            declared_for_target.add(rel)
            all_declared_paths.add(rel)
            path = _safe_manifest_path(root, name, rel)
            if path is None:
                errors.append(f"embedded_source_path_unsafe_or_missing:{name}")
                continue
            try:
                size = path.stat().st_size
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
            except OSError:
                errors.append(f"embedded_source_file_unreadable:{name}")
                continue
            if size != record["size"]:
                errors.append(f"embedded_source_size_mismatch:{name}")
                continue
            if digest != record["sha256"]:
                errors.append(f"embedded_source_digest_mismatch:{name}")
                continue
            checked += 1

        target_dir = root / "evaluator_sources" / name
        actual_paths: set[str] = set()
        try:
            for path in target_dir.rglob("*"):
                if path.is_symlink():
                    errors.append(f"embedded_source_symlink_present:{name}")
                elif path.is_file():
                    actual_paths.add(path.relative_to(root).as_posix())
        except OSError:
            errors.append(f"embedded_source_tree_unreadable:{name}")
        if actual_paths != declared_for_target:
            errors.append(f"embedded_source_tree_manifest_mismatch:{name}")
        target_summaries.append({
            "target": name,
            "image": EXPECTED_IMAGES[name],
            "files_declared": len(files),
            "files_verified": checked,
            "missing_paths": len(row.get("missing_paths", [])) if isinstance(row.get("missing_paths"), list) else None,
            "upstream_commit_attested": row.get("upstream_commit") != "not_attested",
            "image_embedded_source_binding": row.get("source_binding") == "exact_image_embedded_bytes",
        })
    if seen_targets != set(EXPECTED_IMAGES):
        errors.append("embedded_source_target_set_mismatch")

    return {
        "schema": "bba-v35-embedded-source-integrity-audit-v1",
        "status": "passed_source_bundle_integrity" if not errors else "blocked_inventory_integrity",
        "scope": "read_only_extracted_bytes_and_pinned_image_identity",
        "target_inventory_sha256": target_digest,
        "embedded_source_inventory_sha256": source_digest,
        "targets": sorted(target_summaries, key=lambda item: item["target"]),
        "counts": {
            "targets_expected": len(EXPECTED_IMAGES),
            "targets_checked": len(target_summaries),
            "files_declared": sum(item["files_declared"] for item in target_summaries),
            "files_verified": sum(item["files_verified"] for item in target_summaries),
        },
        "upstream_commit_attested": upstream_attested and len(target_summaries) == len(EXPECTED_IMAGES),
        "source_bundle_integrity_verified": not errors,
        "pinned_image_identity_consistent": not any(
            item.startswith((
                "target_inventory_",
                "target_image_pin_mismatch:",
                "embedded_source_target_",
                "embedded_source_binding_mismatch:",
            ))
            for item in errors
        ),
        "image_contents_recomputed_from_docker": False,
        "training_allowed": False,
        "model_forwards": 0,
        "targets_contacted": False,
        "accuracy_evaluated": False,
        "promotion_allowed": False,
        "errors": sorted(set(errors)),
        "interpretation": "Extracted source bytes match the declared evaluator-only manifest and its pinned image names; Docker image contents were not re-read in this offline audit. No upstream Git revision, route labels, runtime behavior, or accuracy is asserted.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "research/website_hybrid_plan_execution_v1/independent_targets_v35",
        help="v35 source bundle directory",
    )
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    parser.add_argument("--json", action="store_true", help="print full JSON report")
    args = parser.parse_args()
    result = audit_v35_source_inventory(args.root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"{result['status']}: {result['counts']['files_verified']}/{result['counts']['files_declared']} files; "
              f"upstream_commit_attested={result['upstream_commit_attested']}; errors={len(result['errors'])}")
    return 0 if result["status"] == "passed_source_bundle_integrity" else 2


if __name__ == "__main__":
    raise SystemExit(main())
