import hashlib
import json
from pathlib import Path

from app.v35_source_inventory_audit import (
    EXPECTED_IMAGES,
    EXPECTED_SOURCE_FILE_COUNTS,
    audit_v35_source_inventory,
)


def make_bundle(root: Path) -> Path:
    targets = []
    sources = []
    for target, image in EXPECTED_IMAGES.items():
        digest = image.rsplit("@sha256:", 1)[1]
        targets.append({"name": target, "image": image, "image_id": f"sha256:{digest}"})
        records = []
        for index in range(EXPECTED_SOURCE_FILE_COUNTS[target]):
            relative = f"evaluator_sources/{target}/source-{index:03}.js"
            path = root / Path(*relative.split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            content = f"{target}:{index}\n".encode()
            path.write_bytes(content)
            records.append({
                "path": relative,
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            })
        sources.append({
            "target": target,
            "image": image,
            "extraction": "stopped_container_docker_cp",
            "source_binding": "exact_image_embedded_bytes",
            "upstream_commit": "not_attested",
            "files": records,
            "missing_paths": [],
            "status": "extracted",
        })

    (root / "target_inventory.json").write_text(json.dumps({
        "schema": "bba-v35-target-inventory-v1",
        "targets": targets,
        "model_forwards": 0,
        "accuracy_evaluated": False,
    }), encoding="utf-8")
    (root / "embedded_source_inventory.json").write_text(json.dumps({
        "schema": "bba-v35-embedded-source-v1",
        "evaluator_only": True,
        "training_allowed": False,
        "model_forwards": 0,
        "sources": sources,
    }), encoding="utf-8")
    return root


def test_passes_declared_source_bundle_without_promoting_it(tmp_path):
    report = audit_v35_source_inventory(make_bundle(tmp_path))

    assert report["status"] == "passed_source_bundle_integrity"
    assert report["counts"]["files_declared"] == 109
    assert report["counts"]["files_verified"] == 109
    assert report["upstream_commit_attested"] is False
    assert report["image_contents_recomputed_from_docker"] is False
    assert report["training_allowed"] is False
    assert report["model_forwards"] == 0
    assert report["accuracy_evaluated"] is False


def test_detects_changed_source_bytes(tmp_path):
    root = make_bundle(tmp_path)
    (root / "evaluator_sources/dvna/source-000.js").write_text("tampered", encoding="utf-8")

    report = audit_v35_source_inventory(root)

    assert report["status"] == "blocked_inventory_integrity"
    assert "embedded_source_size_mismatch:dvna" in report["errors"]


def test_rejects_traversal_even_when_target_file_exists(tmp_path):
    root = make_bundle(tmp_path)
    manifest_path = root / "embedded_source_inventory.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sources"][0]["files"][0]["path"] = "evaluator_sources/dvna/../../../target_inventory.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = audit_v35_source_inventory(root)

    assert "embedded_source_path_unsafe_or_missing:dvna" in report["errors"]


def test_rejects_unlisted_files_and_count_shrink(tmp_path):
    root = make_bundle(tmp_path)
    (root / "evaluator_sources/pwnshop/unlisted.js").write_text("extra", encoding="utf-8")
    manifest_path = root / "embedded_source_inventory.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sources"][0]["files"].pop()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = audit_v35_source_inventory(root)

    assert "embedded_source_file_count_mismatch:dvna" in report["errors"]
    assert "embedded_source_tree_manifest_mismatch:pwnshop" in report["errors"]


def test_rejects_manifest_image_drift(tmp_path):
    root = make_bundle(tmp_path)
    manifest_path = root / "embedded_source_inventory.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sources"][0]["image"] = "appsecco/dvna:latest"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = audit_v35_source_inventory(root)

    assert "embedded_source_binding_mismatch:dvna" in report["errors"]
    assert report["pinned_image_identity_consistent"] is False

