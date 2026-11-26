from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import unquote

from scripts import audit_v35_dvna_upstream_binding as binding


def make_bundle(root: Path) -> tuple[dict[str, bytes], Path]:
    files: list[dict[str, object]] = []
    remote: dict[str, bytes] = {}
    for index in range(66):
        relative = f"routes/source-{index:03}.js"
        content = f"dvna:{index}\n".encode()
        local = root / "evaluator_sources" / "dvna" / Path(*relative.split("/"))
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(content)
        files.append({
            "path": f"evaluator_sources/dvna/{relative}",
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        })
        remote[relative] = content

    (root / "embedded_source_inventory.json").write_text(json.dumps({
        "schema": "bba-v35-embedded-source-v1",
        "evaluator_only": True,
        "training_allowed": False,
        "model_forwards": 0,
        "sources": [{"target": "dvna", "image": binding.IMAGE, "files": files}],
    }), encoding="utf-8")
    (root / "target_inventory.json").write_text(json.dumps({
        "targets": [{"name": "dvna", "image": binding.IMAGE, "image_id": binding.IMAGE_ID}],
    }), encoding="utf-8")
    return remote, root


def identity_fixtures() -> tuple[dict[str, object], dict[str, object]]:
    return (
        {"image_id": binding.IMAGE_ID, "repo_digests": [binding.IMAGE]},
        {
            "sha": binding.UPSTREAM_COMMIT,
            "html_url": f"https://github.com/{binding.UPSTREAM_REPO}/commit/{binding.UPSTREAM_COMMIT}",
            "commit": {"author": {"date": "2018-01-01T00:00:00Z"}},
        },
    )


def source_fetcher(remote: dict[str, bytes]):
    def fetch(url: str) -> bytes:
        suffix = url.split(f"/{binding.UPSTREAM_COMMIT}/", 1)[1]
        return remote[unquote(suffix)]
    return fetch


def test_binds_all_declared_dvna_sqlite_sources_to_upstream_commit(tmp_path):
    remote, root = make_bundle(tmp_path)
    image, commit = identity_fixtures()

    report = binding.audit_dvna_upstream_binding(
        root, image_metadata=image, commit_metadata=commit, source_fetcher=source_fetcher(remote),
    )

    assert report["status"] == "passed_dvna_upstream_source_binding"
    assert report["counts"]["source_files_declared"] == 66
    assert report["counts"]["local_files_manifest_matched"] == 66
    assert report["counts"]["upstream_files_exact"] == 66
    assert report["target"]["upstream_ref"] == "sqlite"
    assert report["target_contacted"] is False
    assert report["accuracy_evaluated"] is False
    assert report["training_allowed"] is False
    assert report["route_cohort_frozen"] is False


def test_upstream_mismatch_and_wrong_image_identity_fail_closed(tmp_path):
    remote, root = make_bundle(tmp_path)
    remote["routes/source-000.js"] = b"different upstream bytes"
    image, commit = identity_fixtures()
    image["image_id"] = "sha256:wrong"

    report = binding.audit_dvna_upstream_binding(
        root, image_metadata=image, commit_metadata=commit, source_fetcher=source_fetcher(remote),
    )

    assert report["status"] == "blocked_image_identity"
    assert report["errors"] == ["pinned_image_identity_mismatch"]
    assert report["target_contacted"] is False
