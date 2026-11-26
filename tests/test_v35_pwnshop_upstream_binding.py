from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

from scripts import audit_v35_pwnshop_upstream_binding as binding


def make_bundle(root: Path) -> tuple[dict[str, bytes], Path]:
    files: list[dict[str, object]] = []
    remote: dict[str, bytes] = {}
    for index in range(42):
        relative = "js/bootstrap.bundle.min.js" if index == 0 else (
            "js/mobile-nav.js" if index == 1 else f"src/source-{index:03}.js"
        )
        content = f"pwnshop:{index}\n".encode()
        local = root / "evaluator_sources" / "pwnshop" / Path(*relative.split("/"))
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(content)
        upstream = binding._upstream_path(relative)
        files.append({
            "path": f"evaluator_sources/pwnshop/{relative}",
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        })
        remote[upstream] = content

    (root / "embedded_source_inventory.json").write_text(json.dumps({
        "schema": "bba-v35-embedded-source-v1",
        "evaluator_only": True,
        "training_allowed": False,
        "model_forwards": 0,
        "sources": [{
            "target": "pwnshop",
            "image": binding.IMAGE,
            "files": files,
        }],
    }), encoding="utf-8")
    (root / "target_inventory.json").write_text(json.dumps({
        "targets": [{
            "name": "pwnshop",
            "image": binding.IMAGE,
            "image_id": binding.IMAGE_ID,
        }],
    }), encoding="utf-8")
    return remote, root


def identity_fixtures() -> tuple[dict[str, object], dict[str, object]]:
    image = {
        "image_id": binding.IMAGE_ID,
        "repo_digests": [binding.IMAGE],
        "source": f"https://github.com/{binding.UPSTREAM_REPO}",
        "revision": binding.UPSTREAM_COMMIT,
    }
    commit = {
        "sha": binding.UPSTREAM_COMMIT,
        "html_url": f"https://github.com/{binding.UPSTREAM_REPO}/commit/{binding.UPSTREAM_COMMIT}",
        "commit": {"author": {"date": "2026-10-10T12:41:43Z"}},
    }
    return image, commit


def test_binds_all_declared_image_sources_to_exact_upstream_commit(tmp_path):
    remote, root = make_bundle(tmp_path)
    image, commit = identity_fixtures()

    def fetch(url: str) -> bytes:
        suffix = url.split(f"/{binding.UPSTREAM_COMMIT}/", 1)[1]
        return remote[unquote(suffix)]

    report = binding.audit_pwnshop_upstream_binding(
        root, image_metadata=image, commit_metadata=commit, source_fetcher=fetch,
    )

    assert report["status"] == "passed_pwnshop_upstream_source_binding"
    assert report["counts"] == {
        "source_files_declared": 42,
        "local_files_manifest_matched": 42,
        "upstream_files_exact": 42,
        "total_declared_bytes": sum(len(value) for value in remote.values()),
    }
    assert report["target"]["upstream_commit"] == binding.UPSTREAM_COMMIT
    assert report["target_contacted"] is False
    assert report["model_forwards"] == 0
    assert report["training_allowed"] is False
    assert report["accuracy_evaluated"] is False
    assert report["route_cohort_frozen"] is False
    assert report["promotion_allowed"] is False


def test_upstream_byte_mismatch_blocks_binding(tmp_path):
    remote, root = make_bundle(tmp_path)
    remote["public/js/mobile-nav.js"] = b"different upstream bytes"
    image, commit = identity_fixtures()

    report = binding.audit_pwnshop_upstream_binding(
        root, image_metadata=image, commit_metadata=commit,
        source_fetcher=lambda url: remote[unquote(url.split(f"/{binding.UPSTREAM_COMMIT}/", 1)[1])],
    )

    assert report["status"] == "blocked_source_identity_or_byte_match"
    assert report["counts"]["upstream_files_exact"] == 41
    assert report["mismatches"] == ["js/mobile-nav.js"]
    assert report["accuracy_evaluated"] is False


def test_image_revision_mismatch_fails_closed(tmp_path):
    remote, root = make_bundle(tmp_path)
    image, commit = identity_fixtures()
    image["revision"] = "wrong-commit"

    report = binding.audit_pwnshop_upstream_binding(
        root, image_metadata=image, commit_metadata=commit,
        source_fetcher=lambda url: remote[unquote(url.split(f"/{binding.UPSTREAM_COMMIT}/", 1)[1])],
    )

    assert report["status"] == "blocked_source_identity_or_byte_match"
    assert report["errors"] == ["pinned_oci_identity_or_revision_mismatch"]
