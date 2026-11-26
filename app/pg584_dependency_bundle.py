"""Reproducible evaluator-side dependency bundles for PG-584.

This module prepares dependencies for the disposable behavior runner.  It is
deliberately outside the learner path: package names, dependency specs and
the generated lockfile are provenance only and are never projected as model
features or labels.

The installer receives only dependency metadata, never a package directory,
and always uses ``--ignore-scripts``.  Package execution happens later in a
Docker ``network=none`` container.  If a dependency cannot be resolved, the
pair remains unknown; callers must not substitute mocks or silently use a
different dependency environment.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping

from app.behavior_witness_schema import canonical_sha256


ROOT = Path(__file__).resolve().parents[1]
AUTO_ROOT = ROOT / "artifacts" / "pg584-behavior-dependencies-auto"
SCHEMA = "pg584-dependency-bundle-v1"
DEPENDENCY_FIELDS = ("dependencies", "optionalDependencies", "peerDependencies")
FORBIDDEN_SCHEMES = ("file:", "link:", "workspace:", "git+", "github:", "http:", "https:")


class DependencyResolutionError(RuntimeError):
    """A dependency environment cannot be treated as verified evidence."""


@dataclass(frozen=True)
class DependencyBundle:
    root: Path
    key: str
    manifest_sha256: str
    tree_sha256: str
    lock_sha256: str


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_package_json(root: Path) -> Mapping[str, Any]:
    path = root / "package.json"
    if not root.is_dir() or not path.is_file():
        raise DependencyResolutionError("package_manifest_missing")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DependencyResolutionError("package_manifest_invalid") from exc
    if not isinstance(value, Mapping):
        raise DependencyResolutionError("package_manifest_invalid")
    return value


def dependency_manifest(vulnerable_root: Path, fixed_root: Path) -> dict[str, Any]:
    """Return one shared dependency manifest for a source pair.

    A single resolved tree is required for both source versions.  If a direct
    dependency is declared with different specs, the vulnerable-side spec is
    selected deterministically and the mismatch is retained as provenance.
    This does not turn the pair into a gold label; the behavior receipt still
    has to pass the same-input, same-environment differential checks.
    """

    manifests = [_read_package_json(vulnerable_root), _read_package_json(fixed_root)]
    fields: dict[str, dict[str, str]] = {field: {} for field in DEPENDENCY_FIELDS}
    conflicts: dict[str, dict[str, str | None]] = {}
    combined: dict[str, str] = {}
    for manifest_index, manifest in enumerate(manifests):
        for field in DEPENDENCY_FIELDS:
            values = manifest.get(field) or {}
            if not isinstance(values, Mapping):
                raise DependencyResolutionError(f"{field}_invalid")
            for name, spec in values.items():
                if not isinstance(name, str) or not name or not isinstance(spec, str) or not spec:
                    raise DependencyResolutionError("dependency_spec_invalid")
                if any(spec.startswith(prefix) for prefix in FORBIDDEN_SCHEMES):
                    raise DependencyResolutionError("non_registry_dependency_not_reproducible")
                existing = fields[field].get(name)
                if existing is not None and existing != spec:
                    conflicts[f"{field}:{name}"] = {"vulnerable": existing, "fixed": spec}
                elif existing is None:
                    fields[field][name] = spec
                if name not in combined or manifest_index == 0:
                    combined[name] = spec

    # Optional and peer entries are installed as ordinary dependencies so the
    # resulting Node resolution is explicit and can be hash-bound.
    for field in DEPENDENCY_FIELDS:
        for name, spec in fields[field].items():
            combined.setdefault(name, spec)
    return {
        "schema": SCHEMA,
        "dependencies": dict(sorted(combined.items())),
        "conflicts": dict(sorted(conflicts.items())),
        "installer": {
            "ignore_scripts": True,
            "audit": False,
            "fund": False,
            "source_package_installed": False,
            "registry_packages_only": True,
        },
    }


def bundle_tree_hash(root: Path) -> str:
    rows: list[tuple[str, str]] = []
    # Keep the same Path ordering as the authoritative independent runner.
    # Converting to strings before sorting changes Windows ordering and hence
    # the provenance digest.
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "bundle_metadata.json":
            continue
        resolved = path.resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError as exc:
            raise DependencyResolutionError("dependency_symlink_escape") from exc
        rows.append((path.relative_to(root).as_posix(), _sha_file(resolved)))
    return canonical_sha256(rows)


def _bundle_from_dir(root: Path, key: str, manifest_sha256: str) -> DependencyBundle:
    lock = root / "package-lock.json"
    modules = root / "node_modules"
    metadata = root / "bundle_metadata.json"
    if not lock.is_file() or not modules.is_dir() or not metadata.is_file():
        raise DependencyResolutionError("dependency_bundle_incomplete")
    try:
        record = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DependencyResolutionError("dependency_bundle_metadata_invalid") from exc
    if record.get("schema") != SCHEMA or record.get("key") != key:
        raise DependencyResolutionError("dependency_bundle_metadata_mismatch")
    if record.get("manifest_sha256") != manifest_sha256:
        raise DependencyResolutionError("dependency_bundle_manifest_mismatch")
    tree_sha = bundle_tree_hash(root)
    lock_sha = _sha_file(lock)
    if record.get("tree_sha256") != tree_sha or record.get("lock_sha256") != lock_sha:
        raise DependencyResolutionError("dependency_bundle_hash_mismatch")
    return DependencyBundle(root, key, manifest_sha256, tree_sha, lock_sha)


def ensure_dependency_bundle(
    vulnerable_root: Path,
    fixed_root: Path,
    *,
    allow_network: bool = False,
    timeout_seconds: int = 300,
) -> DependencyBundle | None:
    """Resolve a shared dependency tree, or fail closed.

    ``allow_network`` is explicit because source execution itself remains
    network-disabled.  The default is read-only/no-download, which lets the
    existing runner preserve its current behavior until a caller opts into
    dependency acquisition for a data-completion run.
    """

    manifest = dependency_manifest(vulnerable_root, fixed_root)
    if not manifest["dependencies"]:
        return None
    manifest_sha = hashlib.sha256(_canonical(manifest)).hexdigest()
    key = manifest_sha[:32]
    target = AUTO_ROOT / key
    if target.exists():
        return _bundle_from_dir(target, key, manifest_sha)
    if not allow_network:
        raise DependencyResolutionError("dependency_bundle_missing_download_disabled")
    if timeout_seconds < 30 or timeout_seconds > 1800:
        raise ValueError("dependency_timeout_out_of_bounds")
    AUTO_ROOT.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=f"{key}-", dir=AUTO_ROOT))
    try:
        (temp_root / "package.json").write_text(
            json.dumps(
                {
                    "name": "pg584-evidence-dependencies",
                    "private": True,
                    "version": "0.0.0",
                    "dependencies": manifest["dependencies"],
                },
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        npm = "npm.cmd" if os.name == "nt" else "npm"
        env = os.environ.copy()
        env.update({
            "npm_config_ignore_scripts": "true",
            "npm_config_audit": "false",
            "npm_config_fund": "false",
            "npm_config_progress": "false",
            "npm_config_legacy_peer_deps": "true",
        })
        command = [
            npm,
            "install",
            "--ignore-scripts",
            "--no-audit",
            "--no-fund",
            "--progress=false",
            "--legacy-peer-deps",
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=temp_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DependencyResolutionError("dependency_install_failed") from exc
        if completed.returncode != 0:
            raise DependencyResolutionError("dependency_install_failed")
        tree_sha = bundle_tree_hash(temp_root)
        lock_sha = _sha_file(temp_root / "package-lock.json")
        metadata = {
            "schema": SCHEMA,
            "key": key,
            "manifest_sha256": manifest_sha,
            "tree_sha256": tree_sha,
            "lock_sha256": lock_sha,
            "network_used_for_acquisition": True,
            "install_scripts_executed": False,
            "source_package_installed": False,
        }
        (temp_root / "bundle_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        temp_root.rename(target)
    except Exception:
        if temp_root.exists():
            shutil.rmtree(temp_root)
        raise
    return _bundle_from_dir(target, key, manifest_sha)


__all__ = [
    "AUTO_ROOT",
    "DependencyBundle",
    "DependencyResolutionError",
    "SCHEMA",
    "bundle_tree_hash",
    "dependency_manifest",
    "ensure_dependency_bundle",
]
