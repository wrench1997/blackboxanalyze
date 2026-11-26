"""PG-430 local, allowlisted JavaScript package logic-lab.

This module is intentionally a small *research harness*, not a package
manager and not a general-purpose crawler.  It binds eight pinned source
archives that are already present under ``artifacts/`` to:

* a normal, non-adversarial local API call;
* a bounded source view for the existing CPG and learned line ranker; and
* an evaluator-side source contract comparing the historical defect with its
  fixed counterpart.

The package version, advisory provenance, expected line and typed contract
stay on the evaluator side.  The model sees only generic ``app.js`` /
``dependency/*.js`` paths, source text, CPG facts and a label-free invocation
projection.  No package lifecycle script, test suite, network API, browser,
HTTP wire or exploit input is run here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from app.cpg_engine.invocation_witness import (
    InvocationFrame,
    InvocationWitness,
    source_hashes,
)


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ARTIFACT_ROOT = ROOT / "artifacts" / "pg430-js-packages"
PACKAGE_SOURCE_ROOT = PACKAGE_ARTIFACT_ROOT / "source"
MODEL_APP_PATH = "app.js"
MODEL_ROOT_PATH = "dependency/root.js"
MODEL_ENTRY_PATH = "dependency/entry.js"

_BLOCKED_NODE_MODULES = (
    "child_process",
    "cluster",
    "dgram",
    "dns",
    "fs",
    "fs/promises",
    "http",
    "https",
    "net",
    "tls",
    "worker_threads",
)

# A published flat@5.0.0 archive declares this one runtime dependency, while
# flat@5.0.2 inlines the equivalent helper.  It is copied only into the
# disposable runtime tree for the vulnerable package; it is never exposed to
# the model-facing source graph.  Keeping the support archive pinned makes a
# normal-call smoke reproducible without running npm install or lifecycle
# scripts.
def _support_bundle(name: str, version: str, tgz_hash: str) -> Dict[str, Any]:
    stem = f"{name}-{version}"
    return {
        "name": name,
        "version": version,
        "tarball": PACKAGE_ARTIFACT_ROOT / "runtime-support" / f"{stem}.tgz",
        "package_dir": PACKAGE_SOURCE_ROOT / "runtime-support" / stem / "package",
        "tarball_sha256": tgz_hash,
    }


_RUNTIME_SUPPORT = {
    ("flat", "5.0.0"): (
        _support_bundle("is-buffer", "2.0.4", "e9626930dd5524732d20988dbb156cfb6e7cef40d1dceb5a631bf7ee7b263c51"),
    ),
    ("dot-prop", "4.2.0"): (
        _support_bundle("is-obj", "1.0.1", "3339a6cef2426d08f1e12d6268292c7ecbe8389f79559fd758e1da7f16846e8f"),
    ),
    ("dot-prop", "4.2.1"): (
        _support_bundle("is-obj", "1.0.1", "3339a6cef2426d08f1e12d6268292c7ecbe8389f79559fd758e1da7f16846e8f"),
    ),
    ("set-value", "2.0.0"): (
        _support_bundle("split-string", "3.1.0", "ca1a04195a16c5113ba19dfa474499d8a4ce0df08713805a694b10f5d6b1a5af"),
        _support_bundle("is-extendable", "0.1.1", "eb342b3dbc0586b3b0fecbb75f1758ee70f8c340c3f54ca5e0306d06030fc989"),
        _support_bundle("is-plain-object", "2.0.4", "4893fd94b7cf23cc0c936fdea4ada5d174e53adba6c72e7334b8cec0804ffdc6"),
        _support_bundle("extend-shallow", "2.0.1", "1b7c9a6b7c7a3d812460eaee0561d0b367ece710fcdc8a2b1e3c078ee8ed6a25"),
        _support_bundle("isobject", "3.0.1", "3cc6c92b005a644c93fbc9e3eb450b6a642bbca3443cc9dcc169152961367d37"),
    ),
    ("set-value", "2.0.1"): (
        _support_bundle("split-string", "3.1.0", "ca1a04195a16c5113ba19dfa474499d8a4ce0df08713805a694b10f5d6b1a5af"),
        _support_bundle("is-extendable", "0.1.1", "eb342b3dbc0586b3b0fecbb75f1758ee70f8c340c3f54ca5e0306d06030fc989"),
        _support_bundle("is-plain-object", "2.0.4", "4893fd94b7cf23cc0c936fdea4ada5d174e53adba6c72e7334b8cec0804ffdc6"),
        _support_bundle("extend-shallow", "2.0.1", "1b7c9a6b7c7a3d812460eaee0561d0b367ece710fcdc8a2b1e3c078ee8ed6a25"),
        _support_bundle("isobject", "3.0.1", "3cc6c92b005a644c93fbc9e3eb450b6a642bbca3443cc9dcc169152961367d37"),
    ),
    ("mixin-deep", "1.3.1"): (
        _support_bundle("for-in", "1.0.2", "4e7da30d44cd6cf66e4883328d6ced16fa83a5da11bbe46b4837ddfd526fa85e"),
        _support_bundle("is-extendable", "0.1.1", "eb342b3dbc0586b3b0fecbb75f1758ee70f8c340c3f54ca5e0306d06030fc989"),
    ),
    ("mixin-deep", "1.3.2"): (
        _support_bundle("for-in", "1.0.2", "4e7da30d44cd6cf66e4883328d6ced16fa83a5da11bbe46b4837ddfd526fa85e"),
        _support_bundle("is-extendable", "0.1.1", "eb342b3dbc0586b3b0fecbb75f1758ee70f8c340c3f54ca5e0306d06030fc989"),
    ),
    ("defaults-deep", "0.2.3"): (
        _support_bundle("lazy-cache", "1.0.4", "95c934b514416958916f168f9e83717eaf4b8138625f27fd5b46ad8d3be19cbf"),
        _support_bundle("for-own", "0.1.5", "f0fa350a77c2e6375efb7730f2884e377e0cc0cf7fa4ba0b0539d8a34072b22f"),
        _support_bundle("for-in", "1.0.2", "4e7da30d44cd6cf66e4883328d6ced16fa83a5da11bbe46b4837ddfd526fa85e"),
        _support_bundle("is-extendable", "0.1.1", "eb342b3dbc0586b3b0fecbb75f1758ee70f8c340c3f54ca5e0306d06030fc989"),
    ),
    ("defaults-deep", "0.2.4"): (
        _support_bundle("lazy-cache", "1.0.4", "95c934b514416958916f168f9e83717eaf4b8138625f27fd5b46ad8d3be19cbf"),
        _support_bundle("for-own", "0.1.5", "f0fa350a77c2e6375efb7730f2884e377e0cc0cf7fa4ba0b0539d8a34072b22f"),
        _support_bundle("for-in", "1.0.2", "4e7da30d44cd6cf66e4883328d6ced16fa83a5da11bbe46b4837ddfd526fa85e"),
        _support_bundle("is-extendable", "0.1.1", "eb342b3dbc0586b3b0fecbb75f1758ee70f8c340c3f54ca5e0306d06030fc989"),
    ),
}


@dataclass(frozen=True)
class PackageSpec:
    """A fixed source pair and its evaluator-only contract metadata."""

    name: str
    family: str
    vulnerable_version: str
    fixed_version: str
    entry_relative: str
    root_relative: str
    root_marker: str
    fixed_guard_marker: str
    api_name: str
    normal_input_label: str
    vulnerable_tarball_sha256: str
    fixed_tarball_sha256: str
    training_split: str

    @property
    def vulnerable_root_model_line(self) -> int:
        source = self.source_text(self.vulnerable_version)
        line = _find_line(source, self.root_marker)
        if line is None:
            raise ValueError(f"root marker missing for {self.name}@{self.vulnerable_version}")
        return line

    def package_dir(self, version: str) -> Path:
        return PACKAGE_SOURCE_ROOT / f"{self.name}-{version}" / "package"

    def tarball_path(self, version: str) -> Path:
        return PACKAGE_ARTIFACT_ROOT / f"{self.name}-{version}.tgz"

    def source_path(self, version: str) -> Path:
        return self.package_dir(version) / self.root_relative

    def source_text(self, version: str) -> str:
        path = self.source_path(version)
        if not path.exists():
            raise FileNotFoundError(path)
        return path.read_text(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class PackageCase:
    """One package/version/role episode."""

    spec: PackageSpec
    version: str
    variant: str
    app_code: str
    analysis_files: Mapping[str, str]
    dependency_files: frozenset[str]
    runtime_entry_relative: str
    runtime_source_root: Path

    @property
    def case_id(self) -> str:
        return f"{self.spec.name}-{self.version}-{self.variant}"

    @property
    def files(self) -> Dict[str, str]:
        return dict(self.analysis_files)

    @property
    def expected_root_line(self) -> Optional[int]:
        if self.variant != "vulnerable_reachable":
            return None
        return self.spec.vulnerable_root_model_line

    @property
    def expected_root_file(self) -> str:
        return MODEL_ROOT_PATH

    @property
    def expected_call_line(self) -> Optional[int]:
        if self.variant == "vulnerable_unreachable":
            return None
        return _find_line(self.app_code, "PG430_CALL_SITE")

    @property
    def actual_root_path(self) -> str:
        return str(
            self.spec.source_path(self.version)
            .relative_to(ROOT)
        ).replace("\\", "/")


@dataclass(frozen=True)
class PackageExecution:
    case: PackageCase
    witness: InvocationWitness
    typed_outcome: Mapping[str, Any]
    result_shape: str
    runtime_error: str = ""
    blocked_module_attempts: Tuple[str, ...] = ()


def _find_line(source: str, marker: str) -> Optional[int]:
    for index, line in enumerate(source.splitlines(), start=1):
        if marker in line:
            return index
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def package_specs() -> Tuple[PackageSpec, ...]:
    """Return the immutable PG-430 acquisition allowlist.

    The advisory history is provenance only.  The learned model never gets
    these identifiers or versions; the evaluator uses the fixed source pair
    to verify a structural contract after the model has ranked lines.
    """

    return (
        PackageSpec(
            name="minimist",
            family="argument_object_builder",
            vulnerable_version="1.2.2",
            fixed_version="1.2.6",
            entry_relative="index.js",
            root_relative="index.js",
            root_marker="o[key] = value",
            fixed_guard_marker="isConstructorOrProto(o, key)",
            api_name="parse",
            normal_input_label="ordinary_cli_option",
            vulnerable_tarball_sha256="acf56629c0cf954d6e7680070f438305a6482c6179157e2b66fef715917186e8",
            fixed_tarball_sha256="49c9124665fc1900e589be610b8dc69d5e61a179e9ed8547c6d61d30a225e726",
            training_split="train",
        ),
        PackageSpec(
            name="qs",
            family="nested_query_object_builder",
            vulnerable_version="6.5.2",
            fixed_version="6.5.3",
            entry_relative="lib/index.js",
            root_relative="lib/parse.js",
            root_marker="obj[cleanRoot] = leaf",
            fixed_guard_marker="cleanRoot !== '__proto__'",
            api_name="parse",
            normal_input_label="ordinary_query_parameters",
            vulnerable_tarball_sha256="539349384f28c64d970ee897379839967dcc2a9c5b03a4db49cb1c0e5e2e16f0",
            fixed_tarball_sha256="14b3d4cc1b5995f032332ad475bf40dce6273fbd bc041285a1962811292d7f26".replace(" ", ""),
            training_split="train",
        ),
        PackageSpec(
            name="lodash",
            family="deep_property_writer",
            vulnerable_version="4.17.15",
            fixed_version="4.17.19",
            entry_relative="lodash.js",
            root_relative="lodash.js",
            root_marker="assignValue(nested, key, newValue)",
            fixed_guard_marker="key === '__proto__' || key === 'constructor' || key === 'prototype'",
            api_name="set",
            normal_input_label="ordinary_profile_path",
            vulnerable_tarball_sha256="541c2fe70b322dcaaf2df79e7c6117ca2ca392e9dc15a2cd6c4b3f5cebefcc0d",
            fixed_tarball_sha256="d36e4d3da7ef0b9d6a60d1a9ca49d0acfe2213041b0ad56373176922255e415f",
            training_split="holdout",
        ),
        PackageSpec(
            name="json5",
            family="permissive_object_parser",
            vulnerable_version="2.2.1",
            fixed_version="2.2.2",
            entry_relative="lib/index.js",
            root_relative="lib/parse.js",
            root_marker="parent[key] = value",
            fixed_guard_marker="Object.defineProperty(parent, key, {",
            api_name="parse",
            normal_input_label="ordinary_configuration_object",
            vulnerable_tarball_sha256="1d044eb7a06ddb2429366e0630dd884d1e57f116e3704b293631fa4dde045a59",
            fixed_tarball_sha256="86f16f0b61deae8046bf4eef42c24deab0e9832e7d20a4aaee5620d726c86a39",
            training_split="holdout",
        ),
        PackageSpec(
            name="flat",
            family="object_unflatten_writer",
            vulnerable_version="5.0.0",
            fixed_version="5.0.2",
            entry_relative="index.js",
            root_relative="index.js",
            root_marker="recipient[key1] = unflatten(target[key], opts)",
            fixed_guard_marker="if (key1 === '__proto__')",
            api_name="unflatten",
            normal_input_label="ordinary_flat_key_object",
            vulnerable_tarball_sha256="a6fe3b6d79b6eb267b89d24a4e2f19851d3220a8447d388bff2bdf434dc10fc5",
            fixed_tarball_sha256="d772de42fa0c5e2b3d940c351873743d9149e5d343f11523dcfb6619f8feed42",
            training_split="train",
        ),
        PackageSpec(
            name="merge",
            family="recursive_object_merge",
            vulnerable_version="1.2.0",
            fixed_version="1.2.1",
            entry_relative="merge.js",
            root_relative="merge.js",
            root_marker="result[key] = sitem;",
            fixed_guard_marker="if (key === '__proto__') continue;",
            api_name="merge",
            normal_input_label="ordinary_object_merge",
            vulnerable_tarball_sha256="b73b84d9ad6d9142d646e65c7f2e7256067bb964a438ccffa3428033b80020fa",
            fixed_tarball_sha256="bd540234f04a9b3ba97c221e61556a8c41d59ff2f445573f06252595698e6aca",
            training_split="train",
        ),
        PackageSpec(
            name="deep-extend",
            family="recursive_object_extend",
            vulnerable_version="0.5.0",
            fixed_version="0.5.1",
            entry_relative="lib/deep-extend.js",
            root_relative="lib/deep-extend.js",
            root_marker="target[key] = val;",
            fixed_guard_marker="function safeGetProperty",
            api_name="deep_extend",
            normal_input_label="ordinary_nested_extend",
            vulnerable_tarball_sha256="65de1e9d3137398e3710e0343ec08e33d95b60c17358268328cf91714f65425d",
            fixed_tarball_sha256="95f7defc90567447c0fdc03c647f5aece6be77172f53f32b8fc02de0973feb27",
            training_split="holdout",
        ),
        PackageSpec(
            name="object-path",
            family="inherited_property_writer",
            vulnerable_version="0.11.4",
            fixed_version="0.11.5",
            entry_relative="index.js",
            root_relative="index.js",
            root_marker="obj[currentPath] = value;",
            fixed_guard_marker="options.includeInheritedProps && (currentPath === '__proto__'",
            api_name="set",
            normal_input_label="ordinary_inherited_property_path",
            vulnerable_tarball_sha256="8d90429ada9dd03784da3cff9ec8483cbd8519879d570e0d5f5307dfc552ab20",
            fixed_tarball_sha256="1ee689aa3227c1ec3afc254c0c10ecc552103ea9fd7cb85623a8a590d650cda5",
            training_split="holdout",
        ),
        PackageSpec(
            name="dot-prop",
            family="nested_property_accessor",
            vulnerable_version="4.2.0",
            fixed_version="4.2.1",
            entry_relative="index.js",
            root_relative="index.js",
            root_marker="obj[p] = value;",
            fixed_guard_marker="isValidPath(parts)",
            api_name="set",
            normal_input_label="ordinary_nested_property",
            vulnerable_tarball_sha256="8dcdc7ca7f3d9b939069533d2490ec0ac5369a49b6539e3831fadb5a131fff92",
            fixed_tarball_sha256="d57b453c1a477e030aa6535c65600a21a295ca5dd1254b36408d16b70f48bfed",
            training_split="train",
        ),
        PackageSpec(
            name="set-value",
            family="deep_path_setter",
            vulnerable_version="2.0.0",
            fixed_version="2.0.1",
            entry_relative="index.js",
            root_relative="index.js",
            root_marker="current[key] = val;",
            fixed_guard_marker="isValidKey",
            api_name="set",
            normal_input_label="ordinary_deep_set",
            vulnerable_tarball_sha256="07d9a8dfa62598f542d6bc81a7e4462028fed6f3d7a5ec4370944cade1134644",
            fixed_tarball_sha256="80e6254de6a2f04793c034edfbccd82c1da9249a54247fa2b1b562d19b157761",
            training_split="train",
        ),
        PackageSpec(
            name="mixin-deep",
            family="recursive_mixin_merge",
            vulnerable_version="1.3.1",
            fixed_version="1.3.2",
            entry_relative="index.js",
            root_relative="index.js",
            root_marker="this[key] = val;",
            fixed_guard_marker="isValidKey(key)",
            api_name="mixinDeep",
            normal_input_label="ordinary_mixin",
            vulnerable_tarball_sha256="2b88616a4768d2153ba099744ece83cd3ecf6d9f2c9214495ea274203fa860b9",
            fixed_tarball_sha256="389a23a01feb1e0a17a8dd0e9a77584fb0c3944ff04bd7e457eeb292051cbc4d",
            training_split="train",
        ),
        PackageSpec(
            name="defaults-deep",
            family="default_property_merger",
            vulnerable_version="0.2.3",
            fixed_version="0.2.4",
            entry_relative="index.js",
            root_relative="index.js",
            root_marker="target[key] = value;",
            fixed_guard_marker="if (key === '__proto__')",
            api_name="defaultsDeep",
            normal_input_label="ordinary_defaults",
            vulnerable_tarball_sha256="f36dcf726f2aa22c28219cfc97099c2561ec055a0bc372e099424fe65b8ea612",
            fixed_tarball_sha256="741f19c87356ead5cd72f294bf8cbb748de1eeaad524d199e1d553a18289e276",
            training_split="train",
        ),
    )


def _expected_tarball_hash(spec: PackageSpec, version: str) -> str:
    if version == spec.vulnerable_version:
        return spec.vulnerable_tarball_sha256
    if version == spec.fixed_version:
        return spec.fixed_tarball_sha256
    raise ValueError(f"version {version!r} is not allowlisted for {spec.name}")


def _package_json_metadata(spec: PackageSpec, version: str) -> Dict[str, Any]:
    path = spec.package_dir(version) / "package.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("name") != spec.name or document.get("version") != version:
        raise ValueError(f"package metadata mismatch: {path}")
    return {
        "name": str(document.get("name")),
        "version": str(document.get("version")),
        "main": document.get("main"),
        "scripts_present": bool(document.get("scripts")),
        "package_json_sha256": _sha256_file(path),
    }


def verify_allowlist() -> Dict[str, Any]:
    """Verify archives and extracted trees without executing package code."""

    rows: List[Dict[str, Any]] = []
    for spec in package_specs():
        for role, version in (("vulnerable", spec.vulnerable_version), ("fixed", spec.fixed_version)):
            tarball = spec.tarball_path(version)
            package_dir = spec.package_dir(version)
            if not tarball.exists() or not package_dir.exists():
                raise FileNotFoundError(f"missing PG-430 source bundle: {tarball} / {package_dir}")
            actual_hash = _sha256_file(tarball)
            expected_hash = _expected_tarball_hash(spec, version)
            if actual_hash != expected_hash:
                raise ValueError(f"tarball hash mismatch for {spec.name}@{version}")
            metadata = _package_json_metadata(spec, version)
            root_path = spec.source_path(version)
            if not root_path.exists():
                raise FileNotFoundError(root_path)
            rows.append({
                "name": spec.name,
                "family": spec.family,
                "role": role,
                "version": version,
                "tarball": str(tarball.relative_to(ROOT)).replace("\\", "/"),
                "tarball_sha256": actual_hash,
                "source_file": str(root_path.relative_to(ROOT)).replace("\\", "/"),
                "source_file_sha256": _sha256_file(root_path),
                "metadata": metadata,
                "lifecycle_scripts_executed": False,
            })
    runtime_support_rows: List[Dict[str, Any]] = []
    for (parent_name, parent_version), supports in sorted(_RUNTIME_SUPPORT.items()):
        items = [supports] if isinstance(supports, dict) else list(supports)
        for support in items:
            tarball = Path(support["tarball"])
            package_dir = Path(support["package_dir"])
            if not tarball.exists() or not package_dir.exists():
                raise FileNotFoundError(f"missing runtime support bundle: {tarball} / {package_dir}")
            actual_hash = _sha256_file(tarball)
            if actual_hash != str(support["tarball_sha256"]):
                raise ValueError(f"runtime support hash mismatch for {support['name']}@{support['version']}")
            metadata_path = package_dir / "package.json"
            metadata_document = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata_document.get("name") != support["name"]
                or metadata_document.get("version") != support["version"]
            ):
                raise ValueError(f"runtime support metadata mismatch: {metadata_path}")
            runtime_support_rows.append({
                "parent_package": parent_name,
                "parent_version": parent_version,
                "name": str(support["name"]),
                "version": str(support["version"]),
                "tarball": str(tarball.relative_to(ROOT)).replace("\\", "/"),
                "tarball_sha256": actual_hash,
                "package_json_sha256": _sha256_file(metadata_path),
                "lifecycle_scripts_executed": False,
                "model_context_included": False,
            })
    return {
        "schema_version": "pg430-js-package-manifest-v1",
        "experiment_id": "PG-430-JSPV",
        "acquisition_policy": "npm pack --ignore-scripts; local allowlist only",
        "package_count": len(package_specs()),
        "version_pair_count": len(rows),
        "rows": rows,
        "runtime_support": runtime_support_rows,
    }


def _windowed_source(source: str, start_line: int, end_line: int) -> str:
    lines = source.splitlines()
    start = max(1, int(start_line))
    end = min(len(lines), int(end_line))
    # Keep original line numbers while preventing the monolithic lodash file
    # from entering the slow whole-file parser path.
    return "\n".join([*("" for _ in range(start - 1)), *lines[start - 1:end]]) + "\n"


def _analysis_source(spec: PackageSpec, version: str) -> str:
    source = spec.source_text(version)
    root_line = _find_line(source, spec.root_marker) or _find_line(source, spec.fixed_guard_marker)
    if root_line is None:
        raise ValueError(f"root marker missing for {spec.name}@{version}")
    window = {
        "lodash": (28, 24),
        "minimist": (12, 18),
        "qs": (24, 10),
        "json5": (36, 48),
        "flat": (40, 24),
        "merge": (24, 18),
        "deep-extend": (55, 22),
        "object-path": (34, 22),
        "dot-prop": (40, 30),
        "set-value": (30, 20),
        "mixin-deep": (30, 20),
        "defaults-deep": (25, 20),
    }[spec.name]
    return _windowed_source(source, max(root_line - window[0], 1), root_line + window[1])


def _model_app_code(spec: PackageSpec, *, reachable: bool) -> str:
    call = {
        "lodash": 'library.set({}, "profile.name", "alice")',
        "minimist": 'library(["--mode", "safe"])',
        "qs": 'library.parse("user=alice&theme=light")',
        "json5": 'library.parse("{enabled: true}")',
        "flat": 'library.unflatten({"profile.name": "alice"})',
        "merge": 'library({}, {profile: {name: "alice"}})',
        "deep-extend": 'library({}, {profile: {name: "alice"}})',
        "object-path": '(() => { const target = {}; library.withInheritedProps.set(target, "profile.name", "alice"); return target; })()',
        "dot-prop": 'library.set({}, "profile.name", "alice")',
        "set-value": 'library({}, "profile.name", "alice")',
        "mixin-deep": 'library({}, {profile: {name: "alice"}})',
        "defaults-deep": 'library({}, {profile: {name: "alice"}})',
    }[spec.name]
    entry_load = 'require("./dependency/entry.js")'
    if not reachable:
        call_block = (
            "  if (false) {\n"
            f"    const unused = {call}; // PG430_CALL_SITE\n"
            "    return unused;\n"
            "  }\n"
            '  return {kind: "not_invoked"};'
        )
    else:
        call_block = f"  return {call}; // PG430_CALL_SITE"
    return (
        f"const library = {entry_load};\n"
        "function handle() {\n"
        '  globalThis.__pg430_events.push({role: "application", function: "handle"});\n'
        f"{call_block}\n"
        "}\n"
        "module.exports = {handle};\n"
    )


def _model_entry_files(spec: PackageSpec, version: str) -> Dict[str, str]:
    package_dir = spec.package_dir(version)
    result: Dict[str, str] = {}
    if spec.name == "lodash":
        # The monolith is deliberately represented only by the bounded root
        # window.  The app-to-export boundary is runtime evidence, not a
        # synthetic source label.
        return result
    entry_path = package_dir / spec.entry_relative
    result[MODEL_ENTRY_PATH] = entry_path.read_text(encoding="utf-8", errors="replace")
    if spec.name in {"qs", "json5"}:
        # These are small local CommonJS dependency sets.  Keep names generic
        # in the model-facing view and retain line numbers in each file.
        base = package_dir / "lib"
        for index, path in enumerate(sorted(base.glob("*.js"))):
            if path.name in {"cli.js", "register.js", "require.js", "stringify.js"}:
                continue
            model_path = MODEL_ROOT_PATH if path == spec.source_path(version) else f"dependency/module_{index}.js"
            if model_path == MODEL_ENTRY_PATH:
                continue
            result[model_path] = path.read_text(encoding="utf-8", errors="replace")
    return result


def make_package_case(spec: PackageSpec, version: str, variant: str) -> PackageCase:
    if version not in {spec.vulnerable_version, spec.fixed_version}:
        raise ValueError(f"version is not allowlisted: {spec.name}@{version}")
    if variant not in {"vulnerable_reachable", "fixed_reachable", "safe_similar", "vulnerable_unreachable"}:
        raise ValueError(f"unknown package case variant: {variant}")
    reachable = variant != "vulnerable_unreachable"
    app_code = _model_app_code(spec, reachable=reachable)
    source = _analysis_source(spec, version)
    files: Dict[str, str] = {
        MODEL_APP_PATH: app_code,
        MODEL_ROOT_PATH: source,
    }
    files.update(_model_entry_files(spec, version))
    return PackageCase(
        spec=spec,
        version=version,
        variant=variant,
        app_code=app_code,
        analysis_files=files,
        dependency_files=frozenset(path for path in files if path.startswith("dependency/")),
        runtime_entry_relative=spec.entry_relative,
        runtime_source_root=spec.package_dir(version),
    )


def make_package_cases(split: str) -> List[PackageCase]:
    specs = [spec for spec in package_specs() if split == "all" or spec.training_split == split]
    if split not in {"train", "holdout", "all"}:
        raise ValueError(f"unknown PG-430 split: {split}")
    cases: List[PackageCase] = []
    for spec in specs:
        cases.extend([
            make_package_case(spec, spec.vulnerable_version, "vulnerable_reachable"),
            make_package_case(spec, spec.fixed_version, "fixed_reachable"),
            make_package_case(spec, spec.fixed_version, "safe_similar"),
            make_package_case(spec, spec.vulnerable_version, "vulnerable_unreachable"),
        ])
    return cases


def _runtime_runner_code() -> str:
    blocked = json.dumps(list(_BLOCKED_NODE_MODULES), separators=(",", ":"))
    return f"""const Module = require('module');
const blocked = new Set({blocked});
const originalLoad = Module._load;
const blockedAttempts = [];
Module._load = function(request, parent, isMain) {{
  if (blocked.has(request)) {{
    blockedAttempts.push(request);
    throw new Error('PG430_BLOCKED_MODULE:' + request);
  }}
  return originalLoad.apply(this, arguments);
}};
globalThis.__pg430_events = [];
function shape(value) {{
  if (Array.isArray(value)) return 'array';
  if (value === null) return 'null';
  return typeof value === 'object' ? 'object' : typeof value;
}}
try {{
  const app = require(process.argv[2]);
  const result = app.handle();
  process.stdout.write(JSON.stringify({{ok: true, events: globalThis.__pg430_events, result_shape: shape(result), blocked_attempts: blockedAttempts}}));
}} catch (error) {{
  process.stdout.write(JSON.stringify({{ok: false, error: String(error && error.message || error), blocked_attempts: blockedAttempts}}));
  process.exitCode = 2;
}}
"""


def _runtime_app_code(spec: PackageSpec, *, reachable: bool) -> str:
    require_relative = spec.entry_relative.replace("\\", "/")
    require_path = f"./pkg/{require_relative}"
    calls = {
        "lodash": 'library.set({}, "profile.name", "alice")',
        "minimist": 'library(["--mode", "safe"])',
        "qs": 'library.parse("user=alice&theme=light")',
        "json5": 'library.parse("{enabled: true}")',
        "flat": 'library.unflatten({"profile.name": "alice"})',
        "merge": 'library({}, {profile: {name: "alice"}})',
        "deep-extend": 'library({}, {profile: {name: "alice"}})',
        "object-path": '(() => { const target = {}; library.withInheritedProps.set(target, "profile.name", "alice"); return target; })()',
        "dot-prop": 'library.set({}, "profile.name", "alice")',
        "set-value": 'library({}, "profile.name", "alice")',
        "mixin-deep": 'library({}, {profile: {name: "alice"}})',
        "defaults-deep": 'library({}, {profile: {name: "alice"}})',
    }
    load = f"const library = require({json.dumps(require_path)});"
    call = calls[spec.name]
    if not reachable:
        body = '  if (false) return ' + call + ';\n  return {kind: "not_invoked"};'
    else:
        body = f"  const value = {call};\n  globalThis.__pg430_events.push({{role: 'library', function: {json.dumps(spec.api_name)}}});\n  return value;"
    return (
        f"{load}\n"
        "function handle() {\n"
        "  globalThis.__pg430_events.push({role: 'application', function: 'handle'});\n"
        f"{body}\n"
        "}\n"
        "module.exports = {handle};\n"
    )


def _definition_line_for_api(spec: PackageSpec, version: str) -> Optional[int]:
    source = spec.source_text(version)
    if spec.name == "lodash":
        return _find_line(source, "function set(") or _find_line(source, "function set ")
    if spec.name == "minimist":
        return 1
    if spec.name == "json5":
        return _find_line(source, "function parse") or 1
    if spec.name == "flat":
        return _find_line(source, "function unflatten") or 1
    if spec.name == "merge":
        return _find_line(source, "var Public = function") or 1
    if spec.name == "deep-extend":
        return _find_line(source, "var deepExtend = module.exports") or 1
    if spec.name == "object-path":
        return _find_line(source, "objectPath.set = function") or 1
    if spec.name == "dot-prop":
        return _find_line(source, "set(obj, path, value)") or 1
    if spec.name == "set-value":
        return _find_line(source, "module.exports = function(obj, prop, val)") or 1
    if spec.name == "mixin-deep":
        return _find_line(source, "function mixinDeep(target, objects)") or 1
    if spec.name == "defaults-deep":
        return _find_line(source, "function defaultsDeep(target, objects)") or 1
    return 1


def _typed_source_contract(spec: PackageSpec, version: str) -> Dict[str, Any]:
    source = spec.source_text(version)
    root_line = _find_line(source, spec.root_marker)
    if root_line is None and version == spec.fixed_version:
        fixed_root_marker = {
            "lodash": "assignValue(nested, key, newValue)",
            "minimist": "o[key] = value",
            "qs": "obj[cleanRoot] = leaf",
            "json5": "Object.defineProperty(parent, key, {",
            "flat": "recipient[key1] = unflatten(target[key], opts)",
            "merge": "result[key] = sitem;",
            "deep-extend": "target[key] = val;",
            "object-path": "obj[currentPath] = value;",
            "dot-prop": "obj[p] = value;",
            "set-value": "current[key] = val;",
            "mixin-deep": "this[key] = val;",
            "defaults-deep": "target[key] = value;",
        }[spec.name]
        root_line = _find_line(source, fixed_root_marker)
    guard_line = _find_line(source, spec.fixed_guard_marker)
    candidate = version == spec.vulnerable_version and root_line is not None and guard_line is None
    clean = version == spec.fixed_version and guard_line is not None
    return {
        "contract_family": "prototype_boundary",
        "source_assignment_line": root_line,
        "boundary_guard_line": guard_line,
        "untrusted_key_to_object_write_candidate": bool(candidate),
        "fixed_control_clean": bool(clean),
        "typed_verdict": "candidate_violation" if candidate else ("control_clean" if clean else "unknown"),
        "consequence_class": "prototype_boundary",
        "activation_input_executed": False,
        "normal_call_only": True,
    }


def execute_package(case: PackageCase, *, timeout_seconds: float = 10.0) -> PackageExecution:
    """Execute one selected API in a disposable Node process.

    The package tree is copied to a temporary directory.  No package script,
    test command or arbitrary module is loaded; the runner blocks common
    filesystem/network/process modules before requiring the selected entry.
    """

    if os.environ.get("PG430_LOCAL_PACKAGE_EVAL", "1") != "1":
        raise RuntimeError("PG430_LOCAL_PACKAGE_EVAL=1 is required")
    with tempfile.TemporaryDirectory(prefix="pg430-js-") as raw_dir:
        temp_dir = Path(raw_dir)
        package_dest = temp_dir / "pkg"
        shutil.copytree(case.runtime_source_root, package_dest)
        supports = _RUNTIME_SUPPORT.get((case.spec.name, case.version))
        if supports is not None:
            items = [supports] if isinstance(supports, dict) else list(supports)
            for support in items:
                support_dest = package_dest / "node_modules" / str(support["name"])
                if not support_dest.exists():
                    shutil.copytree(Path(support["package_dir"]), support_dest)
        app_path = temp_dir / "app.js"
        runner_path = temp_dir / "runner.js"
        app_path.write_text(_runtime_app_code(case.spec, reachable=case.variant != "vulnerable_unreachable"), encoding="utf-8")
        runner_path.write_text(_runtime_runner_code(), encoding="utf-8")
        env = dict(os.environ)
        env["NODE_OPTIONS"] = ""
        env["PG430_LOCAL_PACKAGE_EVAL"] = "1"
        completed = subprocess.run(
            ["node", str(runner_path), str(app_path)],
            cwd=str(temp_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=float(timeout_seconds),
            check=False,
        )
        raw_output = (completed.stdout or "").strip()
        payload: Dict[str, Any]
        try:
            payload = json.loads(raw_output) if raw_output else {}
        except json.JSONDecodeError:
            payload = {"ok": False, "error": "invalid_runner_json"}
        events = list(payload.get("events") or []) if isinstance(payload, dict) else []
        library_seen = any(
            item.get("role") == "library" and item.get("function") == case.spec.api_name
            for item in events
            if isinstance(item, dict)
        )
        result_shape = str(payload.get("result_shape") or "none")
        app_frame_line = _find_line(case.app_code, "function handle") or 1
        frames = [InvocationFrame(MODEL_APP_PATH, "handle", "application", app_frame_line)]
        if library_seen:
            frames.append(InvocationFrame(MODEL_ENTRY_PATH, case.spec.api_name, "library", _definition_line_for_api(case.spec, case.version)))
        source_map = dict(case.analysis_files)
        witness = InvocationWitness(
            language="javascript",
            entry_file=MODEL_ENTRY_PATH,
            entry_function=case.spec.api_name,
            frames=tuple(frames),
            observed_effect="object_result" if library_seen else "none",
            pre_state={"api_loaded": "true"},
            post_state={"return_shape": result_shape},
            return_shape=result_shape,
            exception_shape="none" if bool(payload.get("ok")) else "runtime_error",
            call_count=1 if library_seen else 0,
            source_hashes=source_hashes(source_map),
            trace_line_hits=(),
        )
        typed = dict(_typed_source_contract(case.spec, case.version))
        typed.update({
            "normal_call_observed": bool(library_seen),
            "normal_input_label": case.spec.normal_input_label,
            "runtime_ok": bool(payload.get("ok")),
            "runtime_error": str(payload.get("error") or ""),
        })
        blocked_attempts = tuple(str(item) for item in list(payload.get("blocked_attempts") or []))
        return PackageExecution(
            case=case,
            witness=witness,
            typed_outcome=typed,
            result_shape=result_shape,
            runtime_error=str(payload.get("error") or ""),
            blocked_module_attempts=blocked_attempts,
        )


def source_contract_for_case(case: PackageCase) -> Dict[str, Any]:
    """Expose evaluator-only source facts to the experiment runner."""

    result = dict(_typed_source_contract(case.spec, case.version))
    source = case.spec.source_text(case.version)
    root_line = result.get("source_assignment_line")
    result.update({
        "package_name": case.spec.name,
        "package_version": case.version,
        "root_source_file": str(case.spec.source_path(case.version).relative_to(ROOT)).replace("\\", "/"),
        "root_source_line_hash": _sha256_text(source.splitlines()[int(root_line) - 1]) if root_line else "",
        "fixed_reference_version": case.spec.fixed_version,
        "fixed_reference_source_hash": _sha256_file(case.spec.source_path(case.spec.fixed_version)),
    })
    return result


def model_context_firewall(case: PackageCase, execution: PackageExecution) -> Dict[str, Any]:
    projection = execution.witness.to_model_projection()
    # Source text is necessarily visible to a white-box line-localizer.  The
    # firewall therefore checks explicit metadata fields in the model
    # projection, rather than falsely treating an incidental version-shaped
    # literal inside third-party source as a leaked label.
    serialized_projection = json.dumps(projection, ensure_ascii=False)
    forbidden = {
        "package_version": case.version,
        "expected_root_line": case.expected_root_line,
        "typed_verdict": str(execution.typed_outcome.get("typed_verdict") or ""),
        "evaluator_answer": "",
    }
    return {
        "package_version_absent": case.version not in serialized_projection,
        "expected_root_line_absent": "expected_root_line" not in serialized_projection,
        "typed_verdict_absent": "typed_verdict" not in serialized_projection,
        "evaluator_answer_absent": "evaluator_answer" not in serialized_projection,
        "root_location_not_in_projection": "trace_line_hits" not in projection,
        "forbidden_values_not_in_projection": all(str(value) not in serialized_projection for value in forbidden.values() if value),
    }


__all__ = [
    "MODEL_APP_PATH",
    "MODEL_ENTRY_PATH",
    "MODEL_ROOT_PATH",
    "PackageCase",
    "PackageExecution",
    "PackageSpec",
    "execute_package",
    "make_package_case",
    "make_package_cases",
    "model_context_firewall",
    "package_specs",
    "source_contract_for_case",
    "verify_allowlist",
]
