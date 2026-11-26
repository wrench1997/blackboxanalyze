"""Task-bound, local-only npm manifest and lockfile inventory.

This adapter compares exact resolved lockfile versions with the repository's
small, source-traceable local vulnerable/fixed pair catalog. It does not fetch
advisories, install or execute packages, prove reachability, or confirm a
vulnerability.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import uuid
from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "research" / "analysis_trace_cve_catalog_v1.json"
MAX_FILES = 2
MAX_FILE_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024
MAX_RESOLVED_PACKAGES = 20000
MAX_MATCHES = 128
SHA256 = re.compile(r"^[0-9a-f]{64}$")
PACKAGE_NAME = re.compile(r"^(?:@[a-z0-9][a-z0-9._-]{0,213}/)?[a-z0-9][a-z0-9._-]{0,213}$")
VERSION = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.+_-]{0,127}$")
ALLOWED_FILES = frozenset({"package.json", "package-lock.json", "npm-shrinkwrap.json"})
DEPENDENCY_SECTIONS = ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies")


def _canonical_uuid(value: object) -> str:
    try:
        if isinstance(value, str) and str(uuid.UUID(value)) == value and value == value.lower():
            return value
    except (TypeError, ValueError, AttributeError):
        pass
    raise ValueError("invalid_dependency_binding_id")


def _no_duplicate_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("invalid_json_constant")


def _decode_json(source: str, limit: int):
    if not isinstance(source, str):
        raise ValueError("invalid_dependency_content")
    try:
        encoded = source.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("invalid_dependency_encoding") from None
    if len(encoded) > limit:
        raise ValueError("dependency_selection_capacity_exceeded")
    return json.loads(encoded.decode("utf-8"), object_pairs_hook=_no_duplicate_pairs,
                      parse_constant=_reject_constant)


def validate_selection(task_id: str, selection_id: str, files: list[dict]):
    """Validate a native-selected manifest set and compute a content binding."""
    _canonical_uuid(task_id)
    _canonical_uuid(selection_id)
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError("invalid_dependency_selection_size")
    selected: dict[str, str] = {}
    entries = []
    seen = set()
    total = 0
    for row in files:
        if not isinstance(row, dict) or set(row) != {"path", "source"}:
            raise ValueError("invalid_dependency_file_entry")
        name, source = row["path"], row["source"]
        if (not isinstance(name, str) or name not in ALLOWED_FILES or "/" in name or "\\" in name or
                name.casefold() in seen or not isinstance(source, str)):
            raise ValueError("invalid_dependency_file_path")
        try:
            encoded = source.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("invalid_dependency_encoding") from None
        total += len(encoded)
        if len(encoded) > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError("dependency_selection_capacity_exceeded")
        seen.add(name.casefold())
        selected[name] = source
        entries.append({"path": name, "sha256": hashlib.sha256(encoded).hexdigest(),
                        "bytes": len(encoded)})
    if "package.json" not in selected:
        raise ValueError("dependency_manifest_required")
    if sum(name in selected for name in ("package-lock.json", "npm-shrinkwrap.json")) > 1:
        raise ValueError("multiple_dependency_lockfiles")
    entries.sort(key=lambda item: item["path"])
    binding = {"schema": "bba-repository-dependency-selection-v1", "task_id": task_id,
               "selection_id": selection_id, "files": entries}
    binding["selection_sha256"] = hashlib.sha256(json.dumps(
        binding, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    return binding, selected


def _safe_catalog_path(value: object, *, directory: bool) -> bool:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return False
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        return False
    path = (ROOT / Path(*relative.parts)).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        return False
    return path.is_dir() if directory else path.is_file()


def load_local_catalog(path: Path = CATALOG_PATH):
    """Read the pinned local pair index and source-record hashes; never use network."""
    raw = path.read_bytes()
    if len(raw) > 1024 * 1024:
        raise ValueError("dependency_catalog_too_large")
    document = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_pairs,
                          parse_constant=_reject_constant)
    if (not isinstance(document, dict) or document.get("catalog_id") != "analysis-trace-local-cve-pairs-v1" or
            document.get("status") != "local_allowlisted_source_pairs" or
            not isinstance(document.get("entries"), list) or not 1 <= len(document["entries"]) <= 64 or
            not isinstance(document.get("source_records"), list) or
            not isinstance(document.get("runtime_policy"), dict) or
            document["runtime_policy"].get("local_only") is not True or
            document["runtime_policy"].get("network_calls") != 0 or
            document["runtime_policy"].get("package_code_executions") != 0 or
            document["runtime_policy"].get("docker_started") is not False or
            document["runtime_policy"].get("wire_created") != 0 or
            document["runtime_policy"].get("payloads_generated") != 0 or
            document["runtime_policy"].get("postgresql_written") is not False or
            document["runtime_policy"].get("arbitrary_paths_allowed") is not False or
            document["runtime_policy"].get("arbitrary_urls_allowed") is not False or
            not isinstance(document.get("promotion"), dict) or
            document["promotion"].get("training_promotion_allowed") is not False or
            document["promotion"].get("memory_promotion_allowed") is not False or
            document["promotion"].get("payload_catalog_promotion_allowed") is not False or
            document["promotion"].get("vulnerability_claim_allowed") is not False or
            document["promotion"].get("production_ready") is not False):
        raise ValueError("dependency_catalog_contract_invalid")
    source_records = []
    seen_records = set()
    for name in document["source_records"]:
        if not isinstance(name, str) or name in seen_records or not _safe_catalog_path(name, directory=False):
            raise ValueError("dependency_catalog_source_record_invalid")
        seen_records.add(name)
        source_records.append({"path": name,
            "sha256": hashlib.sha256((ROOT / Path(*PurePosixPath(name).parts)).read_bytes()).hexdigest()})
    entries = {}
    seen_cases = set()
    for row in document["entries"]:
        if not isinstance(row, dict):
            raise ValueError("dependency_catalog_entry_invalid")
        package, case_id = row.get("package"), row.get("case_id")
        if (not isinstance(package, str) or not PACKAGE_NAME.fullmatch(package) or
                package in entries or not isinstance(case_id, str) or not case_id or case_id in seen_cases or
                not isinstance(row.get("vulnerable_version"), str) or
                not VERSION.fullmatch(row["vulnerable_version"]) or
                not isinstance(row.get("fixed_version"), str) or
                not VERSION.fullmatch(row["fixed_version"]) or
                row["vulnerable_version"] == row["fixed_version"] or
                not isinstance(row.get("source_tarball_sha256"), str) or
                not SHA256.fullmatch(row.get("source_tarball_sha256", "")) or
                not isinstance(row.get("fixed_tarball_sha256"), str) or
                not SHA256.fullmatch(row.get("fixed_tarball_sha256", "")) or
                row.get("source_manifest_status") != "source_and_fixed_hash_verified" or
                row.get("evidence_status") not in {"independently_reviewed_behavior_witness",
                    "independently_reviewed_mechanism_precheck", "oracle_verified_local_adapter",
                    "oracle_verified_local_adapter_root_unbound"} or
                not _safe_catalog_path(row.get("source_dir"), directory=True) or
                not _safe_catalog_path(row.get("fixed_dir"), directory=True)):
            raise ValueError("dependency_catalog_entry_invalid")
        entries[package] = row
        seen_cases.add(case_id)
    catalog_sha256 = hashlib.sha256(raw).hexdigest()
    binding = {
        "schema": "bba-local-dependency-catalog-binding-v1",
        "catalog_id": document["catalog_id"],
        "catalog_sha256": catalog_sha256,
        "source_records": source_records,
        "entry_count": len(entries),
        "network_calls": 0,
        "package_code_executions": 0,
        "finding_authority": False,
    }
    return document, entries, binding


def _manifest_dependencies(document: dict):
    result, declaration_count = {}, 0
    for section in DEPENDENCY_SECTIONS:
        value = document.get(section, {})
        if value is None:
            continue
        if not isinstance(value, dict):
            raise ValueError("manifest_dependency_section_invalid")
        for name, spec in value.items():
            if (not isinstance(name, str) or not PACKAGE_NAME.fullmatch(name) or
                    not isinstance(spec, str) or not spec or len(spec) > 256):
                raise ValueError("manifest_dependency_entry_invalid")
            declaration_count += 1
            result.setdefault(name, set()).add(spec)
    return result, declaration_count


def _valid_version(value):
    return isinstance(value, str) and VERSION.fullmatch(value) is not None


def _add_resolved(rows: dict, package, version, counter):
    if not isinstance(package, str) or not PACKAGE_NAME.fullmatch(package):
        return False
    if not _valid_version(version):
        return False
    versions = rows.setdefault(package, set())
    if version not in versions:
        versions.add(version)
        counter[0] += 1
        if counter[0] > MAX_RESOLVED_PACKAGES:
            raise ValueError("dependency_package_limit_exceeded")
    return True


def _lock_v1(lock: dict):
    rows, root_specs, unresolved = {}, {}, 0
    counter = [0]
    root = lock.get("dependencies", {})
    if not isinstance(root, dict):
        raise ValueError("lockfile_dependencies_invalid")
    for name, item in root.items():
        if not isinstance(item, dict):
            raise ValueError("lockfile_package_invalid")
        alias_name = item.get("name")
        if isinstance(alias_name, str) and alias_name != name:
            unresolved += 1
            continue
        if not _add_resolved(rows, name, item.get("version"), counter):
            unresolved += 1
        # npm lockfile v1 does not carry the root package's requested range in
        # a machine-readable slot, so direct consistency is not verifiable.
        root_specs[name] = None
        stack = [(name, item, 1)]
        while stack:
            parent, node, depth = stack.pop()
            if depth > 128:
                raise ValueError("lockfile_nesting_limit_exceeded")
            children = node.get("dependencies", {})
            if not isinstance(children, dict):
                raise ValueError("lockfile_dependencies_invalid")
            for child_name, child in children.items():
                if not isinstance(child, dict):
                    raise ValueError("lockfile_package_invalid")
                alias_name = child.get("name")
                if isinstance(alias_name, str) and alias_name != child_name:
                    unresolved += 1
                    continue
                if not _add_resolved(rows, child_name, child.get("version"), counter):
                    unresolved += 1
                stack.append((child_name, child, depth + 1))
    return rows, root_specs, 1, unresolved


def _package_name_from_lock_key(key: str):
    if key == "":
        return None
    if not isinstance(key, str) or "\\" in key or key.startswith("/"):
        raise ValueError("lockfile_package_path_invalid")
    parts = key.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("lockfile_package_path_invalid")
    indexes = [index for index, part in enumerate(parts) if part == "node_modules"]
    if not indexes:
        return None
    index = indexes[-1] + 1
    if index >= len(parts):
        raise ValueError("lockfile_package_path_invalid")
    if parts[index].startswith("@"):
        if index + 1 >= len(parts):
            raise ValueError("lockfile_package_path_invalid")
        return parts[index] + "/" + parts[index + 1]
    return parts[index]


def _lock_v2_v3(lock: dict, lockfile_version: int):
    packages = lock.get("packages")
    if not isinstance(packages, dict) or "" not in packages or not isinstance(packages[""], dict):
        raise ValueError("lockfile_packages_invalid")
    rows, unresolved, counter = {}, 0, [0]
    for key, item in packages.items():
        if not isinstance(key, str) or not isinstance(item, dict):
            raise ValueError("lockfile_package_invalid")
        package = _package_name_from_lock_key(key)
        if package is not None:
            alias_name = item.get("name")
            if isinstance(alias_name, str) and alias_name != package:
                unresolved += 1
                continue
            if not _add_resolved(rows, package, item.get("version"), counter):
                unresolved += 1
    root_specs = {}
    root = packages[""]
    for section in DEPENDENCY_SECTIONS:
        value = root.get(section, {})
        if value is None:
            continue
        if not isinstance(value, dict):
            raise ValueError("lockfile_root_dependency_section_invalid")
        for name, spec in value.items():
            if isinstance(name, str) and isinstance(spec, str):
                root_specs[name] = spec
    return rows, root_specs, lockfile_version, unresolved


def _parse_lock(lock_source: str, lock_name: str):
    lock = _decode_json(lock_source, MAX_FILE_BYTES)
    if not isinstance(lock, dict) or type(lock.get("lockfileVersion")) is not int:
        raise ValueError("lockfile_version_missing")
    version = lock["lockfileVersion"]
    if version == 1:
        return _lock_v1(lock)
    if version in (2, 3):
        return _lock_v2_v3(lock, version)
    raise ValueError("unsupported_lockfile_version")


def _incomplete(binding, catalog_binding, reason):
    return {
        "schema": "bba-repository-dependency-analysis-v1",
        "status": "incomplete",
        "reason": reason,
        "binding": binding,
        "catalog_binding": catalog_binding,
        "analysis_state": "incomplete",
        "lockfile_state": "unknown",
        "counts": {"manifest_declaration_count": 0, "resolved_package_count": 0,
                    "unresolved_package_count": 0, "allowlisted_package_count": 0,
                    "match_count": 0, "root_unbound_pair_count": 0},
        "matches": [],
        "coverage": "incomplete_unknown",
        "reachable": "not_established",
        "runtime_effect": "not_evaluated",
        "finding_authority": False,
        "execution_authority": False,
        "network_calls": 0,
        "package_code_executions": 0,
        "vulnerability_claim_allowed": False,
    }


def analyze_selection(task_id: str, selection_id: str, files: list[dict], *, catalog_path: Path = CATALOG_PATH):
    """Analyze only explicitly supplied npm JSON metadata; never run package code."""
    binding, selected = validate_selection(task_id, selection_id, files)
    _catalog, catalog_entries, catalog_binding = load_local_catalog(catalog_path)
    manifest_source = selected["package.json"]
    try:
        manifest = _decode_json(manifest_source, MAX_FILE_BYTES)
        if not isinstance(manifest, dict):
            raise ValueError("manifest_shape_invalid")
        declarations, declaration_count = _manifest_dependencies(manifest)
    except (ValueError, RecursionError, UnicodeError):
        return _incomplete(binding, catalog_binding, "manifest_invalid_or_unsupported")

    lock_name = next((name for name in ("package-lock.json", "npm-shrinkwrap.json") if name in selected), None)
    if lock_name is None:
        result = _incomplete(binding, catalog_binding, "lockfile_not_selected")
        result["analysis_state"] = "manifest_only_unresolved"
        result["lockfile_state"] = "not_selected"
        result["reason"] = "lockfile_not_selected"
        result["counts"]["manifest_declaration_count"] = declaration_count
        return result

    try:
        resolved, lock_root_specs, lockfile_version, unresolved_count = _parse_lock(selected[lock_name], lock_name)
        if lock_name == "npm-shrinkwrap.json" and not selected.get("package.json"):
            raise ValueError("manifest_required")
    except (ValueError, RecursionError, UnicodeError):
        return _incomplete(binding, catalog_binding, "lockfile_invalid_or_unsupported")

    matches = []
    allowlisted_seen = set()
    for package, versions in sorted(resolved.items()):
        entry = catalog_entries.get(package)
        if entry is None:
            continue
        allowlisted_seen.add(package)
        specs = declarations.get(package, set())
        lock_spec = lock_root_specs.get(package)
        direct_mismatch = bool(specs) and lockfile_version != 1 and (len(specs) != 1 or lock_spec not in specs)
        direct_unverified = bool(specs) and lockfile_version == 1
        relation = ("direct_declaration_mismatch_or_missing" if direct_mismatch else
                    "direct_consistency_unverified" if direct_unverified else
                    "direct_declaration_consistent" if specs else
                    "not_declared_directly_or_transitive")
        for version in sorted(versions):
            pair_version_match = version in {entry["vulnerable_version"], entry["fixed_version"]}
            if version == entry["vulnerable_version"]:
                classification = "known_local_vulnerable_pair_version_match"
            elif version == entry["fixed_version"]:
                classification = "known_local_fixed_pair_reference_match"
            else:
                classification = "known_local_package_version_not_in_pair"
            if (pair_version_match and
                    entry["evidence_status"] == "oracle_verified_local_adapter_root_unbound"):
                classification = "known_local_pair_version_match_source_root_unbound"
            if direct_mismatch:
                classification = "direct_manifest_lock_mismatch"
            elif direct_unverified:
                classification = "direct_manifest_lock_unverified"
            matches.append({
                "case_id": entry["case_id"],
                "package": package,
                "cve_id": entry["cve_id"],
                "observed_version": version,
                "vulnerable_version": entry["vulnerable_version"],
                "fixed_version": entry["fixed_version"],
                "classification": classification,
                "manifest_lock_relation": relation,
                "evidence_status": entry["evidence_status"],
                "source_manifest_status": entry["source_manifest_status"],
                "source_tarball_sha256": entry["source_tarball_sha256"],
                "fixed_tarball_sha256": entry["fixed_tarball_sha256"],
                "source_records": list(catalog_binding["source_records"]),
            })
            if len(matches) > MAX_MATCHES:
                return _incomplete(binding, catalog_binding, "catalog_match_limit_exceeded")
    matches.sort(key=lambda item: (item["package"], item["observed_version"], item["case_id"]))
    total_resolved = sum(len(versions) for versions in resolved.values())
    state = "partial_lockfile_inventory" if unresolved_count else "resolved_lockfile_inventory"
    return {
        "schema": "bba-repository-dependency-analysis-v1",
        "status": "dependency_inventory_analysis",
        "binding": binding,
        "catalog_binding": catalog_binding,
        "analysis_state": state,
        "lockfile_state": f"npm_lockfile_v{lockfile_version}",
        "lockfile_name": lock_name,
        "counts": {
            "manifest_declaration_count": declaration_count,
            "resolved_package_count": total_resolved,
            "unresolved_package_count": unresolved_count,
            "allowlisted_package_count": len(allowlisted_seen),
            "match_count": sum(item["classification"] == "known_local_vulnerable_pair_version_match"
                                for item in matches),
            "root_unbound_pair_count": sum(
                item["evidence_status"] == "oracle_verified_local_adapter_root_unbound" and
                item["observed_version"] in {item["vulnerable_version"], item["fixed_version"]}
                for item in matches),
        },
        "matches": matches,
        "coverage": "partial_local_exact_pair_catalog_only" if unresolved_count
            else "local_exact_pair_catalog_only",
        "reachable": "not_established",
        "runtime_effect": "not_evaluated",
        "finding_authority": False,
        "execution_authority": False,
        "network_calls": 0,
        "package_code_executions": 0,
        "vulnerability_claim_allowed": False,
    }


def _valid_binding(binding: object, task_id: str) -> bool:
    if not isinstance(binding, dict) or set(binding) != {
            "schema", "task_id", "selection_id", "files", "selection_sha256"}:
        return False
    selection_sha256 = binding.get("selection_sha256")
    if (binding.get("schema") != "bba-repository-dependency-selection-v1" or
            binding.get("task_id") != task_id or not isinstance(selection_sha256, str) or
            not SHA256.fullmatch(selection_sha256)):
        return False
    try:
        _canonical_uuid(binding.get("selection_id"))
    except ValueError:
        return False
    files = binding.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        return False
    seen = set()
    total = 0
    for row in files:
        if not isinstance(row, dict) or set(row) != {"path", "sha256", "bytes"}:
            return False
        name = row.get("path")
        size = row.get("bytes")
        file_sha256 = row.get("sha256")
        if (not isinstance(name, str) or name not in ALLOWED_FILES or name.casefold() in seen or
                type(size) is not int or not 0 <= size <= MAX_FILE_BYTES or
                not isinstance(file_sha256, str) or not SHA256.fullmatch(file_sha256)):
            return False
        seen.add(name.casefold())
        total += size
    if (total > MAX_TOTAL_BYTES or "package.json" not in seen or
            sum(name in seen for name in ("package-lock.json", "npm-shrinkwrap.json")) > 1):
        return False
    body = {key: binding[key] for key in ("schema", "task_id", "selection_id", "files")}
    expected = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()
    return expected == binding["selection_sha256"]


def _valid_authorization(value: object, task_id: str, binding: dict) -> bool:
    required_v1 = {
            "schema", "authorization_id", "task_id", "selection_id", "selection_sha256",
            "file_count", "confirmed", "scope", "source_retention", "confirmation_surface",
            "attestation"}
    required_v2 = required_v1 | {"repository_root_binding_sha256", "root_binding_basis"}
    if not isinstance(value, dict) or frozenset(value) not in {
            frozenset(required_v1), frozenset(required_v2)}:
        return False
    is_v2 = value.get("schema") == "bba-repository-dependency-authorization-v2"
    if (is_v2 != (set(value) == required_v2) or value.get("schema") not in {
            "bba-repository-dependency-authorization-v1", "bba-repository-dependency-authorization-v2"}):
        return False
    try:
        _canonical_uuid(value.get("authorization_id"))
    except ValueError:
        return False
    common_valid = (value.get("task_id") == task_id and value.get("selection_id") == binding["selection_id"] and
            value.get("selection_sha256") == binding["selection_sha256"] and
            type(value.get("file_count")) is int and value.get("file_count") == len(binding["files"]) and
            value.get("confirmed") is True and
            value.get("scope") == "local_dependency_metadata_analysis" and
            value.get("source_retention") == "transient_worker_only" and
            value.get("confirmation_surface") == "native_main_dialog" and
            value.get("attestation") == "desktop_confirmation_claim_not_cryptographic")
    if not common_valid:
        return False
    if not is_v2:
        return True
    return (isinstance(value.get("repository_root_binding_sha256"), str) and
            SHA256.fullmatch(value["repository_root_binding_sha256"]) is not None and
            value.get("root_binding_basis") == "native_explicit_directory_selection")


def _valid_match(row: object, catalog_entries: dict, catalog_binding: dict) -> bool:
    if not isinstance(row, dict) or set(row) != {
            "case_id", "package", "cve_id", "observed_version", "vulnerable_version", "fixed_version",
            "classification", "manifest_lock_relation", "evidence_status", "source_manifest_status",
            "source_tarball_sha256", "fixed_tarball_sha256", "source_records"}:
        return False
    package = row.get("package")
    if not isinstance(package, str):
        return False
    entry = catalog_entries.get(package)
    if not entry:
        return False
    version = row.get("observed_version")
    classification = ("known_local_vulnerable_pair_version_match" if version == entry["vulnerable_version"]
        else "known_local_fixed_pair_reference_match" if version == entry["fixed_version"]
        else "known_local_package_version_not_in_pair")
    relation = row.get("manifest_lock_relation")
    if relation == "direct_declaration_mismatch_or_missing":
        classification = "direct_manifest_lock_mismatch"
    elif relation == "direct_consistency_unverified":
        classification = "direct_manifest_lock_unverified"
    elif (version in {entry["vulnerable_version"], entry["fixed_version"]} and
            entry["evidence_status"] == "oracle_verified_local_adapter_root_unbound"):
        classification = "known_local_pair_version_match_source_root_unbound"
    return (row.get("case_id") == entry["case_id"] and row.get("cve_id") == entry["cve_id"] and
            row.get("vulnerable_version") == entry["vulnerable_version"] and
            row.get("fixed_version") == entry["fixed_version"] and
            row.get("classification") == classification and
            relation in {"direct_declaration_consistent", "not_declared_directly_or_transitive",
                         "direct_declaration_mismatch_or_missing", "direct_consistency_unverified"} and
            row.get("evidence_status") == entry["evidence_status"] and
            row.get("source_manifest_status") == entry["source_manifest_status"] and
            row.get("source_tarball_sha256") == entry["source_tarball_sha256"] and
            row.get("fixed_tarball_sha256") == entry["fixed_tarball_sha256"] and
            row.get("source_records") == catalog_binding["source_records"])


def project_dependency_evidence(task, event_rows, *, catalog_path: Path = CATALOG_PATH,
                                window_complete: bool = True):
    """Validate the latest event against the current catalog; stale metadata fails closed."""
    if type(window_complete) is not bool:
        raise ValueError("invalid_dependency_projection_window")
    task_id = task.get("id") if isinstance(task, Mapping) else None
    revision = task.get("revision") if isinstance(task, Mapping) else None
    if (not isinstance(task_id, str) or type(revision) is not int or revision < 0 or
            not isinstance(event_rows, (list, tuple))):
        raise ValueError("invalid_dependency_projection_task")
    base = {
        "schema": "bba-repository-dependency-evidence-v1", "task_id": task_id,
        "task_revision": revision, "state": "not_observed" if window_complete else "unknown_window_truncated",
        "classification": "dependency_version_inventory_not_reachability_evidence",
        "finding_authority": False, "execution_authority": False,
        "reachable": "not_established", "runtime_effect": "not_evaluated",
        "vulnerability_claim_allowed": False, "event_window_complete": bool(window_complete),
        "repository_root_binding": {"state": "not_provided", "sha256": None,
            "basis": "not_established", "cryptographic": False},
    }
    rows = [row for row in event_rows if isinstance(row, Mapping) and
            row.get("type") == "repository_dependency_analysis" and row.get("task_id") == task_id]
    if any(type(row.get("sequence")) is not int or row["sequence"] < 1 for row in rows):
        return {**base, "state": "incomplete", "reason": "invalid_dependency_event_sequence"}
    rows = [row for row in rows if row["sequence"] <= revision]
    if not rows:
        return base
    latest_sequence = max(row["sequence"] for row in rows)
    latest_rows = [row for row in rows if row["sequence"] == latest_sequence]
    if len(latest_rows) != 1:
        return {**base, "state": "incomplete", "reason": "ambiguous_dependency_event"}
    latest = latest_rows[0]
    payload = latest.get("payload")
    if not isinstance(payload, dict):
        return {**base, "state": "incomplete", "reason": "invalid_dependency_receipt"}
    try:
        _document, entries, current_catalog = load_local_catalog(catalog_path)
    except (OSError, TypeError, ValueError, UnicodeError, RecursionError):
        return {**base, "state": "stale_contract", "reason": "local_catalog_unavailable"}
    binding = payload.get("binding")
    auth = payload.get("dependency_authorization")
    if not _valid_binding(binding, task_id) or not _valid_authorization(auth, task_id, binding):
        return {**base, "state": "incomplete", "reason": "invalid_dependency_binding_or_authorization",
                "dependency_event_sequence": latest_sequence}
    result = {**base, "selection_sha256": binding["selection_sha256"],
              "dependency_event_sequence": latest_sequence, "selected_file_count": len(binding["files"]),
              "catalog_sha256": current_catalog["catalog_sha256"]}
    if auth.get("schema") == "bba-repository-dependency-authorization-v2":
        result["repository_root_binding"] = {
            "state": "native_explicit_directory_selection_asserted",
            "sha256": auth["repository_root_binding_sha256"],
            "basis": auth["root_binding_basis"], "cryptographic": False}
    if payload.get("catalog_binding") != current_catalog:
        return {**result, "state": "stale_contract", "reason": "catalog_binding_changed"}
    if payload.get("status") == "incomplete":
        reason = payload.get("reason")
        safe_reasons = {"manifest_invalid_or_unsupported", "lockfile_not_selected",
                        "lockfile_invalid_or_unsupported", "catalog_match_limit_exceeded"}
        return {**result, "state": "incomplete", "reason": reason if reason in safe_reasons else "analysis_incomplete",
                "analysis_state": payload.get("analysis_state", "incomplete"),
                "lockfile_state": payload.get("lockfile_state", "unknown")}
    expected_keys = {"schema", "status", "binding", "catalog_binding", "analysis_state", "lockfile_state",
        "lockfile_name", "counts", "matches", "coverage", "reachable", "runtime_effect",
        "finding_authority", "execution_authority", "network_calls", "package_code_executions",
        "vulnerability_claim_allowed", "dependency_authorization"}
    counts = payload.get("counts")
    matches = payload.get("matches")
    match_keys = ([(item.get("package"), item.get("observed_version"), item.get("case_id"))
                  for item in matches if isinstance(item, dict)] if isinstance(matches, list) else [])
    sorted_match_keys = sorted(match_keys, key=lambda key: tuple(str(part) for part in key))
    if (set(payload) != expected_keys or payload.get("schema") != "bba-repository-dependency-analysis-v1" or
            payload.get("status") != "dependency_inventory_analysis" or payload.get("binding") != binding or
            payload.get("analysis_state") not in {"resolved_lockfile_inventory", "partial_lockfile_inventory"} or
            payload.get("lockfile_state") not in {"npm_lockfile_v1", "npm_lockfile_v2", "npm_lockfile_v3"} or
            payload.get("lockfile_name") not in {"package-lock.json", "npm-shrinkwrap.json"} or
            payload.get("coverage") != ("partial_local_exact_pair_catalog_only"
                if payload.get("analysis_state") == "partial_lockfile_inventory"
                else "local_exact_pair_catalog_only") or
            payload.get("reachable") != "not_established" or payload.get("runtime_effect") != "not_evaluated" or
            payload.get("finding_authority") is not False or payload.get("execution_authority") is not False or
            payload.get("network_calls") != 0 or payload.get("package_code_executions") != 0 or
            payload.get("vulnerability_claim_allowed") is not False or not isinstance(counts, dict) or
            set(counts) != {"manifest_declaration_count", "resolved_package_count", "unresolved_package_count",
                            "allowlisted_package_count", "match_count", "root_unbound_pair_count"} or
            any(type(value) is not int or value < 0 or value > MAX_RESOLVED_PACKAGES for value in counts.values()) or
            not isinstance(matches, list) or len(matches) > MAX_MATCHES or
            not all(_valid_match(item, entries, current_catalog) for item in matches) or
            len(set(match_keys)) != len(match_keys) or match_keys != sorted_match_keys or
            counts["match_count"] != sum(item["classification"] == "known_local_vulnerable_pair_version_match"
                                         for item in matches) or
            counts["root_unbound_pair_count"] != sum(
                item["evidence_status"] == "oracle_verified_local_adapter_root_unbound" and
                item["observed_version"] in {item["vulnerable_version"], item["fixed_version"]}
                for item in matches) or
            counts["allowlisted_package_count"] != len({item["package"] for item in matches}) or
            counts["resolved_package_count"] < counts["allowlisted_package_count"] or
            (counts["unresolved_package_count"] > 0) !=
                (payload.get("analysis_state") == "partial_lockfile_inventory")):
        return {**result, "state": "incomplete", "reason": "invalid_dependency_receipt"}
    return {**result, "state": payload["analysis_state"], "analysis_state": payload["analysis_state"],
            "lockfile_state": payload["lockfile_state"], "coverage": payload["coverage"],
            "counts": dict(counts), "matches": [dict(item) for item in matches]}


def project_dependency_context(task, event_rows, *, catalog_path: Path = CATALOG_PATH,
                               window_complete: bool = True):
    """Expose only opaque task binding and evidence limits to the model."""
    projected = project_dependency_evidence(task, event_rows, catalog_path=catalog_path,
                                             window_complete=window_complete)
    return {
        "schema": "bba-deepseek-dependency-context-v1",
        "state": ("snapshot_bound" if projected["state"] == "resolved_lockfile_inventory" else
                  "snapshot_partial" if projected["state"] == "partial_lockfile_inventory" else
                  "snapshot_incomplete" if projected["state"] == "incomplete" else
                  "snapshot_stale" if projected["state"] == "stale_contract" else projected["state"]),
        "selection_sha256": projected.get("selection_sha256"),
        "catalog_sha256": projected.get("catalog_sha256"),
        "classification": "dependency_version_metadata_not_reachability_evidence",
        "reachability": "not_established", "runtime_effect": "not_evaluated",
        "finding_authority": False, "execution_authority": False,
    }
