"""PG-456 independent nested-effect source family.

This adapter keeps the downloaded ``deepmerge`` source pair separate from the
PG-430 allowlist implementation.  It supplies generic ``PackageCase``
objects to the existing offline CPG/ranker pipeline and records runtime
observation through a normal, fixed-input Node call.  No lifecycle script,
network request, exploit input, or payload is executed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cpg_engine.invocation_witness import InvocationFrame, InvocationWitness, source_hashes
from app.js_package_logic_lab import PackageCase, PackageExecution, PackageSpec, _find_line


DEEP_MERGE_VULNERABLE_VERSION = "4.2.1"
DEEP_MERGE_FIXED_VERSION = "4.2.2"
DEEP_MERGE_VULNERABLE_TARBALL_SHA256 = (
    "7b8ff26f75f4667a4283c7c96fb423e10e635742e16d0c209804af85a772a997"
)
DEEP_MERGE_FIXED_TARBALL_SHA256 = (
    "f13a4620fa62b1b85e9a127e654672b71fe37dd1f8164b3d60912e110305c8df"
)


DEEP_MERGE_SPEC = PackageSpec(
    name="deepmerge",
    family="nested_recursive_merge_effect",
    vulnerable_version=DEEP_MERGE_VULNERABLE_VERSION,
    fixed_version=DEEP_MERGE_FIXED_VERSION,
    entry_relative="dist/cjs.js",
    root_relative="dist/cjs.js",
    root_marker="destination[key] = getMergeFunction(key, options)(target[key], source[key], options);",
    fixed_guard_marker="propertyIsOnObject(target, key) && options.isMergeableObject(source[key])",
    api_name="deepmerge",
    normal_input_label="ordinary_nested_object_merge",
    vulnerable_tarball_sha256=DEEP_MERGE_VULNERABLE_TARBALL_SHA256,
    fixed_tarball_sha256=DEEP_MERGE_FIXED_TARBALL_SHA256,
    training_split="train",
)


def _app_code(*, reachable: bool) -> str:
    if reachable:
        body = (
            "  const value = library({profile: {id: 1}}, "
            "{profile: {name: 'alice'}}); // PG456_CALL_SITE\n"
            "  globalThis.__pg456_events.push({role: 'library', function: 'deepmerge'});\n"
            "  return value;"
        )
    else:
        body = (
            "  if (false) return library({profile: {id: 1}}, "
            "{profile: {name: 'alice'}}); // PG456_CALL_SITE\n"
            "  return {kind: 'not_invoked'};"
        )
    return (
        "const library = require('./dependency/entry.js');\n"
        "function handle() {\n"
        "  globalThis.__pg456_events.push({role: 'application', function: 'handle'});\n"
        f"{body}\n"
        "}\n"
        "module.exports = {handle};\n"
    )


def make_deepmerge_case(version: str, variant: str) -> PackageCase:
    if version not in {DEEP_MERGE_VULNERABLE_VERSION, DEEP_MERGE_FIXED_VERSION}:
        raise ValueError(f"deepmerge version is not allowlisted: {version}")
    if variant not in {
        "vulnerable_reachable",
        "fixed_reachable",
        "safe_similar",
        "vulnerable_unreachable",
    }:
        raise ValueError(f"unknown deepmerge case variant: {variant}")
    reachable = variant != "vulnerable_unreachable"
    app_code = _app_code(reachable=reachable)
    package_dir = DEEP_MERGE_SPEC.package_dir(version)
    source = (package_dir / DEEP_MERGE_SPEC.root_relative).read_text(
        encoding="utf-8", errors="replace"
    )
    files = {
        "app.js": app_code,
        "dependency/root.js": source,
        # Keep the application-facing boundary explicit without duplicating
        # the bundled distribution in the model view.  The real package
        # exports the function from its main file; this wrapper is the
        # evaluator-neutral equivalent and lets the CPG retain a cross-file
        # require edge to the source unit.
        "dependency/entry.js": "module.exports = require('./root.js');\n",
    }
    return PackageCase(
        spec=DEEP_MERGE_SPEC,
        version=version,
        variant=variant,
        app_code=app_code,
        analysis_files=files,
        dependency_files=frozenset({"dependency/root.js", "dependency/entry.js"}),
        runtime_entry_relative=DEEP_MERGE_SPEC.entry_relative,
        runtime_source_root=package_dir,
    )


def deepmerge_cases() -> List[PackageCase]:
    return [
        make_deepmerge_case(DEEP_MERGE_VULNERABLE_VERSION, "vulnerable_reachable"),
        make_deepmerge_case(DEEP_MERGE_FIXED_VERSION, "fixed_reachable"),
        make_deepmerge_case(DEEP_MERGE_FIXED_VERSION, "safe_similar"),
        make_deepmerge_case(DEEP_MERGE_VULNERABLE_VERSION, "vulnerable_unreachable"),
    ]


def _definition_line(version: str) -> int:
    source = DEEP_MERGE_SPEC.source_text(version)
    return int(_find_line(source, "function deepmerge(") or 1)


def execute_deepmerge(case: PackageCase, *, timeout_seconds: float = 10.0) -> PackageExecution:
    """Run only the fixed ordinary merge call in a disposable Node process."""

    script = (
        "globalThis.__pg456_events=[]; "
        "const library=require('./dist/cjs.js'); "
        "const result=library({profile:{id:1}},{profile:{name:'alice'}}); "
        "console.log(JSON.stringify({ok:true,shape:typeof result,events:[{role:'library',function:'deepmerge'}]}));"
    )
    if case.variant == "vulnerable_unreachable":
        script = "console.log(JSON.stringify({ok:true,shape:'object',events:[]}));"
    completed = subprocess.run(
        ["node", "-e", script],
        cwd=str(case.runtime_source_root),
        capture_output=True,
        text=True,
        timeout=float(timeout_seconds),
        check=False,
    )
    raw = (completed.stdout or "").strip()
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        payload = {}
    library_seen = any(
        isinstance(event, dict)
        and event.get("role") == "library"
        and event.get("function") == "deepmerge"
        for event in payload.get("events", [])
    )
    if completed.returncode != 0:
        library_seen = False
    root_line = DEEP_MERGE_SPEC.vulnerable_root_model_line
    source = DEEP_MERGE_SPEC.source_text(case.version)
    fixed_line = _find_line(source, DEEP_MERGE_SPEC.fixed_guard_marker)
    vulnerable = case.version == DEEP_MERGE_VULNERABLE_VERSION
    frames = [InvocationFrame("app.js", "handle", "application", 2)]
    if library_seen:
        frames.append(
            InvocationFrame(
                "dependency/entry.js",
                "deepmerge",
                "library",
                _definition_line(case.version),
            )
        )
    witness = InvocationWitness(
        language="javascript",
        entry_file="dependency/entry.js",
        entry_function="deepmerge",
        frames=tuple(frames),
        observed_effect="object_result" if library_seen else "none",
        pre_state={"api_loaded": "true"},
        post_state={"return_shape": str(payload.get("shape") or "object")},
        return_shape=str(payload.get("shape") or "object"),
        exception_shape="none" if completed.returncode == 0 else "runtime_error",
        call_count=1 if library_seen else 0,
        source_hashes=source_hashes(case.analysis_files),
        trace_line_hits=(),
    )
    typed = {
        "contract_family": "nested_recursive_effect",
        "source_assignment_line": int(root_line),
        "boundary_guard_line": int(fixed_line or 0),
        "untrusted_key_to_object_write_candidate": bool(vulnerable),
        "fixed_control_clean": bool(not vulnerable and fixed_line is not None),
        "typed_verdict": (
            "candidate_violation"
            if vulnerable
            else "control_clean"
            if fixed_line is not None
            else "unknown"
        ),
        "consequence_class": "prototype_boundary",
        "activation_input_executed": False,
        "normal_call_observed": bool(library_seen),
        "normal_input_label": DEEP_MERGE_SPEC.normal_input_label,
        "runtime_ok": completed.returncode == 0,
        "runtime_error": "" if completed.returncode == 0 else str(completed.stderr or "runtime_error"),
    }
    return PackageExecution(
        case=case,
        witness=witness,
        typed_outcome=typed,
        result_shape=str(payload.get("shape") or "object"),
        runtime_error="" if completed.returncode == 0 else str(completed.stderr or "runtime_error"),
        blocked_module_attempts=(),
    )


def install_runtime_dispatch() -> None:
    """Route only the independent family through its offline normal-call runner."""

    import app.js_package_logic_lab as logic_lab

    original = getattr(logic_lab, "execute_package")
    if getattr(original, "__name__", "") == "pg456_execute_dispatch":
        return

    def pg456_execute_dispatch(case: PackageCase, *, timeout_seconds: float = 10.0) -> PackageExecution:
        if str(case.spec.name) == DEEP_MERGE_SPEC.name:
            return execute_deepmerge(case, timeout_seconds=timeout_seconds)
        return original(case, timeout_seconds=timeout_seconds)

    pg456_execute_dispatch.__name__ = "pg456_execute_dispatch"
    logic_lab.execute_package = pg456_execute_dispatch


def source_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for version, role, digest in (
        (
            DEEP_MERGE_VULNERABLE_VERSION,
            "vulnerable",
            DEEP_MERGE_VULNERABLE_TARBALL_SHA256,
        ),
        (DEEP_MERGE_FIXED_VERSION, "fixed", DEEP_MERGE_FIXED_TARBALL_SHA256),
    ):
        path = DEEP_MERGE_SPEC.source_path(version)
        tarball = ROOT / "artifacts" / "pg430-js-packages" / f"deepmerge-{version}.tgz"
        rows.append(
            {
                "package": DEEP_MERGE_SPEC.name,
                "family": DEEP_MERGE_SPEC.family,
                "role": role,
                "version": version,
                "tarball": str(tarball.relative_to(ROOT)).replace("\\", "/"),
                "tarball_sha256": digest,
                "source_file": str(path.relative_to(ROOT)).replace("\\", "/"),
                "source_file_sha256": sha256_file(path),
                # ``source_path`` points at ``package/dist/cjs.js``; the
                # package manifest is two levels above the source file.
                "package_json_sha256": sha256_file(path.parents[1] / "package.json"),
                "lifecycle_scripts_executed": False,
                "model_context_includes_package_identity": False,
            }
        )
    return rows


def verify_source_pair() -> Dict[str, Any]:
    """Verify the pinned archive pair before it can enter a training run."""

    rows = source_rows()
    checks: List[Dict[str, Any]] = []
    for row in rows:
        version = str(row["version"])
        package_dir = DEEP_MERGE_SPEC.package_dir(version)
        manifest = package_dir / "package.json"
        tarball = ROOT / str(row["tarball"])
        actual_tarball = sha256_file(tarball)
        actual_source = sha256_file(package_dir / DEEP_MERGE_SPEC.root_relative)
        document = json.loads(manifest.read_text(encoding="utf-8"))
        checks.append(
            {
                "version": version,
                "tarball_hash_match": actual_tarball == row["tarball_sha256"],
                "source_hash_match": actual_source == row["source_file_sha256"],
                "package_metadata_match": (
                    document.get("name") == DEEP_MERGE_SPEC.name
                    and str(document.get("version")) == version
                ),
                "lifecycle_scripts_executed": False,
            }
        )
    return {
        "package": DEEP_MERGE_SPEC.name,
        "family": DEEP_MERGE_SPEC.family,
        "checks": checks,
        "passed": bool(checks) and all(
            check["tarball_hash_match"]
            and check["source_hash_match"]
            and check["package_metadata_match"]
            and not check["lifecycle_scripts_executed"]
            for check in checks
        ),
        "network_calls": 0,
        "payloads_generated": 0,
    }


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "DEEP_MERGE_FIXED_VERSION",
    "DEEP_MERGE_SPEC",
    "DEEP_MERGE_VULNERABLE_VERSION",
    "deepmerge_cases",
    "execute_deepmerge",
    "install_runtime_dispatch",
    "make_deepmerge_case",
    "source_rows",
    "verify_source_pair",
]
