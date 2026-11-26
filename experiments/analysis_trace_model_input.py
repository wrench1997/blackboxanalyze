"""Evaluator-side builder for the anonymous analysis-trace model envelope.

This process is allowed to resolve the local allowlist case because it is the
test harness, not the neural readout.  It writes a torch envelope containing
only two finite FP32 tensors.  The model subprocess never receives the
witness key, package name, CVE, source path, or evaluator label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.pg566_hybrid_candidate_memory import cached_matrix, load_evidence, slot_pool  # noqa: E402


MODEL_CASES = {
    "uplot_assign_proto_guard": ("uplot", "CVE-2024-21489"),
    "conform_dom_proto_guard": ("@conform-to/dom", "CVE-2024-32866"),
    "requirejs_config_proto_guard": ("requirejs", "CVE-2024-38999"),
    "blackprint_set_deep_property_type_guard": ("@blackprint/engine", "CVE-2024-24294"),
}
ALLOWED_KEYS = frozenset({"candidate_features", "fixed_slot_features"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="build an anonymous numeric model envelope")
    parser.add_argument("--witness-id", required=True, choices=tuple(MODEL_CASES))
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _record_for_witness(records: list[dict[str, object]], witness_id: str) -> dict[str, object]:
    package_name, cve_id = MODEL_CASES[witness_id]
    matches = [
        row
        for row in records
        if row.get("package") == package_name
        and row.get("cve_id") == cve_id
        and (row.get("source") or {}).get("refs")
    ]
    if len(matches) != 1:
        raise RuntimeError("evaluator witness is not bound to exactly one immutable record")
    return matches[0]


def main() -> int:
    arguments = _arguments()
    output = arguments.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError("anonymous envelope output must stay inside the workspace") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    records = load_evidence()
    record = _record_for_witness(records, str(arguments.witness_id))
    features, slots, _refs, _items, _metadata = cached_matrix(
        record,
        "source",
        include_source_map=False,
        include_static_score=True,
    )
    envelope = {
        "candidate_features": features.float().contiguous(),
        "fixed_slot_features": slot_pool(features, slots).float().contiguous(),
    }
    if frozenset(envelope) != ALLOWED_KEYS:
        raise RuntimeError("anonymous envelope key contract failed")
    if any(value.dtype != torch.float32 for value in envelope.values()):
        raise RuntimeError("anonymous envelope must be FP32")
    if any(not bool(torch.isfinite(value).all()) for value in envelope.values()):
        raise RuntimeError("anonymous envelope contains nonfinite values")
    torch.save(envelope, output)
    print(
        json.dumps(
            {
                "status": "anonymous_envelope_written",
                "keys": sorted(envelope),
                "candidate_shape": list(envelope["candidate_features"].shape),
                "slot_shape": list(envelope["fixed_slot_features"].shape),
                "envelope_sha256": _sha256(output),
                "network_calls": 0,
                "package_code_executions": 0,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
