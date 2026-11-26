"""PG-590 1b: the finite probe-token space and the untrained-row ledger.

Why this module exists
----------------------
The 13-slot target writer already emits a ``candidate_probe`` hypothesis block beside the
page record, but nothing put those tokens into the model input.  Concatenating them at the
plan layer needs two things this module provides.

**A finite, spec-derived token inventory.**  The probe vocabulary is *not* fitted from
observed rows -- it is enumerated from the declared shape matrix
(``SHAPES`` x ``PARAMETER_ORDER_BUCKETS``).  That keeps the append-only vocabulary
contract intact: a token exists because the ontology says it can be emitted, not because
some cohort happened to emit it.

**An honest ledger for untrained embedding rows.**  ``expand_state`` appends embedding
rows and the existing metadata carries a single ``cumulative_new_embedding_rows`` scalar
plus one ``new_rows_training_steps`` counter.  That pair cannot express "the R3a rows were
trained for 200 steps but these 11 probe rows were never trained", which is exactly the
state a new append-only migration creates.  ``untrained_embedding_row_ranges`` records
``[start, end)`` ranges that still have zero optimiser steps, so a readiness gate can block
on them instead of silently reporting ``forward_allowed`` for untrained coordinates.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

PROBE_TOKEN_SPACE_SCHEMA = "bba-pg590-probe-token-space-v1"
PARAMETER_ORDER_BUCKETS = (1, 2, 3, 4)

# The framing tokens the probe block is wrapped in.  Kept explicit because the splice
# helper refuses any probe token that could collide with the page's axis block or the
# chunk framing, and these two are the only bracket tokens the probe space owns.
PROBE_FRAMING = ("[CANDIDATE_PROBE_BOS]", "[CANDIDATE_PROBE_EOS]")

# Prefixes that belong to the page record's own structure.  A probe token carrying one of
# these would make ``axis_positions`` see two axis tokens (or two chunk frames) and the
# model would fail closed at forward time -- better to reject it at inventory time.
RESERVED_PAGE_PREFIXES = ("runtime_", "[CHUNK")


def declared_probe_inventory() -> tuple[list[str], dict[str, Any]]:
    """Enumerate the whole probe token space from declarations only.

    Returns ``(tokens, report)``.  ``tokens`` is sorted so the inventory is deterministic
    and an audit can diff two builds byte-for-byte.
    """
    from .pg590_candidate_probe import (
        OBSERVED_SINK_REFS,
        SHAPES,
        build_candidate_probe,
        candidate_probe_tokens,
    )

    shapes = sorted(SHAPES)
    tokens: set[str] = set()
    per_shape: dict[str, int] = {}
    for shape in shapes:
        before = len(tokens)
        for bucket in PARAMETER_ORDER_BUCKETS:
            probe = build_candidate_probe(shape, parameter_order_bucket=bucket)
            tokens.update(candidate_probe_tokens(probe))
        per_shape[shape] = len(tokens) - before

    # v2 probes carry one extra field: which DOM location the shape is aimed at.
    # Enumerated only for the sinks that have runtime evidence, so the inventory
    # never claims coordinates nobody has observed.
    sinks = sorted(OBSERVED_SINK_REFS)
    per_sink: dict[str, int] = {}
    for sink in sinks:
        before = len(tokens)
        for shape in shapes:
            for bucket in PARAMETER_ORDER_BUCKETS:
                probe = build_candidate_probe(
                    shape, parameter_order_bucket=bucket, sink_context_ref=sink)
                tokens.update(candidate_probe_tokens(probe))
        per_sink[sink] = len(tokens) - before

    ordered = sorted(tokens)
    reserved = sorted(token for token in ordered
                      if token.startswith(RESERVED_PAGE_PREFIXES))
    if reserved:
        raise ValueError("probe_token_collides_with_page_structure:" + ",".join(reserved))
    if not set(PROBE_FRAMING) <= set(ordered):
        raise ValueError("probe_framing_tokens_missing")

    report = {
        "schema": PROBE_TOKEN_SPACE_SCHEMA,
        "shapes": shapes,
        "parameter_order_buckets": list(PARAMETER_ORDER_BUCKETS),
        "sinks": sinks,
        "token_count": len(ordered),
        "tokens_sha256_source": ordered,
        "tokens_per_shape": per_shape,
        "tokens_per_sink": per_sink,
        "framing_tokens": list(PROBE_FRAMING),
        "reserved_prefix_collisions": reserved,
        "note": "enumerated from the declared shape matrix and the observed sinks, never from observed rows",
    }
    return ordered, report


def append_untrained_range(metadata: Mapping[str, Any], start: int, end: int) -> list[list[int]]:
    """Return the ledger with ``[start, end)`` recorded as untrained.

    Fail closed on a non-advancing or overlapping range: the ledger is only useful if it
    can be trusted to mean "these rows have never seen a gradient".
    """
    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        raise ValueError("invalid_untrained_row_range")
    existing = metadata.get("untrained_embedding_row_ranges") or []
    if not isinstance(existing, list):
        raise ValueError("invalid_untrained_row_ledger")
    ranges: list[list[int]] = []
    for entry in existing:
        if (not isinstance(entry, (list, tuple)) or len(entry) != 2
                or type(entry[0]) is not int or type(entry[1]) is not int
                or entry[1] <= entry[0]):
            raise ValueError("invalid_untrained_row_ledger")
        ranges.append([int(entry[0]), int(entry[1])])
    for old_start, old_end in ranges:
        if start < old_end and old_start < end:
            raise ValueError("overlapping_untrained_row_range")
    ranges.append([start, end])
    ranges.sort()
    return ranges


def untrained_row_ranges(metadata: Mapping[str, Any]) -> list[list[int]]:
    """Read the ledger, tolerating absence (older checkpoints) but not malformed data."""
    raw = metadata.get("untrained_embedding_row_ranges")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("invalid_untrained_row_ledger")
    ranges: list[list[int]] = []
    for entry in raw:
        if (not isinstance(entry, (list, tuple)) or len(entry) != 2
                or type(entry[0]) is not int or type(entry[1]) is not int
                or entry[1] <= entry[0]):
            raise ValueError("invalid_untrained_row_ledger")
        ranges.append([int(entry[0]), int(entry[1])])
    return ranges


def untrained_row_count(metadata: Mapping[str, Any]) -> int:
    return sum(end - start for start, end in untrained_row_ranges(metadata))


def probe_tokens_covered(vocabulary: Mapping[str, int]) -> dict[str, Any]:
    """Check every declared probe token against a vocabulary (audit helper)."""
    tokens, _report = declared_probe_inventory()
    missing = [token for token in tokens if token not in vocabulary]
    return {
        "declared_probe_token_count": len(tokens),
        "missing_probe_token_count": len(missing),
        "missing_probe_tokens": missing,
        "covered": not missing,
    }
