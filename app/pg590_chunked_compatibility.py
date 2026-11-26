"""Chunk-aware forward gate for the quarantined Model A successor.

Why a separate gate instead of changing ``audit_candidate_compatibility``
-----------------------------------------------------------------------
The flat gate compares a page's whole required window against one decoder window:

    forward_allowed = len(context_tokens) + reserved_output <= max_length

That is correct for the flat model and wrong for the chunked model, which never
sees a whole page at once: it encodes each ordered segment and composes segment
summaries.  Comparing 2676 against 1024 would reject a page the chunked model can
represent losslessly.

Redefining the shared gate would silently change what the flat collector reports, so
this module adds a *versioned* chunk-aware check and leaves the flat contract alone.
Both gates can then be reported side by side, which is what the receipt does.

What this gate does NOT establish
---------------------------------
Capacity is not capability.  A page passing this gate means the chunked model can
consume it without truncation or OOV substitution; it says nothing about the quality
of the untrained segment aggregation weights, and nothing about detection accuracy.
"""
from __future__ import annotations

from typing import Any, Mapping

from .chunked_page_input import PLAN_SCHEMA

SCHEMA = "bba-chunked-forward-gate-v1"
RESERVED_OUTPUT_TOKENS = 64


def chunked_compatibility(
    row: Mapping[str, Any],
    vocabulary: Mapping[str, int],
    *,
    max_segment_tokens: int,
    max_segments: int,
    max_length: int,
    reserved_output: int = RESERVED_OUTPUT_TOKENS,
) -> dict[str, Any]:
    """Decide whether the chunked model can consume one admitted row losslessly."""
    for name, value in (("max_segment_tokens", max_segment_tokens),
                        ("max_segments", max_segments),
                        ("max_length", max_length),
                        ("reserved_output", reserved_output)):
        if type(value) is not int or value < 1:
            raise ValueError(f"invalid_{name}")

    plan = row.get("chunked_input_plan")
    if not isinstance(plan, Mapping):
        raise ValueError("chunked_plan_missing")

    context = list(row.get("context_tokens") or [])
    unknown = sorted({token for token in context if token not in vocabulary})
    segment_count = plan.get("segment_count")
    segment_max = plan.get("max_segment_tokens")
    context_count = plan.get("context_token_count")

    required_segment_window = (int(segment_max) + reserved_output
                               if type(segment_max) is int else None)
    required_flat_window = len(context) + reserved_output

    checks = {
        "plan_schema_matches": plan.get("schema") == PLAN_SCHEMA,
        "plan_is_lossless": plan.get("lossless") is True,
        "segment_count_declared": type(segment_count) is int and segment_count >= 1,
        "segment_max_declared": type(segment_max) is int and segment_max >= 1,
        "plan_covers_context": type(context_count) is int and context_count == len(context),
        "segment_count_within_budget": (type(segment_count) is int
                                        and segment_count <= max_segments),
        "segment_fits_segment_capacity": (type(segment_max) is int
                                          and segment_max <= max_segment_tokens),
        "segment_plus_reserved_fits_model": (type(segment_max) is int
                                             and segment_max + reserved_output <= max_length),
        "no_out_of_vocabulary_tokens": not unknown,
    }

    blocked = [name for name, ok in checks.items() if not ok]
    return {
        "schema": SCHEMA,
        "sample_id": row.get("sample_id"),
        "chunked": True,
        "forward_allowed": not blocked,
        "blocked_reasons": blocked,
        "checks": checks,
        "segment_count": segment_count,
        "max_segment_tokens": segment_max,
        "max_segments": max_segments,
        "max_segment_capacity": max_segment_tokens,
        "max_length": max_length,
        "reserved_output_tokens": reserved_output,
        "required_flat_window": required_flat_window,
        "required_segment_window": required_segment_window,
        "context_token_count": len(context),
        "unknown_token_count": sum(1 for token in context if token not in vocabulary),
        "unknown_token_types": unknown,
        "truncation": "none" if checks["plan_is_lossless"] else "unknown",
        "note": "capacity only: passing this gate does not mean the untrained segment "
                "aggregation weights are useful, and it is not an accuracy result",
    }
