"""Lossless, ordered page plans for observations larger than one model window.

This is an input contract, not a vocabulary fitter or capability gate. It
preserves each canonical tokenizer chunk and the runtime axis block, and rejects
unknown coordinates or any plan that would require truncation.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any

from .audit_runtime_contract import digest
from .audit_web_observation import encode_successor
from .pg331_web_tokenizer import tokenize_web_observation


PLAN_SCHEMA = "bba-chunked-whole-page-plan-v1"
SEGMENT_KIND_IDS = {"page_chunk": 0, "core_axes": 1, "structural_tail": 2}


def vocabulary_sha256(vocabulary: Mapping[str, int]) -> str:
    """Fingerprint the exact token-to-id assignment used by a page batch.

    Equal vocabulary sizes are not sufficient: a permuted mapping silently
    changes every embedding lookup while preserving tensor shapes.
    """
    if not isinstance(vocabulary, Mapping) or not vocabulary:
        raise ValueError("invalid_candidate_vocabulary")
    if any(not isinstance(token, str) or not token or type(index) is not int
           for token, index in vocabulary.items()):
        raise ValueError("invalid_candidate_vocabulary")
    if sorted(vocabulary.values()) != list(range(len(vocabulary))):
        raise ValueError("invalid_candidate_vocabulary")
    ordered = [None] * len(vocabulary)
    for token, index in vocabulary.items():
        ordered[index] = token
    return digest(ordered)


@dataclass(frozen=True)
class PageSegment:
    kind: str
    index: int
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class ChunkedPageInputPlan:
    schema: str
    input_sha256: str
    context_sha256: str
    context_tokens: tuple[str, ...]
    segments: tuple[PageSegment, ...]
    axis_segment_index: int
    context_token_count: int
    max_segment_tokens: int
    lossless: bool


def _append_tail(segments: list[PageSegment], tokens: Sequence[str], *, max_segment_tokens: int) -> None:
    for offset in range(0, len(tokens), max_segment_tokens):
        part = tuple(tokens[offset:offset + max_segment_tokens])
        segments.append(PageSegment("structural_tail", len(segments), part))


def build_chunked_page_plan(
    record: Mapping[str, Any],
    *,
    max_segment_tokens: int,
    max_segments: int = 128,
) -> ChunkedPageInputPlan:
    """Partition a canonical successor stream without changing token order."""
    if type(max_segment_tokens) is not int or max_segment_tokens < 1:
        raise ValueError("invalid_segment_capacity")
    if type(max_segments) is not int or max_segments < 1:
        raise ValueError("invalid_segment_budget")
    observations = record.get("observations")
    core_axes = record.get("core_axes")
    if not isinstance(observations, Mapping) or not isinstance(core_axes, Mapping):
        raise ValueError("canonical_page_record_required")
    if encode_successor(observations, core_axes) != record:
        raise ValueError("chunked_page_record_not_canonical")

    tokens = record.get("context_tokens")
    if not isinstance(tokens, list) or not tokens or not all(isinstance(token, str) for token in tokens):
        raise ValueError("context_token_stream_invalid")
    loss = record.get("pg331_loss_report")
    if not isinstance(loss, Mapping):
        raise ValueError("chunk_loss_report_missing")
    chunk_count = loss.get("chunk_count")
    chunk_size = loss.get("chunk_size")
    if type(chunk_count) is not int or chunk_count < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_metadata_invalid")

    # Recover the tokenizer's exact chunks from the attested observation instead
    # of searching a flat stream for marker strings that could also be payload.
    base = tokenize_web_observation(observations)
    canonical_chunks = base.get("chunks")
    if not isinstance(canonical_chunks, list) or len(canonical_chunks) != chunk_count:
        raise ValueError("canonical_chunk_inventory_mismatch")
    segments: list[PageSegment] = []
    cursor = 0
    for chunk_index, chunk in enumerate(canonical_chunks):
        if not isinstance(chunk, list) or not chunk or not all(isinstance(token, str) for token in chunk):
            raise ValueError("canonical_chunk_invalid")
        framed = tuple(chunk)
        if len(framed) - 6 > chunk_size:
            raise ValueError("chunk_payload_exceeds_declared_size")
        if len(framed) > max_segment_tokens:
            raise ValueError("page_chunk_exceeds_model_capacity")
        if tuple(tokens[cursor:cursor + len(framed)]) != framed:
            raise ValueError("canonical_chunk_order_mismatch")
        segments.append(PageSegment("page_chunk", chunk_index, framed))
        cursor += len(framed)

    tail = tuple(tokens[cursor:])
    begin_positions = [i for i, token in enumerate(tail) if token == "runtime_extension=begin"]
    end_positions = [i for i, token in enumerate(tail) if token == "runtime_extension=end"]
    if len(begin_positions) != 1 or len(end_positions) != 1 or begin_positions[0] >= end_positions[0]:
        raise ValueError("runtime_core_axis_block_invalid")
    begin, end = begin_positions[0], end_positions[0]
    if begin:
        _append_tail(segments, tail[:begin], max_segment_tokens=max_segment_tokens)
    axis_tokens = tail[begin:end + 1]
    if not axis_tokens or len(axis_tokens) > max_segment_tokens:
        raise ValueError("core_axis_block_exceeds_model_capacity")
    axis_segment_index = len(segments)
    segments.append(PageSegment("core_axes", axis_segment_index, axis_tokens))
    _append_tail(segments, tail[end + 1:], max_segment_tokens=max_segment_tokens)

    if len(segments) > max_segments:
        raise ValueError("page_segment_budget_exceeded")
    flattened = tuple(token for segment in segments for token in segment.tokens)
    original = tuple(tokens)
    if flattened != original:
        raise ValueError("chunk_partition_not_lossless")
    if sum(len(segment.tokens) for segment in segments) != len(tokens):
        raise ValueError("chunk_partition_token_count_mismatch")
    if any(not segment.tokens or len(segment.tokens) > max_segment_tokens for segment in segments):
        raise ValueError("empty_or_oversized_page_segment")

    return ChunkedPageInputPlan(
        schema=PLAN_SCHEMA,
        input_sha256=str(record.get("input_sha256")),
        context_sha256=digest(tokens),
        context_tokens=original,
        segments=tuple(segments),
        axis_segment_index=axis_segment_index,
        context_token_count=len(tokens),
        max_segment_tokens=max(len(segment.tokens) for segment in segments),
        lossless=True,
    )


def pack_chunked_page_plans(
    plans: Sequence[ChunkedPageInputPlan],
    vocabulary: Mapping[str, int],
    *,
    max_length: int,
    max_segments: int = 128,
    device: Any = "cpu",
) -> dict[str, Any]:
    """Pack plans without OOV substitution, dropped fields, or truncation."""
    if not plans:
        raise ValueError("chunked_page_batch_empty")
    if type(max_length) is not int or max_length < 1:
        raise ValueError("invalid_model_capacity")
    if type(max_segments) is not int or max_segments < 1:
        raise ValueError("invalid_segment_budget")
    vocabulary_id = vocabulary_sha256(vocabulary)
    for plan in plans:
        if plan.schema != PLAN_SCHEMA or not plan.lossless:
            raise ValueError("invalid_chunked_page_plan")
        if digest(plan.context_tokens) != plan.context_sha256:
            raise ValueError("chunked_page_plan_digest_mismatch")
        if tuple(token for segment in plan.segments for token in segment.tokens) != plan.context_tokens:
            raise ValueError("chunked_page_plan_order_mismatch")
        if len(plan.segments) > max_segments:
            raise ValueError("page_segment_budget_exceeded")
        if any(len(segment.tokens) > max_length for segment in plan.segments):
            raise ValueError("page_segment_exceeds_model_capacity")

    unknown = sorted({token for plan in plans for token in plan.context_tokens if token not in vocabulary})
    if unknown:
        raise ValueError("chunked_page_vocabulary_oov")

    import torch

    batch_size = len(plans)
    segment_width = max(len(plan.segments) for plan in plans)
    token_width = max(len(segment.tokens) for plan in plans for segment in plan.segments)
    input_ids = torch.zeros((batch_size, segment_width, token_width), dtype=torch.long, device=device)
    token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    segment_mask = torch.zeros((batch_size, segment_width), dtype=torch.bool, device=device)
    segment_kind_ids = torch.zeros((batch_size, segment_width), dtype=torch.long, device=device)
    axis_segment_indices = torch.zeros((batch_size,), dtype=torch.long, device=device)
    for batch_index, plan in enumerate(plans):
        if not 0 <= plan.axis_segment_index < len(plan.segments):
            raise ValueError("core_axis_segment_index_invalid")
        if plan.segments[plan.axis_segment_index].kind != "core_axes":
            raise ValueError("core_axis_segment_kind_mismatch")
        axis_segment_indices[batch_index] = plan.axis_segment_index
        for segment_index, segment in enumerate(plan.segments):
            kind_id = SEGMENT_KIND_IDS.get(segment.kind)
            if kind_id is None:
                raise ValueError("unknown_page_segment_kind")
            encoded = torch.tensor([vocabulary[token] for token in segment.tokens], dtype=torch.long, device=device)
            input_ids[batch_index, segment_index, :len(segment.tokens)] = encoded
            token_mask[batch_index, segment_index, :len(segment.tokens)] = True
            segment_mask[batch_index, segment_index] = True
            segment_kind_ids[batch_index, segment_index] = kind_id

    return {
        "schema": PLAN_SCHEMA,
        "input_ids": input_ids,
        "token_mask": token_mask,
        "segment_mask": segment_mask,
        "segment_kind_ids": segment_kind_ids,
        "axis_segment_indices": axis_segment_indices,
        "input_sha256s": [plan.input_sha256 for plan in plans],
        "context_sha256s": [plan.context_sha256 for plan in plans],
        "context_token_counts": [plan.context_token_count for plan in plans],
        "vocabulary_sha256": vocabulary_id,
        "max_segment_tokens": max(plan.max_segment_tokens for plan in plans),
        "unknown_token_count": 0,
        "truncated": False,
        "unknown_replacement": False,
    }

# --------------------------------------------------------------------------------------------
# PG-590 1b: hypothesis splice
# --------------------------------------------------------------------------------------------
# The page record is *evidence* and stays canonical: `encode_successor` re-encodes the
# observation and compares byte-for-byte, so splicing probe tokens into
# ``record["context_tokens"]`` would make it non-canonical.  The hypothesis is an
# *assumption* and belongs beside it, so the splice happens at the plan layer instead.
#
# Two invariants make this safe:
#   * every page segment keeps its tokens and the axis segment keeps pointing at a real
#     ``core_axes`` segment, so ``axis_positions`` still finds exactly one state/value token
#     per axis;
#   * the probe block goes in as its own ``structural_tail`` segment, **last** by default,
#     because the model's ``boundary`` is the composer output at the last active segment --
#     placing the hypothesis anywhere earlier decays it to float noise.
PROBE_SPLICE_SCHEMA = "bba-pg590-probe-splice-v1"
_PROBE_BOS = "[CANDIDATE_PROBE_BOS]"
_PROBE_EOS = "[CANDIDATE_PROBE_EOS]"
# Prefixes owned by the page record's own structure.  A probe token carrying one of these
# would duplicate an axis token or a chunk frame and make the model fail closed at forward
# time, so it is rejected here rather than surfacing as an opaque inference error.
_RESERVED_PAGE_PREFIXES = ("runtime_", "[CHUNK")


@dataclass(frozen=True)
class SplicedPageInputPlan:
    """A page plan plus the hypothesis block the model is asked about."""

    schema: str
    plan: ChunkedPageInputPlan
    page_input_sha256: str
    train_input_sha256: str
    probe_tokens: tuple[str, ...]
    probe_token_sha256: str
    probe_token_count: int
    placement: str = "after_axis"


def splice_probe_tokens(
    plan: ChunkedPageInputPlan,
    probe: Mapping[str, Any],
    *,
    page_input_sha256: str | None = None,
    max_segments: int | None = None,
    placement: str = "after_axis",
) -> SplicedPageInputPlan:
    """Append a validated hypothesis block to a page plan, losslessly.

    ``placement`` is load-bearing, not cosmetic.  ``ChunkedAxisComposedModel`` defines its
    ``boundary`` as the composer output at the **last active segment**, and that boundary is
    what the composition slots are decoded from.  Measured on the real r3c2c checkpoint:

    * ``after_axis`` (default) puts the probe last, so it *is* the boundary -- the ten
      composition slots move by 3e-2..1.2e-1 and even the ``slot_aux`` heads differ;
    * ``before_axis`` leaves the axis segment last, and the probe's contribution decays to
      ~1e-7 float noise, i.e. it does not condition the decision.

    Known limitation: ``axis_early_heads`` derive ``question``/``ask_reason``/``next_action``
    from the *axis segment's* hidden state alone, so those three are insensitive to the
    hypothesis under either placement.  Conditioning them would require a model change
    (feeding the probe summary into the early heads), which this layer deliberately does not
    do silently.

    ``page_input_sha256`` defaults to the plan's own ``input_sha256``, i.e. the page
    observation identity.  The returned ``train_input_sha256`` is computed by
    ``pg590_candidate_probe.train_input_sha256`` so it is *identical* to the value the
    collector already records; the audit's "one training identity, one target" check and
    the trainer therefore key on the same number.
    """
    from .pg590_candidate_probe import candidate_probe_tokens, train_input_sha256

    if not isinstance(plan, ChunkedPageInputPlan) or not plan.lossless:
        raise ValueError("invalid_page_plan_for_splice")
    if plan.schema != PLAN_SCHEMA:
        raise ValueError("invalid_page_plan_for_splice")
    if digest(plan.context_tokens) != plan.context_sha256:
        raise ValueError("page_plan_digest_mismatch")
    if tuple(token for segment in plan.segments for token in segment.tokens) != plan.context_tokens:
        raise ValueError("page_plan_order_mismatch")
    if placement not in ("before_axis", "after_axis"):
        raise ValueError("invalid_probe_placement")

    tokens = candidate_probe_tokens(probe)
    if not tokens or tokens[0] != _PROBE_BOS or tokens[-1] != _PROBE_EOS:
        raise ValueError("probe_block_framing_invalid")
    reserved = sorted(token for token in tokens if token.startswith(_RESERVED_PAGE_PREFIXES))
    if reserved:
        raise ValueError("probe_token_collides_with_page_structure:" + ",".join(reserved))

    capacity = plan.max_segment_tokens
    probe_segments = []
    for offset in range(0, len(tokens), capacity):
        probe_segments.append(PageSegment("structural_tail", -1,
                                          tuple(tokens[offset:offset + capacity])))
    if max_segments is not None:
        if type(max_segments) is not int or max_segments < 1:
            raise ValueError("invalid_segment_budget")
        if len(plan.segments) + len(probe_segments) > max_segments:
            raise ValueError("probe_splice_exceeds_segment_budget")

    insert_at = plan.axis_segment_index if placement == "before_axis" else len(plan.segments)
    raw = list(plan.segments[:insert_at]) + probe_segments + list(plan.segments[insert_at:])
    # Re-number so segment index always equals position; the plan contract relies on it.
    segments = tuple(PageSegment(kind=segment.kind, index=position, tokens=segment.tokens)
                     for position, segment in enumerate(raw))
    axis_segment_index = (plan.axis_segment_index
                          if placement == "after_axis"
                          else plan.axis_segment_index + len(probe_segments))

    # The spliced stream is the flattened segment order, which for ``before_axis`` is
    # interleaved rather than "page then probe".  ``context_tokens`` must always equal that
    # flattened order because ``pack_chunked_page_plans`` verifies it.
    spliced_tokens = tuple(token for segment in segments for token in segment.tokens)
    if sorted(spliced_tokens) != sorted(tuple(plan.context_tokens) + tuple(tokens)):
        raise ValueError("probe_splice_changed_token_multiset")

    spliced = ChunkedPageInputPlan(
        schema=plan.schema,
        input_sha256=plan.input_sha256,
        context_sha256=digest(list(spliced_tokens)),
        context_tokens=spliced_tokens,
        segments=segments,
        axis_segment_index=axis_segment_index,
        context_token_count=len(spliced_tokens),
        max_segment_tokens=max(len(segment.tokens) for segment in segments),
        lossless=True,
    )

    if tuple(token for segment in spliced.segments for token in segment.tokens) != spliced_tokens:
        raise ValueError("probe_splice_not_lossless")
    if segments[axis_segment_index].kind != "core_axes":
        raise ValueError("probe_splice_moved_axis_segment")

    page_identity = page_input_sha256 if page_input_sha256 is not None else plan.input_sha256
    return SplicedPageInputPlan(
        schema=PROBE_SPLICE_SCHEMA,
        plan=spliced,
        page_input_sha256=str(page_identity),
        train_input_sha256=train_input_sha256(str(page_identity), probe),
        probe_tokens=tuple(tokens),
        probe_token_sha256=digest(list(tokens)),
        probe_token_count=len(tokens),
        placement=placement,
    )
