"""Hierarchical, lossless page input for the quarantined Model A successor.

The existing causal MoE remains the within-segment encoder. A second causal
encoder composes ordered segment summaries so page length does not force field
loss or an oversized decoder window. The newly introduced aggregation weights
are untrained until a separately authorized, audited training run.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .audit_axis_composed_model import AxisAwareComposedModel, EARLY_SLOTS
from .audit_axis_readout import axis_positions, readout_features
from .audit_policy_supervision import AXES
from .chunked_page_input import PLAN_SCHEMA, SEGMENT_KIND_IDS, vocabulary_sha256
from scripts.run_pg375_composed_rule_ir_candidate import SLOTS


ARCHITECTURE = "ChunkedAxisComposedModel-v1"


class ChunkedAxisComposedModel(AxisAwareComposedModel):
    """Encode every page chunk and retain explicit axis and segment order."""

    def __init__(self, *, vocabulary, max_segments: int = 128, **kwargs):
        super().__init__(vocabulary=vocabulary, **kwargs)
        if type(max_segments) is not int or max_segments < 1:
            raise ValueError("invalid_segment_budget")
        config = self.config
        self.max_segments = max_segments
        self.vocabulary_sha256 = vocabulary_sha256(self.vocabulary)
        self.segment_kind_embedding = nn.Embedding(len(SEGMENT_KIND_IDS), config.d_model)
        self.segment_order_embedding = nn.Embedding(max_segments, config.d_model)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=max(config.d_model * 2, 64),
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.segment_composer = nn.TransformerEncoder(decoder_layer, num_layers=1)
        self.segment_norm = nn.LayerNorm(config.d_model)

    def get_extra_state(self) -> dict[str, Any]:
        """Persist the non-tensor contract required to interpret checkpoint rows."""
        return {
            "schema": "bba-chunked-model-checkpoint-contract-v1",
            "architecture": ARCHITECTURE,
            "vocabulary_sha256": self.vocabulary_sha256,
            "max_length": self.config.max_length,
            "max_segments": self.max_segments,
            "routing_balance_scope": "valid_tokens_only-v1",
        }

    def set_extra_state(self, state: Any) -> None:
        if not isinstance(state, dict) or state != self.get_extra_state():
            raise ValueError("chunked_model_checkpoint_contract_mismatch")

    def _validate_page_batch(self, batch: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        if not isinstance(batch, dict) or batch.get("schema") != PLAN_SCHEMA:
            raise ValueError("chunked_page_schema_mismatch")
        if batch.get("vocabulary_sha256") != self.vocabulary_sha256:
            raise ValueError("chunked_page_vocabulary_binding_mismatch")
        input_ids = batch.get("input_ids")
        token_mask = batch.get("token_mask")
        segment_mask = batch.get("segment_mask")
        segment_kind_ids = batch.get("segment_kind_ids")
        axis_segment_indices = batch.get("axis_segment_indices")
        if not all(torch.is_tensor(value) for value in (
            input_ids, token_mask, segment_mask, segment_kind_ids, axis_segment_indices
        )):
            raise ValueError("chunked_page_tensor_missing")
        if input_ids.ndim != 3:
            raise ValueError("chunked_page_ids_shape")
        batch_size, segment_count, token_count = input_ids.shape
        if (token_mask.shape != input_ids.shape or segment_mask.shape != (batch_size, segment_count)
                or segment_kind_ids.shape != (batch_size, segment_count)
                or axis_segment_indices.shape != (batch_size,)):
            raise ValueError("chunked_page_mask_shape")
        if segment_count > self.max_segments or token_count > self.config.max_length:
            raise ValueError("chunked_page_model_capacity_exceeded")
        if input_ids.dtype != torch.long:
            # Integer token IDs must use the embedding's exact index dtype.
            raise ValueError("chunked_page_ids_dtype")
        if torch.any(input_ids[token_mask] < 0) or torch.any(input_ids[token_mask] >= len(self.vocabulary)):
            raise ValueError("chunked_page_token_id_out_of_vocabulary")
        if segment_mask.dtype != torch.bool or token_mask.dtype != torch.bool:
            raise ValueError("chunked_page_mask_dtype")
        if not torch.all(segment_mask.any(dim=1)):
            raise ValueError("chunked_page_empty_page")

        lengths = segment_mask.long().sum(dim=1)
        expected_segments = torch.arange(segment_count, device=input_ids.device).unsqueeze(0) < lengths.unsqueeze(1)
        if not torch.equal(segment_mask, expected_segments):
            raise ValueError("chunked_page_segment_order_invalid")
        active_tokens = token_mask[segment_mask]
        token_lengths = active_tokens.long().sum(dim=1)
        if torch.any(token_lengths < 1):
            raise ValueError("chunked_page_empty_segment")
        expected_token_mask = torch.arange(token_count, device=input_ids.device).unsqueeze(0) < token_lengths.unsqueeze(1)
        if not torch.equal(active_tokens, expected_token_mask):
            raise ValueError("chunked_page_token_padding_not_right_aligned")
        if torch.any(token_mask[~segment_mask]):
            raise ValueError("chunked_page_inactive_segment_has_tokens")
        if torch.any(segment_kind_ids[segment_mask] < 0) or torch.any(segment_kind_ids[segment_mask] >= len(SEGMENT_KIND_IDS)):
            raise ValueError("chunked_page_segment_kind_invalid")

        axis_segment_indices = axis_segment_indices.long()
        batch_indices = torch.arange(batch_size, device=input_ids.device)
        if torch.any(axis_segment_indices < 0) or torch.any(axis_segment_indices >= lengths):
            raise ValueError("chunked_page_axis_segment_index_invalid")
        axis_kinds = segment_kind_ids[batch_indices, axis_segment_indices]
        if torch.any(axis_kinds != SEGMENT_KIND_IDS["core_axes"]):
            raise ValueError("chunked_page_axis_segment_kind_invalid")
        return input_ids.long(), token_mask, segment_mask, segment_kind_ids.long(), axis_segment_indices

    def forward(self, page_batch: dict[str, Any], *, teacher_slot_labels=None,
                decode_composition: bool = True, return_axis_features: bool = False):
        input_ids, token_mask, segment_mask, segment_kind_ids, axis_segment_indices = self._validate_page_batch(page_batch)
        batch_size, segment_count, token_count = input_ids.shape
        flat_ids = input_ids.reshape(batch_size * segment_count, token_count)
        flat_mask = token_mask.reshape(batch_size * segment_count, token_count)
        active_indices = torch.nonzero(segment_mask.reshape(-1), as_tuple=False).squeeze(1)
        active_ids = flat_ids.index_select(0, active_indices)
        active_mask = flat_mask.index_select(0, active_indices)

        active_hidden, balance = self.backbone.forward_hidden(
            active_ids, valid_mask=active_mask, mask_routing_balance=True,
        )
        active_lengths = active_mask.long().sum(dim=1)
        active_last = active_lengths - 1
        active_rows = torch.arange(active_hidden.shape[0], device=active_hidden.device)
        active_summaries = active_hidden[active_rows, active_last]

        flat_hidden = active_hidden.new_zeros((batch_size * segment_count, token_count, self.config.d_model))
        hidden = flat_hidden.index_copy(0, active_indices, active_hidden).view(
            batch_size, segment_count, token_count, self.config.d_model
        )
        flat_summaries = active_summaries.new_zeros((batch_size * segment_count, self.config.d_model))
        summaries = flat_summaries.index_copy(0, active_indices, active_summaries).view(
            batch_size, segment_count, self.config.d_model
        )

        order_ids = torch.arange(segment_count, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        segment_inputs = summaries + self.segment_order_embedding(order_ids) + self.segment_kind_embedding(segment_kind_ids)
        causal_mask = torch.triu(torch.ones((segment_count, segment_count), dtype=torch.bool, device=input_ids.device), diagonal=1)
        composed_segments = self.segment_norm(self.segment_composer(
            segment_inputs,
            mask=causal_mask,
            src_key_padding_mask=~segment_mask,
        ))
        last_segment = segment_mask.long().sum(dim=1) - 1
        batch_indices = torch.arange(batch_size, device=input_ids.device)
        boundary = composed_segments[batch_indices, last_segment]

        axis_ids = input_ids[batch_indices, axis_segment_indices]
        axis_mask = token_mask[batch_indices, axis_segment_indices]
        axis_hidden = hidden[batch_indices, axis_segment_indices]
        positions = axis_positions(axis_ids, axis_mask, self.vocabulary, AXES)
        features = readout_features(axis_hidden, axis_mask, positions, mode="axis")
        early = self.axis_early_heads(features)
        if teacher_slot_labels is not None:
            composition, slot_hidden = self._composition_teacher(boundary, teacher_slot_labels)
            composition.update(early)
        elif decode_composition:
            composition, slot_hidden = self._axis_greedy(boundary, early)
        else:
            composition = {}
            slot_hidden = boundary.unsqueeze(1).expand(-1, len(SLOTS), -1)
        head_input = torch.cat((boundary, slot_hidden.mean(dim=1)), dim=-1)
        output = {
            "composition": composition,
            "slot_aux": {slot: self.slot_aux_heads[slot](boundary) for slot in SLOTS},
            "ask": self.ask_head(head_input),
            "repair": self.repair_head(head_input),
            "negative": self.negative_head(head_input),
            "balance": balance,
            "architecture": ARCHITECTURE,
            "page_segment_count": segment_mask.long().sum(dim=1),
            "page_context_token_count": token_mask.long().sum(dim=(1, 2)),
        }
        if return_axis_features:
            output["axis_features"] = features
        return output

