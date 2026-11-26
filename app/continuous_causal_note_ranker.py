"""Continuous causal-note memory for long code-logic streams.

The ranker deliberately separates three things that were conflated by the
earlier page experiments:

* local parser/CPG events are encoded into one note;
* notes are streamed into a bounded opaque slot matrix;
* a small Transformer reads that matrix before the existing generic root/call
  score slots are produced.

The memory matrix is not a human explanation and is never treated as one.
Human-readable source spans stay in the evaluator-side sidecar.  This module
does not execute source, create a wire, generate a payload or make a CVE
claim.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from app.continuous_causal_note_dataset import EVENT_DIM, EVENTS_PER_NOTE, MAX_NOTES
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class ContinuousCausalNoteRanker(nn.Module):
    """Read a lossless event stream through local notes and causal memory."""

    MODES = frozenset({"tail", "note_matrix", "stream_memory", "stream_memory_contrastive"})

    def __init__(
        self,
        *,
        mode: str,
        event_dim: int = EVENT_DIM,
        events_per_note: int = EVENTS_PER_NOTE,
        max_notes: int = MAX_NOTES,
        d_model: int = 96,
        slot_count: int = 12,
        num_heads: int = 4,
        tail_notes: int = 8,
        use_structure_summary: bool = True,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown continuous-note mode: {mode}")
        if int(d_model) <= 0 or int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        if int(event_dim) <= 0 or int(events_per_note) <= 0 or int(max_notes) <= 0:
            raise ValueError("invalid continuous-note shape")
        if mode != "tail" and (int(slot_count) <= 0 or int(slot_count) > 64):
            raise ValueError("slot_count must be in 1..64")
        self.mode = mode
        self.event_dim = int(event_dim)
        self.events_per_note = int(events_per_note)
        self.max_notes = int(max_notes)
        self.d_model = int(d_model)
        self.slot_count = int(slot_count)
        self.tail_notes = int(tail_notes)
        self.use_structure_summary = bool(use_structure_summary)

        self.event_projection = nn.Sequential(
            nn.Linear(self.event_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.event_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=int(num_heads),
                dim_feedforward=self.d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.note_norm = nn.LayerNorm(self.d_model)
        self.note_position_scale = nn.Parameter(torch.tensor(1.0))
        # A note keeps both learned local order and a small parser-derived
        # moment sketch.  The sketch is not a vulnerability feature; it is a
        # way to keep rare edge/operator facts from disappearing into a mean
        # over eight events.
        self.local_structure_projection = nn.Sequential(
            nn.Linear(self.event_dim * 3 + 1, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.global_structure_projection = nn.Sequential(
            nn.Linear(self.event_dim * 3 + 1, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.note_pool_projection = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )

        self.note_matrix_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=int(num_heads),
                dim_feedforward=self.d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )

        if mode != "tail":
            self.memory_init = nn.Parameter(torch.empty(self.slot_count, self.d_model))
            nn.init.normal_(self.memory_init, mean=0.0, std=0.02)
            self.slot_embedding = nn.Embedding(self.slot_count, self.d_model)
            self.write_query = nn.Linear(self.d_model, self.d_model, bias=False)
            self.slot_key = nn.Linear(self.d_model, self.d_model, bias=False)
            self.memory_cell = nn.GRUCell(self.d_model, self.d_model)
            self.memory_norm = nn.LayerNorm(self.d_model)
            self.memory_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=int(num_heads),
                    dim_feedforward=self.d_model * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=False,
                ),
                num_layers=1,
                enable_nested_tensor=False,
            )
            self.read_query = nn.Linear(self.d_model, self.d_model, bias=False)
            self.read_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pointer_projection = nn.Linear(self.d_model, self.d_model, bias=False)
        self.decision_projection = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.shared_projection = nn.Sequential(
            nn.Linear(self.d_model, max(16, self.d_model // 2)),
            nn.GELU(),
        )
        # These are generic candidate/root and call score slots.  They do not
        # encode a vulnerability rule or a payload decision.
        self.root_head = nn.Linear(max(16, self.d_model // 2), 1)
        self.call_head = nn.Linear(max(16, self.d_model // 2), 1)

    def _validate(self, events: Tensor, event_mask: Tensor, note_mask: Tensor) -> None:
        if events.ndim != 4 or event_mask.ndim != 3 or note_mask.ndim != 2:
            raise ValueError("continuous-note tensors must be rank 4/3/2")
        batch, notes, events_per_note, width = events.shape
        if width != self.event_dim or events_per_note != self.events_per_note:
            raise ValueError("continuous-note event width mismatch")
        if notes <= 0 or notes > self.max_notes:
            raise ValueError("continuous-note count exceeds capacity")
        if event_mask.shape != (batch, notes, events_per_note) or note_mask.shape != (batch, notes):
            raise ValueError("continuous-note mask shape mismatch")
        if not bool(torch.isfinite(events).all()):
            raise ValueError("continuous-note event stream is nonfinite")
        if not bool(event_mask.any(dim=2).eq(note_mask).all()):
            raise ValueError("note mask is not derived from event mask")
        if not bool(note_mask.any(dim=1).all()):
            raise ValueError("continuous-note stream has no valid note")

    def encode_notes(self, events: Tensor, event_mask: Tensor, note_mask: Tensor) -> Tensor:
        """Encode each fixed-size note without dropping any valid event."""

        self._validate(events, event_mask, note_mask)
        batch, notes, events_per_note, _ = events.shape
        flat = events.reshape(batch * notes, events_per_note, self.event_dim).float()
        flat_mask = event_mask.reshape(batch * notes, events_per_note).bool()
        # PyTorch's Transformer returns NaN when every token in a row is
        # masked.  Padded notes are still excluded from the result; expose one
        # harmless zero token only to the numerical kernel and zero the note
        # back out after pooling.
        safe_mask = flat_mask.clone()
        invalid_notes = ~note_mask.reshape(batch * notes).bool()
        safe_mask[invalid_notes, 0] = True
        hidden = self.event_projection(flat)
        local_positions = torch.arange(events_per_note, device=events.device, dtype=torch.float32)
        hidden = hidden + sinusoidal_position_encoding(
            local_positions, self.d_model, dtype=hidden.dtype
        )[None, :, :]
        encoded = self.event_encoder(hidden, src_key_padding_mask=~safe_mask)
        valid = safe_mask.to(encoded.dtype).unsqueeze(-1)
        note_mean = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        encoded_max = encoded.masked_fill(~safe_mask.unsqueeze(-1), -torch.inf).amax(1)
        encoded_max = torch.nan_to_num(encoded_max, nan=0.0, posinf=0.0, neginf=0.0)
        note = self.note_pool_projection(torch.cat((note_mean, encoded_max), dim=-1))

        raw_valid = flat_mask.to(flat.dtype).unsqueeze(-1)
        raw_mean = (flat * raw_valid).sum(1) / raw_valid.sum(1).clamp_min(1.0)
        raw_max = flat.masked_fill(~flat_mask.unsqueeze(-1), -torch.inf).amax(1)
        raw_max = torch.nan_to_num(raw_max, nan=0.0, posinf=0.0, neginf=0.0)
        raw_sum = (flat * raw_valid).sum(1) / float(events_per_note)
        raw_count = flat_mask.sum(1, keepdim=True).to(flat.dtype) / float(events_per_note)
        local_structure = self.local_structure_projection(
            torch.cat((raw_mean, raw_max, raw_sum, raw_count), dim=-1)
        )
        note = self.note_norm(note + 0.5 * local_structure).reshape(batch, notes, self.d_model)
        positions = torch.arange(notes, device=events.device, dtype=torch.float32)
        note = note + self.note_position_scale * sinusoidal_position_encoding(
            positions, self.d_model, dtype=note.dtype
        )[None, :, :]
        return note * note_mask.to(note.dtype).unsqueeze(-1)

    def _pool_notes(self, notes: Tensor, note_mask: Tensor) -> Tensor:
        valid = note_mask.to(notes.dtype).unsqueeze(-1)
        mean = (notes * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        maximum = notes.masked_fill(~note_mask.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.nan_to_num(maximum, nan=0.0, posinf=0.0, neginf=0.0)
        return self.note_pool_projection(torch.cat((mean, maximum), dim=-1))

    def _raw_summary(self, events: Tensor, event_mask: Tensor) -> Tensor:
        flat = events.reshape(events.shape[0], -1, self.event_dim).float()
        valid = event_mask.reshape(event_mask.shape[0], -1).bool()
        weights = valid.to(flat.dtype).unsqueeze(-1)
        mean = (flat * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        maximum = flat.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.nan_to_num(maximum, nan=0.0, posinf=0.0, neginf=0.0)
        summed = (flat * weights).sum(1) / float(self.max_notes)
        count = valid.sum(1, keepdim=True).to(flat.dtype) / float(self.events_per_note * self.max_notes)
        return torch.cat((mean, maximum, summed, count), dim=-1)

    def _tail(self, notes: Tensor, note_mask: Tensor) -> tuple[Tensor, Tensor]:
        count = notes.shape[1]
        start = max(0, count - self.tail_notes)
        selected = notes[:, start:]
        selected_mask = note_mask[:, start:]
        return self._pool_notes(selected, selected_mask), selected

    def _note_matrix(self, notes: Tensor, note_mask: Tensor) -> tuple[Tensor, Tensor]:
        encoded = self.note_matrix_encoder(notes, src_key_padding_mask=~note_mask.bool())
        encoded = encoded * note_mask.to(encoded.dtype).unsqueeze(-1)
        return self._pool_notes(encoded, note_mask), encoded

    def _stream_memory(self, notes: Tensor, note_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, note_count, _ = notes.shape
        slots = (
            self.memory_init.unsqueeze(0) + self.slot_embedding.weight.unsqueeze(0)
        ).expand(batch, -1, -1).contiguous()
        for index in range(note_count):
            note = notes[:, index, :]
            valid = note_mask[:, index].to(notes.dtype).unsqueeze(-1)
            write = self.write_query(note)
            logits = (self.slot_key(slots) * write[:, None, :]).sum(-1)
            weights = torch.softmax(logits / math.sqrt(self.d_model), dim=1)
            cell_input = note[:, None, :].expand(-1, self.slot_count, -1).reshape(-1, self.d_model)
            old = slots.reshape(-1, self.d_model)
            updated = self.memory_cell(cell_input, old).reshape(batch, self.slot_count, self.d_model)
            next_slots = self.memory_norm(slots + weights[:, :, None] * (updated - slots))
            slots = torch.where(valid[:, :, None].bool(), next_slots, slots)
        positions = torch.arange(self.slot_count, device=notes.device, dtype=torch.float32)
        slots = slots + sinusoidal_position_encoding(positions, self.d_model, dtype=slots.dtype)[None, :, :]
        slots = self.memory_encoder(slots)
        query = self._pool_notes(notes, note_mask)
        read_logits = (self.read_key(slots) * self.read_query(query)[:, None, :]).sum(-1)
        read_weights = torch.softmax(read_logits / math.sqrt(self.d_model), dim=1)
        memory_read = (slots * read_weights[:, :, None]).sum(1)
        return memory_read, slots, read_weights

    def _heads(self, hidden: Tensor) -> dict[str, Tensor]:
        projected = self.shared_projection(hidden)
        return {
            "root_cause_logit": self.root_head(projected).squeeze(-1),
            "call_site_logit": self.call_head(projected).squeeze(-1),
        }

    def forward_events(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> dict[str, Tensor]:
        notes = self.encode_notes(events, event_mask, note_mask)
        memory_read: Tensor
        memory_matrix: Tensor
        memory_weights: Tensor
        if self.mode == "tail":
            pooled, pointer_notes = self._tail(notes, note_mask)
            memory_read = pooled
            memory_matrix = pointer_notes
            memory_weights = note_mask.to(notes.dtype)
            pointer_source = notes
        elif self.mode == "note_matrix":
            pooled, encoded = self._note_matrix(notes, note_mask)
            memory_read = pooled
            memory_matrix = encoded
            memory_weights = note_mask.to(notes.dtype)
            pointer_source = encoded
        else:
            memory_read, memory_matrix, memory_weights = self._stream_memory(notes, note_mask)
            pointer_source = notes
        global_note = self._pool_notes(pointer_source, note_mask)
        if self.use_structure_summary:
            global_note = global_note + self.global_structure_projection(
                self._raw_summary(events, event_mask)
            )
        decision = self.decision_projection(torch.cat((global_note, memory_read), dim=-1))
        output = self._heads(decision)
        pointer_query = self.pointer_projection(decision)
        pointer_logits = (pointer_source * pointer_query[:, None, :]).sum(-1) / math.sqrt(self.d_model)
        pointer_logits = pointer_logits.masked_fill(~note_mask.bool(), -torch.inf)
        output["root_note_logits"] = pointer_logits
        if return_diagnostics:
            output["note_matrix"] = pointer_source
            output["memory_matrix"] = memory_matrix
            output["memory_read"] = memory_read
            output["memory_read_weights"] = memory_weights
            output["raw_structure_summary"] = self._raw_summary(events, event_mask)
        return output


__all__ = ["ContinuousCausalNoteRanker"]
