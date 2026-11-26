"""Candidate-conditioned continuous compression for parser event streams.

The parser-owned event stream is kept losslessly in an audit sidecar.  This
module exposes only anonymous numeric events and parser-derived candidate
indices to the model.  Events are encoded in bounded local blocks, written
online to a fixed opaque slot matrix, and read by each candidate query through
multi-head attention.  The output remains generic candidate/root/call scores;
there is no vulnerability, CVE, payload or rule head.

The candidate-conditioned read is intentional.  Older continuous-memory
experiments used one global read for the whole file, which makes a remote
predicate/effect relationship compete with every decoy.  Here the candidate
node supplies a query while the memory supplies context.  Exact source spans
and human labels remain evaluator-side and are never reconstructed by this
class.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.continuous_causal_note_dataset import EVENT_DIM, EVENTS_PER_NOTE, MAX_NOTES
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class ContinuousCompressedMemoryRanker(nn.Module):
    """Read a long anonymous CPG event stream through a bounded memory."""

    MODES = frozenset({"local", "note_pool", "causal_memory"})

    def __init__(
        self,
        *,
        mode: str,
        event_dim: int = EVENT_DIM,
        events_per_note: int = 16,
        max_notes: int = MAX_NOTES,
        d_model: int = 96,
        memory_slots: int = 8,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown PG-519 mode: {mode}")
        if min(int(event_dim), int(events_per_note), int(max_notes), int(d_model), int(memory_slots)) <= 0:
            raise ValueError("PG-519 dimensions must be positive")
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("PG-519 d_model must be divisible by num_heads")
        if int(memory_slots) > 32:
            raise ValueError("PG-519 memory slot capacity exceeded")
        self.mode = str(mode)
        self.event_dim = int(event_dim)
        self.events_per_note = int(events_per_note)
        self.max_notes = int(max_notes)
        self.d_model = int(d_model)
        self.memory_slots = int(memory_slots)

        self.event_projection = nn.Sequential(
            nn.Linear(self.event_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.local_encoder = nn.TransformerEncoder(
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
        self.note_projection = nn.Sequential(
            nn.Linear(self.d_model * 2 + self.event_dim * 2 + 1, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.note_position_scale = nn.Parameter(torch.tensor(0.25))

        if self.mode == "causal_memory":
            self.memory_init = nn.Parameter(torch.empty(self.memory_slots, self.d_model))
            nn.init.normal_(self.memory_init, mean=0.0, std=0.02)
            self.slot_embedding = nn.Embedding(self.memory_slots, self.d_model)
            self.write_query = nn.Linear(self.d_model, self.d_model, bias=False)
            self.slot_key = nn.Linear(self.d_model, self.d_model, bias=False)
            self.write_gate = nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, 1),
            )
            self.memory_cell = nn.GRUCell(self.d_model, self.d_model)
            self.memory_norm = nn.LayerNorm(self.d_model)
            self.memory_read = nn.MultiheadAttention(
                embed_dim=self.d_model,
                num_heads=int(num_heads),
                dropout=0.0,
                batch_first=True,
            )
            self.memory_query = nn.Linear(self.d_model, self.d_model, bias=False)

        self.candidate_projection = nn.Sequential(
            nn.Linear(self.event_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.candidate_norm = nn.LayerNorm(self.d_model)
        self.decision_projection = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.candidate_score = nn.Sequential(
            nn.Linear(self.d_model, max(16, self.d_model // 2)),
            nn.GELU(),
            nn.Linear(max(16, self.d_model // 2), 1),
        )
        self.call_score = nn.Linear(self.d_model, 1)

    def _validate(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
        candidate_indices: Tensor,
    ) -> None:
        if events.ndim != 4 or event_mask.ndim != 3 or note_mask.ndim != 2 or candidate_indices.ndim != 2:
            raise ValueError("PG-519 tensors must be events[4], event_mask[3], note_mask[2], candidates[2]")
        batch, note_count, events_per_note, width = events.shape
        if width != self.event_dim or events_per_note != self.events_per_note:
            raise ValueError("PG-519 event shape mismatch")
        if note_count <= 0 or note_count > self.max_notes:
            raise ValueError("PG-519 note capacity exceeded")
        if event_mask.shape != (batch, note_count, events_per_note):
            raise ValueError("PG-519 event mask shape mismatch")
        if note_mask.shape != (batch, note_count):
            raise ValueError("PG-519 note mask shape mismatch")
        if candidate_indices.shape[0] != batch:
            raise ValueError("PG-519 candidate batch mismatch")
        if not bool(torch.isfinite(events).all()):
            raise ValueError("PG-519 event stream is nonfinite")
        if not bool(event_mask.any(dim=2).eq(note_mask).all()):
            raise ValueError("PG-519 note mask is not derived from event mask")
        if not bool(note_mask.any(dim=1).all()):
            raise ValueError("PG-519 row has no valid note")
        flat_count = note_count * events_per_note
        valid_candidates = candidate_indices[candidate_indices.ge(0)]
        if valid_candidates.numel() <= 0:
            raise ValueError("PG-519 row has no candidate query")
        if int(valid_candidates.min()) < 0 or int(valid_candidates.max()) >= flat_count:
            raise ValueError("PG-519 candidate event index out of range")
        flat_mask = event_mask.reshape(batch, flat_count)
        for row_index in range(batch):
            row_candidates = candidate_indices[row_index]
            valid = row_candidates[row_candidates.ge(0)].long()
            if valid.numel() <= 0 or not bool(flat_mask[row_index].index_select(0, valid).all()):
                raise ValueError("PG-519 candidate query points to padded event")

    def encode_notes(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Encode local blocks without dropping valid events."""

        batch, note_count, events_per_note, _ = events.shape
        flat = events.reshape(batch * note_count, events_per_note, self.event_dim).float()
        mask = event_mask.reshape(batch * note_count, events_per_note).bool()
        safe_mask = mask.clone()
        invalid_notes = ~note_mask.reshape(batch * note_count).bool()
        safe_mask[invalid_notes, 0] = True
        hidden = self.event_projection(flat)
        local_positions = torch.arange(events_per_note, device=events.device, dtype=torch.float32)
        hidden = hidden + sinusoidal_position_encoding(
            local_positions, self.d_model, dtype=hidden.dtype
        )[None, :, :]
        encoded = self.local_encoder(hidden, src_key_padding_mask=~safe_mask)
        valid = mask.to(encoded.dtype).unsqueeze(-1)
        mean = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        maximum = encoded.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.nan_to_num(maximum, nan=0.0, posinf=0.0, neginf=0.0)
        raw = flat * valid
        raw_mean = raw.sum(1) / valid.sum(1).clamp_min(1.0)
        raw_max = flat.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        raw_max = torch.nan_to_num(raw_max, nan=0.0, posinf=0.0, neginf=0.0)
        count = valid.sum(1) / float(events_per_note)
        note = self.note_projection(torch.cat((mean, maximum, raw_mean, raw_max, count), dim=-1))
        note = note.reshape(batch, note_count, self.d_model)
        positions = torch.arange(note_count, device=events.device, dtype=torch.float32)
        note = note + self.note_position_scale * sinusoidal_position_encoding(
            positions, self.d_model, dtype=note.dtype
        )[None, :, :]
        note = note * note_mask.to(note.dtype).unsqueeze(-1)
        return note, encoded.reshape(batch, note_count, events_per_note, self.d_model)

    def _memory_matrix(self, notes: Tensor, note_mask: Tensor) -> tuple[Tensor, Tensor]:
        if self.mode != "causal_memory":
            raise RuntimeError("PG-519 memory requested for a non-memory mode")
        batch, note_count, _ = notes.shape
        slots = (
            self.memory_init.unsqueeze(0) + self.slot_embedding.weight.unsqueeze(0)
        ).expand(batch, -1, -1).contiguous()
        write_history: list[Tensor] = []
        for index in range(note_count):
            note = notes[:, index, :]
            valid = note_mask[:, index].to(notes.dtype).unsqueeze(-1)
            write_query = self.write_query(note)
            write_logits = (self.slot_key(slots) * write_query[:, None, :]).sum(-1)
            write_weights = torch.softmax(write_logits / math.sqrt(self.d_model), dim=1)
            cell_input = note[:, None, :].expand(-1, self.memory_slots, -1).reshape(-1, self.d_model)
            old = slots.reshape(-1, self.d_model)
            updated = self.memory_cell(cell_input, old).reshape(batch, self.memory_slots, self.d_model)
            gate_input = torch.cat((slots, updated), dim=-1)
            gate = torch.sigmoid(self.write_gate(gate_input).squeeze(-1))
            update = write_weights * gate
            next_slots = self.memory_norm(slots + update[:, :, None] * (updated - slots))
            slots = torch.where(valid[:, :, None].bool(), next_slots, slots)
            write_history.append(update)
        return slots, torch.stack(write_history, dim=1)

    def forward_stream(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
        candidate_indices: Tensor,
        *,
        return_diagnostics: bool = False,
        disable_memory: bool = False,
        permute_memory: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Score parser-derived candidates from a compressed event stream."""

        self._validate(events, event_mask, note_mask, candidate_indices)
        notes, event_hidden = self.encode_notes(events, event_mask, note_mask)
        batch, note_count, events_per_note, _ = event_hidden.shape
        flat_hidden = event_hidden.reshape(batch, note_count * events_per_note, self.d_model)
        flat_events = events.reshape(batch, note_count * events_per_note, self.event_dim).float()
        safe_indices = candidate_indices.clamp_min(0).long()
        candidate_mask = candidate_indices.ge(0)
        gather_index = safe_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        candidate_vectors = flat_hidden.gather(1, gather_index)
        raw_candidates = flat_events.gather(
            1, safe_indices.unsqueeze(-1).expand(-1, -1, self.event_dim)
        )
        candidate_vectors = self.candidate_norm(
            candidate_vectors + self.candidate_projection(raw_candidates)
        )

        memory_matrix: Tensor
        write_history: Tensor
        read_weights: Tensor
        if self.mode == "local":
            memory_matrix = candidate_vectors.new_empty((batch, 0, self.d_model))
            write_history = candidate_vectors.new_empty((batch, 0, 0))
            read = torch.zeros_like(candidate_vectors)
            read_weights = candidate_vectors.new_empty((batch, candidate_vectors.shape[1], 0))
        elif self.mode == "note_pool":
            valid = note_mask.to(notes.dtype).unsqueeze(-1)
            pooled_mean = (notes * valid).sum(1) / valid.sum(1).clamp_min(1.0)
            pooled_max = notes.masked_fill(~note_mask.unsqueeze(-1), -torch.inf).amax(1)
            pooled_max = torch.nan_to_num(pooled_max, nan=0.0, posinf=0.0, neginf=0.0)
            read = 0.5 * (pooled_mean + pooled_max)
            read = read[:, None, :].expand(-1, candidate_vectors.shape[1], -1)
            memory_matrix = notes
            write_history = candidate_vectors.new_empty((batch, 0, 0))
            read_weights = candidate_vectors.new_empty((batch, candidate_vectors.shape[1], 0))
        else:
            memory_matrix, write_history = self._memory_matrix(notes, note_mask)
            if permute_memory is not None:
                if permute_memory.ndim != 1 or int(permute_memory.numel()) != self.memory_slots:
                    raise ValueError("PG-519 memory permutation shape mismatch")
                memory_matrix = memory_matrix.index_select(1, permute_memory.long())
            if disable_memory:
                read = torch.zeros_like(candidate_vectors)
                read_weights = candidate_vectors.new_empty((batch, candidate_vectors.shape[1], 0))
            else:
                query = self.memory_query(candidate_vectors)
                read, read_weights = self.memory_read(
                    query=query,
                    key=memory_matrix,
                    value=memory_matrix,
                    need_weights=True,
                    average_attn_weights=True,
                )
        decision = self.decision_projection(torch.cat((candidate_vectors, read), dim=-1))
        candidate_logits = self.candidate_score(decision).squeeze(-1)
        candidate_logits = candidate_logits.masked_fill(~candidate_mask, -torch.inf)
        call_logits = self.call_score(decision).squeeze(-1).masked_fill(~candidate_mask, -torch.inf)
        root_cause_logit = candidate_logits.amax(1)
        call_site_logit = call_logits.amax(1)
        result = {
            "root_cause_logit": root_cause_logit,
            "call_site_logit": call_site_logit,
            "candidate_logits": candidate_logits,
        }
        if return_diagnostics:
            result.update({
                "note_matrix": notes,
                "memory_matrix": memory_matrix,
                "memory_write_history": write_history,
                "memory_read": read,
                "memory_read_weights": read_weights,
                "candidate_vectors": candidate_vectors,
            })
        return result


__all__ = ["ContinuousCompressedMemoryRanker"]
