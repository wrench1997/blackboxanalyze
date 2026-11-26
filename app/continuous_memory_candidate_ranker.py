"""Candidate-bound continuous memory for long parser/CPG streams.

The event stream remains lossless in an evaluator sidecar.  This module only
sees anonymous parser-derived event vectors, candidate indices and causal path
indices.  It writes local note embeddings into a bounded opaque matrix and
lets each candidate read the memory state that existed at that candidate's
note.  That last detail is the main distinction from the older global-memory
readers: a candidate cannot silently use a final whole-file summary as if it
were evidence available before the candidate.

The outputs are generic suspicion, call-site and candidate-location scores.
There is no CVE, payload, exploit or rule-specific output head.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.continuous_causal_note_dataset import EVENT_DIM
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class ContinuousMemoryCandidateRanker(nn.Module):
    """Read a long event stream through static or causal opaque memory."""

    MODES = frozenset({"local", "static_memory", "causal_prefix_memory"})

    def __init__(
        self,
        *,
        mode: str,
        event_dim: int = EVENT_DIM,
        events_per_note: int = 8,
        max_notes: int = 192,
        max_path_events: int = 13,
        d_model: int = 128,
        memory_slots: int = 8,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown continuous-memory mode: {mode}")
        if min(int(event_dim), int(events_per_note), int(max_notes), int(max_path_events), int(d_model), int(memory_slots)) <= 0:
            raise ValueError("continuous-memory dimensions must be positive")
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if int(memory_slots) > 32:
            raise ValueError("continuous-memory slot capacity exceeded")

        self.mode = str(mode)
        self.event_dim = int(event_dim)
        self.events_per_note = int(events_per_note)
        self.max_notes = int(max_notes)
        self.max_path_events = int(max_path_events)
        self.d_model = int(d_model)
        self.memory_slots = int(memory_slots)
        self.num_heads = int(num_heads)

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
            nn.Linear(self.d_model * 2 + 1, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.note_position_scale = nn.Parameter(torch.tensor(0.25))

        self.path_encoder = nn.TransformerEncoder(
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
        self.path_position_scale = nn.Parameter(torch.tensor(0.50))
        self.path_projection = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )

        if self.mode != "local":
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
            self.memory_query = nn.Linear(self.d_model, self.d_model, bias=False)
            self.memory_read = nn.MultiheadAttention(
                embed_dim=self.d_model,
                num_heads=int(num_heads),
                dropout=0.0,
                batch_first=True,
            )

        self.candidate_projection = nn.Sequential(
            nn.Linear(self.event_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.candidate_norm = nn.LayerNorm(self.d_model)
        # path + candidate event + candidate note + memory read.  The note
        # anchor prevents a distant final summary from replacing the local
        # structural context at the candidate's actual stream position.
        self.decision_projection = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.candidate_score = nn.Sequential(
            nn.Linear(self.d_model, max(32, self.d_model // 2)),
            nn.GELU(),
            nn.Linear(max(32, self.d_model // 2), 1),
        )
        self.call_score = nn.Linear(self.d_model, 1)

    def _validate(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
        candidate_indices: Tensor,
        paths: Tensor,
        path_mask: Tensor,
        memory_step_permutation: Tensor | None,
        memory_write_mask: Tensor | None,
    ) -> None:
        if events.ndim != 4 or event_mask.ndim != 3 or note_mask.ndim != 2:
            raise ValueError("continuous-memory events must be rank 4/3/2")
        if candidate_indices.ndim != 2 or paths.ndim != 3 or path_mask.ndim != 3:
            raise ValueError("continuous-memory candidates/paths have invalid rank")
        batch, note_count, events_per_note, width = events.shape
        if width != self.event_dim or events_per_note != self.events_per_note:
            raise ValueError("continuous-memory event shape mismatch")
        if note_count <= 0 or note_count > self.max_notes:
            raise ValueError("continuous-memory note capacity exceeded")
        if event_mask.shape != (batch, note_count, events_per_note):
            raise ValueError("continuous-memory event mask shape mismatch")
        if note_mask.shape != (batch, note_count):
            raise ValueError("continuous-memory note mask shape mismatch")
        if candidate_indices.shape[0] != batch or paths.shape[:2] != candidate_indices.shape:
            raise ValueError("continuous-memory candidate/path shape mismatch")
        if path_mask.shape != paths.shape or paths.shape[2] > self.max_path_events:
            raise ValueError("continuous-memory path shape mismatch")
        if not bool(torch.isfinite(events).all()):
            raise ValueError("continuous-memory event stream is nonfinite")
        if not bool(event_mask.any(dim=2).eq(note_mask).all()):
            raise ValueError("continuous-memory note mask is not derived from event mask")
        if not bool(note_mask.any(dim=1).all()):
            raise ValueError("continuous-memory row has no valid note")
        flat_count = note_count * events_per_note
        flat_mask = event_mask.reshape(batch, flat_count)
        valid_candidates = candidate_indices[candidate_indices.ge(0)]
        if valid_candidates.numel() <= 0:
            raise ValueError("continuous-memory row has no candidate")
        if int(valid_candidates.min()) < 0 or int(valid_candidates.max()) >= flat_count:
            raise ValueError("continuous-memory candidate index out of range")
        for row_index in range(batch):
            row_candidates = candidate_indices[row_index]
            valid = row_candidates[row_candidates.ge(0)].long()
            if valid.numel() <= 0 or not bool(flat_mask[row_index].index_select(0, valid).all()):
                raise ValueError("continuous-memory candidate points to padding")
            row_paths = paths[row_index]
            row_path_mask = path_mask[row_index].bool()
            if not bool(row_path_mask.eq(row_paths.ge(0)).all()):
                raise ValueError("continuous-memory path mask/index mismatch")
            for candidate_slot in range(int(row_candidates.numel())):
                if int(row_candidates[candidate_slot]) < 0:
                    if bool(row_path_mask[candidate_slot].any()):
                        raise ValueError("padded candidate has a path")
                    continue
                valid_path = row_paths[candidate_slot][row_path_mask[candidate_slot]]
                if valid_path.numel() <= 0:
                    raise ValueError("candidate has no causal path")
                if int(valid_path[-1]) != int(row_candidates[candidate_slot]):
                    raise ValueError("causal path does not end at candidate")
                if int(valid_path.min()) < 0 or int(valid_path.max()) >= flat_count:
                    raise ValueError("causal path index out of range")
                if int(torch.unique(valid_path).numel()) != int(valid_path.numel()):
                    raise ValueError("causal path contains a duplicate event")
                if not bool(flat_mask[row_index].index_select(0, valid_path).all()):
                    raise ValueError("causal path points to padding")
        if memory_step_permutation is not None:
            if memory_step_permutation.ndim != 1 or int(memory_step_permutation.numel()) != note_count:
                raise ValueError("memory step permutation must cover the batch note axis")
            expected = torch.arange(note_count, device=events.device, dtype=torch.long)
            if int(torch.unique(memory_step_permutation).numel()) != note_count or not bool(torch.sort(memory_step_permutation).values.eq(expected).all()):
                raise ValueError("memory step permutation is not a bijection")
        if memory_write_mask is not None:
            if memory_write_mask.shape != note_mask.shape or memory_write_mask.dtype != torch.bool:
                raise ValueError("memory write mask shape/dtype mismatch")
            if not bool((memory_write_mask & ~note_mask).sum().eq(0)):
                raise ValueError("memory write mask writes into padded notes")

    def encode_notes(self, events: Tensor, event_mask: Tensor, note_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Encode each note while preserving event order inside the note."""

        batch, note_count, events_per_note, _ = events.shape
        flat = events.reshape(batch * note_count, events_per_note, self.event_dim).float()
        mask = event_mask.reshape(batch * note_count, events_per_note).bool()
        safe_mask = mask.clone()
        invalid_notes = ~note_mask.reshape(batch * note_count).bool()
        safe_mask[invalid_notes, 0] = True
        hidden = self.event_projection(flat)
        positions = torch.arange(events_per_note, device=events.device, dtype=torch.float32)
        hidden = hidden + sinusoidal_position_encoding(
            positions, self.d_model, dtype=hidden.dtype
        )[None, :, :]
        encoded = self.local_encoder(hidden, src_key_padding_mask=~safe_mask)
        valid = mask.to(encoded.dtype).unsqueeze(-1)
        mean = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        maximum = encoded.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.nan_to_num(maximum, nan=0.0, posinf=0.0, neginf=0.0)
        note = self.note_projection(torch.cat((mean, maximum, valid.sum(1) / float(events_per_note)), dim=-1))
        note = note.reshape(batch, note_count, self.d_model)
        note_positions = torch.arange(note_count, device=events.device, dtype=torch.float32)
        note = note + self.note_position_scale * sinusoidal_position_encoding(
            note_positions, self.d_model, dtype=note.dtype
        )[None, :, :]
        note = note * note_mask.to(note.dtype).unsqueeze(-1)
        return note, encoded.reshape(batch, note_count, events_per_note, self.d_model)

    def _path_features(
        self,
        event_hidden: Tensor,
        paths: Tensor,
        path_mask: Tensor,
    ) -> Tensor:
        batch, note_count, events_per_note, _ = event_hidden.shape
        _, candidate_count, path_width = paths.shape
        flat_hidden = event_hidden.reshape(batch, note_count * events_per_note, self.d_model)
        safe = paths.clamp_min(0).long()
        gather = safe.unsqueeze(-1).expand(-1, -1, -1, self.d_model)
        selected = flat_hidden.unsqueeze(1).expand(-1, candidate_count, -1, -1).gather(2, gather)
        selected = selected.reshape(batch * candidate_count, path_width, self.d_model)
        mask = path_mask.reshape(batch * candidate_count, path_width).bool()
        safe_mask = mask.clone()
        safe_mask[~mask.any(dim=1), 0] = True
        positions = torch.arange(path_width, device=paths.device, dtype=torch.float32)
        selected = selected + self.path_position_scale * sinusoidal_position_encoding(
            positions, self.d_model, dtype=selected.dtype
        )[None, :, :]
        encoded = self.path_encoder(selected, src_key_padding_mask=~safe_mask)
        valid = mask.to(encoded.dtype).unsqueeze(-1)
        mean = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        maximum = encoded.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.nan_to_num(maximum, nan=0.0, posinf=0.0, neginf=0.0)
        final_index = mask.long().sum(1).clamp_min(1) - 1
        final = encoded[torch.arange(encoded.shape[0], device=paths.device), final_index]
        result = self.path_projection(torch.cat((mean, maximum, final), dim=-1))
        return result.reshape(batch, candidate_count, self.d_model)

    def _static_memory(self, notes: Tensor, note_mask: Tensor) -> Tensor:
        """Pool ordered notes into fixed slots without a recurrent state."""

        batch, note_count, _ = notes.shape
        count = note_mask.sum(1).long().clamp_min(1)
        positions = torch.arange(note_count, device=notes.device).unsqueeze(0)
        first = notes[:, :1, :].expand(-1, self.memory_slots, -1)
        slots: list[Tensor] = []
        for slot_index in range(self.memory_slots):
            start = (count * slot_index) // self.memory_slots
            end = (count * (slot_index + 1)) // self.memory_slots
            selected = note_mask & positions.ge(start.unsqueeze(1)) & positions.lt(end.unsqueeze(1))
            weights = selected.to(notes.dtype).unsqueeze(-1)
            value = (notes * weights).sum(1) / weights.sum(1).clamp_min(1.0)
            has_value = selected.any(1).unsqueeze(-1)
            slots.append(torch.where(has_value, value, first[:, slot_index, :]))
        return torch.stack(slots, dim=1)

    def _causal_memory(
        self,
        notes: Tensor,
        note_mask: Tensor,
        memory_write_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Write notes left-to-right and return every intermediate matrix."""

        batch, note_count, _ = notes.shape
        slots = (
            self.memory_init.unsqueeze(0) + self.slot_embedding.weight.unsqueeze(0)
        ).expand(batch, -1, -1).contiguous()
        trace: list[Tensor] = []
        writes: list[Tensor] = []
        for note_index in range(note_count):
            note = notes[:, note_index, :]
            valid_mask = note_mask[:, note_index]
            if memory_write_mask is not None:
                valid_mask = valid_mask & memory_write_mask[:, note_index]
            valid = valid_mask.to(notes.dtype).unsqueeze(-1)
            query = self.write_query(note)
            logits = (self.slot_key(slots) * query[:, None, :]).sum(-1)
            weights = torch.softmax(logits / math.sqrt(self.d_model), dim=1)
            cell_input = note[:, None, :].expand(-1, self.memory_slots, -1).reshape(-1, self.d_model)
            old = slots.reshape(-1, self.d_model)
            updated = self.memory_cell(cell_input, old).reshape(batch, self.memory_slots, self.d_model)
            gate = torch.sigmoid(self.write_gate(torch.cat((slots, updated), dim=-1)).squeeze(-1))
            update = weights * gate
            next_slots = self.memory_norm(slots + update[:, :, None] * (updated - slots))
            slots = torch.where(valid[:, :, None].bool(), next_slots, slots)
            trace.append(slots)
            writes.append(update)
        trace_tensor = torch.stack(trace, dim=1)
        writes_tensor = torch.stack(writes, dim=1)
        final_index = note_mask.sum(1).long().clamp_min(1) - 1
        final = trace_tensor.gather(
            1, final_index[:, None, None, None].expand(-1, 1, self.memory_slots, self.d_model)
        ).squeeze(1)
        return final, trace_tensor, writes_tensor

    def _read_memory(self, query: Tensor, bank: Tensor) -> tuple[Tensor, Tensor]:
        """Read [B,C,K,D] memory with one query per candidate."""

        batch, candidate_count, _, _ = bank.shape
        query_flat = query.reshape(batch * candidate_count, 1, self.d_model)
        bank_flat = bank.reshape(batch * candidate_count, self.memory_slots, self.d_model)
        read, weights = self.memory_read(
            query_flat,
            bank_flat,
            bank_flat,
            need_weights=True,
            average_attn_weights=True,
        )
        return read.reshape(batch, candidate_count, self.d_model), weights.reshape(
            batch, candidate_count, self.memory_slots
        )

    def forward_stream(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
        candidate_indices: Tensor,
        paths: Tensor,
        path_mask: Tensor,
        *,
        return_diagnostics: bool = False,
        disable_memory: bool = False,
        memory_step_permutation: Tensor | None = None,
        memory_write_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Score candidates using memory available at their stream position."""

        self._validate(
            events, event_mask, note_mask, candidate_indices, paths, path_mask,
            memory_step_permutation, memory_write_mask,
        )
        notes, event_hidden = self.encode_notes(events, event_mask, note_mask)
        batch, note_count, events_per_note, _ = event_hidden.shape
        path_repr = self._path_features(event_hidden, paths, path_mask)
        flat_hidden = event_hidden.reshape(batch, note_count * events_per_note, self.d_model)
        flat_events = events.reshape(batch, note_count * events_per_note, self.event_dim).float()
        safe_indices = candidate_indices.clamp_min(0).long()
        candidate_mask = candidate_indices.ge(0)
        candidate_vectors = flat_hidden.gather(
            1, safe_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        )
        raw_candidates = flat_events.gather(
            1, safe_indices.unsqueeze(-1).expand(-1, -1, self.event_dim)
        )
        candidate_vectors = self.candidate_norm(
            candidate_vectors + self.candidate_projection(raw_candidates)
        )
        anchor_indices = (safe_indices // self.events_per_note).clamp(0, note_count - 1)
        anchor = notes.gather(
            1, anchor_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        )

        memory_matrix: Tensor
        memory_trace: Tensor
        write_history: Tensor
        read_weights: Tensor
        if self.mode == "local":
            memory_matrix = candidate_vectors.new_empty((batch, 0, self.d_model))
            memory_trace = candidate_vectors.new_empty((batch, 0, 0, self.d_model))
            write_history = candidate_vectors.new_empty((batch, 0, 0))
            read = torch.zeros_like(path_repr)
            read_weights = candidate_vectors.new_empty((batch, candidate_vectors.shape[1], 0))
        elif self.mode == "static_memory":
            memory_matrix = self._static_memory(notes, note_mask)
            memory_trace = candidate_vectors.new_empty((batch, 0, 0, self.d_model))
            write_history = candidate_vectors.new_empty((batch, 0, 0))
            bank = memory_matrix[:, None, :, :].expand(
                -1, candidate_vectors.shape[1], -1, -1
            )
            if disable_memory:
                read = torch.zeros_like(path_repr)
                read_weights = candidate_vectors.new_empty((batch, candidate_vectors.shape[1], 0))
            else:
                read, read_weights = self._read_memory(path_repr + anchor, bank)
        else:
            memory_matrix, memory_trace, write_history = self._causal_memory(
                notes, note_mask, memory_write_mask=memory_write_mask
            )
            trace_for_read = memory_trace
            if memory_step_permutation is not None:
                trace_for_read = trace_for_read.index_select(1, memory_step_permutation.long())
            bank = trace_for_read.gather(
                1,
                anchor_indices[:, :, None, None].expand(
                    -1, -1, self.memory_slots, self.d_model
                ),
            )
            if disable_memory:
                read = torch.zeros_like(path_repr)
                read_weights = candidate_vectors.new_empty((batch, candidate_vectors.shape[1], 0))
            else:
                read, read_weights = self._read_memory(path_repr + anchor, bank)

        decision = self.decision_projection(torch.cat((path_repr, candidate_vectors, anchor, read), dim=-1))
        candidate_logits = self.candidate_score(decision).squeeze(-1).masked_fill(~candidate_mask, -torch.inf)
        call_logits = self.call_score(decision).squeeze(-1).masked_fill(~candidate_mask, -torch.inf)
        output: dict[str, Tensor] = {
            "root_cause_logit": candidate_logits.amax(1),
            "call_site_logit": call_logits.amax(1),
            "candidate_logits": candidate_logits,
        }
        if return_diagnostics:
            output.update({
                "note_matrix": notes,
                "memory_matrix": memory_matrix,
                "memory_trace": memory_trace,
                "memory_write_history": write_history,
                "memory_read": read,
                "memory_read_weights": read_weights,
                "path_representation": path_repr,
                "candidate_vectors": candidate_vectors,
                "candidate_anchor_note_indices": anchor_indices,
            })
        return output


__all__ = ["ContinuousMemoryCandidateRanker"]
