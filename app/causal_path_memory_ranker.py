"""Candidate-conditioned causal-path encoder for PG-520.

The encoder keeps the complete parser event stream outside the model in a
lossless sidecar.  It performs bounded local Transformer encoding for each
event block, then reads an ordered parser-derived path for every candidate.
An optional causal note memory supplies long-range context.  The only output
heads are generic suspicion and candidate-location scores; this module has no
rule, CVE, payload, or exploit head.

This is a synthetic mechanism benchmark and is not evidence of a production
vulnerability detector.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.continuous_causal_note_dataset import EVENT_DIM
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class CausalPathMemoryRanker(nn.Module):
    """Encode long anonymous CPG streams through ordered candidate paths."""

    MODES = frozenset({"path_local", "path_memory"})

    def __init__(
        self,
        *,
        mode: str,
        event_dim: int = EVENT_DIM,
        events_per_note: int = 16,
        max_notes: int = 192,
        max_path_events: int = 13,
        d_model: int = 128,
        memory_slots: int = 8,
        num_heads: int = 4,
        local_layers: int = 1,
        path_layers: int = 1,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown PG-520 mode: {mode}")
        dimensions = (event_dim, events_per_note, max_notes, max_path_events, d_model, memory_slots)
        if min(int(value) for value in dimensions) <= 0:
            raise ValueError("PG-520 dimensions must be positive")
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("PG-520 d_model must be divisible by num_heads")
        if int(memory_slots) > 32:
            raise ValueError("PG-520 memory slot capacity exceeded")
        if int(local_layers) <= 0 or int(path_layers) <= 0:
            raise ValueError("PG-520 Transformer layer count must be positive")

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
                nhead=self.num_heads,
                dim_feedforward=self.d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            ),
            num_layers=int(local_layers),
            enable_nested_tensor=False,
        )
        self.note_projection = nn.Sequential(
            nn.Linear(self.d_model * 2 + 1, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.note_position_scale = nn.Parameter(torch.tensor(0.25))

        self.path_position_scale = nn.Parameter(torch.tensor(0.50))
        self.path_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=self.num_heads,
                dim_feedforward=self.d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            ),
            num_layers=int(path_layers),
            enable_nested_tensor=False,
        )
        self.path_projection = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )

        if self.mode == "path_memory":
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
                num_heads=self.num_heads,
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
    ) -> None:
        if (
            events.ndim != 4
            or event_mask.ndim != 3
            or note_mask.ndim != 2
            or candidate_indices.ndim != 2
            or paths.ndim != 3
            or path_mask.ndim != 3
        ):
            raise ValueError("PG-520 tensors have invalid rank")
        batch, note_count, events_per_note, width = events.shape
        if width != self.event_dim or events_per_note != self.events_per_note:
            raise ValueError("PG-520 event shape mismatch")
        if note_count <= 0 or note_count > self.max_notes:
            raise ValueError("PG-520 note capacity exceeded")
        if event_mask.shape != (batch, note_count, events_per_note):
            raise ValueError("PG-520 event mask shape mismatch")
        if note_mask.shape != (batch, note_count):
            raise ValueError("PG-520 note mask shape mismatch")
        if candidate_indices.shape[0] != batch or paths.shape[:2] != candidate_indices.shape:
            raise ValueError("PG-520 candidate/path shape mismatch")
        if path_mask.shape != paths.shape:
            raise ValueError("PG-520 path mask shape mismatch")
        if paths.shape[2] > self.max_path_events:
            raise ValueError("PG-520 path capacity exceeded")
        if not bool(torch.isfinite(events).all()):
            raise ValueError("PG-520 event stream is nonfinite")
        if not bool(event_mask.any(dim=2).eq(note_mask).all()):
            raise ValueError("PG-520 note mask is not derived from event mask")
        if not bool(note_mask.any(dim=1).all()):
            raise ValueError("PG-520 row has no valid note")

        flat_count = note_count * events_per_note
        flat_mask = event_mask.reshape(batch, flat_count)
        valid_candidates = candidate_indices[candidate_indices.ge(0)]
        if valid_candidates.numel() <= 0:
            raise ValueError("PG-520 row has no candidate query")
        if int(valid_candidates.min()) < 0 or int(valid_candidates.max()) >= flat_count:
            raise ValueError("PG-520 candidate index out of range")
        for row_index in range(batch):
            row_candidates = candidate_indices[row_index]
            valid = row_candidates[row_candidates.ge(0)].long()
            if valid.numel() <= 0 or not bool(flat_mask[row_index].index_select(0, valid).all()):
                raise ValueError("PG-520 candidate points to padded event")
            row_paths = paths[row_index]
            row_path_mask = path_mask[row_index].bool()
            if not bool(row_path_mask.eq(row_paths.ge(0)).all()):
                raise ValueError("PG-520 path mask/index mismatch")
            for candidate_slot in range(int(row_candidates.numel())):
                if int(row_candidates[candidate_slot]) < 0:
                    if bool(row_path_mask[candidate_slot].any()):
                        raise ValueError("PG-520 padded candidate has a path")
                    continue
                valid_path = row_paths[candidate_slot][row_path_mask[candidate_slot]]
                if valid_path.numel() <= 0:
                    raise ValueError("PG-520 candidate has no path")
                if int(valid_path[-1]) != int(row_candidates[candidate_slot]):
                    raise ValueError("PG-520 path does not end at candidate")
                if int(valid_path.min()) < 0 or int(valid_path.max()) >= flat_count:
                    raise ValueError("PG-520 path index out of range")
                if int(torch.unique(valid_path).numel()) != int(valid_path.numel()):
                    raise ValueError("PG-520 path contains duplicate event")
                if not bool(flat_mask[row_index].index_select(0, valid_path).all()):
                    raise ValueError("PG-520 path points to padded event")

    def encode_events(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Encode local event windows without silently dropping events."""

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
        count = valid.sum(1) / float(events_per_note)
        note = self.note_projection(torch.cat((mean, maximum, count), dim=-1))
        note = note.reshape(batch, note_count, self.d_model)
        note_positions = torch.arange(note_count, device=events.device, dtype=torch.float32)
        note = note + self.note_position_scale * sinusoidal_position_encoding(
            note_positions, self.d_model, dtype=note.dtype
        )[None, :, :]
        note = note * note_mask.to(note.dtype).unsqueeze(-1)
        return note, encoded.reshape(batch, note_count, events_per_note, self.d_model)

    def _memory_matrix(self, notes: Tensor, note_mask: Tensor) -> tuple[Tensor, Tensor]:
        if self.mode != "path_memory":
            raise RuntimeError("PG-520 memory requested for a non-memory mode")
        batch, note_count, _ = notes.shape
        slots = (
            self.memory_init.unsqueeze(0) + self.slot_embedding.weight.unsqueeze(0)
        ).expand(batch, -1, -1).contiguous()
        writes: list[Tensor] = []
        for index in range(note_count):
            note = notes[:, index, :]
            valid = note_mask[:, index].to(notes.dtype).unsqueeze(-1)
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
            writes.append(update)
        return slots, torch.stack(writes, dim=1)

    def _path_features(
        self,
        event_hidden: Tensor,
        flat_events: Tensor,
        paths: Tensor,
        path_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch, note_count, events_per_note, _ = event_hidden.shape
        _, candidate_count, path_width = paths.shape
        flat_hidden = event_hidden.reshape(batch, note_count * events_per_note, self.d_model)
        flat_events = flat_events.reshape(batch, note_count * events_per_note, self.event_dim).float()
        safe = paths.clamp_min(0).long()
        gather_hidden = safe.unsqueeze(-1).expand(-1, -1, -1, self.d_model)
        gathered = flat_hidden.unsqueeze(1).expand(-1, candidate_count, -1, -1).gather(2, gather_hidden)
        gathered = gathered.reshape(batch * candidate_count, path_width, self.d_model)
        mask = path_mask.reshape(batch * candidate_count, path_width).bool()
        safe_mask = mask.clone()
        safe_mask[~mask.any(dim=1), 0] = True
        positions = torch.arange(path_width, device=paths.device, dtype=torch.float32)
        gathered = gathered + self.path_position_scale * sinusoidal_position_encoding(
            positions, self.d_model, dtype=gathered.dtype
        )[None, :, :]
        path_hidden = self.path_encoder(gathered, src_key_padding_mask=~safe_mask)
        valid = mask.to(path_hidden.dtype).unsqueeze(-1)
        mean = (path_hidden * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        maximum = path_hidden.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.nan_to_num(maximum, nan=0.0, posinf=0.0, neginf=0.0)
        final_index = mask.long().sum(1).clamp_min(1) - 1
        final = path_hidden[torch.arange(path_hidden.shape[0], device=paths.device), final_index]
        features = self.path_projection(torch.cat((mean, maximum, final), dim=-1))
        return features.reshape(batch, candidate_count, self.d_model), path_hidden.reshape(
            batch, candidate_count, path_width, self.d_model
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
    ) -> dict[str, Tensor]:
        """Score parser-derived candidates using ordered causal paths."""

        self._validate(events, event_mask, note_mask, candidate_indices, paths, path_mask)
        notes, event_hidden = self.encode_events(events, event_mask, note_mask)
        batch, note_count, events_per_note, _ = event_hidden.shape
        flat_events = events.reshape(batch, note_count * events_per_note, self.event_dim).float()
        path_repr, path_hidden = self._path_features(event_hidden, flat_events, paths, path_mask)
        safe_candidates = candidate_indices.clamp_min(0).long()
        candidate_mask = candidate_indices.ge(0)
        candidate_vectors = event_hidden.reshape(batch, note_count * events_per_note, self.d_model).gather(
            1, safe_candidates.unsqueeze(-1).expand(-1, -1, self.d_model)
        )
        raw_candidates = flat_events.gather(
            1, safe_candidates.unsqueeze(-1).expand(-1, -1, self.event_dim)
        )
        candidate_vectors = self.candidate_norm(
            candidate_vectors + self.candidate_projection(raw_candidates)
        )

        memory_matrix: Tensor
        write_history: Tensor
        read_weights: Tensor
        if self.mode == "path_local" or disable_memory:
            memory_matrix = candidate_vectors.new_empty((batch, 0, self.d_model))
            write_history = candidate_vectors.new_empty((batch, 0, 0))
            read = torch.zeros_like(path_repr)
            read_weights = candidate_vectors.new_empty((batch, candidate_vectors.shape[1], 0))
        else:
            memory_matrix, write_history = self._memory_matrix(notes, note_mask)
            query = self.memory_query(path_repr)
            read, read_weights = self.memory_read(
                query=query,
                key=memory_matrix,
                value=memory_matrix,
                need_weights=True,
                average_attn_weights=True,
            )
        decision = self.decision_projection(torch.cat((path_repr + candidate_vectors, read), dim=-1))
        candidate_logits = self.candidate_score(decision).squeeze(-1).masked_fill(~candidate_mask, -torch.inf)
        call_logits = self.call_score(decision).squeeze(-1).masked_fill(~candidate_mask, -torch.inf)
        result = {
            "root_cause_logit": candidate_logits.amax(1),
            "call_site_logit": call_logits.amax(1),
            "candidate_logits": candidate_logits,
        }
        if return_diagnostics:
            result.update({
                "path_representation": path_repr,
                "path_hidden": path_hidden,
                "candidate_vectors": candidate_vectors,
                "note_matrix": notes,
                "memory_matrix": memory_matrix,
                "memory_write_history": write_history,
                "memory_read": read,
                "memory_read_weights": read_weights,
            })
        return result


__all__ = ["CausalPathMemoryRanker"]
