"""Hierarchical candidate-region ranker used by PG-515.

It encodes local parser/CPG windows, then reads the ordered candidate list
through either a set Transformer or an ordered GRU/slot memory.  The only
learned outputs are generic candidate/root/call scores and a candidate
pointer for human review; there is no vulnerability taxonomy or payload head.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.candidate_region_dataset import REGION_EVENTS
from app.continuous_causal_note_dataset import EVENT_DIM, MAX_EVENTS
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class CandidateRegionMemoryRanker(nn.Module):
    MODES = frozenset({"local", "set", "ordered_memory", "ordered_memory_pair"})

    def __init__(
        self,
        *,
        mode: str,
        event_dim: int = EVENT_DIM,
        region_events: int = REGION_EVENTS,
        max_candidates: int = 64,
        d_model: int = 96,
        memory_slots: int = 12,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown PG-515 mode: {mode}")
        if d_model <= 0 or d_model % num_heads != 0:
            raise ValueError("PG-515 d_model must be divisible by num_heads")
        self.mode = mode
        self.event_dim = int(event_dim)
        self.region_events = int(region_events)
        self.max_candidates = int(max_candidates)
        self.d_model = int(d_model)
        self.memory_slots = int(memory_slots)

        self.event_projection = nn.Sequential(
            nn.Linear(self.event_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.local_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.local_pool = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.raw_structure = nn.Sequential(
            nn.Linear(self.event_dim * 3 + 1, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.region_norm = nn.LayerNorm(d_model)
        self.candidate_position_scale = nn.Parameter(torch.tensor(1.0))

        if mode == "set":
            self.set_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=d_model * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                ),
                num_layers=1,
                enable_nested_tensor=False,
            )
        if mode in {"ordered_memory", "ordered_memory_pair"}:
            self.candidate_gru = nn.GRU(d_model, d_model, batch_first=True)
            self.memory_init = nn.Parameter(torch.empty(memory_slots, d_model))
            nn.init.normal_(self.memory_init, mean=0.0, std=0.02)
            self.slot_embedding = nn.Embedding(memory_slots, d_model)
            self.write_query = nn.Linear(d_model, d_model, bias=False)
            self.slot_key = nn.Linear(d_model, d_model, bias=False)
            self.memory_cell = nn.GRUCell(d_model, d_model)
            self.memory_norm = nn.LayerNorm(d_model)
            self.memory_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=d_model * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                ),
                num_layers=1,
                enable_nested_tensor=False,
            )
            self.read_query = nn.Linear(d_model, d_model, bias=False)
            self.read_key = nn.Linear(d_model, d_model, bias=False)

        self.candidate_score = nn.Sequential(
            nn.Linear(d_model, max(16, d_model // 2)),
            nn.GELU(),
            nn.Linear(max(16, d_model // 2), 1),
        )
        self.call_score = nn.Linear(d_model, 1)

    def _validate(
        self,
        regions: Tensor,
        region_mask: Tensor,
        candidate_mask: Tensor,
    ) -> None:
        if regions.ndim != 4 or region_mask.ndim != 3 or candidate_mask.ndim != 2:
            raise ValueError("PG-515 regions must be rank 4/3/2")
        batch, candidates, events, width = regions.shape
        if candidates <= 0 or candidates > self.max_candidates:
            raise ValueError("PG-515 candidate capacity exceeded")
        if events != self.region_events or width != self.event_dim:
            raise ValueError("PG-515 region shape mismatch")
        if region_mask.shape != (batch, candidates, events):
            raise ValueError("PG-515 region mask shape mismatch")
        if candidate_mask.shape != (batch, candidates):
            raise ValueError("PG-515 candidate mask shape mismatch")
        if not bool(torch.isfinite(regions).all()):
            raise ValueError("PG-515 candidate region is nonfinite")
        if not bool(region_mask.any(dim=2).eq(candidate_mask).all()):
            raise ValueError("PG-515 candidate mask is not derived from region mask")
        if not bool(candidate_mask.any(dim=1).all()):
            raise ValueError("PG-515 candidate set is empty")

    def _encode_regions(
        self,
        regions: Tensor,
        region_mask: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        self._validate(regions, region_mask, candidate_mask)
        batch, candidates, events, _ = regions.shape
        flat = regions.reshape(batch * candidates, events, self.event_dim).float()
        mask = region_mask.reshape(batch * candidates, events).bool()
        safe_mask = mask.clone()
        invalid = ~candidate_mask.reshape(batch * candidates).bool()
        safe_mask[invalid, 0] = True
        hidden = self.event_projection(flat)
        positions = torch.arange(events, device=regions.device, dtype=torch.float32)
        hidden = hidden + sinusoidal_position_encoding(positions, self.d_model, dtype=hidden.dtype)[None]
        encoded = self.local_encoder(hidden, src_key_padding_mask=~safe_mask)
        weights = mask.to(encoded.dtype).unsqueeze(-1)
        mean = (encoded * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        maximum = encoded.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.nan_to_num(maximum, nan=0.0, posinf=0.0, neginf=0.0)
        pooled = self.local_pool(torch.cat((mean, maximum), dim=-1))

        raw_weights = mask.to(flat.dtype).unsqueeze(-1)
        raw_mean = (flat * raw_weights).sum(1) / raw_weights.sum(1).clamp_min(1.0)
        raw_max = flat.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        raw_max = torch.nan_to_num(raw_max, nan=0.0, posinf=0.0, neginf=0.0)
        raw_sum = (flat * raw_weights).sum(1) / float(self.region_events)
        raw_count = mask.sum(1, keepdim=True).to(flat.dtype) / float(self.region_events)
        structure = self.raw_structure(torch.cat((raw_mean, raw_max, raw_sum, raw_count), dim=-1))
        vectors = self.region_norm(pooled + 0.5 * structure).reshape(batch, candidates, self.d_model)
        candidate_positions = torch.arange(candidates, device=regions.device, dtype=torch.float32)
        vectors = vectors + self.candidate_position_scale * sinusoidal_position_encoding(
            candidate_positions, self.d_model, dtype=vectors.dtype
        )[None]
        return vectors * candidate_mask.to(vectors.dtype).unsqueeze(-1)

    def _memory(
        self,
        vectors: Tensor,
        candidate_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch, candidates, _ = vectors.shape
        sequence, _ = self.candidate_gru(vectors)
        sequence = sequence * candidate_mask.to(sequence.dtype).unsqueeze(-1)
        slots = (
            self.memory_init.unsqueeze(0) + self.slot_embedding.weight.unsqueeze(0)
        ).expand(batch, -1, -1).contiguous()
        for index in range(candidates):
            value = vectors[:, index, :]
            valid = candidate_mask[:, index].to(vectors.dtype).unsqueeze(-1)
            write = self.write_query(value)
            logits = (self.slot_key(slots) * write[:, None, :]).sum(-1)
            weights = torch.softmax(logits / math.sqrt(self.d_model), dim=1)
            cell_input = value[:, None, :].expand(-1, self.memory_slots, -1).reshape(-1, self.d_model)
            old = slots.reshape(-1, self.d_model)
            updated = self.memory_cell(cell_input, old).reshape(batch, self.memory_slots, self.d_model)
            next_slots = self.memory_norm(slots + weights[:, :, None] * (updated - slots))
            slots = torch.where(valid[:, :, None].bool(), next_slots, slots)
        slot_positions = torch.arange(self.memory_slots, device=vectors.device, dtype=torch.float32)
        slots = self.memory_encoder(
            slots + sinusoidal_position_encoding(slot_positions, self.d_model, dtype=slots.dtype)[None]
        )
        query = sequence.sum(1) / candidate_mask.to(sequence.dtype).sum(1, keepdim=True).clamp_min(1.0)
        read_logits = (self.read_key(slots) * self.read_query(query)[:, None, :]).sum(-1)
        read_weights = torch.softmax(read_logits / math.sqrt(self.d_model), dim=1)
        memory_read = (slots * read_weights[:, :, None]).sum(1)
        return sequence + 0.25 * memory_read[:, None, :], slots, read_weights

    def forward_regions(
        self,
        regions: Tensor,
        region_mask: Tensor,
        candidate_mask: Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> dict[str, Tensor]:
        vectors = self._encode_regions(regions, region_mask, candidate_mask)
        memory_matrix: Tensor | None = None
        memory_read: Tensor | None = None
        memory_weights: Tensor | None = None
        if self.mode == "set":
            safe_mask = candidate_mask.clone()
            invalid = ~safe_mask.any(dim=1)
            safe_mask[invalid, 0] = True
            vectors = self.set_encoder(vectors, src_key_padding_mask=~safe_mask)
            vectors = vectors * candidate_mask.to(vectors.dtype).unsqueeze(-1)
        elif self.mode in {"ordered_memory", "ordered_memory_pair"}:
            vectors, memory_matrix, memory_weights = self._memory(vectors, candidate_mask)
        scores = self.candidate_score(vectors).squeeze(-1)
        scores = scores.masked_fill(~candidate_mask.bool(), -torch.inf)
        root = scores.max(dim=1).values
        call = self.call_score(vectors).squeeze(-1).masked_fill(~candidate_mask.bool(), -torch.inf).max(dim=1).values
        output = {
            "root_cause_logit": root,
            "call_site_logit": call,
            "candidate_logits": scores,
        }
        if return_diagnostics:
            output["candidate_vectors"] = vectors
            output["candidate_mask"] = candidate_mask
            output["memory_matrix"] = memory_matrix if memory_matrix is not None else vectors
            output["memory_read"] = memory_read if memory_read is not None else vectors.max(dim=1).values
            output["memory_read_weights"] = memory_weights if memory_weights is not None else candidate_mask.to(vectors.dtype)
        return output


__all__ = ["CandidateRegionMemoryRanker"]
