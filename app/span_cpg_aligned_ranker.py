"""PG-513 token/span-to-CPG aligned ranker.

This module consumes parser-owned aligned blocks, not raw source.  A block
contains a short normalized syntax token sequence paired with the CPG event
for the same parser node and typed incoming relation IDs.  The paired local
representation is then optionally read in order.  The historical graph
ranker's root/call output slots are reused; no vulnerability/CVE/payload
head is introduced.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from app.cpg_span_alignment import RELATION_INDEX
from app.graph_trace_ranker import GraphTraceRanker
from app.logic_region_projection import VOCAB
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


ALIGNMENT_EVENT_DIM = 48
MAX_BLOCK_TOKENS = 128
MAX_RELATION_IDS = 32
MAX_WINDOW_BLOCKS = 64
MAX_BLOCK_MICROBATCH = 256


def _as_tensor(values: Sequence[int | float], *, dtype: torch.dtype, device: torch.device) -> Tensor:
    return torch.tensor(list(values), dtype=dtype, device=device)


class AlignedBlockEncoder(nn.Module):
    """Encode syntax, CPG event facts, and relation IDs per aligned block."""

    def __init__(
        self,
        *,
        vocab_size: int = len(VOCAB),
        relation_vocab_size: int = len(RELATION_INDEX),
        event_dim: int = ALIGNMENT_EVENT_DIM,
        d_model: int = 128,
        num_heads: int = 4,
        ordered: bool = True,
        max_block_tokens: int = MAX_BLOCK_TOKENS,
        max_relation_ids: int = MAX_RELATION_IDS,
        max_window_blocks: int = MAX_WINDOW_BLOCKS,
        max_block_microbatch: int = MAX_BLOCK_MICROBATCH,
    ) -> None:
        super().__init__()
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if int(event_dim) <= 0 or int(max_block_tokens) <= 0 or int(max_relation_ids) <= 0:
            raise ValueError("alignment dimensions must be positive")
        if int(max_window_blocks) <= 0:
            raise ValueError("window block capacity must be positive")
        if int(max_block_microbatch) <= 0:
            raise ValueError("block microbatch capacity must be positive")
        self.vocab_size = int(vocab_size)
        self.relation_vocab_size = int(relation_vocab_size)
        self.event_dim = int(event_dim)
        self.d_model = int(d_model)
        self.max_block_tokens = int(max_block_tokens)
        self.max_relation_ids = int(max_relation_ids)
        self.max_window_blocks = int(max_window_blocks)
        self.max_block_microbatch = int(max_block_microbatch)
        self.ordered = bool(ordered)
        self.token_embedding = nn.Embedding(self.vocab_size, self.d_model)
        self.relation_embedding = nn.Embedding(self.relation_vocab_size, self.d_model)
        self.event_projection = nn.Sequential(
            nn.Linear(self.event_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.token_encoder = nn.TransformerEncoder(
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
        self.block_fusion = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model * 2),
            nn.GELU(),
            nn.LayerNorm(self.d_model * 2),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        nn.init.normal_(self.block_fusion[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.block_fusion[-1].bias)
        if self.ordered:
            self.order_encoder = nn.TransformerEncoder(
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
            self.order_norm = nn.LayerNorm(self.d_model)
        else:
            self.order_encoder = None
            self.order_norm = nn.LayerNorm(self.d_model)
        self.output_norm = nn.LayerNorm(self.d_model)

    def _validate_block(self, block: dict[str, Any]) -> tuple[list[int], list[float], list[int]]:
        tokens = [int(value) for value in block.get("token_ids", ())]
        event = [float(value) for value in block.get("event_features", ())]
        relations = [int(value) for value in block.get("relation_ids", ())]
        if not tokens or len(tokens) > self.max_block_tokens:
            raise ValueError("aligned syntax block exceeds capacity; no truncation")
        if len(event) != self.event_dim:
            raise ValueError("aligned CPG event dimension mismatch")
        if len(relations) > self.max_relation_ids:
            raise ValueError("aligned relation block exceeds capacity; no truncation")
        if min(tokens) < 0 or max(tokens) >= self.vocab_size:
            raise ValueError("aligned syntax token outside frozen vocabulary")
        if relations and (min(relations) < 0 or max(relations) >= self.relation_vocab_size):
            raise ValueError("aligned relation ID outside frozen vocabulary")
        if not all(math.isfinite(value) for value in event):
            raise ValueError("aligned event contains nonfinite value")
        return tokens, event, relations

    def _encode_window(self, window: Sequence[dict[str, Any]], *, device: torch.device) -> Tensor:
        if not window or len(window) > self.max_window_blocks:
            raise ValueError("aligned window exceeds block capacity; no truncation")
        parsed = [self._validate_block(block) for block in window]
        max_tokens = max(len(row[0]) for row in parsed)
        max_relations = max((len(row[2]) for row in parsed), default=0)
        token_ids = torch.zeros((len(parsed), max_tokens), dtype=torch.long, device=device)
        token_valid = torch.zeros((len(parsed), max_tokens), dtype=torch.bool, device=device)
        events = torch.empty((len(parsed), self.event_dim), dtype=torch.float32, device=device)
        relation_ids = torch.zeros((len(parsed), max(1, max_relations)), dtype=torch.long, device=device)
        relation_valid = torch.zeros((len(parsed), max(1, max_relations)), dtype=torch.bool, device=device)
        for index, (tokens, event, relations) in enumerate(parsed):
            token_ids[index, :len(tokens)] = _as_tensor(tokens, dtype=torch.long, device=device)
            token_valid[index, :len(tokens)] = True
            events[index] = _as_tensor(event, dtype=torch.float32, device=device)
            if relations:
                relation_ids[index, :len(relations)] = _as_tensor(relations, dtype=torch.long, device=device)
                relation_valid[index, :len(relations)] = True

        token_hidden = self.token_embedding(token_ids)
        token_positions = torch.arange(max_tokens, dtype=torch.float32, device=device)[None, :]
        token_hidden = token_hidden + sinusoidal_position_encoding(
            token_positions.expand(len(parsed), -1), self.d_model, dtype=token_hidden.dtype
        )
        token_hidden = self.token_encoder(token_hidden, src_key_padding_mask=~token_valid)
        token_pool = (token_hidden * token_valid.to(token_hidden.dtype).unsqueeze(-1)).sum(1)
        token_pool = token_pool / token_valid.sum(1, keepdim=True).clamp_min(1).to(token_hidden.dtype)

        relation_hidden = self.relation_embedding(relation_ids)
        relation_pool = (relation_hidden * relation_valid.to(relation_hidden.dtype).unsqueeze(-1)).sum(1)
        relation_pool = relation_pool / relation_valid.sum(1, keepdim=True).clamp_min(1).to(relation_hidden.dtype)
        event_hidden = self.event_projection(events)
        fused = self.block_fusion(torch.cat(
            (token_pool, event_hidden, token_pool * event_hidden, relation_pool), dim=-1
        ))
        positions = torch.arange(len(parsed), dtype=torch.float32, device=device)
        fused = fused + sinusoidal_position_encoding(positions, self.d_model, dtype=fused.dtype)
        if self.order_encoder is not None:
            fused = self.order_encoder(fused.unsqueeze(0)).squeeze(0)
        fused = self.order_norm(fused)
        return fused.mean(0)

    def forward(self, groups: Sequence[Sequence[Sequence[dict[str, Any]]]], *, device: torch.device) -> Tensor:
        if not groups:
            raise ValueError("aligned candidate group is empty")
        # Flatten windows only for the tensorized encoder.  ``window_owner``
        # and ``window_sizes`` restore candidate boundaries after one batched
        # token/event pass; this avoids thousands of tiny GPU Transformer
        # launches on long files while preserving every block and its order.
        all_windows: list[Sequence[dict[str, Any]]] = []
        window_owner: list[int] = []
        window_sizes: list[int] = []
        parsed_windows: list[list[tuple[list[int], list[float], list[int]]]] = []
        for owner, candidate_windows in enumerate(groups):
            if not candidate_windows:
                raise ValueError("aligned candidate has no windows")
            for window in candidate_windows:
                if not window or len(window) > self.max_window_blocks:
                    raise ValueError("aligned window exceeds block capacity; no truncation")
                parsed = [self._validate_block(block) for block in window]
                if not parsed:
                    raise ValueError("aligned window has no blocks")
                all_windows.append(window)
                window_owner.append(owner)
                window_sizes.append(len(parsed))
                parsed_windows.append(parsed)

        flat = [block for window in parsed_windows for block in window]
        # The complete stream is retained, but the token Transformer is fed
        # in bounded microbatches.  A single massive padded batch is not a
        # valid capacity strategy on older GPUs: it can fail inside cuBLAS
        # before PyTorch reports a conventional out-of-memory error.
        block_hidden_chunks: list[Tensor] = []
        for chunk_start in range(0, len(flat), self.max_block_microbatch):
            chunk = flat[chunk_start:chunk_start + self.max_block_microbatch]
            max_tokens = max(len(row[0]) for row in chunk)
            max_relations = max((len(row[2]) for row in chunk), default=0)
            token_ids = torch.zeros((len(chunk), max_tokens), dtype=torch.long, device=device)
            token_valid = torch.zeros((len(chunk), max_tokens), dtype=torch.bool, device=device)
            events = torch.empty((len(chunk), self.event_dim), dtype=torch.float32, device=device)
            relation_ids = torch.zeros((len(chunk), max(1, max_relations)), dtype=torch.long, device=device)
            relation_valid = torch.zeros((len(chunk), max(1, max_relations)), dtype=torch.bool, device=device)
            for index, (tokens, event, relations) in enumerate(chunk):
                token_ids[index, :len(tokens)] = _as_tensor(tokens, dtype=torch.long, device=device)
                token_valid[index, :len(tokens)] = True
                events[index] = _as_tensor(event, dtype=torch.float32, device=device)
                if relations:
                    relation_ids[index, :len(relations)] = _as_tensor(relations, dtype=torch.long, device=device)
                    relation_valid[index, :len(relations)] = True

            token_hidden = self.token_embedding(token_ids)
            token_positions = torch.arange(max_tokens, dtype=torch.float32, device=device)[None, :]
            token_hidden = token_hidden + sinusoidal_position_encoding(
                token_positions.expand(len(chunk), -1), self.d_model, dtype=token_hidden.dtype
            )
            token_hidden = self.token_encoder(token_hidden, src_key_padding_mask=~token_valid)
            token_pool = (token_hidden * token_valid.to(token_hidden.dtype).unsqueeze(-1)).sum(1)
            token_pool = token_pool / token_valid.sum(1, keepdim=True).clamp_min(1).to(token_hidden.dtype)
            relation_hidden = self.relation_embedding(relation_ids)
            relation_pool = (relation_hidden * relation_valid.to(relation_hidden.dtype).unsqueeze(-1)).sum(1)
            relation_pool = relation_pool / relation_valid.sum(1, keepdim=True).clamp_min(1).to(relation_hidden.dtype)
            event_hidden = self.event_projection(events)
            block_hidden_chunks.append(self.block_fusion(torch.cat(
                (token_pool, event_hidden, token_pool * event_hidden, relation_pool), dim=-1
            )))
        block_hidden = torch.cat(block_hidden_chunks, dim=0)

        max_blocks = max(window_sizes)
        window_batch = block_hidden.new_zeros((len(parsed_windows), max_blocks, self.d_model))
        valid = torch.zeros((len(parsed_windows), max_blocks), dtype=torch.bool, device=device)
        offset = 0
        for index, size in enumerate(window_sizes):
            window_batch[index, :size] = block_hidden[offset:offset + size]
            valid[index, :size] = True
            offset += size
        positions = torch.arange(max_blocks, dtype=torch.float32, device=device)[None, :]
        window_batch = window_batch + sinusoidal_position_encoding(
            positions.expand(len(parsed_windows), -1), self.d_model, dtype=window_batch.dtype
        )
        if self.order_encoder is not None:
            window_batch = self.order_encoder(window_batch, src_key_padding_mask=~valid)
        window_batch = self.order_norm(window_batch)
        window_hidden = (window_batch * valid.to(window_batch.dtype).unsqueeze(-1)).sum(1)
        window_hidden = window_hidden / valid.sum(1, keepdim=True).clamp_min(1).to(window_batch.dtype)

        candidate_sums = [window_hidden.new_zeros(self.d_model) for _ in groups]
        candidate_counts = [0 for _ in groups]
        for index, owner in enumerate(window_owner):
            candidate_sums[owner] = candidate_sums[owner] + window_hidden[index]
            candidate_counts[owner] += 1
        rows = [candidate_sums[index] / max(1, candidate_counts[index]) for index in range(len(groups))]
        return self.output_norm(torch.stack(rows, dim=0))


class SpanCpgAlignedRanker(nn.Module):
    """Fuse aligned parser blocks with the frozen PG-507 graph ranker."""

    MODES = frozenset({"local", "ordered"})

    def __init__(
        self,
        base: GraphTraceRanker,
        *,
        vocab_size: int = len(VOCAB),
        d_model: int = 128,
        mode: str = "ordered",
        train_root_head: bool = False,
        max_block_tokens: int = MAX_BLOCK_TOKENS,
        max_relation_ids: int = MAX_RELATION_IDS,
        max_window_blocks: int = MAX_WINDOW_BLOCKS,
        max_block_microbatch: int = MAX_BLOCK_MICROBATCH,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError("mode must be local or ordered")
        if int(base.d_model) != int(d_model):
            raise ValueError("aligned ranker and graph dimensions must match")
        self.base = base
        self.d_model = int(d_model)
        self.mode = mode
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        if train_root_head:
            for parameter in self.base.root_head.parameters():
                parameter.requires_grad_(True)
        self.aligned_encoder = AlignedBlockEncoder(
            vocab_size=int(vocab_size),
            relation_vocab_size=len(RELATION_INDEX),
            event_dim=ALIGNMENT_EVENT_DIM,
            d_model=self.d_model,
            ordered=mode == "ordered",
            max_block_tokens=int(max_block_tokens),
            max_relation_ids=int(max_relation_ids),
            max_window_blocks=int(max_window_blocks),
            max_block_microbatch=int(max_block_microbatch),
        )
        self.adapter = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model * 2),
            nn.GELU(),
            nn.LayerNorm(self.d_model * 2),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        nn.init.normal_(self.adapter[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.adapter[-1].bias)

    def train(self, mode: bool = True) -> "SpanCpgAlignedRanker":
        super().train(mode)
        self.base.eval()
        return self

    def _base_hidden(
        self,
        graph_groups: Sequence[Sequence[Tensor]],
        features: Tensor,
        *,
        device: torch.device,
    ) -> Tensor:
        if features.ndim != 2 or int(features.shape[1]) != self.base.structural_feature_dim:
            raise ValueError("invalid structural feature shape")
        if len(graph_groups) != int(features.shape[0]) or not graph_groups:
            raise ValueError("graph/aligned candidate batch mismatch")
        flat: list[Tensor] = []
        sizes: list[int] = []
        for group in graph_groups:
            if not group:
                raise ValueError("graph candidate has no windows")
            sizes.append(len(group))
            flat.extend(group)
        with torch.no_grad():
            window_hidden = self.base._encode_windows(flat, device=device)
            rows: list[Tensor] = []
            offset = 0
            for size in sizes:
                rows.append(window_hidden[offset:offset + size].mean(0))
                offset += size
            trace_hidden = torch.stack(rows, dim=0)
            structure_hidden = self.base.encode_structure(features.float())
            return self.base.fuse_hidden(trace_hidden, structure_hidden)

    def forward_candidates(
        self,
        graph_groups: Sequence[Sequence[Tensor]],
        features: Tensor,
        aligned_groups: Sequence[Sequence[Sequence[dict[str, Any]]]],
    ) -> dict[str, Tensor]:
        if len(aligned_groups) != len(graph_groups):
            raise ValueError("graph/aligned candidate batch mismatch")
        device = features.device
        base_hidden = self._base_hidden(graph_groups, features, device=device)
        aligned_hidden = self.aligned_encoder(aligned_groups, device=device)
        delta = self.adapter(torch.cat(
            (base_hidden, aligned_hidden, base_hidden * aligned_hidden, base_hidden - aligned_hidden), dim=-1
        ))
        return self.base._heads(base_hidden + delta)


__all__ = [
    "ALIGNMENT_EVENT_DIM",
    "MAX_BLOCK_TOKENS",
    "MAX_RELATION_IDS",
    "MAX_WINDOW_BLOCKS",
    "MAX_BLOCK_MICROBATCH",
    "AlignedBlockEncoder",
    "SpanCpgAlignedRanker",
]
