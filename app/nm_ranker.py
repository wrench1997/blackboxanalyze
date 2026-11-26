"""PG-581-NM ranker: hierarchical line -> function attention over span tokens.

Addresses the three diagnosed constraints at once:

* signal: token windows (LineSpan-compatible) FUSED with 8 CPG/lexical fact
  bits (incl. param-taint and const-index), instead of roles-only;
* capacity: d=256 Transformer line encoder (~1M params, ~16x D2) + single-head
  function-level attention pooling (query=self, keys/values=same-function
  members), so identical writes in one function become distinguishable --
  the exact PG-434 failure mode;
* objective: full-pool listwise CE + same-function margin (callers choose
  weights; defaults mirror the D2 composite core ratios).

Batching: one dist per forward (pools vary); callers accumulate gradients.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import math

import torch
from torch import Tensor, nn

from app.line_span_encoder import ROLE_TOKENS, VOCAB_SIZE, collate_span_batch


class NMRanker(nn.Module):
    """Hierarchical span ranker with fact fusion and function attention."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 256,
        num_heads: int = 4,
        num_line_layers: int = 2,
        fact_dim: int = 8,
        dropout: float = 0.1,
        positional_encoding: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = int(d_model)
        self.fact_dim = int(fact_dim)
        self.positional_encoding = bool(positional_encoding)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=ROLE_TOKENS["<PAD>"])
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.line_encoder = nn.TransformerEncoder(layer, num_layers=num_line_layers)
        self.fact_fusion = nn.Sequential(
            nn.Linear(d_model + fact_dim, d_model), nn.GELU(), nn.LayerNorm(d_model),
        )
        self.func_query = nn.Linear(d_model, d_model, bias=False)
        self.func_key = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.root_logit = nn.Linear(d_model, 1)

    def encode_lines(
        self, sequences: List[Tensor], facts: Tensor, device: torch.device
    ) -> Tensor:
        """Encode one dist pool -> (N, d) fused line vectors (no function mix)."""
        input_ids, mask = collate_span_batch(sequences, device=device)
        emb = self.embedding(input_ids)
        if self.positional_encoding:
            positions = torch.arange(emb.shape[1], device=device, dtype=emb.dtype)[:, None]
            frequencies = torch.exp(torch.arange(0, self.d_model, 2, device=device,
                                                 dtype=emb.dtype) * (-math.log(10000.0) / self.d_model))
            pe = torch.zeros((emb.shape[1], self.d_model), device=device, dtype=emb.dtype)
            pe[:, 0::2] = torch.sin(positions * frequencies)
            pe[:, 1::2] = torch.cos(positions * frequencies)
            emb = emb + pe.unsqueeze(0)
        encoded = self.line_encoder(emb, src_key_padding_mask=~mask)
        valid = mask.to(encoded.dtype).unsqueeze(-1)
        pooled = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        fused = self.fact_fusion(
            torch.cat((pooled, facts.to(device=device, dtype=pooled.dtype)), dim=-1))
        return fused

    def forward(
        self,
        sequences: List[Tensor],
        facts: Tensor,
        func_ids: List[str],
        device: torch.device,
    ) -> Dict[str, Tensor]:
        """Full forward with function attention.  Returns root logits (N,)."""
        fused = self.encode_lines(sequences, facts, device)
        queries = self.func_query(fused)
        keys = self.func_key(fused)
        contexts = torch.zeros_like(fused)
        scale = self.d_model ** -0.5
        for fid in set(func_ids):
            members = torch.tensor([i for i, f in enumerate(func_ids) if f == fid],
                                   device=device, dtype=torch.long)
            if members.numel() == 1:
                contexts[members[0]] = fused[members[0]]
                continue
            group_q = queries[members]
            group_k = keys[members]
            weights = torch.softmax((group_q @ group_k.T) * scale, dim=-1)
            contexts[members] = weights @ fused[members]
        hidden = self.head(torch.cat((fused, contexts), dim=-1))
        return {"root_cause_logit": self.root_logit(hidden).squeeze(-1)}

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


__all__ = ["NMRanker"]
