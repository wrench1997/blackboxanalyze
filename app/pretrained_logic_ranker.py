"""Existing two suspicion outputs over frozen source-code page embeddings.

Both aggregation arms instantiate identical modules. No new rule/action
heads, labels, oracle answers, hard decision repair, or post-hoc safety gates.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from app.structure_aligned_span_ranker import StructureAlignedSpanRanker


class PretrainedLogicRanker(StructureAlignedSpanRanker):
    def __init__(self, *, pool_mode, d_model=128, code_dim=768):
        if pool_mode not in ('length_mean', 'owned_query'):
            raise ValueError('unknown evidence aggregation')
        super().__init__(structural_feature_dim=16, vocab_size=8, d_model=d_model,
                         num_heads=4, token_layers=2, window_layers=1,
                         window_tokens=128, window_stride=64, max_context_tokens=4096,
                         position_mode='sinusoidal')
        # Replace only the text input encoder; inherited fusion/root/call slots
        # are unchanged. Frozen CodeBERT embeddings are cached outside this head.
        self.text_encoder = nn.Identity()
        self.code_projection = nn.Linear(code_dim, d_model)
        self.page_query = nn.Linear(d_model, d_model, bias=False)
        self.page_key = nn.Linear(d_model, d_model, bias=False)
        self.pool_mode = pool_mode
        for p in self.call_head.parameters():
            p.requires_grad_(False)
        if pool_mode == 'length_mean':
            for p in (*self.page_query.parameters(), *self.page_key.parameters()):
                p.requires_grad_(False)

    def forward_evidence(self, code_pages, own_mask, positions, lengths, features):
        if code_pages.ndim != 2 or code_pages.shape[1] != self.code_projection.in_features:
            raise ValueError('invalid cached code embedding shape')
        if not len(code_pages) or any(len(x) != len(code_pages) for x in (own_mask, positions, lengths)):
            raise ValueError('page metadata mismatch')
        if not torch.isfinite(code_pages).all() or not bool(own_mask.gt(0).any()):
            raise ValueError('nonfinite/no-owned-page evidence')
        hidden = self.code_projection(code_pages)
        if self.pool_mode == 'length_mean':
            weights = lengths/lengths.sum()
        else:
            frequencies = torch.exp(torch.arange(0, self.d_model, 2, device=hidden.device,
                                                  dtype=hidden.dtype)*(-math.log(10000.)/self.d_model))
            phase = positions[:, None]*frequencies[None, :]
            positional = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(len(hidden), self.d_model)
            owned_weights = own_mask*lengths
            query = (hidden*owned_weights[:, None]).sum(0)/owned_weights.sum()
            logits = (self.page_key(hidden+positional)*self.page_query(query)[None, :]).sum(-1)/math.sqrt(self.d_model)
            weights = logits.softmax(0)
        text = (hidden*weights[:, None]).sum(0, keepdim=True)
        structure = self.encode_structure(features.reshape(1, -1))
        return self._heads(self.fuse_hidden(text, structure))

