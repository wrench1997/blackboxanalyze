"""PG-512 candidate-set conditioned causal ranker.

The source and CPG projections stay lossless on the audit side.  This module
does not flatten a complete JavaScript file into one model sequence.  It
first builds one representation per parser candidate, aligns the candidate's
effect-token view with its graph representation, and then applies a
permutation-equivariant Transformer over the candidate set.  The set reader
has no positional embedding: reordering candidates and restoring their
indices must produce the same score for each candidate.

Only the existing GraphTraceRanker ``root_cause_logit`` and
``call_site_logit`` slots are exposed.  No package name, source path, line,
payload, response, advisory, evaluator answer or vulnerability verdict is
accepted by this module.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from app.graph_trace_ranker import GraphTraceRanker
from app.source_graph_aligned_ranker import EffectTokenEncoder


class CandidateSetConditionedRanker(nn.Module):
    """Align local source/graph evidence, then compare candidates as a set."""

    def __init__(
        self,
        base: GraphTraceRanker,
        *,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        max_effect_tokens: int = 16384,
        max_candidates: int = 512,
        use_set_context: bool = True,
        train_root_head: bool = False,
    ) -> None:
        super().__init__()
        if int(base.d_model) != int(d_model):
            raise ValueError("candidate-set and graph dimensions must match")
        if int(max_candidates) <= 0:
            raise ValueError("candidate-set capacity must be positive")
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.base = base
        self.d_model = int(d_model)
        self.max_candidates = int(max_candidates)
        self.use_set_context = bool(use_set_context)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        if train_root_head:
            for parameter in self.base.root_head.parameters():
                parameter.requires_grad_(True)

        self.source_encoder = EffectTokenEncoder(
            vocab_size=int(vocab_size),
            d_model=self.d_model,
            max_tokens=int(max_effect_tokens),
        )
        # Local cross-modal alignment.  The elementwise product and difference
        # make the adapter compare source and graph evidence rather than simply
        # adding two independently pooled vectors.
        self.local_adapter = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model * 2),
            nn.GELU(),
            nn.LayerNorm(self.d_model * 2),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        # A strictly zero final layer would make the source encoder receive
        # zero gradient on the first backward pass.  Keep the adapter close to
        # the parent while leaving a real training path for the source view.
        nn.init.normal_(self.local_adapter[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.local_adapter[-1].bias)

        if self.use_set_context:
            # No positional encoding is added.  Self-attention without a
            # position signal is permutation equivariant, which is audited by
            # permuting an entire candidate set and restoring original indices.
            layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=int(num_heads),
                dim_feedforward=self.d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.set_encoder = nn.TransformerEncoder(
                layer,
                num_layers=1,
                enable_nested_tensor=False,
            )
            self.set_adapter = nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model * 2),
                nn.GELU(),
                nn.LayerNorm(self.d_model * 2),
                nn.Linear(self.d_model * 2, self.d_model),
            )
            # The set encoder must also receive a nonzero first-step signal;
            # a tiny initialization preserves the frozen-parent control
            # without creating a dead branch.
            nn.init.normal_(self.set_adapter[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.set_adapter[-1].bias)
        else:
            self.set_encoder = None
            self.set_adapter = None

    def train(self, mode: bool = True) -> "CandidateSetConditionedRanker":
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
            raise ValueError("graph/feature candidate batch mismatch")
        if len(graph_groups) > self.max_candidates:
            raise ValueError("candidate-set capacity overflow; no truncation")
        flat: list[Tensor] = []
        sizes: list[int] = []
        for group in graph_groups:
            if not group:
                raise ValueError("candidate has no graph windows")
            sizes.append(len(group))
            flat.extend(group)
        with torch.no_grad():
            encoded = self.base._encode_windows(flat, device=device)
            candidates: list[Tensor] = []
            offset = 0
            for size in sizes:
                candidates.append(encoded[offset:offset + size].mean(0))
                offset += size
            trace_hidden = torch.stack(candidates, dim=0)
            structural_hidden = self.base.encode_structure(features.float())
            return self.base.fuse_hidden(trace_hidden, structural_hidden)

    def encode_candidates(
        self,
        graph_groups: Sequence[Sequence[Tensor]],
        features: Tensor,
        effect_token_sequences: Sequence[Sequence[int]],
    ) -> Tensor:
        if len(graph_groups) != len(effect_token_sequences):
            raise ValueError("graph/source candidate batch mismatch")
        device = features.device
        graph_hidden = self._base_hidden(graph_groups, features, device=device)
        source_hidden = self.source_encoder(effect_token_sequences, device=device)
        local_delta = self.local_adapter(torch.cat(
            (
                graph_hidden,
                source_hidden,
                graph_hidden * source_hidden,
                graph_hidden - source_hidden,
            ),
            dim=-1,
        ))
        local = graph_hidden + local_delta
        if not self.use_set_context:
            return local
        assert self.set_encoder is not None and self.set_adapter is not None
        if int(local.shape[0]) > self.max_candidates:
            raise ValueError("candidate-set capacity overflow; no truncation")
        # One batch dimension is used only to invoke the standard Transformer;
        # no padding or positional coordinate is injected.
        context = self.set_encoder(local.unsqueeze(0)).squeeze(0)
        return local + self.set_adapter(torch.cat((local, context), dim=-1))

    def forward_candidates(
        self,
        graph_groups: Sequence[Sequence[Tensor]],
        features: Tensor,
        effect_token_sequences: Sequence[Sequence[int]],
    ) -> dict[str, Tensor]:
        hidden = self.encode_candidates(graph_groups, features, effect_token_sequences)
        return self.base._heads(hidden)


__all__ = ["CandidateSetConditionedRanker"]
