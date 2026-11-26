"""Candidate-local frozen code semantics fused with a lossless CPG trace.

PG-509 is deliberately a representation experiment.  The complete source
and CPG remain audit-side evidence; the model receives frozen CodeBERT page
vectors selected by a parser-owned candidate view and the PG-507 relation
windows.  The wrapper reuses the two existing root/call output slots and does
not add a vulnerability, rule, payload, or verdict head.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from app.graph_trace_ranker import GraphTraceRanker
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class SemanticCPGFusionRanker(nn.Module):
    """Fuse candidate-local code semantics into a frozen graph ranker."""

    def __init__(
        self,
        base: GraphTraceRanker,
        *,
        code_dim: int = 768,
        d_model: int = 128,
        fusion_mode: str = "residual",
    ) -> None:
        super().__init__()
        if fusion_mode not in {"residual", "gated"}:
            raise ValueError("fusion_mode must be residual or gated")
        if int(code_dim) <= 0 or int(d_model) <= 0:
            raise ValueError("code_dim and d_model must be positive")
        if int(base.d_model) != int(d_model):
            raise ValueError("semantic and graph dimensions must match")
        self.base = base
        self.code_dim = int(code_dim)
        self.d_model = int(d_model)
        self.fusion_mode = fusion_mode
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

        self.code_projection = nn.Sequential(
            nn.Linear(self.code_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.semantic_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.semantic_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.semantic_norm = nn.LayerNorm(self.d_model)
        self.semantic_adapter = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
        )
        # A near-zero residual makes the frozen parent an honest starting
        # point while retaining a nonzero gradient into the adapter output.
        nn.init.normal_(self.semantic_adapter[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.semantic_adapter[-1].bias)
        if self.fusion_mode == "gated":
            self.cpg_gate = nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model),
                nn.Sigmoid(),
            )
        else:
            self.cpg_gate = None

    def train(self, mode: bool = True) -> "SemanticCPGFusionRanker":
        # The parent is a frozen feature extractor.  Keeping it in eval mode
        # prevents future dropout/batch-stat changes from becoming a hidden
        # source of seed variation.
        super().train(mode)
        self.base.eval()
        return self

    def _graph_hidden(
        self,
        trace_windows: Sequence[Sequence[Tensor]],
        features: Tensor,
    ) -> Tensor:
        if features.ndim != 2 or features.shape[1] != self.base.structural_feature_dim:
            raise ValueError("invalid graph structural feature shape")
        if len(trace_windows) != int(features.shape[0]) or not trace_windows:
            raise ValueError("graph trace/feature batch mismatch")
        flat: list[Tensor] = []
        group_sizes: list[int] = []
        for candidate in trace_windows:
            if not candidate:
                raise ValueError("candidate has no graph windows")
            group_sizes.append(len(candidate))
            flat.extend(candidate)
        # All parent parameters are frozen; no graph-side autograd graph is
        # needed.  Gradients still flow through the later frozen heads into
        # the semantic residual.
        with torch.no_grad():
            window_hidden = self.base._encode_windows(flat, device=features.device)
            candidate_hidden: list[Tensor] = []
            offset = 0
            for size in group_sizes:
                candidate_hidden.append(window_hidden[offset:offset + size].mean(0))
                offset += size
            trace_hidden = torch.stack(candidate_hidden, dim=0)
            structure_hidden = self.base.encode_structure(features.float())
            return self.base.fuse_hidden(trace_hidden, structure_hidden)

    def _semantic_hidden(
        self,
        code_pages: Tensor,
        own_mask: Tensor,
        positions: Tensor,
        lengths: Tensor,
    ) -> Tensor:
        if code_pages.ndim != 2 or code_pages.shape[1] != self.code_dim:
            raise ValueError("invalid cached code page shape")
        if not len(code_pages):
            raise ValueError("candidate has no code pages")
        if any(value.ndim != 1 or len(value) != len(code_pages)
               for value in (own_mask, positions, lengths)):
            raise ValueError("code page metadata mismatch")
        if not bool(torch.isfinite(code_pages).all()):
            raise ValueError("nonfinite code page embedding")
        if not bool(torch.isfinite(own_mask).all() and torch.isfinite(positions).all()
                    and torch.isfinite(lengths).all()):
            raise ValueError("nonfinite code page metadata")
        if not bool(own_mask.gt(0).any()) or not bool(lengths.gt(0).all()):
            raise ValueError("candidate-local semantic view has no owned page")
        if bool((positions[1:] < positions[:-1]).any()):
            raise ValueError("candidate-local positions are not ordered")

        hidden = self.code_projection(code_pages.float())
        frequencies = torch.exp(
            torch.arange(0, self.d_model, 2, device=hidden.device, dtype=hidden.dtype)
            * (-math.log(10000.0) / self.d_model)
        )
        phase = positions[:, None].to(hidden.dtype) * frequencies[None, :]
        positional = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(
            len(hidden), self.d_model
        )
        positioned = hidden + positional

        weights_for_query = own_mask * lengths
        query_seed = (hidden * weights_for_query[:, None]).sum(0) / weights_for_query.sum().clamp(min=1.0)
        query = self.semantic_query(query_seed)
        keys = self.semantic_key(positioned)
        attention_logits = (keys * query[None, :]).sum(-1) / math.sqrt(self.d_model)
        weights = attention_logits.softmax(0)
        pooled = (positioned * weights[:, None]).sum(0)
        return self.semantic_norm(pooled + query_seed)

    def forward_candidates(
        self,
        trace_windows: Sequence[Sequence[Tensor]],
        features: Tensor,
        code_views: Sequence[dict[str, Any]],
        encoded_pages: Tensor,
    ) -> dict[str, Tensor]:
        if len(code_views) != int(features.shape[0]):
            raise ValueError("semantic view/feature batch mismatch")
        graph_hidden = self._graph_hidden(trace_windows, features)
        semantic_rows: list[Tensor] = []
        for view in code_views:
            page_ids = [int(value) for value in view["page_ids"]]
            if not page_ids or min(page_ids) < 0 or max(page_ids) >= int(encoded_pages.shape[0]):
                raise ValueError("semantic page reference outside frozen cache")
            device = features.device
            semantic_rows.append(self._semantic_hidden(
                encoded_pages[page_ids].to(device=device, dtype=torch.float32),
                torch.tensor(view["own_mask"], device=device, dtype=torch.float32),
                torch.tensor(view["positions"], device=device, dtype=torch.float32),
                torch.tensor(view["page_lengths"], device=device, dtype=torch.float32),
            ))
        semantic_hidden = torch.stack(semantic_rows, dim=0)
        delta = self.semantic_adapter(semantic_hidden)
        if self.cpg_gate is not None:
            delta = self.cpg_gate(torch.cat((graph_hidden, semantic_hidden), dim=-1)) * delta
        fused = graph_hidden + delta
        # Reuse the parent output slots exactly; no new public head exists.
        return self.base._heads(fused)


__all__ = ["SemanticCPGFusionRanker"]
