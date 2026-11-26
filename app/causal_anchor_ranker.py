"""Source-aligned causal-anchor fusion for PG-510.

The complete source and CPG stay in audit-side evidence.  The model receives a
parser-owned page view narrowed to the candidate's own source pages (plus an
explicit bounded neighborhood) and a compact, source-derived CPG role vector.
The wrapper reuses the existing root/call output slots; it does not create a
vulnerability, rule, payload, CVE, or verdict head.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from app.graph_trace_ranker import GraphTraceRanker


# For each semantic role, keep a bounded count, first occurrence and last
# occurrence in the ordered parser trace.  This is a compact causal signature,
# not a replacement for the complete AST/CFG/DFG/CPG sidecar.
ROLE_FEATURES = 36


class CausalAnchorFusionRanker(nn.Module):
    """Fuse candidate-local code pages and CPG roles before old output slots."""

    def __init__(
        self,
        base: GraphTraceRanker,
        *,
        code_dim: int = 768,
        d_model: int = 128,
        mode: str = "causal",
        train_existing_slots: bool = False,
    ) -> None:
        super().__init__()
        if mode not in {"owned_residual", "causal"}:
            raise ValueError("mode must be owned_residual or causal")
        if int(code_dim) <= 0 or int(d_model) <= 0 or int(base.d_model) != int(d_model):
            raise ValueError("invalid semantic/graph dimensions")
        self.base = base
        self.code_dim = int(code_dim)
        self.d_model = int(d_model)
        self.mode = mode
        self.train_existing_slots = bool(train_existing_slots)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        if self.train_existing_slots:
            # Only the inherited root slot is trainable here.  The current
            # parent dataset has no call-site target, so unfreezing the call
            # slot would create an unverifiable zero-gradient parameter.  No
            # new output head is introduced; the graph encoder and all other
            # parent parameters remain frozen.
            for parameter in self.base.root_head.parameters():
                parameter.requires_grad_(True)

        self.code_projection = nn.Sequential(
            nn.Linear(self.code_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.page_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.page_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.semantic_norm = nn.LayerNorm(self.d_model)
        self.role_projection = nn.Sequential(
            nn.Linear(ROLE_FEATURES, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        if self.mode == "owned_residual":
            self.anchor_adapter = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
            )
            # A1 is an owned-page-only ablation.  It intentionally does not
            # consume the CPG role vector, so keeping this projection
            # trainable would create a parameter with no gradient and would
            # make the preflight contract ambiguous.
            for parameter in self.role_projection.parameters():
                parameter.requires_grad_(False)
        else:
            # Explicit cross terms make the candidate's graph state and its
            # source anchor interact.  This is still an input adapter: the
            # output is routed through the inherited root/call slots.
            self.anchor_adapter = nn.Sequential(
                nn.Linear(self.d_model * 6, self.d_model * 2),
                nn.GELU(),
                nn.LayerNorm(self.d_model * 2),
                nn.Linear(self.d_model * 2, self.d_model),
            )
        nn.init.normal_(self.anchor_adapter[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.anchor_adapter[-1].bias)

    def train(self, mode: bool = True) -> "CausalAnchorFusionRanker":
        super().train(mode)
        self.base.eval()
        return self

    def _graph_hidden(self, trace_windows: Sequence[Sequence[Tensor]], features: Tensor) -> Tensor:
        if features.ndim != 2 or int(features.shape[1]) != self.base.structural_feature_dim:
            raise ValueError("invalid graph structural feature shape")
        if len(trace_windows) != int(features.shape[0]) or not trace_windows:
            raise ValueError("graph trace/feature batch mismatch")
        flat: list[Tensor] = []
        sizes: list[int] = []
        for candidate in trace_windows:
            if not candidate:
                raise ValueError("candidate has no graph windows")
            sizes.append(len(candidate))
            flat.extend(candidate)
        with torch.no_grad():
            windows = self.base._encode_windows(flat, device=features.device)
            rows: list[Tensor] = []
            offset = 0
            for size in sizes:
                rows.append(windows[offset:offset + size].mean(0))
                offset += size
            trace_hidden = torch.stack(rows, dim=0)
            structure_hidden = self.base.encode_structure(features.float())
            return self.base.fuse_hidden(trace_hidden, structure_hidden)

    def _semantic_hidden(
        self,
        code_pages: Tensor,
        own_mask: Tensor,
        positions: Tensor,
        lengths: Tensor,
    ) -> Tensor:
        if code_pages.ndim != 2 or int(code_pages.shape[1]) != self.code_dim or not len(code_pages):
            raise ValueError("invalid source anchor page tensor")
        if any(value.ndim != 1 or len(value) != len(code_pages)
               for value in (own_mask, positions, lengths)):
            raise ValueError("source anchor metadata mismatch")
        if not bool(torch.isfinite(code_pages).all()):
            raise ValueError("nonfinite source anchor embeddings")
        if not bool(own_mask.gt(0).any()) or not bool(lengths.gt(0).all()):
            raise ValueError("source anchor has no owned page")
        if bool((positions[1:] < positions[:-1]).any()):
            raise ValueError("source anchor positions are not ordered")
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
        query_weights = own_mask * lengths
        query_seed = (hidden * query_weights[:, None]).sum(0) / query_weights.sum().clamp(min=1.0)
        query = self.page_query(query_seed)
        keys = self.page_key(positioned)
        weights = ((keys * query[None, :]).sum(-1) / math.sqrt(self.d_model)).softmax(0)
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
            raise ValueError("source anchor view/feature batch mismatch")
        if encoded_pages.ndim != 2 or int(encoded_pages.shape[1]) != self.code_dim:
            raise ValueError("invalid frozen page cache")
        graph_hidden = self._graph_hidden(trace_windows, features)
        semantic_rows: list[Tensor] = []
        role_rows: list[Tensor] = []
        for view in code_views:
            page_ids = [int(value) for value in view["page_ids"]]
            if not page_ids or min(page_ids) < 0 or max(page_ids) >= int(encoded_pages.shape[0]):
                raise ValueError("source anchor page reference escaped cache")
            device = features.device
            semantic_rows.append(self._semantic_hidden(
                encoded_pages[page_ids].to(device=device, dtype=torch.float32),
                torch.tensor(view["own_mask"], device=device, dtype=torch.float32),
                torch.tensor(view["positions"], device=device, dtype=torch.float32),
                torch.tensor(view["page_lengths"], device=device, dtype=torch.float32),
            ))
            role = torch.tensor(view["causal_role_features"], device=device, dtype=torch.float32)
            if role.ndim != 1 or len(role) != ROLE_FEATURES or not bool(torch.isfinite(role).all()):
                raise ValueError("invalid CPG causal role features")
            role_rows.append(self.role_projection(role))
        semantic_hidden = torch.stack(semantic_rows, dim=0)
        if self.mode == "owned_residual":
            delta = self.anchor_adapter(semantic_hidden)
        else:
            role_hidden = torch.stack(role_rows, dim=0)
            delta = self.anchor_adapter(torch.cat((
                graph_hidden,
                semantic_hidden,
                role_hidden,
                graph_hidden * semantic_hidden,
                graph_hidden * role_hidden,
                semantic_hidden * role_hidden,
            ), dim=-1))
        fused = graph_hidden + delta
        return self.base._heads(fused)


__all__ = ["CausalAnchorFusionRanker", "ROLE_FEATURES"]
