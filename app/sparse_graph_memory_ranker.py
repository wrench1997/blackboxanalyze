"""Sparse graph-native ranker for PG-517-SGNE.

The graph sidecar is the lossless parser-owned source of truth.  This model
does not tokenize source text and does not contain a vulnerability, CVE or
payload head.  It performs bounded typed message passing over the anonymous
AST/CFG/DFG/call graph and optionally reads continuous node notes.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


class SparseGraphNoteRanker(nn.Module):
    """A small sparse CPG encoder with generic candidate/root scores."""

    def __init__(
        self,
        *,
        node_dim: int = 112,
        edge_dim: int = 21,
        d_model: int = 96,
        layers: int = 3,
        note_node_limit: int = 32,
        use_notes: bool = True,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if min(int(node_dim), int(edge_dim), int(d_model), int(layers), int(note_node_limit)) <= 0:
            raise ValueError("PG-517 dimensions must be positive")
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("PG-517 d_model must be divisible by num_heads")
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.d_model = int(d_model)
        self.layers = int(layers)
        self.note_node_limit = int(note_node_limit)
        self.use_notes = bool(use_notes)

        self.node_projection = nn.Sequential(
            nn.Linear(self.node_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.edge_projection = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.edge_dim, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
            for _ in range(self.layers)
        )
        self.message_layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.d_model * 3, self.d_model * 2),
                nn.GELU(),
                nn.Linear(self.d_model * 2, self.d_model),
            )
            for _ in range(self.layers)
        )
        self.update_layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model * 2),
                nn.GELU(),
                nn.Linear(self.d_model * 2, self.d_model),
            )
            for _ in range(self.layers)
        )
        self.graph_norms = nn.ModuleList(nn.LayerNorm(self.d_model) for _ in range(self.layers))
        self.node_position_scale = nn.Parameter(torch.tensor(0.25))

        if self.use_notes:
            self.note_pool = nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model),
                nn.GELU(),
                nn.LayerNorm(self.d_model),
            )
            self.note_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=int(num_heads),
                    dim_feedforward=self.d_model * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                ),
                num_layers=1,
                enable_nested_tensor=False,
            )
            self.note_cross_attention = nn.MultiheadAttention(
                embed_dim=self.d_model,
                num_heads=int(num_heads),
                dropout=0.0,
                batch_first=True,
            )
            self.candidate_note_norm = nn.LayerNorm(self.d_model)

        self.candidate_score = nn.Sequential(
            nn.Linear(self.d_model, max(16, self.d_model // 2)),
            nn.GELU(),
            nn.Linear(max(16, self.d_model // 2), 1),
        )
        self.call_score = nn.Linear(self.d_model, 1)
        self.root_pool = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )

    def _validate(self, node_features: Tensor, edge_index: Tensor, edge_features: Tensor, candidate_nodes: Tensor) -> None:
        if node_features.ndim != 2 or edge_index.ndim != 2 or edge_features.ndim != 2 or candidate_nodes.ndim != 1:
            raise ValueError("PG-517 graph ranks must be node[2], edge_index[2,E], edge[E], candidate[1]")
        if edge_index.shape[0] != 2:
            raise ValueError("PG-517 edge_index must have two axes")
        node_count = int(node_features.shape[0])
        edge_count = int(edge_features.shape[0])
        if node_count <= 0 or edge_count <= 0 or candidate_nodes.numel() <= 0:
            raise ValueError("PG-517 graph cannot be empty")
        if int(node_features.shape[1]) != self.node_dim or int(edge_features.shape[1]) != self.edge_dim:
            raise ValueError("PG-517 graph feature width mismatch")
        if int(edge_index.shape[1]) != edge_count:
            raise ValueError("PG-517 edge cardinality mismatch")
        if not bool(torch.isfinite(node_features).all()) or not bool(torch.isfinite(edge_features).all()):
            raise ValueError("PG-517 graph contains nonfinite features")
        if not bool(torch.isfinite(edge_index.to(dtype=torch.float32)).all()):
            raise ValueError("PG-517 edge index is nonfinite")
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= node_count:
            raise ValueError("PG-517 edge index is out of range")
        if int(candidate_nodes.min()) < 0 or int(candidate_nodes.max()) >= node_count:
            raise ValueError("PG-517 candidate node is out of range")

    def _message_pass(self, node_features: Tensor, edge_index: Tensor, edge_features: Tensor) -> Tensor:
        self._validate(node_features, edge_index, edge_features, torch.tensor([0], device=node_features.device))
        nodes = self.node_projection(node_features.float())
        node_count = int(nodes.shape[0])
        positions = torch.arange(node_count, device=nodes.device, dtype=torch.float32)
        nodes = nodes + self.node_position_scale * sinusoidal_position_encoding(
            positions, self.d_model, dtype=nodes.dtype
        )
        source = edge_index[0].long()
        target = edge_index[1].long()
        degree = nodes.new_zeros((node_count, 1))
        degree.index_add_(0, target, nodes.new_ones((int(target.numel()), 1)))
        degree = degree.clamp_min(1.0)
        for edge_projection, message_layer, update_layer, graph_norm in zip(
            self.edge_projection, self.message_layers, self.update_layers, self.graph_norms
        ):
            edge_hidden = edge_projection(edge_features.float())
            messages = message_layer(torch.cat((nodes[source], nodes[target], edge_hidden), dim=-1))
            aggregate = nodes.new_zeros(nodes.shape)
            aggregate.index_add_(0, target, messages)
            aggregate = aggregate / degree
            nodes = graph_norm(nodes + update_layer(torch.cat((nodes, aggregate), dim=-1)))
        return nodes

    def _notes(self, nodes: Tensor) -> tuple[Tensor, Tensor]:
        node_count = int(nodes.shape[0])
        note_count = (node_count + self.note_node_limit - 1) // self.note_node_limit
        notes: list[Tensor] = []
        for note_index in range(note_count):
            start = note_index * self.note_node_limit
            stop = min(node_count, start + self.note_node_limit)
            block = nodes[start:stop]
            notes.append(torch.cat((block.mean(0), block.amax(0)), dim=-1))
        note_matrix = self.note_pool(torch.stack(notes, dim=0))
        note_positions = torch.arange(note_count, device=nodes.device, dtype=torch.float32)
        note_matrix = note_matrix + sinusoidal_position_encoding(
            note_positions, self.d_model, dtype=note_matrix.dtype
        )
        encoded = self.note_encoder(note_matrix.unsqueeze(0)).squeeze(0)
        return encoded, note_matrix

    def forward_graph(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        candidate_nodes: Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> dict[str, Tensor]:
        self._validate(node_features, edge_index, edge_features, candidate_nodes)
        nodes = self._message_pass(node_features, edge_index, edge_features)
        candidates = candidate_nodes.long()
        candidate_vectors = nodes.index_select(0, candidates)
        note_matrix: Tensor | None = None
        if self.use_notes:
            notes, note_matrix = self._notes(nodes)
            query = candidate_vectors.unsqueeze(0)
            read, _ = self.note_cross_attention(query=query, key=notes.unsqueeze(0), value=notes.unsqueeze(0))
            candidate_vectors = self.candidate_note_norm(candidate_vectors + read.squeeze(0))

        candidate_logits = self.candidate_score(candidate_vectors).squeeze(-1)
        call_logits = self.call_score(candidate_vectors).squeeze(-1)
        graph_mean = nodes.mean(0)
        graph_max = nodes.amax(0)
        root_vector = self.root_pool(torch.cat((graph_mean, graph_max), dim=-1))
        root_cause_logit = candidate_logits.amax(0) + 0.25 * self.candidate_score(
            candidate_vectors.mean(0, keepdim=True)
        ).squeeze(-1).squeeze(0) + 0.10 * root_vector.mean()
        result = {
            "root_cause_logit": root_cause_logit,
            "candidate_logits": candidate_logits,
            "call_site_logits": call_logits,
        }
        if return_diagnostics:
            result.update({
                "node_hidden": nodes,
                "candidate_vectors": candidate_vectors,
                "graph_vector": root_vector,
                "note_matrix": note_matrix if note_matrix is not None else nodes.new_empty((0, self.d_model)),
            })
        return result


__all__ = ["SparseGraphNoteRanker"]
