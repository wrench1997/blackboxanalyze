"""Typed directed message passing over exact anonymous endpoint indices.

Indices are addresses, never scalar model features. This module adds no
security verdict or output head. Callers own graph availability boundaries.
"""
import torch
from torch import Tensor, nn


class EndpointGraphEncoder(nn.Module):
    def __init__(self, input_dim=132, d_model=128, relation_count=12, rounds=2, max_nodes=256, max_edges=2048):
        super().__init__()
        if min(input_dim, d_model, relation_count, rounds) <= 0:
            raise ValueError('Positive dimensions required')
        self.input_dim, self.relation_count, self.rounds = input_dim, relation_count, rounds
        self.max_nodes, self.max_edges = max_nodes, max_edges
        self.projection = nn.Linear(input_dim, d_model)
        self.relation = nn.Embedding(relation_count, d_model)
        self.message = nn.Sequential(nn.Linear(3*d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.update = nn.GRUCell(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, features: Tensor, edges: Tensor, relations: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim or features.shape[0] == 0:
            raise ValueError('Node feature shape')
        if not torch.isfinite(features).all(): raise ValueError('Nonfinite node features')
        if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long:
            raise ValueError('Edges must be long [2,E]')
        if relations.shape != (edges.shape[1],) or relations.dtype != torch.long:
            raise ValueError('Relation shape or dtype')
        if features.shape[0] > self.max_nodes or edges.shape[1] > self.max_edges:
            raise ValueError('Graph capacity exceeded; no truncation')
        if edges.device != features.device or relations.device != features.device:
            raise ValueError('Device mismatch')
        if edges.numel() and (edges.min() < 0 or edges.max() >= features.shape[0]):
            raise ValueError('Endpoint outside node table')
        if relations.numel() and (relations.min() < 0 or relations.max() >= self.relation_count):
            raise ValueError('Unknown relation')
        hidden = self.projection(features)
        source, target = edges
        # Dense incidence avoids nondeterministic CUDA scatter atomics.
        incidence = torch.nn.functional.one_hot(target, features.shape[0]).to(hidden.dtype).T
        degree = incidence.sum(1, keepdim=True)
        for _ in range(self.rounds):
            messages = self.message(torch.cat((hidden[source], hidden[target], self.relation(relations)), dim=-1))
            aggregate = incidence @ messages / degree.clamp_min(1)
            updated = self.norm(self.update(aggregate, hidden))
            hidden = torch.where(degree.gt(0), updated, hidden)
        return hidden


def remap_packet(packet, explicit_edges, node_event_indices, relation_types):
    """Keep every selected relation or fail; never silently drop its endpoint."""
    if len(packet) != len(set(packet)): raise ValueError('Duplicate packet event')
    selected = set(packet)
    nodes = [index for index in packet if index in node_event_indices]
    address = {event: i for i, event in enumerate(nodes)}
    edges, relations = [], []
    relation_ids = {name: i for i, name in enumerate(relation_types)}
    covered = set(nodes)
    for edge in explicit_edges:
        if edge['relation_event'] not in selected: continue
        if edge['source_event'] not in address or edge['target_event'] not in address:
            raise ValueError('Selected relation missing endpoint')
        if edge['relation_type'] not in relation_ids: raise ValueError('Unknown relation type')
        edges.append((address[edge['source_event']], address[edge['target_event']]))
        relations.append(relation_ids[edge['relation_type']])
        covered.add(edge['relation_event'])
    if covered != selected: raise ValueError('Unrepresented packet event')
    return nodes, edges, relations
