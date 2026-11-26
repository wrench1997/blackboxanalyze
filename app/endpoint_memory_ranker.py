"""Static source-subgraph queries into a fixed source-note memory bank.

Not execution-time online reasoning: full candidate subgraphs are available
to the query, while the existing bank uses serialized source-note positions.
"""
import torch
from app.scope_gated_candidate_readout import ScopeGatedCandidateReadout
from app.endpoint_graph_encoder import EndpointGraphEncoder
from app.continuous_causal_note_dataset import RELATION_TYPES


class EndpointMemoryRanker(ScopeGatedCandidateReadout):
    def __init__(self, *, use_graph, **kwargs):
        super().__init__(**kwargs)
        self.use_graph=use_graph
        self.graph_encoder=EndpointGraphEncoder(input_dim=self.event_dim,d_model=self.d_model,
                                               relation_count=len(RELATION_TYPES),rounds=2)
        self._graph_query=None

    def _path_features(self, event_hidden, paths, path_mask):
        if not self.use_graph: return super()._path_features(event_hidden,paths,path_mask)
        if self._graph_query is None: raise ValueError('Missing explicit graph query')
        return self._graph_query

    def forward_stream(self,events,event_mask,note_mask,candidate_indices,paths,path_mask,graphs,**kwargs):
        if self._graph_query is not None: raise RuntimeError('Reentrant graph forward unsupported')
        try:
            if self.use_graph:
                queries=[]
                for row in graphs:
                    candidates=[]
                    for features,edges,types,target in row:
                        h=self.graph_encoder(features,edges,types)
                        candidates.append(self.path_projection(torch.cat((h.mean(0),h.amax(0),h[target]),dim=-1)))
                    queries.append(torch.stack(candidates))
                self._graph_query=torch.stack(queries)
            return super().forward_stream(events,event_mask,note_mask,candidate_indices,paths,path_mask,**kwargs)
        finally:
            self._graph_query=None
