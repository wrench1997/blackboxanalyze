"""Isolated learned entry-conditioned B readout candidate; not deployed/trained.

Every original node remains eligible. An entry token is an input feature, not
an execution proof, sink mask or label. No positive-only hazard boost is used.
"""
import torch
from torch import nn
from .logic_pair_model import LogicPairModelV5
from .audit_entry_graph_v2 import PROFILE


class EntryConditionedLogicModel(LogicPairModelV5):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        d = self.d_model
        self.entry_condition = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.LayerNorm(d))
        self.entry_attention = nn.Linear(d, 1)
        self.entry_hazard = nn.Sequential(nn.Linear(d, d//2), nn.GELU(), nn.Linear(d//2, 1))

    def pool_readout(self, fused, node_logits, alpha, global_logit, graph,
                     diff_mask=None, is_vulnerable=False):
        if is_vulnerable or diff_mask is not None:
            raise ValueError('entry_candidate_single_graph_no_oracle_argument')
        stats = graph.projection_stats
        if stats.get('entry_profile') != PROFILE or not stats.get('dynamic_binding_axis_encoded'):
            raise ValueError('entry_candidate_input_version_mismatch')
        n = stats['original_node_count']
        if n < 1 or len(fused) != len(graph.texts):
            raise ValueError('entry_candidate_node_count_mismatch')
        contracts = {}
        for i in range(n, len(graph.texts)):
            if graph.pointers[i]['ast_type'] != 'scope_entry_contract' or graph.scopes[i] in contracts:
                raise ValueError('entry_candidate_contract_binding_mismatch')
            contracts[graph.scopes[i]] = i
        if set(contracts) != set(graph.scopes[:n]):
            raise ValueError('entry_candidate_missing_scope_contract')
        indices = torch.tensor([contracts[s] for s in graph.scopes[:n]], device=fused.device)
        conditioned = self.entry_condition(torch.cat((fused[:n], fused[indices]), dim=-1))
        weights = torch.softmax(self.entry_attention(conditioned).squeeze(-1), dim=0)
        node_hazard = self.entry_hazard(conditioned).squeeze(-1)
        # Signed learned evidence; no clamp, forced positive, or truth-dependent branch.
        logit = (weights * node_hazard).sum()
        return {'logic_logit': logit, 'global_logit': global_logit,
                'node_review_logits': node_logits, 'attention_weights': weights,
                'entry_node_hazard': node_hazard, 'entry_original_nodes_read': n,
                'entry_scope_filter_applied': False, 'entry_readout_trained': False}
