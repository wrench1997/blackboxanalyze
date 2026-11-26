"""Same learned mean+max branch, isolated member/receiver-coordinate input ABI.
No extra parameters, static sink rules, truth arguments or v2 fallback.
"""
import torch
from .audit_entry_meanmax_model import EntryMeanMaxLogicModel, TRAINABLE_PREFIXES, COVERAGE_MASS
from .audit_entry_graph_v5 import PROFILE as INPUT_PROFILE
ARCHITECTURE = 'entry_receiver_coordinates_v8'


class EntryReceiverCoordinatesLogicModel(EntryMeanMaxLogicModel):
    def pool_from_features(self, *args, **kwargs):
        out = super().pool_from_features(*args, **kwargs)
        out.update(residual_architecture=ARCHITECTURE, input_profile=INPUT_PROFILE)
        return out

    def covered_pool_readout(self, fused, node_logits, alpha, global_logit, graph,
                     diff_mask=None, is_vulnerable=False):
        if is_vulnerable or diff_mask is not None:
            raise ValueError('entry_candidate_single_graph_no_oracle_argument')
        stats = graph.projection_stats
        if (stats.get('entry_profile') != INPUT_PROFILE or not stats.get('dynamic_binding_axis_encoded')
                or not stats.get('event_registration_axis_encoded') or not stats.get('member_coordinate_axis_encoded')
                or not stats.get('receiver_binding_axis_encoded')):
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
        learned = torch.softmax(self.entry_attention(conditioned).squeeze(-1), dim=0)
        weights = (1.-COVERAGE_MASS)*learned + COVERAGE_MASS/n
        node_hazard = self.entry_hazard(conditioned).squeeze(-1)
        # Signed learned evidence; no clamp, forced positive, or truth-dependent branch.
        logit = (weights * node_hazard).sum()
        return {'logic_logit': logit, 'global_logit': global_logit,
                'node_review_logits': node_logits, 'attention_weights': weights,
                'entry_node_hazard': node_hazard, 'entry_original_nodes_read': n,
                'entry_scope_filter_applied': False, 'entry_readout_trained': False}
