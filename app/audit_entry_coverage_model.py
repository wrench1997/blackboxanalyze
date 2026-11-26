"""Label-independent all-original-node evidence floor; isolated candidate only."""
import torch
from .audit_entry_trainable_model import EntryTrainableEncoderModel,TRAINABLE_PREFIXES
from .audit_entry_graph_v2 import PROFILE

ARCHITECTURE='entry_attention_coverage_v5'
COVERAGE_MASS=.2


class EntryCoverageLogicModel(EntryTrainableEncoderModel):
    def pool_from_features(self,fused,node_logits,alpha,global_logit,early,graph,diff_mask=None,is_vulnerable=False):
        if early.shape!=fused.shape:raise ValueError('early_residual_shape_mismatch')
        combined=fused+self.early_residual(early)
        out=self.covered_pool_readout(combined,node_logits,alpha,global_logit,graph,diff_mask=diff_mask,is_vulnerable=is_vulnerable)
        out.update(entry_readout_trained=self.readout_training_steps>0,readout_training_steps=self.readout_training_steps,
                   residual_architecture=ARCHITECTURE,attention_coverage_mass=COVERAGE_MASS)
        return out

    def covered_pool_readout(self, fused, node_logits, alpha, global_logit, graph,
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
        learned = torch.softmax(self.entry_attention(conditioned).squeeze(-1), dim=0)
        weights = (1.-COVERAGE_MASS)*learned + COVERAGE_MASS/n
        node_hazard = self.entry_hazard(conditioned).squeeze(-1)
        # Signed learned evidence; no clamp, forced positive, or truth-dependent branch.
        logit = (weights * node_hazard).sum()
        return {'logic_logit': logit, 'global_logit': global_logit,
                'node_review_logits': node_logits, 'attention_weights': weights,
                'entry_node_hazard': node_hazard, 'entry_original_nodes_read': n,
                'entry_scope_filter_applied': False, 'entry_readout_trained': False}
