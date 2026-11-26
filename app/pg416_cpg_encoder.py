"""PG-416 CPG-Guided Neural Reasoner & Graph Relational Encoder.

Integrates Code Property Graph (CPG) structures directly into the neural architecture:
1. Node Type Embeddings (FunctionDef, Guard, Assign, Decoder, Sanitizer, Source, Sink)
2. Taint Status Embeddings (Untainted, Raw Taint, Decoded, Sanitized, Flawed)
3. Relational Graph Transformer with Edge-Biased Multi-Head Attention (CFG, DFG, Taint Flow)
4. Bidirectional Co-Attention between Dynamic Traces and CPG Code Nodes
5. Multi-Task Heads:
   - Action & Safety Slots
   - Exact AST Node / Line Flaw Attribution
   - Vulnerability Rule Classification (SEC-LOGIC-001 ~ SEC-LOGIC-008)
   - Taint Reachability Prediction
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.cpg_engine.ast_dataflow import NodeType
from app.cpg_engine.taint_engine import TaintStatus
from app.pg295_causal_moe import CausalMoEConfig
from app.pg394_long_horizon import ALL_SLOT_ORDER
from app.pg400_bundle_projector import CanonicalBundleDictionary
from app.pg401_selective_projector import SelectiveProjector
from app.pg413_business_invariants import NeuralInvariantProjector
from experiments.pg409_cbc_experiment import _compute_branch_meta, _pad_tokens
from experiments.pg411_ace_experiment import AST_STMT_CLASSES, PG409CBCReasoner

# Vulnerability Rule Classes for Multi-Task Head
RULE_CLASSES = [
    "SEC-SAFE",
    "SEC-LOGIC-001",  # Decode/Normalization Sequence Desync
    "SEC-LOGIC-002",  # Unanchored Path Prefix Match Traversal
    "SEC-LOGIC-003",  # Check-Then-Act TOCTOU Race Condition
    "SEC-LOGIC-004",  # Workflow State Machine Transition Bypass
    "SEC-LOGIC-005",  # Unbounded / Negative Price Parameter Manipulation
    "SEC-LOGIC-006",  # Insecure Direct Object Reference (IDOR)
    "SEC-LOGIC-007",  # Non-Recursive Blacklist Stripping Bypass
    "SEC-LOGIC-008",  # Case-Sensitivity Desync Keyword Bypass
]

# The 11 base node types embedded by the neural CPG network (must match checkpoint weights [11, 128])
BASE_NODE_TYPES = [
    NodeType.FUNCTION_DEF,
    NodeType.PARAMETER,
    NodeType.ASSIGNMENT,
    NodeType.GUARD_COND,
    NodeType.CALL_EXPR,
    NodeType.RETURN_VAL,
    NodeType.STATE_MUTATION,
    NodeType.SANITIZER_CALL,
    NodeType.DECODER_CALL,
    NodeType.SOURCE_INPUT,
    NodeType.SINK_OPERATION,
]
NODE_TYPE_LIST = BASE_NODE_TYPES
TAINT_STATUS_LIST = list(TaintStatus)


class CPGGraphEmbedding(nn.Module):
    """Embeds CPG nodes based on their AST node type, taint status, and statement tokens."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.node_type_emb = nn.Embedding(len(NODE_TYPE_LIST), d_model)
        self.taint_status_emb = nn.Embedding(len(TAINT_STATUS_LIST), d_model)
        self.pos_emb = nn.Embedding(32, d_model)  # Up to 32 CPG statements/nodes
        self.proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        node_types: torch.Tensor,     # (B, N)
        taint_statuses: torch.Tensor, # (B, N)
    ) -> torch.Tensor:
        b, n = node_types.shape
        t_emb = self.node_type_emb(node_types)
        s_emb = self.taint_status_emb(taint_statuses)
        fused = self.proj(torch.cat([t_emb, s_emb], dim=-1))
        positions = torch.arange(n, device=node_types.device).unsqueeze(0).expand(b, -1)
        return fused + self.pos_emb(positions)


class CPGGraphTransformer(nn.Module):
    """Relational Graph Transformer applying Edge-Biased Self-Attention over CPG nodes."""

    def __init__(self, d_model: int = 128, num_heads: int = 4, num_layers: int = 2, num_edge_types: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.edge_emb = nn.Embedding(num_edge_types, num_heads)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_model * 4,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        node_embs: torch.Tensor,      # (B, N, D)
        rel_matrix: torch.Tensor,     # (B, N, N) edge type indices (0..7)
        node_mask: Optional[torch.Tensor] = None, # (B, N) bool mask
    ) -> torch.Tensor:
        b, n, d = node_embs.shape
        rel_mat = rel_matrix[:, :n, :n].clamp(0, 7)
        rel_bias = self.edge_emb(rel_mat).mean(dim=-1) # (B, N, N)
        out = node_embs + torch.bmm(rel_bias, node_embs)

        key_padding = ~node_mask.bool() if node_mask is not None else None
        # Ensure at least one position is unmasked per row
        if key_padding is not None:
            all_pad = key_padding.all(dim=-1)
            if all_pad.any():
                key_padding = key_padding.clone()
                key_padding[all_pad, 0] = False

        for layer in self.layers:
            out = layer(out, src_key_padding_mask=key_padding)
        out = torch.nan_to_num(out, 0.0)
        return self.norm(out)


class PG416CNRReasoner(PG409CBCReasoner):
    """CPG-Guided Neural Reasoner combining CPG Graph Transformers, Co-Attention, and Multi-Task Heads."""

    def __init__(
        self,
        *args: Any,
        enable_cpg_encoder: bool = True,
        enable_co_attention: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.slot_classes = kwargs.get("slot_classes", getattr(self, "classes", {}))
        self.enable_cpg_encoder = enable_cpg_encoder
        self.enable_co_attention = enable_co_attention
        d_model = self.config.d_model

        # 1. CPG Graph Modules
        self.cpg_embedding = CPGGraphEmbedding(d_model=d_model)
        self.cpg_transformer = CPGGraphTransformer(d_model=d_model, num_heads=4, num_layers=2)
        self.cpg_pool_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU())

        # 2. Bidirectional Co-Attention between Dynamic Traces and CPG Nodes
        self.cross_trace_to_cpg = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.cross_cpg_to_trace = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.cpg_co_norm = nn.LayerNorm(d_model)

        # 3. Multi-Task Heads
        # Head A: Precise AST Node / Line Flaw Attribution Head
        self.ast_stmt_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, len(AST_STMT_CLASSES)),
        )

        # Head B: Vulnerability Rule Classification Head (SEC-LOGIC-001 ~ 008)
        self.rule_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, len(RULE_CLASSES)),
        )

        # Head C: Source-to-Sink Taint Reachability Verification Head
        self.taint_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # Head D: Dynamic Invariant Projection Head
        self.invariant_projector = NeuralInvariantProjector(d_model=d_model)

    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        teacher_forcing_labels: Optional[Mapping[str, torch.Tensor]] = None,
        step_ids: Optional[torch.Tensor] = None,
        branch_ids: Optional[torch.Tensor] = None,
        active_branch_ids: Optional[torch.Tensor] = None,
        code_mask: Optional[torch.Tensor] = None,
        cpg_node_types: Optional[torch.Tensor] = None,     # (B, N)
        cpg_taint_statuses: Optional[torch.Tensor] = None, # (B, N)
        cpg_rel_matrix: Optional[torch.Tensor] = None,     # (B, N, N)
        cpg_node_mask: Optional[torch.Tensor] = None,      # (B, N)
    ) -> Dict[str, Any]:
        length = context_ids.shape[1]
        positions = torch.arange(length, device=context_ids.device).unsqueeze(0)
        tok_emb = self.backbone.token_embedding(context_ids)
        pos_emb = self.backbone.position_embedding(positions)

        hidden = tok_emb + pos_emb

        if self.enable_step_encoding and step_ids is not None and hasattr(self, "step_embedding"):
            hidden = hidden + self.step_embedding(step_ids[:, :length])

        if self.enable_branch_encoding and branch_ids is not None and hasattr(self, "branch_embedding"):
            hidden = hidden + self.branch_embedding(branch_ids[:, :length])

        causal_mask = self.backbone._mask(length, context_ids.device)
        key_padding_mask = None if context_mask is None else ~context_mask.bool()

        for block in self.backbone.blocks:
            hidden, _ = block(hidden, causal_mask=causal_mask, key_padding_mask=key_padding_mask)
        hidden = self.backbone.norm(hidden)

        # Incorporate CPG Graph Representation & Co-Attention
        if self.enable_cpg_encoder and cpg_node_types is not None and cpg_rel_matrix is not None:
            # 1. Embed CPG Nodes
            taint_stat = cpg_taint_statuses if cpg_taint_statuses is not None else torch.zeros_like(cpg_node_types)
            node_emb = self.cpg_embedding(cpg_node_types, taint_stat)

            # 2. Graph Transformer with Relational Matrix Biases
            h_cpg = self.cpg_transformer(node_emb, cpg_rel_matrix, node_mask=cpg_node_mask)

            # 3. Multi-Head Co-Attention between Trace and CPG Graph Nodes
            if self.enable_co_attention:
                attn_t2c, _ = self.cross_trace_to_cpg(query=hidden, key=h_cpg, value=h_cpg)
                hidden = self.cpg_co_norm(hidden + torch.nan_to_num(attn_t2c, 0.0))

        lengths = context_mask.long().sum(dim=1).clamp_min(1) - 1
        batch_indices = torch.arange(context_ids.shape[0], device=context_ids.device)
        h_causal = hidden[batch_indices, lengths, :]

        # Active Lineage Masked Memory Gate
        if self.enable_memory_gate and hasattr(self, "deep_history_gate") and step_ids is not None:
            if self.enable_lineage_mask and branch_ids is not None and active_branch_ids is not None:
                lineage_mask = (branch_ids[:, :length] == 0) | (branch_ids[:, :length] == active_branch_ids[:, :length])
                event_mask = ((step_ids[:, :length] > 0) & lineage_mask).unsqueeze(-1)
            else:
                event_mask = (step_ids[:, :length] > 0).unsqueeze(-1)

            masked_hidden = hidden.masked_fill(~event_mask, -1e4)
            h_events_max = torch.max(masked_hidden, dim=1)[0]
            h_events_max = torch.where(h_events_max < -1e3, torch.zeros_like(h_events_max), h_events_max)
            h_adapted = h_causal + self.residual_event_adapter(h_causal) + self.deep_history_gate(h_events_max)
        else:
            h_adapted = h_causal + self.residual_event_adapter(h_causal)

        # Direct CPG Graph representation injection
        if self.enable_cpg_encoder and cpg_node_types is not None and cpg_rel_matrix is not None:
            h_adapted = h_adapted + self.cpg_pool_proj(h_cpg.mean(dim=1))

        outputs: Dict[str, Any] = {
            "causal_context_state": h_adapted,
            "h_causal": h_causal,
            "h_level1": h_adapted,
        }

        # Level 1: Meta-Action
        next_action_logits = self.slot_heads["next_action"](h_adapted) + self.causal_action_adapters["next_action"](h_adapted)
        outputs["next_action"] = next_action_logits

        if teacher_forcing_labels is not None and "next_action" in teacher_forcing_labels:
            next_action_probs = F.one_hot(teacher_forcing_labels["next_action"], next_action_logits.shape[-1]).float()
        else:
            next_action_probs = F.softmax(next_action_logits, dim=-1)

        next_action_feat = self.next_action_emb(next_action_probs)
        h_level2 = h_adapted + self.level2_adapter(torch.cat((h_adapted, next_action_feat), dim=-1))
        outputs["h_level2"] = h_level2

        # Level 2: Guard & Strategy heads
        for slot in ("safe_to_send", "repair_action", "ask_reason"):
            outputs[slot] = self.slot_heads[slot](h_adapted) + self.causal_action_adapters[slot](h_adapted) + self.level2_heads[slot](h_level2)

        if teacher_forcing_labels is not None and "safe_to_send" in teacher_forcing_labels and "repair_action" in teacher_forcing_labels:
            safe_probs = F.one_hot(teacher_forcing_labels["safe_to_send"], outputs["safe_to_send"].shape[-1]).float()
            repair_probs = F.one_hot(teacher_forcing_labels["repair_action"], outputs["repair_action"].shape[-1]).float()
        else:
            safe_probs = F.softmax(outputs["safe_to_send"], dim=-1)
            repair_probs = F.softmax(outputs["repair_action"], dim=-1)

        level2_feat = self.level2_state_emb(torch.cat((safe_probs, repair_probs), dim=-1))
        h_level3 = h_level2 + self.level3_adapter(torch.cat((h_level2, level2_feat), dim=-1))
        outputs["h_level3"] = h_level3

        # Level 3: Variant & Goals heads
        for slot in ("probe_variant_ref", "observation_goal", "belief_update", "value_bucket"):
            outputs[slot] = self.slot_heads[slot](h_adapted) + self.causal_action_adapters[slot](h_adapted) + self.level3_heads[slot](h_level3)

        # Head A: AST Statement Flaw Attribution Head
        outputs["vulnerable_code_stmt"] = self.ast_stmt_head(h_adapted)

        # Head B: Vulnerability Rule Classification Head (SEC-LOGIC-001 ~ 008)
        outputs["rule_classification"] = self.rule_head(h_adapted)

        # Head C: Taint Reachability Binary Head
        outputs["taint_reachability"] = self.taint_head(h_adapted).squeeze(-1)

        # Head D: Business Invariant Projection Head
        outputs["invariant_activations"] = self.invariant_projector(h_adapted)

        return outputs

    def predict_with_spr(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        ablation_id: str,
        context_sufficiency: Sequence[str],
        context_tokens: Optional[Sequence[Sequence[str]]] = None,
        cpg_node_types: Optional[torch.Tensor] = None,
        cpg_taint_statuses: Optional[torch.Tensor] = None,
        cpg_rel_matrix: Optional[torch.Tensor] = None,
        cpg_node_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        device = context_ids.device
        length = context_ids.shape[1]

        step_ids = None
        branch_ids = None
        active_branch_ids = None
        code_mask = torch.zeros_like(context_ids, dtype=torch.bool)

        if context_tokens is not None:
            step_ids = torch.zeros_like(context_ids)
            b_ids, act_b_ids = _compute_branch_meta(context_tokens, length, device)
            branch_ids = b_ids
            active_branch_ids = act_b_ids

            for b, toks in enumerate(context_tokens):
                cur_step = 0
                for pos, tok in enumerate(toks[:length]):
                    if str(tok).startswith("code_") or str(tok).startswith("ast_") or str(tok).startswith("uast_") or str(tok).startswith("cpg_"):
                        code_mask[b, pos] = True
                    if str(tok).startswith("event_idx="):
                        try:
                            cur_step = int(str(tok).split("=")[1]) + 1
                        except ValueError:
                            cur_step = 0
                    step_ids[b, pos] = cur_step

        raw_outputs = self.forward(
            context_ids=context_ids,
            context_mask=context_mask,
            step_ids=step_ids,
            branch_ids=branch_ids,
            active_branch_ids=active_branch_ids,
            code_mask=code_mask,
            cpg_node_types=cpg_node_types,
            cpg_taint_statuses=cpg_taint_statuses,
            cpg_rel_matrix=cpg_rel_matrix,
            cpg_node_mask=cpg_node_mask,
        )

        batch_size = context_ids.shape[0]
        slot_logits = {slot: raw_outputs[slot] for slot in ALL_SLOT_ORDER}

        reverse_classes = {
            slot: {int(idx): str(val) for val, idx in self.slot_classes[slot].items()}
            for slot in ALL_SLOT_ORDER
        }
        raw_predictions = []
        for b_idx in range(batch_size):
            raw_predictions.append({
                slot: reverse_classes[slot][int(raw_outputs[slot][b_idx].argmax().item())]
                for slot in ALL_SLOT_ORDER
            })

        proj_res = self.selective_projector.project_ablation(
            ablation_id,
            slot_logits,
            raw_predictions,
            context_sufficiency=context_sufficiency,
            context_tokens=context_tokens,
        )

        stmt_idxs = torch.argmax(raw_outputs["vulnerable_code_stmt"], dim=-1).cpu().tolist()
        pred_stmts = [AST_STMT_CLASSES[i] for i in stmt_idxs]

        rule_idxs = torch.argmax(raw_outputs["rule_classification"], dim=-1).cpu().tolist()
        pred_rules = [RULE_CLASSES[i] for i in rule_idxs]

        pred_taints = (raw_outputs["taint_reachability"] > 0.5).cpu().tolist()

        projected_dicts = []
        for i in range(batch_size):
            d = dict(proj_res["predictions"][i])
            d["vulnerable_code_stmt"] = pred_stmts[i]
            d["predicted_rule"] = pred_rules[i]
            d["taint_reachable"] = pred_taints[i]
            projected_dicts.append(d)

        return {
            "raw_slots": raw_predictions,
            "projected_slots": projected_dicts,
            "pred_code_stmts": pred_stmts,
            "pred_rules": pred_rules,
            "pred_taints": pred_taints,
        }
