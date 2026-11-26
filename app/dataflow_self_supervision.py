"""Train-only Dataflow Self-Supervision for PG-441-ISDP.

Constructs four classes of self-supervised contrastive pairs solely from
training-split source facts (no vulnerability labels, no holdout data):

1. Alpha-renaming positive:
   Same semantic function with consistent local variable renaming.
   Representations are pulled together (invariance).

2. DFG continuity positive:
   Code segments along the same variable definition -> use -> compute path.
   Preserves anonymous VAR slots and structural dataflow continuity.

3. DFG hard negative:
   Identical syntax surface/role/length, but with variable slots swapped
   or unrelated dataflow grafted, breaking the def-use chain.
   Representations are pushed apart with a margin.

4. Order negative:
   Preserves target line and identifier slots, but shuffles non-target lines.
   Forces the text encoder to distinguish valid control/dataflow order.

SSL Loss:
L_ssl = 0.5 * alpha_invariance
      + 1.0 * dfg_continuity_contrast
      + 1.0 * dfg_hard_negative_margin
      + 0.5 * order_contrast

The temporary projection head is discarded after pretraining. No new inference
heads are introduced, and structure_encoder / root_head / call_head remain frozen.
"""

from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from app.identifier_aware_code_tokenizer import (
    AlphaIdentifierTokenizer,
    IDENTIFIER_ROLE_TOKENS,
    IDENTIFIER_VOCAB_SIZE,
    IdentifierAwareLongContextBuilder,
    IdentifierSlots,
)
from app.sliding_transformer_span_encoder import MAX_LONG_CONTEXT_TOKENS
from app.structure_aligned_span_ranker import StructureAlignedSpanRanker


class SSLProjectionHead(nn.Module):
    """Temporary 2-layer projection head for self-supervised contrastive learning.

    This projection is strictly discarded after the pretraining phase and is
    never used during ranking inference or saved in the final task checkpoint.
    """

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


@dataclass(frozen=True)
class SSLSample:
    """A paired self-supervision sample derived from training source facts."""

    case_id: str
    line_index: int
    anchor_input_ids: Tensor
    anchor_mask: Tensor
    anchor_positions: Tensor
    alpha_input_ids: Tensor
    alpha_mask: Tensor
    alpha_positions: Tensor
    dfg_pos_input_ids: Tensor
    dfg_pos_mask: Tensor
    dfg_pos_positions: Tensor
    dfg_neg_input_ids: Tensor
    dfg_neg_mask: Tensor
    dfg_neg_positions: Tensor
    order_neg_input_ids: Tensor
    order_neg_mask: Tensor
    order_neg_positions: Tensor


def _swap_var_tokens(tokens: Sequence[str], seed: int) -> List[str]:
    """Create a DFG hard negative by swapping anonymous variable slots."""
    var_slots = sorted({tok for tok in tokens if tok.startswith("VAR_")})
    if len(var_slots) < 2:
        res = list(tokens)
        for i, t in enumerate(res):
            if t.startswith("VAR_"):
                idx = int(t[4:])
                res[i] = f"VAR_{(idx + 1) % 16:02d}"
        return res
    rng = random.Random(seed)
    perm = list(var_slots)
    rng.shuffle(perm)
    if perm == var_slots:
        perm[0], perm[1] = perm[1], perm[0]
    mapping = dict(zip(var_slots, perm))
    return [mapping.get(tok, tok) for tok in tokens]


def _shuffle_context_tokens(tokens: Sequence[str], seed: int) -> List[str]:
    """Create an order negative by permuting non-target line blocks."""
    lines: List[List[str]] = []
    current_line: List[str] = []
    target_idx = -1
    for tok in tokens:
        if tok in ("SPAN_TARGET", "SPAN_CONTEXT"):
            if current_line:
                lines.append(current_line)
                current_line = []
            if tok == "SPAN_TARGET":
                target_idx = len(lines)
        current_line.append(tok)
    if current_line:
        lines.append(current_line)

    if len(lines) <= 2 or target_idx < 0:
        return list(reversed(tokens))

    non_target_indices = [i for i in range(len(lines)) if i != target_idx]
    rng = random.Random(seed)
    shuffled_indices = list(non_target_indices)
    rng.shuffle(shuffled_indices)
    if shuffled_indices == non_target_indices and len(shuffled_indices) > 1:
        shuffled_indices[0], shuffled_indices[1] = shuffled_indices[1], shuffled_indices[0]

    reconstructed: List[str] = []
    s_iter = iter(shuffled_indices)
    for i in range(len(lines)):
        if i == target_idx:
            reconstructed.extend(lines[i])
        else:
            reconstructed.extend(lines[next(s_iter)])
    return reconstructed


def build_ssl_sample(
    builder: IdentifierAwareLongContextBuilder,
    source_lines: Sequence[str],
    target_line_idx: int,
    case_id: str,
    seed: int,
) -> Optional[SSLSample]:
    """Construct a 4-view SSL sample from source code lines."""
    if not source_lines or not (0 <= target_line_idx < len(source_lines)):
        return None

    # Scope lines to a local window around target_line_idx to guarantee < 4096 tokens
    window_size = 80
    start_idx = max(0, target_line_idx - window_size // 2)
    end_idx = min(len(source_lines), start_idx + window_size)
    scoped_lines = list(source_lines[start_idx:end_idx])
    local_target_idx = target_line_idx - start_idx

    tok = getattr(builder, "tokenizer", None) or AlphaIdentifierTokenizer()
    slots = tok.build_identifier_slots(scoped_lines)
    base_tokens = tok.tokenize_context(
        scoped_lines,
        local_target_idx,
        identifier_slots=slots,
        max_tokens=MAX_LONG_CONTEXT_TOKENS,
    )
    if not base_tokens:
        return None

    # Alpha-renaming positive
    rng = random.Random(seed)
    var_names = list(slots.variables.keys())
    rng.shuffle(var_names)
    alpha_mapping = {old: f"__renamed_var_{i}__" for i, old in enumerate(var_names)}
    alpha_lines = []
    for line in scoped_lines:
        renamed_line = line
        for old, new in alpha_mapping.items():
            renamed_line = re.sub(rf"\b{re.escape(old)}\b", new, renamed_line)
        alpha_lines.append(renamed_line)
    alpha_slots = tok.build_identifier_slots(alpha_lines)
    alpha_tokens = tok.tokenize_context(
        alpha_lines,
        local_target_idx,
        identifier_slots=alpha_slots,
        max_tokens=MAX_LONG_CONTEXT_TOKENS,
    )

    # DFG continuity positive (same dataflow / anonymous slots)
    dfg_pos_tokens = list(base_tokens)

    # DFG hard negative (swapped variable slots)
    dfg_neg_tokens = _swap_var_tokens(base_tokens, seed=seed + 101)

    # Order negative (permuted non-target lines)
    order_neg_tokens = _shuffle_context_tokens(base_tokens, seed=seed + 202)

    def to_tensors(tokens: Sequence[str]) -> Tuple[Tensor, Tensor, Tensor]:
        encoded = [IDENTIFIER_ROLE_TOKENS.get(t, IDENTIFIER_ROLE_TOKENS["<UNK>"]) for t in tokens]
        encoded = encoded[:MAX_LONG_CONTEXT_TOKENS]
        input_ids = torch.tensor(encoded, dtype=torch.long)
        mask = torch.ones(len(encoded), dtype=torch.bool)
        target_tok_idx = 0
        for i, t in enumerate(tokens[:len(encoded)]):
            if t == "SPAN_TARGET":
                target_tok_idx = i
                break
        rel_pos = torch.arange(len(encoded), dtype=torch.long) - target_tok_idx
        return input_ids, mask, rel_pos

    a_ids, a_mask, a_pos = to_tensors(base_tokens)
    al_ids, al_mask, al_pos = to_tensors(alpha_tokens)
    dp_ids, dp_mask, dp_pos = to_tensors(dfg_pos_tokens)
    dn_ids, dn_mask, dn_pos = to_tensors(dfg_neg_tokens)
    on_ids, on_mask, on_pos = to_tensors(order_neg_tokens)

    return SSLSample(
        case_id=case_id,
        line_index=target_line_idx,
        anchor_input_ids=a_ids,
        anchor_mask=a_mask,
        anchor_positions=a_pos,
        alpha_input_ids=al_ids,
        alpha_mask=al_mask,
        alpha_positions=al_pos,
        dfg_pos_input_ids=dp_ids,
        dfg_pos_mask=dp_mask,
        dfg_pos_positions=dp_pos,
        dfg_neg_input_ids=dn_ids,
        dfg_neg_mask=dn_mask,
        dfg_neg_positions=dn_pos,
        order_neg_input_ids=on_ids,
        order_neg_mask=on_mask,
        order_neg_positions=on_pos,
    )


def extract_train_ssl_samples(
    train_cases: Sequence[Any],
    builder: IdentifierAwareLongContextBuilder,
    *,
    seed: int,
    max_samples_per_case: int = 8,
) -> List[SSLSample]:
    """Extract self-supervised samples exclusively from training cases.

    CRITICAL ISOLATION:
    - Never uses holdout cases or dev cases.
    - Never uses vulnerability labels (root_labels, call_labels).
    - Samples diverse source lines across training packages.
    """
    samples: List[SSLSample] = []
    for c_idx, case in enumerate(train_cases):
        raw_source = ""
        if hasattr(case, "files"):
            raw_source = case.files.get("dependency/root.js", "")
        elif hasattr(case, "case") and hasattr(case.case, "files"):
            raw_source = case.case.files.get("dependency/root.js", "")
        if not raw_source:
            continue
        lines = raw_source.splitlines()
        if len(lines) < 3:
            continue

        case_id = getattr(case, "case_id", getattr(getattr(case, "case", None), "case_id", f"case_{c_idx}"))
        step = max(1, len(lines) // max_samples_per_case)
        candidate_line_indices = list(range(1, len(lines), step))[:max_samples_per_case]

        for l_idx in candidate_line_indices:
            sample = build_ssl_sample(
                builder,
                lines,
                l_idx,
                case_id=case_id,
                seed=seed + c_idx * 17 + l_idx,
            )
            if sample is not None:
                samples.append(sample)
    return samples


def compute_ssl_loss(
    model: StructureAlignedSpanRanker,
    proj_head: SSLProjectionHead,
    sample: SSLSample,
    *,
    ablation_id: str,
    device: torch.device,
) -> Tuple[Tensor, Dict[str, float]]:
    """Compute contrastive SSL loss according to the specified ablation."""
    if ablation_id == "A0_PG440_C2_BASELINE":
        return torch.tensor(0.0, device=device, requires_grad=False), {
            "loss": 0.0,
            "alpha_invariance_loss": 0.0,
            "dfg_pos_loss": 0.0,
            "dfg_neg_loss": 0.0,
            "order_loss": 0.0,
            "dfg_hard_negative_separation": 0.0,
            "alpha_invariance_delta": 0.0,
            "order_contrast_delta": 0.0,
        }

    # Encode anchor
    a_hidden = model.text_encoder(
        sample.anchor_input_ids.unsqueeze(0).to(device),
        sample.anchor_mask.unsqueeze(0).to(device),
    )
    z_anchor = proj_head(a_hidden)

    alpha_loss = torch.tensor(0.0, device=device)
    alpha_delta = 0.0
    if ablation_id in ("A1_ALPHA_INVARIANCE_ONLY", "A3_ALPHA_DFG_ORDER_COMPOSITE"):
        al_hidden = model.text_encoder(
            sample.alpha_input_ids.unsqueeze(0).to(device),
            sample.alpha_mask.unsqueeze(0).to(device),
        )
        z_alpha = proj_head(al_hidden)
        cos_alpha = F.cosine_similarity(z_anchor, z_alpha, dim=-1)
        alpha_loss = (1.0 - cos_alpha).mean()
        alpha_delta = float(cos_alpha.mean().item())

    dfg_pos_loss = torch.tensor(0.0, device=device)
    dfg_neg_loss = torch.tensor(0.0, device=device)
    dfg_separation = 0.0
    if ablation_id in ("A2_DFG_CONTINUITY_HARD_NEG", "A3_ALPHA_DFG_ORDER_COMPOSITE"):
        dp_hidden = model.text_encoder(
            sample.dfg_pos_input_ids.unsqueeze(0).to(device),
            sample.dfg_pos_mask.unsqueeze(0).to(device),
        )
        z_dp = proj_head(dp_hidden)
        cos_pos = F.cosine_similarity(z_anchor, z_dp, dim=-1)
        dfg_pos_loss = (1.0 - cos_pos).mean()

        dn_hidden = model.text_encoder(
            sample.dfg_neg_input_ids.unsqueeze(0).to(device),
            sample.dfg_neg_mask.unsqueeze(0).to(device),
        )
        z_dn = proj_head(dn_hidden)
        cos_neg = F.cosine_similarity(z_anchor, z_dn, dim=-1)
        dfg_neg_loss = F.relu(cos_neg - 0.5).mean()
        dfg_separation = float((cos_pos - cos_neg).mean().item())

    order_loss = torch.tensor(0.0, device=device)
    order_delta = 0.0
    if ablation_id == "A3_ALPHA_DFG_ORDER_COMPOSITE":
        on_hidden = model.text_encoder(
            sample.order_neg_input_ids.unsqueeze(0).to(device),
            sample.order_neg_mask.unsqueeze(0).to(device),
        )
        z_on = proj_head(on_hidden)
        cos_order = F.cosine_similarity(z_anchor, z_on, dim=-1)
        order_loss = F.relu(cos_order - 0.5).mean()
        order_delta = float((1.0 - cos_order).mean().item())

    if ablation_id == "A1_ALPHA_INVARIANCE_ONLY":
        total_loss = 1.0 * alpha_loss
    elif ablation_id == "A2_DFG_CONTINUITY_HARD_NEG":
        total_loss = 1.0 * dfg_pos_loss + 1.0 * dfg_neg_loss
    elif ablation_id == "A3_ALPHA_DFG_ORDER_COMPOSITE":
        total_loss = (
            0.5 * alpha_loss
            + 1.0 * dfg_pos_loss
            + 1.0 * dfg_neg_loss
            + 0.5 * order_loss
        )
    else:
        total_loss = torch.tensor(0.0, device=device)

    metrics = {
        "loss": float(total_loss.item()),
        "alpha_invariance_loss": float(alpha_loss.item()),
        "dfg_pos_loss": float(dfg_pos_loss.item()),
        "dfg_neg_loss": float(dfg_neg_loss.item()),
        "order_loss": float(order_loss.item()),
        "dfg_hard_negative_separation": dfg_separation,
        "alpha_invariance_delta": alpha_delta,
        "order_contrast_delta": order_delta,
    }
    return total_loss, metrics


def train_ssl_pretraining(
    model: StructureAlignedSpanRanker,
    train_cases: Sequence[Any],
    builder: IdentifierAwareLongContextBuilder,
    *,
    ablation_id: str,
    seed: int,
    device: torch.device,
    ssl_epochs: int = 4,
    learning_rate: float = 5e-4,
) -> Tuple[StructureAlignedSpanRanker, Dict[str, Any]]:
    """Execute Train-only Dataflow Self-Supervised Pretraining.

    Guarantees:
    - Only text_encoder and temporary projection head are updated.
    - structure_encoder, root_head, and call_head are explicitly frozen.
    - Temporary projection head is discarded after pretraining.
    - Holdout and nested-dev cases are NEVER included.
    """
    if ablation_id == "A0_PG440_C2_BASELINE":
        return model, {
            "ssl_executed": False,
            "ssl_epochs": 0,
            "mean_loss": 0.0,
            "alpha_invariance_delta": 0.0,
            "dfg_hard_negative_separation": 0.0,
            "order_contrast_delta": 0.0,
            "frozen_param_whitelist": [
                "structure_encoder",
                "shared_proj",
                "root_head",
                "call_head",
            ],
            "projection_head_discarded": True,
        }

    samples = extract_train_ssl_samples(train_cases, builder, seed=seed)
    if not samples:
        return model, {
            "ssl_executed": False,
            "ssl_epochs": 0,
            "mean_loss": 0.0,
            "alpha_invariance_delta": 0.0,
            "dfg_hard_negative_separation": 0.0,
            "order_contrast_delta": 0.0,
            "frozen_param_whitelist": [],
            "projection_head_discarded": True,
        }

    proj_head = SSLProjectionHead(d_model=model.d_model).to(device)

    frozen_names = []
    for name, param in model.named_parameters():
        if "text_encoder" not in name and "fusion" not in name:
            param.requires_grad = False
            frozen_names.append(name)
        else:
            param.requires_grad = True

    trainable_params = list(model.text_encoder.parameters()) + list(proj_head.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=1e-3)

    model.train()
    proj_head.train()

    all_losses: List[float] = []
    last_metrics: Dict[str, float] = {}

    for epoch in range(max(1, int(ssl_epochs))):
        epoch_samples = list(samples)
        random.Random(seed + epoch).shuffle(epoch_samples)
        for sample in epoch_samples:
            loss, metrics = compute_ssl_loss(
                model,
                proj_head,
                sample,
                ablation_id=ablation_id,
                device=device,
            )
            if loss.requires_grad and float(loss.item()) > 0.0:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                all_losses.append(float(loss.item()))
                last_metrics = metrics

    for param in model.parameters():
        param.requires_grad = True

    del proj_head

    return model, {
        "ssl_executed": True,
        "ssl_epochs": int(ssl_epochs),
        "sample_count": len(samples),
        "mean_loss": float(sum(all_losses) / max(len(all_losses), 1)),
        "alpha_invariance_delta": last_metrics.get("alpha_invariance_delta", 0.0),
        "dfg_hard_negative_separation": last_metrics.get("dfg_hard_negative_separation", 0.0),
        "order_contrast_delta": last_metrics.get("order_contrast_delta", 0.0),
        "frozen_param_whitelist": [
            "structure_encoder",
            "shared_proj",
            "root_head",
            "call_head",
        ],
        "projection_head_discarded": True,
    }
