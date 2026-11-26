"""Corrected train-only self-supervision for PG-441-ISDP-R1.

The original PG-441 runner optimized a temporary projection head and then
discarded the SSL-updated model when supervised training created a fresh
ranker.  This module keeps the update in the supplied model object and reports
both optimization-space metrics and metrics measured on the retained text
encoder after the temporary projection head has been removed.
"""

from __future__ import annotations

import random
from statistics import mean
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from app.dataflow_self_supervision import (
    SSLProjectionHead,
    SSLSample,
    compute_ssl_loss,
    extract_train_ssl_samples,
)
from app.identifier_aware_code_tokenizer import IdentifierAwareLongContextBuilder
from app.structure_aligned_span_ranker import StructureAlignedSpanRanker


def _mean(values: Sequence[float]) -> float:
    return float(mean(values)) if values else 0.0


def _retained_embedding(
    model: StructureAlignedSpanRanker,
    input_ids: Tensor,
    mask: Tensor,
    device: torch.device,
) -> Tensor:
    hidden = model.text_encoder(
        input_ids.unsqueeze(0).to(device),
        mask.unsqueeze(0).to(device),
    )
    return F.normalize(hidden, p=2, dim=-1)


def evaluate_retained_encoder(
    model: StructureAlignedSpanRanker,
    samples: Sequence[SSLSample],
    *,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate every SSL pair using only inference-time encoder weights."""

    alpha_cosines: List[float] = []
    dfg_positive_cosines: List[float] = []
    dfg_negative_cosines: List[float] = []
    dfg_separations: List[float] = []
    order_cosines: List[float] = []
    order_deltas: List[float] = []

    was_training = model.training
    model.eval()
    with torch.no_grad():
        for sample in samples:
            anchor = _retained_embedding(
                model,
                sample.anchor_input_ids,
                sample.anchor_mask,
                device,
            )
            alpha = _retained_embedding(
                model,
                sample.alpha_input_ids,
                sample.alpha_mask,
                device,
            )
            dfg_positive = _retained_embedding(
                model,
                sample.dfg_pos_input_ids,
                sample.dfg_pos_mask,
                device,
            )
            dfg_negative = _retained_embedding(
                model,
                sample.dfg_neg_input_ids,
                sample.dfg_neg_mask,
                device,
            )
            order_negative = _retained_embedding(
                model,
                sample.order_neg_input_ids,
                sample.order_neg_mask,
                device,
            )

            alpha_cos = float(F.cosine_similarity(anchor, alpha, dim=-1).mean().item())
            dfg_pos_cos = float(
                F.cosine_similarity(anchor, dfg_positive, dim=-1).mean().item()
            )
            dfg_neg_cos = float(
                F.cosine_similarity(anchor, dfg_negative, dim=-1).mean().item()
            )
            order_cos = float(
                F.cosine_similarity(anchor, order_negative, dim=-1).mean().item()
            )
            alpha_cosines.append(alpha_cos)
            dfg_positive_cosines.append(dfg_pos_cos)
            dfg_negative_cosines.append(dfg_neg_cos)
            dfg_separations.append(dfg_pos_cos - dfg_neg_cos)
            order_cosines.append(order_cos)
            order_deltas.append(1.0 - order_cos)

    if was_training:
        model.train()

    return {
        "sample_count": float(len(samples)),
        "alpha_cosine": _mean(alpha_cosines),
        "dfg_positive_cosine": _mean(dfg_positive_cosines),
        "dfg_negative_cosine": _mean(dfg_negative_cosines),
        "dfg_hard_negative_separation": _mean(dfg_separations),
        "order_negative_cosine": _mean(order_cosines),
        "order_contrast_delta": _mean(order_deltas),
    }


def train_ssl_pretraining_r1(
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
    """Update and return the exact supplied model; never instantiate a ranker."""

    model_object_id = id(model)
    samples = extract_train_ssl_samples(train_cases, builder, seed=int(seed))
    if not samples:
        return model, {
            "ssl_executed": False,
            "ssl_epochs": 0,
            "sample_count": 0,
            "mean_loss": 0.0,
            "optimization_projection_metrics": {},
            "retained_encoder_metrics": {},
            "same_model_object_returned": id(model) == model_object_id,
            "trainable_model_prefixes": [],
            "projection_head_discarded": True,
        }

    if ablation_id == "A0_PG440_C2_BASELINE":
        retained = evaluate_retained_encoder(model, samples, device=device)
        return model, {
            "ssl_executed": False,
            "ssl_epochs": 0,
            "sample_count": len(samples),
            "mean_loss": 0.0,
            "optimization_projection_metrics": {},
            "retained_encoder_metrics": retained,
            "alpha_invariance_delta": retained.get("alpha_cosine", 0.0),
            "dfg_hard_negative_separation": retained.get(
                "dfg_hard_negative_separation", 0.0
            ),
            "order_contrast_delta": retained.get("order_contrast_delta", 0.0),
            "same_model_object_returned": id(model) == model_object_id,
            "trainable_model_prefixes": [],
            "projection_head_discarded": True,
        }

    torch.manual_seed(int(seed) + 441001)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed) + 441001)
    projection_head = SSLProjectionHead(d_model=model.d_model).to(device)

    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("text_encoder.")
    trainable_parameters = list(model.text_encoder.parameters()) + list(
        projection_head.parameters()
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(learning_rate),
        weight_decay=1e-3,
    )

    losses: List[float] = []
    projection_metrics: Dict[str, List[float]] = {
        "alpha_invariance_delta": [],
        "dfg_hard_negative_separation": [],
        "order_contrast_delta": [],
    }
    model.train()
    projection_head.train()
    for epoch in range(max(1, int(ssl_epochs))):
        ordered = list(samples)
        random.Random(int(seed) + epoch).shuffle(ordered)
        for sample in ordered:
            loss, metrics = compute_ssl_loss(
                model,
                projection_head,
                sample,
                ablation_id=ablation_id,
                device=device,
            )
            for key in projection_metrics:
                projection_metrics[key].append(float(metrics.get(key, 0.0)))
            if not loss.requires_grad or float(loss.detach().item()) <= 0.0:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().item()))

    for parameter in model.parameters():
        parameter.requires_grad = True
    del projection_head

    retained = evaluate_retained_encoder(model, samples, device=device)
    optimization_summary = {
        key: _mean(values) for key, values in projection_metrics.items()
    }
    return model, {
        "ssl_executed": True,
        "ssl_epochs": int(ssl_epochs),
        "sample_count": len(samples),
        "mean_loss": _mean(losses),
        "optimization_step_count": len(losses),
        "optimization_projection_metrics": optimization_summary,
        "retained_encoder_metrics": retained,
        # Backward-compatible aliases now explicitly sourced from the retained
        # inference encoder rather than the discarded projection head.
        "alpha_invariance_delta": retained.get("alpha_cosine", 0.0),
        "dfg_hard_negative_separation": retained.get(
            "dfg_hard_negative_separation", 0.0
        ),
        "order_contrast_delta": retained.get("order_contrast_delta", 0.0),
        "same_model_object_returned": id(model) == model_object_id,
        "trainable_model_prefixes": ["text_encoder"],
        "frozen_model_prefixes": [
            "structure_encoder",
            "fusion",
            "shared_proj",
            "root_head",
            "call_head",
        ],
        "projection_head_discarded": True,
    }


__all__ = [
    "evaluate_retained_encoder",
    "train_ssl_pretraining_r1",
]
