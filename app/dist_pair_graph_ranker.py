"""PG-575-DPRG: fixed-size anonymous distribution-pair graph ranker.

The ranker is intentionally small and metadata-blind.  It consumes only a
``[batch, 29]`` tensor produced by the PG-569 high-granularity AST/CFG/DFG/
CPG projection.  Package names, CVE identifiers, paths, versions, source
text, diff anchors and evaluator labels stay in the runner/evaluator side.

This module is a candidate model, not a CVE oracle.  The PG-574 labels are
weak release-diff anchors, so a high score can only support candidate review
prioritisation until an independently reviewed behavioral root witness exists.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import Tensor, nn

from app.cpg_engine.high_granularity_projection import HIGH_GRANULARITY_SCHEMA


FEATURE_SCHEMA = tuple(HIGH_GRANULARITY_SCHEMA)
FEATURE_DIM = len(FEATURE_SCHEMA)

# Counts have a long tail in bundled distribution files.  Log transforming
# them is a representation contract, not a learned or evaluator-side label.
COUNT_FEATURES = frozenset(
    {
        "ast_depth",
        "cfg_pred_count",
        "cfg_succ_count",
        "cfg_backedge_count",
        "dominator_depth",
        "dominated_child_count",
        "dfg_source_count",
        "dfg_sink_count",
        "call_target_count",
        "call_in_count",
        "param_in_count",
        "return_out_count",
        "control_dependency_count",
        "dominating_guard_count",
        "comparison_count",
        "resolved_call_count",
        "unresolved_call_count",
        "call_depth",
    }
)
COUNT_INDICES = tuple(index for index, name in enumerate(FEATURE_SCHEMA) if name in COUNT_FEATURES)


def _validate_schema(schema: Sequence[str]) -> None:
    if tuple(schema) != FEATURE_SCHEMA:
        raise ValueError("PG-575 feature schema mismatch")


def transform_graph_features(features: Tensor) -> Tensor:
    """Apply a deterministic bounded transform to anonymous graph facts."""

    if features.ndim != 2 or features.shape[-1] != FEATURE_DIM:
        raise ValueError(f"expected [batch,{FEATURE_DIM}] graph facts")
    if not torch.isfinite(features).all():
        raise ValueError("graph facts contain non-finite values")
    transformed = features.to(dtype=torch.float32).clone()
    if COUNT_INDICES:
        indices = torch.tensor(COUNT_INDICES, device=transformed.device)
        transformed[:, indices] = torch.log1p(torch.clamp(transformed[:, indices], min=0.0))
    # CPG projection fields are bounded integers/bools.  Clamp only the
    # evaluator-independent numeric representation; reject NaN/Inf above.
    return torch.clamp(transformed, min=-32.0, max=32.0)


class GraphFeatureNormalizer:
    """Train-only feature statistics with no metadata channel."""

    def __init__(self, feature_dim: int = FEATURE_DIM) -> None:
        if int(feature_dim) != FEATURE_DIM:
            raise ValueError("unsupported PG-575 feature dimension")
        self.feature_dim = FEATURE_DIM
        self.mean = torch.zeros(FEATURE_DIM, dtype=torch.float32)
        self.std = torch.ones(FEATURE_DIM, dtype=torch.float32)
        self.fitted = False

    def fit(self, features: Tensor) -> "GraphFeatureNormalizer":
        transformed = transform_graph_features(features.detach().cpu())
        if transformed.shape[0] < 1:
            raise ValueError("cannot fit feature normalizer on an empty set")
        self.mean = transformed.mean(dim=0)
        variance = transformed.var(dim=0, unbiased=False)
        self.std = torch.sqrt(torch.clamp(variance, min=1.0e-6))
        self.fitted = True
        return self

    def transform(self, features: Tensor) -> Tensor:
        if not self.fitted:
            raise RuntimeError("feature normalizer must be fitted on train facts first")
        transformed = transform_graph_features(features)
        mean = self.mean.to(device=transformed.device, dtype=transformed.dtype)
        std = self.std.to(device=transformed.device, dtype=transformed.dtype)
        return torch.clamp((transformed - mean) / std, min=-8.0, max=8.0)

    def state_dict(self) -> dict[str, Tensor | bool | int]:
        return {
            "feature_dim": self.feature_dim,
            "mean": self.mean.clone(),
            "std": self.std.clone(),
            "fitted": self.fitted,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "GraphFeatureNormalizer":
        if int(state.get("feature_dim", -1)) != FEATURE_DIM:
            raise ValueError("normalizer feature dimension mismatch")
        result = cls()
        mean = state.get("mean")
        std = state.get("std")
        if not isinstance(mean, Tensor) or not isinstance(std, Tensor):
            raise ValueError("normalizer statistics are missing")
        if mean.shape != (FEATURE_DIM,) or std.shape != (FEATURE_DIM,):
            raise ValueError("normalizer statistics have the wrong shape")
        result.mean = mean.detach().cpu().to(torch.float32)
        result.std = torch.clamp(std.detach().cpu().to(torch.float32), min=1.0e-6)
        result.fitted = bool(state.get("fitted", False))
        return result


class DistPairGraphRanker(nn.Module):
    """Small anonymous candidate ranker used by PG-575.

    The constructor and forward method deliberately have no package, CVE,
    file, line, source/fixed, or evaluator-answer argument.  Pair metadata is
    used only outside the model for split bookkeeping and ranking metrics.
    """

    def __init__(self, *, feature_dim: int = FEATURE_DIM, hidden_dim: int = 128) -> None:
        super().__init__()
        if int(feature_dim) != FEATURE_DIM:
            raise ValueError("unsupported PG-575 feature dimension")
        if int(hidden_dim) < 16:
            raise ValueError("hidden_dim is too small for the ranker contract")
        self.feature_dim = FEATURE_DIM
        self.hidden_dim = int(hidden_dim)
        self.input = nn.Sequential(
            nn.Linear(FEATURE_DIM, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
        )
        self.block = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
        )
        self.output = nn.Linear(self.hidden_dim, 1)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[-1] != FEATURE_DIM:
            raise ValueError(f"expected anonymous graph facts [batch,{FEATURE_DIM}]")
        if not torch.isfinite(features).all():
            raise ValueError("model input contains non-finite graph facts")
        hidden = self.input(features.to(dtype=torch.float32))
        hidden = hidden + self.block(hidden)
        return self.output(hidden).squeeze(-1)

    def score(self, features: Tensor, normalizer: GraphFeatureNormalizer) -> Tensor:
        return self(normalizer.transform(features))


def finite_feature_rows(rows: Iterable[Sequence[float]]) -> Tensor:
    """Convert bounded sidecar rows to a checked tensor for tests/runner use."""

    tensor = torch.tensor(list(rows), dtype=torch.float32)
    if tensor.ndim != 2 or tensor.shape[-1] != FEATURE_DIM:
        raise ValueError("invalid anonymous graph feature rows")
    if not torch.isfinite(tensor).all():
        raise ValueError("anonymous graph feature rows contain non-finite values")
    return tensor


__all__ = [
    "COUNT_FEATURES",
    "DistPairGraphRanker",
    "FEATURE_DIM",
    "FEATURE_SCHEMA",
    "GraphFeatureNormalizer",
    "finite_feature_rows",
    "transform_graph_features",
]
