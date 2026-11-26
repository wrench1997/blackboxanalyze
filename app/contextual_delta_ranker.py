"""PG-571 paired source/fixed contextual readout.

This module is deliberately a single anonymous ranking readout.  It consumes
bounded numeric features prepared by the parser/evaluator boundary and has no
knowledge of package names, CVE identifiers, source spans, URLs, payloads or
oracle answers.  The source/fixed delta is an experimental representation
adapter, not a security rule and cannot emit a vulnerability verdict.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class ContextualDeltaRanker(nn.Module):
    """Score a source candidate using paired structural context.

    ``input_dim`` is intentionally supplied by the runner so the feature
    contract is explicit in checkpoints.  There is one scalar ranking output;
    no extra rule, family, CVE or payload heads are introduced.
    """

    def __init__(self, *, input_dim: int, hidden_dim: int = 96) -> None:
        super().__init__()
        if int(input_dim) <= 0 or int(hidden_dim) <= 0:
            raise ValueError("PG-571 ranker dimensions must be positive")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.score = nn.Linear(self.hidden_dim, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or int(features.shape[1]) != self.input_dim:
            raise ValueError("PG-571 features must have shape [candidate, input_dim]")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("PG-571 features must be finite")
        return self.score(self.encoder(features.float())).squeeze(-1)

