"""PG-555 real-pair candidate adapter.

This module adds a deliberately small, generic readout adapter to the frozen
PG-551 hierarchical continuous-memory ranker.  It does not add a rule head or
accept package/CVE/version/source-text labels.  The adapter only sees the
anonymous candidate, causal-path, anchor, memory and hierarchy vectors that
the parent already exposes in its diagnostics.

The training runner keeps source/fixed diff information evaluator-side and
marks it as a weak proxy.  A separate behavior-oracle holdout is required for
any capability interpretation; this module itself cannot produce a CVE or
exploitability verdict.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from app.hierarchical_continuous_memory_ranker import HierarchicalContinuousMemoryRanker


class RealPairMemoryAdapterRanker(HierarchicalContinuousMemoryRanker):
    """PG-551 parent plus one zero-initialized real-pair scoring adapter."""

    def __init__(self, *, adapter_hidden: int | None = None, **kwargs: object) -> None:
        super().__init__(**kwargs)
        hidden = int(adapter_hidden or max(32, self.d_model // 2))
        if hidden <= 0:
            raise ValueError("real-pair adapter hidden width must be positive")
        # path, candidate, local anchor, causal memory read and hierarchy read.
        self.real_pair_adapter = nn.Sequential(
            nn.Linear(self.d_model * 5, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, self.d_model),
        )
        # A fresh adapter is an exact parent readout until trained.
        nn.init.zeros_(self.real_pair_adapter[-1].weight)
        nn.init.zeros_(self.real_pair_adapter[-1].bias)

    @property
    def real_pair_parameter_names(self) -> tuple[str, ...]:
        return tuple(
            name for name, _ in self.named_parameters()
            if name.startswith("real_pair_adapter.")
        )

    def freeze_parent(
        self,
        *,
        train_real_pair: bool,
        train_hierarchy: bool = False,
    ) -> None:
        """Apply the explicit PG-555 whitelist.

        The base encoder, memory and generic readout are always frozen.  The
        optional hierarchy allowance is only for the registered PG-551
        hierarchy parameters; no parameter is enabled by name substring.
        """

        allowed: set[str] = set()
        if train_real_pair:
            allowed.update(self.real_pair_parameter_names)
        if train_hierarchy:
            allowed.update(self.hierarchy_parameter_names)
        for name, parameter in self.named_parameters():
            parameter.requires_grad = name in allowed
        if train_real_pair and not any(
            parameter.requires_grad for name, parameter in self.named_parameters()
            if name in self.real_pair_parameter_names
        ):
            raise ValueError("real-pair adapter whitelist selected no parameters")

    def forward_stream(
        self,
        events: Tensor,
        event_mask: Tensor,
        note_mask: Tensor,
        candidate_indices: Tensor,
        paths: Tensor,
        path_mask: Tensor,
        *,
        return_diagnostics: bool = False,
        disable_memory: bool = False,
        memory_step_permutation: Tensor | None = None,
        memory_write_mask: Tensor | None = None,
        hierarchy_note_permutation: Tensor | None = None,
        disable_hierarchy: bool = False,
    ) -> dict[str, Tensor]:
        # The parent must expose anonymous diagnostics for the adapter.  The
        # public result is reduced back to the parent's generic output slots.
        base = super().forward_stream(
            events,
            event_mask,
            note_mask,
            candidate_indices,
            paths,
            path_mask,
            return_diagnostics=True,
            disable_memory=disable_memory,
            memory_step_permutation=memory_step_permutation,
            memory_write_mask=memory_write_mask,
            hierarchy_note_permutation=hierarchy_note_permutation,
            disable_hierarchy=disable_hierarchy,
        )
        path_repr = base["path_representation"]
        candidate_vectors = base["candidate_vectors"]
        note_matrix = base["note_matrix"]
        anchor_indices = base["candidate_anchor_note_indices"]
        anchor = note_matrix.gather(
            1,
            anchor_indices.unsqueeze(-1).expand(-1, -1, self.d_model),
        )
        memory_read = base["memory_read"]
        hierarchy_read = base.get("hierarchy_read")
        if hierarchy_read is None:
            hierarchy_read = torch.zeros_like(memory_read)
        adapter_input = torch.cat(
            (path_repr, candidate_vectors, anchor, memory_read, hierarchy_read), dim=-1
        )
        adapted = self.real_pair_adapter(adapter_input)
        delta = (adapted * candidate_vectors).sum(-1) / math.sqrt(self.d_model)
        # Keep padded candidates at negative infinity; the parent already
        # applies this mask, and the explicit reapplication protects the new
        # delta path as well.
        candidate_logits = (base["candidate_logits"] + delta).masked_fill(
            ~candidate_indices.ge(0), float("-inf")
        )
        result: dict[str, Tensor] = {
            "root_cause_logit": candidate_logits.amax(1),
            "call_site_logit": base["call_site_logit"],
            "candidate_logits": candidate_logits,
        }
        if return_diagnostics:
            result.update(base)
            result.update(
                {
                    "root_cause_logit": candidate_logits.amax(1),
                    "candidate_logits": candidate_logits,
                    "real_pair_delta": delta,
                    "real_pair_adapter_input": adapter_input,
                }
            )
        return result


__all__ = ["RealPairMemoryAdapterRanker"]
