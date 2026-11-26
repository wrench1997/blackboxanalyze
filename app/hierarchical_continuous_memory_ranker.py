"""PG-551 hierarchical retrieval over an anonymous CPG event stream.

The parent ``ContinuousMemoryCandidateRanker`` already preserves the full
ordered event stream in an evaluator-side sidecar and reads a fixed opaque
memory matrix at candidate time.  PG-551 adds only a bounded coarse retrieval
adapter: notes are pooled into source-order groups, each candidate retrieves a
small number of group summaries, and the resulting vector modulates the
existing generic candidate score.

No package name, source coordinate, CVE, diff, payload or evaluator answer is
accepted by this module.  The group width is a structural capacity parameter,
not a semantic label.  The public outputs remain the parent's generic
``root_cause_logit``, ``call_site_logit`` and ``candidate_logits`` slots.
"""
from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn

from app.continuous_memory_candidate_ranker import ContinuousMemoryCandidateRanker
from app.sliding_transformer_span_encoder import sinusoidal_position_encoding


HierarchyMode = Literal["none", "group_context", "topk_retrieval"]


class HierarchicalContinuousMemoryRanker(ContinuousMemoryCandidateRanker):
    """Candidate ranker with a fixed-capacity source-order hierarchy.

    ``group_notes`` is deliberately expressed in note units rather than
    source lines or package-specific regions.  This keeps the adapter usable
    for long streams while making its capacity and its intervention surface
    explicit.  The final linear layer is zero initialized, so a freshly
    constructed adapter is exactly the frozen parent before training.
    """

    # Keep the parent's memory modes visible to ``ContinuousMemoryCandidateRanker``
    # during its constructor validation.  Hierarchy modes are validated by
    # this class separately.
    MODES = ContinuousMemoryCandidateRanker.MODES
    HIERARCHY_MODES = frozenset({"none", "group_context", "topk_retrieval"})

    def __init__(
        self,
        *,
        mode: HierarchyMode = "topk_retrieval",
        group_notes: int = 16,
        retrieved_groups: int = 2,
        max_groups: int = 16,
        **kwargs: object,
    ) -> None:
        if mode not in self.HIERARCHY_MODES:
            raise ValueError(f"unknown hierarchy mode: {mode}")
        if int(group_notes) <= 0 or int(retrieved_groups) <= 0 or int(max_groups) <= 0:
            raise ValueError("hierarchy capacities must be positive")
        if int(retrieved_groups) > int(max_groups):
            raise ValueError("retrieved group count exceeds hierarchy capacity")
        super().__init__(mode="causal_prefix_memory", **kwargs)
        self.hierarchy_mode: str = str(mode)
        self.group_notes = int(group_notes)
        self.retrieved_groups = int(retrieved_groups)
        self.max_groups = int(max_groups)

        # These are adapters, not a new semantic/rule head.  A group summary
        # is derived only from the anonymous note matrix produced by the
        # frozen parent encoder.
        self.group_projection = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.group_query = nn.Linear(self.d_model, self.d_model, bias=False)
        self.group_key = nn.Linear(self.d_model, self.d_model, bias=False)
        self.hierarchy_adapter = nn.Sequential(
            nn.Linear(self.d_model * 5, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
        )
        nn.init.zeros_(self.hierarchy_adapter[-1].weight)
        nn.init.zeros_(self.hierarchy_adapter[-1].bias)

    @property
    def hierarchy_parameter_names(self) -> tuple[str, ...]:
        """Return the trainable adapter names used by the whitelist audit."""

        return tuple(
            name
            for name, _ in self.named_parameters()
            if name.startswith(("group_projection.", "group_query.", "group_key.", "hierarchy_adapter."))
        )

    def load_parent_state(self, state: dict[str, Tensor]) -> None:
        """Load a parent PG-524 state without permitting architectural drift."""

        expected = set(super().state_dict())
        parent_names = {name for name in state if name in expected}
        missing = expected - parent_names
        if missing:
            # Only the newly introduced hierarchy names may be absent.
            unexpected_missing = sorted(
                name for name in missing
                if not name.startswith(("group_projection.", "group_query.", "group_key.", "hierarchy_adapter."))
            )
            if unexpected_missing:
                raise ValueError(f"parent checkpoint missing base parameters: {unexpected_missing[:4]}")
        extra = set(state) - expected
        if extra:
            raise ValueError(f"parent checkpoint has unexpected parameters: {sorted(extra)[:4]}")
        self.load_state_dict(state, strict=False)

    def freeze_parent(self, *, train_hierarchy: bool) -> None:
        """Apply the explicit PG-551 parameter whitelist."""

        allowed = set(self.hierarchy_parameter_names) if train_hierarchy else set()
        for name, parameter in self.named_parameters():
            parameter.requires_grad = name in allowed
        if train_hierarchy and not any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError("hierarchy training whitelist selected no parameters")

    def _group_summaries(
        self,
        notes: Tensor,
        note_mask: Tensor,
        *,
        note_permutation: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if notes.ndim != 3 or note_mask.ndim != 2 or notes.shape[:2] != note_mask.shape:
            raise ValueError("hierarchy notes/mask shape mismatch")
        batch, note_count, _ = notes.shape
        if note_count <= 0 or note_count > self.max_notes:
            raise ValueError("hierarchy note capacity exceeded")
        if note_permutation is not None:
            if note_permutation.ndim != 1 or int(note_permutation.numel()) != note_count:
                raise ValueError("hierarchy note permutation must cover the note axis")
            expected = torch.arange(note_count, device=notes.device, dtype=torch.long)
            if not bool(torch.sort(note_permutation.long()).values.eq(expected).all()):
                raise ValueError("hierarchy note permutation is not a bijection")
            ordered_notes = notes.index_select(1, note_permutation.long())
            ordered_mask = note_mask.index_select(1, note_permutation.long())
        else:
            ordered_notes, ordered_mask = notes, note_mask

        group_count = (note_count + self.group_notes - 1) // self.group_notes
        if group_count <= 0 or group_count > self.max_groups:
            raise ValueError("hierarchy group capacity exceeded")
        summaries: list[Tensor] = []
        valid_groups: list[Tensor] = []
        for group_index in range(group_count):
            start = group_index * self.group_notes
            end = min(note_count, start + self.group_notes)
            values = ordered_notes[:, start:end, :]
            mask = ordered_mask[:, start:end].bool()
            weights = mask.to(values.dtype).unsqueeze(-1)
            mean = (values * weights).sum(1) / weights.sum(1).clamp_min(1.0)
            maximum = values.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
            maximum = torch.nan_to_num(maximum, nan=0.0, posinf=0.0, neginf=0.0)
            summaries.append(self.group_projection(torch.cat((mean, maximum), dim=-1)))
            valid_groups.append(mask.any(1))
        group_tensor = torch.stack(summaries, dim=1)
        group_mask = torch.stack(valid_groups, dim=1)
        positions = torch.arange(group_count, device=notes.device, dtype=torch.float32)
        group_tensor = group_tensor + sinusoidal_position_encoding(
            positions, self.d_model, dtype=group_tensor.dtype
        )[None, :, :]
        return group_tensor, group_mask, torch.tensor(group_count, device=notes.device)

    def _retrieve_groups(
        self,
        query: Tensor,
        groups: Tensor,
        group_mask: Tensor,
        anchor_indices: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch, candidate_count, _ = query.shape
        group_count = groups.shape[1]
        if self.hierarchy_mode == "group_context":
            group_index = (anchor_indices // self.group_notes).clamp(0, group_count - 1)
            read = groups.gather(1, group_index.unsqueeze(-1).expand(-1, -1, self.d_model))
            weights = torch.zeros(
                batch, candidate_count, group_count,
                device=groups.device, dtype=groups.dtype,
            )
            weights.scatter_(2, group_index.unsqueeze(-1), 1.0)
            return read, weights

        logits = (
            self.group_key(groups)[:, None, :, :] * self.group_query(query)[:, :, None, :]
        ).sum(-1) / math.sqrt(self.d_model)
        logits = logits.masked_fill(~group_mask[:, None, :], float("-inf"))
        count = min(self.retrieved_groups, group_count)
        top_values, top_indices = torch.topk(logits, k=count, dim=-1)
        top_weights = torch.softmax(top_values, dim=-1)
        selected = groups[:, None, :, :].expand(-1, candidate_count, -1, -1).gather(
            2, top_indices.unsqueeze(-1).expand(-1, -1, -1, self.d_model)
        )
        read = (selected * top_weights.unsqueeze(-1)).sum(2)
        weights = torch.zeros(
            batch, candidate_count, group_count,
            device=groups.device, dtype=groups.dtype,
        )
        weights.scatter_(2, top_indices, top_weights)
        return read, weights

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
        base_output = super().forward_stream(
            events, event_mask, note_mask, candidate_indices, paths, path_mask,
            return_diagnostics=True,
            disable_memory=disable_memory,
            memory_step_permutation=memory_step_permutation,
            memory_write_mask=memory_write_mask,
        )
        if self.hierarchy_mode == "none" or disable_hierarchy:
            if return_diagnostics:
                return base_output
            return {
                key: value for key, value in base_output.items()
                if key in {"root_cause_logit", "call_site_logit", "candidate_logits"}
            }

        notes = base_output["note_matrix"]
        path_repr = base_output["path_representation"]
        candidate_vectors = base_output["candidate_vectors"]
        anchor = notes.gather(
            1,
            base_output["candidate_anchor_note_indices"].unsqueeze(-1).expand(-1, -1, self.d_model),
        )
        groups, group_mask, group_count = self._group_summaries(
            notes, note_mask, note_permutation=hierarchy_note_permutation,
        )
        query = path_repr + candidate_vectors + anchor
        hierarchy_read, group_weights = self._retrieve_groups(
            query, groups, group_mask, base_output["candidate_anchor_note_indices"],
        )
        memory_read = base_output["memory_read"]
        adapted = self.hierarchy_adapter(torch.cat(
            (path_repr, candidate_vectors, anchor, memory_read, hierarchy_read), dim=-1,
        ))
        # A bilinear candidate adjustment uses the existing generic candidate
        # score as its anchor.  This is an input/readout adapter, not a new
        # rule or vulnerability-classification head.
        delta = (adapted * candidate_vectors).sum(-1) / math.sqrt(self.d_model)
        candidate_logits = base_output["candidate_logits"] + delta
        candidate_mask = candidate_indices.ge(0)
        candidate_logits = candidate_logits.masked_fill(~candidate_mask, float("-inf"))
        result: dict[str, Tensor] = {
            "root_cause_logit": candidate_logits.amax(1),
            "call_site_logit": base_output["call_site_logit"],
            "candidate_logits": candidate_logits,
        }
        if return_diagnostics:
            result.update(base_output)
            result.update({
                "root_cause_logit": candidate_logits.amax(1),
                "candidate_logits": candidate_logits,
                "hierarchy_group_matrix": groups,
                "hierarchy_group_mask": group_mask,
                "hierarchy_group_weights": group_weights,
                "hierarchy_read": hierarchy_read,
                "hierarchy_delta": delta,
                "hierarchy_group_count": group_count,
            })
        return result


__all__ = ["HierarchicalContinuousMemoryRanker", "HierarchyMode"]
