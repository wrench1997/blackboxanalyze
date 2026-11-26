"""Legacy experience records with a segregated, unverified advisory path.

Records remain process-local and unreviewed. Retrieval exposes only allowlisted
strategy/family identifiers; RL export requires a future provenance-aware review
and admission workflow.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional


_ADVISORY_STRATEGIES = frozenset({
    "tag_alternate",
    "attribute_breakout",
    "comment_inject",
    "case_alternate",
    "nested_strip_bypass",
    "url_double_encode",
    "ip_encoding",
    "space_bypass",
    "constructor_prototype_bypass",
    "operator_ne_bypass",
    "primary_variant",
})


def _safe_identifier(value: str) -> str | None:
    """Keep free-form legacy labels out of model-facing advisory results."""
    candidate = str(value).strip().lower()
    if not candidate or len(candidate) > 64 or not re.fullmatch(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", candidate):
        return None
    return candidate

@dataclass(frozen=True)
class TrajectoryRecord:
    target_name: str
    vuln_family: str
    attempt_round: int
    strategy_applied: str
    payload_sample: str
    thought_reasoning: str
    observation_summary: str
    reflexion_content: str
    is_success: bool
    reward_score: float
    response_status: int = 200
    admission_status: str = field(default="unreviewed", init=False)


class FewShotExperienceBank:
    """Retains unreviewed legacy records without treating them as learning data."""

    def __init__(self) -> None:
        self._memory_trajectories: List[TrajectoryRecord] = []

    def record_episode(self, record: TrajectoryRecord) -> None:
        """Keep a redacted, unreviewed, process-local candidate; never persist or admit it.

        This legacy schema has no authorization, fresh-reset, independent-oracle,
        matched-negative, or evidence-provenance contract. A success/reward value
        supplied by a caller is therefore a claim, not learning evidence. The raw
        payload is discarded so it cannot leak through the legacy retrieval path.
        """
        self._memory_trajectories.append(replace(record, payload_sample=""))

    @property
    def legacy_advisory_records(self) -> tuple[TrajectoryRecord, ...]:
        """Unreviewed compatibility records; available for hints/review, never learning."""
        return tuple(
            record for record in self._memory_trajectories
            if record.admission_status == "unreviewed"
        )

    @property
    def learning_eligible_records(self) -> tuple[TrajectoryRecord, ...]:
        """Records admitted by a provenance-aware review path (none in this legacy bank)."""
        return tuple(
            record for record in self._memory_trajectories
            if record.admission_status == "independently_confirmed"
        )

    def retrieve_similar_reflexions(
        self,
        vuln_family: str,
        failure_signature: str = "",
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Retrieve a small, structured legacy hint set without prose or payloads.

        These records have no independent provenance, so reward claims do not rank
        results and the result carries no finding/evidence authority. Only known
        strategy identifiers and simple family labels cross the model boundary.
        """
        def _score(t: TrajectoryRecord) -> float:
            score = 0.0
            family = _safe_identifier(t.vuln_family)
            if family == _safe_identifier(vuln_family):
                score += 3.0
            elif family and _safe_identifier(vuln_family) and (
                _safe_identifier(vuln_family).split("_")[0] in family
                or family.split("_")[0] in _safe_identifier(vuln_family)
            ):
                score += 1.5
            # A coarse strategy/signature match is relevance only, not evidence.
            if failure_signature and failure_signature != "none":
                sig = _safe_identifier(failure_signature)
                strategy = _safe_identifier(t.strategy_applied)
                sig_words = set(sig.replace("_", " ").replace("-", " ").split()) if sig else set()
                strategy_words = set(strategy.replace("_", " ").replace("-", " ").split()) if strategy else set()
                overlap = len(sig_words & strategy_words)
                score += overlap * 0.5
            return score

        try:
            limit = max(0, min(int(top_k), 5))
        except (TypeError, ValueError):
            return []
        if limit == 0:
            return []
        candidates = [
            t for t in self.legacy_advisory_records
            if t.is_success
            and _safe_identifier(t.vuln_family)
            and _safe_identifier(t.strategy_applied) in _ADVISORY_STRATEGIES
        ]
        if not candidates:
            return []

        ranked = sorted((t for t in candidates if _score(t) > 0), key=_score, reverse=True)[:limit]
        return [
            {
                "strategy": _safe_identifier(r.strategy_applied),
                "family": _safe_identifier(r.vuln_family),
                "reward_status": "unverified_claim",
                "admission_status": r.admission_status,
                "evidence_status": "legacy_unverified_advisory",
                "learning_eligible": False,
                "finding_authority": False,
                "hint_scope": "strategy_selection_only",
            }
            for r in ranked
        ]

    def export_rl_dataset(self, output_path: str | Path, min_reward: float = 0.5) -> int:
        """Export provenance-admitted records only; this legacy bank currently has none."""
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        samples = []
        for t in self.learning_eligible_records:
            if t.reward_score >= min_reward:
                samples.append({
                    "instruction": f"Autonomous penetration testing against {t.target_name} ({t.vuln_family})",
                    "input": {
                        "family": t.vuln_family,
                        "attempt": t.attempt_round,
                        "observation": t.observation_summary,
                    },
                    "output": {
                        "thought": t.thought_reasoning,
                        "strategy": t.strategy_applied,
                        "payload": t.payload_sample,
                        "reflexion": t.reflexion_content,
                    },
                    "reward": t.reward_score,
                })

        with open(out_file, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        return len(samples)


import threading

_global_experience_bank: Optional["FewShotExperienceBank"] = None
_bank_lock = threading.Lock()


def get_experience_bank() -> "FewShotExperienceBank":
    """Returns the process-wide singleton FewShotExperienceBank (thread-safe lazy init)."""
    global _global_experience_bank
    if _global_experience_bank is None:
        with _bank_lock:
            if _global_experience_bank is None:
                _global_experience_bank = FewShotExperienceBank()
    return _global_experience_bank

