"""Source-derived focus masks for PG-495 causal-focus training."""
from __future__ import annotations

from typing import Any, Sequence


def causal_focus_mask(
    path_mask: Sequence[float],
    condition_mask: Sequence[float],
    effect_mask: Sequence[float],
    *,
    mode: str = "path",
) -> list[float]:
    """Return a bounded union of already projected source role masks.

    ``path`` is the PG-493 readout.  ``causal`` lets the existing readout see
    condition and effect nodes together.  This is only a source-derived input
    projection; it does not infer a label, target, oracle answer, or rule.
    """
    if mode not in {"path", "causal"}:
        raise ValueError("unknown causal focus mode")
    if not path_mask or len(path_mask) != len(condition_mask) or len(path_mask) != len(effect_mask):
        raise ValueError("causal focus mask capacity")
    if not any(float(value) > 0 for value in path_mask):
        raise ValueError("causal focus requires a path")
    if mode == "path":
        result = [1.0 if float(value) > 0 else 0.0 for value in path_mask]
    else:
        result = [
            1.0 if any(float(values[index]) > 0 for values in (path_mask, condition_mask, effect_mask)) else 0.0
            for index in range(len(path_mask))
        ]
    if not any(result):
        raise ValueError("causal focus is empty")
    return result


def focus_context_view(context: dict[str, Any], *, shuffled: bool = False, mode: str = "path") -> list[float]:
    prefix = "shuffled_" if shuffled else ""
    return causal_focus_mask(
        context[prefix + "path_mask"],
        context[prefix + "condition_mask"],
        context[prefix + "effect_mask"],
        mode=mode,
    )


__all__ = ["causal_focus_mask", "focus_context_view"]
