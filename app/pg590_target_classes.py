"""PG-590 target class space v5: append the declared slot values to the head contract.

The problem
-----------
``slot_classes`` in the Model A checkpoint was built by ``_slot_values_from_rows``, i.e.
from the *training rows only*.  That is a deliberate anti-leakage choice, but it has a
consequence nobody recorded: a value that the ontology declares but the training cohort
never emitted has **no class**, so a row carrying it cannot be supervised at all.  In the
R3b cohort that silently removed the whole ``encoding_ref`` slot (18/18 rows carried
``form_urlencode``, the checkpoint only knew ``form_urlencoded``).

Two-directional inconsistency, and only one direction may be fixed by shrinking
------------------------------------------------------------------------------
Comparing the checkpoint against ``TARGET_ALLOWED`` shows both directions:

* 78 declared values are absent from the head (``form_urlencode``,
  ``transport_ref=none``, ``payload_shape_ref=xml_text_marker``, ...);
* 43 values are present in the head but **not** declared (``transport_ref=dom_form``,
  ``field_role_ref=dom_input``, ``ask_reason=missing_filter_class`` and 13 more
  ``missing_*`` reasons, ``probe_variant_ref=fresh_replay``, ...).

The second group is real: collectors emit those values.  ``TARGET_ALLOWED`` is the stale
side, not the head.  So this migration is strictly **append-only**: existing classes keep
their exact index and the undeclared-but-present values are kept and reported, never
removed.  Rebuilding from ``TARGET_ALLOWED`` would delete 43 classes the collectors
actually use, which is why that tempting one-liner is not what this module does.

What has to grow with it
------------------------
``ComposedRuleIRModel`` sizes ``previous_value_embedding`` as
``max(len(classes) for classes in slot_classes.values()) + 1``, because the teacher-forced
composition path feeds ``labels[:, i] + 1`` into it.  Growing the class space without
growing that embedding would index out of range.  Both ``slot_heads`` and
``slot_aux_heads`` also need one extra output row per new class.

Every one of those grows append-only: old rows are copied bitwise and the new rows keep the
module's default initialisation, so the migration is behaviour-preserving for old classes
and the new classes are explicitly **untrained** until a separate training stage.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .pg331_source_row import TARGET_ALLOWED

SCHEMA = "bba-pg590-target-class-space-v5"
TARGET_CLASS_SPACE = "v5_declared_union_append_only"

# ``safe_to_send`` is a boolean slot, so it has no ``TARGET_ALLOWED`` entry.  Its
# checkpoint class list is the mixed ``['1', 'false']`` form.  That inconsistency is a
# real defect, but this migration must not renumber existing classes, so the declaration
# is recorded exactly as the checkpoint already expresses it.
EXPLICIT_DECLARED = {
    "safe_to_send": ("1", "false"),
}

# Head tensors whose output dimension tracks the class count.  ``axis_early_heads``
# uses a different key layout (``axis_early_heads.heads.<slot>``) than the two main
# heads, and forgetting it silently leaves the early slots mis-sized.
GROWABLE_HEAD_TEMPLATES = (
    "slot_heads.{slot}.{suffix}",
    "slot_aux_heads.{slot}.{suffix}",
    "axis_early_heads.heads.{slot}.{suffix}",
)
GROWABLE_SLOT_PREFIXES = ("slot_heads.", "slot_aux_heads.", "axis_early_heads.",
                          "previous_value_embedding.")


def declared_values(slot: str) -> tuple[str, ...]:
    """Every value the ontology declares for ``slot``, deterministically ordered."""
    if slot in TARGET_ALLOWED:
        return tuple(sorted(TARGET_ALLOWED[slot]))
    if slot in EXPLICIT_DECLARED:
        return tuple(EXPLICIT_DECLARED[slot])
    return ()


def extend_slot_classes(
    existing: Mapping[str, Mapping[str, int]],
    slots: Sequence[str],
) -> dict[str, Any]:
    """Append declared-but-missing values after the existing classes.

    Existing indices are preserved exactly, which is what makes the head growth
    append-only: class ``k`` of an old checkpoint is still class ``k``.
    """
    new_classes: dict[str, dict[str, int]] = {}
    appended: dict[str, list[str]] = {}
    undeclared: dict[str, list[str]] = {}
    declared_absent: dict[str, list[str]] = {}

    for slot in slots:
        current = dict(existing.get(slot) or {})
        if sorted(current.values()) != list(range(len(current))):
            raise ValueError(f"existing_slot_classes_not_dense:{slot}")
        declared = set(declared_values(slot))
        missing = sorted(declared - set(current))
        if missing:
            next_index = len(current)
            for offset, value in enumerate(missing):
                current[value] = next_index + offset
            appended[slot] = missing
        present_undeclared = sorted(set(current) - declared) if declared else []
        if present_undeclared:
            undeclared[slot] = present_undeclared
        if declared:
            absent = sorted(declared - set(current))
            if absent:
                declared_absent[slot] = absent
        new_classes[slot] = current

    return {
        "schema": SCHEMA,
        "target_class_space": TARGET_CLASS_SPACE,
        "slot_classes": new_classes,
        "appended": appended,
        "appended_count": sum(len(values) for values in appended.values()),
        "undeclared_but_present": undeclared,
        "undeclared_but_present_count": sum(len(values) for values in undeclared.values()),
        "declared_but_still_absent": declared_absent,
        "previous_max_classes": max((len(classes) for classes in existing.values()), default=0),
        "new_max_classes": max((len(classes) for classes in new_classes.values()), default=0),
    }


def class_space_audit(
    existing: Mapping[str, Mapping[str, int]],
    extended: Mapping[str, Mapping[str, int]],
    slots: Sequence[str],
) -> dict[str, Any]:
    """Recompute the append-only invariants from two class maps."""
    index_drift: dict[str, list[str]] = {}
    lost_values: dict[str, list[str]] = {}
    for slot in slots:
        old = existing.get(slot) or {}
        new = extended.get(slot) or {}
        drifted = sorted(value for value, index in old.items() if new.get(value) != index)
        if drifted:
            index_drift[slot] = drifted
        lost = sorted(set(old) - set(new))
        if lost:
            lost_values[slot] = lost
    previous_size = max((len(classes) for classes in existing.values()), default=0) + 1
    new_size = max((len(classes) for classes in extended.values()), default=0) + 1
    return {
        "existing_index_preserved": not index_drift,
        "index_drift": index_drift,
        "no_class_removed": not lost_values,
        "lost_values": lost_values,
        "previous_value_embedding_rows": previous_size,
        "required_previous_value_embedding_rows": new_size,
        "previous_value_embedding_must_grow": new_size > previous_size,
        "class_counts": {slot: len(extended.get(slot) or {}) for slot in slots},
    }


def grown_head_keys(
    state: Mapping[str, Any],
    extended: Mapping[str, Mapping[str, int]],
    slots: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Which tensors must be grown, and to what shape, before loading can succeed."""
    import torch

    plan: dict[str, dict[str, Any]] = {}
    for slot in slots:
        rows = len(extended.get(slot) or {})
        for template in GROWABLE_HEAD_TEMPLATES:
            for suffix in ("weight", "bias"):
                key = template.format(slot=slot, suffix=suffix)
                old = state.get(key)
                if not torch.is_tensor(old):
                    continue
                old_rows = old.shape[0]
                if rows == old_rows:
                    continue
                plan[key] = {
                    "old_rows": int(old_rows),
                    "new_rows": int(rows),
                    "append_only": rows > old_rows,
                    "old_rows_shape": list(old.shape),
                    "new_rows_shape": [int(rows), *[int(dim) for dim in old.shape[1:]]],
                }
    embedding_key = "previous_value_embedding.weight"
    old_embedding = state.get(embedding_key)
    if torch.is_tensor(old_embedding):
        required = max((len(classes) for classes in extended.values()), default=0) + 1
        if required != int(old_embedding.shape[0]):
            plan[embedding_key] = {
                "old_rows": int(old_embedding.shape[0]),
                "new_rows": int(required),
                "append_only": required > int(old_embedding.shape[0]),
                "old_rows_shape": list(old_embedding.shape),
                "new_rows_shape": [int(required), *[int(dim) for dim in old_embedding.shape[1:]]],
            }
    return plan
