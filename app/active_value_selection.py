"""Source-bound active-write to returned-member joins for research candidates.

This module never reads source text, labels, payloads, or runtime state.  It
only joins already-attested occurrence coordinates and fails closed when the
coordinate contract is incomplete.
"""

from __future__ import annotations

from typing import Any


def active_value_selection_contexts(
    *,
    call_field_writes: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    method_returns: list[dict[str, Any]],
    member_reads: list[dict[str, Any]],
    occurrence_count: int,
) -> list[dict[str, Any]]:
    """Join each returned member read to its latest same-receiver prior write.

    A context is emitted only when a method-return call on a known receiver is
    directly used as the value of a member read, and a source-ordered field
    write to that same receiver precedes the call.  Unrelated receivers,
    overwritten writes, and unlinked reads are not cross-pooled.
    """
    def pos(value: Any) -> int:
        # The attested occurrence overlay assigns IDs in source-ordered AST
        # preorder.  This is a lexical-order candidate, not runtime chronology.
        if type(value) is not int or value < 0 or value >= occurrence_count:
            raise ValueError("source_occurrence_order_invalid")
        return value

    calls_by_id: dict[int, dict[str, Any]] = {}
    for call in calls:
        call_id = call.get("call")
        pos(call_id)
        if call_id in calls_by_id:
            raise ValueError("duplicate_method_call_occurrence")
        calls_by_id[call_id] = call

    returned_call_ids = {row.get("call") for row in method_returns}
    for call_id in returned_call_ids:
        pos(call_id)

    reads_by_value: dict[int, list[int]] = {}
    for read in member_reads:
        read_id = read.get("read")
        pos(read_id)
        receiver_id = read.get("receiver")
        pos(receiver_id)
        value_id = read.get("value")
        if value_id is not None:
            pos(value_id)
            reads_by_value.setdefault(value_id, []).append(read_id)

    writes_by_receiver: dict[int, list[dict[str, Any]]] = {}
    for write in call_field_writes:
        call_id = write.get("call")
        assignment_id = write.get("assignment")
        pos(call_id)
        pos(assignment_id)
        receiver_id = write.get("receiver_binding_declaration")
        if receiver_id is None:
            continue
        pos(receiver_id)
        writes_by_receiver.setdefault(receiver_id, []).append(write)

    contexts: list[dict[str, Any]] = []
    for call_id in sorted(returned_call_ids, key=pos):
        call = calls_by_id.get(call_id)
        if call is None:
            continue
        receiver_id = call.get("receiver_binding_declaration")
        if receiver_id is None:
            continue
        pos(receiver_id)
        read_ids = reads_by_value.get(call_id, [])
        if not read_ids:
            continue
        call_pos = pos(call_id)
        eligible = [
            write
            for write in writes_by_receiver.get(receiver_id, [])
            if pos(write["call"]) <= call_pos
        ]
        if not eligible:
            continue
        selected = max(
            eligible,
            key=lambda write: (pos(write["call"]), pos(write["assignment"])),
        )
        contexts.append(
            {
                "receiver_binding_declaration": receiver_id,
                "consumer_call": call_id,
                "write_call": selected["call"],
                "write_assignment": selected["assignment"],
                "read_occurrences": sorted(set(read_ids), key=pos),
            }
        )
    return contexts
