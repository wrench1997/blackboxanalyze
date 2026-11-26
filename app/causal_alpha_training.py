"""Closed-source name views and loss on an existing representation.

Name generation receives only source text and a pre-registered view key. Risk
labels and evaluator metadata are not inputs to source transformation.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from app.pg487_caller_views import caller, rename_locals, restore_names, walk

NAME_PREFIXES = {
    "train_blue": "argBlue", "train_green": "slotGreen",
    "train_amber": "nodeAmber", "train_indigo": "localIndigo",
    "name_short": "q", "name_long": "unseenWorkingReference",
}
TRAIN_NAMES = tuple(k for k in NAME_PREFIXES if k.startswith("train_"))
EVAL_NAMES = ("name_short", "name_long")


def rename_training_view(source, view):
    if view not in NAME_PREFIXES:
        raise ValueError("unregistered name view")
    # Reuse the checked lexical whitelist and exact per-binding edit spans;
    # do not rewrite matching strings, property names or helper parameters.
    _, template = rename_locals(source, canonical=True)
    lexical, _ = caller(source)
    reserved = {lexical.text(n) for n in walk(lexical.tree.root_node)
                if n.type in {"identifier", "property_identifier"}}
    mapping = {r["replacement"]: NAME_PREFIXES[view] + r["replacement"][5:]
               for r in template}
    if len(set(mapping.values())) != len(mapping) or set(mapping.values()) & reserved:
        raise ValueError("new local name could capture an existing identifier")
    raw, chunks, records, cursor, length = source.encode(), [], [], 0, 0
    for record in template:
        start, end = record["original_start"], record["original_end"]
        chunks.append(raw[cursor:start])
        length += start - cursor
        replacement = mapping[record["replacement"]]
        encoded = replacement.encode()
        chunks.append(encoded)
        records.append(dict(original_start=start, original_end=end,
                            new_start=length, new_end=length + len(encoded),
                            original=raw[start:end].decode(), replacement=replacement))
        length += len(encoded)
        cursor = end
    chunks.append(raw[cursor:])
    transformed = b"".join(chunks).decode()
    if restore_names(transformed, records) != source:
        raise ValueError("name byte map failed roundtrip")
    return transformed, records


def topology_signature(program):
    view = program["view"]
    return dict(node_types=view["node_types"], own_mask=view["own_mask"],
                edges=sorted(tuple(e) for e in view["edges"]), features=program["features"])


def representation_losses(original, renamed):
    if original.ndim != 2 or original.shape[0] != 2 or original.shape != renamed.shape:
        raise ValueError("expected equal two-member representation pairs")
    if not torch.isfinite(original).all() or not torch.isfinite(renamed).all():
        raise ValueError("nonfinite representation")
    a, b = F.normalize(original, dim=-1), F.normalize(renamed, dim=-1)
    separation = torch.relu((a[0] * a[1]).sum() - .5)
    consistency = (1. - (a * b).sum(-1)).mean()
    return separation, consistency
