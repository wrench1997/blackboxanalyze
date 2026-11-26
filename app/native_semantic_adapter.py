"""Source-aligned native-token adaptation, with the existing graph/output slots.

This module receives source/AST facts only. Labels, donor names and pair roles
belong to the evaluator. All source tokens and AST nodes must be represented;
capacity failures are explicit. This experiment is a short-program diagnostic.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import hashlib

import torch
from torch import nn

from app.aligned_source_graph import token_byte_ranges
from app.causal_binding_readout_ranker import CausalBindingReadoutRanker


def native_source_view(source, nodes, tokenizer, max_tokens=510):
    ids, starts, ends = token_byte_ranges(tokenizer, source)
    if len(ids) > max_tokens:
        raise ValueError("native source capacity exceeded; truncation is forbidden")
    ranges = []
    raw = source.encode("utf-8")
    for node in nodes:
        left, right = node["start_byte"], node["end_byte"]
        if not 0 <= left < right <= len(raw):
            raise ValueError("AST byte span outside source")
        if hashlib.sha256(raw[left:right]).hexdigest() != node["source_slice_sha256"]:
            raise ValueError("AST source slice hash mismatch")
        begin, end = bisect_right(ends, left), bisect_left(starts, right)
        if not 0 <= begin < end <= len(ids):
            raise ValueError("AST span has no native tokens")
        ranges.append([begin, end])
    return {"token_ids": ids, "node_token_ranges": ranges,
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "full_source_retained": True, "implicit_truncation": 0}


def pool_native_nodes(tokens, ranges):
    if tokens.ndim != 2 or not len(ranges):
        raise ValueError("expected native token states and nonempty AST spans")
    if any(not 0 <= a < b <= len(tokens) for a, b in ranges):
        raise ValueError("native AST pooling span outside capacity")
    # Explicit span means keep the frozen control numerically comparable;
    # adaptation gradients reach the original token states through every span.
    return torch.stack([tokens[a:b].mean(0) for a, b in ranges])


class NativeSemanticAdapter(nn.Module):
    def __init__(self, final_layer, *, seed, adapt_encoder=False):
        super().__init__()
        torch.manual_seed(seed)
        self.ranker = CausalBindingReadoutRanker(binding_edges=True,
                                               binding_mode="condition_effect")
        self.final_layer = final_layer
        for param in self.final_layer.parameters():
            param.requires_grad_(adapt_encoder)
        # Keep pretrained dropout disabled for the controlled FP32 experiment.
        # eval() does not disable autograd or parameter updates.
        self.final_layer.eval()

    def train(self, mode=True):
        super().train(mode)
        self.final_layer.eval()
        return self

    def encode_native(self, penultimate, ranges):
        if penultimate.ndim != 3 or penultimate.shape[0] != 1:
            raise ValueError("native microbatch must equal one")
        if not 2 < penultimate.shape[1] <= 512:
            raise ValueError("native pretrained context capacity")
        attention = penultimate.new_zeros((1, 1, 1, penultimate.shape[1]))
        hidden = self.final_layer(penultimate, attention_mask=attention)[0]
        return pool_native_nodes(hidden[0, 1:-1], ranges)

    def forward(self, encoded, graph, context):
        return self.ranker.forward_nodes(
            encoded, graph["node_types"], graph["own"], graph["positions"],
            graph["edges"], graph["features"], focus_mask=context["causal_focus_mask"],
            condition_mask=context["condition_mask"], effect_mask=context["effect_mask"],
            focus_mode="path_only")
