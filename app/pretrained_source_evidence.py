"""PG485: source-compatible BPE evidence selected by frozen lexical CPG.

The graph remains external, granular and hash-bound. No evaluator metadata is
accepted. Complete owner functions and resolved helper bodies are retained;
closure declarations are source excerpts with exact offsets, not fabricated
standalone programs. Comments are explicitly excluded from model input.
"""
from __future__ import annotations

import hashlib
import json

from app.logic_region_projection import project_regions, pages, FUNCTION_TYPES, field
from app.js_lexical_dependencies import DependencyGraph, key
from app.cpg_engine.ast_dataflow import NodeType


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def comment_ranges(tree):
    found = []; stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type in {'comment', 'hash_bang_line'}:
            found.append((node.start_byte, node.end_byte))
        else:
            stack.extend(node.children)
    return sorted(found)


def code_excerpt(raw, start, end, comments):
    """Retained bytes are exact. Removed comments become explicit whitespace."""
    if not 0 <= start < end <= len(raw):
        raise ValueError('invalid source interval')
    chunks = []; cursor = start; removed = 0
    for left, right in comments:
        if right <= start or left >= end:
            continue
        if not start <= left < right <= end:
            raise ValueError('source interval cuts through comment')
        chunks.append(raw[cursor:left]); chunks.append(b' ')
        removed += right-left; cursor = right
    chunks.append(raw[cursor:end])
    return b''.join(chunks).decode('utf8'), removed


def maximal_ranges(intervals):
    """Remove contained intervals only; never manufacture a gap-spanning slice."""
    result = []
    for start, end in sorted(set(intervals), key=lambda r: (r[0], -r[1])):
        if result and result[-1][0] <= start and end <= result[-1][1]:
            continue
        if result and start < result[-1][1]:
            raise ValueError('crossing AST source intervals')
        result.append((start, end))
    return result


def closure_statement(node):
    ast = node.ast_node
    if ast is None:
        raise ValueError('graph fact without source AST')
    if ast.type == 'variable_declarator' and ast.parent is not None:
        return ast.parent
    if node.node_type == NodeType.GUARD_COND:
        return field(ast, 'condition') or ast
    # Full actual source syntax is allowed here; unlike the old tokenizer this
    # does not replace literals, templates, or function values by placeholders.
    return ast


def source_regions(source, *, file_path='', max_nodes=20000):
    candidates, _ = project_regions(source, file_path=file_path)
    dep = DependencyGraph(source, file_path)
    raw = source.encode('utf8'); comments = comment_ranges(dep.lexical.tree)
    output = []
    for region in candidates:
        own = set(region.own_node_ids)
        included = dep.closure(own, max_nodes=max_nodes)
        own_owners = {dep.owners[i] for i in own}
        for owner in own_owners:
            included.update(dep.by_owner.get(owner, ()))
        included = dep.closure(included, max_nodes=max_nodes)
        owner_functions = {owner for owner in own_owners if owner in dep.lexical.functions}
        helper_functions = {key(dep.nodes[i].ast_node) for i in included
                            if dep.nodes[i].node_type == NodeType.FUNCTION_DEF}
        function_keys = owner_functions | helper_functions
        ranges = [(fn[0], fn[1]) for fn in function_keys]
        for node_id in included:
            node = dep.nodes[node_id]
            if any(a <= node.start_byte and node.end_byte <= b for a, b in ranges):
                continue
            ast = closure_statement(node)
            if ast.start_byte < ast.end_byte:
                ranges.append((ast.start_byte, ast.end_byte))
        ranges = maximal_ranges(ranges)
        if not ranges:
            raise ValueError('empty source evidence')
        fragments = []
        for start, end in ranges:
            text, excluded_bytes = code_excerpt(raw, start, end, comments)
            # Own membership comes from parser nodes, never a root annotation.
            is_own = any(start <= dep.nodes[i].start_byte < end for i in own)
            fragments.append(dict(start_byte=start, end_byte=end, own=is_own, text=text,
                                  code_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                  source_slice_sha256=hashlib.sha256(raw[start:end]).hexdigest(),
                                  comment_bytes_excluded=excluded_bytes))
        covered = sum(any(a <= dep.nodes[i].start_byte and dep.nodes[i].end_byte <= b for a, b in ranges)
                      for i in included)
        if covered != len(included):
            raise ValueError('selected graph source span not fully covered')
        output.append(dict(region_id=region.region_id, scope=region.scope, fragments=fragments,
                           evidence_nodes=len(included), covered_nodes=covered,
                           unknown_dependencies=sum(len(dep.unknown.get(i, ())) for i in included),
                           own_owner_count=len(own_owners), dependency_node_ids=sorted(included)))
    if [r['region_id'] for r in output] != [r.region_id for r in candidates]:
        raise ValueError('candidate selection changed')
    return output


class PageRegistry:
    """Exact token-array de-duplication, not trainable page-ID embeddings."""
    def __init__(self, tokenizer, *, max_pages=512, page_tokens=510, overlap=64):
        self.tokenizer = tokenizer
        self.max_pages = max_pages
        self.page_tokens = page_tokens
        self.overlap = overlap
        self.pages = []
        self.lookup = {}

    def encode(self, fragments, features):
        refs = []; own = []; lengths = []; positions = []; token_count = 0
        for fragment in fragments:
            ids = self.tokenizer.encode(fragment['text'], add_special_tokens=False, truncation=False)
            if not ids or self.tokenizer.unk_token_id in ids:
                raise ValueError('empty/OOV source BPE')
            if self.tokenizer.decode(ids, clean_up_tokenization_spaces=False) != fragment['text']:
                raise ValueError('source BPE is not byte-faithful')
            blocks = pages(ids, self.page_tokens, self.overlap)
            rebuilt = []
            for index, block in enumerate(blocks):
                start = index*(self.page_tokens-self.overlap)
                rebuilt.extend(block[max(0, len(rebuilt)-start):])
                complete = [self.tokenizer.bos_token_id, *block, self.tokenizer.eos_token_id]
                identity = tuple(complete)
                if identity not in self.lookup:
                    self.lookup[identity] = len(self.pages)
                    self.pages.append(complete)
                refs.append(self.lookup[identity]); own.append(float(fragment['own']))
                lengths.append(len(block)); positions.append(token_count+start)
            if rebuilt != ids:
                raise ValueError('BPE page coverage lost source tokens')
            token_count += len(ids)
        if len(refs) > self.max_pages:
            raise ValueError(f'explicit source page capacity exceeded ({len(refs)}); no truncation')
        if not any(own):
            raise ValueError('candidate has no source-owned query page')
        return dict(page_ids=refs, own_mask=own, page_lengths=lengths, positions=positions,
                    features=list(features), token_count=token_count)

