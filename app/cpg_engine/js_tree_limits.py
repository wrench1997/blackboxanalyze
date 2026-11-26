"""Bound recursive JavaScript AST consumers on untrusted browser source."""
from __future__ import annotations

import tree_sitter


MAX_JAVASCRIPT_AST_DEPTH = 128


def exceeds_javascript_ast_depth(root: tree_sitter.Node) -> bool:
    """Return whether named AST nesting exceeds the recursive-walker budget."""
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_JAVASCRIPT_AST_DEPTH:
            return True
        stack.extend((child, depth + 1) for child in node.named_children)
    return False
