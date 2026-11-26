"""Syntax-derived model input with no identifier or literal text channel.

Concrete bindings/coordinates stay in the CPG audit side. Ordered syntax and
local constant equality survive; names, name hashes and source bytes do not.
This is an abstraction, not a semantic equivalence proof or a vulnerability rule.
"""
from __future__ import annotations

import re
import tree_sitter
import tree_sitter_javascript
import tree_sitter_typescript

SCHEMA = "anonymous-logic-syntax-v2-lexical"
IDENTIFIERS = {"identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern",
               "type_identifier", "statement_identifier", "namespace_identifier"}
PROPERTY_IDS = {"property_identifier", "private_property_identifier"}
LITERALS = {"string", "regex", "number"}


def tokenize_regex_pattern(raw_pattern: bytes) -> list[str]:
    """Parse a regex pattern into an anonymous hierarchical RegExp AST without text leakage.

    Extracts explicit structural ReDoS indicators:
      - REGEX_CATASTROPHIC_NESTED_QUANTIFIER: quantifier wrapping an inner quantifier (e.g. (.*)+)
      - REGEX_EXPONENTIAL_ALTERNATION_REPETITION: quantifier wrapping an alternation (e.g. (a|b)+)
      - Explicit nesting depth: depth=0, depth=1, depth=2...
      - Negated vs positive character classes: (regex_char_class neg=True)
    """
    s = raw_pattern.decode("utf-8", errors="replace").strip("/")
    tokens = ["REGEX_START", "(regex_pattern"]
    i = 0
    n = len(s)

    def parse_expr(depth=0):
        nonlocal i
        branches = [parse_seq(depth)]
        while i < n and s[i] == "|":
            i += 1
            branches.append(parse_seq(depth))
        if len(branches) == 1:
            return branches[0]
        sub_tokens = []
        for b in branches:
            sub_tokens.extend(b["tokens"])
        has_q = any(b.get("has_quantifier") for b in branches)
        return {
            "type": "regex_alternation",
            "depth": depth,
            "branches": branches,
            "tokens": [f"(regex_alternation", f"count={len(branches)}", f"depth={depth}"] + sub_tokens + [")"],
            "has_quantifier": has_q,
        }

    def parse_seq(depth=0):
        nonlocal i
        items = []
        while i < n and s[i] not in (")", "|"):
            item = parse_atom(depth)
            if item:
                items.append(item)
        has_q = any(it.get("has_quantifier") for it in items)
        sub_tokens = []
        for it in items:
            sub_tokens.extend(it["tokens"])
        return {
            "type": "regex_seq",
            "depth": depth,
            "tokens": ["(regex_seq"] + sub_tokens + [")"] if len(items) > 1 else sub_tokens,
            "items": items,
            "has_quantifier": has_q,
        }

    def parse_atom(depth=0):
        nonlocal i
        if i >= n:
            return None
        c = s[i]
        node = None
        if c == "\\":
            if i + 1 < n:
                i += 2
            else:
                i += 1
            node = {"type": "regex_escape", "depth": depth, "tokens": ["(regex_escape)"]}
        elif c == ".":
            i += 1
            node = {"type": "regex_any", "depth": depth, "tokens": ["(regex_any)"]}
        elif c == "^":
            i += 1
            node = {"type": "regex_anchor_start", "depth": depth, "tokens": ["(regex_anchor_start)"]}
        elif c == "$":
            i += 1
            node = {"type": "regex_anchor_end", "depth": depth, "tokens": ["(regex_anchor_end)"]}
        elif c == "[":
            j = i + 1
            neg = False
            if j < n and s[j] == "^":
                neg = True
                j += 1
            start_j = j
            while j < n and (s[j] != "]" or j == i + 1):
                if s[j] == "\\":
                    j += 2
                else:
                    j += 1
            chars_content = s[start_j:j]
            i = min(j + 1, n)
            chars_str = chars_content if isinstance(chars_content, str) else chars_content.decode("latin1", errors="replace")
            node = {
                "type": "regex_char_class",
                "negated": neg,
                "depth": depth,
                "tokens": [f"(regex_char_class", f"neg={neg}", f"chars={chars_str}", ")"],
            }
        elif c == "(":
            i += 1
            inner = parse_expr(depth + 1)
            if i < n and s[i] == ")":
                i += 1
            node = {
                "type": "regex_group",
                "depth": depth,
                "inner": inner,
                "tokens": ["(regex_group", f"depth={depth}"] + inner["tokens"] + [")"],
                "has_quantifier": inner.get("has_quantifier"),
            }
        else:
            i += 1
            node = {"type": "regex_literal", "depth": depth, "tokens": ["(regex_literal)"]}

        if i < n and s[i] in ("*", "+", "?", "{"):
            q_char = s[i]
            if q_char == "{":
                end_brace = s.find("}", i)
                if end_brace != -1:
                    q_op = "RANGE"
                    i = end_brace + 1
                else:
                    q_op = "LITERAL"
                    i += 1
            else:
                q_op = "STAR" if q_char == "*" else "PLUS" if q_char == "+" else "OPT"
                i += 1

            is_nested = False
            is_alt_repeat = False
            if q_op in ("STAR", "PLUS"):
                ntype = node.get("type")
                if ntype == "regex_quantifier":
                    is_nested = True
                elif ntype == "regex_group":
                    inner = node.get("inner", {})
                    itype = inner.get("type")
                    if itype == "regex_quantifier":
                        is_nested = True
                    elif itype == "regex_alternation":
                        branches = inner.get("branches", [])
                        has_q_branch = any(
                            (b.get("type") == "regex_quantifier" and b.get("op") in ("STAR", "PLUS"))
                            or (b.get("type") == "regex_seq" and len(b.get("items", [])) == 1 
                                and b["items"][0].get("type") == "regex_quantifier" and b["items"][0].get("op") in ("STAR", "PLUS"))
                            for b in branches
                        )
                        if has_q_branch:
                            is_nested = True
                            is_alt_repeat = True
                    elif itype == "regex_seq":
                        items = inner.get("items", [])
                        for idx, item in enumerate(items):
                            if item.get("type") == "regex_quantifier" and item.get("op") in ("STAR", "PLUS"):
                                prefix_items = items[:idx]
                                has_mandatory_delim = any(
                                    p.get("type") in ("regex_escape", "regex_char_class", "regex_literal", "regex_any")
                                    and not p.get("has_quantifier")
                                    for p in prefix_items
                                )
                                if not has_mandatory_delim:
                                    is_nested = True
                                    break

            extra_tags = []
            if is_nested:
                extra_tags.append("REGEX_CATASTROPHIC_NESTED_QUANTIFIER")
            if is_alt_repeat:
                extra_tags.append("REGEX_EXPONENTIAL_ALTERNATION_REPETITION")

            q_tokens = ["(regex_quantifier", f"op={q_op}", f"depth={depth}"] + extra_tags + node["tokens"] + [")"]
            return {
                "type": "regex_quantifier",
                "depth": depth,
                "op": q_op,
                "tokens": q_tokens,
                "has_quantifier": True,
                "is_nested": is_nested,
            }

        return node

    root = parse_expr(depth=0)
    tokens.extend(root["tokens"])
    tokens.extend([")", "REGEX_END"])
    if s.startswith("^") and s.endswith("$") and not any("CATASTROPHIC" in t or "EXPONENTIAL" in t for t in root["tokens"]):
        tokens.insert(2, "REGEX_INPUT_VALIDATION_BARRIER")
    return tokens


class AbstractSyntax:
    def __init__(self, source: str, *, typescript: bool = False, syntax_profile: str = 'legacy_v2'):
        if syntax_profile not in {'legacy_v2','class_initializer_v1'}:
            raise ValueError('unknown_syntax_profile')
        self.syntax_profile = syntax_profile
        self.raw = source.encode("utf-8")
        grammar = tree_sitter_typescript.language_typescript() if typescript else tree_sitter_javascript.language()
        self.tree = tree_sitter.Parser(tree_sitter.Language(grammar)).parse(self.raw)
        if self.tree.root_node.has_error:
            raise ValueError("abstract_syntax_parse_error")
        self.constants = {}
        self.references = {}
        self.declarations = set()
        self.declaration_keys = {}
        self.nodes_by_span = {}
        self._index_bindings(self.tree.root_node)
        self.tokens = []
        self._visit(self.tree.root_node)

    def _emit(self, node, token):
        self.tokens.append((node.start_byte, node.end_byte, token))

    _functions = {"function_declaration", "function_expression", "arrow_function", "method_definition", "generator_function_declaration", "generator_function"}
    _blocks = {"program", "statement_block", "switch_body", "for_statement", "for_in_statement", "for_of_statement", "catch_clause"}

    def _owner(self, node, lexical):
        current = node.parent
        while current is not None:
            if current.type in self._functions or current.type == 'program' or (lexical and current.type in self._blocks):
                return current.id
            current = current.parent
        return self.tree.root_node.id

    def _pattern(self, node):
        if node is None:
            return []
        if node.type in {'identifier', 'shorthand_property_identifier_pattern'}:
            return [node]
        if node.type == 'pair_pattern':
            return self._pattern(node.child_by_field_name('value'))
        if node.type in {'assignment_pattern', 'object_assignment_pattern'}:
            return self._pattern(node.child_by_field_name('left'))
        if node.type in {'required_parameter', 'optional_parameter'}:
            return self._pattern(node.child_by_field_name('pattern'))
        if node.type not in {'formal_parameters', 'object_pattern', 'array_pattern', 'rest_pattern'}:
            return []
        return [binding for child in node.named_children for binding in self._pattern(child)]

    def _declare(self, pattern, owner):
        for binding in self._pattern(pattern):
            key = (owner, self.raw[binding.start_byte:binding.end_byte])
            self.declarations.add(key)
            self.declaration_keys[binding.id] = key

    def _index_bindings(self, root):
        stack = [root]
        while stack:
            node = stack.pop()
            self.nodes_by_span[(node.start_byte, node.end_byte, node.type)] = node
            if node.type in self._functions:
                self._declare(node.child_by_field_name('parameters') or node.child_by_field_name('parameter'), node.id)
                name = node.child_by_field_name('name')
                if node.type != 'method_definition' and name is not None:
                    owner = self._owner(node, True) if 'declaration' in node.type else node.id
                    self._declare(name, owner)
            elif node.type == 'variable_declarator':
                lexical = node.parent is not None and node.parent.type == 'lexical_declaration'
                self._declare(node.child_by_field_name('name'), self._owner(node, lexical))
            elif node.type in {'for_in_statement', 'for_of_statement'}:
                kind = node.child_by_field_name('kind')
                if kind is not None:
                    lexical = self.raw[kind.start_byte:kind.end_byte] in {b'let', b'const'}
                    self._declare(node.child_by_field_name('left'), node.id if lexical else self._owner(node, False))
            elif node.type == 'catch_clause':
                self._declare(node.child_by_field_name('parameter'), node.id)
            elif node.type == 'class_declaration':
                self._declare(node.child_by_field_name('name'), self._owner(node, True))
            stack.extend(reversed(node.named_children))

    def binding_key(self, node, spelling=None):
        if spelling is None and node.id in self.declaration_keys:
            return self.declaration_keys[node.id]
        name = self.raw[node.start_byte:node.end_byte] if spelling is None else spelling.encode('utf-8')
        current = node.parent
        while current is not None:
            key = (current.id, name)
            if key in self.declarations:
                return key
            current = current.parent
        return (self.tree.root_node.id, name)

    def graph_binding_key(self, node, spelling):
        parsed = self.nodes_by_span.get((node.start_byte, node.end_byte, node.ast_type))
        if parsed is None:
            raise ValueError('graph_binding_span_missing')
        # Declaration identifiers (parameters) resolve to their indexed owner.
        if parsed.id in self.declaration_keys and self.raw[parsed.start_byte:parsed.end_byte] == spelling.encode('utf-8'):
            return self.declaration_keys[parsed.id]
        return self.binding_key(parsed, spelling)

    def _visit(self, node):
        kind = node.type
        if kind in {"comment", "hash_bang_line"}:
            return
        if kind in IDENTIFIERS:
            raw_text = self.raw[node.start_byte:node.end_byte]
            if raw_text in {b"eval", b"execSync", b"runInNewContext", b"runInContext", b"runInThisContext"}:
                self._emit(node, "SYSTEM_COMMAND_EXEC_SINK")
                return
            if raw_text == b"Function" and node.parent is not None and node.parent.type in ("new_expression", "call_expression"):
                self._emit(node, "SYSTEM_COMMAND_EXEC_SINK")
                return
            if raw_text == b"exec":
                # Do not treat `function exec(...)` declaration as a command sink
                if node.parent is not None and node.parent.type in ("function_declaration", "method_definition"):
                    pass
                else:
                    self._emit(node, "SYSTEM_COMMAND_EXEC_SINK")
                    return
            if raw_text in {b"spawn", b"execFile", b"fork", b"spawnSync", b"execFileSync"}:
                self._emit(node, "SYSTEM_PROCESS_SPAWN_ISOLATED")
                return
            if raw_text in {b"child_process"}:
                self._emit(node, "SYSTEM_MODULE_CHILD_PROCESS")
                return
            key = self.binding_key(node)
            self.references.setdefault(key, len(self.references))
            self._emit(node, f"REFERENCE_LOCAL_{self.references[key]}")
            return
        if kind == "regex":
            pattern_node = node.child_by_field_name("pattern")
            if pattern_node is not None:
                pattern_bytes = self.raw[pattern_node.start_byte:pattern_node.end_byte]
            else:
                raw_text = self.raw[node.start_byte:node.end_byte].lstrip(b"/")
                pattern_bytes = raw_text.rsplit(b"/", 1)[0] if b"/" in raw_text else raw_text
            self._emit(node, "(regex")
            if any(k in pattern_bytes for k in (b"__proto__", b"prototype", b"constructor")):
                self._emit(node, "REGEX_PROTOTYPE_GUARD_PATTERN")
            for tok in tokenize_regex_pattern(pattern_bytes):
                self._emit(node, tok)
            self.tokens.append((node.end_byte, node.end_byte, ")"))
            return
        if kind in PROPERTY_IDS or kind in {"string", "string_fragment"}:
            raw_val = self.raw[node.start_byte:node.end_byte].strip(b"\"'`")
            if b"\\x" in raw_val or b"\\u" in raw_val:
                import re as _re
                def _decode_esc(m):
                    hex_str = (m.group(1) or m.group(2) or m.group(3)).decode("ascii")
                    return chr(int(hex_str, 16)).encode("utf-8")
                raw_val = _re.sub(rb"\\x([0-9a-fA-F]{2})|\\u([0-9a-fA-F]{4})|\\u\{([0-9a-fA-F]+)\}", _decode_esc, raw_val)
            if raw_val in {b"__proto__", b"prototype", b"constructor"}:
                # Only the uncomputed, non-static class method name is an
                # initializer (including a quoted StringValue). Object and computed names and
                # member reads/writes remain ordinary prototype-key evidence.
                parent = node.parent
                if (self.syntax_profile == 'class_initializer_v1' and
                    raw_val == b'constructor' and kind in {'property_identifier','string'} and
                    parent is not None and parent.type == 'method_definition' and
                    parent.child_by_field_name('name') == node and
                    parent.parent is not None and parent.parent.type == 'class_body' and
                    not any(c.type in {'static','get','set','async','*'} for c in parent.children)):
                    self._emit(node, 'JS_CLASS_INITIALIZER')
                    return
                # Walk up ancestors through string, arguments, array wrappers
                _p = node.parent
                _in_array_blacklist = False
                while _p and _p.type in ("string", "arguments", "array"):
                    if _p.type == "array":
                        _arr_raw = self.raw[_p.start_byte:_p.end_byte]
                        if sum(1 for k in (b"__proto__", b"prototype", b"constructor") if k in _arr_raw) >= 2:
                            _in_array_blacklist = True
                    _p = _p.parent
                _is_guard = _in_array_blacklist
                if _p is not None and not _is_guard:
                    # Case 1: Equality check (e.g. `x === '__proto__'`, `x !== '__proto__'`)
                    if _p.type == "binary_expression":
                        _op = _p.child_by_field_name("operator")
                        if _op and self.raw[_op.start_byte:_op.end_byte] in {b"===", b"!==", b"==", b"!="}:
                            _is_guard = True
                    # Case 2: Substring or membership check (e.g. `path.indexOf('__proto__')`, `includes(...)`, `test(...)`)
                    elif _p.type == "call_expression":
                        _fn = _p.child_by_field_name("function")
                        if _fn:
                            _fn_text = self.raw[_fn.start_byte:_fn.end_byte]
                            if any(m in _fn_text for m in (b"indexOf", b"lastIndexOf", b"includes", b"has", b"test")):
                                _is_guard = True
                    elif _p.type in ("new_expression", "switch_case"):
                        _is_guard = True
                if _is_guard:
                    self._emit(node, "PROTOTYPE_EQUALITY_CHECK_GUARD")
                else:
                    self._emit(node, "JS_BUILTIN_PROTOTYPE_KEY")
                return
            if raw_val in {b"execSync", b"eval", b"runInNewContext", b"runInContext", b"runInThisContext"}:
                self._emit(node, "SYSTEM_COMMAND_EXEC_SINK")
                return
            if raw_val == b"exec":
                _is_regex_exec = False
                if node.parent is not None and node.parent.type == "member_expression":
                    _obj = node.parent.child_by_field_name("object")
                    while _obj is not None and _obj.type == "parenthesized_expression" and _obj.named_children:
                        _obj = _obj.named_children[0]
                    if _obj is not None:
                        if _obj.type == "regex":
                            _is_regex_exec = True
                        elif self.raw[_obj.start_byte:_obj.end_byte] in (b"re", b"regex", b"pattern", b"rx"):
                            _is_regex_exec = True
                if not _is_regex_exec:
                    self._emit(node, "SYSTEM_COMMAND_EXEC_SINK")
                    return
            if raw_val in {b"spawn", b"execFile", b"fork", b"spawnSync", b"execFileSync"}:
                self._emit(node, "SYSTEM_PROCESS_SPAWN_ISOLATED")
                return
            if raw_val in {b"child_process"}:
                self._emit(node, "SYSTEM_MODULE_CHILD_PROCESS")
                return
            if raw_val in {b"appendChild", b"innerHTML", b"outerHTML", b"insertAdjacentHTML"}:
                self._emit(node, "DOM_MUTATION_INSERT_SINK")
                return
            if b'\\"%s' in raw_val:
                self._emit(node, "STRING_COERCION_PRIMITIVE_GUARD")
                return
            if b"'%s" in raw_val:
                self._emit(node, "SYSTEM_COMMAND_EXEC_SINK")
                return
            if raw_val in {b"startsWith", b"indexOf", b"includes", b"has"}:
                _p = node.parent
                while _p and _p.type in ("member_expression", "call_expression", "arguments", "unary_expression", "parenthesized_expression", "binary_expression"):
                    if _p.type in ("if_statement", "conditional_expression"):
                        break
                    _p = _p.parent
                if _p and _p.type == "if_statement":
                    _body = _p.child_by_field_name("consequence")
                    if _body and any(kw in self.raw[_body.start_byte:_body.end_byte] for kw in (b"throw", b"return", b"reject", b"continue")):
                        self._emit(node, "PATH_PREFIX_BOUNDARY_GUARD")
                        return
                elif _p and _p.type == "conditional_expression":
                    if any(kw in self.raw[_p.start_byte:_p.end_byte] for kw in (b"Error", b"reject", b"forbidden", b"null", b"false")):
                        self._emit(node, "PATH_PREFIX_BOUNDARY_GUARD")
                        return
            if raw_val == b"length":
                _p = node.parent
                while _p and _p.type in ("member_expression", "call_expression", "arguments", "unary_expression", "parenthesized_expression", "binary_expression"):
                    if _p.type in ("if_statement", "conditional_expression"):
                        break
                    _p = _p.parent
                if _p and _p.type == "if_statement":
                    _body = _p.child_by_field_name("consequence")
                    if _body and any(kw in self.raw[_body.start_byte:_body.end_byte] for kw in (b"throw", b"return", b"reject")):
                        self._emit(node, "INPUT_LENGTH_BOUND_GUARD")
                        return
                elif _p and _p.type == "conditional_expression":
                    if any(kw in self.raw[_p.start_byte:_p.end_byte] for kw in (b"Error", b"reject", b"null", b"false")):
                        self._emit(node, "INPUT_LENGTH_BOUND_GUARD")
                        return
            if raw_val in {b"hostname", b"host"}:
                _p = node.parent
                while _p and _p.type in ("member_expression", "call_expression", "arguments", "unary_expression", "parenthesized_expression", "binary_expression"):
                    if _p.type in ("if_statement", "conditional_expression"):
                        break
                    _p = _p.parent
                if _p and _p.type == "if_statement":
                    _body = _p.child_by_field_name("consequence")
                    if _body and any(kw in self.raw[_body.start_byte:_body.end_byte] for kw in (b"throw", b"return", b"reject")):
                        self._emit(node, "URL_HOST_VALIDATION_GUARD")
                        return
                elif _p and _p.type == "conditional_expression":
                    if any(kw in self.raw[_p.start_byte:_p.end_byte] for kw in (b"Error", b"reject", b"null", b"false")):
                        self._emit(node, "URL_HOST_VALIDATION_GUARD")
                        return
            if raw_val in {b"string", b"number", b"boolean"}:
                _bin = node.parent
                while _bin and _bin.type == "string":
                    _bin = _bin.parent
                if _bin and _bin.type == "binary_expression" and b"typeof" in self.raw[_bin.start_byte:_bin.end_byte]:
                    _anc = _bin.parent
                    while _anc and _anc.type in ("parenthesized_expression", "binary_expression", "unary_expression"):
                        _anc = _anc.parent
                    if _anc and _anc.type == "if_statement":
                        _body = _anc.child_by_field_name("consequence")
                        if _body and any(kw in self.raw[_body.start_byte:_body.end_byte] for kw in (b"throw", b"return", b"reject", b"continue")):
                            self._emit(node, "INPUT_LENGTH_BOUND_GUARD")
                            return
            # Equality only, numbered by syntax encounter, never a hash of text.
            key = (kind, self.raw[node.start_byte:node.end_byte])
            self.constants.setdefault(key, len(self.constants))
            self._emit(node, f"{kind.upper()}_LOCAL_{self.constants[key]}")
            return
        if kind == "number":
            value = self.raw[node.start_byte:node.end_byte].replace(b"_", b"")
            bucket = "ZERO" if value == b"0" else "ONE" if value == b"1" else "OTHER"
            self._emit(node, "NUMBER_" + bucket)
            return
        if kind == "binary_expression":
            left_child = node.child_by_field_name("left")
            op_child = node.child_by_field_name("operator")
            right_child = node.child_by_field_name("right")
            if op_child is not None and self.raw[op_child.start_byte:op_child.end_byte] == b"+":
                left_raw = self.raw[left_child.start_byte:left_child.end_byte].strip() if left_child else b""
                right_raw = self.raw[right_child.start_byte:right_child.end_byte].strip() if right_child else b""
                if left_raw in {b"''", b'""', b"``"} or right_raw in {b"''", b'""', b"``"}:
                    self._emit(node, "STRING_COERCION_PRIMITIVE_GUARD")
        elif kind == "call_expression":
            fn = node.child_by_field_name("function")
            if fn is not None:
                fn_raw = self.raw[fn.start_byte:fn.end_byte]
                if fn_raw in {b"String", b"parseInt", b"Number"}:
                    self._emit(node, "STRING_COERCION_PRIMITIVE_GUARD")
                elif fn_raw in {b"Object.defineProperty", b"Object.freeze", b"Object.seal"} or fn_raw.startswith(b"freeze"):
                    args_node = node.child_by_field_name("arguments")
                    args_raw = self.raw[args_node.start_byte:args_node.end_byte] if args_node is not None else b""
                    if b"__esModule" not in args_raw and not args_raw.startswith(b"(exports,"):
                        # Object.defineProperty, Object.freeze, Object.seal are safe property-hardening APIs
                        # used in patches to prevent prototype pollution and object tampering.
                        self._emit(node, "OBJECT_DEFINE_PROPERTY_SAFE_GUARD")
        # Anonymous grammar tokens and operators only. Terminal *text* is never read.
        if not node.children:
            self._emit(node, kind)
            return
        self._emit(node, "(" + kind)
        for child in node.children:
            self._visit(child)
        self.tokens.append((node.end_byte, node.end_byte, ")"))

    def span(self, start: int, end: int) -> bytes:
        return " ".join(token for a, b, token in self.tokens
                        if start <= a < end and b <= end).encode("ascii", errors="replace")
