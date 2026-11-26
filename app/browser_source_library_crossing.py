"""Cross-script location: follow a page's call into a web-visible library and find the write inside.

Why this module exists (measured 2026-11-03):

* `browser_source_flow` is **source-driven and single-script**.  Handed a library on its own it
  reports `no_local_path_observed` with zero paths, because a library has sinks but no sources --
  the tainted value arrives from the caller.
* The user's rule is that white-box should participate exactly when the library *is* a JS file the
  browser can see.  Our range serves `/lodash.js`, so it qualifies, and the single-script analyser's
  silence is a gap rather than an allowable boundary.

What this adds, and what it deliberately does not:

    page:  a recognised attacker-controlled value flows (through copies and literals) into an
           argument of `X.method(...)`, where `X` is not declared in the page;
    library: `method` resolves to a definition, and following that definition's own call graph --
           including functions passed *by reference*, which lodash does with `baseSet` -- reaches a
           computed write `object[key] = value`.

That yields a **location**, not a verdict.  Whether the write lands on `Object.prototype` depends on
the runtime value of the path string, which static analysis cannot see; `locate()` says so in its
own result instead of implying more.
"""
from __future__ import annotations

import tree_sitter_javascript as tsjs
from tree_sitter import Language, Parser

from .browser_source_flow import _source_category

_PARSER = Parser(Language(tsjs.language()))
MAX_DEPTH = 6


def _walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _text(node, raw: bytes) -> str:
    return raw[node.start_byte:node.end_byte].decode('utf-8', 'replace')


def _declared(root, raw: bytes) -> set[str]:
    """Names this script itself binds.  Only declarations count: treating every identifier
    occurrence as a binding made `_` look local and silently skipped the very call under test."""
    names: set[str] = set()
    for node in _walk(root):
        if node.type == 'variable_declarator':
            name = node.child_by_field_name('name')
            if name is not None and name.type == 'identifier':
                names.add(_text(name, raw))
        elif node.type in ('function_declaration', 'class_declaration'):
            name = node.child_by_field_name('name')
            if name is not None:
                names.add(_text(name, raw))
        elif node.type == 'function_expression':
            name = node.child_by_field_name('name')
            if name is not None:
                names.add(_text(name, raw))
        elif node.type == 'formal_parameters':
            for child in _walk(node):
                if child.type == 'identifier':
                    names.add(_text(child, raw))
    return names


def _tainted_names(root, raw: bytes) -> dict[str, tuple[str, int]]:
    """`name -> (source_category, line)`, closed over identifier-to-identifier copies."""
    found: dict[str, tuple[str, int]] = {}
    for node in _walk(root):
        if node.type not in ('variable_declarator', 'assignment_expression'):
            continue
        name = node.child_by_field_name('name') or node.child_by_field_name('left')
        value = node.child_by_field_name('value') or node.child_by_field_name('right')
        if name is None or value is None or name.type != 'identifier':
            continue
        tag = _source_category(value, raw, set(), '')
        if tag:
            found[_text(name, raw)] = (tag, node.start_point[0] + 1)
    changed = True
    while changed:
        changed = False
        for node in _walk(root):
            if node.type not in ('variable_declarator', 'assignment_expression'):
                continue
            name = node.child_by_field_name('name') or node.child_by_field_name('left')
            value = node.child_by_field_name('value') or node.child_by_field_name('right')
            if name is None or value is None or name.type != 'identifier':
                continue
            key = _text(name, raw)
            if key in found or value.type != 'identifier':
                continue
            if _text(value, raw) in found:
                found[key] = found[_text(value, raw)]
                changed = True
    return found


def page_library_calls(source: bytes) -> list[dict]:
    """Calls into an object the page does not define, with a tainted argument."""
    root = _PARSER.parse(source).root_node
    declared = _declared(root, source)
    tainted = _tainted_names(root, source)
    calls = []
    for node in _walk(root):
        if node.type != 'call_expression':
            continue
        function = node.child_by_field_name('function')
        if function is None or function.type != 'member_expression':
            continue
        receiver = function.child_by_field_name('object')
        prop = function.child_by_field_name('property')
        if receiver is None or prop is None or receiver.type != 'identifier':
            continue
        if _text(receiver, source) in declared:
            continue
        arguments = node.child_by_field_name('arguments')
        if arguments is None:
            continue
        for argument in arguments.children:
            candidate = None
            if argument.type == 'identifier':
                candidate = argument
            elif argument.type in ('array', 'object'):
                for inner in _walk(argument):
                    if inner.type == 'identifier' and _text(inner, source) in tainted:
                        candidate = inner
                        break
            if candidate is None:
                continue
            tag = tainted.get(_text(candidate, source))
            if tag is None:
                continue
            calls.append({
                'call_line': node.start_point[0] + 1,
                'callee': _text(prop, source),
                'receiver_global': _text(receiver, source),
                'argument_variable': _text(candidate, source),
                'source_category': tag[0],
                'source_line': tag[1],
            })
    return calls


def _definitions(root, raw: bytes) -> dict[str, object]:
    found: dict[str, object] = {}
    for node in _walk(root):
        if node.type in ('function_declaration', 'generator_function_declaration'):
            name = node.child_by_field_name('name')
            if name is not None:
                found[_text(name, raw)] = node
        elif node.type == 'variable_declarator':
            name, value = node.child_by_field_name('name'), node.child_by_field_name('value')
            if name is not None and value is not None and value.type in (
                    'function_expression', 'arrow_function'):
                found[_text(name, raw)] = value
        elif node.type == 'assignment_expression':
            left, right = node.child_by_field_name('left'), node.child_by_field_name('right')
            if left is None or right is None:
                continue
            if right.type in ('function_expression', 'arrow_function', 'identifier'):
                if left.type == 'identifier':
                    found.setdefault(_text(left, raw), right)
                elif left.type in ('member_expression', 'subscript_expression'):
                    prop = left.child_by_field_name('property') or left.child_by_field_name('index')
                    if prop is not None:
                        found.setdefault(_text(prop, raw).strip('\'"'), right)
    return found


def _callees(node, raw: bytes) -> list[str]:
    names = []
    for child in _walk(node):
        if child.type != 'call_expression':
            continue
        function = child.child_by_field_name('function')
        if function is None:
            continue
        if function.type == 'identifier':
            names.append(_text(function, raw))
        elif function.type in ('member_expression', 'optional_member_expression'):
            prop = function.child_by_field_name('property')
            if prop is not None:
                names.append(_text(prop, raw))
        # Function references passed as arguments are edges too: lodash hands its writer to
        # `baseZipObject(p, v, baseSet)`, so a call-site-only graph never reaches the write.
        arguments = child.child_by_field_name('arguments')
        if arguments is not None:
            for argument in arguments.children:
                if argument.type == 'identifier':
                    names.append(_text(argument, raw))
    return names


def _computed_writes(node, raw: bytes) -> list[dict]:
    hits = []
    for child in _walk(node):
        if child.type != 'assignment_expression':
            continue
        left = child.child_by_field_name('left')
        if left is None or left.type != 'subscript_expression':
            continue
        hits.append({'line': child.start_point[0] + 1, 'text': _text(child, raw)[:90]})
    return hits


_GUARD_LITERALS = ('__proto__', 'constructor', 'prototype')


def _declarations(root, raw: bytes) -> dict:
    """Every `name -> initializer` in the file, of any type.

    `_definitions` only indexes functions because that is all the call graph needs. A guard table
    (`var DENY = ['__proto__']`) is a value, so it lives here instead of muddying that map.
    """
    found = {}
    for node in _walk(root):
        if node.type != 'variable_declarator':
            continue
        name, value = node.child_by_field_name('name'), node.child_by_field_name('value')
        if name is not None and value is not None and name.type == 'identifier':
            found.setdefault(_text(name, raw), value)
    return found


def _identifiers(node, raw: bytes) -> list[str]:
    return [_text(child, raw) for child in _walk(node) if child.type == 'identifier']


# A guard is allowed to live away from the write, but not arbitrarily far: two call edges, plus the
# table a helper consults. Beyond that the reading stops and says so, because an unbounded walk over
# a bundle would start attributing unrelated `prototype` mentions to this write.
_GUARD_HOPS = 2
_GUARD_NODE_BUDGET = 40

_FUNCTION_TYPES = ('function_declaration', 'generator_function_declaration',
                   'function_expression', 'arrow_function', 'method_definition')


def _source_index(raw: bytes, label: str) -> dict:
    """Parse one visible script once and keep the maps a guard walk needs."""
    root = _PARSER.parse(raw).root_node
    return {'raw': raw, 'label': label,
            'definitions': _definitions(root, raw), 'declarations': _declarations(root, raw)}


def _chain(via: str | None, name: str) -> str:
    return name if not via else f'{via}->{name}'


def _literal_hits(body: bytes, offset: int, raw: bytes, via: str | None = None) -> list[dict]:
    """Locate each dangerous-key literal in `body`, as a source line."""
    hits = []
    for literal in _GUARD_LITERALS:
        encoded = literal.encode()
        index = body.find(encoded)
        if index < 0:
            continue
        hit = {'literal': literal, 'line': raw[:offset + index].count(b'\n') + 1}
        if via is not None:
            # The literal is one call away: name the helper so a reader can check it themselves.
            hit['via'] = via
        hits.append(hit)
    return hits


def _guard_scope(hops: int, current_index: dict, primary_index: dict) -> str:
    if hops == 0:
        return 'function_body'
    # Identity, not a label: every library is "primary" for its own scan, so a label comparison
    # would report a helper found in another script as if it lived in this one.
    return 'local_helper' if current_index is primary_index else 'external_script'


def _guard_fact(node, index: dict, external: dict | None = None,
                hop_budget: int = _GUARD_HOPS, chain: list[str] | None = None,
                definitions: dict | None = None) -> dict:
    """Does the path that performs the write check the dangerous key?

    This is the fact a human reads off the source in one glance, and it is the difference between
    "there is a computed write" and "the write is guarded but the guard does not cover this path".
    Reported as a location, never as a verdict.

    `chain` is the call path that reached the write, outermost first. A guard usually lives
    upstream of the writer -- lodash refuses `__proto__` in `baseSet`, two calls above the
    `object[key] = value` in `baseAssignValue` -- so the search starts from every function on
    the chain, not only the writer. Without this the reader reports the writer's own
    `key == '__proto__'` branch, which exists in the patched build too and guards a different
    thing, and then calls both builds guarded.

    The walk is breadth-first so the **nearest** reading wins, and it is bounded three ways: at most
    `hop_budget` call edges, at most one table per visited body, and a hard node budget. `scope` and
    `hops` say which reading produced the answer -- `function_body`, `local_helper` (same script) or
    `external_script` (a visible script that is not this library) -- so nobody mistakes an indirect
    reading for a direct one, and `none` stays "no evidence" rather than "evidence of absence".
    """
    queue = []
    seen = set()
    inspected = 0
    # Upstream first, and the writer last: a guard on the path that reaches the write covers
    # the write, while the writer's own check may guard something else entirely. lodash's
    # `baseAssignValue` has `key == '__proto__'` in both the patched and unpatched build --
    # it routes the write through defineProperty -- so reading it first reports "guarded" for
    # a library that is not guarded. The chain is walked from the outermost caller inward.
    if chain and definitions:
        # The last element is the writer itself; it is queued separately below.
        for name in chain[:-1]:
            upstream = definitions.get(name)
            if upstream is None or id(upstream) in seen:
                continue
            seen.add(id(upstream))
            queue.append((upstream, index, name, 0))
    # The writer goes last so an upstream guard wins.
    queue.append((node, index, None, 0))
    seen.add(id(node))
    while queue:
        current, current_index, via, hops = queue.pop(0)
        inspected += 1
        if inspected > _GUARD_NODE_BUDGET:
            break
        raw = current_index['raw']
        scope = _guard_scope(hops, current_index, index)
        body_hits = _literal_hits(raw[current.start_byte:current.end_byte],
                                  current.start_byte, raw, via=via)
        if body_hits:
            # `present` alone reads as "this path is guarded", and the model then goes looking
            # for the source to confirm it. When the hit is the writer's own branch -- lodash's
            # `key == '__proto__'` in baseAssignValue, which routes the write through
            # defineProperty and is the *cause* of CVE-2020-8203, present in the patched build
            # too -- the honest answer is that the check does not cover this path.
            on_chain = via in (chain or [])
            return {'state': 'present' if on_chain else 'writer_local',
                    'scope': scope, 'hops': hops, 'checks': body_hits,
                    'on_call_chain': on_chain,
                    'covers_this_path': on_chain,
                    'note': None if on_chain else
                        'The only check found is inside the writing function itself, not on the '
                        'call path that reaches it. It may guard a different concern; this is '
                        'not evidence that the path is protected.'}
        # A helper usually consults a table instead of naming the key: read the table too.
        table_hits = []
        for name in dict.fromkeys(_identifiers(current, raw)):
            declaration = current_index['declarations'].get(name)
            if declaration is None or declaration is current:
                continue
            if declaration.type in _FUNCTION_TYPES:
                continue
            table_hits.extend(_literal_hits(raw[declaration.start_byte:declaration.end_byte],
                                            declaration.start_byte, raw,
                                            via=_chain(via, name)))
        if table_hits:
            # The hit came from a table the body consults, so the chain label is the one the
            # table lookup produced -- not the bare `via` of the body itself.
            return {'state': 'present', 'scope': scope, 'hops': hops, 'checks': table_hits,
                    'on_call_chain': any(h.get('via') in (chain or []) for h in table_hits)}
        if hops >= hop_budget:
            continue
        for name in dict.fromkeys(_callees(current, raw)):
            target, target_index = current_index['definitions'].get(name), current_index
            if target is None:
                for other in (external or {}).values():
                    target = other['definitions'].get(name)
                    if target is not None:
                        target_index = other
                        break
            if target is None or id(target) in seen:
                continue
            seen.add(id(target))
            queue.append((target, target_index, _chain(via, name), hops + 1))
    return {'state': 'absent', 'scope': 'none', 'hops': None, 'checks': []}


def library_sink(library, method: str, max_depth: int = MAX_DEPTH,
                 external: dict | None = None) -> dict | None:
    index = library if isinstance(library, dict) else _source_index(library, 'primary')
    library = index['raw']
    definitions = index['definitions']
    if method not in definitions:
        return None
    seen, frontier = {method}, [method]
    # The path that reaches the write, not just the function that performs it.
    #
    # A guard often sits upstream of the write: lodash 4.17.19 refuses `__proto__` in `baseSet`,
    # which then calls `assignValue`, which calls `baseAssignValue` where `object[key] = value`
    # lives. Reading only the writer finds `baseAssignValue`'s own `key == '__proto__'` branch --
    # a real check that exists in both the patched and the unpatched build, because it guards
    # something else. That produced the same verdict for a vulnerable and a fixed library.
    #
    # So carry the chain and let the guard search start from every function on it.
    chains = {method: [method]}
    for level in range(1, max_depth + 1):
        next_frontier = []
        for name in frontier:
            node = definitions.get(name)
            if node is None:
                continue
            writes = _computed_writes(node, library)
            if writes:
                chain = chains.get(name, [name])
                return {'library_function': name, 'depth': level,
                        'library_line': writes[0]['line'], 'write': writes[0]['text'],
                        'functions_reached': len(seen),
                        'call_chain': chain,
                        'sink_guard': _guard_fact(node, index, external, chain=chain,
                                                  definitions=definitions)}
            for callee in _callees(node, library):
                if callee in definitions and callee not in seen:
                    seen.add(callee)
                    chains.setdefault(callee, chains.get(name, [name]) + [callee])
                    next_frontier.append(callee)
        frontier = next_frontier
        if not frontier:
            break
    return None


def locate(source: bytes, libraries: dict[str, bytes]) -> dict:
    """Resolve page -> library -> computed write, trying every tainted call.

    `libraries` maps a visible script path to its bytes.  Every call is tried, because the first
    tainted call is often a benign boundary such as `JSON.parse`, which has no write inside.
    """
    calls = page_library_calls(source)
    if not calls:
        return {'status': 'no_tainted_library_call', 'candidates': []}
    # Index every visible script once: a guard may sit in the page script or in another library, and
    # re-parsing a 500 KB bundle per call would cost more than one bounded walk per candidate.
    indexes = {path: _source_index(body, path) for path, body in libraries.items()}
    page_index = _source_index(source, '/__page__')
    tried = []
    for call in calls:
        for path, library in libraries.items():
            external = {label: other for label, other in indexes.items() if label != path}
            external['/__page__'] = page_index
            write = library_sink(indexes[path], call['callee'], external=external)
            tried.append({'callee': call['callee'], 'call_line': call['call_line'],
                          'library_path': path, 'resolved_write': write is not None})
            if write is None:
                continue
            return {
                'status': 'static_library_sink_candidate',
                'candidates': [{
                    'page_call_line': call['call_line'],
                    'callee': '%s.%s' % (call['receiver_global'], call['callee']),
                    'source_category': call['source_category'],
                    'source_line': call['source_line'],
                    'library_path': path,
                    'library_function': write['library_function'],
                    'library_line': write['library_line'],
                    'write': write['write'],
                    'resolution_depth': write['depth'],
                    'functions_reached': write['functions_reached'],
                    'call_chain': write.get('call_chain'),
                    'sink_guard': write['sink_guard'],
                }],
                'proves': 'a user-controlled value becomes a write index inside a web-visible library',
                'does_not_prove': ('that the write lands on Object.prototype; that needs the runtime '
                                   'value of the path string, which static analysis cannot see'),
                'calls_tried': tried,
            }
    return {'status': 'no_library_sink_found', 'candidates': [], 'calls_tried': tried}
