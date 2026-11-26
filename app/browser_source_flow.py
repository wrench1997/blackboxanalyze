"""Bounded, source-bound static flow candidates for browser-delivered JavaScript.

This is deliberately a *candidate* projection. It reuses the JavaScript CPG's
reaching-definition graph and resolved call-parameter edges, but does not model
sanitizers, heap aliases, async/event ordering, cross-script globals, or browser
execution. Only de-identified categories and source coordinates leave the worker.
"""
from __future__ import annotations

from collections import defaultdict, deque

import tree_sitter
import tree_sitter_javascript

from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.cpg_engine.js_tree_limits import exceeds_javascript_ast_depth
from app.cpg_engine.source_coordinates import ByteCoordinates


SCHEMA = 'bba-browser-source-flow-v3'
ANALYSIS_SCOPE = 'same_script_cpg_reaching_definitions_with_resolved_call_parameters_and_explicit_prototype_sinks'
MAX_SOURCE_BYTES = 1_048_576
MAX_AST_NODES = 50_000
MAX_PATHS = 32
MAX_REACHING_DEFINITIONS = 64
_FUNCTION_TYPES = frozenset({
    'function_declaration', 'function_expression', 'arrow_function',
    'method_definition', 'generator_function_declaration',
})
_URL_SOURCES = frozenset({
    'location.search', 'location.hash', 'location.href', 'location.pathname',
    'window.location', 'window.location.search', 'window.location.hash',
    'window.location.href', 'window.location.pathname',
    'globalthis.location', 'globalthis.location.search',
    'globalthis.location.hash', 'globalthis.location.href',
    'globalthis.location.pathname', 'document.location',
    'document.location.search', 'document.location.hash',
    'document.location.href', 'document.location.pathname', 'document.url',
    'document.documenturi', 'document.referrer', 'window.name',
})
_DOM_INPUT_CALLS = frozenset({
    'document.queryselector()', 'document.getelementbyid()',
    'document.getelementsbyname()', 'document.getelementsbytagname()',
    'document.getelementsbyclassname()', 'document.activeelement',
})
_MARKUP_PROPERTIES = frozenset({'innerhtml', 'outerhtml'})
_VALUE_TRANSFORM_CALLS = frozenset({
    'decodeuri', 'decodeuricomponent', 'encodeuri', 'encodeuricomponent', 'string',
    'json.parse',
})


def _property_name(node, raw: bytes) -> str:
    if node is None:
        return ''
    if node.type in {'identifier', 'property_identifier', 'private_property_identifier'}:
        return raw[node.start_byte:node.end_byte].decode('utf-8', errors='replace')
    if node.type == 'string':
        value = raw[node.start_byte:node.end_byte].decode('utf-8', errors='replace')
        if len(value) >= 2 and value[0] in {'"', "'"} and value[-1] == value[0] and '\\' not in value[1:-1]:
            return value[1:-1]
    return ''


def _member_path(node, raw: bytes) -> str:
    if node is None:
        return ''
    if node.type in {'identifier', 'property_identifier'}:
        return raw[node.start_byte:node.end_byte].decode('utf-8', errors='replace')
    if node.type in {'member_expression', 'optional_member_expression', 'subscript_expression'}:
        receiver = node.child_by_field_name('object') or node.child_by_field_name('argument')
        prop = node.child_by_field_name('property') or node.child_by_field_name('index')
        base, name = _member_path(receiver, raw), _property_name(prop, raw)
        return f'{base}.{name}' if base and name else ''
    if node.type == 'call_expression':
        callee = _member_path(node.child_by_field_name('function'), raw)
        return f'{callee}()' if callee else ''
    if node.type == 'parenthesized_expression' and node.named_children:
        return _member_path(node.named_children[0], raw)
    return ''


def _source_category(node, raw: bytes, fetch_response_bindings: set[tuple[str, str]],
                     scope_qualname: str) -> str | None:
    path = _member_path(node, raw).casefold()
    if path in _URL_SOURCES:
        return 'url_location'
    if node.type == 'call_expression':
        function = node.child_by_field_name('function')
        receiver = function.child_by_field_name('object') if function is not None else None
        property_node = function.child_by_field_name('property') if function is not None else None
        receiver_name = _member_path(receiver, raw)
        method_name = _property_name(property_node, raw).casefold()
        if ((scope_qualname, receiver_name) in fetch_response_bindings and
                method_name in {'json', 'text'}):
            return f'http_response_{method_name}'
    if path.endswith('.value'):
        receiver = node.child_by_field_name('object')
        receiver_path = _member_path(receiver, raw).casefold()
        if (receiver_path in _DOM_INPUT_CALLS or
                receiver_path.endswith(('.target', '.currenttarget'))):
            return 'dom_input_value'
    return None


def _value_sources(node, raw: bytes, fetch_response_bindings: set[tuple[str, str]],
                   scope_qualname: str):
    """Yield source reads that may contribute to this expression's value.

    Sequence-expression prefixes and conditional predicates are intentionally
    excluded: they do not provide the expression result. Unknown call
    arguments are not treated as return-value dependencies: a DOM value passed
    to ``fetch`` is not thereby the value of the returned Response object.
    """
    if node is None:
        return []
    found = []
    stack = [node]
    while stack:
        current = stack.pop()
        category = _source_category(current, raw, fetch_response_bindings, scope_qualname)
        if category:
            found.append((category, current))
            continue
        if current.type in _FUNCTION_TYPES:
            continue
        if current.type == 'call_expression':
            function = current.child_by_field_name('function')
            callee = _member_path(function, raw).casefold()
            if callee not in _VALUE_TRANSFORM_CALLS:
                continue
            arguments = current.child_by_field_name('arguments')
            children = list(arguments.named_children) if arguments is not None else []
            stack.extend(reversed(children))
            continue
        children = list(current.named_children)
        if current.type == 'sequence_expression':
            children = children[-1:]
        elif current.type in {'ternary_expression', 'conditional_expression'}:
            children = [child for field in ('consequence', 'alternative')
                        if (child := current.child_by_field_name(field)) is not None]
        stack.extend(reversed(children))
    return found


def _fetch_response_bindings(graph, raw: bytes) -> set[tuple[str, str]]:
    """Identify direct local bindings of Fetch Response objects, not arbitrary `.json()` calls."""
    bindings = set()
    for node in graph.nodes.values():
        if node.ast_type != 'variable_declarator':
            continue
        declaration = node.ast_node
        name_node = declaration.child_by_field_name('name')
        value_node = declaration.child_by_field_name('value')
        if name_node is None or value_node is None:
            continue
        while value_node.type in {'await_expression', 'parenthesized_expression'}:
            if not value_node.named_children:
                break
            value_node = value_node.named_children[-1]
        if value_node.type != 'call_expression':
            continue
        function = value_node.child_by_field_name('function')
        if _member_path(function, raw).casefold() not in {'fetch', 'window.fetch', 'globalthis.fetch'}:
            continue
        name = _property_name(name_node, raw)
        if name:
            bindings.add((node.scope_qualname, name))
    return bindings


def _binding_uses(node, raw: bytes) -> set[str]:
    """Return identifier reads in the expression while excluding nested code."""
    names = set()
    if node is None:
        return names
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type in _FUNCTION_TYPES:
            continue
        if current.type in {'identifier', 'shorthand_property_identifier'}:
            names.add(raw[current.start_byte:current.end_byte].decode('utf-8', errors='replace'))
        stack.extend(reversed(current.named_children))
    return names


def _prototype_member_write(left, raw: bytes) -> bool:
    if left is None or left.type not in {
            'member_expression', 'optional_member_expression', 'subscript_expression'}:
        return False
    property_node = left.child_by_field_name('property') or left.child_by_field_name('index')
    property_name = _property_name(property_node, raw).casefold()
    path = _member_path(left, raw).casefold()
    return (property_name == '__proto__' or path.endswith('.prototype')
        or '.prototype.' in path or '.__proto__.' in path)


def _source_flow_sink(node, raw: bytes):
    ast_node = node.ast_node
    if node.ast_type in {'assignment_expression', 'augmented_assignment_expression'}:
        left = ast_node.child_by_field_name('left')
        right = ast_node.child_by_field_name('right')
        if left is None or right is None:
            return None, None
        property_node = left.child_by_field_name('property') or left.child_by_field_name('index')
        property_name = _property_name(property_node, raw).casefold()
        if (left.type in {'member_expression', 'optional_member_expression', 'subscript_expression'}
                and property_name in _MARKUP_PROPERTIES):
            return 'dom_markup_write', right
        if _prototype_member_write(left, raw):
            return 'prototype_member_write', right
        return None, None

    if node.ast_type == 'call_expression':
        function = ast_node.child_by_field_name('function')
        callee = _member_path(function, raw).casefold()
        if callee not in {'object.setprototypeof', 'reflect.setprototypeof'}:
            return None, None
        arguments = ast_node.child_by_field_name('arguments')
        args = ([argument for argument in arguments.named_children
                 if argument.type not in {'comment', 'line_comment', 'block_comment'}]
            if arguments is not None else [])
        # The second argument is the prototype value. The target object is not
        # itself evidence that input controls the selected prototype.
        if len(args) < 2:
            return None, None
        return 'prototype_set_operation', args[1]
    return None, None


def _unavailable(reason: str) -> dict:
    return {'schema': SCHEMA, 'status': 'unavailable', 'reason': reason,
            'paths': [], 'omitted_path_count': 0}


def analyze_source_flow(raw: bytes, trace_path=None) -> dict:
    """Return bounded DOM and explicit prototype-mutation source-flow candidates."""
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_SOURCE_BYTES:
        return _unavailable('source_capacity_exceeded')
    try:
        raw.decode('utf-8')
        parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
        tree = parser.parse(raw)
    except (UnicodeDecodeError, ValueError, TypeError):
        return _unavailable('parse_error')
    if tree.root_node.has_error:
        return _unavailable('parse_error')
    if exceeds_javascript_ast_depth(tree.root_node):
        return _unavailable('ast_depth_limit')
    ast_count = 0
    stack = [tree.root_node]
    while stack:
        current = stack.pop()
        ast_count += 1
        if ast_count > MAX_AST_NODES:
            return _unavailable('ast_node_capacity_exceeded')
        stack.extend(reversed(current.named_children))

    try:
        graph = JavaScriptCPGBuilder(raw.decode('utf-8'), file_path='observed.js').build()
    except (ValueError, RuntimeError, RecursionError):
        return _unavailable('cpg_unavailable')
    if graph.diagnostics:
        reason = graph.diagnostics[0]
        return _unavailable(reason if reason in {
            'javascript_syntax_error', 'javascript_ast_depth_limit'} else 'cpg_diagnostic')

    incoming = defaultdict(list)
    parameter_callers = defaultdict(set)
    for edge in graph.edges:
        if edge.edge_type == 'DFG':
            incoming[edge.target_id].append(edge)
        elif edge.edge_type == 'PARAM_IN':
            parameter_callers[edge.target_id].add(edge.source_id)
    fetch_response_bindings = _fetch_response_bindings(graph, raw)
    coordinates = ByteCoordinates(raw)
    paths = []
    seen = set()
    omitted = 0
    for sink in graph.nodes.values():
        sink_category, value_node = _source_flow_sink(sink, raw)
        if sink_category is None:
            continue
        # Evidence is computed but NOT yet emitted: the wire value stays
        # 'not_evaluated' until the guards are widened deliberately.
        sanitizer_evidence = _sanitizer_evidence(value_node, raw, sink_category)

        candidates = []
        for category, source_node in _value_sources(
                value_node, raw, fetch_response_bindings, sink.scope_qualname):
            row, column = coordinates.point(source_node.start_byte)
            candidates.append((category, row + 1, column + 1, 'expression_dependency', 0))

        rhs_uses = _binding_uses(value_node, raw)
        queue = deque([(edge.source_id, 1, sink.scope_qualname, 'reaching_definition')
                       for edge in incoming.get(sink.node_id, [])
                       if edge.variable in rhs_uses])
        visited_depth = {}
        while queue:
            node_id, depth, active_scope, relation = queue.popleft()
            if depth > 32 or node_id not in graph.nodes:
                continue
            state = (node_id, active_scope, relation)
            prior_depth = visited_depth.get(state)
            if prior_depth is not None and prior_depth <= depth:
                continue
            visited_depth[state] = depth
            if len(visited_depth) > MAX_REACHING_DEFINITIONS:
                return _unavailable('reaching_definition_limit')
            current = graph.nodes[node_id]
            if current.scope_qualname != active_scope:
                continue
            for category, source_node in _value_sources(
                    current.ast_node, raw, fetch_response_bindings, current.scope_qualname):
                row, column = coordinates.point(source_node.start_byte)
                candidates.append((category, row + 1, column + 1,
                    relation, depth))
            current_uses = set(current.var_uses)
            for edge in incoming.get(node_id, []):
                if edge.variable in current_uses:
                    queue.append((edge.source_id, depth + 1, active_scope, relation))

            # Cross a scope boundary only through a CPG-resolved actual/formal
            # parameter binding. Unresolved calls never create PARAM_IN edges.
            parameter_names = set(current.var_defs)
            callers = parameter_callers.get(node_id, set())
            if parameter_names and callers:
                caller_scopes = {
                    graph.nodes[caller_id].scope_qualname
                    for caller_id in callers if caller_id in graph.nodes
                }
                for edge in incoming.get(node_id, []):
                    if edge.variable not in parameter_names:
                        continue
                    source_node = graph.nodes.get(edge.source_id)
                    if source_node is None or source_node.scope_qualname not in caller_scopes:
                        continue
                    queue.append((edge.source_id, depth + 1,
                        source_node.scope_qualname, 'resolved_call_parameter'))

        for category, source_line, source_column, relation, depth in candidates:
            key = (category, source_line, source_column, sink_category, sink.line_num)
            if key in seen:
                continue
            seen.add(key)
            row = {
                'source_category': category,
                'sink_category': sink_category,
                'source_line': source_line,
                'source_column': source_column,
                'sink_line': sink.line_num,
                'sink_column': coordinates.point(sink.start_byte)[1] + 1,
                'relation': relation,
                'reaching_definition_hops': min(max(depth, 0), 32),
                'sanitization': sanitizer_evidence,
                'control_flow': 'not_evaluated',
            }
            _trace_sanitizer({**row, 'sanitization_evidence': sanitizer_evidence}, trace_path)
            if len(paths) < MAX_PATHS:
                paths.append(row)
            else:
                omitted += 1

    paths.sort(key=lambda row: (row['sink_line'], row['sink_category'],
        row['source_line'], row['source_column']))
    return {
        'schema': SCHEMA,
        'status': 'candidate_paths_observed' if paths else 'no_local_path_observed',
        'paths': paths,
        'omitted_path_count': omitted,
        'analysis_scope': ANALYSIS_SCOPE,
    }

# Sanitization is judged **per sink class**, never by a generic "looks sanitized"
# notion: `encodeURIComponent` does nothing for prototype pollution, and
# `JSON.parse` does nothing for HTML markup injection.  An empty entry means "no
# known sanitizer exists for this sink class", not "nothing was checked".
_SINK_SANITIZERS = {
    'dom_markup_write': frozenset({'dompurify.sanitize', 'sanitizehtml', 'escapehtml'}),
    # Deliberately EMPTY for the prototype sinks.  I first credited `JSON.parse`
    # here and my own probe caught it as over-crediting: JSON.parse only declines
    # to create an own `__proto__` key, it does not stop the parsed object from
    # being used as a prototype or written into a prototype chain.  No known
    # call sanitises these sinks, so the honest answer is "not evaluated".
    'prototype_member_write': frozenset(),
    'prototype_set_operation': frozenset(),
}

SANITIZATION_VOCABULARY = ('not_evaluated', 'observed_matching_sink',
                           'absent_in_value_expression')


def _sanitizer_evidence(value_node, raw: bytes, sink_category: str) -> str:
    """Classify the *value expression* only -- not the whole path.

    Deliberately narrow: it reports what it looked at.  `absent_in_value_expression`
    says no known sanitizer for this sink class appears on the value expression; it
    does **not** claim the value is unsanitised, because the path may still be
    interrupted elsewhere.
    """
    allowed = _SINK_SANITIZERS.get(sink_category)
    if not allowed or value_node is None:
        return 'not_evaluated'
    stack = [value_node]
    while stack:
        current = stack.pop()
        if current.type == 'call_expression':
            callee = _member_path(current.child_by_field_name('function'), raw).casefold()
            if callee in allowed:
                return 'observed_matching_sink'
        if current.type in _FUNCTION_TYPES:
            continue
        stack.extend(current.named_children)
    return 'absent_in_value_expression'


def _trace_sanitizer(row: dict, trace_path=None) -> None:
    """Opt-in probe (BBA_SANITIZER_TRACE=1); keeps the wire schema untouched."""
    import json as _json, time as _time
    if trace_path is None:
        return
    try:
        with open(trace_path, 'a', encoding='utf-8') as handle:
            handle.write(_json.dumps({'at': _time.time(), 'sink': row['sink_category'],
                'evidence': row['sanitization_evidence'],
                'source': row['source_category'], 'hops': row['reaching_definition_hops']}) + chr(10))
    except OSError:
        pass

