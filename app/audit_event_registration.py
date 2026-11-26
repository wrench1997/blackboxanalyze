"""Syntactic DOM registration candidates, never dispatch/reachability proof.

Only local, unique function bindings/immutable aliases are candidates. Receiver
identity and runtime mutation remain unproved. No names/values leave this API.
"""
import tree_sitter
import tree_sitter_javascript

FUNCTIONS = {'function_declaration', 'function_expression', 'arrow_function'}
FRAMES = FUNCTIONS | {'program', 'statement_block', 'catch_clause',
                      'for_statement', 'for_in_statement', 'switch_body'}


def registration_observations(source):
    raw = source.encode('utf-8')
    root = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language())).parse(raw).root_node
    if root.has_error:
        raise ValueError('event_registration_parse_error')
    nodes = []
    stack = [root]
    while stack:
        node = stack.pop(); nodes.append(node); stack.extend(reversed(node.named_children))
    def key(node):
        return (node.start_byte, node.end_byte, node.type)
    def spelling(node):
        return raw[node.start_byte:node.end_byte]
    def frame(node):
        while node is not None and node.type not in FRAMES:
            node = node.parent
        return node
    bindings = {}
    def bind(name, at, value, alias=False):
        if name is not None and name.type == 'identifier':
            bindings.setdefault((key(at), spelling(name)), []).append((value, alias))
    def bind_pattern(name, at):
        pending = [name] if name is not None else []
        while pending:
            n = pending.pop()
            if n.type in ('identifier', 'shorthand_property_identifier_pattern'):
                bindings.setdefault((key(at), spelling(n)), []).append((None, False))
            pending.extend(n.named_children)
    for node in nodes:
        if node.type == 'for_in_statement' and node.child_by_field_name('kind') is not None:
            at = node
            if spelling(node.child_by_field_name('kind')) == b'var':
                at = frame(node.parent)
                while at.type not in FUNCTIONS | {'program'}: at = frame(at.parent)
            bind_pattern(node.child_by_field_name('left'), at)
        if node.type == 'class_declaration':
            bind_pattern(node.child_by_field_name('name'), frame(node.parent))
        if node.type == 'function_declaration':
            bind(node.child_by_field_name('name'), frame(node.parent), node)
        if node.type in FUNCTIONS:
            parameters = node.child_by_field_name('parameters')
            parameter = node.child_by_field_name('parameter')
            for p in parameters.named_children if parameters is not None else [parameter] if parameter is not None else []:
                # Every identifier in a pattern blocks outer lookup, but is not a function target.
                pending = [p]
                while pending:
                    n = pending.pop()
                    if n.type == 'identifier': bind(n, node, None)
                    pending.extend(n.named_children)
            if node.type == 'function_expression':
                bind(node.child_by_field_name('name'), node, node)
        if node.type == 'variable_declarator':
            name = node.child_by_field_name('name'); value = node.child_by_field_name('value')
            immutable = node.parent.type == 'lexical_declaration' and spelling(node.parent).lstrip().startswith(b'const ')
            at = frame(node.parent)
            if node.parent.type == 'variable_declaration':
                # var shadows the enclosing function even when declared in a nested block.
                while at.type not in FUNCTIONS | {'program'}: at = frame(at.parent)
            bind(name, at, value if immutable else None,
                 bool(immutable and value is not None and value.type == 'identifier'))
            if name is not None and name.type != 'identifier':
                bind_pattern(name, at)
        if node.type == 'catch_clause':
            bind_pattern(node.child_by_field_name('parameter'), node)
    mutated = set()
    for node in nodes:
        if (node.type in ('assignment_expression', 'augmented_assignment_expression', 'update_expression')
                or node.type == 'for_in_statement' and node.child_by_field_name('kind') is None):
            left = node.child_by_field_name('left') or node.child_by_field_name('argument')
            pending = [left] if left is not None else []
            while pending:
                n = pending.pop()
                if n.type in ('identifier', 'shorthand_property_identifier_pattern'): mutated.add(spelling(n))
                pending.extend(n.named_children)
    def resolve(identifier, seen, call_start):
        name = spelling(identifier)
        if name in mutated: return None
        at = frame(identifier.parent)
        while at is not None:
            lookup = (key(at), name)
            if lookup in bindings:
                if lookup in seen or len(bindings[lookup]) != 1: return None
                value, alias = bindings[lookup][0]
                if value is None: return None
                # Lexical values cannot be read before initialization.
                if value.type != 'function_declaration' and value.start_byte > call_start: return None
                if value.type in FUNCTIONS: return value
                return resolve(value, seen | {lookup}, call_start) if alias else None
            at = frame(at.parent)
        return None
    results = []
    for node in nodes:
        if node.type != 'call_expression': continue
        callee = node.child_by_field_name('function'); arguments = node.child_by_field_name('arguments')
        if callee is None or callee.type != 'member_expression': continue
        prop = callee.child_by_field_name('property')
        if prop is None or spelling(prop) != b'addEventListener': continue
        args = arguments.named_children if arguments is not None else []
        callback = args[1] if len(args) >= 2 else None
        target = callback if callback is not None and callback.type in FUNCTIONS else resolve(callback, set(), node.start_byte) if callback is not None and callback.type == 'identifier' else None
        results.append({'registration_span': [node.start_byte, node.end_byte],
                        'callback_shape': 'inline' if callback is not None and callback.type in FUNCTIONS else 'identifier' if callback is not None and callback.type == 'identifier' else 'unknown',
                        'target_span': [target.start_byte, target.end_byte] if target is not None else None,
                        'target_ast': target.type if target is not None else None,
                        'binding': 'syntactic_candidate' if target is not None else 'unresolved',
                        'receiver_identity': 'not_proved', 'runtime_dispatch': 'not_observed',
                        'complete_resolution': False})
    return results
