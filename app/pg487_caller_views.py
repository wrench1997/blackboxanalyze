"""Closed-fixture source views, not a general JavaScript optimizer or solver.

Only local binding spellings are canonicalized. Boolean consumer rewrites
require a source-proved Boolean local; unknown/dynamic cases fail explicitly.
Neither function receives labels, package identities or oracle answers.
"""
from app.js_lexical_dependencies import LexicalIndex, key, formals
from app.logic_region_projection import field, FUNCTION_TYPES

TRAIN_FORMS = ('original', 'compare_ne', 'negated_eq')
EVAL_FORMS = ('direct', 'double_not')


def walk(node):
    yield node
    for child in node.named_children:
        yield from walk(child)


def caller(source):
    lexical = LexicalIndex(source)
    matches = [n for n in lexical.functions.values()
               if field(n, 'name') is not None and lexical.text(field(n, 'name')) == 'region']
    if len(matches) != 1:
        raise ValueError('one closed region function required')
    return lexical, matches[0]


def rename_locals(source, *, canonical=True):
    lexical, fn = caller(source)
    nodes = list(walk(fn))
    unsupported = {'with_statement', 'shorthand_property_identifier', 'shorthand_property_identifier_pattern',
                   'object_pattern', 'array_pattern', 'class_declaration', 'new_expression', 'this', 'super'}
    for node in nodes:
        if node.type in unsupported or (node is not fn and node.type in FUNCTION_TYPES):
            raise ValueError('unsupported name-observable or nested caller syntax')
        if node.type in {'identifier', 'property_identifier'} and lexical.text(node) in {
                'eval', 'Function', 'arguments', 'caller', 'callee', 'toString'}:
            raise ValueError('reflection/dynamic naming is not canonicalized')
    if any(p.type != 'identifier' for p in formals(fn)):
        raise ValueError('simple caller parameters required')
    bindings = sorted((b for b in lexical.bindings if b.scope.function_key == key(fn)),
                      key=lambda b: min(n.start_byte for n in b.declarations))
    selected = {b.identity for b in bindings}
    reserved = set()
    # Reserve every unselected identifier, including names outside the caller.
    # Do not accidentally capture a global when introducing a canonical local.
    for node in walk(lexical.tree.root_node):
        if node.type == 'identifier':
            binding = lexical.resolve(node)
            if binding is None or binding.identity not in selected:
                reserved.add(lexical.text(node))
    mapping = {}; index = 0
    for binding in bindings:
        while True:
            name = ('local' if canonical else 'heldoutAlias') + str(index)
            index += 1
            if name not in reserved:
                break
        reserved.add(name); mapping[binding.identity] = name
    changes = []
    for node in nodes:
        binding = lexical.resolve(node)
        if binding is not None and binding.identity in mapping:
            changes.append((node.start_byte, node.end_byte, mapping[binding.identity]))
    original = source.encode(); chunks = []; records = []; cursor = 0; length = 0
    for start, end, replacement in sorted(set(changes)):
        if start < cursor:
            raise ValueError('overlapping source replacements')
        segment = original[cursor:start]; chunks.append(segment); length += len(segment)
        encoded = replacement.encode(); chunks.append(encoded)
        records.append(dict(original_start=start, original_end=end, new_start=length,
                            new_end=length+len(encoded), original=original[start:end].decode(), replacement=replacement))
        length += len(encoded); cursor = end
    chunks.append(original[cursor:]); transformed = b''.join(chunks).decode()
    if restore_names(transformed, records) != source:
        raise ValueError('name source-map roundtrip failed')
    return transformed, records


def restore_names(source, records):
    raw = source.encode()
    for r in reversed(records):
        if raw[r['new_start']:r['new_end']].decode() != r['replacement']:
            raise ValueError('mapped identifier bytes changed')
        raw = raw[:r['new_start']] + r['original'].encode() + raw[r['new_end']:]
    return raw.decode()


def boolean_expression(lexical, node, seen=None):
    if node is None:
        return False
    seen = set() if seen is None else set(seen)
    if key(node) in seen:
        return False
    seen.add(key(node))
    if node.type in {'true', 'false'}:
        return True
    if node.type == 'parenthesized_expression' and len(node.named_children) == 1:
        return boolean_expression(lexical, node.named_children[0], seen)
    if node.type == 'unary_expression':
        return lexical.text(field(node, 'operator')) == '!'
    if node.type == 'binary_expression':
        operator = lexical.text(field(node, 'operator'))
        if operator in {'===', '!==', '==', '!=', '<', '>', '<=', '>='}:
            return True
        if operator in {'&&', '||'}:
            return all(boolean_expression(lexical, field(node, side), seen) for side in ('left', 'right'))
    if node.type == 'call_expression':
        target = lexical.function_value(field(node, 'function'))
        fn = lexical.functions.get(target)
        if fn is None:
            return False
        body = field(fn, 'body')
        if body.type != 'statement_block':
            return boolean_expression(lexical, body, seen)
        # Deliberately narrow total-return proof, not a guessed return type.
        statements = [c for c in body.named_children if c.type != 'comment']
        if len(statements) == 1 and statements[0].type == 'return_statement':
            values = statements[0].named_children
            return len(values) == 1 and boolean_expression(lexical, values[0], seen)
    return False


def consumer_form(source, form):
    if form not in TRAIN_FORMS + EVAL_FORMS:
        raise ValueError('unregistered consumer form')
    lexical, fn = caller(source)
    conditions = [field(n, 'condition') for n in walk(fn) if n.type == 'if_statement']
    if len(conditions) != 1:
        raise ValueError('one inspected Boolean consumer required')
    node = conditions[0]
    while node.type == 'parenthesized_expression':
        node = node.named_children[0]
    left, right, operator = (field(node, k) for k in ('left', 'right', 'operator'))
    if node.type != 'binary_expression' or left is None or left.type != 'identifier' or right is None \
            or right.type not in {'true', 'false'} or lexical.text(operator) != '===':
        raise ValueError('explicit local === Boolean consumer required')
    binding = lexical.resolve(left)
    if binding is None or binding.writes or len(binding.initializers) != 1 or \
            not boolean_expression(lexical, binding.initializers[0]):
        raise ValueError('consumer input is not a source-proved Boolean local')
    name = lexical.text(left); truth = lexical.text(right); inverse = 'false' if truth == 'true' else 'true'
    replacement = {'original': lexical.text(node), 'compare_ne': f'{name} !== {inverse}',
                   'negated_eq': f'(!{name}) === {inverse}',
                   'direct': name if truth == 'true' else f'!{name}',
                   'double_not': f'(!!{name}) === {truth}'}[form]
    raw = source.encode()
    return (raw[:node.start_byte] + replacement.encode() + raw[node.end_byte:]).decode()
