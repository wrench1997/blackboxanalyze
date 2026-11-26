"""Isolated anonymous property/value/constructor candidates, never risk rules.

The v6 graph and occurrence ledger remain exact. Relations mean syntax-level
candidates only; equality of property spelling does not prove receiver identity.
Dynamic keys and unresolvable callees stay in explicit observation ledgers.
"""
from .audit_entry_graph_v6 import build_entry_graph as v6
from .js_lexical_dependencies import LexicalIndex, key, formals, walk_owned
from .logic_region_projection import field, FUNCTION_TYPES

PROFILE = 'source_scope_entry_v7'
RELATIONS = ('PROPERTY_SYMBOL_EQ_CANDIDATE', 'PROPERTY_OWNER_CANDIDATE',
             'PROPERTY_VALUE_CANDIDATE', 'VALUE_PROPERTY_CANDIDATE',
             'CONSTRUCTOR_CANDIDATE', 'CONSTRUCTOR_ACTUAL_FORMAL_CANDIDATE',
             'CONSTRUCTOR_FORMAL_ACTUAL_CANDIDATE', 'CALLABLE_VALUE_CANDIDATE')


def candidate_overlay(files, graph):
    spans = graph.projection_stats['source_binding_spans_audit']
    old_nodes = graph.projection_stats['source_binding_overlay']['nodes']
    ids = {(s['file_path'], s['start_byte'], s['end_byte'], old_nodes[s['occurrence_id']]['ast_type']): s['occurrence_id'] for s in spans}
    properties, constructors, returned_calls, edges = [], [], [], []
    symbol_count = 0
    for path, source in files.items():
        lexical = LexicalIndex(source)
        nodes, pending = [], [lexical.tree.root_node]
        while pending:
            node = pending.pop()
            if node.type not in {'comment', 'hash_bang_line'}:
                nodes.append(node)
            pending.extend(reversed(node.named_children))

        def occurrence(node):
            return ids.get((path, node.start_byte, node.end_byte, node.type)) if node is not None else None

        def edge(left, right, relation, position=-1):
            a, b = occurrence(left), occurrence(right)
            if a is not None and b is not None and a != b:
                edges.append((a, b, RELATIONS.index(relation), position))

        symbols, anchors = {}, {}
        for node in nodes:
            parent = node.parent
            if parent is None:
                continue
            subscript_key = parent.type == 'subscript_expression' and key(field(parent, 'index')) == key(node)
            if not subscript_key and node.type not in {'property_identifier', 'private_property_identifier',
                                                       'shorthand_property_identifier', 'computed_property_name'}:
                continue
            owner, value, role = None, None, 'selector_candidate'
            if parent.type == 'member_expression':
                owner = field(parent, 'object')
            elif subscript_key:
                owner = field(parent, 'object')
            elif parent.type == 'pair' and key(field(parent, 'key')) == key(node):
                owner, value, role = parent.parent, field(parent, 'value'), 'definition_candidate'
            elif parent.type == 'method_definition' and key(field(parent, 'name')) == key(node):
                owner, value, role = parent.parent, field(parent, 'body'), 'definition_candidate'
            elif node.type == 'shorthand_property_identifier':
                owner, value, role = parent, node, 'shorthand_candidate'
            assignment = parent.parent
            if parent.type in {'member_expression', 'subscript_expression'} and assignment is not None:
                if assignment.type == 'assignment_expression' and key(field(assignment, 'left')) == key(parent):
                    operator = lexical.raw[parent.end_byte:field(assignment, 'right').start_byte].strip()
                    if operator == b'=':
                        value, role = field(assignment, 'right'), 'write_value_candidate'
            # Never evaluate computed names or merge private names across classes.
            unresolved = subscript_key or node.type in {'computed_property_name', 'private_property_identifier'}
            slot = None
            if not unresolved:
                spelling = lexical.text(node)
                if spelling not in symbols:
                    symbols[spelling] = symbol_count
                    symbol_count += 1
                    anchors[spelling] = node
                slot = symbols[spelling]
                anchor = anchors[spelling]
                edge(anchor, node, 'PROPERTY_SYMBOL_EQ_CANDIDATE')
                edge(node, anchor, 'PROPERTY_SYMBOL_EQ_CANDIDATE')
            properties.append(dict(occurrence=occurrence(node), symbol_slot=slot,
                                   key_state='dynamic_or_private_unknown' if unresolved else 'named_symbol_candidate',
                                   role=role, owner_occurrence=occurrence(owner),
                                   value_occurrence=occurrence(value), receiver_identity='not_proved',
                                   runtime_execution='not_observed'))
            edge(owner, node, 'PROPERTY_OWNER_CANDIDATE')
            edge(node, value, 'PROPERTY_VALUE_CANDIDATE')
            edge(value, node, 'VALUE_PROPERTY_CANDIDATE')

        def local_value(node, at, seen):
            binding = lexical.resolve(node)
            if binding is None:
                return None, 'unbound_callee'
            if binding.identity in seen:
                return None, 'alias_cycle'
            if binding.writes or binding.member_mutated or len(binding.declarations) != 1:
                return None, 'mutable_or_ambiguous_callee'
            declaration = binding.declarations[0]
            if declaration.type in {'class_declaration', 'function_declaration', 'generator_function_declaration'}:
                if declaration.type == 'class_declaration' and declaration.end_byte > at:
                    return None, 'before_initialization'
                return declaration, 'declaration_candidate'
            if len(binding.initializers) != 1:
                return None, 'callee_value_unknown'
            value = binding.initializers[0]
            parent = declaration.parent
            if parent is None or parent.type != 'lexical_declaration' or not lexical.text(parent).lstrip().startswith('const '):
                return None, 'mutable_callee_unknown'
            if value.end_byte > at:
                return None, 'before_initialization'
            return value, 'initializer_candidate'

        def resolve(node, at, seen=frozenset(), depth=0):
            if depth >= 16:
                return None, 'candidate_depth_exceeded'
            if node is None:
                return None, 'missing_callee'
            if node.type in FUNCTION_TYPES or node.type in {'class', 'class_declaration'}:
                return node, 'local_value_candidate'
            if node.type == 'identifier':
                binding = lexical.resolve(node)
                value, reason = local_value(node, at, seen)
                if value is None:
                    return None, reason
                return resolve(value, value.start_byte, seen | {binding.identity}, depth+1)
            if node.type == 'call_expression':
                target, reason = resolve(field(node, 'function'), node.start_byte, seen, depth+1)
                if target is None or target.type not in FUNCTION_TYPES:
                    return None, reason if target is None else 'non_callable_return_unknown'
                arguments = field(node, 'arguments')
                if arguments is not None and any(a.type == 'spread_element' for a in arguments.named_children):
                    return None, 'argument_shape_unknown'
                body = field(target, 'body')
                returns = [next(iter(n.named_children), None) for n in walk_owned(body) if n.type == 'return_statement']
                if target.type == 'arrow_function' and body is not None and body.type != 'statement_block':
                    returns = [body]
                if len(returns) != 1:
                    return None, 'ambiguous_return_unknown'
                value = returns[0]
                return resolve(value, value.start_byte if value is not None else at, seen, depth+1)
            return None, 'dynamic_callee_unknown'

        for node in nodes:
            if node.type == 'new_expression':
                target, reason = resolve(field(node, 'constructor'), node.start_byte)
                constructor = None
                if target is not None and target.type in {'class', 'class_declaration'}:
                    if any(n.type == 'class_heritage' for n in target.named_children):
                        reason = 'inherited_dispatch_unknown'
                    else:
                        body = field(target, 'body')
                        candidates = [n for n in body.named_children if n.type == 'method_definition'
                                      and field(n, 'name') is not None and lexical.text(field(n, 'name')) == 'constructor'
                                      and not lexical.raw[n.start_byte:field(n, 'name').start_byte].strip()]
                        if len(candidates) == 1:
                            constructor, reason = candidates[0], 'local_class_constructor_candidate'
                        else:
                            reason = 'implicit_or_ambiguous_constructor_unknown'
                elif target is not None:
                    reason = 'nonclass_constructor_unknown'
                args = field(node, 'arguments')
                actuals = list(args.named_children) if args is not None else []
                parameters = formals(constructor) if constructor is not None else []
                if constructor is not None and (any(a.type == 'spread_element' for a in actuals)
                                                or any(p.type != 'identifier' for p in parameters)):
                    constructor, reason = None, 'argument_shape_unknown'
                constructors.append(dict(occurrence=occurrence(node), target_occurrence=occurrence(constructor),
                                         state=reason, runtime_execution='not_observed', complete_resolution=False))
                if constructor is not None:
                    edge(node, constructor, 'CONSTRUCTOR_CANDIDATE')
                    for position, (actual, formal) in enumerate(zip(actuals, parameters)):
                        edge(actual, formal, 'CONSTRUCTOR_ACTUAL_FORMAL_CANDIDATE', position)
                        edge(formal, actual, 'CONSTRUCTOR_FORMAL_ACTUAL_CANDIDATE', position)
            elif node.type == 'call_expression':
                callee = field(node, 'function')
                target, reason = resolve(callee, node.start_byte)
                if target is not None and target.type not in FUNCTION_TYPES:
                    target, reason = None, 'non_callable_callee_unknown'
                returned_calls.append(dict(occurrence=occurrence(node), target_occurrence=occurrence(target),
                                           state=reason, runtime_execution='not_observed', complete_resolution=False))
                if target is not None:
                    edge(node, target, 'CALLABLE_VALUE_CANDIDATE')
    return dict(ontology='anonymous_property_value_constructor_v1', relations=list(RELATIONS),
                properties=properties, constructors=constructors, calls=returned_calls,
                edges=sorted(set(edges)), symbol_count=symbol_count,
                property_equality_is_receiver_identity=False, runtime_execution_proved=False,
                complete_call_resolution=False, trained=False)


def build_entry_graph(files, **kwargs):
    graph = v6(files, **kwargs)
    graph.projection_stats.update(entry_profile=PROFILE,
                                  property_value_constructor_overlay=candidate_overlay(files, graph),
                                  property_value_constructor_axis_encoded=True,
                                  property_value_constructor_model_trained=False)
    return graph
