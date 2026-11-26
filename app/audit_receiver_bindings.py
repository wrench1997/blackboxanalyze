"""Conservative lexical receiver coordinates. Static candidates, not DOM proof."""
import tree_sitter
import tree_sitter_javascript
from .audit_event_registration import FUNCTIONS,FRAMES


def receiver_bindings(source):
    raw=source.encode('utf-8');root=tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language())).parse(raw).root_node
    if root.has_error:raise ValueError('receiver_binding_parse_error')
    nodes=[];stack=[root]
    while stack:
        n=stack.pop();nodes.append(n);stack.extend(reversed(n.named_children))
    def key(n):return (n.start_byte,n.end_byte,n.type)
    def spelling(n):return raw[n.start_byte:n.end_byte]
    def frame(n):
        while n is not None and n.type not in FRAMES:n=n.parent
        return n
    bindings={};slot=[0]
    def bind(pattern,at,value,kind):
        if pattern is None or at is None:return
        pending=[pattern]
        while pending:
            n=pending.pop()
            if n.type in {'identifier','shorthand_property_identifier_pattern'}:
                bindings.setdefault((key(at),spelling(n)),[]).append({'slot':slot[0],'span':(n.start_byte,n.end_byte),'value':value if pattern.type=='identifier' else None,'kind':kind if pattern.type=='identifier' else 'pattern_unknown'})
                slot[0]+=1
            else:pending.extend(reversed(n.named_children))
    for n in nodes:
        if n.type in FUNCTIONS:
            ps=n.child_by_field_name('parameters');p=n.child_by_field_name('parameter')
            for p in ps.named_children if ps is not None else [p] if p is not None else []:bind(p,n,None,'parameter')
            if n.type=='function_expression':bind(n.child_by_field_name('name'),n,None,'function')
        if n.type in {'function_declaration','class_declaration'}:bind(n.child_by_field_name('name'),frame(n.parent),None,'declaration_unknown')
        if n.type=='catch_clause':bind(n.child_by_field_name('parameter'),n,None,'catch_unknown')
        if n.type=='for_in_statement' and n.child_by_field_name('kind') is not None:
            at=n
            if spelling(n.child_by_field_name('kind'))==b'var':
                at=frame(n.parent)
                while at.type not in FUNCTIONS|{'program'}:at=frame(at.parent)
            bind(n.child_by_field_name('left'),at,None,'loop_unknown')
        if n.type=='variable_declarator':
            at=frame(n.parent)
            if n.parent.type=='variable_declaration':
                while at.type not in FUNCTIONS|{'program'}:at=frame(at.parent)
            const=n.parent.type=='lexical_declaration' and spelling(n.parent).lstrip().startswith(b'const ')
            bind(n.child_by_field_name('name'),at,n.child_by_field_name('value') if const else None,'const' if const else 'mutable_unknown')
    mutated=set()
    for n in nodes:
        if n.type in {'assignment_expression','augmented_assignment_expression','update_expression'} or n.type=='for_in_statement' and n.child_by_field_name('kind') is None:
            left=n.child_by_field_name('left') or n.child_by_field_name('argument');pending=[left] if left is not None else []
            while pending:
                x=pending.pop()
                if x.type in {'identifier','shorthand_property_identifier_pattern'}:mutated.add(spelling(x))
                pending.extend(x.named_children)
    def resolve(n,seen,start,depth=0):
        if depth>32:return None,'alias_limit'
        name=spelling(n)
        if name in mutated:return None,'mutation_observed'
        at=frame(n.parent)
        while at is not None:
            lookup=(key(at),name)
            if lookup in bindings:
                rows=bindings[lookup]
                if lookup in seen:return None,'alias_cycle'
                if len(rows)!=1:return None,'non_unique_binding'
                b=rows[0];value=b['value']
                if b['kind']=='parameter':return (b,'parameter',depth),'slot_observed'
                if b['kind']!='const' or value is None:return None,b['kind']
                if value.start_byte>start:return None,'before_initialization'
                # Alias reads happen at initialization, not at the later member
                # access. Do not resolve a temporal-dead-zone alias retroactively.
                if value.type=='identifier':return resolve(value,seen|{lookup},value.start_byte,depth+1)
                shape=value.type if value.type in {'call_expression','member_expression','subscript_expression','object','new_expression','string','number','true','false','arrow_function','function_expression'} else 'other'
                return (b,shape,depth),'local_const_candidate'
            at=frame(at.parent)
        return None,'unbound_identifier'
    rows=[]
    for n in nodes:
        if n.type not in {'member_expression','subscript_expression'}:continue
        receiver=n.child_by_field_name('object');resolved=None;reason='expression_unknown'
        if receiver is not None and receiver.type=='identifier':resolved,reason=resolve(receiver,set(),n.start_byte)
        row={'span':(n.start_byte,n.end_byte),'receiver_binding':reason,'receiver_origin':'unknown',
             'receiver_anchor':'not_observed','receiver_alias_depth':'unknown','anchor_span':None,
             'receiver_identity':'not_proved','runtime_effect':'not_proved'}
        if resolved is not None:
            b,shape,depth=resolved;row.update(receiver_origin=shape,receiver_anchor='binding_'+str(b['slot']),receiver_alias_depth=str(depth),anchor_span=b['span'])
        rows.append(row)
    return rows
