"""Complete named-AST occurrence overlay; old bytes/nodes/edges stay exact.

Source-only local bindings, not taint/safety/runtime proofs. Actual arguments
remain separate expressions instead of attaching the whole caller to a formal.
No source identifier, literal value, vulnerability label or risk score is exported.
"""
from .js_lexical_dependencies import LexicalIndex,key,formals,walk_owned
from .logic_region_projection import field,FUNCTION_TYPES
from .audit_member_coordinates import member_observations

RELATIONS=('AST_CHILD','AST_PARENT','LEXICAL_DECL_USE','LEXICAL_USE_DECL',
           'LOCAL_CALL_CANDIDATE','LOCAL_CALLEE_CANDIDATE',
           'ACTUAL_FORMAL_CANDIDATE','FORMAL_ACTUAL_CANDIDATE',
           'RETURN_CALL_CANDIDATE','CALL_RETURN_CANDIDATE')


def binding_overlay(files,graph,*,max_occurrences=16384):
    original=graph.projection_stats['original_node_count'];rows=[];edges=[];calls=[];spans=[];binding_offset=0
    for path,source in files.items():
        lexical=LexicalIndex(source);raw=source.encode('utf-8')
        pending=[lexical.tree.root_node];nodes=[]
        while pending:
            node=pending.pop()
            if node.type not in {'comment','hash_bang_line'}:nodes.append(node)
            pending.extend(reversed(node.named_children))
        if len(rows)+len(nodes)>max_occurrences:raise ValueError('binding_overlay_capacity_no_truncation')
        offset=len(rows);ids={key(node):offset+i for i,node in enumerate(nodes)}
        if len(ids)!=len(nodes):raise ValueError('binding_overlay_ambiguous_ast_identity')
        members={tuple(v['span']):v for v in member_observations(source)}
        slots={b.identity:binding_offset+i for i,b in enumerate(lexical.bindings)}
        binding_offset+=len(lexical.bindings)
        def owner(node):
            choices=[i for i in range(original) if graph.pointers[i]['file_path']==path and graph.pointers[i]['start_byte']<=node.start_byte and graph.pointers[i]['end_byte']>=node.end_byte]
            return min(choices,key=lambda i:(graph.pointers[i]['end_byte']-graph.pointers[i]['start_byte'],i)) if choices else None
        def edge(left,right,relation,slot=-1):
            a=ids.get(key(left));b=ids.get(key(right))
            if a is not None and b is not None and a!=b:edges.append((a,b,RELATIONS.index(relation),slot))
        def function(node,at,seen=None):
            if node is None:return None,'missing_callee'
            if node.type in FUNCTION_TYPES:return node,'inline_candidate'
            if node.type!='identifier':return None,'dynamic_receiver_unknown'
            binding=lexical.resolve(node)
            if binding is None:return None,'unbound_callee'
            if binding.writes or len(binding.declarations)!=1:return None,'mutable_or_ambiguous_callee'
            seen=set() if seen is None else seen
            if binding.identity in seen:return None,'alias_cycle'
            seen=seen|{binding.identity}
            declaration=binding.declarations[0]
            if declaration.type in {'function_declaration','generator_function_declaration'} and len(binding.function_values)==1:
                return binding.function_values[0],'local_function_candidate'
            if len(binding.initializers)!=1:return None,'callee_value_unknown'
            value=binding.initializers[0]
            # Unlike the historical helper, don't bind mutable let/var or a
            # temporal-dead-zone alias retrospectively at its later call site.
            if declaration.parent is None or declaration.parent.type!='lexical_declaration' or not raw[declaration.parent.start_byte:declaration.parent.end_byte].lstrip().startswith(b'const '):
                return None,'mutable_callee_unknown'
            if value.end_byte>at:return None,'before_initialization'
            return function(value,value.start_byte,seen)
        for node in nodes:
            i=ids[key(node)];binding=lexical.resolve(node);member=members.get((node.start_byte,node.end_byte))
            observation={'occurrence_id':i,'ast_type':node.type,'original_owner':owner(node),
                         'binding_slot':slots.get(binding.identity) if binding is not None else None,
                         'binding_evidence':'lexical_candidate' if binding is not None else 'not_observed',
                         'receiver_identity':'not_proved','runtime_execution':'not_observed'}
            if member is not None:observation['member_coordinate']={k:v for k,v in member.items() if k!='span'}
            rows.append(observation);spans.append({'occurrence_id':i,'file_path':path,'start_byte':node.start_byte,'end_byte':node.end_byte})
            for slot,child in enumerate(node.named_children):
                edge(node,child,'AST_CHILD',slot);edge(child,node,'AST_PARENT',slot)
            if binding is not None:
                for declaration in binding.declarations:
                    edge(declaration,node,'LEXICAL_DECL_USE');edge(node,declaration,'LEXICAL_USE_DECL')
            if node.type!='call_expression':continue
            target,reason=function(field(node,'function'),node.start_byte)
            candidates=formals(target) if target is not None else []
            args=field(node,'arguments');actuals=list(args.named_children) if args is not None else []
            if target is not None and (any(a.type=='spread_element' for a in actuals) or any(p.type!='identifier' for p in candidates)):
                target=None;reason='argument_shape_unknown'
            calls.append({'call_occurrence':i,'target_occurrence':ids.get(key(target)),
                          'binding':reason,'runtime_execution':'not_observed','complete_resolution':False})
            if target is None:continue
            edge(node,target,'LOCAL_CALL_CANDIDATE');edge(target,node,'LOCAL_CALLEE_CANDIDATE')
            for slot,(actual,formal) in enumerate(zip(actuals,candidates)):
                edge(actual,formal,'ACTUAL_FORMAL_CANDIDATE',slot);edge(formal,actual,'FORMAL_ACTUAL_CANDIDATE',slot)
            body=field(target,'body')
            for returned in walk_owned(body):
                if returned.type=='return_statement':
                    value=next(iter(returned.named_children),None)
                    edge(value,node,'RETURN_CALL_CANDIDATE');edge(node,value,'CALL_RETURN_CANDIDATE')
            if target.type=='arrow_function' and body is not None and body.type!='statement_block':
                edge(body,node,'RETURN_CALL_CANDIDATE');edge(node,body,'CALL_RETURN_CANDIDATE')
    # source spans are audit-side; model-facing rows/edges contain only grammar,
    # anonymous local equality slots, source ownership and public API coordinates.
    return {'ontology':'source_occurrence_binding_v1','relations':list(RELATIONS),'nodes':rows,'edges':sorted(set(edges)),
            'calls':calls,'unowned_occurrences':sum(r['original_owner'] is None for r in rows),
            'runtime_execution_proved':False,'complete_call_resolution':False},spans
