"""Source-only lexical dependency overlay; leaves the historical CPG intact.

Function values and invocations are different relations. Dynamic receivers,
shadowed names and reassigned aliases never gain a guessed local CALL edge.
This is evidence extraction, not a sound whole-JavaScript verifier.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field as dataclass_field
from typing import Any

import tree_sitter
from app.logic_region_projection import GRAMMAR, FUNCTION_TYPES, field
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.cpg_engine.ast_dataflow import CPGNode, NodeType


def key(node):
    return (node.start_byte,node.end_byte,node.type) if node is not None else None


def formals(node):
    value=field(node,'parameters') or field(node,'parameter')
    if value is None:
        return []
    return list(value.named_children) if value.type=='formal_parameters' else [value]


def syntax_root(node):
    root=node.ast_node
    if node.node_type==NodeType.GUARD_COND:
        return field(root,'condition')
    if node.node_type==NodeType.LOOP_STMT:
        # Keep iterator binding/collection, but not the whole nested body.
        return field(root,'condition') or field(root,'right')
    if node.node_type in {NodeType.TRY_CONTEXT,NodeType.CLASS_DEF,NodeType.FUNCTION_DEF}:
        return None
    return root


def walk_owned(root):
    if root is None:
        return
    stack=[root]
    while stack:
        node=stack.pop()
        yield node
        if node.type in FUNCTION_TYPES:
            continue
        stack.extend(reversed(node.named_children))


@dataclass
class Scope:
    number: int
    parent: Any
    function_key: Any
    kind: str
    declarations: dict = dataclass_field(default_factory=dict)


@dataclass
class Binding:
    scope: Scope
    name: str
    declarations: list = dataclass_field(default_factory=list)
    initializers: list = dataclass_field(default_factory=list)
    function_values: list = dataclass_field(default_factory=list)
    writes: list = dataclass_field(default_factory=list)
    member_mutated: bool = False

    @property
    def identity(self):
        return (self.scope.number,self.name)


class LexicalIndex:
    def __init__(self,source):
        self.raw=source.encode('utf-8')
        self.tree=tree_sitter.Parser(GRAMMAR).parse(self.raw)
        if self.tree.root_node.has_error:
            raise ValueError('JavaScript syntax errors')
        self.scopes=[]
        self.node_scope={}
        self.bindings=[]
        self.functions={}
        self.array_intrinsic_mutated=False
        self.root=self.new_scope(None,None,'program')
        self._visit(self.tree.root_node,self.root)
        self._record_writes(self.tree.root_node)
        self._propagate_alias_mutations()

    def text(self,node):
        return self.raw[node.start_byte:node.end_byte].decode()

    def new_scope(self,parent,function_key,kind):
        scope=Scope(len(self.scopes),parent,function_key,kind)
        self.scopes.append(scope)
        return scope

    def resolve(self,node):
        if node is None or node.type not in {'identifier','shorthand_property_identifier_pattern','shorthand_property_identifier'}:
            return None
        name=self.text(node)
        scope=self.node_scope.get(key(node),self.root)
        while scope is not None:
            if name in scope.declarations:
                return scope.declarations[name]
            scope=scope.parent
        return None

    def _names(self,pattern):
        if pattern is None:
            return []
        if pattern.type in {'identifier','shorthand_property_identifier_pattern'}:
            return [pattern]
        if pattern.type in {'assignment_pattern','object_assignment_pattern'}:
            return self._names(field(pattern,'left'))
        if pattern.type=='pair_pattern':
            return self._names(field(pattern,'value'))
        return [name for child in pattern.named_children for name in self._names(child)
                if child.type not in {'property_identifier','string','number'}]

    def _declare(self,scope,pattern,declaration,initializer=None,function_value=None):
        for name in self._names(pattern):
            text=self.text(name)
            if text not in scope.declarations:
                scope.declarations[text]=Binding(scope,text)
                self.bindings.append(scope.declarations[text])
            binding=scope.declarations[text]
            binding.declarations.append(declaration)
            # A destructuring binding does not denote the whole initializer.
            if initializer is not None and pattern.type=='identifier':
                binding.initializers.append(initializer)
            if function_value is not None and pattern.type=='identifier':
                binding.function_values.append(function_value)
            self.node_scope[key(name)]=scope

    def _visit(self,node,scope):
        self.node_scope[key(node)]=scope
        if node.type in FUNCTION_TYPES:
            name=field(node,'name')
            if node.type in {'function_declaration','generator_function_declaration'} and name is not None:
                self._declare(scope,name,node,function_value=node)
            child_scope=self.new_scope(scope,key(node),'function')
            self.functions[key(node)]=node
            self.node_scope[key(node)]=child_scope
            if node.type=='function_expression' and name is not None:
                self._declare(child_scope,name,node,function_value=node)
            for param in formals(node):
                self._declare(child_scope,param,param)
                self._visit(param,child_scope)
            body=field(node,'body')
            if body is not None:
                self._visit(body,child_scope)
            return
        if node.type in {'statement_block','for_statement','for_in_statement','catch_clause'}:
            scope=self.new_scope(scope,scope.function_key,'block')
            self.node_scope[key(node)]=scope
            if node.type=='catch_clause':
                param=field(node,'parameter')
                if param is not None:
                    self._declare(scope,param,param)
            if node.type=='for_in_statement':
                left=field(node,'left')
                kind_node=field(node,'kind')
                if kind_node is not None and left is not None:
                    target=scope
                    if self.text(kind_node)=='var':
                        while target.kind=='block': target=target.parent
                    self._declare(target,left,left)
        if node.type=='variable_declarator':
            pattern=field(node,'name')
            value=field(node,'value')
            target=scope
            if node.parent is not None and node.parent.type=='variable_declaration':
                while target.kind=='block': target=target.parent
            fn=value if value is not None and value.type in FUNCTION_TYPES else None
            self._declare(target,pattern,node,value,fn)
        if node.type=='class_declaration':
            name=field(node,'name')
            if name is not None:
                self._declare(scope,name,node)
        for child in node.named_children:
            self._visit(child,scope)

    def _record_writes(self,root):
        stack=[root]
        while stack:
            node=stack.pop()
            deleting=node.type=='unary_expression' and self.text(node).lstrip().startswith('delete ')
            if node.type in {'assignment_expression','augmented_assignment_expression','update_expression'} or deleting:
                target=field(node,'left') or field(node,'argument')
                if target is not None:
                    binding=self.resolve(target)
                    if binding is not None:
                        binding.writes.append(node)
                    elif target.type in {'member_expression','subscript_expression'}:
                        base=field(target,'object')
                        if self._array_prototype(base) or self._array_prototype(target):
                            self.array_intrinsic_mutated=True
                        binding=self.resolve(base)
                        if binding is not None:
                            binding.member_mutated=True
            if node.type=='call_expression':
                # Escaped values may be mutated by a callee, including
                # Object.defineProperty/setPrototypeOf and unknown callbacks.
                arguments=field(node,'arguments')
                for argument in arguments.named_children if arguments else ():
                    if self._array_prototype(argument):
                        self.array_intrinsic_mutated=True
                    binding=self.resolve(argument)
                    if binding is not None:
                        binding.member_mutated=True
            stack.extend(node.named_children)

    def _array_prototype(self,node,visited=None):
        if node is None:
            return False
        binding=self.resolve(node)
        if binding is not None:
            visited=set() if visited is None else set(visited)
            if binding.identity in visited or len(binding.initializers)!=1:
                return False
            visited.add(binding.identity)
            return self._array_prototype(binding.initializers[0],visited)
        if node.type not in {'member_expression','subscript_expression'}:
            return False
        obj=field(node,'object'); prop=field(node,'property') or field(node,'index')
        return (obj is not None and prop is not None and self.text(prop).strip('\"\'')=='prototype'
                and obj.type=='identifier' and self.text(obj)=='Array' and self.resolve(obj) is None)

    def _propagate_alias_mutations(self):
        aliases=defaultdict(set)
        by_id={b.identity:b for b in self.bindings}
        for binding in self.bindings:
            for initializer in binding.initializers:
                other=self.resolve(initializer)
                if other is not None:
                    aliases[binding.identity].add(other.identity)
                    aliases[other.identity].add(binding.identity)
        pending=[b.identity for b in self.bindings if b.member_mutated]
        seen=set(pending)
        while pending:
            for other in aliases[pending.pop()]:
                if other not in seen:
                    seen.add(other); pending.append(other)
                    by_id[other].member_mutated=True

    def function_value(self,node,visited=None):
        if node is None:
            return None
        if node.type in FUNCTION_TYPES:
            return key(node)
        binding=self.resolve(node)
        if binding is None or binding.writes or len(binding.declarations)!=1:
            return None
        visited=set() if visited is None else set(visited)
        if binding.identity in visited:
            return None
        visited.add(binding.identity)
        if len(binding.function_values)==1:
            return key(binding.function_values[0])
        if len(binding.initializers)==1:
            return self.function_value(binding.initializers[0],visited)
        return None

    def array_receiver(self,node,visited=None):
        if node is None or self.array_intrinsic_mutated:
            return False
        if node.type=='array':
            return True
        binding=self.resolve(node)
        if binding is None or binding.writes or binding.member_mutated or len(binding.initializers)!=1:
            return False
        visited=set() if visited is None else set(visited)
        if binding.identity in visited:
            return False
        visited.add(binding.identity)
        return self.array_receiver(binding.initializers[0],visited)


class DependencyGraph:
    """AST lexical facts plus native local CFG/DFG; no legacy guessed CALLs."""
    def __init__(self,source,file_path=''):
        self.source=source
        self.lexical=LexicalIndex(source)
        self.graph=JavaScriptCPGBuilder(source,file_path=file_path).build()
        if self.graph.diagnostics:
            raise ValueError('native CPG diagnostics')
        self.nodes=self.graph.nodes
        self.function_ids={key(n.ast_node):n.node_id for n in self.nodes.values() if n.node_type==NodeType.FUNCTION_DEF}
        self.owners={n.node_id:self.owner(n.ast_node) for n in self.nodes.values()}
        self._fill_arrow_facts()
        self.by_owner=defaultdict(list)
        self.by_ast=defaultdict(list)
        for node in self.nodes.values():
            self.by_owner[self.owners[node.node_id]].append(node.node_id)
            self.by_ast[key(node.ast_node)].append(node.node_id)
        self.parameters={fn: sorted((i for i in ids if self.nodes[i].node_type==NodeType.PARAMETER),
                                   key=lambda i:self.nodes[i].start_byte) for fn,ids in self.by_owner.items()}
        self.returns={fn:[i for i in ids if self.nodes[i].node_type==NodeType.RETURN_VAL] for fn,ids in self.by_owner.items()}
        self.relations=set()
        self.dependencies=defaultdict(set)
        self.invocations=defaultdict(set)
        self.unknown=defaultdict(list)
        self._relations()

    def owner(self,ast):
        scope=self.lexical.node_scope.get(key(ast))
        return scope.function_key if scope else None

    def _add_node(self,ast,kind,owner):
        node_id=max(self.nodes,default=0)+1
        fn=self.nodes.get(self.function_ids.get(owner))
        node=CPGNode(node_id,ast,kind,ast.start_point[0]+1,self.lexical.text(ast),
                     scope_qualname=fn.scope_qualname if fn else '',start_byte=ast.start_byte,end_byte=ast.end_byte,
                     end_line=ast.end_point[0]+1,ast_type=ast.type)
        self.nodes[node_id]=node; self.owners[node_id]=owner
        return node_id

    def _fill_arrow_facts(self):
        for fn,node in self.lexical.functions.items():
            if fn not in self.function_ids:
                continue
            existing={(key(n.ast_node),n.node_type) for n in self.nodes.values() if self.owners[n.node_id]==fn}
            for param in formals(node):
                if (key(param),NodeType.PARAMETER) not in existing:
                    self._add_node(param,NodeType.PARAMETER,fn)
            body=field(node,'body')
            if node.type=='arrow_function' and body is not None and body.type!='statement_block':
                if not any(kind==NodeType.RETURN_VAL for _,kind in existing):
                    self._add_node(body,NodeType.RETURN_VAL,fn)

    def relation(self,source,target,kind,slot=-1):
        if source in self.nodes and target in self.nodes:
            self.relations.add((source,target,kind,slot))

    def _local_identities(self,node):
        result=set()
        for ast in walk_owned(syntax_root(node)):
            binding=self.lexical.resolve(ast)
            if binding is not None:
                result.add(binding.identity)
        return result

    def _relations(self):
        identities={i:self._local_identities(n) for i,n in self.nodes.items()}
        for edge in self.graph.edges:
            if edge.edge_type=='CFG' and self.owners[edge.source_id]==self.owners[edge.target_id]:
                self.relation(edge.source_id,edge.target_id,'CFG')
            elif edge.edge_type=='DFG' and self.owners[edge.source_id]==self.owners[edge.target_id] and identities[edge.source_id]&identities[edge.target_id]:
                self.relation(edge.source_id,edge.target_id,'DFG')
        for node in list(self.nodes.values()):
            root=syntax_root(node)
            for ast in walk_owned(root):
                if ast.type in {'identifier','shorthand_property_identifier'}:
                    binding=self.lexical.resolve(ast)
                    if binding is not None:
                        for declaration in binding.declarations:
                            for target in self.by_ast.get(key(declaration),()):
                                if target!=node.node_id:
                                    self.dependencies[node.node_id].add(target)
                                    self.relation(target,node.node_id,'LEXICAL_DEF')
                        if binding.writes:
                            self.unknown[node.node_id].append('mutable_binding')
                if ast.type!='call_expression':
                    continue
                expression=field(ast,'function')
                target=self.lexical.function_value(expression)
                if target in self.function_ids:
                    self._call(node,ast,target,'CALL')
                else:
                    self.unknown[node.node_id].append('unresolved_call')
                arguments=field(ast,'arguments')
                for position,argument in enumerate(arguments.named_children if arguments else []):
                    fn=self.lexical.function_value(argument)
                    if fn not in self.function_ids:
                        continue
                    fid=self.function_ids[fn]
                    self.dependencies[node.node_id].update(self.by_owner[fn])
                    self.relation(node.node_id,fid,'FUNCTION_REF',position)
                    # Generic function-value dependencies remain visible even
                    # when invocation/argument mapping cannot be proven.
                    receiver=field(expression,'object')
                    prop=field(expression,'property')
                    method=self.lexical.text(prop) if prop is not None else ''
                    if position==0 and method in {'filter','some','every','map','forEach'} and self.lexical.array_receiver(receiver):
                        self._call(node,ast,fn,'CALLBACK_CALL',callback=True)
                    else:
                        self.unknown[node.node_id].append('unproven_callback_invocation')

    def _call(self,node,ast,fn,kind,callback=False):
        fid=self.function_ids[fn]
        self.invocations[node.node_id].add(fn)
        self.dependencies[node.node_id].update(self.by_owner[fn])
        self.relation(node.node_id,fid,kind)
        arguments=field(ast,'arguments')
        actuals=list(arguments.named_children) if arguments else []
        for slot,parameter in enumerate(self.parameters.get(fn,())):
            if (callback and slot<3) or (not callback and slot<len(actuals)):
                self.relation(node.node_id,parameter,'CALLBACK_PARAM' if callback else 'PARAM_IN',slot)
        for returned in self.returns.get(fn,()):
            self.relation(returned,node.node_id,'CALLBACK_RETURN' if callback else 'RETURN')

    def closure(self,seeds,max_nodes=20000):
        included=set(seeds)
        pending=list(seeds)
        while pending:
            current=pending.pop()
            for target in self.dependencies.get(current,()):
                if target not in included:
                    included.add(target); pending.append(target)
                    if len(included)>max_nodes:
                        raise ValueError('explicit dependency node capacity exceeded')
        return included
