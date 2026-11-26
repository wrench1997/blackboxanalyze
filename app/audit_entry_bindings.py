"""AST evidence of dynamic callee bindings; not a complete call resolver.
Names are used locally for analysis and never returned as model features.
Unobserved/ambiguous bindings are not negative security evidence.
"""
def dynamic_binding_audit(source):
 import tree_sitter,tree_sitter_javascript
 raw=source.encode();root=tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language())).parse(raw).root_node
 if root.has_error:raise ValueError('entry_binding_parse_error')
 nodes=[];stack=[root]
 while stack:
  n=stack.pop();nodes.append(n);stack.extend(n.named_children)
 dynamic=set();aliases=[]
 for n in nodes:
  if n.type!='variable_declarator':continue
  name=n.child_by_field_name('name');value=n.child_by_field_name('value')
  if name is None or name.type!='identifier' or value is None:continue
  key=raw[name.start_byte:name.end_byte]
  if value.type=='subscript_expression':dynamic.add(key)
  elif value.type=='identifier':aliases.append((key,raw[value.start_byte:value.end_byte]))
 # Bounded def-use propagation; no alias expansion into arbitrary source values.
 for _ in range(len(aliases)+1):
  before=len(dynamic)
  dynamic.update(a for a,b in aliases if b in dynamic)
  if len(dynamic)==before:break
 direct=indirect=0
 for n in nodes:
  if n.type!='call_expression':continue
  function=n.child_by_field_name('function')
  if function is None:continue
  direct+=function.type=='subscript_expression'
  indirect+=function.type=='identifier' and raw[function.start_byte:function.end_byte] in dynamic
 return {'schema':'bba-dynamic-binding-audit-v1','computed_callee_calls':direct,
   'dynamic_alias_callee_calls':indirect,'dynamic_bindings':len(dynamic),
   'unresolved_dynamic_entry':bool(direct or indirect),
   'complete_call_resolution_proved':False,'scope_shadowing_resolved':False,
   'inference_authority':False}
