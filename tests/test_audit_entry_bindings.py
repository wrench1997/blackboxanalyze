from app.audit_entry_bindings import dynamic_binding_audit

def test_computed_callee_not_a_known_entry():
 r=dynamic_binding_audit('const x=handlers[key]; x(value);')
 assert r['unresolved_dynamic_entry'] and r['dynamic_alias_callee_calls']==1
 assert not r['complete_call_resolution_proved']
 assert 'handlers' not in str(r) and 'value' not in str(r)

def test_dynamic_alias_chain_retains_unknown():
 r=dynamic_binding_audit('const x=handlers[key]; const y=x; y(value);')
 assert r['dynamic_alias_callee_calls']==1 and r['dynamic_bindings']==2

def test_static_call_does_not_prove_general_reachability():
 r=dynamic_binding_audit('function f(x){return x;} f(value);')
 assert not r['unresolved_dynamic_entry'] and not r['complete_call_resolution_proved']

def test_direct_computed_call():
 assert dynamic_binding_audit('handlers[key](value);')['computed_callee_calls']==1
