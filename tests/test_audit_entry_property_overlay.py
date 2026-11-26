import json
import pytest
from app.audit_entry_graph_v6 import build_entry_graph as old
from app.audit_entry_property_overlay import build_entry_graph as new, RELATIONS
from app.audit_entry_occurrence_model import validate_overlay, model_projection

def overlay(source):
    return new({'a.js':source}).projection_stats['property_value_constructor_overlay']

def test_original_information_untouched_and_old_model_rejects_new_profile():
    source='const x={get first(){return 1;},second:2};function read(){return x.first;}read();'
    before,after=old({'a.js':source}),new({'a.js':source})
    for attr in ['texts','edges','scopes','pointers','source_hashes']:
        assert getattr(before,attr)==getattr(after,attr)
    for name,value in before.projection_stats.items():
        if name!='entry_profile':assert after.projection_stats[name]==value
    with pytest.raises(ValueError,match='version_mismatch'):validate_overlay(model_projection(after))

def test_selector_relation_distinguishes_values_and_alpha_names_do_not_leak():
    source='const secret={get privateFirst(){return 1;},get privateSecond(){return 2;}};function read(){return secret.SELECTOR;}'
    first=overlay(source.replace('SELECTOR','privateFirst'))
    second=overlay(source.replace('SELECTOR','privateSecond'))
    assert first!=second
    renamed=source.replace('SELECTOR','privateFirst').replace('secret','owner').replace('privateFirst','other').replace('privateSecond','another')
    assert first==overlay(renamed)
    serialized=json.dumps(first)
    assert not any(name in serialized for name in ['secret','privateFirst','privateSecond'])
    assert len([e for e in first['edges'] if e[2]==RELATIONS.index('PROPERTY_VALUE_CANDIDATE')])==2
    assert not first['property_equality_is_receiver_identity'] and not first['trained']

def test_constructor_actuals_not_caller_and_shadowing_local():
    source='class Box{constructor(arg){this.item=arg;}}const supplied={};new Box(supplied);'
    o=overlay(source)
    assert o['constructors'][0]['state']=='local_class_constructor_candidate'
    assert len([e for e in o['edges'] if e[2]==RELATIONS.index('CONSTRUCTOR_ACTUAL_FORMAL_CANDIDATE')])==1
    assert o['constructors'][0]['complete_resolution'] is False

@pytest.mark.parametrize('source,state',[
 ('new Missing(x);','unbound_callee'),
 ('new Box(x);class Box{constructor(arg){}}','before_initialization'),
 ('class Box{constructor(arg){}}Box=Other;new Box(x);','mutable_or_ambiguous_callee'),
 ('class Box extends Parent{constructor(arg){super(arg);}}new Box(x);','inherited_dispatch_unknown'),
 ('class Box{constructor(arg){}}new Box(...x);','argument_shape_unknown'),
 ('class Box{constructor({arg}){}}new Box(x);','argument_shape_unknown'),
 ('class Box{}new Box(x);','implicit_or_ambiguous_constructor_unknown'),
])
def test_unresolved_constructor_is_not_guessed(source,state):
    o=overlay(source)
    assert o['constructors'][0]['state']==state
    assert o['constructors'][0]['target_occurrence'] is None
    assert not any(e[2]==RELATIONS.index('CONSTRUCTOR_ACTUAL_FORMAL_CANDIDATE') for e in o['edges'])

def test_computed_properties_explicit_unknown_and_files_do_not_merge():
    o=overlay('const x={[dynamic]:1};x[dynamic];')
    assert any(p['symbol_slot'] is None and p['key_state']=='dynamic_or_private_unknown' for p in o['properties'])
    assert len([p for p in o['properties'] if p['key_state']=='dynamic_or_private_unknown'])==2
    g=new({'a.js':'const x={same:1};x.same;', 'b.js':'const x={same:2};x.same;'})
    spans=g.projection_stats['source_binding_spans_audit']
    o=g.projection_stats['property_value_constructor_overlay']
    slots={path:{p['symbol_slot'] for p in o['properties'] if spans[p['occurrence']]['file_path']==path} for path in ['a.js','b.js']}
    assert not slots['a.js'] & slots['b.js']

def test_returned_function_is_candidate_not_runtime_proof():
    o=overlay('function make(){return ()=>1;}const reader=make();reader();')
    assert o['calls'][-1]['target_occurrence'] is not None
    assert not o['runtime_execution_proved'] and not o['complete_call_resolution']

def test_ambiguous_return_remains_unknown():
    o=overlay('function make(x){if(x)return ()=>1;return ()=>2;}const reader=make(x);reader();')
    assert o['calls'][-1]['state']=='ambiguous_return_unknown'
    assert o['calls'][-1]['target_occurrence'] is None

def test_class_as_regular_call_and_static_constructor_are_not_bound():
    o=overlay('class Box{static constructor(arg){return arg;}}new Box(x);Box(x);')
    assert o['constructors'][0]['target_occurrence'] is None
    assert o['calls'][-1]['state']=='non_callable_callee_unknown'

def test_equal_property_spelling_does_not_claim_equal_receiver():
    o=overlay('const left={field:1};const right={field:2};left.field;right.field;')
    properties=[p for p in o['properties'] if p['symbol_slot']==0]
    assert len(properties)==4 and len({p['owner_occurrence'] for p in properties})==4
    assert all(p['receiver_identity']=='not_proved' for p in properties)

def test_property_assignment_value_is_candidate_not_taint_or_identity():
    o=overlay('const box={};box.field=value;box.field+=other;')
    assigned=[p for p in o['properties'] if p['role']=='write_value_candidate']
    assert len(assigned)==1 and assigned[0]['value_occurrence'] is not None
    assert assigned[0]['receiver_identity']=='not_proved'
