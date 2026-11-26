import copy
import pytest
from app.audit_entry_graph_v5 import build_entry_graph as old
from app.audit_entry_graph_v6 import build_entry_graph as new
from app.audit_entry_binding_overlay import RELATIONS


def overlay(source):return new({'a.js':source}).projection_stats['source_binding_overlay']


def test_original_bytes_nodes_edges_scopes_are_untouched():
    source='function receive(x){return x.value;}const data=make();receive(data);'
    before=old({'a.js':source});after=new({'a.js':source})
    for name in ['texts','edges','scopes','pointers','source_hashes']:assert getattr(before,name)==getattr(after,name)
    for key,value in before.projection_stats.items():
        if key!='entry_profile':assert after.projection_stats[key]==value
    assert after.projection_stats['entry_profile']=='source_scope_entry_v6'


def test_actual_expression_not_entire_caller_and_return_binding():
    g=new({'a.js':'function take(x,y){return x;}take(left.value,right.checked);'})
    o=g.projection_stats['source_binding_overlay'];spans={n['occurrence_id']:n for n in g.projection_stats['source_binding_spans_audit']}
    actuals=[e for e in o['edges'] if e[2]==RELATIONS.index('ACTUAL_FORMAL_CANDIDATE')]
    assert len(actuals)==2 and [e[3] for e in actuals]==[0,1]
    assert all(o['nodes'][e[0]]['ast_type']=='member_expression' and o['nodes'][e[1]]['ast_type']=='identifier' for e in actuals)
    assert len({spans[e[0]]['start_byte'] for e in actuals})==2
    assert any(e[2]==RELATIONS.index('RETURN_CALL_CANDIDATE') for e in o['edges'])


@pytest.mark.parametrize('source',['function f(x){return x;}function g(f){f(value);}',
    'function f(x){return x;}let alias=f;alias(value);',
    'const alias=target;const target=(x)=>x;alias(value);',
    'let alias=(x)=>x;alias(value);','alias(value);const alias=(x)=>x;',
    'const alias=(x)=>x;alias=other;alias(value);',
    'object.method(value);','function f(x){return x;}f(...values);',
    'function f({x}){return x;}f(value);'])
def test_unknown_callees_do_not_gain_actual_formal_edges(source):
    o=overlay(source)
    assert not any(e[2]==RELATIONS.index('ACTUAL_FORMAL_CANDIDATE') for e in o['edges'])
    assert all(c['target_occurrence'] is None and not c['complete_resolution'] for c in o['calls'])


def test_immutable_alias_candidate_and_no_event_invocation_guess():
    o=overlay('function receive(x){return x;}const alias=receive;alias(value);form.addEventListener("submit",receive);')
    assert sum(c['target_occurrence'] is not None for c in o['calls'])==1
    assert all(c['runtime_execution']=='not_observed' for c in o['calls'])
    assert not o['runtime_execution_proved'] and not o['complete_call_resolution']


def test_private_spelling_literal_value_and_capacity():
    source='function privateHandler(secretName){return secretName;}privateHandler("privateValue");'
    import json
    encoded=json.dumps(overlay(source))
    for literal in ['privateHandler','secretName','privateValue']:assert literal not in encoded
    with pytest.raises(ValueError,match='capacity_no_truncation'):new({'a.js':source},max_occurrences=2)


def test_cross_file_binding_slots_do_not_collide():
    graph=new({'a.js':'function f(a){return a;}f(x);','b.js':'function f(a){return a;}f(x);'})
    o=graph.projection_stats['source_binding_overlay'];spans=graph.projection_stats['source_binding_spans_audit']
    slots={p:{n['binding_slot'] for n,s in zip(o['nodes'],spans) if s['file_path']==p and n['binding_slot'] is not None} for p in ['a.js','b.js']}
    assert slots['a.js'] and slots['b.js'] and not slots['a.js']&slots['b.js']
