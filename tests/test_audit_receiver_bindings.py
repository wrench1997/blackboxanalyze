import pytest
from app.audit_receiver_bindings import receiver_bindings
from app.audit_entry_graph_v4 import build_entry_graph as v4
from app.audit_entry_graph_v5 import build_entry_graph as v5


def test_const_alias_anchor_equal_but_identity_not_proved():
    rows=receiver_bindings('const control=factory();const alias=control;control.value;alias.checked;')
    assert rows[0]['receiver_anchor']==rows[1]['receiver_anchor']
    assert rows[0]['receiver_alias_depth']=='0' and rows[1]['receiver_alias_depth']=='1'
    assert all(r['receiver_origin']=='call_expression' and r['receiver_identity']=='not_proved' for r in rows)


@pytest.mark.parametrize('source,reason',[
 ('let x=make();x.value;','mutable_unknown'),('const x=make();x=other;x.value;','mutation_observed'),
 ('x.value;const x=make();','before_initialization'),('const x=y;const y=x;x.value;','before_initialization'),
 ('function f(x){x.value;}','slot_observed'),('function f(){var x;x.value;}','mutable_unknown'),
 ('function f(){if(flag){var x;}x.value;}','mutable_unknown'),('for(let x of xs){x.value;}','loop_unknown'),
 ('try{}catch(x){x.value;}','catch_unknown'),('const {x}=object;x.value;','pattern_unknown'),
 ('const x=make();function f(x){x.value;}','slot_observed'),('proxy.value;','unbound_identifier'),
 ('const x=make();function f(){class x{} x.value;}','declaration_unknown'),
 ('const x=make();for(x of xs){}x.value;','mutation_observed'),
])
def test_conservative_binding_reason(source,reason):
    row=receiver_bindings(source)[-1];assert row['receiver_binding']==reason
    assert row['receiver_identity']=='not_proved' and row['runtime_effect']=='not_proved'


def test_private_renaming_invariant_and_graph_prefix_preserved():
    sources=['const secretControl=factory();const secretAlias=secretControl;secretAlias.value;',
             'const renamed=factory();const other=renamed;other.value;']
    assert v5({'a.js':sources[0]}).texts==v5({'a.js':sources[1]}).texts
    old=v4({'a.js':sources[0]});new=v5({'a.js':sources[0]})
    assert new.edges==old.edges and new.scopes==old.scopes and new.pointers==old.pointers
    assert all(b.startswith(a) for a,b in zip(old.texts,new.texts))
    assert 'secretControl' not in repr(new.projection_stats['receiver_binding_audit'])


def test_parameter_never_falls_through_to_outer_const():
    rows=receiver_bindings('const x=make();function f(x){x.value;}x.value;')
    assert rows[0]['receiver_origin']=='parameter' and rows[1]['receiver_origin']=='call_expression'
    assert rows[0]['receiver_anchor']!=rows[1]['receiver_anchor']


def test_alias_initialization_cannot_read_future_binding():
    row=receiver_bindings('const alias=root;const root=make();alias.value;')[0]
    assert row['receiver_binding']=='before_initialization'
    assert row['receiver_anchor']=='not_observed'


def test_self_alias_cycle_is_unresolved_without_anchor():
    row=receiver_bindings('const x=x;x.value;')[0]
    assert row['receiver_binding']=='alias_cycle' and row['receiver_anchor']=='not_observed'
