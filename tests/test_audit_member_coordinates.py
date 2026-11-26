import pytest
from app.audit_member_coordinates import member_observations,INVENTORY
from app.audit_entry_graph_v3 import build_entry_graph as v3
from app.audit_entry_graph_v4 import build_entry_graph as v4


def test_value_checked_collision_eliminated_without_source_proof():
    a={'a.js':'function read(x){return x.value;}'};b={'a.js':'function read(x){return x.checked;}'}
    assert v3(a).texts==v3(b).texts
    assert v4(a).texts!=v4(b).texts
    for source in [a['a.js'],b['a.js']]:
        row=member_observations(source)[0]
        assert row['receiver_identity']=='not_proved' and row['source_effect']=='not_proved'


@pytest.mark.parametrize('source',[
 'const x=document.getElementById("i"); x.value;',
 'function f(document){return document.value;}',
 'const x={value:1}; x.value;',
 'const x=proxy; x.value;',
 'function f(x){return x[method];}',
 'function f(x){return x["value"];}'])
def test_all_receivers_remain_unproved(source):
    rows=member_observations(source)
    assert rows and all(r['receiver_identity']=='not_proved' and r['source_effect']=='not_proved' for r in rows)


@pytest.mark.parametrize('expression,operation',[('x.value','read'),('x.value=other','write'),('x.value+=other','read_write'),('x.value++','read_write'),('delete x.value','delete'),('x.getItem(key)','call')])
def test_operation_axis(expression,operation):
    assert member_observations(expression+';')[0]['operation']==operation


def test_preserves_all_original_graph_prefixes_and_coordinates():
    source='function f(x){return x.value;} const el=document.querySelector(".private"); el.addEventListener("change",f);'
    old=v3({'a.js':source});new=v4({'a.js':source})
    assert old.edges==new.edges and old.scopes==new.scopes and old.pointers==new.pointers
    assert len(old.texts)==len(new.texts) and all(b.startswith(a) for a,b in zip(old.texts,new.texts))
    assert new.projection_stats['member_observation_count']==3
    assert b'.private' not in b' '.join(new.texts)


def test_inventory_all_members_have_distinct_coordinate_and_unknowns_do_not_leak():
    rows=[member_observations('object.'+name+';')[0] for names in INVENTORY.values() for name in names]
    assert len({r['public_member'] for r in rows})==len(rows)
    for source in ['x.privateSecret;', 'x[privateSecret];','x["privateSecret"];']:
        rows=member_observations(source)
        assert rows[0]['public_member']=='unknown' and 'privateSecret' not in repr(rows)


def test_optional_and_computed_are_distinct_not_resolved():
    rows=member_observations('x.value;x?.value;x["value"];x[key];')
    assert rows[1]['optional_access']=='observed'
    assert rows[2]['access_style']=='computed_literal' and rows[2]['public_member']=='value'
    assert rows[3]['access_style']=='computed' and rows[3]['public_member']=='unknown'


def test_parse_error_rejected():
    with pytest.raises(ValueError,match='parse_error'):member_observations('function (')
