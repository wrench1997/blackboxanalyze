from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research/website_hybrid_plan_execution_v1/method_ownership_v20'))
from MODIFIED_method_ownership import audit
from app.audit_entry_property_overlay import build_entry_graph

def proof(src):return audit({'input.js':src},build_entry_graph({'input.js':src}))
BASE='class Box{constructor(seed){this.x=seed;}write(ignored,next){this.x=next;}}'

def test_ordered_actual_formal_and_field_owner():
 p=proof(BASE+'const b=new Box(0);b.write(1,2);')
 c=next(x for x in p['calls'] if x['state']=='local_declared_method_candidate')
 assert [x['position'] for x in c['actual_formal']]==[0,1]
 w=next(x for x in p['writes'] if x['formal_index']==1)
 assert w['class']==c['class'] and w['method']==c['method']
 assert c['runtime_receiver_identity']=='not_proved'

def test_distinct_receivers_not_merged():
 p=proof(BASE+'const a=new Box(0);const b=new Box(0);a.write(1,2);b.write(2,1);')
 c=[x for x in p['calls'] if x['state']=='local_declared_method_candidate']
 assert len(c)==2 and c[0]['receiver_binding_declaration']!=c[1]['receiver_binding_declaration']
 assert c[0]['method']==c[1]['method']

def test_spread_does_not_zip_truncate():
 p=proof(BASE+'const a=new Box(0);a.write(...[1,2]);')
 assert p['calls'][-1]['state']=='argument_shape_unknown' and not p['calls'][-1]['actual_formal']

def test_alias_stays_unknown():
 p=proof(BASE+'const a=new Box(0);const alias=a;alias.write(1,2);')
 assert p['calls'][-1]['method'] is None

def test_shadowed_own_method_stays_unknown():
 p=proof('class C{constructor(){this.write=()=>0;}write(x){this.x=x;}}const a=new C();a.write(1);')
 assert p['calls'][-1]['state']=='shadowed_or_ambiguous_method_unknown'

def test_inheritance_stays_unknown():
 p=proof('class P{write(x){this.x=x;}}class C extends P{}const a=new C();a.write(1);')
 assert p['calls'][-1]['method'] is None

def test_getter_not_callable_target():
 p=proof('class C{constructor(){}get write(){return ()=>0;}}const a=new C();a.write();')
 assert p['calls'][-1]['method'] is None

def test_nested_this_not_outer_owner():
 p=proof('class C{constructor(){}write(x){function other(){this.x=x;}other();}}')
 assert p['writes'][0]['state']=='nested_this_unknown' and p['writes'][0]['class'] is None


def test_join_keeps_receiver_and_second_formal():
 p=proof(BASE+'const a=new Box(0);const b=new Box(0);a.write(1,2);b.write(2,1);')
 rows=p['call_field_writes']
 assert len(rows)==2 and all(x['formal_position']==1 for x in rows)
 assert rows[0]['receiver_binding_declaration']!=rows[1]['receiver_binding_declaration']
 assert all(x['runtime_write_executed'] is False for x in rows)
