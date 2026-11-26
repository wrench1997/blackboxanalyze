from app.audit_ast_topology import declared_topology_inventory,MAX_NODES,MAX_DEPTH,project_topology,topology_tokens

def test_inventory_is_grammar_not_program_sample():
 tokens,c=declared_topology_inventory()
 assert c['sample_programs_used']==c['heldout_rows_used']==0
 assert c['fit_source']=='grammar_and_declared_bounds_only'
 assert len(tokens)==3+len(c['named_kinds'])+2*MAX_NODES+MAX_DEPTH+1
 assert len(tokens)==len(set(tokens))
 assert len(c['grammar_binary_sha256'])==64

def test_every_bounded_structural_coordinate_declared():
 tokens,_=declared_topology_inventory();s=set(tokens)
 assert all(f'ast_parent={i}' in s for i in range(-1,MAX_NODES-1))
 assert all(f'ast_depth={i}' in s for i in range(MAX_DEPTH+1))
 assert all(f'ast_children={i}' in s for i in range(MAX_NODES))
 assert f'ast_parent={MAX_NODES-1}' not in s and f'ast_depth={MAX_DEPTH+1}' not in s

def test_parser_named_grammar_covers_arbitrary_supported_topology():
 inventory,_=declared_topology_inventory()
 tokens=topology_tokens(project_topology('const x={read(){return function(){return 1;};}};'))
 assert set(tokens)<=set(inventory)

def test_topology_rejects_unknown_grammar_shaped_kinds_and_out_of_range_children():
 import pytest
 with pytest.raises(ValueError,match='invalid_ast_topology'):
  topology_tokens([{'kind':'made_up_node','parent':-1,'depth':0,'children':0}])
 with pytest.raises(ValueError,match='invalid_ast_capacity'):
  topology_tokens([{'kind':'program','parent':-1,'depth':0,'children':MAX_NODES}])

def test_topology_requires_preorder_parent_links():
 import pytest
 rows=[
  {'kind':'program','parent':-1,'depth':0,'children':2},
  {'kind':'statement_block','parent':0,'depth':1,'children':1},
  {'kind':'identifier','parent':0,'depth':1,'children':0},
  {'kind':'identifier','parent':1,'depth':2,'children':0},
 ]
 with pytest.raises(ValueError,match='invalid_ast_parent'):
  topology_tokens(rows)
