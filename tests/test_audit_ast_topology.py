import copy
import pytest
from app.audit_ast_topology import project_topology,topology_tokens
from app.audit_fixture_catalog import case_source,protocol
from app.audit_web_observation import javascript_projection,encode_successor

def test_structure_is_ordered_without_names_literals_or_answers():
    rows=project_topology('function SecretName(x){return x+"secret-value";}')
    assert rows==project_topology('function Renamed(y){return y+"other-value";}')
    assert 'SecretName' not in str(rows) and 'secret-value' not in str(rows)
    assert rows[0]['parent']==-1 and topology_tokens(rows)[0]=='ast_topology_schema=ordered_named_v1'

def test_implementation_topologies_no_longer_collapse():
    shapes=[topology_tokens(project_topology(case_source(g+':markup'))) for g in protocol()['groups']]
    assert len({tuple(s) for s in shapes})==3
    assert all(javascript_projection(case_source(g+':markup'))['ordered_ast'] for g in protocol()['groups'])

@pytest.mark.parametrize('field,value',[('kind','<script>'),('parent',1000),('depth',99),('children',99)])
def test_corrupt_topology_rejected(field,value):
    rows=project_topology('let x=1;');rows[1][field]=value
    with pytest.raises(ValueError):topology_tokens(rows)

def test_capacity_not_silently_truncated():
    with pytest.raises(ValueError,match='capacity_exceeded'):project_topology('let x=1;'*400)
    with pytest.raises(ValueError,match='parse_error'):project_topology('function {')
