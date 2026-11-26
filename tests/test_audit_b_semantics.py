import pytest
from app.abstract_logic_input import AbstractSyntax
from app.anonymous_logic_projection import build_logic_graph
from app.audit_fixture_catalog import case_source

def tokens(source,profile='class_initializer_v1',**kw):
    return AbstractSyntax(source,syntax_profile=profile,**kw).span(0,len(source.encode()))

def test_class_initializer_is_not_a_prototype_member():
    source='class View { constructor(node){ this.node=node; } }'
    assert b'JS_BUILTIN_PROTOTYPE_KEY' in tokens(source,'legacy_v2')
    value=tokens(source)
    assert value.count(b'JS_CLASS_INITIALIZER')==1
    assert b'JS_BUILTIN_PROTOTYPE_KEY' not in value
    assert b'View' not in value and b'node' not in value

@pytest.mark.parametrize('source',[
 'const value=obj.constructor;',
 'obj.constructor.prototype.flag=value;',
 'const value={constructor(node){return node;}};',
 'class V { static constructor(node){return node;} }',
 'class V { ["constructor"](node){return node;} }',
 'class V { get constructor(){return value;} }',
])
def test_member_object_static_and_computed_remain_sensitive(source):
    assert b'JS_CLASS_INITIALIZER' not in tokens(source)
    assert b'JS_BUILTIN_PROTOTYPE_KEY' in tokens(source)

def test_guard_and_class_initializer_coexist():
    value=tokens("class V { constructor(x){if(x==='constructor')return;this.value=x;} }")
    assert b'JS_CLASS_INITIALIZER' in value and b'PROTOTYPE_EQUALITY_CHECK_GUARD' in value

def test_typescript_constructor():
    assert b'JS_CLASS_INITIALIZER' in tokens('class V { constructor(public value: string){} }',typescript=True)

@pytest.mark.parametrize('name',['"constructor"',"'constructor'",r'"constr\u0075ctor"'])
def test_uncomputed_quoted_constructor_is_initializer(name):
    value=tokens('class V { '+name+'(value){this.value=value;} }')
    assert value.count(b'JS_CLASS_INITIALIZER')==1
    assert b'JS_BUILTIN_PROTOTYPE_KEY' not in value

def test_graph_profile_keeps_relations_and_original_default():
    source=case_source('class_v1:text');files={'input.js':source}
    baseline=build_logic_graph(files,allow_unowned=True)
    explicit=build_logic_graph(files,allow_unowned=True,syntax_profile='legacy_v2')
    repaired=build_logic_graph(files,allow_unowned=True,syntax_profile='class_initializer_v1')
    assert baseline==explicit
    assert baseline.edges==repaired.edges and baseline.scopes==repaired.scopes
    assert baseline.pointers==repaired.pointers and baseline.source_hashes==repaired.source_hashes
    assert sum(t.count(b'JS_CLASS_INITIALIZER') for t in repaired.texts)==2
    assert repaired.projection_stats['syntax_profile']=='class_initializer_v1'
    assert 'syntax_profile' not in baseline.projection_stats

def test_unknown_profile_rejected():
    with pytest.raises(ValueError,match='unknown_syntax_profile'):tokens('x=1;',profile='bad')
    with pytest.raises(ValueError,match='unknown_syntax_profile'):build_logic_graph({'x.js':'x=1;'},syntax_profile='bad')
