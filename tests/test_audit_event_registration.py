import pytest
from app.audit_event_registration import registration_observations
from app.audit_entry_graph_v2 import build_entry_graph as v2
from app.audit_entry_graph_v3 import build_entry_graph as v3


def test_inline_named_and_const_alias_have_candidates_not_execution():
    for callback, declaration in [('function(e){}', ''), ('receive', 'function receive(e){}'),
                                  ('alias', 'function receive(e){} const alias=receive;')]:
        result = registration_observations(declaration + 'form.addEventListener("submit",' + callback + ');')
        assert result[0]['binding'] == 'syntactic_candidate'
        assert result[0]['runtime_dispatch'] == 'not_observed'
        assert result[0]['receiver_identity'] == 'not_proved'


@pytest.mark.parametrize('source', [
    'function receive(e){} function setup(receive){form.addEventListener("submit",receive);}',
    'function receive(e){} receive=other;form.addEventListener("submit",receive);',
    'form.addEventListener("submit",alias); const alias=receive;function receive(e){}',
    'const alias=other;const other=alias;form.addEventListener("submit",alias);',
    'form.addEventListener("submit",choices[key]);',
    'function receive(e){} function setup(){let receive;form.addEventListener("submit",receive);}',
    'function receive(e){} function setup(){if(flag){var receive;}form.addEventListener("submit",receive);}',
    'function receive(e){} try{call();}catch({receive}){form.addEventListener("submit",receive);}',
    'function receive(e){} ({receive}=other);form.addEventListener("submit",receive);',
    'function receive(e){} function setup(){class receive{} form.addEventListener("submit",receive);}',
    'function receive(e){} for(let receive of values){form.addEventListener("submit",receive);}',
    'function receive(e){} for(receive of values){form.addEventListener("submit",receive);}',
    'function receive(e){} function setup(){for(var receive of values){} form.addEventListener("submit",receive);}',
])
def test_uncertain_shadowed_mutated_and_computed_stay_unresolved(source):
    assert registration_observations(source)[0]['binding'] == 'unresolved'


def test_new_coordinate_preserves_old_nodes_edges_scopes_and_pointers():
    source = 'function setup(form){function receive(e){} form.addEventListener("submit",receive);} setup(form);'
    old = v2({'a.js': source}); new = v3({'a.js': source})
    n = old.projection_stats['original_node_count']
    assert new.texts[:n] == old.texts[:n]
    assert new.edges == old.edges and new.scopes == old.scopes and new.pointers == old.pointers
    assert any(b'event_registration=observed' in t for t in new.texts[n:])
    assert all(b'event_dispatch=not_observed' in t for t in new.texts[n:])
    assert not new.projection_stats['event_dispatch_proved']


def test_other_api_and_computed_property_not_guessed():
    assert registration_observations('form.on("submit",callback);form[method](callback);') == []


def test_parse_error_rejected():
    with pytest.raises(ValueError, match='parse_error'):
        registration_observations('function broken(')
