import json

from app.browser_source_analysis import MAX_SCRIPT_BYTES
from app.browser_source_cpg import project_script, PROFILE, MAX_CPG_SOURCE_BYTES


def test_existing_cpg_produces_anonymous_model_input_with_explicit_gaps():
    source = b"function display(privateArgument){const privateValue=privateArgument; node.innerHTML=privateValue;}"
    result = project_script(source)
    summary, model_input = result['summary'], result['model_input']
    assert summary['profile'] == PROFILE and summary['status'] == 'projected'
    assert summary['node_count'] == len(model_input['texts']) > 0
    assert summary['edge_count'] == len(model_input['edges'])
    assert summary['relation_counts'].get('DFG', 0) > 0
    assert summary['cross_script_binding'] == 'not_evaluated'
    assert summary['model_binding'] == 'not_registered'
    assert summary['lexical_coverage'] == 'complete'
    assert summary['source_terminal_count'] == summary['owned_terminal_count']
    assert summary['unowned_terminal_count'] == 0
    assert set(model_input) == {'texts', 'edges', 'scopes', 'guards'}
    decoded = ' '.join(bytes.fromhex(t).decode() for t in model_input['texts'])
    assert 'privateArgument' not in decoded and 'privateValue' not in decoded
    assert 'privateArgument' not in json.dumps(summary)


def test_cpg_does_not_convert_dynamic_unknown_or_constant_text_into_verdict():
    dynamic = project_script(b"function inspect(value){eval(value);}")
    assert dynamic['summary']['status'] == 'projected'
    assert 'opaque_semantics' in dynamic['summary']['known_gaps']
    for source in (b"node.textContent=input", b"node.innerHTML='constant'"):
        result = project_script(source)
        assert result['summary']['status'] == 'projected'
        assert 'vulnerable' not in json.dumps(result['summary'])
    empty = project_script(b'')
    assert empty['summary']['status'] == 'unavailable' and empty['model_input'] is None


def test_pathologically_nested_browser_source_is_rejected_before_recursive_cpg_walk():
    # This shape previously drove the recursive CPG walk into RecursionError;
    # browser source must become an explicit unavailable observation instead.
    depth = 70
    source = ("".join(f"function f{i}(){{" for i in range(depth))
              + "return 1;" + "}" * depth).encode()
    result = project_script(source)
    assert result['summary']['status'] == 'unavailable'
    assert result['summary']['reason'] == 'ast_depth_limit'
    assert result['summary']['model_binding'] == 'not_registered'
    assert result['model_input'] is None


def test_bounded_cpg_window_preserves_a_large_benign_page_script():
    source = '\n'.join(
        f'function render_{i}(value) {{ const item_{i}=value; node.textContent=item_{i}; return item_{i}; }}'
        for i in range(500)).encode()
    result = project_script(source)
    summary, model_input = result['summary'], result['model_input']
    assert summary['status'] == 'projected'
    assert summary['node_count'] == 3000
    assert summary['edge_count'] == 6000
    assert summary['lexical_coverage'] == 'complete'
    assert summary['unowned_terminal_count'] == 0
    assert summary['model_binding'] == 'not_registered'
    assert set(model_input) == {'texts', 'edges', 'scopes', 'guards'}
    assert 'render_0' not in json.dumps(model_input)


def test_cpg_byte_limit_matches_browser_source_cap_without_truncating():
    assert MAX_CPG_SOURCE_BYTES == MAX_SCRIPT_BYTES
    source = ("/*" + "x" * 300_000 + "*/\nnode.textContent=value;").encode()
    result = project_script(source)
    assert result['summary']['status'] == 'projected'
    assert result['summary']['model_binding'] == 'not_registered'
    assert result['summary']['lexical_coverage'] == 'complete'
    assert result['summary']['source_terminal_count'] == result['summary']['owned_terminal_count']
    assert len(result['model_input']['texts']) < 100
    too_large = project_script(b"/*" + b"x" * 1_048_577 + b"*/")
    assert too_large['summary']['status'] == 'unavailable'
    assert too_large['summary']['reason'] == 'source_capacity_exceeded'


def test_gap_location_diagnostics_are_opt_in_and_never_include_source_text():
    source = b"privateA ? privateB : 'secret';"
    normal = project_script(source)['summary']
    diagnostic = project_script(source, include_gap_locations=True)['summary']
    assert 'unowned_terminal_preview' not in normal
    assert len(diagnostic['unowned_terminal_preview']) == 2
    assert 'privateA' not in json.dumps(diagnostic)
    assert 'secret' not in json.dumps(diagnostic)


def test_lexical_declaration_groups_preserve_top_level_kind_and_multi_declarator_shape():
    source = b"const privateA=1, privateB=2; let privateC='secret'; var privateD=3;"
    result = project_script(source)
    summary, model_input = result['summary'], result['model_input']
    decoded = ' '.join(bytes.fromhex(text).decode() for text in model_input['texts'])
    assert summary['profile'] == PROFILE
    assert summary['lexical_declaration_group_count'] == 3
    assert summary['lexical_declaration_group_omitted_count'] == 0
    assert summary['lexical_coverage'] == 'complete'
    assert summary['source_terminal_count'] == summary['owned_terminal_count']
    assert summary['unowned_terminal_count'] == 0
    assert summary['relation_counts']['AST_PARENT'] >= 4
    assert 'DECLARATION_KIND_CONST' in decoded
    assert 'DECLARATION_KIND_LET' in decoded
    assert 'DECLARATION_KIND_VAR' in decoded
    assert 'DECLARATOR_COUNT_2' in decoded and 'DECLARATOR_SEPARATOR_PRESENT' in decoded
    assert all(value not in decoded for value in ('privateA', 'privateB', 'privateC', 'privateD', 'secret'))
