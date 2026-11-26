from app.browser_source_flow import analyze_source_flow


def _flow(source):
    return analyze_source_flow(source.encode('utf-8'))


def test_direct_url_input_to_markup_write_is_a_static_candidate_only():
    result = _flow('document.body.innerHTML = location.search;')

    assert result['schema'] == 'bba-browser-source-flow-v3'
    assert result['status'] == 'candidate_paths_observed'
    assert result['analysis_scope'] == (
        'same_script_cpg_reaching_definitions_with_resolved_call_parameters_and_explicit_prototype_sinks')
    assert result['paths'] == [{
        'source_category': 'url_location', 'sink_category': 'dom_markup_write',
        'source_line': 1, 'source_column': 27, 'sink_line': 1, 'sink_column': 1,
        'relation': 'expression_dependency', 'reaching_definition_hops': 0,
        'sanitization': 'absent_in_value_expression', 'control_flow': 'not_evaluated',
    }]


def test_reaching_definition_path_survives_two_local_aliases_without_names():
    result = _flow('''const raw = location.hash;
const value = raw;
document.body.innerHTML = value;''')

    assert result['status'] == 'candidate_paths_observed'
    assert len(result['paths']) == 1
    path = result['paths'][0]
    assert path['source_category'] == 'url_location'
    assert path['sink_category'] == 'dom_markup_write'
    assert (path['source_line'], path['sink_line']) == (1, 3)
    assert path['relation'] == 'reaching_definition'
    assert path['reaching_definition_hops'] == 2
    assert 'raw' not in str(result) and 'location.hash' not in str(result)


def test_reaching_definitions_respect_a_later_constant_overwrite():
    result = _flow('''let value = location.hash;
value = 'fixed text';
document.body.innerHTML = value;''')

    assert result['status'] == 'no_local_path_observed'
    assert result['paths'] == []


def test_comments_strings_text_content_and_non_value_sequence_prefixes_are_not_flows():
    result = _flow('''// location.search -> document.body.innerHTML
const decoy = "location.hash";
document.body.textContent = location.search;
document.body.innerHTML = (location.hash, 'constant');''')

    assert result['status'] == 'no_local_path_observed'
    assert result['paths'] == []


def test_dom_control_value_is_recognized_without_recording_selector_or_value():
    result = _flow("const value = document.querySelector('#private-id').value;\ndocument.body.innerHTML = value;")

    assert result['status'] == 'candidate_paths_observed'
    assert result['paths'][0]['source_category'] == 'dom_input_value'
    assert "private-id" not in str(result)


def test_fetch_json_response_flows_through_resolved_function_parameter_without_tainting_request_args():
    result = _flow('''function render(value) { document.body.innerHTML = value; }
async function submit() {
  const response = await fetch('/echo', {method:'POST',
    body:JSON.stringify({value:document.querySelector('#private-selector').value})});
  const body = await response.json();
  render(body.value);
}''')

    assert result['status'] == 'candidate_paths_observed'
    assert result['paths'] == [{
        'source_category': 'http_response_json', 'sink_category': 'dom_markup_write',
        'source_line': 5, 'source_column': 22, 'sink_line': 1, 'sink_column': 26,
        'relation': 'resolved_call_parameter', 'reaching_definition_hops': 2,
        'sanitization': 'absent_in_value_expression', 'control_flow': 'not_evaluated',
    }]
    assert 'private-selector' not in str(result)


def test_dom_input_inside_unknown_fetch_call_is_not_a_response_return_value():
    result = _flow('''function render(value) { document.body.innerHTML = value; }
async function submit() {
  const response = await fetch('/echo', {method:'POST',
    body:JSON.stringify({value:document.querySelector('#private-selector').value})});
  render(response.statusText);
}''')

    assert result['status'] == 'no_local_path_observed'
    assert result['paths'] == []


def test_known_value_transform_keeps_source_dependency():
    result = _flow('document.body.innerHTML = decodeURIComponent(location.hash);')

    assert result['status'] == 'candidate_paths_observed'
    assert result['paths'][0]['source_category'] == 'url_location'


def test_explicit_proto_member_write_traces_parsed_url_value_as_static_candidate():
    result = _flow('target.__proto__ = JSON.parse(location.hash);')

    assert result['status'] == 'candidate_paths_observed'
    assert result['paths'] == [{
        'source_category': 'url_location', 'sink_category': 'prototype_member_write',
        'source_line': 1, 'source_column': 31, 'sink_line': 1, 'sink_column': 1,
        'relation': 'expression_dependency', 'reaching_definition_hops': 0,
        'sanitization': 'not_evaluated', 'control_flow': 'not_evaluated',
    }]
    assert 'location.hash' not in str(result)
    bracketed = _flow('target["__proto__"] = JSON.parse(location.search);')
    assert bracketed['paths'][0]['sink_category'] == 'prototype_member_write'
    assert bracketed['paths'][0]['source_category'] == 'url_location'


def test_prototype_set_operation_uses_only_prototype_argument_and_follows_alias():
    result = _flow('''const proto = JSON.parse(location.hash);
Object.setPrototypeOf(target, proto);''')

    assert result['status'] == 'candidate_paths_observed'
    assert len(result['paths']) == 1
    path = result['paths'][0]
    assert path['source_category'] == 'url_location'
    assert path['sink_category'] == 'prototype_set_operation'
    assert (path['source_line'], path['sink_line']) == (1, 2)
    assert path['relation'] == 'reaching_definition'
    assert path['reaching_definition_hops'] == 1
    assert _flow('Object.setPrototypeOf(JSON.parse(location.hash), safeProto);')['status'] == 'no_local_path_observed'
    commented = _flow('Object.setPrototypeOf(target, /* ignored syntax */ JSON.parse(location.hash));')
    assert commented['status'] == 'candidate_paths_observed'
    assert commented['paths'][0]['sink_category'] == 'prototype_set_operation'
    reflected = _flow('Reflect.setPrototypeOf(target, JSON.parse(location.hash));')
    assert reflected['paths'][0]['sink_category'] == 'prototype_set_operation'


def test_constructor_prototype_write_is_candidate_but_dynamic_or_lookalike_text_is_not():
    result = _flow('''const data = location.search;
target.constructor.prototype.marker = data;
// Object.setPrototypeOf(target, location.hash)
const decoy = "node.__proto__ = location.hash";''')

    assert result['status'] == 'candidate_paths_observed'
    assert len(result['paths']) == 1
    assert result['paths'][0]['sink_category'] == 'prototype_member_write'
    assert result['paths'][0]['relation'] == 'reaching_definition'
    assert 'constructor' not in str(result) and 'marker' not in str(result)
    safe = _flow('const safe = Object.create(null); safe[location.hash] = "fixed";')
    assert safe['status'] == 'no_local_path_observed'


def test_legacy_v2_transform_scope_is_not_reinterpreted_as_prototype_capable():
    result = _flow('target.innerHTML = location.hash;')
    assert result['schema'] == 'bba-browser-source-flow-v3'
    assert result['paths'][0]['sink_category'] == 'dom_markup_write'


def test_invalid_or_over_capacity_source_is_unavailable_not_safe():
    assert _flow('function {')['status'] == 'unavailable'
    assert analyze_source_flow(b'x' * (1_048_576 + 1)) == {
        'schema': 'bba-browser-source-flow-v3', 'status': 'unavailable',
        'reason': 'source_capacity_exceeded', 'paths': [], 'omitted_path_count': 0,
    }
