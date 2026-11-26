"""Local, source-bound frontend surface inventory. Raw code never enters events.

Surfaces locate syntax worth investigating; they are not data-flow proofs or
vulnerability verdicts. This collector does not contact a website or a model.
"""
from __future__ import annotations

import hashlib
import base64
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
import uuid
from .http_history_projection import safe_route_path
from .browser_source_library_crossing import locate as _locate_library_sink

MAX_SCRIPT_BYTES = 1_048_576
MAX_TOTAL_BYTES = 8_388_608
RUNTIME_URL_MISSING_SOURCE_KIND = 'runtime_url_missing_main_frame'
_RUNTIME_URL_MISSING_PATH = re.compile(
    r'/__runtime__/url-missing-main-frame/([1-9][0-9]?)\.js\Z')
DOM_INLINE_SOURCE_KIND = 'dom_inline_script'
_DOM_INLINE_SOURCE_PATH = re.compile(r'/__dom__/inline-script/([1-9][0-9]?)\.js\Z')
# A script the page loaded from a URL: `<script src=...>`. This is where nearly all
# real-site logic lives -- jQuery, framework runtimes, the site's own bundle -- and until
# now the capture schema had no way to say "this source came from a URL", so every
# external script was silently dropped and `script_count` counted inline scripts only.
# Measured on books.toscrape.com: 7 external scripts (jQuery 1.9.1 among them) never
# reached the analyzer.
EXTERNAL_SOURCE_KIND = 'external_script'
_EXTERNAL_SOURCE_PATH = re.compile(r'/__external__/script/([1-9][0-9]?)\.js\Z')
DOM_FIELDS = {'element_count', 'form_count', 'control_count', 'link_count',
              'script_element_count', 'inline_event_handler_count'}
MAX_STRUCTURE_ITEMS = 4096
MAX_FORM_INVENTORY = 32
FORM_CONTROL_TYPES = frozenset({'text', 'password', 'email', 'search', 'url_input', 'tel',
    'number', 'hidden', 'checkbox', 'radio', 'file', 'submit', 'image', 'reset',
    'button', 'select_one', 'select_multiple', 'textarea', 'other'})
FORM_SUBMITTER_OVERRIDES = frozenset({'formaction', 'formmethod', 'formenctype'})
SAFE_ATTRIBUTES = frozenset({'id', 'class', 'type', 'name', 'role', 'aria-label',
                             'href', 'src', 'method', 'action', 'value', 'integrity'})
SAFE_TAGS = frozenset({'a', 'article', 'aside', 'body', 'button', 'div', 'fieldset',
    'footer', 'form', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'head', 'header', 'html',
    'img', 'input', 'label', 'legend', 'li', 'link', 'main', 'meta', 'nav', 'option',
    'other', 'p', 'script', 'section', 'select', 'span', 'style', 'table', 'textarea', 'title', 'ul'})
SAFE_ROLES = frozenset({'button', 'checkbox', 'form', 'link', 'main', 'navigation',
                        'radio', 'search', 'tab', 'textbox', 'not_observed'})
SAFE_SHAPES = frozenset({'empty', 'alpha', 'word_mixed', 'mixed', 'numeric', 'path_like',
    'origin_like', 'structured_like', 'not_observed', 'unknown', 'absent', 'present', 'blocked'})
SAFE_NAVIGATION_SCHEMES = frozenset({'http', 'https', 'relative'})
NAVIGATION_CANDIDATE_FIELDS = frozenset({'link_id', 'method', 'same_origin', 'target_shape',
    'query_present', 'fragment_present', 'path_segment_count', 'path_segment_shape',
    'query_key_count', 'query_key_shape'})


def _count(value, field):
    if type(value) is not int or not 0 <= value <= 1_000_000:
        raise ValueError(f'invalid_{field}')


def _validate_document_projection(value, dom):
    keys = {'doctype', 'html_lang', 'title_shape', 'head_count', 'meta_count', 'style_count',
        'script_count', 'section_count', 'section_order', 'repeated_element_count', 'elements'}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError('invalid_document_projection')
    if value['doctype'] not in {'html', 'absent', 'not_observed'} or value['html_lang'] not in {'present', 'empty', 'not_observed'}:
        raise ValueError('invalid_document_projection_state')
    if value['title_shape'] not in SAFE_SHAPES:
        raise ValueError('invalid_document_title_shape')
    for field in ('head_count', 'meta_count', 'style_count', 'script_count', 'section_count', 'repeated_element_count'):
        _count(value[field], f'document_{field}')
    if value['script_count'] != dom['script_element_count']:
        raise ValueError('document_script_count_mismatch')
    if not isinstance(value['section_order'], list) or len(value['section_order']) > MAX_STRUCTURE_ITEMS or any(tag not in SAFE_TAGS for tag in value['section_order']):
        raise ValueError('invalid_document_section_order')
    elements = value['elements']
    if not isinstance(elements, list) or len(elements) > MAX_STRUCTURE_ITEMS or len(elements) != dom['element_count']:
        raise ValueError('document_structure_capacity_or_count_mismatch')
    element_keys = {'tag', 'depth', 'sibling_count', 'role', 'aria_role', 'id_shape',
        'class_shape', 'text_shape', 'text_length', 'attribute_presence'}
    for element in elements:
        if not isinstance(element, dict) or set(element) != element_keys or element['tag'] not in SAFE_TAGS:
            raise ValueError('invalid_document_element_projection')
        for field in ('depth', 'sibling_count', 'text_length'):
            _count(element[field], f'element_{field}')
        if element['role'] not in SAFE_ROLES or element['aria_role'] not in SAFE_ROLES:
            raise ValueError('invalid_document_element_role')
        if any(element[field] not in SAFE_SHAPES for field in ('id_shape', 'class_shape', 'text_shape')):
            raise ValueError('invalid_document_element_shape')
        attrs = element['attribute_presence']
        if not isinstance(attrs, list) or len(attrs) > 32 or any(attr not in SAFE_ATTRIBUTES for attr in attrs):
            raise ValueError('invalid_document_attribute_presence')
    return value


def _validate_form_inventory(forms, omitted_count, dom):
    if not isinstance(forms, list) or len(forms) > MAX_FORM_INVENTORY:
        raise ValueError('invalid_form_inventory')
    if type(omitted_count) is not int or not 0 <= omitted_count <= 1_000_000:
        raise ValueError('invalid_form_inventory_omitted_count')
    if len(forms) + omitted_count != dom['form_count']:
        raise ValueError('form_inventory_count_mismatch')
    form_keys = {'form_id', 'method_class', 'action_relation', 'enctype_class',
        'control_count', 'required_count', 'submit_count', 'control_type_counts',
        'submitter_override_counts'}
    # Optional: the control-name *shapes* a parameter-role projection needs. The page
    # reduces each name to a token before serializing, so no spelling ever reaches here.
    # Kept out of the required set so an older collector still validates.
    optional_form_keys = {'control_name_shapes'}
    method_classes = {'get', 'post', 'other'}
    action_relations = {'default_document', 'same_origin', 'cross_origin', 'other_scheme', 'not_observed'}
    enctype_classes = {'urlencoded', 'multipart', 'text_plain', 'other'}
    for index, form in enumerate(forms, 1):
        if (not isinstance(form, dict) or
                set(form) - optional_form_keys != form_keys):
            raise ValueError('invalid_form_inventory_entry')
        if form['form_id'] != f'form_{index}':
            raise ValueError('invalid_form_inventory_id')
        if (form['method_class'] not in method_classes or
                form['action_relation'] not in action_relations or
                form['enctype_class'] not in enctype_classes):
            raise ValueError('invalid_form_inventory_class')
        for field in ('control_count', 'required_count', 'submit_count'):
            _count(form[field], f'form_{field}')
        counts = form['control_type_counts']
        if not isinstance(counts, dict):
            raise ValueError('invalid_form_control_type_counts: must be an object')
        if set(counts) != FORM_CONTROL_TYPES:
            # All 19 keys, zero-valued ones included. Saying which are missing turns a
            # guess into a one-line fix.
            missing = sorted(FORM_CONTROL_TYPES - set(counts))
            unknown = sorted(set(counts) - FORM_CONTROL_TYPES)
            parts = []
            if missing:
                parts.append('missing=' + ','.join(missing))
            if unknown:
                parts.append('unknown=' + ','.join(unknown))
            raise ValueError('invalid_form_control_type_counts: ' + '; '.join(parts))
        for category, count in counts.items():
            _count(count, f'form_control_type_{category}')
        if sum(counts.values()) != form['control_count']:
            raise ValueError('form_control_type_count_mismatch')
        if form['required_count'] > form['control_count']:
            raise ValueError('form_required_count_mismatch')
        if form['submit_count'] != counts['submit'] + counts['image']:
            raise ValueError('form_submit_count_mismatch')
        overrides = form['submitter_override_counts']
        if not isinstance(overrides, dict) or set(overrides) != FORM_SUBMITTER_OVERRIDES:
            raise ValueError('invalid_form_submitter_override_counts')
        for category, count in overrides.items():
            _count(count, f'form_submitter_override_{category}')
            if count > form['submit_count']:
                raise ValueError('form_submitter_override_count_mismatch')
    return forms


def _external_script_projection(value):
    """Bound the external-script provenance list for the report.

    URL only, plus its relation to the task origin. No source text, no query string
    values: the address is provenance, and a query string on a script URL is the site's
    business, not evidence.
    """
    if not isinstance(value, list):
        return []
    rows = []
    for ref in value[:32]:
        if not isinstance(ref, dict):
            continue
        url = ref.get('url')
        if not isinstance(url, str) or not url:
            continue
        relation = ref.get('origin_relation')
        rows.append({
            'url': url[:2048],
            'origin_relation': relation if relation in {'same_origin', 'cross_origin'}
                else 'same_origin',
        })
    return rows


def project_form_topology(dom, navigation):
    """Return only bounded, value-free form structure for chat and reports."""
    count = dom.get('form_count') if isinstance(dom, dict) else None
    if type(count) is not int or not 0 <= count <= 1_000_000:
        count = None
    fallback = {'state': 'count_only' if count is not None else 'not_observed',
        'form_count': count, 'observed_count': 0, 'omitted_count': None, 'forms': []}
    if not isinstance(navigation, dict):
        return fallback
    has_forms = 'form_inventory' in navigation
    has_omitted = 'form_inventory_omitted_count' in navigation
    if not has_forms and not has_omitted:
        return fallback
    if not has_forms or not has_omitted or count is None:
        return {**fallback, 'state': 'invalid'}
    try:
        forms = _validate_form_inventory(navigation['form_inventory'],
            navigation['form_inventory_omitted_count'], {'form_count': count})
    except (KeyError, TypeError, ValueError):
        return {**fallback, 'state': 'invalid'}
    rows = []
    for form in forms:
        row = {key: form[key] for key in ('form_id', 'method_class', 'action_relation',
            'enctype_class', 'control_count', 'required_count', 'submit_count',
            'control_type_counts', 'submitter_override_counts')}
        # Control names stay in the projection because the parameter-role derivation needs
        # them, but only as a bounded shape token -- never the name itself. The report is
        # read by people and by a model; neither needs to see `csrf_token` spelled out to
        # know a form carries a hidden field.
        shapes = form.get('control_name_shapes')
        if isinstance(shapes, list):
            # Already tokens; validate the vocabulary rather than re-deriving it, so a
            # collector cannot smuggle a name through a field the report calls a shape.
            row['control_name_shapes'] = [value for value in shapes[:32]
                if isinstance(value, str) and value in _CONTROL_NAME_SHAPES]
        rows.append(row)
    return {'state': 'observed', 'form_count': count, 'observed_count': len(forms),
        'omitted_count': navigation['form_inventory_omitted_count'], 'forms': rows}


_CONTROL_NAME_SHAPES = frozenset({'empty', 'short', 'snake_words', 'camel_words',
    'with_digits', 'word'})


def _control_name_shape(value):
    """Reduce a control name to a shape token that keeps the role signal.

    `q` -> `short`, `csrf_token` -> `snake_words`, `userEmail` -> `camel_words`.
    The projection downstream classifies on these tokens, so the report can say
    "3 hidden-field-shaped names" without ever carrying a name.
    """
    text = value.strip()
    if not text:
        return 'empty'
    if len(text) <= 2:
        return 'short'
    if '_' in text:
        return 'snake_words'
    if any(ch.isupper() for ch in text[1:]):
        return 'camel_words'
    if any(ch.isdigit() for ch in text):
        return 'with_digits'
    return 'word'


def _validate_navigation_projection(value, dom):
    keys = {'link_count', 'path_segment_count', 'path_segment_shape', 'query_key_count',
        'query_key_shape', 'form_action_shape', 'navigation_event', 'links'}
    form_keys = {'form_inventory', 'form_inventory_omitted_count'}
    if (not isinstance(value, dict) or
            set(value) not in (keys, keys | form_keys)):
        raise ValueError('invalid_navigation_projection')
    for field in ('link_count', 'path_segment_count', 'query_key_count'):
        _count(value[field], f'navigation_{field}')
    if not isinstance(value['links'], list) or len(value['links']) > MAX_STRUCTURE_ITEMS:
        raise ValueError('navigation_link_capacity_exceeded')
    if value['link_count'] != len(value['links']):
        raise ValueError('navigation_link_count_mismatch')
    if value['form_action_shape'] not in SAFE_SHAPES or value['navigation_event'] not in {
            'page_load', 'same_document', 'form_submit_result', 'not_observed'}:
        raise ValueError('invalid_navigation_shape')
    for field in ('path_segment_shape', 'query_key_shape'):
        if (not isinstance(value[field], list) or len(value[field]) > 128 or
                any(shape not in SAFE_SHAPES for shape in value[field])):
            raise ValueError(f'invalid_navigation_{field}')
    if (value['path_segment_count'] != len(value['path_segment_shape']) or
            value['query_key_count'] != len(value['query_key_shape'])):
        raise ValueError('navigation_shape_count_mismatch')
    link_keys = {'method', 'target_shape', 'same_origin', 'query_present', 'fragment_present',
        'path_segment_count', 'path_segment_shape', 'query_key_count', 'query_key_shape'}
    for link in value['links']:
        if (not isinstance(link, dict) or not link_keys.issubset(link)
                or set(link) - (link_keys | {'scheme_class'}) or link['method'] != 'GET'):
            raise ValueError('invalid_navigation_link_projection')
        if link.get('scheme_class', 'not_observed') not in {
                'http', 'https', 'javascript', 'data', 'mailto', 'tel',
                'protocol_relative', 'relative', 'other_scheme', 'not_observed'}:
            raise ValueError('invalid_navigation_link_scheme_class')
        if any(type(link[field]) is not bool for field in ('same_origin', 'query_present', 'fragment_present')):
            raise ValueError('invalid_navigation_link_state')
        if link['target_shape'] not in SAFE_SHAPES:
            raise ValueError('invalid_navigation_link_shape')
        for field in ('path_segment_count', 'query_key_count'):
            _count(link[field], f'navigation_link_{field}')
        for field in ('path_segment_shape', 'query_key_shape'):
            if (not isinstance(link[field], list) or len(link[field]) > 128 or
                    any(shape not in SAFE_SHAPES for shape in link[field])):
                raise ValueError(f'invalid_navigation_link_{field}')
        if (link['path_segment_count'] != len(link['path_segment_shape']) or
                link['query_key_count'] != len(link['query_key_shape'])):
            raise ValueError('navigation_link_shape_count_mismatch')
    if form_keys.issubset(value):
        _validate_form_inventory(value['form_inventory'],
            value['form_inventory_omitted_count'], dom)
    return value


def _validate_navigation_candidates(value, navigation):
    """Accept only IDs and route shapes for links the desktop can safely resolve.

    The exact href stays in Electron's transient main-process registry. This
    server-side projection lets the planner choose among observed links without
    receiving paths, query values, or a caller-supplied destination.
    """
    if (not isinstance(value, list) or len(value) > 64 or navigation is None):
        raise ValueError('invalid_navigation_candidates')
    links = navigation['links']
    seen = set()
    last_index = 0
    result = []
    for item in value:
        if not isinstance(item, dict) or set(item) != NAVIGATION_CANDIDATE_FIELDS:
            raise ValueError('invalid_navigation_candidate')
        match = re.fullmatch(r'link_([1-9][0-9]{0,3})', item['link_id']) if isinstance(item['link_id'], str) else None
        if not match:
            raise ValueError('invalid_navigation_candidate_id')
        index = int(match.group(1))
        if index > len(links) or index <= last_index or item['link_id'] in seen:
            raise ValueError('invalid_navigation_candidate_id')
        last_index = index
        seen.add(item['link_id'])
        link = links[index - 1]
        scheme = link.get('scheme_class', 'not_observed')
        if (link['method'] != 'GET' or link['same_origin'] is not True or
                link['fragment_present'] is not False or scheme not in SAFE_NAVIGATION_SCHEMES):
            raise ValueError('unsafe_navigation_candidate')
        expected = {
            'link_id': item['link_id'], 'method': 'GET', 'same_origin': True,
            **{field: link[field] for field in NAVIGATION_CANDIDATE_FIELDS
               if field not in {'link_id', 'method', 'same_origin'}},
        }
        if item != expected:
            raise ValueError('navigation_candidate_projection_mismatch')
        result.append(expected)
    return result


def _validate_script_dom_binding(value, dom):
    keys = {'schema', 'state', 'dom_script_element_count', 'inspected_script_count',
        'executable_script_count', 'inert_script_count', 'inventory_truncated_count',
        'source_unavailable_count', 'runtime_script_count', 'matched_inline_count',
        'matched_external_count', 'unmatched_dom_count', 'unmatched_runtime_count'}
    optional = {'unmatched_runtime_reason_counts', 'script_url_missing_metadata_counts',
        'unmatched_dom_reason_counts', 'zero_effect_noop_excluded_count',
        'zero_effect_noop_hash_bound_count'}
    if not isinstance(value, dict) or set(value) - optional != keys or value['schema'] != 'bba-script-dom-binding-v1':
        raise ValueError('invalid_script_dom_binding')
    for field in keys - {'schema', 'state'}:
        _count(value[field], f'script_dom_binding_{field}')
    if value['state'] not in {'matched_by_url_and_source_fingerprint', 'partial'}:
        raise ValueError('invalid_script_dom_binding_state')
    if (value['dom_script_element_count'] != dom['script_element_count'] or
            value['inspected_script_count'] + value['inventory_truncated_count'] != dom['script_element_count'] or
            value['executable_script_count'] + value['inert_script_count'] != value['inspected_script_count'] or
            value['source_unavailable_count'] > value['executable_script_count']):
        raise ValueError('inconsistent_script_dom_inventory')
    matched = value['matched_inline_count'] + value['matched_external_count']
    excluded_noops = value.get('zero_effect_noop_excluded_count', 0)
    _count(excluded_noops, 'script_dom_binding_zero_effect_noop_excluded_count')
    hash_bound_noops = value.get('zero_effect_noop_hash_bound_count', 0)
    _count(hash_bound_noops, 'script_dom_binding_zero_effect_noop_hash_bound_count')
    if hash_bound_noops > excluded_noops:
        raise ValueError('inconsistent_script_dom_noop_counts')
    if (matched > value['executable_script_count'] or matched > value['runtime_script_count'] or
            value['unmatched_dom_count'] != value['executable_script_count'] - matched + value['inventory_truncated_count'] or
            value['unmatched_runtime_count'] != value['runtime_script_count'] - matched - excluded_noops):
        raise ValueError('inconsistent_script_dom_matches')
    if 'unmatched_runtime_reason_counts' in value:
        reason_keys = {'source_url_marker_excluded', 'script_url_missing',
            'script_url_out_of_scope_or_unsupported',
            'source_count_limit', 'source_capacity_limit', 'source_fetch_failed',
            'captured_without_unique_dom_match'}
        reasons = value['unmatched_runtime_reason_counts']
        if not isinstance(reasons, dict) or set(reasons) != reason_keys:
            raise ValueError('invalid_unmatched_runtime_reason_counts')
        for key, count in reasons.items():
            _count(count, f'unmatched_runtime_reason_{key}')
        if sum(reasons.values()) != value['unmatched_runtime_count']:
            raise ValueError('unmatched_runtime_reason_count_mismatch')
    if 'unmatched_dom_reason_counts' in value:
        reason_keys = {'source_unavailable', 'external_source_out_of_scope_or_unsupported',
            'external_source_not_runtime_matched', 'inline_source_not_runtime_matched',
            'dom_source_unavailable', 'inventory_truncated'}
        reasons = value['unmatched_dom_reason_counts']
        if not isinstance(reasons, dict) or set(reasons) != reason_keys:
            raise ValueError('invalid_unmatched_dom_reason_counts')
        for key, count in reasons.items():
            _count(count, f'unmatched_dom_reason_{key}')
        if sum(reasons.values()) != value['unmatched_dom_count']:
            raise ValueError('unmatched_dom_reason_count_mismatch')
    if 'script_url_missing_metadata_counts' in value:
        metadata_fields = {
            'script_language': {'javascript', 'other', 'unknown'},
            'module_class': {'module', 'non_module', 'unknown'},
            'live_edit': {'yes', 'no', 'unknown'},
            'embedder_name': {'present', 'absent', 'unknown'},
            'source_map': {'present', 'absent', 'unknown'},
            'parse_trigger_stack': {'present', 'absent', 'unknown'},
            'script_length': {'zero', 'short', 'medium', 'long', 'unknown'},
            'trigger_parent_context': {'same_frame_default', 'same_frame_non_default', 'other_frame',
                'frame_unknown', 'not_in_capture', 'no_stack', 'unknown'},
            'trigger_parent_url_state': {'in_scope', 'url_missing', 'out_of_scope_or_unsupported',
                'not_applicable', 'unknown'},
        }
        legacy_metadata_fields = dict(metadata_fields)
        legacy_metadata_fields.pop('trigger_parent_context')
        legacy_metadata_fields.pop('trigger_parent_url_state')
        legacy_metadata_fields['trigger_parent'] = {'same_frame_in_scope', 'same_frame_url_missing',
            'same_frame_out_of_scope_or_unsupported', 'other_frame_or_context', 'not_in_capture',
            'no_stack', 'unknown'}
        metadata = value['script_url_missing_metadata_counts']
        reasons = value.get('unmatched_runtime_reason_counts')
        if (not isinstance(metadata, dict) or set(metadata) not in
                (set(metadata_fields), set(legacy_metadata_fields)) or not isinstance(reasons, dict)):
            raise ValueError('invalid_script_url_missing_metadata_counts')
        missing_url_count = reasons.get('script_url_missing')
        if type(missing_url_count) is not int or missing_url_count < 0:
            raise ValueError('invalid_script_url_missing_metadata_counts')
        fields_to_validate = metadata_fields if set(metadata) == set(metadata_fields) else legacy_metadata_fields
        for field, categories in fields_to_validate.items():
            counts = metadata[field]
            if not isinstance(counts, dict) or set(counts) != categories:
                raise ValueError('invalid_script_url_missing_metadata_counts')
            for category, count in counts.items():
                _count(count, f'script_url_missing_metadata_{field}_{category}')
            if sum(counts.values()) != missing_url_count:
                raise ValueError('script_url_missing_metadata_count_mismatch')
    complete = value['unmatched_dom_count'] == 0 and value['unmatched_runtime_count'] == 0
    if (value['state'] == 'matched_by_url_and_source_fingerprint') != complete:
        raise ValueError('inconsistent_script_dom_binding_state')
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _unavailable_script_analysis(reason):
    return ({'parse_status': reason, 'surfaces': []},
        {'status': 'unavailable', 'reason': reason, 'model_binding': 'not_registered'})


_SOURCE_FLOW_PATH_FIELDS = {
    'source_category', 'sink_category', 'source_line', 'source_column',
    'sink_line', 'sink_column', 'relation', 'reaching_definition_hops',
    'sanitization', 'control_flow',
}
_SOURCE_FLOW_V1 = 'bba-browser-source-flow-v1'
_SOURCE_FLOW_V2 = 'bba-browser-source-flow-v2'
_SOURCE_FLOW_V3 = 'bba-browser-source-flow-v3'
_SOURCE_FLOW_V1_SCOPE = 'same_script_same_function_reaching_definitions'
_SOURCE_FLOW_V2_SCOPE = 'same_script_cpg_reaching_definitions_with_resolved_call_parameters'
_SOURCE_FLOW_V3_SCOPE = (
    'same_script_cpg_reaching_definitions_with_resolved_call_parameters_and_explicit_prototype_sinks')
_SOURCE_FLOW_SOURCES = {
    'url_location', 'dom_input_value', 'http_response_json', 'http_response_text'}
_SOURCE_FLOW_RELATIONS = {
    'expression_dependency', 'reaching_definition', 'resolved_call_parameter'}
_SOURCE_FLOW_V3_SINKS = {
    'dom_markup_write', 'prototype_member_write', 'prototype_set_operation'}


_SANITIZATION_VOCABULARY = frozenset({'not_evaluated', 'observed_matching_sink',
    'absent_in_value_expression'})


def _valid_source_flow(value):
    """Validate the child receipt before its de-identified flow enters an event."""
    if not isinstance(value, dict) or value.get('schema') not in {
            _SOURCE_FLOW_V1, _SOURCE_FLOW_V2, _SOURCE_FLOW_V3}:
        return False
    schema = value['schema']
    status = value.get('status')
    paths = value.get('paths')
    omitted = value.get('omitted_path_count')
    if (not isinstance(paths, list) or len(paths) > 32 or type(omitted) is not int
            or not 0 <= omitted <= 1_000_000):
        return False
    if status == 'unavailable':
        return (set(value) == {'schema', 'status', 'reason', 'paths', 'omitted_path_count'}
            and isinstance(value.get('reason'), str)
            and re.fullmatch(r'[a-z][a-z0-9_]{0,63}', value['reason']) is not None
            and not paths and omitted == 0)
    expected_scope = (_SOURCE_FLOW_V1_SCOPE if schema == _SOURCE_FLOW_V1 else
        _SOURCE_FLOW_V2_SCOPE if schema == _SOURCE_FLOW_V2 else _SOURCE_FLOW_V3_SCOPE)
    source_categories = ({'url_location', 'dom_input_value'} if schema == _SOURCE_FLOW_V1
        else _SOURCE_FLOW_SOURCES)
    relations = ({'expression_dependency', 'reaching_definition'} if schema == _SOURCE_FLOW_V1
        else _SOURCE_FLOW_RELATIONS)
    sink_categories = ({'dom_markup_write'} if schema in {_SOURCE_FLOW_V1, _SOURCE_FLOW_V2}
        else _SOURCE_FLOW_V3_SINKS)
    if (set(value) != {'schema', 'status', 'paths', 'omitted_path_count', 'analysis_scope'}
            or value.get('analysis_scope') != expected_scope
            or not isinstance(status, str)
            or status not in {'candidate_paths_observed', 'no_local_path_observed'}
            or (status == 'candidate_paths_observed') != bool(paths or omitted)
            or (status == 'no_local_path_observed' and omitted != 0)):
        return False
    for path in paths:
        if not isinstance(path, dict) or set(path) != _SOURCE_FLOW_PATH_FIELDS:
            return False
        source_category = path.get('source_category')
        sink_category = path.get('sink_category')
        relation = path.get('relation')
        if (not isinstance(source_category, str)
                or source_category not in source_categories
                or not isinstance(sink_category, str)
                or sink_category not in sink_categories
                or type(path.get('source_line')) is not int or path['source_line'] < 1
                or type(path.get('source_column')) is not int or path['source_column'] < 1
                or type(path.get('sink_line')) is not int or path['sink_line'] < 1
                or type(path.get('sink_column')) is not int or path['sink_column'] < 1
                or not isinstance(relation, str)
                or relation not in relations
                or type(path.get('reaching_definition_hops')) is not int
                or not 0 <= path['reaching_definition_hops'] <= 32
                # Closed vocabulary: a value we did not compute is still rejected,
                # so the anti-fabrication property survives the widening.
                or path.get('sanitization') not in _SANITIZATION_VOCABULARY
                or path.get('control_flow') != 'not_evaluated'):
            return False
    return True


def _worker_failure_reason(returncode):
    """Classify child failures without exposing source or native exit details."""
    if type(returncode) is not int or returncode == 0:
        return 'analysis_worker_failed'
    # Windows reports an access violation as the signed NTSTATUS
    # 0xC0000005 (-1073741819); some Python builds expose the unsigned value.
    if returncode >= 0xC0000000 or returncode <= -0x10000:
        return 'analysis_worker_native_failure'
    if returncode < 0:
        return 'analysis_worker_process_signal'
    return 'analysis_worker_failed'


def _analyze_script_isolated(raw):
    """Run native Tree-sitter bindings out of process on untrusted page source."""
    payload = json.dumps({'source_base64': base64.b64encode(raw).decode('ascii')},
        separators=(',', ':')).encode('ascii')
    root = Path(__file__).resolve().parents[1]
    env = {key: os.environ[key] for key in (
        'PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'PATHEXT', 'APPDATA',
        'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH')
        if key in os.environ}
    env['PYTHONIOENCODING'] = 'utf-8'
    def decode_receipt(output, missing_stage_reason):
        if not isinstance(output, (bytes, bytearray)) or len(output) > 262144:
            return _unavailable_script_analysis('analysis_worker_invalid_receipt')
        lines = [line for line in output.splitlines() if line]
        try:
            first = json.loads(lines[0].decode('utf-8')) if lines else None
            syntax = first.get('syntax') if isinstance(first, dict) and first.get('stage') == 'syntax' else None
            if (not isinstance(syntax, dict)
                    or syntax.get('parse_status') not in {'parsed', 'parse_error', 'ast_depth_limit', 'surface_capacity_exceeded',
                        'analysis_worker_failed', 'analysis_worker_native_failure', 'analysis_worker_process_signal',
                        'analysis_worker_timeout', 'analysis_worker_unavailable', 'analysis_worker_invalid_receipt'}
                    or not isinstance(syntax.get('surfaces'), list) or len(syntax['surfaces']) > 1000):
                return _unavailable_script_analysis('analysis_worker_invalid_receipt')
            if (syntax.get('parse_status') == 'parsed' and
                    not _valid_source_flow(syntax.get('source_sink_flow'))):
                return _unavailable_script_analysis('analysis_worker_invalid_receipt')
            if syntax['parse_status'] == 'parsed' and (
                    type(syntax.get('ast_node_count')) is not int
                    or not 0 <= syntax['ast_node_count'] <= 1_000_000):
                return _unavailable_script_analysis('analysis_worker_invalid_receipt')
            if len(lines) < 2:
                return syntax, {'status': 'unavailable', 'reason': missing_stage_reason,
                    'model_binding': 'not_registered'}
            second = json.loads(lines[1].decode('utf-8'))
            cpg = second.get('cpg') if isinstance(second, dict) and second.get('stage') == 'complete' else None
            if (len(lines) != 2 or not isinstance(cpg, dict)
                    or cpg.get('status') not in {'projected', 'unavailable'}
                    or cpg.get('model_binding') != 'not_registered'):
                return _unavailable_script_analysis('analysis_worker_invalid_receipt')
            return syntax, cpg
        except (IndexError, KeyError, TypeError, ValueError, UnicodeDecodeError):
            return _unavailable_script_analysis('analysis_worker_invalid_receipt')

    try:
        result = subprocess.run([sys.executable, '-m', 'app.browser_source_worker'],
            input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=root, env=env, timeout=15, check=False)
    except subprocess.TimeoutExpired as error:
        return decode_receipt(error.stdout, 'analysis_worker_timeout')
    except OSError:
        return _unavailable_script_analysis('analysis_worker_unavailable')
    missing_reason = (_worker_failure_reason(result.returncode) if result.returncode
        else 'analysis_worker_invalid_receipt')
    syntax, cpg = decode_receipt(result.stdout, missing_reason)
    if result.returncode != 0 and syntax.get('parse_status') != 'parsed':
        return _unavailable_script_analysis(missing_reason)
    return syntax, cpg


def _path(value):
    if (not isinstance(value, str) or not value.startswith('/') or value.startswith('//') or
            len(value) > 1024 or any(c in value for c in '?#\\') or
            any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError('invalid_source_path')
    return value


def is_runtime_url_missing_source(path, source_kind):
    """Validate the synthetic identity for an unattributed main-frame script.

    The path is a local receipt key, not a site URL. It must never be used to
    claim DOM binding or same-origin URL provenance.
    """
    match = _RUNTIME_URL_MISSING_PATH.fullmatch(path) if isinstance(path, str) else None
    return (source_kind == RUNTIME_URL_MISSING_SOURCE_KIND and match is not None and
        1 <= int(match.group(1)) <= 32)


def is_dom_inline_source(path, source_kind):
    """Validate a synthetic key for source text copied from an executable DOM inline script."""
    match = _DOM_INLINE_SOURCE_PATH.fullmatch(path) if isinstance(path, str) else None
    return (source_kind == DOM_INLINE_SOURCE_KIND and match is not None and
        1 <= int(match.group(1)) <= 32)


def is_external_source(path, source_kind):
    """Validate the synthetic key for a script the page loaded from a URL.

    The path is a local receipt key, not the site URL. The real URL travels in the
    sibling `external_scripts` list so a reader can tell which file this text came from
    without the path itself pretending to be a resolvable address.
    """
    match = _EXTERNAL_SOURCE_PATH.fullmatch(path) if isinstance(path, str) else None
    return (source_kind == EXTERNAL_SOURCE_KIND and match is not None and
        1 <= int(match.group(1)) <= 32)


def is_browser_source_kind_path(path, source_kind):
    return (is_runtime_url_missing_source(path, source_kind) or
        is_dom_inline_source(path, source_kind) or
        is_external_source(path, source_kind))


PAGE_TEXT_MAX_CHARS = 20000
PAGE_TEXT_EXCERPT_MAX = 20000
PAGE_IMAGE_MAX = 200
_PAGE_TEXT_KEYS = {'state', 'char_count', 'truncated', 'line_count', 'word_count',
                   'shape_counts', 'title_shape', 'title_length', 'excerpt'}
_PAGE_IMAGE_BLOCK_KEYS = {'state', 'count', 'loaded_count', 'same_origin_count',
                      'with_alt_count', 'omitted_count', 'images'}
_PAGE_IMAGE_KEYS = {'src_shape', 'same_origin', 'alt_length', 'alt_shape',
                'natural_width', 'natural_height', 'loaded', 'lazy'}



def _validate_page_text(block):
    """Validate the captured page text, or return None when the capture has none.

    Text is the one field that carries the page's own words, so it is also the one a
    caller could use to push an unbounded blob into the ledger. The cap is enforced here
    as well as in the collector: a collector is a client, and a client is not a boundary.
    """
    if block is None:
        return None
    if not isinstance(block, dict) or set(block) != _PAGE_TEXT_KEYS:
        raise ValueError('invalid_page_text')
    if block['state'] not in {'observed', 'empty'}:
        raise ValueError('invalid_page_text_state')
    if type(block['char_count']) is not int or not 0 <= block['char_count'] <= 10_000_000:
        raise ValueError('invalid_page_text_count')
    if type(block['truncated']) is not bool:
        raise ValueError('invalid_page_text_truncated')
    for key in ('line_count', 'word_count', 'title_length'):
        if type(block[key]) is not int or not 0 <= block[key] <= 10_000_000:
            raise ValueError('invalid_page_text_count')
    shape_counts = block['shape_counts']
    if not isinstance(shape_counts, dict) or len(shape_counts) > 64:
        raise ValueError('invalid_page_text_shapes')
    for key, value in shape_counts.items():
        if not isinstance(key, str) or len(key) > 40:
            raise ValueError('invalid_page_text_shapes')
        if type(value) is not int or not 0 <= value <= 1_000_000:
            raise ValueError('invalid_page_text_shapes')
    if not isinstance(block['title_shape'], str) or len(block['title_shape']) > 40:
        raise ValueError('invalid_page_text_title')
    excerpt = block['excerpt']
    if not isinstance(excerpt, str) or len(excerpt) > PAGE_TEXT_EXCERPT_MAX:
        raise ValueError('invalid_page_text_excerpt')
    if block['state'] == 'empty' and excerpt:
        raise ValueError('page_text_state_mismatch')
    # The excerpt is the only field that can carry a page's own words. It is empty unless a
    # caller explicitly opted in, and an empty state never carries one.
    return {'state': block['state'], 'char_count': block['char_count'],
            'truncated': block['truncated'], 'line_count': block['line_count'],
            'word_count': block['word_count'], 'shape_counts': dict(shape_counts),
            'title_shape': block['title_shape'], 'title_length': block['title_length'],
            'excerpt': excerpt}


def _validate_page_images(block):
    """Validate the captured image inventory, or return None when the capture has none."""
    if block is None:
        return None
    if not isinstance(block, dict) or set(block) != _PAGE_IMAGE_BLOCK_KEYS:
        raise ValueError('invalid_page_images')
    if block['state'] not in {'observed', 'empty'}:
        raise ValueError('invalid_page_images_state')
    for key in ('count', 'loaded_count', 'same_origin_count', 'with_alt_count', 'omitted_count'):
        if type(block[key]) is not int or not 0 <= block[key] <= 1_000_000:
            raise ValueError('invalid_page_images_count')
    rows = block['images']
    if not isinstance(rows, list) or len(rows) > PAGE_IMAGE_MAX:
        raise ValueError('invalid_page_images_list')
    safe_rows = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != _PAGE_IMAGE_KEYS:
            raise ValueError('invalid_page_image_entry')
        for key in ('same_origin', 'loaded', 'lazy'):
            if type(row[key]) is not bool:
                raise ValueError('invalid_page_image_flag')
        for key in ('alt_length', 'natural_width', 'natural_height'):
            if type(row[key]) is not int or not 0 <= row[key] <= 1_000_000:
                raise ValueError('invalid_page_image_number')
        if not isinstance(row['src_shape'], str) or not isinstance(row['alt_shape'], str):
            raise ValueError('invalid_page_image_shape')
        safe_rows.append(dict(row))
    if block['count'] < len(safe_rows):
        raise ValueError('page_images_count_mismatch')
    return {'state': block['state'], 'count': block['count'],
            'loaded_count': block['loaded_count'],
            'same_origin_count': block['same_origin_count'],
            'with_alt_count': block['with_alt_count'],
            'omitted_count': block['omitted_count'], 'images': safe_rows}



def analyze_capture(capture, expected_origin, *, collector='desktop_dom_and_cdp_main_frame_scripts'):
    if not isinstance(collector, str) or collector not in {'desktop_dom_and_cdp_main_frame_scripts', 'container_cdp_dom_and_network_partial'}:
        raise ValueError('invalid_source_collector')
    container_observation = collector == 'container_cdp_dom_and_network_partial'
    required = {'capture_id', 'origin', 'page_path', 'dom', 'scripts', 'omitted_script_count'}
    optional = {'document_structure', 'navigation', 'script_dom_binding',
        'navigation_candidates', 'external_scripts', 'text', 'images'}
    if not isinstance(capture, dict) or not required.issubset(capture) or set(capture) - required - optional:
        raise ValueError('invalid_source_capture')
    try:
        capture_id = str(uuid.UUID(capture['capture_id']))
    except (ValueError, TypeError, AttributeError):
        raise ValueError('invalid_source_capture_id') from None
    if capture['origin'] != expected_origin:
        raise ValueError('source_origin_mismatch')
    page_path = _path(capture['page_path'])
    # Page text and images: the only fields that carry readable content. Validated here so
    # a caller cannot use them to smuggle an unbounded blob through the capture.
    text_block = _validate_page_text(capture.get('text'))
    image_block = _validate_page_images(capture.get('images'))
    dom = capture['dom']
    if (not isinstance(dom, dict) or set(dom) != DOM_FIELDS or
            any(type(n) is not int or not 0 <= n <= 1000000 for n in dom.values())):
        raise ValueError('invalid_dom_shape')
    document = capture.get('document_structure')
    navigation = capture.get('navigation')
    script_dom_binding = capture.get('script_dom_binding')
    if document is not None:
        document = _validate_document_projection(document, dom)
    if navigation is not None:
        navigation = _validate_navigation_projection(navigation, dom)
    navigation_candidates = None
    if 'navigation_candidates' in capture:
        navigation_candidates = _validate_navigation_candidates(
            capture['navigation_candidates'], navigation)
    if script_dom_binding is not None:
        script_dom_binding = _validate_script_dom_binding(script_dom_binding, dom)
    omitted = capture['omitted_script_count']
    if type(omitted) is not int or not 0 <= omitted <= 100000:
        raise ValueError('invalid_omitted_script_count')
    scripts = capture['scripts']
    if not isinstance(scripts, list) or len(scripts) > 32:
        raise ValueError('source_script_count_exceeded')
    total = 0
    safe_scripts = []
    # Validate the entire bundle before parsing any source.
    # Provenance for the external scripts. Validated before any source is parsed so a
    # mismatch is reported as a shape error, not as a half-analysed bundle.
    external_refs = capture.get('external_scripts')
    if external_refs is not None:
        if not isinstance(external_refs, list) or len(external_refs) > 32:
            raise ValueError('invalid_external_scripts')
        for ref in external_refs:
            if (not isinstance(ref, dict) or
                    set(ref) not in ({'url'}, {'url', 'origin_relation'})):
                raise ValueError('invalid_external_script_ref')
            url = ref['url']
            if not isinstance(url, str) or not url.strip() or len(url) > 2048:
                raise ValueError('invalid_external_script_url')
            if not re.match(r'^https?://', url, re.I):
                raise ValueError('invalid_external_script_url')
            relation = ref.get('origin_relation', 'same_origin')
            if relation not in {'same_origin', 'cross_origin'}:
                raise ValueError('invalid_external_script_origin_relation')
    validated = []
    for script in scripts:
        if (not isinstance(script, dict) or set(script) not in
                ({'path', 'source'}, {'path', 'source', 'source_kind'})):
            raise ValueError('invalid_source_script')
        script_path = _path(script['path'])
        source_kind = script.get('source_kind')
        if 'source_kind' in script and not is_browser_source_kind_path(script_path, source_kind):
            raise ValueError('invalid_source_script_provenance')
        if not isinstance(script['source'], str):
            raise ValueError('invalid_source_text')
        try:
            raw = script['source'].encode('utf-8')
        except UnicodeEncodeError:
            raise ValueError('invalid_source_encoding') from None
        total += len(raw)
        if len(raw) > MAX_SCRIPT_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError('source_capacity_exceeded_no_truncation')
        validated.append((script_path, raw, source_kind))
    external_count = sum(1 for _p, _r, kind in validated if kind == EXTERNAL_SOURCE_KIND)
    if external_refs is not None and len(external_refs) != external_count:
        raise ValueError('external_script_reference_count_mismatch')
    for script_path, raw, source_kind in validated:
        syntax, cpg = _analyze_script_isolated(raw)
        safe_script = {'path': script_path,
            'source_sha256': hashlib.sha256(raw).hexdigest(), 'byte_length': len(raw),
            **syntax, 'cpg': cpg}
        if source_kind is not None:
            safe_script['source_kind'] = source_kind
        safe_scripts.append(safe_script)
    # Cross-script location: a page handing a tainted value to a *web-visible* library which
    # then writes a data-derived key.  Bounded and best-effort: a failure here must never take
    # down capture analysis, and the result carries its own `does_not_prove`.
    library_crossing = None
    try:
        bundles = {path: raw for path, raw, _kind in validated}
        if 1 < len(bundles) <= 8:
            for page_candidate, page_raw, _kind in validated:
                others = {p: b for p, b in bundles.items() if p != page_candidate}
                found = _locate_library_sink(page_raw, others)
                if found.get('candidates'):
                    if not container_observation:
                        _attach_excerpts(found['candidates'], bundles)
                    library_crossing = dict(found, page_path=page_candidate)
                    break
    except Exception:  # noqa: BLE001 - the location is advisory, never load-bearing
        library_crossing = None
    javascript_uri_present = bool(navigation and any(
        isinstance(link, dict) and link.get('scheme_class') == 'javascript'
        for link in navigation.get('links', [])))
    unobserved_javascript_surface = (
        dom['inline_event_handler_count'] > 0 or javascript_uri_present)
    identity = {'origin': expected_origin, 'page_path': page_path, 'dom': dom,
        'scripts': [{k: s[k] for k in ('path', 'source_sha256', 'byte_length', 'source_kind') if k in s}
            for s in safe_scripts],
        'omitted_script_count': omitted}
    if container_observation:
        identity['collector'] = collector
    if document is not None:
        identity['document_structure'] = document
    if navigation is not None:
        identity['navigation'] = navigation
    if navigation_candidates is not None:
        identity['navigation_candidates'] = navigation_candidates
    if text_block is not None:
        identity['text'] = text_block
    if image_block is not None:
        identity['images'] = image_block
    if script_dom_binding is not None:
        identity['script_dom_binding'] = script_dom_binding
    if external_refs is not None:
        # Part of the digest: swapping which URL a script claims to come from changes
        # what the evidence means, so it must change the capture's identity.
        identity['external_scripts'] = [
            {'url': r['url'], 'origin_relation': r.get('origin_relation', 'same_origin')}
            for r in external_refs]
    binding_incomplete = (script_dom_binding is not None and
        script_dom_binding['state'] != 'matched_by_url_and_source_fingerprint')
    legacy_count_mismatch = (script_dom_binding is None and dom['script_element_count'] != len(safe_scripts))
    result = {'schema': 'bba-browser-source-analysis-v1', 'capture_id': capture_id,
        'classification': 'static_surfaces_not_vulnerability_evidence',
        'collector': collector,
        'attestation_status': 'client_observation_only',
        'backend_source': 'not_provided', 'origin': expected_origin, 'page_path': page_path,
        # The page's own words and pictures. Everything else in this result is a shape or
        # a count; these two are what an operator can actually read.
        **({'text': text_block} if text_block is not None else {}),
        **({'images': image_block} if image_block is not None else {}),
        'dom': dict(dom), 'scripts': safe_scripts, 'omitted_script_count': omitted,
        **({'external_scripts': identity['external_scripts']} if external_refs is not None else {}),
        'coverage': 'partial' if container_observation or omitted or legacy_count_mismatch or binding_incomplete or
            any(s['parse_status'] != 'parsed' for s in safe_scripts) or
            unobserved_javascript_surface else 'parsed_main_frame_scripts',
        'input_sha256': _digest(identity)}
    if library_crossing is not None:
        # Optional and additive: present only when a page hands a tainted value to another
        # script's function which then writes a data-derived key.  The payload states its own
        # limit (`does_not_prove`), so no consumer can read it as a verdict.
        result['library_crossing'] = library_crossing
    if document is not None:
        result['document_structure'] = document
    if navigation is not None:
        result['navigation'] = navigation
    if navigation_candidates is not None:
        result['navigation_candidates'] = navigation_candidates
    if script_dom_binding is not None:
        result['script_dom_binding'] = dict(script_dom_binding)
    return result


def javascript_surfaces(raw):
    """Read bounded AST surfaces and direct API syntax, never infer taint.

    API observations are a finite inventory of direct syntax patterns. They do
    not establish runtime execution, source-to-sink flow, or exploitability.
    """
    import tree_sitter
    import tree_sitter_javascript
    from .cpg_engine.source_coordinates import ByteCoordinates

    coordinates = ByteCoordinates(raw)
    parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
    tree = parser.parse(raw)
    if tree.root_node.has_error:
        return {'parse_status': 'parse_error', 'surfaces': []}
    # The source is page-controlled. Reject hostile nesting before reading
    # spans or following it through downstream recursive CPG visitors.
    from .cpg_engine.js_tree_limits import exceeds_javascript_ast_depth
    if exceeds_javascript_ast_depth(tree.root_node):
        return {'parse_status': 'ast_depth_limit', 'surfaces': []}
    surfaces = []
    ast_node_count = 0
    stack = [tree.root_node]

    def spelling(node):
        return raw[node.start_byte:node.end_byte].decode('utf-8') if node else ''

    def literal_string(node):
        if node is None or node.type != 'string':
            return None
        text = spelling(node)
        if (len(text) < 2 or text[0] not in {'"', "'"} or text[-1] != text[0]
                or '\\' in text[1:-1]):
            return None
        return text[1:-1]

    def property_name(node):
        if node is None:
            return ''
        if node.type in {'identifier', 'property_identifier', 'private_property_identifier'}:
            return spelling(node)
        value = literal_string(node)
        return value if value is not None and re.fullmatch(r'[A-Za-z_$][A-Za-z0-9_$]*', value) else ''

    def member(node):
        if node is None or node.type not in {'member_expression', 'subscript_expression'}:
            return '', ''
        prop = node.child_by_field_name('property') or node.child_by_field_name('index')
        text = property_name(prop)
        return spelling(node.child_by_field_name('object')), text

    def member_path(node):
        if node is None:
            return ''
        if node.type in {'identifier', 'property_identifier'}:
            return spelling(node)
        if node.type in {'member_expression', 'subscript_expression'}:
            base = member_path(node.child_by_field_name('object'))
            prop = property_name(node.child_by_field_name('property') or node.child_by_field_name('index'))
            return f'{base}.{prop}' if base and prop else ''
        if node.type == 'call_expression':
            callee = member_path(node.child_by_field_name('function'))
            return f'{callee}()' if callee else ''
        if node.type == 'new_expression':
            constructor = member_path(node.child_by_field_name('constructor'))
            return f'new {constructor}()' if constructor else ''
        if node.type == 'parenthesized_expression' and node.named_children:
            return member_path(node.named_children[0])
        return ''

    def is_xhr_constructor(node):
        if node is None or node.type != 'new_expression':
            return False
        constructor = member_path(node.child_by_field_name('constructor')).casefold()
        return constructor in {'xmlhttprequest', 'window.xmlhttprequest',
                               'globalthis.xmlhttprequest'}

    def argument_nodes(call):
        args = call.child_by_field_name('arguments')
        if args is None:
            return []
        return [child for child in args.named_children
                if child.type not in {'comment', 'line_comment', 'block_comment'}]

    def target_shape(value):
        if value == '':
            return 'empty'
        folded = value.casefold()
        if folded.startswith(('http://', 'https://', '//')):
            return 'origin_like'
        if value.startswith('/') or any(char in value for char in '/?#'):
            return 'path_like'
        if re.fullmatch(r'[A-Za-z0-9_-]+', value):
            return 'alpha'
        return 'mixed'

    def method_literal(node):
        value = literal_string(node)
        if value is None:
            return 'unknown'
        folded = value.casefold()
        return folded if folded in {'get', 'post', 'put', 'patch', 'delete', 'head', 'options'} else 'unknown'

    def storage_api_name(path):
        parts = path.casefold().split('.')
        storage_apis = {'localstorage', 'sessionstorage', 'indexeddb', 'caches'}
        if parts[0] in storage_apis:
            return parts[0]
        if (len(parts) >= 2 and parts[0] in {'window', 'globalthis', 'self'}
                and parts[1] in storage_apis):
            return parts[1]
        if parts in (['document', 'cookie'], ['window', 'document', 'cookie'],
                     ['globalthis', 'document', 'cookie'], ['self', 'document', 'cookie']):
            return 'document_cookie'
        return None

    def fetch_call_features(node):
        args = argument_nodes(node)
        if not args:
            return {'method': 'unknown', 'target_shape': 'unknown'}
        target = literal_string(args[0])
        target_class = target_shape(target) if target is not None else 'unknown'
        method = 'unknown'
        if len(args) == 1:
            # The string-URL overload defaults to GET; Request objects and
            # other dynamic inputs do not expose their method statically.
            if target is not None:
                method = 'get'
        elif len(args) >= 2 and args[1].type == 'object':
            method_nodes = []
            has_spread = False
            for child in args[1].named_children:
                if child.type == 'pair' and property_name(child.child_by_field_name('key')).casefold() == 'method':
                    method_nodes.append(child.child_by_field_name('value'))
                elif child.type == 'spread_element':
                    has_spread = True
            if len(method_nodes) == 1:
                method = method_literal(method_nodes[0])
            elif not method_nodes and not has_spread and target is not None:
                method = 'get'
        return {'method': method, 'target_shape': target_class}

    def xhr_open_features(node):
        args = argument_nodes(node)
        if len(args) < 2:
            return {'method': 'unknown', 'target_shape': 'unknown'}
        target = literal_string(args[1])
        return {
            'method': method_literal(args[0]),
            'target_shape': target_shape(target) if target is not None else 'unknown',
        }

    def dom_input_receiver(node):
        path = member_path(node).casefold()
        return (path in {'document.queryselector()', 'document.getelementbyid()',
                         'document.getelementsbyname()', 'document.getelementsbytagname()',
                         'document.getelementsbyclassname()', 'document.activeelement'}
                or path.endswith(('.target', '.currenttarget')))

    xhr_declarations = Counter()
    invalid_xhr_names = set()
    first_pass = [tree.root_node]
    while first_pass:
        node = first_pass.pop()
        first_pass.extend(reversed(node.named_children))
        if node.type == 'variable_declarator':
            name = node.child_by_field_name('name')
            value = node.child_by_field_name('value')
            if name is not None and name.type == 'identifier':
                name_text = spelling(name)
                xhr_declarations[name_text] += 1
                if not is_xhr_constructor(value):
                    invalid_xhr_names.add(name_text)
        elif node.type == 'assignment_expression':
            left = node.child_by_field_name('left')
            right = node.child_by_field_name('right')
            if left is not None and left.type == 'identifier':
                invalid_xhr_names.add(spelling(left))
    xhr_names = {name for name, count in xhr_declarations.items()
                 if count == 1 and name not in invalid_xhr_names}

    source_categories = set()
    storage_apis = set()
    dynamic_code_count = 0
    fetch_calls = []
    xhr_calls = []

    while stack:
        node = stack.pop()
        ast_node_count += 1
        stack.extend(reversed(node.named_children))
        category = None
        if node.type in {'member_expression', 'subscript_expression'}:
            path = member_path(node).casefold()
            if path in {'location.search', 'location.hash', 'location.href', 'location.pathname',
                        'window.location', 'window.location.search', 'window.location.hash',
                        'window.location.href', 'window.location.pathname',
                        'globalthis.location', 'globalthis.location.search',
                        'globalthis.location.hash', 'globalthis.location.href',
                        'document.location', 'document.location.search', 'document.location.hash',
                        'document.location.href', 'document.url', 'document.documenturi',
                        'document.referrer', 'window.name'}:
                source_categories.add('input')
            if (path.endswith('.value') and dom_input_receiver(node.child_by_field_name('object'))):
                source_categories.add('dom_input')
            storage_api = storage_api_name(path)
            if storage_api:
                storage_apis.add(storage_api)
            if storage_api == 'document_cookie':
                source_categories.add('input')
        if node.type in {'assignment_expression', 'augmented_assignment_expression'}:
            _, prop = member(node.child_by_field_name('left'))
            category = {'innerHTML': 'dom_markup_write', 'outerHTML': 'dom_markup_write',
                        'textContent': 'dom_text_write', '__proto__': 'prototype_member_write'}.get(prop)
        elif node.type == 'call_expression':
            function = node.child_by_field_name('function')
            receiver, prop = member(function)
            function_path = member_path(function).casefold()
            if prop == 'insertAdjacentHTML': category = 'dom_markup_call'
            elif receiver == 'document' and prop in {'write', 'writeln'}: category = 'document_markup_call'
            elif spelling(function) == 'eval': category = 'dynamic_code_call'
            if function_path in {'fetch', 'window.fetch', 'globalthis.fetch', 'self.fetch'}:
                fetch_calls.append(fetch_call_features(node))
            if prop == 'open' and receiver in xhr_names:
                xhr_calls.append(xhr_open_features(node))
            elif prop == 'open' and is_xhr_constructor(function.child_by_field_name('object')):
                xhr_calls.append(xhr_open_features(node))
            if function_path.rsplit('.', 1)[-1] in {'eval'}:
                dynamic_code_count += 1
            elif function_path.rsplit('.', 1)[-1] in {'settimeout', 'setinterval'}:
                args = argument_nodes(node)
                if args and literal_string(args[0]) is not None:
                    dynamic_code_count += 1
        elif node.type == 'new_expression' and member_path(
                node.child_by_field_name('constructor')).casefold() in {
                    'function', 'window.function', 'globalthis.function'}:
            category = 'dynamic_function_constructor'
            dynamic_code_count += 1
        if category:
            if len(surfaces) >= 1000:
                return {'parse_status': 'surface_capacity_exceeded', 'surfaces': []}
            # py-tree-sitter 0.26 Point.column can corrupt the native heap.
            # Derive the same UTF-8 byte column from the source, not Point.
            row, column = coordinates.point(node.start_byte)
            surfaces.append({'category': category, 'line': row + 1,
                             'column': column + 1})
        if len(fetch_calls) + len(xhr_calls) > 1000:
            return {'parse_status': 'surface_capacity_exceeded', 'surfaces': []}

    return {
        'parse_status': 'parsed',
        'ast_node_count': ast_node_count,
        'surfaces': surfaces,
        'api_observations': {
            'dynamic_code_count': dynamic_code_count,
            'fetch_calls': fetch_calls,
            'source_categories': sorted(source_categories),
            'storage_api_count': len(storage_apis),
            'xhr_calls': xhr_calls,
        },
    }


def target_graph(task, event_rows):
    """Rebuild a task-scoped view from durable source and HTTP observations."""
    nodes, edges = {}, {}
    task_node = 'task:' + task['id']
    nodes[task_node] = {'id': task_node, 'type': 'Task', 'origin': task['target_origin']}
    pages_by_capture = {}
    requests_by_observation_id = {}
    request_rows_by_observation_id = {}
    interactions_by_action_id = {}
    action_rows_by_id = {}
    duplicate_action_ids = set()
    def add_edge(source, target, relation, sequence):
        key = (source, target, relation, sequence)
        edges[key] = {'source': source, 'target': target, 'relation': relation, 'event_sequence': sequence}
    for event in event_rows:
        payload, seq = event['payload'], event['sequence']
        if event['type'] == 'browser_source_analysis':
            capture_id = payload.get('capture_id')
            page = ('page:' + _digest([task['id'], capture_id])[:24]
                if isinstance(capture_id, str) else
                'page:' + _digest([task['id'], payload['page_path']])[:24])
            if isinstance(capture_id, str):
                pages_by_capture[capture_id] = page
            nodes[page] = {'id': page, 'type': 'Page', 'path': payload['page_path'], 'dom': payload['dom'],
                **({'capture_id': capture_id} if isinstance(capture_id, str) else {})}
            add_edge(task_node, page, 'OBSERVED_PAGE', seq)
            for script in payload['scripts']:
                identity = [task['id'], script['path'], script['source_sha256']]
                if script.get('source_kind') in {RUNTIME_URL_MISSING_SOURCE_KIND, DOM_INLINE_SOURCE_KIND}:
                    identity.append(script['source_kind'])
                key = 'script:' + _digest(identity)[:24]
                nodes[key] = {'id': key, 'type': 'Script', **script}
                add_edge(page, key, 'PARSED_SCRIPT', seq)
        elif event['type'] == 'browser_observation_batch':
            for request in payload['observations']:
                public_request = {name: value for name, value in request.items()
                    if name != 'observation_id'}
                key = 'request:' + _digest([task['id'], public_request])[:24]
                nodes.setdefault(key, {'id': key, 'type': 'Request', **public_request})
                observation_id = request.get('observation_id')
                if isinstance(observation_id, str):
                    observation_ref = _digest([task['id'], 'browser-observation-v1', observation_id])
                    refs = nodes[key].setdefault('observation_refs', [])
                    if observation_ref not in refs:
                        refs.append(observation_ref)
                        refs.sort()
                    requests_by_observation_id[observation_id] = key
                    request_rows_by_observation_id[observation_id] = request
                # Same task is observed; request initiator/handler is NOT inferred.
                add_edge(task_node, key, 'OBSERVED_REQUEST', seq)
                page_capture_id = request.get('page_capture_id')
                page = pages_by_capture.get(page_capture_id) if isinstance(page_capture_id, str) else None
                if page:
                    add_edge(page, key, 'CLIENT_OBSERVED_IN_CAPTURED_MAIN_FRAME', seq)
        elif event['type'] == 'browser_response_page_binding_batch':
            for binding in payload.get('bindings', []):
                if not isinstance(binding, dict):
                    continue
                request = requests_by_observation_id.get(binding.get('observation_id'))
                page = pages_by_capture.get(binding.get('response_page_capture_id'))
                if request and page:
                    add_edge(page, request, 'COMMITTED_DOCUMENT_RESPONSE_FOR_CAPTURED_PAGE', seq)
                if binding.get('form_submission_state') != 'matched_unique':
                    continue
                observation_id = binding.get('observation_id')
                request_row = request_rows_by_observation_id.get(observation_id)
                action_id = binding.get('form_submission_action_id')
                action = action_rows_by_id.get(action_id)
                interaction = interactions_by_action_id.get(action_id)
                request_page_capture_id = binding.get('request_page_capture_id')
                if not (request_row and interaction and action and page and
                        request_row.get('resource_type') == 'mainFrame' and
                        request_row.get('method') in {'GET', 'POST'} and
                        action.get('event_type') == 'submit' and
                        action.get('same_origin_form') == 'yes' and
                        action.get('form_method') == str(request_row.get('method', '')).casefold() and
                        action.get('page_capture_id') == request_page_capture_id and
                        request_row.get('page_capture_id') == request_page_capture_id and
                        request_page_capture_id in pages_by_capture and
                        action_id not in duplicate_action_ids):
                    continue
                add_edge(interaction, request, 'FORM_SUBMIT_ASSOCIATED_WITH_DOCUMENT_REQUEST', seq)
        elif event['type'] == 'browser_action_batch':
            for index, action in enumerate(payload.get('records', [])):
                if not isinstance(action, dict) or not isinstance(action.get('action_id'), str):
                    continue
                interaction = 'interaction:' + _digest([task['id'], action['action_id']])[:24]
                if action['action_id'] in duplicate_action_ids:
                    continue
                if action['action_id'] not in action_rows_by_id:
                    action_rows_by_id[action['action_id']] = action
                    interactions_by_action_id[action['action_id']] = interaction
                else:
                    action_rows_by_id.pop(action['action_id'], None)
                    interactions_by_action_id.pop(action['action_id'], None)
                    duplicate_action_ids.add(action['action_id'])
                nodes[interaction] = {'id': interaction, 'type': 'Interaction',
                    **{key: action[key] for key in (
                        'event_type', 'target_tag', 'semantic_role', 'control_type', 'control_state',
                        'form_method', 'form_control_count', 'form_required_count', 'same_origin_form',
                        'input_kind') if key in action}}
                add_edge(task_node, interaction, 'OBSERVED_BROWSER_ACTION', seq)
                capture_id = action.get('page_capture_id')
                page = pages_by_capture.get(capture_id) if isinstance(capture_id, str) else None
                if page:
                    add_edge(page, interaction, 'CLIENT_ACTION_OBSERVED_ON_CAPTURED_PAGE', seq)
    return {'schema': 'bba-browser-target-graph-v1', 'task_id': task['id'],
        'revision': task['revision'], 'nodes': list(nodes.values()), 'edges': list(edges.values()),
        'classification': 'observation_graph_not_vulnerability_verdict'}


_REPORT_SURFACE_CATEGORIES = frozenset({
    'dom_markup_write', 'dom_text_write', 'prototype_member_write', 'dom_markup_call',
    'document_markup_call', 'dynamic_code_call', 'dynamic_function_constructor',
})
_REPORT_DOM_FIELDS = ('element_count', 'form_count', 'control_count', 'link_count',
                      'script_element_count', 'inline_event_handler_count')
_REPORT_MAX_CAPTURES = 20
_REPORT_MAX_SURFACE_REFERENCES = 32
_REPORT_MAX_SOURCE_FLOW_PATHS = 32
_REPORT_LABEL = re.compile(r'[a-z][a-z0-9_]{0,63}\Z')
_REPORT_SHA256 = re.compile(r'[0-9a-f]{64}\Z')


def _report_count(value):
    return value if type(value) is int and 0 <= value <= 1_000_000 else 0


def _report_label(value):
    return value if isinstance(value, str) and _REPORT_LABEL.fullmatch(value) else 'unknown'


def _report_hash(value):
    return value if isinstance(value, str) and _REPORT_SHA256.fullmatch(value) else None


EXCERPT_WINDOW = 6
EXCERPT_MAX_LINE_CHARS = 120
EXCERPT_MAX_CHARS = 2000


def _excerpt_ref(raw: bytes, line: int, window: int = EXCERPT_WINDOW) -> dict | None:
    """A bounded window of the exact bytes the analysis read, centred on the write.

    A model that is told "no guard within the budget" needs a way to check the claim itself. Re-
    fetching the script later would be different bytes, so the window is cut here, from the same
    buffer whose sha256 the row already carries. Bounded on purpose: at most `window` lines either
    side, short lines, and a hard character cap -- it is a reading aid, not a source dump.
    """
    if not isinstance(raw, (bytes, bytearray)) or type(line) is not int or line < 1:
        return None
    text = bytes(raw).decode('utf-8', 'replace')
    lines = text.split('\n')
    if line > len(lines):
        return None
    first = max(1, line - window)
    last = min(len(lines), line + window)
    rows, total, truncated = [], 0, False
    for number in range(first, last + 1):
        body = lines[number - 1]
        if len(body) > EXCERPT_MAX_LINE_CHARS:
            body, truncated = body[:EXCERPT_MAX_LINE_CHARS], True
        if total + len(body) > EXCERPT_MAX_CHARS:
            truncated = True
            break
        total += len(body)
        rows.append([number, body])
    if not rows:
        return None
    return {'line': line, 'first_line': first, 'last_line': rows[-1][0], 'lines': rows,
            'source_sha256': hashlib.sha256(bytes(raw)).hexdigest(), 'truncated': truncated}


def _attach_excerpts(candidates: list, bundles: dict) -> None:
    """Give each located write the code around it, cut from the bytes that were analysed."""
    for row in candidates[:4]:
        if not isinstance(row, dict):
            continue
        path, line = row.get('library_path'), row.get('library_line')
        raw = bundles.get(path) if isinstance(path, str) else None
        excerpt = _excerpt_ref(raw, line) if raw is not None else None
        if excerpt is not None:
            row['excerpt'] = excerpt


def _sink_guard_projection(value):
    """Project the sink's own key check without inventing one."""
    if not isinstance(value, dict):
        return {'state': 'unknown', 'scope': 'unknown', 'checks': []}
    state = value.get('state')
    # `writer_local` must survive this projection too. It means the only check found sits
    # inside the writing function itself, not on the call path that reaches it -- a real
    # reading, not a missing one. Dropping it to `unknown` here made the report say "no
    # evidence" for a library whose guard does not cover the path, and the reader then went
    # looking for source to decide what the analyser had already decided.
    if state not in {'present', 'absent', 'writer_local'}:
        return {'state': 'unknown', 'scope': 'unknown', 'checks': []}
    checks = []
    raw = value.get('checks')
    for row in (raw if isinstance(raw, list) else [])[:3]:
        if not isinstance(row, dict):
            continue
        literal = row.get('literal')
        line = row.get('line')
        if literal in {'__proto__', 'constructor', 'prototype'} and type(line) is int and line > 0:
            entry = {'literal': literal, 'line': line}
            if isinstance(row.get('via'), str) and row['via']:
                entry['via'] = row['via'][:60]
            # Whether this check sits on the call path that reached the write. A guard found
            # in the writer alone may protect something else entirely -- lodash's
            # `baseAssignValue` has `key == '__proto__'` in both the patched and unpatched
            # build -- so a reader needs to see which reading produced the hit.
            if row.get('on_call_chain') is True:
                entry['on_call_chain'] = True
            checks.append(entry)
    scope = value.get('scope')
    hops = value.get('hops')
    projected = {'state': state,
                 'scope': scope if scope in {'function_body', 'local_helper', 'external_script', 'none'} else 'unknown',
                 'hops': hops if type(hops) is int else None,
                 'checks': checks}
    if state == 'writer_local':
        projected['on_call_chain'] = False
        projected['covers_this_path'] = False
        projected['note'] = ('The only check found is inside the writing function itself, not on '
                             'the call path that reaches it. It may guard a different concern; '
                             'this is not evidence that the path is protected.')
    return projected


def project_source_analysis(event_rows):
    # Did a model actually run on this task's captures? A signed candidate receipt is the
    # only proof. Read it here rather than taking a flag, so the report cannot claim a
    # forward that never happened.
    # `event_rows` is a list of `(type, payload)` pairs, not dicts.
    model_forwarded = any(
        isinstance(pair, (tuple, list)) and len(pair) == 2 and
        pair[0] == 'browser_candidate_completed'
        for pair in (event_rows or []))
    """Summarize persisted browser source captures without exporting source text.

    The projection is bounded and contains static syntax references only. It
    deliberately does not infer source-to-request, taint, or vulnerability
    relationships from shared task membership.
    """
    payloads = []
    source_event_count = 0
    invalid_capture_count = 0
    invalid_script_count = 0
    for row in event_rows:
        if isinstance(row, dict):
            kind, payload = row.get('type'), row.get('payload', {})
        else:
            try:
                kind, payload = row[0], row[1]
            except (IndexError, KeyError, TypeError):
                continue
        if kind != 'browser_source_analysis':
            continue
        source_event_count += 1
        if (not isinstance(payload, dict) or not isinstance(payload.get('scripts'), list)
                or not isinstance(payload.get('dom'), dict)):
            invalid_capture_count += 1
            continue
        payloads.append(payload)

    captures = []
    for payload in payloads[-_REPORT_MAX_CAPTURES:]:
        scripts = payload['scripts']
        surface_counts = {}
        parse_status_counts = {}
        cpg_status_counts = {}
        lexical_coverage_counts = {}
        script_rows = []
        references = []
        source_flow_paths = []
        source_flow_status_counts = {}
        surface_count = 0
        references_omitted = 0
        source_flow_paths_omitted = 0
        for script in scripts:
            if not isinstance(script, dict):
                invalid_script_count += 1
                continue
            script_path = script.get('path')
            path_shape = safe_route_path(script_path) if isinstance(script_path, str) else '/'
            parse_status = _report_label(script.get('parse_status'))
            parse_status_counts[parse_status] = parse_status_counts.get(parse_status, 0) + 1
            surfaces = script.get('surfaces')
            surfaces = surfaces if isinstance(surfaces, list) else []
            surface_count += len(surfaces)
            script_surface_counts = {}
            source_hash = _report_hash(script.get('source_sha256'))
            for surface in surfaces:
                if not isinstance(surface, dict):
                    references_omitted += 1
                    continue
                category = surface.get('category')
                if not isinstance(category, str) or category not in _REPORT_SURFACE_CATEGORIES:
                    references_omitted += 1
                    continue
                script_surface_counts[category] = script_surface_counts.get(category, 0) + 1
                surface_counts[category] = surface_counts.get(category, 0) + 1
                line, column = surface.get('line'), surface.get('column')
                if (type(line) is not int or line < 1 or type(column) is not int or column < 1):
                    references_omitted += 1
                    continue
                if len(references) < _REPORT_MAX_SURFACE_REFERENCES:
                    references.append({
                        'script_path_shape': path_shape,
                        'source_sha256': source_hash,
                        'category': category,
                        'line': line,
                        'column': column,
                    })
                else:
                    references_omitted += 1
            cpg = script.get('cpg') if isinstance(script.get('cpg'), dict) else {}
            raw_cpg_status = cpg.get('status')
            cpg_status = raw_cpg_status if isinstance(raw_cpg_status, str) and raw_cpg_status in {
                'projected', 'unavailable'} else 'unknown'
            cpg_status_counts[cpg_status] = cpg_status_counts.get(cpg_status, 0) + 1
            lexical = cpg.get('lexical_coverage')
            if not isinstance(lexical, str) or lexical not in {'complete', 'partial'}:
                lexical = 'unknown'
            lexical_coverage_counts[lexical] = lexical_coverage_counts.get(lexical, 0) + 1
            binding = cpg.get('model_binding')
            flow = script.get('source_sink_flow')
            if _valid_source_flow(flow):
                flow_status = flow['status']
                flow_paths = flow['paths']
            else:
                flow_status, flow_paths = 'unknown', []
                if 'source_sink_flow' in script:
                    invalid_script_count += 1
            source_flow_status_counts[flow_status] = source_flow_status_counts.get(flow_status, 0) + 1
            for path in flow_paths:
                if len(source_flow_paths) >= _REPORT_MAX_SOURCE_FLOW_PATHS:
                    source_flow_paths_omitted += 1
                    continue
                source_flow_paths.append({
                    'script_path_shape': path_shape,
                    'source_sha256': source_hash,
                    **path,
                })
            source_flow_paths_omitted += _report_count(flow.get('omitted_path_count')) if _valid_source_flow(flow) else 0
            script_rows.append({
                'path_shape': path_shape,
                **({'source_kind': script['source_kind']}
                    if script.get('source_kind') in {RUNTIME_URL_MISSING_SOURCE_KIND, DOM_INLINE_SOURCE_KIND} else {}),
                'source_sha256': source_hash,
                'byte_length': _report_count(script.get('byte_length')),
                'parse_status': parse_status,
                'ast_node_count': _report_count(script.get('ast_node_count')),
                'static_surface_count': len(surfaces),
                'surface_category_counts': script_surface_counts,
                'cpg_status': cpg_status,
                # `not_registered` is the CPG projection's own state: the graph was built
                # but no model consumed *this projection*. That is accurate for the CPG
                # stage and misleading for the task, because Model B does run -- on the
                # capture, through `/source-model-b`, not on this graph. The caller passes
                # `model_forwarded` when a signed candidate receipt exists so the report
                # can say which of the two happened instead of always reporting the first.
                'cpg_model_binding': ('forwarded_via_source_model_b'
                    if model_forwarded else _report_label(binding)),
                'cpg_node_count': _report_count(cpg.get('node_count')),
                'cpg_edge_count': _report_count(cpg.get('edge_count')),
                'cpg_known_gap_count': len(cpg.get('known_gaps', []))
                    if isinstance(cpg.get('known_gaps'), list) else 0,
                'cpg_lexical_coverage': lexical,
                'source_sink_flow_status': flow_status,
                'source_sink_flow_path_count': len(flow_paths),
                'source_sink_flow_scope': flow.get('analysis_scope')
                    if _valid_source_flow(flow) else 'unknown',
            })
        dom = payload['dom']
        source_binding = payload.get('script_dom_binding')
        if isinstance(source_binding, dict) and source_binding.get('schema') == 'bba-script-dom-binding-v1':
            source_binding_projection = {
                'state': source_binding.get('state')
                    if source_binding.get('state') in {'matched_by_url_and_source_fingerprint', 'partial'} else 'unknown',
                **{field: _report_count(source_binding.get(field)) for field in (
                    'dom_script_element_count', 'inspected_script_count', 'executable_script_count',
                    'inert_script_count', 'inventory_truncated_count', 'source_unavailable_count',
                    'runtime_script_count', 'matched_inline_count', 'matched_external_count',
                    'unmatched_dom_count', 'unmatched_runtime_count', 'zero_effect_noop_excluded_count',
                    'zero_effect_noop_hash_bound_count')},
                **({'unmatched_runtime_reason_counts': {
                    key: _report_count(count) for key, count in source_binding['unmatched_runtime_reason_counts'].items()
                }} if isinstance(source_binding.get('unmatched_runtime_reason_counts'), dict) else {}),
                **({'script_url_missing_metadata_counts': {
                    field: {category: _report_count(count) for category, count in counts.items()}
                    for field, counts in source_binding['script_url_missing_metadata_counts'].items()
                }} if isinstance(source_binding.get('script_url_missing_metadata_counts'), dict) else {}),
            }
        else:
            source_binding_projection = None
        crossing = payload.get('library_crossing')
        library_crossing = None
        if (isinstance(crossing, dict)
                and crossing.get('status') == 'static_library_sink_candidate'
                and isinstance(crossing.get('candidates'), list)
                and crossing['candidates']
                and isinstance(crossing['candidates'][0], dict)):
            row = crossing['candidates'][0]
            library_crossing = {
                'status': 'static_library_sink_candidate',
                'page_path_shape': safe_route_path(crossing.get('page_path') or '/'),
                'call_line': _report_count(row.get('page_call_line')),
                'source_category': (row.get('source_category')
                    if row.get('source_category') in {'url_location', 'dom_input_value'}
                    else None),
                'source_line': _report_count(row.get('source_line')),
                'library_path_shape': safe_route_path(row.get('library_path') or '/'),
                'library_function': (row.get('library_function')
                    if isinstance(row.get('library_function'), str) else None),
                'library_line': _report_count(row.get('library_line')),
                # Whether the writing function itself checks the dangerous key: the fact that
                # decides if a candidate is worth pursuing.  Bounded to a literal and a line.
                'sink_guard': _sink_guard_projection(row.get('sink_guard')),
                'does_not_prove': (crossing.get('does_not_prove')
                    if isinstance(crossing.get('does_not_prove'), str) else None),
            }
        captures.append({
            'capture_id': payload.get('capture_id') if isinstance(payload.get('capture_id'), str) else None,
            'collector': payload.get('collector') if isinstance(payload.get('collector'), str) and payload.get('collector') in {
                'desktop_dom_and_cdp_main_frame_scripts', 'container_cdp_dom_and_network_partial'} else 'unknown',
            'page_path_shape': safe_route_path(payload['page_path'])
                if isinstance(payload.get('page_path'), str) else '/',
            'coverage': payload.get('coverage')
                if isinstance(payload.get('coverage'), str) and
                    payload.get('coverage') in {'partial', 'parsed_main_frame_scripts'} else 'unknown',
            'backend_source': 'not_provided',
            'input_sha256': _report_hash(payload.get('input_sha256')),
            'dom_counts': {field: _report_count(dom.get(field)) for field in _REPORT_DOM_FIELDS},
            'form_topology': project_form_topology(dom, payload.get('navigation')),
            # The page's own words and pictures, carried into the report. Bounded by the
            # same caps the capture enforced; absent when the capture predates them.
            **({'text': payload['text']} if isinstance(payload.get('text'), dict) else {}),
            **({'images': payload['images']} if isinstance(payload.get('images'), dict) else {}),
            'script_dom_binding': source_binding_projection,
            'script_count': len(scripts),
            'omitted_script_count': _report_count(payload.get('omitted_script_count')),
            'parse_status_counts': parse_status_counts,
            'cpg_status_counts': cpg_status_counts,
            'cpg_lexical_coverage_counts': lexical_coverage_counts,
            'static_surface_count': surface_count,
            'surface_category_counts': surface_counts,
            'surface_references': references,
            'surface_references_omitted_count': references_omitted,
            'source_sink_flow_status_counts': source_flow_status_counts,
            'library_crossing': library_crossing,
            'source_sink_flow_paths': source_flow_paths,
            'source_sink_flow_paths_omitted_count': source_flow_paths_omitted,
            'scripts': script_rows,
            # Where the external scripts came from. Reported because "the page had 9 script
            # elements and we analysed 2" is a fact a reader must be able to check, and
            # because a bundle's origin is what tells you whether the logic is the site's
            # own or a vendor's.
            'external_scripts': _external_script_projection(payload.get('external_scripts')),
        })

    capture_count = source_event_count
    state = ('not_observed' if capture_count == 0 else
             'incomplete' if invalid_capture_count or invalid_script_count or
                len(payloads) != capture_count else 'observed')
    return {
        'state': state,
        'classification': 'static_surfaces_not_vulnerability_evidence',
        'attestation_status': 'client_observation_only',
        'capture_count': capture_count,
        'included_count': len(captures),
        'truncated': len(payloads) > len(captures),
        'invalid_capture_count': invalid_capture_count,
        'invalid_script_count': invalid_script_count,
        'captures': captures,
        'scope_limit': 'Static browser-source flow candidates use same-script same-function reaching definitions only; sanitizers, full control flow, async/browser semantics, cross-script heap/global flow, vulnerability verdict, and backend-source coverage are not established.',
    }
