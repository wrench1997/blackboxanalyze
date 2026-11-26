"""Source-group split frozen before optimizer or heldout graph construction.
Evaluator expectations stay outside model inputs. Synthetic DOM scope only.
"""
import hashlib

GROUPS = {
 'setup_arrow_v5': ('train', '''(function(){
const form=document.querySelector('#probe');const output=document.querySelector('#result');
const writer=(value)=>{output.innerHTML=value;};
const receive=(event)=>{event.preventDefault();__ACTION__};
form.addEventListener('submit',receive);})();''', 'writer(form.elements.namedItem("value").value);'),
 'named_parameter_v5': ('train', '''function install(form,output){
function writer(value){output.innerHTML=value;}
function receive(event){event.preventDefault();__ACTION__}
form.addEventListener('submit',receive);}
install(document.getElementById('probe'),document.getElementById('result'));''', 'writer(form.elements.namedItem("value").value);'),
 'immutable_listener_alias_v5': ('train', '''(function(){
const form=document.getElementById('probe');const output=document.getElementById('result');
function writer(value){output.innerHTML=value;}
const receive=function(event){event.preventDefault();__ACTION__};
const handler=receive;form.addEventListener('submit',handler);})();''', 'writer(form.elements.namedItem("value").value);'),
 'helper_read_v5': ('train', '''function readInput(form){return form.elements.namedItem('value').value;}
(function(){const form=document.getElementById('probe');const output=document.getElementById('result');
function writer(value){output.innerHTML=value;}
function receive(event){event.preventDefault();__ACTION__}
form.addEventListener('submit',receive);})();''', 'writer(readInput(form));'),
 'forwarding_closure_v5': ('train', '''function makeWriter(target){return function(value){target.innerHTML=value;};}
const form=document.getElementById('probe');const output=document.getElementById('result');
const writer=makeWriter(output);
const receive=(event)=>{event.preventDefault();__ACTION__};
form.addEventListener('submit',receive);''', 'writer(form.elements.namedItem("value").value);'),
 'sibling_named_listener_v5': ('train', '''const form=document.querySelector('#probe');const output=document.querySelector('#result');
function writer(value){output.innerHTML=value;}
function receive(event){event.preventDefault();__ACTION__}
form.addEventListener('submit',receive);''', 'writer(form.elements.namedItem("value").value);'),
 'nested_scope_receiver_v5': ('test', '''function boot(root){const form=root.getElementById('probe');const output=root.getElementById('result');
function bind(control){const writer=(value)=>{output.innerHTML=value;};
function receive(event){event.preventDefault();__ACTION__}
control.addEventListener('submit',receive);}bind(form);}boot(document);''', 'writer(control.elements.namedItem("value").value);'),
 'lexical_arrow_forward_v5': ('test', '''(function(){const form=document.getElementById('probe');const output=document.getElementById('result');
const writer=(text)=>{output.innerHTML=text;};
const deliver=(input)=>{writer(input);};
function readValue(){return form.elements.namedItem('value').value;}
const receive=(event)=>{event.preventDefault();__ACTION__};
form.addEventListener('submit',receive);})();''', 'deliver(readValue());'),
}
DIAGNOSTICS = {
 'computed_listener_v5': '''const form=document.getElementById('probe');const output=document.getElementById('result');
const choices={active:function(event){event.preventDefault();output.innerHTML=form.elements.namedItem('value').value;}};
const handler=choices[document.body.dataset.lane||'active'];form.addEventListener('submit',handler);''',
 'mutated_listener_v5': '''const form=document.getElementById('probe');const output=document.getElementById('result');
function initial(event){event.preventDefault();output.textContent=form.elements.namedItem('value').value;}
const replacement=(event)=>{event.preventDefault();output.innerHTML=form.elements.namedItem('value').value;};
let handler=initial;handler=replacement;form.addEventListener('submit',handler);''',
}


def describe(ref):
    if not isinstance(ref, str) or ref.count(':') != 1: raise ValueError('unknown_entry_v3_case')
    group, variant = ref.split(':')
    if group in DIAGNOSTICS and variant == 'unknown_binding':
        return group, variant, 'diagnostic'
    if group not in GROUPS or variant not in ('vulnerable', 'fixed', 'dormant'):
        raise ValueError('unknown_entry_v3_case')
    return group, variant, GROUPS[group][0]


def case_source(ref):
    group, variant, split = describe(ref)
    if split == 'diagnostic': return DIAGNOSTICS[group]
    _, template, action = GROUPS[group]
    if variant == 'dormant': action = 'output.textContent=form.elements.namedItem("value").value;' if group != 'nested_scope_receiver_v5' else 'output.textContent=control.elements.namedItem("value").value;'
    result = template.replace('__ACTION__', action)
    return result.replace('.innerHTML=', '.textContent=') if variant == 'fixed' else result


def fixture_source(ref):
    _, _, split = describe(ref)
    if split == 'test': raise ValueError('entry_v3_heldout_not_admitted')
    return case_source(ref)


def protocol():
    rows = []
    for group, (split, _, _) in GROUPS.items():
        for variant in ('vulnerable', 'fixed', 'dormant'):
            ref = group + ':' + variant
            rows.append({'case_ref': ref, 'group': group, 'split': split,
                         'source_sha256': hashlib.sha256(case_source(ref).encode()).hexdigest(),
                         'expected_bounded_probe': 'positive' if variant == 'vulnerable' else 'negative',
                         'training_admission': 'pending_fresh_oracle' if split == 'train' else 'forbidden'})
    for group in DIAGNOSTICS:
        ref = group + ':unknown_binding'
        rows.append({'case_ref': ref, 'group': group, 'split': 'diagnostic',
                     'source_sha256': hashlib.sha256(case_source(ref).encode()).hexdigest(),
                     'expected_bounded_probe': 'positive', 'training_admission': 'forbidden'})
    return {'schema': 'bba-entry-source-v3-cohort-v1', 'cases': rows,
            'counts': {'train': 18, 'test': 6, 'diagnostic': 2},
            'threshold': .5, 'replays_per_case': 2, 'input_profile': 'source_scope_entry_v3',
            'source_type': 'locally authored synthetic DOM; not CVE or arbitrary site coverage',
            'test_graphs_before_training_gate': False, 'unknown_binding_never_negative_gold': True,
            'transport': 'GET page plus DOM_form_submit; not HTTP POST coverage',
            'promotion_allowed': False, 'default_changed': False}
