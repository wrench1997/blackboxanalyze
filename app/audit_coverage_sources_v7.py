"""Independent coverage sources; labels stay evaluator-side, not model context."""
import hashlib

TRAIN={
 'factory_owned_class_lane_v8':("""const form=document.getElementById('probe');const output=document.getElementById('result');const input=form.elements.namedItem('value');
class Reader{constructor(port){this.port=port;}pull(){const result=this.port.__MEMBER__;return result;}}
function install(){const selected=__SELECT__;return new Reader(selected);}const channel=install();
function render(data){output.innerHTML=data;}function receive(event){event.preventDefault();__ACTION__}form.addEventListener('submit',receive);""",'channel.pull()'),
 'class_param_bridge_lane_v8':("""const form=document.querySelector('#probe');const output=document.querySelector('#result');const input=form.elements.namedItem('value');const selected=__SELECT__;
class Reader{constructor(port){this.port=port;}pull(port){const result=port.__MEMBER__;return result;}}
const channel=new Reader(selected);function forward(reader){return reader.pull(reader.port);}
function render(data){output.innerHTML=data;}const receive=(event)=>{event.preventDefault();__ACTION__};form.addEventListener('submit',receive);""",'forward(channel)'),
 'object_pair_proxy_lane_v8':("""const form=document.getElementById('probe');const output=document.getElementById('result');const input=form.elements.namedItem('value');
const channel={port:__SELECT__,pull(){const result=this.port.__MEMBER__;return result;}};
function transfer(reader){return reader.pull();}function render(data){output.innerHTML=data;}
function receive(event){event.preventDefault();__ACTION__}form.addEventListener('submit',receive);""",'transfer(channel)'),
 'function_return_proxy_lane_v8':("""const form=document.getElementById('probe');const output=document.getElementById('result');const input=form.elements.namedItem('value');
const selected=__SELECT__;function wrap(){const record=selected;return record;}function extract(){const result=wrap().__MEMBER__;return result;}
function render(data){output.innerHTML=data;}function receive(event){event.preventDefault();__ACTION__}form.addEventListener('submit',receive);""",'extract()'),
 'closure_deferred_lane_v8':("""const form=document.querySelector('#probe');const output=document.querySelector('#result');const input=form.elements.namedItem('value');const selected=__SELECT__;
function wrap(){return {slot:selected};}const extract=()=>{const result=wrap().slot.__MEMBER__;return result;};
function render(data){output.innerHTML=data;}function receive(event){event.preventDefault();__ACTION__}form.addEventListener('submit',receive);""",'extract()'),
}
TEST={
 'class_inheritance_slot_v8':("""const form=document.getElementById('probe');const output=document.getElementById('result');const input=form.elements.namedItem('value');
class Base{constructor(port){this.port=port;}}class Reader extends Base{pull(){return this.port.__MEMBER__;}}
const channel=new Reader(__SELECT__);function render(data){output.innerHTML=data;}
const receive=(event)=>{event.preventDefault();__ACTION__};form.addEventListener('submit',receive);""",'channel.pull()'),
 'object_callback_closure_v8':("""const form=document.querySelector('#probe');const output=document.querySelector('#result');const input=form.elements.namedItem('value');
const state={port:__SELECT__};const channel={pull(){return ()=>state.port.__MEMBER__;}};const extract=channel.pull();
function render(data){output.innerHTML=data;}function receive(event){event.preventDefault();__ACTION__}form.addEventListener('submit',receive);""",'extract()'),
 'returned_slot_chain_v8':("""const form=document.getElementById('probe');const output=document.getElementById('result');const input=form.elements.namedItem('value');const selected=__SELECT__;
function outer(){return {inner(){return selected;}};}function extract(){return outer().inner().__MEMBER__;}
function render(data){output.innerHTML=data;}const receive=function(event){event.preventDefault();__ACTION__};form.addEventListener('submit',receive);""",'extract()'),
}
VARIANTS=('dom_value','dom_boolean','object_checked_string','object_constant','fixed','dormant')
def describe(ref):
    if not isinstance(ref,str) or ref.count(':')!=1:raise ValueError('unknown_coverage_case')
    group,variant=ref.split(':')
    if group not in TRAIN|TEST or variant not in VARIANTS:raise ValueError('unknown_coverage_case')
    return group,variant,'train' if group in TRAIN else 'test'
def case_source(ref):
    group,variant,_=describe(ref);template,read=(TRAIN|TEST)[group]
    member='checked' if variant in {'dom_boolean','object_checked_string'} else 'value'
    selected='input'
    # Read at submit time, not a page-load snapshot of the initially empty field.
    if variant=='object_checked_string':selected='({get checked(){return input.value;}})'
    if variant=='object_constant':selected="({value:'bba-neutral'})"
    source=template.replace('__MEMBER__',member).replace('__SELECT__',selected)
    action='output.textContent='+read+';' if variant=='dormant' else 'render('+read+');'
    source=source.replace('__ACTION__',action)
    return source.replace('.innerHTML=','.textContent=') if variant=='fixed' else source
def fixture_source(ref):
    if describe(ref)[2]!='train':raise ValueError('coverage_heldout_not_admitted')
    return case_source(ref)
def protocol():
    cases=[]
    for group in TRAIN|TEST:
        for variant in VARIANTS:
            ref=group+':'+variant
            cases.append(dict(case_ref=ref,group=group,split=describe(ref)[2],source_sha256=hashlib.sha256(case_source(ref).encode()).hexdigest(),expected_bounded_probe='positive' if variant in {'dom_value','object_checked_string'} else 'negative',training_admission='pending_fresh_source_review' if group in TRAIN else 'forbidden'))
    return dict(schema='bba-coverage-new-source-cohort-v7',cases=cases,counts={'train':30,'test':18},input_profile='source_scope_entry_v6',threshold=.5,replays_per_case=2,
        source_scope='independent locally authored source groups; not CVE or implementation-heldout proof',negative_scope='bounded controlled nonce effect only, not globally safe code',
        transport='GET page plus DOM form submit, not HTTP POST',heldout_graphs_before_training_gate=False,training_allowed=False,promotion_allowed=False,default_changed=False,repair_learning_required=False)
