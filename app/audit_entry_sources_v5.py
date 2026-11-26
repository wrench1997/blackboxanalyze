"""New source-group split frozen before training; bounded DOM truth is external."""
import hashlib

GROUPS={
 'field_reference_direct_v6':('train',"""const form=document.querySelector('#probe');const output=document.querySelector('#result');
const field=form.elements.namedItem('value');function render(data){output.innerHTML=data;}
function receive(event){event.preventDefault();__ACTION__}form.addEventListener('submit',receive);""",'field.__MEMBER__'),
 'chained_field_alias_v6':('train',"""const form=document.getElementById('probe');const output=document.getElementById('result');
const input=form.elements.namedItem('value');const field=input;const reader=field;
function render(data){output.innerHTML=data;}const receive=(event)=>{event.preventDefault();__ACTION__};form.addEventListener('submit',receive);""",'reader.__MEMBER__'),
 'parameter_field_alias_v6':('train',"""function install(control,output,form){const reader=control;
const render=function(data){output.innerHTML=data;};function receive(event){event.preventDefault();__ACTION__}
form.addEventListener('submit',receive);}const root=document.getElementById('probe');
install(root.elements.namedItem('value'),document.getElementById('result'),root);""",'reader.__MEMBER__'),
 'reader_factory_v6':('train',"""function makeReader(field){return function(){return field.__MEMBER__;};}
const form=document.getElementById('probe');const output=document.getElementById('result');
const read=makeReader(form.elements.namedItem('value'));const render=(data)=>{output.innerHTML=data;};
function receive(event){event.preventDefault();__ACTION__}form.addEventListener('submit',receive);""",'read()'),
 'nested_const_blocks_v6':('train',"""const form=document.getElementById('probe');const output=document.getElementById('result');
const control=form.elements.namedItem('value');{const field=control;const alias=field;
function render(data){output.innerHTML=data;}function receive(event){event.preventDefault();__ACTION__}
form.addEventListener('submit',receive);}""",'alias.__MEMBER__'),
 'callback_arg_bridge_v6':('train',"""const form=document.getElementById('probe');const output=document.getElementById('result');
const field=form.elements.namedItem('value');function render(data){output.innerHTML=data;}
function relay(control,event){event.preventDefault();__ACTION__}
const receive=function(event){relay(field,event);};form.addEventListener('submit',receive);""",'control.__MEMBER__'),
 'class_wrapped_field_v6':('test',"""const form=document.getElementById('probe');const output=document.getElementById('result');
class Reader{constructor(field){this.field=field;}read(){return this.field.__MEMBER__;}}
const reader=new Reader(form.elements.namedItem('value'));const render=(data)=>{output.innerHTML=data;};
function receive(event){event.preventDefault();__ACTION__}form.addEventListener('submit',receive);""",'reader.read()'),
 'identity_return_field_v6':('test',"""function identity(field){return field;}const form=document.getElementById('probe');
const output=document.getElementById('result');const field=identity(form.elements.namedItem('value'));
function read(){return field.__MEMBER__;}function render(data){output.innerHTML=data;}
const receive=(event)=>{event.preventDefault();__ACTION__};form.addEventListener('submit',receive);""",'read()'),
 'object_method_dispatch_v6':('test',"""const form=document.getElementById('probe');const output=document.getElementById('result');
const reader={field:form.elements.namedItem('value'),read(){return this.field.__MEMBER__;}};
function render(data){output.innerHTML=data;}function receive(event){event.preventDefault();__ACTION__}
form.addEventListener('submit',receive);""",'reader.read()'),
}
VARIANTS=('vulnerable','fixed','boolean_field','neutral_object','dormant')


def describe(ref):
    if not isinstance(ref,str) or ref.count(':')!=1:raise ValueError('unknown_entry_v5_case')
    group,variant=ref.split(':')
    if group not in GROUPS or variant not in VARIANTS:raise ValueError('unknown_entry_v5_case')
    return group,variant,GROUPS[group][0]


def case_source(ref):
    group,variant,_=describe(ref);_,template,read=GROUPS[group]
    member='checked' if variant=='boolean_field' else 'value'
    read=read.replace('__MEMBER__',member);template=template.replace('__MEMBER__',member)
    action='render('+read+');'
    if variant=='neutral_object':action="const neutral={value:'bba-neutral'};render(neutral.value);"
    if variant=='dormant':action='output.textContent='+read+';'
    source=template.replace('__ACTION__',action)
    return source.replace('.innerHTML=', '.textContent=') if variant=='fixed' else source


def fixture_source(ref):
    if describe(ref)[2]=='test':raise ValueError('entry_v5_heldout_not_admitted')
    return case_source(ref)


def protocol():
    rows=[]
    for group,(split,_,_) in GROUPS.items():
        for variant in VARIANTS:
            ref=group+':'+variant
            rows.append({'case_ref':ref,'group':group,'split':split,'source_sha256':hashlib.sha256(case_source(ref).encode()).hexdigest(),
                'expected_bounded_probe':'positive' if variant=='vulnerable' else 'negative',
                'training_admission':'pending_fresh_independent_oracle' if split=='train' else 'forbidden'})
    return {'schema':'bba-source-receiver-field-cohort-v5','cases':rows,'counts':{'train':30,'test':15},
        'input_profile':'source_scope_entry_v5','threshold':.5,'replays_per_case':2,
        'source_scope':'locally authored synthetic DOM, not CVE or arbitrary website coverage',
        'negative_scope':'bounded controlled-probe effect, not globally safe code',
        'transport':'GET page plus DOM form submit; no HTTP POST coverage claim',
        'heldout_graphs_before_training_gate':False,'raw_oracle_context_allowed':False,
        'default_changed':False,'promotion_allowed':False,'training_allowed':False,'repair_learning_required':False}
