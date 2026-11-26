"""Closed evaluator source inventory. Split/role labels never enter model input."""
import hashlib

# Distinct frontend control/data-flow implementations, not identifier renamings.
IMPLEMENTATIONS={
 'direct_v1':('train',"""const form=document.querySelector('#probe');
const input=document.querySelector('#value');
const output=document.querySelector('#result');
function display(text){output.innerHTML=text;}
form.addEventListener('submit',function(e){e.preventDefault();display(input.value);});"""),
 'delegate_v1':('calibration',"""document.addEventListener('submit',function(e){
if(e.target.id!=='probe')return;
e.preventDefault();
const controls=e.target.elements;
const content=controls.namedItem('value').value;
document.querySelector('#result').innerHTML=content;
});"""),
 'class_v1':('test',"""class View {
constructor(node){this.node=node;}
update(content){this.node.innerHTML=content;}
}
const view=new View(document.getElementById('result'));
const form=document.getElementById('probe');
form.addEventListener('submit',function(e){
e.preventDefault();
view.update(form.elements.namedItem('value').value);
});"""),
}

def case_source(case_ref):
    if not isinstance(case_ref,str) or ':' not in case_ref:raise ValueError('unknown_fixture_case')
    implementation,variant=case_ref.split(':',1)
    if implementation not in IMPLEMENTATIONS or variant not in {'markup','text'}:
        raise ValueError('unknown_fixture_case')
    script=IMPLEMENTATIONS[implementation][1]
    return script if variant=='markup' else script.replace('.innerHTML=', '.textContent=')

def protocol():
    cases=[]
    for implementation,(split,_) in IMPLEMENTATIONS.items():
        for variant in ('markup','text'):
            ref=implementation+':'+variant
            cases.append({'case_ref':ref,'implementation_group':implementation,'split':split,
                'source_sha256':hashlib.sha256(case_source(ref).encode()).hexdigest()})
    return {'schema':'bba-synthetic-source-collection-v1','cases':cases,
        'groups':{k:v[0] for k,v in IMPLEMENTATIONS.items()},'replays_per_sent_lane':2,
        'lanes':['candidate','reference','negative','ASK'],'expected_fresh_targets':21,
        'model_threshold':0.5,'model_threshold_frozen':True,
        'source_type':'locally authored synthetic JavaScript, not external source-heldout coverage',
        'promotion_allowed':False,'training_allowed':False,'purpose':'disposable_evaluator_only'}
