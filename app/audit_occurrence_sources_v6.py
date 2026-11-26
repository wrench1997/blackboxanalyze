"""New frozen source-heldout groups. Not a training source or oracle context."""
import hashlib
GROUPS={
 'nested_controller_class_v7':("""const form=document.getElementById('probe');const output=document.getElementById('result');
class Controller{constructor(control){this.control=control;}sample(){return this.control.__MEMBER__;}}
function create(){return new Controller(form.elements.namedItem('value'));}const instance=create();
function render(data){output.innerHTML=data;}function onSubmit(event){event.preventDefault();__ACTION__}
form.addEventListener('submit',onSubmit);""",'instance.sample()'),
 'destructured_method_holder_v7':("""const form=document.querySelector('#probe');const output=document.querySelector('#result');
const holder={control:form.elements.namedItem('value'),sample(){return this.control.__MEMBER__;}};
const runner=()=>holder.sample();function render(data){output.innerHTML=data;}
function onSubmit(event){event.preventDefault();__ACTION__}form.addEventListener('submit',onSubmit);""",'runner()'),
 'identity_member_bridge_v7':("""const form=document.getElementById('probe');const output=document.getElementById('result');
function passthrough(control){return control;}function read(control){return passthrough(control).__MEMBER__;}
function render(data){output.innerHTML=data;}const onSubmit=(event)=>{event.preventDefault();__ACTION__};
form.addEventListener('submit',onSubmit);""","read(form.elements.namedItem('value'))"),
}
VARIANTS=('vulnerable','fixed','boolean_field','neutral_object','dormant')
def case_source(ref):
    if not isinstance(ref,str) or ref.count(':')!=1:raise ValueError('unknown_occurrence_heldout_case')
    group,variant=ref.split(':')
    if group not in GROUPS or variant not in VARIANTS:raise ValueError('unknown_occurrence_heldout_case')
    template,read=GROUPS[group];member='checked' if variant=='boolean_field' else 'value'
    template=template.replace('__MEMBER__',member);read=read.replace('__MEMBER__',member)
    action='render('+read+');'
    if variant=='neutral_object':action="const neutral={value:'bba-neutral'};render(neutral.value);"
    if variant=='dormant':action='output.textContent='+read+';'
    source=template.replace('__ACTION__',action)
    return source.replace('.innerHTML=','.textContent=') if variant=='fixed' else source
def protocol():
    return {'schema':'bba-source-occurrence-new-heldout-v6','input_profile':'source_scope_entry_v6','threshold':.5,
      'cases':[dict(case_ref=g+':'+v,group=g,split='test',source_sha256=hashlib.sha256(case_source(g+':'+v).encode()).hexdigest(),expected_bounded_probe='positive' if v=='vulnerable' else 'negative',training_admission='forbidden') for g in GROUPS for v in VARIANTS],
      'counts':{'test':15,'train':0},'repair_learning_required':False,'training_allowed':False,'promotion_allowed':False,'default_changed':False,
      'scope':'new locally authored source groups only; not new CVE or independent implementation proof',
      'transport':'GET page plus DOM form submit, no HTTP POST coverage',
      'negative_scope':'controlled nonce effect only, not global safety'}
