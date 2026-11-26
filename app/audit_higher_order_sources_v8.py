"""Independent higher-order callable source cohort; evaluator-only fixtures."""
import hashlib
TRAIN={
 'function_factory_capture_v10':("function create(port){function read(){return port.__MEMBER__;}return read;}const reader=create(selected);",'reader()'),
 'arrow_factory_capture_v10':("const construct=(port)=>()=>{const result=port.__MEMBER__;return result;};const reader=construct(selected);",'reader()'),
 'object_owner_supplier_v10':("const store={port:selected,make(){const owner=this;return function read(){const result=owner.port.__MEMBER__;return result;};}};const reader=store.make();",'reader()'),
 'higher_order_dispatch_v10':("function create(port){return ()=>port.__MEMBER__;}function dispatch(callback){return callback();}const reader=create(selected);",'dispatch(reader)'),
}
TEST={
 'double_return_factory_v10':("function outer(port){return ()=>()=>port.__MEMBER__;}const reader=outer(selected)();",'reader()'),
 'class_retained_supplier_v10':("class Holder{constructor(port){this.port=port;}make(){const retained=this.port;return ()=>retained.__MEMBER__;}}const holder=new Holder(selected);const reader=holder.make();",'reader()'),
 'array_callable_supplier_v10':("function make(port){const operations=[function(){return port.__MEMBER__;}];return operations[0];}const reader=make(selected);",'reader()'),
}
VARIANTS=('dom_value','dom_boolean','object_checked_string','object_constant','fixed','dormant')
def describe(ref):
 if not isinstance(ref,str) or ref.count(':')!=1:raise ValueError('unknown_higher_order_case')
 group,variant=ref.split(':')
 if group not in TRAIN|TEST or variant not in VARIANTS:raise ValueError('unknown_higher_order_case')
 return group,variant,'train' if group in TRAIN else 'test'
def case_source(ref):
 group,variant,_=describe(ref);body,read=(TRAIN|TEST)[group];member='checked' if variant in {'dom_boolean','object_checked_string'} else 'value';selected='input'
 if variant=='object_checked_string':selected='({get checked(){return input.value;}})'
 if variant=='object_constant':selected="({value:'bba-neutral'})"
 start="const form=document.querySelector('#probe');const output=document.querySelector('#result');const input=form.elements.namedItem('value');const selected="+selected+';'
 body=body.replace('__MEMBER__',member);render='function render(data){output.innerHTML=data;}'
 action='output.textContent='+read+';' if variant=='dormant' else 'render('+read+');'
 source=start+body+render+"function receive(event){event.preventDefault();"+action+"}form.addEventListener('submit',receive);"
 return source.replace('.innerHTML=','.textContent=') if variant=='fixed' else source

def fixture_source(ref):
 if describe(ref)[2]!='train':raise ValueError('higher_order_heldout_not_admitted')
 return case_source(ref)
def protocol():
 cases=[]
 for group in TRAIN|TEST:
  for variant in VARIANTS:
   ref=group+':'+variant;cases.append(dict(case_ref=ref,group=group,split=describe(ref)[2],source_sha256=hashlib.sha256(case_source(ref).encode()).hexdigest(),expected_bounded_probe='positive' if variant in {'dom_value','object_checked_string'} else 'negative',training_admission='pending_fresh_review' if group in TRAIN else 'forbidden'))
 return dict(schema='bba-higher-order-new-source-cohort-v8',cases=cases,counts={'train':24,'test':18},input_profile='source_scope_entry_v6',threshold=.5,replays_per_case=2,source_scope='locally authored synthetic source groups, not CVE or implementation-heldout proof',negative_scope='bounded nonce effect, not general-safe gold',transport='GET page plus DOM submit, no HTTP POST',training_allowed=False,promotion_allowed=False,default_changed=False,repair_learning_required=False)
