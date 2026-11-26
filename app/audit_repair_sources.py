"""Preregistered repair cohort, separate from consumed G1 diagnostics.
Labels and splits are evaluator-side; only graph abstractions enter model data.
"""
import hashlib
GROUPS={
 'bound_class_v2':('train',"""class Presenter {
 constructor(node){this.output=node;}
 write(value){this.output.innerHTML=value;}
}
const presenter=new Presenter(document.querySelector('#result'));
const form=document.querySelector('#probe');
function receive(event){event.preventDefault();presenter.write(form.elements.namedItem('value').value);}
form.addEventListener('submit',receive);"""),
 'closure_writer_v2':('train',"""function makeWriter(node){return function(value){node.innerHTML=value;};}
const writer=makeWriter(document.getElementById('result'));
const form=document.getElementById('probe');
form.addEventListener('submit',function(event){event.preventDefault();writer(form.elements.namedItem('value').value);});"""),
 'object_dispatch_v2':('calibration',"""const handler={receive(event){event.preventDefault();const value=event.target.elements.namedItem('value').value;document.getElementById('result').innerHTML=value;}};
document.getElementById('probe').addEventListener('submit',function(event){handler.receive(event);});"""),
 'callback_pipeline_v2':('test',"""function readControl(form){return form.elements.namedItem('value').value;}
function applyValue(writer,value){writer(value);}
function writeOutput(value){document.getElementById('result').innerHTML=value;}
const form=document.getElementById('probe');
form.addEventListener('submit',function(event){event.preventDefault();applyValue(writeOutput,readControl(form));});"""),
}
def case_source(ref):
 if not isinstance(ref,str) or ':' not in ref:raise ValueError('unknown_repair_case')
 group,variant=ref.split(':',1)
 if group not in GROUPS or variant not in {'markup','text'}:raise ValueError('unknown_repair_case')
 source=GROUPS[group][1]
 return source if variant=='markup' else source.replace('.innerHTML=', '.textContent=')
def protocol():
 return {'schema':'bba-repair-source-cohort-v1','groups':{k:v[0] for k,v in GROUPS.items()},
  'cases':[{'case_ref':g+':'+v,'implementation_group':g,'split':s,'source_sha256':hashlib.sha256(case_source(g+':'+v).encode()).hexdigest()}
   for g,(s,_) in GROUPS.items() for v in ('markup','text')],
  'lanes':['candidate','reference','negative','ASK'],'fresh_targets':28,
  'oracle':'independent_browser_oracle','profile':'class_initializer_v1','threshold':.5,
  'source_type':'new locally authored synthetic cohort, not external CVE or cross-site coverage',
  'training_requires':['verified_source_hash','candidate_reference_negative_ask_suite','fresh_replay','evidence_hash','abstract_graph','split_is_train'],
  'test_used_for_training':False,'calibration_used_for_training':False,'consumed_diagnostic_used_for_training':False}
