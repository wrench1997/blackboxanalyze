"""Fresh, split-frozen scope/alias cohort; labels remain evaluator-side.
No current six v3 accuracy canaries are training data here.
"""
import hashlib

GROUPS={
 'private_closure_v4':('train',"""(function(){
const form=document.getElementById('probe');
function writer(value){document.getElementById('result').innerHTML=value;}
form.addEventListener('submit',function(event){event.preventDefault();__ACTION__});
})();"""),
 'private_alias_v4':('train',"""(function(){
const form=document.querySelector('#probe');
function writer(value){document.querySelector('#result').innerHTML=value;}
const deliver=writer;
form.addEventListener('submit',function(event){event.preventDefault();__ACTION__});
})();"""),
 'private_factory_v4':('test',"""function configure(form){
function writer(value){document.getElementById('result').innerHTML=value;}
function receive(event){event.preventDefault();__ACTION__}
form.addEventListener('submit',receive);
}
configure(document.getElementById('probe'));"""),
 'dynamic_selection_v4':('diagnostic',"""const form=document.getElementById('probe');
const output=document.getElementById('result');
const choices={markup:function(value){output.innerHTML=value;}};
form.addEventListener('submit',function(event){event.preventDefault();
const value=form.elements.namedItem('value').value;
const selected=choices[document.body.dataset.choice];
if(typeof selected==='function'){selected(value);}else{output.textContent=value;}});""")
}


def case_source(ref):
 if not isinstance(ref,str) or ref.count(':')!=1:raise ValueError('unknown_entry_case')
 group,variant=ref.split(':')
 if group not in GROUPS:raise ValueError('unknown_entry_case')
 source=GROUPS[group][1]
 if group=='dynamic_selection_v4':
  if variant!='unknown_entry':raise ValueError('unknown_entry_case')
  return source
 if variant not in ('called_markup','called_text','uncalled_markup'):raise ValueError('unknown_entry_case')
 read="form.elements.namedItem('value').value"
 call='deliver' if group=='private_alias_v4' else 'writer'
 action=call+'('+read+');' if variant!='uncalled_markup' else "document.getElementById('result').textContent="+read+';'
 source=source.replace('__ACTION__',action)
 return source if variant!='called_text' else source.replace('.innerHTML=', '.textContent=')


def protocol():
 cases=[]
 for group,(split,_) in GROUPS.items():
  variants=('unknown_entry',) if split=='diagnostic' else ('called_markup','called_text','uncalled_markup')
  for variant in variants:
   ref=group+':'+variant
   cases.append({'case_ref':ref,'split':split,'group':group,
       'source_sha256':hashlib.sha256(case_source(ref).encode()).hexdigest(),
       'expected_bounded_probe':'positive' if variant=='called_markup' else 'negative',
       'training_admission':'pending_evidence' if split=='train' else 'forbidden'})
 return {'schema':'bba-entry-source-cohort-v1','cases':cases,'threshold':.5,
   'replays_per_case':2,'holdout_forward_before_training':False,
   'source_type':'locally authored synthetic, not external CVE or arbitrary sites',
   'unknown_entry_never_safe_training_gold':True,'model_promotion_allowed':False}
