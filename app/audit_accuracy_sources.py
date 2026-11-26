"""Evaluator-only new implementation cohort; no truth labels enter model input.

Locally authored synthetic JavaScript, NOT external CVE coverage. All variants
are frozen before their first model evaluation. Threshold remains the prior .5.
"""
import hashlib

GROUPS = {
 'event_detail_v3': """const form=document.getElementById('probe');
const output=document.getElementById('result');
output.addEventListener('deliver',function(event){output.innerHTML=event.detail;});
form.addEventListener('submit',function(event){event.preventDefault();
output.dispatchEvent(new CustomEvent('deliver',{detail:form.elements.namedItem('value').value}));});""",
 'array_pipeline_v3': """const form=document.getElementById('probe');
function read(){return form.elements.namedItem('value').value;}
const stages=[function(value){document.getElementById('result').innerHTML=value;}];
form.addEventListener('submit',function(event){event.preventDefault();
const value=read();stages.forEach(function(stage){stage(value);});});"""
}


def case_source(ref):
    if not isinstance(ref, str) or ref.count(':') != 1:
        raise ValueError('unknown_accuracy_case')
    group, variant = ref.split(':')
    if group not in GROUPS or variant not in ('vulnerable','fixed','dead_sink'):
        raise ValueError('unknown_accuracy_case')
    source = GROUPS[group]
    if variant != 'vulnerable':
        source = source.replace('.innerHTML=', '.textContent=')
    if variant == 'dead_sink':
        source += "\nfunction unusedWriter(value){document.getElementById('result').innerHTML=value;}"
    return source


def protocol():
    return {'schema':'bba-new-implementation-accuracy-cohort-v1',
        'source_type':'locally authored synthetic; not external CVE or arbitrary sites',
        'model_profile':'axis_uncertainty_pilot_v1','threshold':.5,
        'threshold_frozen_before_forward':True,'model_training_steps':0,
        'replays_per_case':2,'independent_truth':'fresh evaluator browser canary',
        'unit':'unique source case; duplicate fresh replays are NOT independent samples',
        'cases':[{'case_ref':group+':'+variant,'implementation_group':group,
             'source_sha256':hashlib.sha256(case_source(group+':'+variant).encode()).hexdigest(),
             'expected_truth':'positive' if variant=='vulnerable' else 'negative'}
            for group in GROUPS for variant in ('vulnerable','fixed','dead_sink')],
        'model_prediction_scope':'B structural score >= .5; A is action policy, not vulnerability classifier',
        'task_finding_accuracy':'not_evaluated_in_this_raw_model_benchmark',
        'training_allowed':False,'promotion_allowed':False}
