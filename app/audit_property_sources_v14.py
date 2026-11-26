"""Frozen evaluator-side source cohort; not model labels or live findings."""
import hashlib

GROUPS={
 'constructor_field_delegate_v16':('dom_get',"class Channel{constructor(port){this.current=port;}exchange(port){this.current=port;}pull(){const retained=this.current;return retained.__MEMBER__;}}const channel=new Channel(selected);channel.exchange(selected);function extract(){return channel.pull();}", 'extract()'),
 'object_accessor_delegate_v16':('dom_get',"const frame={port:selected,get current(){const retained=this.port;return retained;}};function extract(){const channel=frame.current;return channel.__MEMBER__;}", 'extract()'),
 'post_json_store_v16':('http_post_json',"class Cell{constructor(port){this.record=port;}read(){const channel=this.record;return channel.__MEMBER__;}}const cell=new Cell(selected);function extract(){const result=cell.read();return result;}",'extract()'),
 'post_form_return_v16':('http_post_form',"function provider(port){const record={port:port};return function(){const retained=record.port;return retained.__MEMBER__;};}const transfer=provider(selected);function extract(){return transfer();}",'extract()'),
}
VARIANTS=('candidate','reference','repaired','hard_constant','hard_boolean','dormant')

def describe(ref):
    if not isinstance(ref,str) or ref.count(':')!=1:raise ValueError('unknown_property_holdout_case')
    group,variant=ref.split(':')
    if group not in GROUPS or variant not in VARIANTS:raise ValueError('unknown_property_holdout_case')
    return group,variant,GROUPS[group][0]

def case_source(ref):
    group,variant,transport=describe(ref);_,body,read=GROUPS[group]
    selected="({value:'bba-neutral'})" if variant=='hard_constant' else 'input'
    member='checked' if variant=='hard_boolean' else 'value'
    prefix="const form=document.querySelector('#probe');const output=document.querySelector('#result');const input=form.elements.namedItem('value');const selected="+selected+';'
    body=body.replace('__MEMBER__',member)
    if variant=='reference':body+='function relay(value){const stable=value;return stable;}';read='relay('+read+')'
    render='function render(data){output.innerHTML=data;}'
    if transport=='dom_get':action='render('+read+');'
    elif transport=='http_post_json':
        action="const value="+read+";fetch('/echo',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({value:value})}).then(function(reply){return reply.json();}).then(function(record){render(record.value);});"
    else:
        action="const fields=new URLSearchParams();fields.set('value',"+read+");fetch('/echo',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body:fields.toString()}).then(function(reply){return reply.json();}).then(function(record){render(record.value);});"
    if variant=='dormant':action=action.replace('render(', 'display(');render+='function display(data){output.textContent=data;}'
    source=prefix+body+render+'function receive(event){event.preventDefault();'+action+"}form.addEventListener('submit',receive);"
    return source.replace('.innerHTML=', '.textContent=') if variant=='repaired' else source

def manifest():
    return [dict(case_ref=group+':'+variant,source_group=group,role=variant,split='test',
                 intended_transport=GROUPS[group][0],source_sha256=hashlib.sha256(case_source(group+':'+variant).encode()).hexdigest(),
                 expected_bounded_effect='positive' if variant in {'candidate','reference'} else 'negative',
                 oracle_truth='not_evaluated',training_allowed=False)
            for group in GROUPS for variant in VARIANTS]
