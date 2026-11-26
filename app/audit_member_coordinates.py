"""Source-AST spelling/operation coordinates, never runtime DOM/source proof.

Known public member names are representation axes, not vulnerability rules.
Private names and literal values stay anonymous. No alias/receiver is resolved.
"""
import tree_sitter
import tree_sitter_javascript

ONTOLOGY_VERSION = 'public_member_axes_v1'
# Declared independently of a training label, route, family or oracle. Preserve
# spelling distinctions inside each role; textContent is not equivalent to HTML.
INVENTORY = {
    'dom_lookup': ('getElementById','querySelector','querySelectorAll','getElementsByName','getElementsByTagName','getElementsByClassName','namedItem','item','closest','matches'),
    'dom_structure': ('elements','children','childNodes','parentNode','parentElement','ownerDocument','form','content','shadowRoot','dataset','attributes'),
    'dom_state': ('value','checked','selected','selectedIndex','disabled','name','type','id','files','defaultValue','defaultChecked'),
    'dom_content': ('innerHTML','outerHTML','textContent','innerText','nodeValue','insertAdjacentHTML','insertAdjacentText','appendChild','append','prepend','replaceChildren','createElement','createTextNode','setAttribute','getAttribute','removeAttribute'),
    'event_interface': ('addEventListener','removeEventListener','dispatchEvent','preventDefault','stopPropagation','target','currentTarget','submit','requestSubmit'),
    'url_interface': ('location','href','search','hash','origin','pathname','protocol','hostname','port','searchParams','get','getAll','set','has'),
    'network_interface': ('fetch','open','send','setRequestHeader','status','response','responseText','json','text','headers','body','method','redirect','ok'),
    'storage_interface': ('localStorage','sessionStorage','cookie','getItem','setItem','removeItem','clear','key'),
    'message_interface': ('postMessage','data','source','ports','onmessage'),
}
MEMBERS = {name:role for role,names in INVENTORY.items() for name in names}
assert sum(map(len,INVENTORY.values())) == len(MEMBERS), 'duplicate_member_axis'


def member_observations(source):
    raw=source.encode('utf-8')
    root=tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language())).parse(raw).root_node
    if root.has_error:raise ValueError('member_coordinate_parse_error')
    nodes=[];stack=[root]
    while stack:
        n=stack.pop();nodes.append(n);stack.extend(reversed(n.named_children))
    result=[]
    for n in nodes:
        if n.type not in ('member_expression','subscript_expression'):continue
        receiver=n.child_by_field_name('object');prop=n.child_by_field_name('property') if n.type=='member_expression' else n.child_by_field_name('index')
        spelling=raw[prop.start_byte:prop.end_byte] if prop is not None else b''
        style='dot' if n.type=='member_expression' else 'computed'
        if style=='computed' and prop is not None and prop.type=='string' and len(spelling)>1:
            spelling=spelling[1:-1];style='computed_literal'
        elif style=='computed':
            # x[key] is a variable expression, not the public member named key.
            spelling=b''
        try:name=spelling.decode('ascii')
        except UnicodeDecodeError:name=''
        public=name if name in MEMBERS else 'unknown'
        parent=n.parent;operation='read'
        if parent is not None:
            if parent.type=='call_expression' and parent.child_by_field_name('function')==n:operation='call'
            elif parent.type=='assignment_expression' and parent.child_by_field_name('left')==n:operation='write'
            elif parent.type=='augmented_assignment_expression' and parent.child_by_field_name('left')==n:operation='read_write'
            elif parent.type=='update_expression':operation='read_write'
            elif parent.type=='unary_expression' and raw[parent.start_byte:parent.end_byte].startswith(b'delete '):operation='delete'
        shape=receiver.type if receiver is not None else 'missing'
        if shape not in {'identifier','member_expression','subscript_expression','call_expression','this','super','new_expression','object','parenthesized_expression'}:shape='other'
        result.append({'span':(n.start_byte,n.end_byte),'public_member':public,
            'member_role':MEMBERS.get(public,'unknown'),'access_style':style,'operation':operation,
            'receiver_shape':shape,'receiver_identity':'not_proved','source_effect':'not_proved',
            'optional_access':'observed' if any(c.type=='optional_chain' for c in n.children) else 'not_observed'})
    return result
