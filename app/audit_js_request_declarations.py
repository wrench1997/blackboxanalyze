"""Abstract syntactic fetch declarations, not runtime identity or permission."""
import hashlib
from urllib.parse import urlsplit
from .js_lexical_dependencies import LexicalIndex,key
from .logic_region_projection import field
from .pg331_web_tokenizer import SAFE_METHODS

def fetch_declarations(script):
    index=LexicalIndex(script);pending=[index.tree.root_node];rows=[]
    def literal(node):
        if node is None or node.type!='string':return None
        raw=index.text(node)
        if len(raw)<2 or raw[0] not in "\"'" or raw[-1]!=raw[0] or '\\' in raw:return None
        return raw[1:-1]
    while pending:
        node=pending.pop();pending.extend(reversed(node.named_children))
        if node.type!='call_expression':continue
        callee=field(node,'function')
        if callee is None or callee.type!='identifier' or index.text(callee)!='fetch':continue
        arguments=field(node,'arguments');args=list(arguments.named_children) if arguments is not None else []
        method='UNKNOWN';state='unresolved_declaration';target='not_observed';path_sha256=None
        url=literal(args[0]) if args else None
        if url is not None:
            target='path_like' if url.startswith('/') and not url.startswith('//') else 'origin_like' if '://' in url else 'mixed'
            if target=='path_like':
                try:
                    parsed=urlsplit(url)
                    if (parsed.path.startswith('/') and not parsed.query and not parsed.fragment and
                            '..' not in parsed.path.split('/') and not parsed.username and not parsed.password):
                        path_sha256=hashlib.sha256(parsed.path.encode('utf-8')).hexdigest()
                except ValueError:
                    path_sha256=None
        shadowed=index.resolve(callee) is not None
        options=args[1] if len(args)==2 and args[1].type=='object' else None
        option_fields={};uncertain=False
        if options is not None:
            for member in options.named_children:
                if member.type!='pair':uncertain=True;continue
                name=field(member,'key')
                if name is None or name.type not in {'property_identifier','string'}:
                    uncertain=True;continue
                text=index.text(name) if name.type=='property_identifier' else literal(name)
                if text is None:uncertain=True;continue
                option_fields.setdefault(text,[]).append(field(member,'value'))
        if shadowed:state='shadowed_identifier_unknown'
        elif options is not None and not uncertain and len(option_fields.get('method',[]))==1:
            value=literal(option_fields['method'][0])
            if value in SAFE_METHODS-{'UNKNOWN'}:method=value;state='explicit_method_candidate'

        # Classify only literal, structurally bound request serialization.
        # Dynamic headers/bodies and duplicate fields stay not_observed.
        content_type_class='not_observed';body_encoding='not_observed'
        headers_values=option_fields.get('headers',[])
        if len(headers_values)==1 and headers_values[0] is not None and headers_values[0].type=='object':
            content_types=[];headers_uncertain=False
            for header in headers_values[0].named_children:
                if header.type!='pair':headers_uncertain=True;continue
                key_node=field(header,'key');value_node=field(header,'value')
                if key_node is None or key_node.type not in {'property_identifier','string'}:
                    headers_uncertain=True;continue
                key_text=index.text(key_node) if key_node.type=='property_identifier' else literal(key_node)
                if key_text is None:headers_uncertain=True;continue
                if key_text.casefold()=='content-type':content_types.append(literal(value_node))
            if not headers_uncertain and len(content_types)==1 and content_types[0] is not None:
                media_type=content_types[0].split(';',1)[0].strip().casefold()
                if media_type=='application/json':content_type_class='json'
        body_values=option_fields.get('body',[])
        if len(body_values)==1 and body_values[0] is not None and body_values[0].type=='call_expression':
            function=field(body_values[0],'function')
            if function is not None and function.type=='member_expression':
                receiver=field(function,'object');property_node=field(function,'property')
                arguments=field(body_values[0],'arguments')
                values=list(arguments.named_children) if arguments is not None else []
                if (receiver is not None and receiver.type=='identifier' and index.text(receiver)=='JSON' and
                        property_node is not None and property_node.type=='property_identifier' and
                        index.text(property_node)=='stringify' and len(values)==1 and
                        content_type_class=='json'):
                    body_encoding='json_utf8'
        rows.append(dict(index=len(rows),method=method,target_shape=target,path_sha256=path_sha256,declaration_state=state,
                         receiver_identity='not_proved',runtime_execution='not_observed',
                         content_type_class=content_type_class,body_encoding=body_encoding))
    methods={r['method'] for r in rows};targets={r['target_shape'] for r in rows}
    paths={r['path_sha256'] for r in rows}
    return dict(fetch_count=len(rows),fetch_method=next(iter(methods)) if len(methods)==1 else 'UNKNOWN',
                fetch_target_shape=next(iter(targets)) if len(targets)==1 else 'not_observed',
                fetch_path_sha256=next(iter(paths)) if len(paths)==1 and None not in paths else None,
                fetch_declarations=rows,request_declaration_profile='source_fetch_syntax_v2',
                runtime_fetch_proved=False,model_send_permission=False)
