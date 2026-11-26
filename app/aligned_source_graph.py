"""PG486 source-token/AST alignment with explicit local binding edges.

Selection remains the existing parser candidate selection. Nothing here
classifies a vulnerability; unresolved calls stay unresolved. Full selected
source pages and exact offsets remain outside the learned scorer.
"""
from bisect import bisect_left, bisect_right
import hashlib

from app.logic_region_projection import GRAMMAR, project_regions, field, FUNCTION_TYPES, pages
from app.js_lexical_dependencies import DependencyGraph, key, formals, walk_owned
from app.pretrained_source_evidence import source_regions, comment_ranges, code_excerpt

NODE_TYPES=tuple(dict.fromkeys(GRAMMAR.node_kind_for_id(i) for i in range(GRAMMAR.node_kind_count)))
NODE_IDS={name:i for i,name in enumerate(NODE_TYPES)}
RELATIONS=('AST_CHILD','AST_PARENT','LEXICAL_USE','LEXICAL_DECL','ACTUAL_FORMAL','FORMAL_ACTUAL',
           'CALLEE_CALL','CALL_CALLEE','RETURN_CALL','CALL_RETURN','CFG','DFG',
           'CONTROL_TRUE','CONTROL_FALSE','CONTROL_OTHER')
RELATION_IDS={name:i for i,name in enumerate(RELATIONS)}
BINDING_RELATIONS=set(range(2,len(RELATIONS)))


def mapped_excerpt(raw,start,end,comments):
    chunks=[]; origins=[]; cursor=start
    for left,right in comments:
        if right<=start or left>=end: continue
        if not start<=left<right<=end: raise ValueError('partial comment span')
        chunks.extend((raw[cursor:left],b' ')); origins.extend(range(cursor,left)); origins.append(left)
        cursor=right
    chunks.append(raw[cursor:end]); origins.extend(range(cursor,end))
    text=b''.join(chunks).decode('utf8')
    if text!=code_excerpt(raw,start,end,comments)[0]: raise ValueError('source mapping changed retained code')
    if len(origins)!=len(text.encode()): raise ValueError('source byte map length')
    return text,origins


def token_byte_ranges(tokenizer,text):
    ids=tokenizer.encode(text,add_special_tokens=False,truncation=False)
    if not ids or tokenizer.unk_token_id in ids: raise ValueError('empty/OOV source tokens')
    encoded=[]; starts=[]; ends=[]; cursor=0
    for token in tokenizer.convert_ids_to_tokens(ids):
        raw=bytes(tokenizer.byte_decoder[char] for char in token)
        if not raw: raise ValueError('empty BPE token')
        starts.append(cursor); cursor+=len(raw); ends.append(cursor); encoded.append(raw)
    if b''.join(encoded)!=text.encode('utf8'): raise ValueError('BPE byte offsets do not reconstruct source')
    return ids,starts,ends


def project_aligned_region(source,tokenizer,*,candidate_id=None,scope=None,max_nodes=4096,max_tokens=16384):
    base,_=project_regions(source)
    matches=[r for r in base if (candidate_id is None or r.region_id==candidate_id) and (scope is None or r.scope==scope)]
    if len(matches)!=1: raise ValueError('candidate selection must identify exactly one region')
    candidate=matches[0]; dependency=DependencyGraph(source)
    selected=next(r for r in source_regions(source) if r['region_id']==candidate.region_id)
    raw=source.encode('utf8'); comments=comment_ranges(dependency.lexical.tree)
    own_owners={dependency.owners[i] for i in candidate.own_node_ids}
    fragments=[]; all_tokens=[]; mappings=[]
    for fragment in selected['fragments']:
        start,end=fragment['start_byte'],fragment['end_byte']
        text,origins=mapped_excerpt(raw,start,end,comments)
        ids,starts,ends=token_byte_ranges(tokenizer,text)
        fragments.append(dict(start_byte=start,end_byte=end,token_start=len(all_tokens),token_count=len(ids),
                              own=fragment['own'],source_slice_sha256=hashlib.sha256(raw[start:end]).hexdigest(),
                              retained_code_sha256=hashlib.sha256(text.encode()).hexdigest(),token_ids=ids))
        mappings.append((origins,starts,ends)); all_tokens.extend(ids)
    if len(all_tokens)>max_tokens: raise ValueError('explicit aligned source token capacity; no truncation')
    ast_nodes=[]; stack=[dependency.lexical.tree.root_node]
    while stack:
        node=stack.pop()
        if node.type in ('comment','hash_bang_line'): continue
        if node.start_byte<node.end_byte and any(f['start_byte']<=node.start_byte and node.end_byte<=f['end_byte'] for f in fragments):
            ast_nodes.append(node)
        stack.extend(reversed(node.children))
    if not ast_nodes or len(ast_nodes)>max_nodes: raise ValueError('explicit aligned AST node capacity; no truncation')
    by_key={key(n):i for i,n in enumerate(ast_nodes)}
    if len(by_key)!=len(ast_nodes): raise ValueError('ambiguous AST node identity')
    annotations=[]; node_ranges=[]; types=[]; own=[]; positions=[]
    for node in ast_nodes:
        index=next(i for i,f in enumerate(fragments) if f['start_byte']<=node.start_byte and node.end_byte<=f['end_byte'])
        f=fragments[index]; origins,starts,ends=mappings[index]
        left=bisect_left(origins,node.start_byte); right=bisect_left(origins,node.end_byte)
        a=bisect_right(ends,left); b=bisect_left(starts,right)
        if not 0<=a<b<=len(starts): raise ValueError('AST node has no source-token alignment')
        types.append(NODE_IDS[node.type]); node_ranges.append([f['token_start']+a,f['token_start']+b])
        owner_node=node
        while owner_node is not None and key(owner_node) not in dependency.lexical.node_scope:
            owner_node=owner_node.parent
        own.append(float(dependency.owner(owner_node) in own_owners)); positions.append(f['token_start']+a)
        annotations.append(dict(start_byte=node.start_byte,end_byte=node.end_byte,type=node.type,
                                source_slice_sha256=hashlib.sha256(raw[node.start_byte:node.end_byte]).hexdigest()))
    edges=set()
    def edge(a,b,kind,slot=-1):
        left,right=by_key.get(key(a)),by_key.get(key(b))
        if left is not None and right is not None and left!=right:
            edges.add((left,right,RELATION_IDS[kind],slot))
    for node in ast_nodes:
        for slot,child in enumerate(node.children):
            edge(node,child,'AST_CHILD',slot); edge(child,node,'AST_PARENT',slot)
        binding=dependency.lexical.resolve(node)
        if binding is not None:
            for declaration in binding.declarations:
                edge(declaration,node,'LEXICAL_USE'); edge(node,declaration,'LEXICAL_DECL')
        if node.type!='call_expression': continue
        target=dependency.lexical.function_value(field(node,'function'))
        if target not in dependency.lexical.functions: continue
        function=dependency.lexical.functions[target]
        edge(function,node,'CALLEE_CALL'); edge(node,function,'CALL_CALLEE')
        arguments=field(node,'arguments')
        for slot,(actual,formal) in enumerate(zip(arguments.named_children if arguments else (),formals(function))):
            # Crucially starts at the actual expression, not the whole caller
            # statement. A key/other swap changes the binding graph endpoint.
            edge(actual,formal,'ACTUAL_FORMAL',slot); edge(formal,actual,'FORMAL_ACTUAL',slot)
        body=field(function,'body')
        for returned in walk_owned(body):
            if returned.type=='return_statement':
                result=next(iter(returned.named_children),None)
                edge(result,node,'RETURN_CALL'); edge(node,result,'CALL_RETURN')
        if function.type=='arrow_function' and body is not None and body.type!='statement_block':
            edge(body,node,'RETURN_CALL'); edge(node,body,'CALL_RETURN')
    for a,b,kind,slot in dependency.relations:
        if kind in ('CFG','DFG'):
            edge(dependency.nodes[a].ast_node,dependency.nodes[b].ast_node,kind,slot)
    for node in dependency.nodes.values():
        for guard,branch in node.control_dependencies:
            if guard in dependency.nodes:
                kind='CONTROL_'+(branch.upper() if branch in ('true','false') else 'OTHER')
                edge(dependency.nodes[guard].ast_node,node.ast_node,kind)
    if not any(own): raise ValueError('candidate ownership not visible')
    return dict(region_id=candidate.region_id,source_sha256=hashlib.sha256(raw).hexdigest(),
                fragments=fragments,nodes=annotations,token_ids=all_tokens,
                view=dict(node_token_ranges=node_ranges,node_types=types,own_mask=own,positions=positions,edges=sorted(edges)),
                unknown_dependencies=selected['unknown_dependencies'],node_count=len(ast_nodes),token_count=len(all_tokens))


def shuffled_bindings(view,seed):
    """Evaluation stress only: corrupt binding endpoints, retain AST exactly."""
    import random
    result={k:v for k,v in view.items() if k!='edges'}; rng=random.Random(seed)
    permutation=list(range(len(view['node_types']))); rng.shuffle(permutation)
    result['edges']=[(permutation[a],permutation[b],kind,slot) if kind in BINDING_RELATIONS else (a,b,kind,slot)
                     for a,b,kind,slot in view['edges']]
    return result
