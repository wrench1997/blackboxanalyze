"""Ordered grammar topology, no source text, identifiers, literals or answers."""
import re
from functools import lru_cache

MAX_NODES=1024
MAX_DEPTH=256

@lru_cache(maxsize=1)
def _installed_named_kinds():
    """Read the installed grammar's actual named-node vocabulary once."""
    import tree_sitter,tree_sitter_javascript
    language=tree_sitter.Language(tree_sitter_javascript.language())
    return frozenset(language.node_kind_for_id(i) for i in range(language.node_kind_count)
        if language.node_kind_is_named(i) and re.fullmatch('[a-z_]+',language.node_kind_for_id(i)))

def declared_topology_inventory():
    """Coordinates from installed grammar + bounds, never sampled programs."""
    import hashlib
    import importlib.metadata
    from pathlib import Path
    import tree_sitter,tree_sitter_javascript
    import tree_sitter_javascript._binding as binding
    language=tree_sitter.Language(tree_sitter_javascript.language())
    kinds=sorted(_installed_named_kinds())
    tokens=['ast_topology_schema=ordered_named_v1','ast_node=begin','ast_topology=end']
    tokens += ['ast_kind='+kind for kind in kinds]
    tokens += [f'ast_parent={n}' for n in range(-1,MAX_NODES-1)]
    tokens += [f'ast_depth={n}' for n in range(MAX_DEPTH+1)]
    tokens += [f'ast_children={n}' for n in range(MAX_NODES)]
    return tokens,{'schema':'bba-declared-AST-coordinate-inventory-v1','fit_source':'grammar_and_declared_bounds_only',
        'sample_programs_used':0,'heldout_rows_used':0,'max_nodes':MAX_NODES,'max_depth':MAX_DEPTH,
        'named_kinds':kinds,'abi_version':language.abi_version,
        'tree_sitter_version':importlib.metadata.version('tree-sitter'),
        'grammar_version':importlib.metadata.version('tree-sitter-javascript'),
        'grammar_binary_sha256':hashlib.sha256(Path(binding.__file__).read_bytes()).hexdigest()}

def project_topology(script):
    import tree_sitter,tree_sitter_javascript
    tree=tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language())).parse(script.encode())
    if tree.root_node.has_error:raise ValueError('javascript_parse_error')
    stack=[(tree.root_node,-1,0)];rows=[]
    while stack:
        node,parent,depth=stack.pop()
        if len(rows)>=MAX_NODES:raise ValueError('ast_capacity_exceeded_no_truncation')
        kind=node.type
        if kind not in _installed_named_kinds() or depth>MAX_DEPTH:raise ValueError('unsupported_ast_category')
        index=len(rows);children=node.named_children
        rows.append({'kind':kind,'parent':parent,'depth':depth,'children':len(children)})
        stack.extend((child,index,depth+1) for child in reversed(children))
    return rows

def topology_tokens(rows):
    if not isinstance(rows,list) or not rows or len(rows)>MAX_NODES:raise ValueError('invalid_ast_topology')
    tokens=['ast_topology_schema=ordered_named_v1']
    children=[0]*len(rows)
    ancestors=[]
    for i,row in enumerate(rows):
        if (not isinstance(row,dict) or set(row)!={'kind','parent','depth','children'} or
            not isinstance(row['kind'],str) or row['kind'] not in _installed_named_kinds() or
            any(type(row[k]) is not int for k in ('parent','depth','children'))):
            raise ValueError('invalid_ast_topology')
        parent=row['parent']
        if i==0:
            if parent!=-1 or row['depth']!=0:raise ValueError('invalid_ast_root')
        elif (not 0<=parent<i or row['depth']!=rows[parent]['depth']+1 or
              row['depth'] > len(ancestors) or ancestors[row['depth']-1] != parent):
            raise ValueError('invalid_ast_parent')
        if row['depth']>MAX_DEPTH or not 0<=row['children']<MAX_NODES:raise ValueError('invalid_ast_capacity')
        if i:children[parent]+=1
        ancestors=ancestors[:row['depth']]+[i]
        tokens.extend(['ast_node=begin','ast_kind='+row['kind'],f'ast_parent={parent}',
            f'ast_depth={row["depth"]}',f'ast_children={row["children"]}'])
    if children!=[r['children'] for r in rows]:raise ValueError('invalid_ast_child_count')
    return tokens+['ast_topology=end']
