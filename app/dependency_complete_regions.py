"""Versioned dependency-visible function inputs for PG-478.

Candidate identities remain PG-474 identities. This changes evidence, not
candidate selection, model heads, or evaluator labels. Unknown dependencies
remain explicit; no graph projection asserts a vulnerability or full safety.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math

from app.logic_region_projection import (
    TOKENS as BASE_TOKENS, INTRINSICS, FUNCTION_TYPES, FEATURE_NAMES,
    RegionTokenizer, project_regions, pages, effect_node,
)
from app.cpg_engine.ast_dataflow import NodeType
from app.js_lexical_dependencies import DependencyGraph, syntax_root, key

RELATIONS=('CFG','DFG','CALL','PARAM_IN','RETURN','FUNCTION_REF','LEXICAL_DEF',
           'CALLBACK_CALL','CALLBACK_PARAM','CALLBACK_RETURN')
TOKENS=tuple(dict.fromkeys((*BASE_TOKENS,'SCOPE_REF','NODE_REF','ARG_SLOT','UNRESOLVED_DEPENDENCY',
                           *('REL_'+name for name in RELATIONS))))
VOCAB={value:i for i,value in enumerate(TOKENS)}
VOCAB_SHA256=hashlib.sha256(json.dumps(TOKENS).encode()).hexdigest()


class ScopedTokenizer(RegionTokenizer):
    def __init__(self,dependency):
        super().__init__(dependency.lexical.raw)
        self.lexical=dependency.lexical

    def identifier(self,node,prop=False):
        value=self.text(node)
        binding=None if prop else self.lexical.resolve(node)
        if value in INTRINSICS and (prop or binding is None):
            return ['BUILTIN:'+value]
        identity=('property',value) if prop else binding.identity if binding is not None else ('external',value)
        table=self.properties if prop else self.variables
        if identity not in table:
            table[identity]=len(table)
        return ['PROP_REF' if prop else 'VAR_REF',
                *('ID_DIGIT:'+x for x in str(table[identity])),'ID_END']

    def expression(self,root):
        if root is None:
            return []
        result=[]; stack=[root]
        while stack:
            node=stack.pop(); kind=node.type
            if kind in {'comment','hash_bang_line'}:
                continue
            if kind in FUNCTION_TYPES:
                result.append('FUNCTION_VALUE'); continue
            if kind in {'identifier','shorthand_property_identifier_pattern','shorthand_property_identifier'}:
                result.extend(self.identifier(node)); continue
            if kind in {'property_identifier','private_property_identifier'}:
                result.extend(self.identifier(node,True)); continue
            if kind in {'string','template_string'}:
                literal=self.text(node).strip('"\'`')
                result.append('BUILTIN:'+literal if literal in INTRINSICS else 'STRING'); continue
            if kind=='number':
                result.append('NUMBER'); continue
            token='AST:'+kind
            if token not in VOCAB:
                raise ValueError('unknown grammar token '+kind)
            result.append(token)
            stack.extend(reversed(node.children))
        return result


def number_tokens(prefix,number):
    return [prefix,*('ID_DIGIT:'+x for x in str(number)),'ID_END']


def reference_tokens(source_position,target_position):
    """Lossless compact references; never clamp a distant node to +/-32."""
    delta=source_position-target_position
    if -32<=delta<=32:
        return ['DIST:'+str(delta)]
    return number_tokens('NODE_REF',source_position)


def decode_reference(tokens,target_position):
    if len(tokens)==1 and tokens[0].startswith('DIST:'):
        return target_position+int(tokens[0].split(':',1)[1])
    if tokens[0]!='NODE_REF' or tokens[-1]!='ID_END':
        raise ValueError('invalid reference encoding')
    return int(''.join(t.split(':',1)[1] for t in tokens[1:-1]))


def encode_evidence(dependency,node_ids,own_ids,max_pages=64):
    nodes=[dependency.nodes[i] for i in node_ids]
    positions={n.node_id:i for i,n in enumerate(nodes)}
    owners={}
    tokenizer=ScopedTokenizer(dependency)
    incoming=defaultdict(list)
    included_relations=[]
    for a,b,relation,slot in dependency.relations:
        if a in positions and b in positions:
            incoming[b].append((a,relation,slot)); included_relations.append((a,b,relation,slot))
    effects={n.node_id for n in nodes if effect_node(n) and n.node_type!=NodeType.FUNCTION_DEF}
    tokens=['BEGIN']
    last_owner=object()
    for node in nodes:
        owner=dependency.owners[node.node_id]
        if owner not in owners:
            owners[owner]=len(owners)
        tokens.extend(['NODE','CPG:'+node.node_type.value])
        if owner!=last_owner:
            tokens.extend(number_tokens('SCOPE_REF',owners[owner]))
            last_owner=owner
        tokens.append('EFFECT' if node.node_id in effects else 'CONDITION' if node.node_type==NodeType.GUARD_COND else 'OTHER')
        if node.node_id not in own_ids:
            tokens.append('CALLEE')
        if node.node_type==NodeType.FUNCTION_DEF:
            tokens.append('FUNCTION_VALUE')
        else:
            tokens.extend(tokenizer.expression(syntax_root(node)))
        for source,relation,slot in sorted(incoming[node.node_id],key=lambda r:(positions[r[0]],r[1],r[2])):
            tokens.append('REL_'+relation)
            tokens.extend(reference_tokens(positions[source],positions[node.node_id]))
            if slot>=0:
                tokens.extend(number_tokens('ARG_SLOT',slot))
        for guard,branch in node.control_dependencies:
            if guard in positions:
                tokens.append('REL_CONTROL_'+(branch.upper() if branch in {'true','false'} else 'OTHER'))
                tokens.extend(reference_tokens(positions[guard],positions[node.node_id]))
        if dependency.unknown.get(node.node_id):
            tokens.append('UNRESOLVED_DEPENDENCY')
    tokens.append('END')
    counts=[len(nodes),len(effects),sum(n.node_type==NodeType.PARAMETER for n in nodes),
            sum(n.node_type==NodeType.RETURN_VAL for n in nodes),sum(n.node_type==NodeType.GUARD_COND for n in nodes),
            sum(n.node_type==NodeType.LOOP_STMT for n in nodes),
            sum(r[2]=='DFG' for r in included_relations),sum(r[2]=='CFG' for r in included_relations),
            sum(g in positions for n in nodes for g,_ in n.control_dependencies),
            sum(n.node_type==NodeType.GUARD_COND and bool(n.semantic_fact.get('terminates')) for n in nodes),
            sum(r[2] in {'CALL','CALLBACK_CALL'} for r in included_relations),
            sum(len(dependency.unknown.get(n.node_id,())) for n in nodes),
            sum(len(n.semantic_fact.get('comparisons',())) for n in nodes if n.node_type==NodeType.GUARD_COND),
            len(included_relations)/max(1,len(nodes)),sum(n.node_id not in own_ids for n in nodes),
            sum(n.node_type==NodeType.TRY_CONTEXT for n in nodes)]
    ids=[VOCAB[t] for t in tokens]
    if len(pages(ids))>max_pages:
        raise ValueError(f'explicit token capacity exceeded: {len(ids)} tokens; no truncation')
    view=dict(token_ids=ids,features=[math.log1p(float(x))/8 for x in counts])
    info=dict(token_count=len(ids),node_count=len(nodes),page_count=len(pages(ids)),
              relation_counts={name:sum(r[2]==name for r in included_relations) for name in RELATIONS},
              unknown_dependency_count=sum(len(dependency.unknown.get(n.node_id,())) for n in nodes),
              included_scopes=sorted({n.scope_qualname for n in nodes}),scope_identity_count=len(owners))
    return view,info


@dataclass
class DependencyRegion:
    region_id: str
    scope: str
    start_line: int
    end_line: int
    evidence_node_ids: tuple
    evidence: dict
    view: dict

    def model_view(self):
        return dict(token_ids=list(self.view['token_ids']),features=list(self.view['features']))


def project_dependency_regions(source,*,file_path='',max_nodes=20000,max_pages=64):
    base,_=project_regions(source,file_path=file_path)
    dependency=DependencyGraph(source,file_path)
    regions=[]
    for region in base:
        # Never seed closure with old guessed callees. Only source-owned nodes
        # anchor candidate identity; all expansion is re-resolved lexically.
        own=set(region.own_node_ids)
        included=dependency.closure(own,max_nodes=max_nodes)
        owner=dependency.owners[next(iter(own))] if own else None
        # New arrow formals/implicit returns did not exist in the old node set.
        included.update(dependency.by_owner.get(owner,()))
        included=dependency.closure(included,max_nodes=max_nodes)
        order=sorted(included,key=lambda i:(i not in own,dependency.nodes[i].start_byte,
                                            dependency.nodes[i].end_byte,dependency.nodes[i].node_type.value,i))
        view,info=encode_evidence(dependency,order,own,max_pages)
        regions.append(DependencyRegion(region.region_id,region.scope,region.start_line,region.end_line,
                                        tuple(order),info,view))
    return regions,dict(region_count=len(regions),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         vocab_sha256=VOCAB_SHA256,parser_diagnostics=0,
                         max_tokens=max((r.evidence['token_count'] for r in regions),default=0),
                         unresolved_dependency_regions=sum(r.evidence['unknown_dependency_count']>0 for r in regions),
                         candidate_identity_unchanged=[r.region_id for r in regions]==[r.region_id for r in base])
