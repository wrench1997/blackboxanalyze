"""Executed caller/return contrasts with byte-exact upstream helper bodies.

The callers are teaching transformations, not original library behavior.
Only four already inspected, closed helper selections are executable here.
"""
from __future__ import annotations
import hashlib

import tree_sitter
from app.logic_region_projection import GRAMMAR
from app.dependency_complete_regions import project_dependency_regions, VOCAB
from app.pg476_semantic_contrasts import oracle, verify_outcomes, digest

SELECTORS = {
    'set-value': dict(role='boolean', declarations=['isValidKey']),
    'mixin-deep': dict(role='boolean', declarations=['isValidKey']),
    'deep-extend': dict(role='value', declarations=['safeGetProperty']),
    'dot-prop': dict(role='array', declarations=['disallowedKeys', 'isValidPath']),
}
MUTATIONS = ('argument_binding', 'return_consumer', 'effect_binding')
STYLES = ('accepted', 'rejected')


def extract_helper(source, selector):
    raw = source.encode()
    tree = tree_sitter.Parser(GRAMMAR).parse(raw)
    if tree.root_node.has_error:
        raise ValueError('donor parse error')
    selected = []
    for wanted in selector['declarations']:
        matches = []
        for node in tree.root_node.named_children:
            if node.type=='function_declaration':
                name = node.child_by_field_name('name')
                if name and raw[name.start_byte:name.end_byte].decode()==wanted:
                    matches.append(node)
            elif node.type in ('lexical_declaration', 'variable_declaration'):
                for child in node.named_children:
                    name = child.child_by_field_name('name')
                    if name and raw[name.start_byte:name.end_byte].decode()==wanted:
                        if len(node.named_children)!=1:
                            raise ValueError('helper declaration has unrelated bindings')
                        matches.append(node)
        if len(matches)!=1:
            raise ValueError('ambiguous/missing inspected helper '+wanted)
        node = matches[0]
        selected.append(dict(name=wanted, start_byte=node.start_byte, end_byte=node.end_byte,
                             source=raw[node.start_byte:node.end_byte].decode()))
    return selected


def program(helper, role, style, mutation, changed):
    if role not in ('boolean','value','array') or style not in STYLES or mutation not in MUTATIONS:
        raise ValueError('closed helper transformation')
    arg = 'other' if changed and mutation=='argument_binding' else 'key'
    effect = 'other' if changed and mutation=='effect_binding' else 'key'
    setup = ''
    if role=='boolean':
        expression = f'isValidKey({arg})'
    elif role=='value':
        # Never materialize prototype writes. A local dictionary supplies only
        # finite test values to the unchanged upstream property-reader helper.
        setup = 'const holder = Object.create(null); holder[key] = value; holder[other] = value;'
        expression = f'safeGetProperty(holder, {arg}) === value'
    else:
        expression = f'isValidPath([{arg}])'
    if style=='rejected':
        expression = f'!({expression})'
    expected = style=='accepted'
    if changed and mutation=='return_consumer':
        expected = not expected
    body = (f'function region(dst, key, other, value) {{\n{setup}\n'
            f'const decision = {expression};\n'
            f'if (decision === {str(expected).lower()}) {{ dst[{effect}] = value; }}\n}}')
    return '\n'.join(row['source'] for row in helper)+'\n'+body


def encode(source):
    regions, info = project_dependency_regions(source)
    region = next(r for r in regions if r.scope=='region')
    value = region.model_view()
    if info['parser_diagnostics'] or not info['candidate_identity_unchanged'] or set(value)!={'token_ids','features'}:
        raise ValueError('model/source boundary failed')
    if any(t in {VOCAB['PAD'],VOCAB['MASK']} or not 0<t<len(VOCAB) for t in value['token_ids']):
        raise ValueError('unknown or synthetic input token')
    if VOCAB['CALLEE'] not in value['token_ids']:
        raise ValueError('upstream helper was not projected')
    return {'views': {'complete': value}}


def build_curriculum(packages, root):
    pairs, exclusions, donors = [], [], []
    for name, selector in SELECTORS.items():
        package = packages[name]
        selected = None
        for item in package['files']:
            if item['role']!='fixed':
                continue
            raw = (root/item['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=item['sha256']:
                raise ValueError('upstream source bytes changed')
            try:
                helper = extract_helper(raw.decode(), selector)
            except ValueError as exc:
                if 'missing inspected helper' not in str(exc):
                    raise
                continue
            if selected is not None:
                raise ValueError('multiple matching donor files')
            selected = dict(package=name, source_path=item['path'], source_sha256=item['sha256'],
                            helper=helper, role=selector['role'])
        if selected is None:
            raise ValueError('missing inspected donor '+name)
        donors.append(selected)
        forbidden = ['__proto__'] if selector['role']=='value' else ['__proto__','constructor','prototype']
        for style in STYLES:
            for mutation in MUTATIONS:
                sources = {r: program(selected['helper'],selected['role'],style,mutation,r=='unsafe') for r in ('safe','unsafe')}
                views = {r: encode(s) for r,s in sources.items()}
                a,b = [views[r]['views']['complete'] for r in ('safe','unsafe')]
                if len(a['token_ids'])!=len(b['token_ids']) or a['features']!=b['features']:
                    exclusions.append(dict(package=name,style=style,mutation=mutation,reason='shape_mismatch'))
                    continue
                if a==b:
                    raise ValueError('opposite-behavior candidate input collision')
                record = dict(package=name,donor_sha256=digest(selected),style=style,mutation=mutation,
                              sources=sources,views=views,forbidden_names=forbidden)
                record['pair_id'] = digest(record)
                pairs.append(record)
    requests = [(r,role,key) for r in pairs for key in r['forbidden_names'] for role in ('safe','unsafe')]
    outputs = []
    for start in range(0,len(requests),32):
        outputs.extend(oracle([dict(source=r['sources'][role],forbidden=key) for r,role,key in requests[start:start+32]]))
    for (row,role,key),result in zip(requests,outputs):
        row.setdefault('oracle',{}).setdefault(key,{})[role] = result
    contexts = {}
    for row in pairs:
        for values in row['oracle'].values():
            verify_outcomes(values['safe'],values['unsafe'])
            if not all(v['fresh_context_per_case'] and v['real_prototype_mutations']==0 for v in values.values()):
                raise ValueError('finite execution isolation failed')
        for role,label in (('safe',0),('unsafe',1)):
            contexts.setdefault(digest(row['views'][role]),set()).add(label)
        row['evidence_sha256'] = digest(row['oracle'])
    if any(len(labels)>1 for labels in contexts.values()) or not pairs:
        raise ValueError('identical context target conflict or empty curriculum')
    return dict(local_only=True,pairs=pairs,donors=donors,exclusions=exclusions,derived_pairs=len(pairs),
                donor_family_count=len(donors),distinct_helper_bodies=len({digest([h['source'] for h in d['helper']]) for d in donors}),
                unique_context_count=len(contexts),finite_domain_cases=sum(v['case_count'] for v in outputs),
                opposite_context_label_conflicts=0,new_independent_source_groups=0,
                scope='byte-exact upstream helper bodies in derived callers, not full-library execution or safety',
                model_input_fields=['token_ids','features'])


def select_train(curriculum, train_names, excluded_views):
    chosen = {}
    for row in curriculum['pairs']:
        if row['package'] not in train_names:
            continue
        key = digest([row['views']['unsafe'],row['views']['safe']])
        if key not in chosen:
            chosen[key] = dict(row,donor_packages=[row['package']])
        elif row['package'] not in chosen[key]['donor_packages']:
            chosen[key]['donor_packages'].append(row['package'])
    rows = list(chosen.values())
    if not rows:
        raise ValueError('empty train-donor curriculum')
    for row in rows:
        if set(row['donor_packages'])-set(train_names):
            raise ValueError('excluded donor used')
        if any(digest(row['views'][r]) in excluded_views for r in ('safe','unsafe')):
            raise ValueError('curriculum context overlaps excluded evaluation input')
    return rows
