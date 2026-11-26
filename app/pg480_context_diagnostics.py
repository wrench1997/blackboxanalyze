"""Closed, valid-source length/call-depth controls, never real package execution.

Labels and intervention metadata are evaluator-only. The frozen model receives
only the unchanged dependency projector's token_ids and structural features.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

from app.dependency_complete_regions import project_dependency_regions, VOCAB
from app.cpg_engine.ast_dataflow import NodeType
from app.js_lexical_dependencies import DependencyGraph
from app.logic_region_projection import pages

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'experiments/pg480_bounded_oracle.js'
MECHANISMS = ('direct_guard', 'filter_callback')
DEPTHS = (1, 3)
LENGTHS = (512, 1536, 8192)
PLACEMENT_LENGTH = 4096
LENGTH_TOLERANCE = .02
MAX_FILLER = 1024


def source_program(mechanism, depth, filler_count, placement, safe):
    if mechanism not in MECHANISMS or depth not in DEPTHS:
        raise ValueError('closed mechanism/depth contract')
    if type(filler_count) is not int or not 0 <= filler_count <= MAX_FILLER:
        raise ValueError('bounded literal declaration count')
    if placement not in ('near', 'far') or type(safe) is not bool:
        raise ValueError('closed placement/polarity contract')
    comparator = '!==' if safe else '==='
    helpers = [f"function check0(k) {{ return k {comparator} '__proto__'; }}"]
    helpers.extend(f'function check{i}(k) {{ return check{i-1}(k); }}' for i in range(1, depth))
    expression = f'check{depth-1}(key)' if mechanism == 'direct_guard' else f'[key].filter(check{depth-1})'
    producer = f'const decision = {expression};'
    # Executable but effect-free statements: not PAD/MASK tokens or comments.
    filler = '\n'.join(f'const inert{i} = 0;' for i in range(filler_count))
    prefix = [filler, producer] if placement == 'near' else [producer, filler]
    consumer = ('if (!decision) { return; }\ndst[key] = value;' if mechanism == 'direct_guard'
                else 'for (const part of decision) { dst[part] = value; }')
    return '\n'.join(helpers + ['function region(dst, key, other, value) {', *prefix, consumer, '}'])


def project(source):
    regions, info = project_dependency_regions(source)
    region = next(r for r in regions if r.scope == 'region')
    if not info['candidate_identity_unchanged'] or info['parser_diagnostics']:
        raise ValueError('source projection contract failed')
    value = region.model_view()
    if any(t in {VOCAB['PAD'], VOCAB['MASK']} for t in value['token_ids']):
        raise ValueError('synthetic padding or masking is not source length')
    return region, value


def placement_evidence(source, region):
    graph = DependencyGraph(source)
    ids = region.view['token_ids']
    starts = [i for i, token in enumerate(ids) if token == VOCAB['NODE']]
    if len(starts) != len(region.evidence_node_ids):
        raise ValueError('serialized node boundary mismatch')
    boundaries = {node: (a, b) for node, a, b in zip(region.evidence_node_ids, starts, starts[1:] + [len(ids)-1])}
    producers, consumers = [], []
    for node_id in region.evidence_node_ids:
        node = graph.nodes[node_id]
        syntax = node.ast_node
        if node.scope_qualname != 'region' or syntax is None:
            continue
        if syntax.type == 'variable_declarator':
            name = syntax.child_by_field_name('name')
            if name is not None and source.encode()[name.start_byte:name.end_byte] == b'decision':
                producers.append(node_id)
        if node.node_type in (NodeType.GUARD_COND, NodeType.LOOP_STMT) and 'decision' in node.raw_code:
            consumers.append(node_id)
    if len(producers) != 1 or len(consumers) != 1:
        raise ValueError(f'ambiguous def/use anchors: {producers}, {consumers}')
    a, b = boundaries[producers[0]], boundaries[consumers[0]]
    intervals = [(i*1920, i*1920+len(part)) for i, part in enumerate(pages(ids))]
    common = [i for i, (lo, hi) in enumerate(intervals) if lo <= min(a[0], b[0]) and hi >= max(a[1], b[1])]
    return dict(producer_token_span=list(a), consumer_token_span=list(b), common_full_pages=common,
                token_start_distance=abs(b[0]-a[0]), page_count=len(intervals))


def choose_filler(mechanism, depth, target, placement='near'):
    """Source-only bounded search; no model score or oracle label is consulted."""
    cache = {}
    def size(n):
        if n not in cache:
            cache[n] = len(project(source_program(mechanism, depth, n, placement, True))[1]['token_ids'])
        return cache[n]
    lo, hi = 0, 8
    while size(hi) < target and hi < MAX_FILLER:
        lo, hi = hi, min(MAX_FILLER, hi*2)
    while hi-lo > 1:
        mid = (lo+hi)//2
        if size(mid) < target:
            lo = mid
        else:
            hi = mid
    chosen = min((lo, hi), key=lambda n: (abs(size(n)-target), n))
    if abs(size(chosen)-target)/target > LENGTH_TOLERANCE:
        raise ValueError(f'length match failed: {mechanism}/{depth}/{target}: {size(chosen)}')
    return chosen


def oracle(programs):
    if not 1 <= len(programs) <= 16:
        raise ValueError('bounded batch exceeded')
    env = dict(os.environ, NODE_OPTIONS='', NODE_PATH='')
    result = subprocess.run(['node', '--max-old-space-size=128', str(ORACLE)],
                            input=json.dumps(programs), text=True, capture_output=True,
                            timeout=30, check=False, cwd=ROOT, env=env)
    if result.returncode:
        raise ValueError('finite source execution failed: '+result.stderr[:400])
    values = json.loads(result.stdout)
    if len(values) != len(programs):
        raise ValueError('finite execution count mismatch')
    return values


def pair_record(mechanism, depth, count, placement, group, target):
    sources = {role: source_program(mechanism, depth, count, placement, role == 'safe') for role in ('safe', 'unsafe')}
    regions, views = {}, {}
    for role, source in sources.items():
        regions[role], views[role] = project(source)
    a, b = views['safe'], views['unsafe']
    if len(a['token_ids']) != len(b['token_ids']) or a['features'] != b['features']:
        raise ValueError('polarity pairs must be equal length and equal structural features')
    differences = [i for i, (x, y) in enumerate(zip(a['token_ids'], b['token_ids'])) if x != y]
    if len(differences) != 1 or {a['token_ids'][differences[0]], b['token_ids'][differences[0]]} != {VOCAB['AST:!=='], VOCAB['AST:===']}:
        raise ValueError('only one predicate operator may differ')
    evidence = placement_evidence(sources['safe'], regions['safe'])
    if group == 'placement' and bool(evidence['common_full_pages']) != (placement == 'near'):
        raise ValueError('requested near/far dependency not realized in model input')
    if target and abs(len(a['token_ids'])-target)/target > LENGTH_TOLERANCE:
        raise ValueError('encoded target bucket overflow')
    return dict(pair_id=f'{group}:{mechanism}:d{depth}:n{count}:{placement}', group=group,
                mechanism=mechanism, call_depth=depth, filler_count=count, placement=placement,
                target_tokens=target, token_count=len(a['token_ids']), sources=sources, views=views,
                source_sha256={r: hashlib.sha256(s.encode()).hexdigest() for r, s in sources.items()},
                predicate_operator_token=differences[0], placement_evidence=evidence,
                unknown_dependency_count=regions['safe'].evidence['unknown_dependency_count'])


def prepare():
    rows = []
    for mechanism in MECHANISMS:
        for depth in DEPTHS:
            rows.append(pair_record(mechanism, depth, 0, 'near', 'baseline', 0))
            for target in LENGTHS:
                count = choose_filler(mechanism, depth, target)
                rows.append(pair_record(mechanism, depth, count, 'near', 'factorial', target))
            count = choose_filler(mechanism, depth, PLACEMENT_LENGTH)
            for placement in ('near', 'far'):
                rows.append(pair_record(mechanism, depth, count, placement, 'placement', PLACEMENT_LENGTH))
            print(f'[PG-480] prepared {mechanism} depth={depth}', flush=True)
    for start in range(0, len(rows), 8):
        chunk = rows[start:start+8]
        programs = [dict(source=row['sources'][r], forbidden='__proto__') for row in chunk for r in ('safe', 'unsafe')]
        outcomes = oracle(programs)
        for index, row in enumerate(chunk):
            row['oracle'] = dict(zip(('safe', 'unsafe'), outcomes[index*2:index*2+2]))
    reference = rows[0]['oracle']
    if reference['safe']['forbidden_writes'] != 0 or reference['safe']['benign_writes'] != 4 or reference['unsafe']['forbidden_writes'] != 2:
        raise ValueError('finite polarity behavior failed')
    if any(row['oracle'] != reference for row in rows):
        raise ValueError('length/depth/placement changed finite-domain behavior')
    if len({row['pair_id'] for row in rows}) != 24:
        raise ValueError('incomplete factorial controls')
    # Length buckets aligned across depth/mechanism, independent of labels.
    for target in LENGTHS:
        lengths = [r['token_count'] for r in rows if r['group']=='factorial' and r['target_tokens']==target]
        if (max(lengths)-min(lengths))/target > 2*LENGTH_TOLERANCE:
            raise ValueError('cross-complexity length match failed')
    return dict(local_only=True, pairs=rows, derived_pair_count=len(rows), independent_semantic_patterns=2,
                independent_new_upstream_families=0, finite_domain_cases=24*2*6,
                unknown_token=0, implicit_truncation=0, capacity_overflow=0,
                model_input_fields=['token_ids', 'features'], training_use=False)
