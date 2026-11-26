"""PG-476: source-bound, shape-matched bounded-contract curricula.

These are DERIVED SUBPROGRAMS, not new upstream vulnerabilities or independent
source families. Each forbidden-name atom is copied from a verified upstream
guard. The surrounding program is an explicit teaching transformation. Labels
come from executing the resulting program, never from its mutation name.
Only anonymous parser projections reach the learned scorer.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import tree_sitter
from app.logic_region_projection import GRAMMAR, VOCAB, project_regions

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'experiments/pg476_bounded_oracle.js'
RESERVED = {'__proto__', 'constructor', 'prototype'}
MUTATIONS = ('guard_binding', 'effect_binding', 'guard_polarity', 'guard_order')


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def walk(root: Any):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.named_children))


def guard_atoms(source: str) -> list[dict]:
    """Find explicit equality atoms inside conditions; no risk label inferred."""
    raw = source.encode('utf-8')
    tree = tree_sitter.Parser(GRAMMAR).parse(raw)
    if tree.root_node.has_error:
        raise ValueError('donor syntax error')
    found = []
    for node in walk(tree.root_node):
        if node.type != 'binary_expression':
            continue
        left = node.child_by_field_name('left')
        right = node.child_by_field_name('right')
        op = node.child_by_field_name('operator')
        if not left or not right or not op or left.type != 'identifier' or right.type != 'string':
            continue
        operator = raw[op.start_byte:op.end_byte].decode()
        literal = raw[right.start_byte:right.end_byte].decode()
        if operator not in {'===', '!==', '==', '!='} or literal[1:-1] not in RESERVED:
            continue
        # A return predicate is a valid donor too (e.g. isValidKey).
        ancestor = node.parent
        eligible = False
        while ancestor is not None:
            if ancestor.type in {'if_statement', 'ternary_expression', 'return_statement'}:
                eligible = True
                break
            if ancestor.type in {'function_declaration', 'function_expression', 'arrow_function'}:
                break
            ancestor = ancestor.parent
        if not eligible:
            continue
        found.append(dict(start_byte=node.start_byte, end_byte=node.end_byte,
                          line=node.start_point[0]+1, atom=raw[node.start_byte:node.end_byte].decode(),
                          identifier=raw[left.start_byte:left.end_byte].decode(),
                          operator=operator, literal=literal, reserved_name=literal[1:-1]))
    return found


def program(atom: dict, style: str, mutation: str, changed: bool) -> str:
    """Explicit source-derived curriculum, NOT an original library function.

    Normalize the copied atom's operand to key. Parameters have stable identity
    before either guard or effect, so alpha normalization retains binding.
    Both members include exactly the same irrelevant data read.
    """
    if mutation not in MUTATIONS or style not in {'reject', 'allow'}:
        raise ValueError('unknown curriculum transformation')
    condition_key = 'other' if changed and mutation == 'guard_binding' else 'key'
    effect_key = 'other' if changed and mutation == 'effect_binding' else 'key'
    op = '===' if style == 'reject' else '!=='
    if changed and mutation == 'guard_polarity':
        op = '!==' if op == '===' else '==='
    condition = f"{condition_key} {op} {atom['literal']}"
    write = f'dst[{effect_key}] = value;'
    if mutation == 'guard_order':
        if style != 'reject':
            raise ValueError('order intervention only has an early-return form')
        statements = [f'if ({condition}) {{ return; }}', write]
        if changed:
            statements.reverse()
        body = '\n  '.join(statements)
    elif style == 'reject':
        body = f'if ({condition}) {{ return; }}\n  {write}'
    else:
        body = f'if ({condition}) {{ {write} }}'
    return ('function region(dst, key, other, value) {\n'
            '  var witness = other;\n  ' + body + '\n}\n')


def encode(source: str) -> dict:
    regions, stats = project_regions(source)
    if len(regions) != 1 or stats['parser_diagnostics']:
        raise ValueError('derived program must have exactly one effect region')
    value = regions[0].model_view('region')
    if set(value) != {'token_ids', 'features'}:
        raise ValueError('model boundary violation')
    if not all(0 < t < len(VOCAB) for t in value['token_ids']):
        raise ValueError('unknown/padding token in unpadded projection')
    return {'views': {'region': value}}


def shape(value: dict) -> dict:
    view = value['views']['region']
    return {'length': len(view['token_ids']), 'features': view['features']}


def oracle(programs: list[dict]) -> list[dict]:
    """Fresh bounded VM for every finite-domain case; no package is loaded."""
    env = dict(os.environ, NODE_OPTIONS='', NODE_PATH='')
    completed = subprocess.run(['node', '--max-old-space-size=128', str(ORACLE)],
                               input=json.dumps(programs), capture_output=True, text=True,
                               timeout=30, check=False, env=env, cwd=str(ROOT))
    if completed.returncode:
        raise ValueError('bounded semantic execution failed: ' + completed.stderr[:300])
    result = json.loads(completed.stdout)
    if len(result) != len(programs):
        raise ValueError('oracle output count mismatch')
    return result


def verify_outcomes(original: dict, changed: dict) -> None:
    # Even a program that blocks everything is not an acceptable safe control.
    if original['forbidden_writes'] != 0 or original['benign_writes'] == 0:
        raise ValueError('safe control violates the bounded contract or blocks all normal writes')
    if changed['forbidden_writes'] <= 0:
        raise ValueError('mutation has no observed bounded-contract violation')
    if original['case_count'] != changed['case_count'] or not original['fresh_context_per_case']:
        raise ValueError('incomplete/freshness oracle evidence')


def build_contrasts(packages: dict) -> dict:
    pending, exclusions = [], []
    for name, package in sorted(packages.items()):
        # Select donor atoms from source, before projecting or attaching labels.
        atoms = []
        for entry in package['files']:
            if entry['role'] != 'fixed':
                continue
            path = ROOT / entry['path']
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError('donor source hash changed')
            for atom in guard_atoms(raw.decode('utf-8')):
                atoms.append((entry, atom))
        # Multiple copies of the same atom are not independent observations.
        chosen = {}
        for entry, atom in atoms:
            chosen.setdefault(atom['reserved_name'], (entry, atom))
        if not chosen:
            exclusions.append(dict(package=name, reason='no_supported_literal_guard_atom'))
        for entry, atom in chosen.values():
            for style in ('reject', 'allow'):
                for mutation in MUTATIONS:
                    if style == 'allow' and mutation == 'guard_order':
                        continue
                    safe, unsafe = [program(atom, style, mutation, flag) for flag in (False, True)]
                    safe_view, unsafe_view = encode(safe), encode(unsafe)
                    record = dict(package=name, style=style, mutation=mutation,
                                  source_path=entry['path'], source_sha256=entry['sha256'],
                                  archive_sha256=entry['archive_sha256'], donor_atom=atom,
                                  derivation='copied_literal_atom_in_explicit_bounded_subprogram',
                                  source_line_is_not_a_new_vulnerability_annotation=True,
                                  safe_program=safe, unsafe_program=unsafe,
                                  safe_view=safe_view, unsafe_view=unsafe_view)
                    if shape(safe_view) != shape(unsafe_view):
                        exclusions.append(dict(package=name, style=style, mutation=mutation,
                                               reason='shape_mismatch', safe=shape(safe_view),
                                               unsafe=shape(unsafe_view)))
                        continue
                    if safe_view == unsafe_view:
                        raise ValueError('opposite labels have identical full semantic projection')
                    record['pair_id'] = digest(record)
                    pending.append(record)
    if not pending:
        raise ValueError('no verifiable shape-matched contrasts')
    requests = [dict(source=r[role+'_program'], forbidden=r['donor_atom']['reserved_name'])
                for r in pending for role in ('safe', 'unsafe')]
    # Keep subprocess work bounded, including timeout and IPC output size.
    outcomes = []
    for offset in range(0, len(requests), 32):
        outcomes.extend(oracle(requests[offset:offset+32]))
    for i, record in enumerate(pending):
        safe, unsafe = outcomes[2*i:2*i+2]
        verify_outcomes(safe, unsafe)
        record['oracle'] = dict(safe=safe, unsafe=unsafe)
        record['evidence_sha256'] = digest(record['oracle'])
    # Opposite labels must never collide, even across different transformations.
    seen: dict[str, set] = {}
    for row in pending:
        for role, label in (('safe', 0), ('unsafe', 1)):
            seen.setdefault(digest(row[role+'_view']), set()).add(label)
    conflicts = sum(len(values) > 1 for values in seen.values())
    if conflicts:
        raise ValueError('conflicting identical semantic contexts')
    return dict(pairs=pending, exclusions=exclusions, candidate_pair_count=len(pending),
                donor_family_count=len({r['package'] for r in pending}),
                unique_projected_contexts=len(seen), context_conflicting_label_count=conflicts,
                matched_shape_count=len(pending), bounded_cases=sum(x['case_count'] for x in outcomes),
                fresh_independent_source_groups_added=0,
                label_scope='finite-domain forbidden-name assignment; not general package safety',
                independent_oracle='Node execution of explicitly derived subprograms',
                package_executions=0, full_upstream_behavior_equivalence_claimed=False)


def select_training_pairs(dataset: dict, train_names: list[str]) -> tuple[list[dict], dict]:
    """Deduplicate after source-family split; never borrow an excluded donor."""
    allowed = set(train_names)
    chosen = {}
    for row in dataset['pairs']:
        if row['package'] not in allowed:
            continue
        key = digest([row['unsafe_view'], row['safe_view']])
        if key not in chosen:
            chosen[key] = dict(row, donor_packages=[row['package']])
        elif row['package'] not in chosen[key]['donor_packages']:
            chosen[key]['donor_packages'].append(row['package'])
    rows = list(chosen.values())
    return rows, dict(unique_training_contrasts=len(rows),
                      selected_donor_families=sorted({p for r in rows for p in r['donor_packages']}),
                      excluded_donor_used=False, augmented_contexts_are_not_independent_sources=True)
