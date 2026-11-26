"""Declarative registry of the audit model heads.

The project grew two parallel model stacks:

* the older white-box stack (``pg384-browser-v1`` page/policy head plus
  ``pg588-v5-single-graph``, the PG-584/586/588 anonymous logic-pair model), and
* the newer page-candidate stack (``bba-A-collector-coordinates-v2`` whole-page
  coordinates plus ``bba-B-return-member-v34.2-v1.3`` value selection).

The older stack is still what the task-bound preflight worker runs, but its
receipts call it ``legacy_v1_cpu_engineering_only`` and the per-page candidate
path never consults it.  That naming hides a first-class asset behind a
migration label, so the white-box logic-pair model is not reported as a
detector head at all.

This module gives every head one explicit identity: role, checkpoint pin,
worker module, profile slot and capability limits.  It is deliberately
dependency-free (no torch, no network) so it can be imported by tests,
receipts and the desktop capability panel without loading weights.

Nothing here grants execution or finding authority.  Every head is advisory
until an independent, fresh-reset, matched positive/negative cohort has been
evaluated for that specific head.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCHEMA = 'bba-audit-model-registry-v1'

# Head roles.  A role is what the head is *for*, not how well it currently
# performs; accuracy is tracked separately and is never implied by a role.
ROLE_WHITEBOX_LOGIC_PAIR = 'whitebox_logic_pair'
ROLE_PAGE_OBSERVATION = 'page_observation'
ROLE_VALUE_SELECTION = 'value_selection'

ROLES = (ROLE_WHITEBOX_LOGIC_PAIR, ROLE_PAGE_OBSERVATION, ROLE_VALUE_SELECTION)

# Declared limits shared by every head today.  Kept in one place so a receipt
# cannot accidentally claim more than the pipeline can prove.
COMMON_LIMITS = {
    'advisory_only': True,
    'accuracy_evaluated': False,
    'promotion_allowed': False,
    'finding_authority': False,
    'execution_authority': False,
}

HEADS = {
    'pg384-browser-v1': {
        'role': ROLE_PAGE_OBSERVATION,
        'family': 'pg384-composed-rule-ir',
        'description': '抽象页面/路由/脚本策略头；在 legacy_v1 配置中作为 slot A。',
        'checkpoint': 'artifacts/pg384-binding-composition-a800/pg375_seed_38101.pt',
        'checkpoint_sha256': '8fa769c3dbc91c1a803733ac56e038847e29f5477655c7e6d5077cb7ab879b4d',
        'worker': 'app.audit_model_worker',
        'max_length': 128,
        'input_contract': 'bba-browser-adapter-v3',
    },
    'pg588-v5-single-graph': {
        'role': ROLE_WHITEBOX_LOGIC_PAIR,
        'family': 'pg584-logic-pairs-v5',
        'description': '匿名 CPG 逻辑对分类头（PG-584/586/588）：CFG/DFG/CALL/PARAM_IN/'
                       'RETURN/CONTROL_TRUE/CONTROL_FALSE/CONTRACT/AST_PARENT 上的白盒行为判定；'
                       '在 legacy_v1 配置中作为 slot B。',
        'checkpoint': 'research/pg588_checkpoint_final.pt',
        'checkpoint_sha256': '3c7137dd8eee9dd42fb602534f3be2c9f0eb445eb156185818dfdb770c17adb6',
        'worker': 'app.audit_model_worker',
        'max_length': None,
        'input_contract': 'pg588-logic-pairs-v5-zero-oracle',
    },
    'bba-A-collector-coordinates-v2': {
        'role': ROLE_PAGE_OBSERVATION,
        'family': 'bba-collector-coordinates-v2',
        'description': '整页/HTTP 观测坐标头；在 axis_collector_pilot_v2 配置中作为 slot A，'
                       '当前因词表漂移只做预检、不前向。',
        'checkpoint': 'research/website_hybrid_plan_execution_v1/collector_coordinates_v2/candidate.pt',
        'checkpoint_sha256': 'c3b444587fa2175bcdcb4dec78a228453e030a849f7e55d9ee178385c305af1c',
        'worker': 'app.audit_candidate_model_worker',
        'max_length': 1024,
        'input_contract': 'bba-whole-web-successor-input-v3',
    },
    'bba-B-return-member-v34.2-v1.3': {
        'role': ROLE_VALUE_SELECTION,
        'family': 'bba-return-member-v34.2',
        'description': '返回值/成员读取取值选择头；在 axis_collector_pilot_v2 配置中作为 slot B，'
                       '按页做真实 CPU 前向，仅输出未校准候选。',
        'checkpoint': 'research/website_hybrid_plan_execution_v1/'
                      'whole_goal_value_selected_v34_2/candidate_v1_3.pt',
        'checkpoint_sha256': '4560fa7ab5ecb926e536a862d94a72065884c1383ea284b3dd3e0d2ce379bdaa',
        'worker': 'app.audit_candidate_model_worker',
        'max_length': 2048,
        'input_contract': 'bba-source-scope-entry-v9',
    },
}

# Which head fills which slot for each runtime profile.  Profiles are the
# existing selector used by app.audit_runtime_contract.ModelWorker.
PROFILE_HEADS = {
    'legacy_v1': {'A': 'pg384-browser-v1', 'B': 'pg588-v5-single-graph'},
    'axis_collector_pilot_v2': {
        'A': 'bba-A-collector-coordinates-v2',
        'B': 'bba-B-return-member-v34.2-v1.3',
    },
}

# Which heads each investigation lane is expected to consult.  This is a plan,
# not an observation: a lane may report a head as not_run.
LANE_HEADS = {
    'source_only': (ROLE_WHITEBOX_LOGIC_PAIR, ROLE_VALUE_SELECTION),
    'website_only': (ROLE_PAGE_OBSERVATION,),
    'joined': (ROLE_WHITEBOX_LOGIC_PAIR, ROLE_PAGE_OBSERVATION, ROLE_VALUE_SELECTION),
}


def head(model_id):
    """Return the registry entry for a model id, or None."""
    return HEADS.get(model_id)


def role_of(model_id):
    entry = HEADS.get(model_id)
    return entry['role'] if entry else None


def profile_heads(profile):
    return dict(PROFILE_HEADS.get(profile) or {})


def heads_for_role(role):
    return [model_id for model_id, entry in HEADS.items() if entry['role'] == role]


def heads_for_lane(lane):
    roles = LANE_HEADS.get(lane) or ()
    return [model_id for model_id in HEADS if HEADS[model_id]['role'] in roles]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_heads(root=None, *, hash_files=True):
    """Check that every declared head is present and pinned as declared.

    Returns a dict of model_id -> {'present', 'pin_ok', 'path', 'bytes'}.
    ``hash_files=False`` performs an existence-only check for fast callers.
    """
    base = Path(root) if root else ROOT
    report = {}
    for model_id, entry in HEADS.items():
        path = base / entry['checkpoint']
        present = path.is_file()
        pin_ok = False
        size = 0
        if present:
            size = path.stat().st_size
            if hash_files:
                pin_ok = _sha256(path) == entry['checkpoint_sha256']
            else:
                pin_ok = True
        report[model_id] = {'present': present, 'pin_ok': pin_ok,
                            'path': entry['checkpoint'], 'bytes': size}
    return report


def describe():
    """Bounded, hash-free description safe to surface in a UI or receipt."""
    rows = []
    for model_id, entry in HEADS.items():
        rows.append({
            'model_id': model_id,
            'role': entry['role'],
            'family': entry['family'],
            'description': entry['description'],
            'checkpoint_sha256': entry['checkpoint_sha256'],
            'worker': entry['worker'],
            'input_contract': entry['input_contract'],
            'max_length': entry['max_length'],
            **COMMON_LIMITS,
        })
    return {'schema': SCHEMA, 'heads': rows,
            'profiles': {name: dict(slots) for name, slots in PROFILE_HEADS.items()},
            'lanes': {lane: list(roles) for lane, roles in LANE_HEADS.items()}}
