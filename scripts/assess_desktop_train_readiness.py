"""Bounded artifact assessment, not a training-data approval gate.

Reads only the six explicitly reviewed TRAIN/source-diagnostic summaries below.
Never opens sample bodies, consumed EVAL, v35, PG-401 or desktop E2E artifacts;
never imports a model or contacts Docker, Chromium, a provider or a target.
The gap annotations are reviewed findings, not automatically inferred labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/model_training_accuracy_v1/run-20261021-train-readiness/assessment.json'
REVIEWED = (
    ('nodegoat',
     'research/desktop_nodegoat_profile_url_train_v1/run-20261021-084815-19c0927d/independent_audit.json',
     'passed_typed_effect_pilot',
     ('complete_same_session_source_binding_missing', 'three_seed_cohort_missing',
      'trained_successor_vocabulary_and_checkpoint_missing', 'untouched_independent_eval_not_frozen')),
    ('railsgoat',
     'research/pg400_railsgoat_browser_source_rows/run-20261021-042910-d674afbf/independent_audit.json',
     'valid_diagnostic_collection_source_incomplete',
     ('complete_same_session_source_binding_missing', 'unique_inputs_only_two',
      'aggregate_typed_gate_not_confirmed')),
    ('pygoat',
     'research/desktop_model_a_train_pygoat_v1/run-20261020-013108-e4d8607f/independent_audit_v2.json',
     'diagnostic_only_blocked',
     ('required_observations_missing', 'seven_rows_only_two_unique_inputs',
      'checkpoint_vocabulary_and_context_incompatible', 'trained_chunked_checkpoint_missing')),
    ('dvwa_login',
     'research/desktop_model_a_train_dvwa_v1/browser_source_preflight/run-20261021T011450Z-1bb7a740/report.json',
     'diagnostic_only_passed',
     ('complete_source_binding_missing', 'source_only_login_capture_not_labeled_train',
      'distinct_inputs_and_positive_reference_repaired_negative_ask_cohort_missing')),
    ('xssmaze_source_only',
     'research/desktop_model_a_train_xssmaze_v1/browser_source_preflight/run-20261019T185713Z-68f6c067/report.json',
     'diagnostic_only_passed',
     ('single_source_capture_not_labeled_train',
      'distinct_inputs_and_positive_reference_same_path_repaired_negative_ask_cohort_missing',
      'dom_level7_previously_rejected_in_project_record_do_not_replay_or_relabel')),
    ('bwapp',
     'research/desktop_model_a_train_bwapp_v1/runtime_preflight/image-runtime-preflight-v1.json',
     'blocked_target_start_contract',
     ('default_run_sh_missing', 'source_revision_not_attested', 'no_browser_or_typed_cohort')),
)


def assess(root: Path = ROOT) -> dict:
    rows = []
    for name, relative, expected_status, reviewed_gaps in REVIEWED:
        path = root / relative
        item = {'source': name, 'artifact': relative, 'qualified_training_artifact': False,
                'reviewed_gaps': list(reviewed_gaps)}
        try:
            raw = path.read_bytes()
            doc = json.loads(raw.decode('utf-8-sig'))
        except (OSError, ValueError) as exc:
            item.update(review_state='incomplete_artifact_unreadable', error_class=type(exc).__name__)
            rows.append(item)
            continue
        item.update(artifact_sha256=hashlib.sha256(raw).hexdigest(),
                    schema=doc.get('schema', doc.get('schema_version')), status=doc.get('status'))
        # A changed status requires a fresh review, never automatic approval.
        item['review_state'] = ('reviewed_blocked' if doc.get('status') == expected_status
                                else 'incomplete_report_changed_requires_review')
        if doc.get('counts') is not None:
            item['recorded_counts'] = doc['counts']
        page = doc.get('page_capture') or {}
        if page.get('candidate_assessment') is not None:
            item['recorded_candidate_assessment'] = page['candidate_assessment']
        for key in ('source_status', 'unique_whole_web_input_count', 'whole_web_input_count',
                    'blockers', 'source_revision_status', 'model_a_preflight'):
            if key in doc:
                item[key] = doc[key]
        rows.append(item)
    return {
        'schema': 'bba-bounded-existing-train-readiness-v1',
        'status': 'no_qualified_training_artifact_in_reviewed_scope',
        'scope': 'six_explicit_metadata_artifacts_not_an_exhaustive_source_search',
        'reviewed_artifact_count': len(rows), 'qualified_training_artifact_count': 0,
        'sample_eligible_count': None,  # Some sources have no dataset at all.
        'training_allowed': False, 'collection_started': False,
        'readiness_annotations': 'human_reviewed_gaps_not_sample_labels_or_model_results',
        'sources': rows,
        'exclusions': ['consumed_TEST_EVAL', 'v35', 'PG401', 'desktop_engineering_E2E',
                       'pwnshop_v35_source_candidate', 'xssmaze_typed_eval_artifacts'],
        'operations': {'target_contacted': False, 'model_loaded': False, 'model_forwards': 0,
                       'optimizer_steps': 0, 'eval_samples_read': 0},
        'next_discriminator': {
            'preferred_source': 'an_unused_first_party_route_in_already_pinned_XSSMaze',
            'reason': 'source revision and complete-source capture were demonstrated; typed labels were not',
            'before_contact': 'Freeze exact unused route and TRAIN-only source/split attestation; exclude prior pilots and dom-level7.',
            'before_training': 'Fresh candidate/reference/same-path repaired-negative/ASK cohort, independent typed oracle, complete provenance and source rows, then freeze untouched EVAL.',
            'stop_condition': 'Do not relabel source-only pages, partial rows or engineering receipts; no training if any gate is missing.',
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    report = assess()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else
          f"{report['status']}: qualified=0/{report['reviewed_artifact_count']}; {OUTPUT}")
    # Assessment completion is not training authorization.
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
