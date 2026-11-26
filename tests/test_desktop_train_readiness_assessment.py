import json

from scripts.assess_desktop_train_readiness import REVIEWED, assess


def test_missing_metadata_is_incomplete_not_training_permission(tmp_path):
    report = assess(tmp_path)
    assert report['training_allowed'] is False
    assert report['sample_eligible_count'] is None
    assert len(report['sources']) == len(REVIEWED)
    assert all(row['review_state'] == 'incomplete_artifact_unreadable' for row in report['sources'])


def test_diagnostic_pass_or_changed_artifact_never_approves_training(tmp_path):
    for _, relative, status, _ in REVIEWED:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'status': status, 'training_eligible': True}), encoding='utf-8')
    report = assess(tmp_path)
    assert all(row['review_state'] == 'reviewed_blocked' for row in report['sources'])
    assert all(row['qualified_training_artifact'] is False for row in report['sources'])
    path = tmp_path / REVIEWED[0][1]
    path.write_text(json.dumps({'status': 'new_dataset_passed', 'training_allowed': True}), encoding='utf-8')
    changed = assess(tmp_path)
    assert changed['sources'][0]['review_state'] == 'incomplete_report_changed_requires_review'
    assert changed['training_allowed'] is False


def test_read_set_is_explicit_train_metadata_not_eval_or_framework_outputs():
    for _, path, _, _ in REVIEWED:
        assert path.endswith('.json')
        assert not any(part in path.lower() for part in ('v35', 'pg401', 'typed_eval', 'desktop_interactive'))
        assert not path.endswith(('train_inputs.json', 'train_targets.json', 'typed_evidence.json'))
