import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pytest


def test_task_chat_history_uses_native_encryption_and_restores_isolated_renderer(tmp_path):
    if not shutil.which('node'):
        pytest.skip('Node runtime unavailable')

    desktop = Path(__file__).resolve().parents[1] / 'desktop'
    electron_cli = desktop / 'node_modules' / 'electron' / 'cli.js'
    from tests.desktop_e2e_support import resolve_packaged_executable
    packaged_executable = resolve_packaged_executable(desktop.parent, desktop)
    if not packaged_executable and not electron_cli.is_file():
        pytest.skip('Electron runtime unavailable')
    if packaged_executable:
        smoke_command = [str(packaged_executable), '--smoke', '--smoke-task-chat-history']
    else:
        smoke_command = ['node', str(electron_cli), '.', '--smoke', '--smoke-task-chat-history']

    user_data = tmp_path / 'isolated-user-data'
    preserved_evidence_dir = os.environ.get('BBA_TASK_CHAT_HISTORY_EVIDENCE_DIR')
    evidence_dir = Path(preserved_evidence_dir).resolve() if preserved_evidence_dir else tmp_path / 'evidence'
    evidence_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({
        'BBA_DESKTOP_E2E': '1',
        'BBA_DESKTOP_TEST_USER_DATA_DIR': str(user_data),
        'BBA_SMOKE_EVIDENCE_DIR': str(evidence_dir),
        'BBA_SMOKE_NO_SCREENSHOTS': '1',
    })

    for phase in ('seed', 'restore'):
        env['BBA_SMOKE_TASK_CHAT_HISTORY_PHASE'] = phase
        completed = subprocess.run(
            smoke_command,
            cwd=desktop,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        report_path = evidence_dir / 'task-chat-history-electron-smoke.json'
        assert report_path.is_file(), completed.stdout + '\n' + completed.stderr
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if preserved_evidence_dir:
            shutil.copyfile(report_path, evidence_dir / f'{phase}-smoke.json')
        assert completed.returncode == 0, report
        assert report.get('status') == 'passed', report
        assert report.get('phase') == phase, report
        assert report.get('safe_storage_available') is True, report
        assert report.get('screenshots_disabled') is True, report
        assert report.get('screenshot_capture_api_calls') == 0, report
        assert report.get('task_api_http_requests') == 0, report
        assert report.get('deepseek_calls') == 0 and report.get('model_forwards') == 0, report
        assert report.get('probe_actions') == 0, report
        if phase == 'seed':
            assert report.get('saved_states') == {'one': True, 'two': True}, report
            assert report.get('ciphertext_excludes_plaintext') is True, report
        else:
            assert all(report.get('restored_after_process_restart', {}).values()), report

    assert not list(evidence_dir.rglob('*.png'))
    if preserved_evidence_dir:
        verification = {
            'schema': 'blackbox_desktop_task_chat_history_e2e_verification_v1',
            'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'status': 'passed',
            'scope': 'native Electron safeStorage and per-task renderer chat restoration',
            'command': 'python -m pytest -q tests/test_desktop_task_chat_history_e2e.py',
            'runtime': {
                'electron': json.loads((desktop / 'node_modules' / 'electron' / 'package.json').read_text(encoding='utf-8'))['version'],
                'source_app': packaged_executable is None,
                'packaged_executable': str(packaged_executable) if packaged_executable else None,
                'user_data_isolated': True,
            },
            'evidence': {
                'seed': 'seed-smoke.json',
                'restore': 'restore-smoke.json',
            },
            'acceptance': {
                'native_safe_storage_available': True,
                'encrypted_ciphertext_has_no_plaintext_markers': True,
                'task_one_and_two_restore_after_process_restart': True,
                'interrupted_prompt_restored_as_draft_without_auto_submit': True,
                'task_switch_keeps_transcripts_isolated': True,
                'deepseek_calls': 0,
                'model_forwards': 0,
                'probe_actions': 0,
                'task_api_http_requests': 0,
                'screenshots': 0,
            },
            'not_evaluated': ['model accuracy', 'vulnerability detection accuracy', 'Windows installer lifecycle'],
            'overall_product_goal': 'active/incomplete',
        }
        (evidence_dir / 'verification.json').write_text(
            json.dumps(verification, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
