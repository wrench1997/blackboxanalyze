
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_frontend_html_and_assets_routes():
    # 1. pen test page
    pen_test = client.get('/pen-test')
    assert pen_test.status_code == 200
    assert 'AI 自动化黑盒渗透测试平台' in pen_test.text
    assert '/assets/pen_test/styles.css' in pen_test.text
    assert '/assets/pen_test/app.js' in pen_test.text

    # 2. ctf lab page
    ctf_lab = client.get('/ctf-lab')
    assert ctf_lab.status_code == 200
    assert 'CTF 靶场对抗与 WAF 突破' in ctf_lab.text
    assert '/ctf-lab/assets/styles.css' in ctf_lab.text
    assert '/ctf-lab/assets/app.js' in ctf_lab.text

    # 3. sift lab page
    sift = client.get('/sift')
    assert sift.status_code == 200
    assert 'SIFT' in sift.text

    # 4. static assets
    pen_css = client.get('/pen-test/assets/styles.css')
    assert pen_css.status_code == 200
    assert ':root' in pen_css.text

    pen_js = client.get('/pen-test/assets/app.js')
    assert pen_js.status_code == 200
    assert 'API_BASE' in pen_js.text

    ctf_css = client.get('/ctf-lab/assets/styles.css')
    assert ctf_css.status_code == 200
    assert ':root' in ctf_css.text

    ctf_js = client.get('/ctf-lab/assets/app.js')
    assert ctf_js.status_code == 200
    assert 'API_BASE' in ctf_js.text


def test_ai_engine_status_api():
    resp = client.get('/api/ai-engine/status')
    assert resp.status_code == 200
    data = resp.json()
    assert 'available' in data
    if data['available']:
        assert data['model_name'] == 'pg395_causal_conditioned'
        assert 'supported_variants' in data
        assert 'primary_variant' in data['supported_variants']
        assert 'parser_repair' in data['supported_variants']


def test_ctf_lab_full_flow():
    # 1. list
    challenges_resp = client.get('/api/ctf/challenges')
    assert challenges_resp.status_code == 200
    challenges = challenges_resp.json()
    assert len(challenges) == 3
    challenge_ids = [c['id'] for c in challenges]
    assert 'xss' in challenge_ids
    assert 'sql' in challenge_ids
    assert 'logic' in challenge_ids

    # 2. reset
    for cid in ('xss', 'sql', 'logic'):
        reset_resp = client.post(f'/api/ctf/challenges/{cid}/reset')
        assert reset_resp.status_code == 200
        state = client.get(f'/api/ctf/challenges/{cid}/state').json()
        assert state['solved'] is False

    # 3. xss submit blocked
    xss_blocked = client.post('/api/ctf/challenges/xss/submit', json={'payload': '<script>alert(1)</script>'})
    assert xss_blocked.status_code == 200
    assert xss_blocked.json()['blocked'] is True
    assert xss_blocked.json()['success'] is False

    # AI loop
    ai_attack_resp = client.post('/api/ctf/challenges/xss/ai-attack', json={'max_attempts': 10})
    assert ai_attack_resp.status_code == 200
    ai_result = ai_attack_resp.json()
    assert ai_result['status'] == 'solved'
    assert len(ai_result['steps']) >= 2
    assert ai_result['steps'][0]['blocked'] is True
    assert ai_result['steps'][-1]['success'] is True

    # Check state
    xss_state = client.get('/api/ctf/challenges/xss/state').json()
    assert xss_state['solved'] is True

    # 4. sql AI
    sql_ai = client.post('/api/ctf/challenges/sql/ai-attack', json={'max_attempts': 10})
    assert sql_ai.status_code == 200
    assert sql_ai.json()['status'] == 'solved'
    assert client.get('/api/ctf/challenges/sql/state').json()['solved'] is True

    # 5. logic AI
    logic_ai = client.post('/api/ctf/challenges/logic/ai-attack', json={'max_attempts': 10})
    assert logic_ai.status_code == 200
    assert logic_ai.json()['status'] == 'solved'
    assert client.get('/api/ctf/challenges/logic/state').json()['solved'] is True

    # 6. strategy replay
    client.post('/api/ctf/challenges/xss/reset')
    replay_resp = client.post('/api/ctf/challenges/xss/strategy-replay', json={'max_attempts': 5})
    assert replay_resp.status_code == 200
    assert replay_resp.json()['mode'] == 'predefined_strategy_replay'


def test_pen_test_scan_and_run():
    scan_resp = client.post('/api/pen-test/scan', json={'target_url': 'http://127.0.0.1:8080'})
    assert scan_resp.status_code == 200
    scan_data = scan_resp.json()
    assert scan_data['status'] == 'scanned'
    assert 'scan' in scan_data
    assert 'analysis' in scan_data

    run_resp = client.post(
        '/api/pen-test/run',
        json={
            'target_url': 'http://127.0.0.1:8080',
            'manifest': scan_data['scan'],
            'analysis': scan_data['analysis'],
        },
    )
    assert run_resp.status_code == 200
    run_data = run_resp.json()
    assert run_data['status'] == 'completed'
    assert 'pen_test' in run_data
    pen_test = run_data['pen_test']
    assert 'summary' in pen_test
    assert 'results' in pen_test
    assert 'findings' in pen_test
    assert 'ai_decisions' in pen_test
    assert pen_test['summary']['oracle'] == 'control_candidate_matched_negative'


def test_pen_test_demo_target_whitebox_and_exploit_chains():
    # 1. Start the 1-click demo target
    demo_resp = client.post('/api/pen-test/start-demo-target')
    assert demo_resp.status_code == 200
    demo_data = demo_resp.json()
    assert demo_data['status'] == 'running'
    target_url = demo_data['target_url']
    source_code = demo_data['source_code']
    assert target_url.startswith('http://127.0.0.1:')
    assert 'app.get' in source_code
    assert demo_data['session_a_user'] == 'alice'
    assert demo_data['session_b_user'] == 'bob'

    # 2. Scan target with white-box source code
    scan_resp = client.post(
        '/api/pen-test/scan',
        json={
            'target_url': target_url,
            'source_code': source_code,
        },
    )
    assert scan_resp.status_code == 200
    scan_data = scan_resp.json()
    assert scan_data['status'] == 'scanned'
    assert scan_data['whitebox_hints']['enabled'] is True
    assert scan_data['whitebox_hints']['sink_count'] >= 5
    assert len(scan_data['whitebox_hints']['guard_weaknesses']) >= 5
    assert len(scan_data.get('discovered_chains', [])) >= 3

    # 3. Run full multi-agent pen-test with exploit chains and Mode 1 vs Mode 2 comparison
    run_resp = client.post(
        '/api/pen-test/run',
        json={
            'target_url': target_url,
            'manifest': scan_data['scan'],
            'analysis': scan_data['analysis'],
            'source_code': source_code,
            'enable_exploit_chains': True,
            'compare_blackbox': True,
            'session_a_user': demo_data['session_a_user'],
            'session_b_user': demo_data['session_b_user'],
            'owner_object_id': demo_data['owner_object_id'],
            'attacker_object_id': demo_data['attacker_object_id'],
        },
    )
    assert run_resp.status_code == 200
    run_data = run_resp.json()
    assert run_data['status'] == 'completed'
    assert run_data['whitebox_guided'] is True
    pen_test = run_data['pen_test']
    assert 'exploit_chains' in run_data
    assert run_data['exploit_chains']['summary']['vulnerable_chains'] >= 3
    assert 'blackbox_baseline' in run_data
    assert pen_test['summary']['vulnerable_count'] > run_data['blackbox_baseline']['vulnerable_count']

