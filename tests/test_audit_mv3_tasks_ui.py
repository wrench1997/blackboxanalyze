from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1]

def test_task_client_real_node_contract():
 r=subprocess.run(['node','tests/js/test_audit_tasks_client.mjs'],cwd=ROOT,capture_output=True,text=True,timeout=20)
 assert r.returncode==0,r.stdout+r.stderr
 assert 'TASK_CLIENT_REGRESSION_OK' in r.stdout

def test_mv3_task_ui_has_no_inline_eval_or_html_data_injection():
 client=(ROOT/'extension/audit_tasks_client.js').read_text(encoding='utf-8-sig')
 ui=(ROOT/'extension/audit_tasks_ui.js').read_text(encoding='utf-8-sig')
 html=(ROOT/'extension/audit_tasks.html').read_text(encoding='utf-8-sig')
 assert 'innerHTML' not in ui and 'eval(' not in client and 'new Function' not in client
 assert 'type="module" src="audit_tasks_ui.js"' in html
 assert 'audit_tasks.html' in (ROOT/'extension/sidepanel.html').read_text(encoding='utf-8-sig')
 assert 'Last-Event-ID' in client and 'expected_revision:task.revision' in client
 assert 'chrome.storage.local' in ui and "hostname!=='127.0.0.1'" in client
