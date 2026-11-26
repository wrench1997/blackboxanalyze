"""Local evaluator admission only; never runtime preflight/send permission."""
from pathlib import Path
import json, hashlib, math
from .audit_runtime_contract import digest, verify_signed
ROOT = Path(__file__).resolve().parents[1]


def admitted_checkpoint():
    folder = ROOT / 'research/website_hybrid_plan_execution_v1/B_entry_repair_v7'
    report = json.loads((folder / 'training_report.json').read_text()); pin = report.pop('report_sha256')
    if digest(report) != pin: raise ValueError('training_report_hash_mismatch')
    rows = report.get('reloaded_rows', [])
    after = report.get('after', {})
    if (report.get('status') != 'completed_small_set_diagnostic_only' or not report.get('small_set_gate_passed')
            or after.get('mean_BCE', 1) >= .1 or after.get('false_positive', 1) or after.get('false_negative', 1)
            or not report.get('parent_weights_unchanged') or report.get('heldout_rows_seen', 1)
            or report.get('reloaded_train_root_forwards') != 18 or len(rows) != 18
            or rows != after.get('rows')
            or not math.isfinite(after.get('mean_BCE', float('nan')))
            or any(not math.isfinite(r['score']) or not 0 <= r['score'] <= 1
                   or not math.isfinite(r['BCE']) or r['BCE'] < 0
                   or (r['score'] >= .5) != bool(r['target']) for r in rows)):
        raise ValueError('small_set_gate_failed_preserve_holdout')
    path = folder / 'candidate.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != report['candidate_sha256']:
        raise ValueError('candidate_hash_mismatch')
    return folder, report, path


def verify_holdout_admission(receipt, ref):
    if not verify_signed(receipt, 'entry_v7_source_heldout_admission'):
        raise ValueError('untrusted_holdout_admission')
    folder, report, path = admitted_checkpoint()
    p = json.loads((folder.parent / 'source_cohort_v3/protocol_v2.json').read_text())
    body = receipt['body']
    if (body.get('candidate_sha256') != report['candidate_sha256']
            or body.get('training_report_sha256') != digest(report)
            or body.get('source_protocol_sha256') != p['protocol_sha256']
            or body.get('actual_admission_root_forwards') != 18
            or body.get('execution_preflight_authority') is not False):
        raise ValueError('holdout_admission_binding_mismatch')
    matches = [r for r in p['cases'] if r['split'] == 'test' and r['case_ref'] == ref]
    if len(matches) != 1: raise ValueError('holdout_case_not_allowlisted')
    from .audit_entry_sources_v3 import case_source
    if hashlib.sha256(case_source(ref).encode()).hexdigest() != matches[0]['source_sha256']:
        raise ValueError('heldout_source_hash_mismatch')
    return True
