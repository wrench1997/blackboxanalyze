"""Cross-contract regression: a *real* store projection must render in the real exporter.

The exporter has its own very strict contract (`repositoryEvidenceLines` /
`dependencyEvidenceLines`), and the store has its own projection contract.  Unit tests on
both sides use hand-built fixtures, so each can pass while the two still disagree -- and a
disagreement is invisible, because the exporter degrades to a "contract invalid" line that
looks like a rendered section in the report JSON.

This test closes that seam: it seeds a real `source_only` task through the product's own
`AuditTaskStore` (cross-file taint path + two exact dependency/version pairs from the pinned
local catalog), serializes the real `report()`, and runs the real
`desktop/task-report-export.cjs` over it in Node.  It then asserts that both sections render
normally, that neither fell back to the invalid-contract line, and that no source marker or
file path reaches the exported artifact.

No network, no package code execution, no target: the catalog is local and only version
metadata is read.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node") or shutil.which("node.exe")
EXPORTER = ROOT / "desktop" / "task-report-export.cjs"

pytestmark = pytest.mark.skipif(NODE is None, reason="node_runtime_unavailable")

SELECTION = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
DEPENDENCY_SELECTION = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
AUTHORIZATION = {"authorization_id": "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee",
                 "confirmed": True, "confirmation_surface": "native_main_dialog"}
DEPENDENCY_AUTHORIZATION = {"authorization_id": "ffffffff-ffff-4fff-8fff-ffffffffffff",
                            "confirmed": True, "confirmation_surface": "native_main_dialog"}

MARKER = "SYNTHETIC_PRIVATE_MARKER"
SOURCE_PATHS = ("controllers/wallet_api.py", "services/wallet_service.py", "repos/account_repo.py")

FILES = [
    {"path": "controllers/wallet_api.py", "source": """
from services.wallet_service import WalletService
def handle_withdraw_request(user_input_id, amount):
    service = WalletService()
    return service.process_withdrawal(user_input_id, amount)
""" },
    {"path": "services/wallet_service.py", "source": """
from repos.account_repo import AccountRepo
class WalletService:
    def process_withdrawal(self, acc_id, amount):
        repo = AccountRepo()
        return repo.deduct_balance(acc_id, amount)
""" },
    {"path": "repos/account_repo.py", "source": """
class AccountRepo:
    def deduct_balance(self, acc_id, amount):
        return db.execute("SYNTHETIC_PRIVATE_MARKER", amount, acc_id)
""" },
]

#: `uplot 1.6.30` and `braces 3.0.2` are the vulnerable halves of two allowlisted pairs in
#: `research/analysis_trace_cve_catalog_v1.json`; only version metadata is analyzed.
DEPENDENCY_FILES = [
    {"path": "package.json", "source": json.dumps({
        "name": "synthetic-dependency-fixture", "version": "1.0.0", "private": True,
        "dependencies": {"uplot": "^1.6.30", "braces": "^3.0.2"}}, indent=2)},
    {"path": "package-lock.json", "source": json.dumps({
        "name": "synthetic-dependency-fixture", "version": "1.0.0", "lockfileVersion": 3,
        "requires": True,
        "packages": {
            "": {"name": "synthetic-dependency-fixture", "version": "1.0.0",
                 "dependencies": {"uplot": "^1.6.30", "braces": "^3.0.2"}},
            "node_modules/uplot": {"version": "1.6.30", "resolved": "local-fixture"},
            "node_modules/braces": {"version": "3.0.2", "resolved": "local-fixture"},
            "node_modules/safe-dep": {"version": "0.0.1", "resolved": "local-fixture"}}}, indent=2)},
]

RENDER_SCRIPT = r"""
const fs = require('node:fs');
const path = require('node:path');
const [dir, exporterPath] = process.argv.slice(2);
const exporter = require(exporterPath);
const task = JSON.parse(fs.readFileSync(path.join(dir, 'task.json'), 'utf8'));
const report = JSON.parse(fs.readFileSync(path.join(dir, 'report.json'), 'utf8'));
const markdown = exporter.buildTaskReportMarkdown(task, report, new Date('2026-11-01T00:00:00Z'));
const html = exporter.buildTaskReportHtml(task, report, new Date('2026-11-01T00:00:00Z'));
const lines = markdown.split('\n');
const section = heading => {
  const index = lines.indexOf(heading);
  if (index < 0) return null;
  const out = [];
  for (let i = index; i < lines.length; i += 1) {
    if (i > index && lines[i].startsWith('## ')) break;
    out.push(lines[i]);
  }
  return out;
};
const repo = section('## 后端源码静态证据');
const dep = section('## 本地依赖版本清单');
const anyToken = (rows, tokens) => (rows || []).some(line => tokens.some(token => line.includes(token)));
// The route inventory is a nested field of the repository section, so it has to be read out
// of that section: asserting on the projection alone cannot prove the exporter renders it.
const routeLine = (repo || []).find(line => line.startsWith('- FastAPI 静态 route inventory'));
const routeCount = routeLine ? /静态候选 (\d+)/.exec(routeLine) : null;
process.stdout.write(JSON.stringify({
  markdown_chars: markdown.length,
  repository_rendered: !!repo,
  dependency_rendered: !!dep,
  repository_lines: (repo || []).length,
  dependency_lines: (dep || []).length,
  repository_contract_invalid: anyToken(repo, ['源码分析或证据合同不完整', '源码证据合同无效']),
  dependency_contract_invalid: anyToken(dep, ['依赖快照或契约不完整', '依赖证据合同无效']),
  dependency_match_lines: (dep || []).filter(line => line.includes('CVE') && line.includes('@')).length,
  dependency_names_packages: ['braces', 'uplot'].every(
    name => (dep || []).join('\n').includes(name)),
  route_inventory_rendered: !!routeLine && !/未观察或合同不完整/.test(routeLine),
  route_inventory_contract_incomplete: !!routeLine && /未观察或合同不完整/.test(routeLine),
  route_inventory_static_count: routeCount ? Number(routeCount[1]) : null,
  route_inventory_mentions_fastapi: !!routeLine && routeLine.includes('FastAPI'),
  route_inventory_says_not_deployment: !!routeLine && routeLine.includes('不是部署绑定'),
  route_inventory_says_no_runtime_registration: !!routeLine &&
    routeLine.includes('不证明运行时注册或 handler 被调用'),
  html_route_inventory_not_deployment: html.includes('不是部署绑定'),
  html_repository_heading: html.includes('<h2>后端源码静态证据</h2>'),
  html_dependency_heading: html.includes('<h2>本地依赖版本清单</h2>'),
  html_has_restrictive_csp: html.includes("default-src 'none'"),
  html_active_tag_count: (html.match(/<(?:script|img|iframe)\b/gi) || []).length,
  markdown: markdown,
}, null, 0));
"""


def _seed(tmp_path):
    from sqlalchemy import create_engine

    from app.audit_task_store import AuditTaskStore, metadata

    engine = create_engine("sqlite:///" + (tmp_path / "tasks.sqlite3").as_posix())
    metadata.create_all(engine)
    try:
        store = AuditTaskStore(engine)
        task = store.create(max_actions=10, lane_mode="source_only")
        store.record_repository_source(
            task["id"], SELECTION, FILES, source_authorization=AUTHORIZATION)
        store.record_repository_dependencies(
            task["id"], DEPENDENCY_SELECTION, DEPENDENCY_FILES,
            source_authorization=DEPENDENCY_AUTHORIZATION)
        task = store.get(task["id"])
        report = store.report(task["id"])
    finally:
        engine.dispose()
    (tmp_path / "task.json").write_text(
        json.dumps(task, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (tmp_path / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return task, report


def _render(tmp_path):
    script = tmp_path / "render.cjs"
    script.write_text(RENDER_SCRIPT, encoding="utf-8")
    completed = subprocess.run(
        [NODE, str(script), str(tmp_path), str(EXPORTER)],
        capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(completed.stdout)


def test_real_store_projection_renders_both_whitebox_sections(tmp_path):
    task, report = _seed(tmp_path)

    # The projection really carries what the exporter is expected to render.
    analysis = report.get("analysis_evidence") or {}
    repo = analysis.get("repository") or {}
    dependencies = analysis.get("dependencies") or {}
    assert repo.get("state") == "static_candidates"
    assert len(repo.get("candidate_refs") or []) >= 1
    assert any(candidate.get("ordered_dataflow") == "ordered_directed_cpg_path"
               for candidate in repo.get("candidate_refs") or [])
    assert dependencies.get("state") == "resolved_lockfile_inventory"
    assert len(dependencies.get("matches") or []) == 2

    rendered = _render(tmp_path)

    assert rendered["repository_rendered"] is True
    assert rendered["dependency_rendered"] is True
    # The point of this test: neither section silently degraded to the invalid-contract line.
    assert rendered["repository_contract_invalid"] is False
    assert rendered["dependency_contract_invalid"] is False
    assert rendered["repository_lines"] > 1
    assert rendered["dependency_lines"] > 3
    assert rendered["dependency_match_lines"] == 2
    assert rendered["dependency_names_packages"] is True
    assert rendered["html_repository_heading"] is True
    assert rendered["html_dependency_heading"] is True


def test_rendered_report_keeps_source_text_and_paths_out(tmp_path):
    _seed(tmp_path)
    rendered = _render(tmp_path)
    markdown = rendered["markdown"]
    assert MARKER not in markdown
    for path in SOURCE_PATHS:
        assert path not in markdown
    assert rendered["html_has_restrictive_csp"] is True
    assert rendered["html_active_tag_count"] == 0


def test_rendered_dependency_section_states_its_limits(tmp_path):
    _seed(tmp_path)
    markdown = _render(tmp_path)["markdown"]
    collapsed = markdown.replace("\\", "")
    # The catalog limit, the unreached runtime question and the unbound repo root all have to
    # be visible; a bare list of matches would read as a set of confirmed vulnerabilities.
    assert "只覆盖有来源记录的少量 npm 精确版本对" in collapsed
    assert "运行时可达" in collapsed or "不能据此确认漏洞" in collapsed
    assert "联合构建关联保持未建立" in collapsed



#: Same idea as `FILES`, plus a guarded sink so the projection emits `guard_structure` and a
#: business-contract span set at the same time.  The unrelated guard is a negative control:
#: without it "has a guard" could be mistaken for "guard mitigates".
GUARDED_FILES = [
    {"path": "controllers/wallet_api.py", "source": """
# SYNTHETIC_PRIVATE_MARKER
from services.wallet_service import WalletService
def handle_withdraw(user_request, user_id, amount):
    service = WalletService()
    return service.withdraw(user_request, user_id, amount)
""" },
    {"path": "services/wallet_service.py", "source": """
from repos.account_repo import AccountRepo
class WalletService:
    def withdraw(self, user_request, user_id, amount):
        if user_request:
            return AccountRepo().deduct_balance(user_id, amount)
        return None
""" },
    {"path": "repos/account_repo.py", "source": """
class AccountRepo:
    def deduct_balance(self, user_id, amount):
        doc = db.fetch_object(user_id)
        doc.balance -= amount
        db.save(doc)
""" },
    {"path": "jobs/reconcile_job.py", "source": """
def run(request):
    if request:
        return db.execute(request)
    return None
""" },
    {"path": "jobs/unrelated_job.py", "source": """
def run(request, feature_enabled):
    if feature_enabled:
        return db.execute(request)
    return None
""" },
]

#: `GUARDED_FILES` plus a FastAPI router, so a *real* report carries guard structure,
#: a business-contract span set, cross-file call bindings and a route inventory at once.
#: The routes file only re-exports the already-proven call shape (`service = WalletService()`);
#: a chained `WalletService().withdraw(...)` inside a decorated handler yields no parameter
#: edges, which would silently weaken the binding assertion.
ROUTE_SOURCE_PATHS = SOURCE_PATHS + ("jobs/reconcile_job.py", "jobs/unrelated_job.py",
                                     "routes/withdraw_routes.py")
ROUTED_FILES = GUARDED_FILES + [
    {"path": "routes/withdraw_routes.py", "source": """
from fastapi import FastAPI
from controllers.wallet_api import handle_withdraw

app = FastAPI()


@app.get("/wallets")
def list_wallets():
    return []


@app.post("/wallets/withdraw")
def withdraw_wallet(user_request, user_id, amount):
    return handle_withdraw(user_request, user_id, amount)
""" },
]

PANEL_SCRIPT = r"""
const fs = require('node:fs');
const path = require('node:path');
const [dir, panelPath] = process.argv.slice(2);
const panel = require(panelPath);
const report = JSON.parse(fs.readFileSync(path.join(dir, 'report.json'), 'utf8'));
const cards = panel.taskCapabilityPresentation([], report, null);
process.stdout.write(JSON.stringify({
  names: cards.map(card => card.name),
  cards: cards.map(card => ({ name: card.name, section: card.section,
    state: card.state, status: card.status, detail: card.detail })),
}, null, 0));
"""


def _seed_with_guards(tmp_path):
    from sqlalchemy import create_engine

    from app.audit_task_store import AuditTaskStore, metadata

    engine = create_engine("sqlite:///" + (tmp_path / "tasks.sqlite3").as_posix())
    metadata.create_all(engine)
    try:
        store = AuditTaskStore(engine)
        task = store.create(max_actions=10, lane_mode="source_only")
        store.record_repository_source(
            task["id"], SELECTION, GUARDED_FILES, source_authorization=AUTHORIZATION)
        store.record_repository_dependencies(
            task["id"], DEPENDENCY_SELECTION, DEPENDENCY_FILES,
            source_authorization=DEPENDENCY_AUTHORIZATION)
        task = store.get(task["id"])
        report = store.report(task["id"])
    finally:
        engine.dispose()
    (tmp_path / "task.json").write_text(
        json.dumps(task, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (tmp_path / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return report


def _seed_with_routes(tmp_path):
    """Same seed as `_seed_with_guards`, plus a FastAPI router file."""
    from sqlalchemy import create_engine

    from app.audit_task_store import AuditTaskStore, metadata

    engine = create_engine("sqlite:///" + (tmp_path / "tasks.sqlite3").as_posix())
    metadata.create_all(engine)
    try:
        store = AuditTaskStore(engine)
        task = store.create(max_actions=10, lane_mode="source_only")
        store.record_repository_source(
            task["id"], SELECTION, ROUTED_FILES, source_authorization=AUTHORIZATION)
        task = store.get(task["id"])
        report = store.report(task["id"])
    finally:
        engine.dispose()
    (tmp_path / "task.json").write_text(
        json.dumps(task, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (tmp_path / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return report


def _render_panel(tmp_path):
    script = tmp_path / "panel.cjs"
    script.write_text(PANEL_SCRIPT, encoding="utf-8")
    completed = subprocess.run(
        [NODE, str(script), str(tmp_path), str(ROOT / "desktop" / "task-plan-presentation.js")],
        capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(completed.stdout)


def test_real_report_drives_the_whitebox_and_dependency_panel_cards(tmp_path):
    """The panel reads the *same* report; a field rename on either side must fail here.

    This is the seam that already produced one real defect class in this codebase (a probe
    reading `reachability` while the projection writes `reachable`), so the panel is checked
    against a real `report()` rather than a hand-built object.
    """
    report = _seed_with_guards(tmp_path)
    repo = report["analysis_evidence"]["repository"]
    assert repo["state"] == "static_candidates"
    assert any(candidate.get("guard_structure") for candidate in repo["candidate_refs"])
    assert any(candidate.get("kind") == "business_contract"
               for candidate in repo["candidate_refs"])

    script = tmp_path / "panel.cjs"
    script.write_text(PANEL_SCRIPT, encoding="utf-8")
    completed = subprocess.run(
        [NODE, str(script), str(tmp_path), str(ROOT / "desktop" / "task-plan-presentation.js")],
        capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert completed.returncode == 0, completed.stderr[-2000:]
    rendered = json.loads(completed.stdout)
    by_name = {card["name"]: card for card in rendered["cards"]}

    assert "源码静态证据 · 白盒" in by_name
    assert "依赖版本清单" in by_name
    repository = by_name["源码静态证据 · 白盒"]
    dependency = by_name["依赖版本清单"]

    # Neither card may fall back to the refusal branch on a real projection.
    assert repository["state"] in {"observed", "partial"}, repository["detail"]
    assert dependency["state"] in {"observed", "partial"}, dependency["detail"]
    assert repository["section"] == dependency["section"] == "detail"

    assert "跨文件数据流" in repository["detail"]
    assert re.search(r"guard 关系 \d+ 条路径", repository["detail"])
    assert "语义缓解未评估" in repository["detail"]
    assert "业务合同为无序跨度集，数据流未证明" in repository["detail"]
    assert "部署与站点绑定未建立" in repository["detail"]

    assert re.search(r"\d+ 条精确版本匹配", dependency["detail"])
    assert "运行时可达未评估" in dependency["detail"]

    blob = json.dumps(rendered, ensure_ascii=False)
    assert MARKER not in blob
    for source_path in SOURCE_PATHS + ("jobs/reconcile_job.py", "jobs/unrelated_job.py"):
        assert source_path not in blob



def test_rendered_report_shows_the_guard_relations_without_assessing_them(tmp_path):
    """The guard half has to be *readable* in the artefact, not only in the projection.

    Both relation kinds must be counted (otherwise "there is a guard" could be mistaken for
    "the guard mitigates"), and the line must say the mitigation question is untouched.
    """
    report = _seed_with_guards(tmp_path)
    relations = {"shared_definition": 0, "no_shared_definition": 0, "unknown": 0}
    reported = 0
    for candidate in report["analysis_evidence"]["repository"]["candidate_refs"]:
        structure = candidate.get("guard_structure")
        if not structure:
            continue
        reported += structure["reported_relation_count"]
        for key in relations:
            relations[key] += structure["path_definition_relations"][key]
    assert relations["shared_definition"] > 0
    assert relations["no_shared_definition"] > 0

    markdown = _render(tmp_path)["markdown"]
    collapsed = markdown.replace("\\", "")
    guard_lines = [line for line in collapsed.split("\n") if line.startswith("- Guard 结构关系")]
    assert len(guard_lines) == 1
    line = guard_lines[0]
    assert f"报告 {reported} 个关系" in line
    assert f"共享路径定义 {relations['shared_definition']}" in line
    assert f"未共享 {relations['no_shared_definition']}" in line
    assert f"未知 {relations['unknown']}" in line
    assert "不判断该条件是否能阻断或净化数据流" in line
    # The downstream boundary sentence has to stay adjacent to these candidates.
    assert "guard 关系未作语义判定" in collapsed
    assert "静态候选不能确认漏洞或模型准确率" in collapsed
    # And the report must never reduce the guard presence to a mitigation claim.
    assert "已缓解" not in collapsed and "mitigated" not in collapsed.lower()


def test_rendered_report_counts_cross_file_call_bindings_without_proving_dataflow(tmp_path):
    """The cross-file binding aggregate must be readable and must keep its limit sentence.

    A parameter edge is a CPG argument-matching observation, not a proof that attacker data
    travelled along it -- the rendered line has to say both.
    """
    report = _seed_with_guards(tmp_path)
    bindings = report["analysis_evidence"]["repository"]["cross_file_call_bindings"]
    assert bindings["state"] == "observed"
    assert bindings["binding_count"] >= 1
    assert bindings["bindings_with_parameter_edges"] >= 1

    markdown = _render(tmp_path)["markdown"]
    collapsed = markdown.replace("\\", "")
    lines = [line for line in collapsed.split("\n") if line.startswith("- 跨文件参数绑定")]
    assert len(lines) == 1
    line = lines[0]
    assert f"{bindings['binding_count']} 条" in line
    assert "带参数边" in line
    assert "仅为参数匹配观测，不等于数据流已证明" in line
    # The projection must never describe a binding as a dataflow path.
    assert "数据流已证明" not in collapsed.replace("不等于数据流已证明", "")


def test_rendered_report_counts_static_routes_without_binding_them(tmp_path):
    """A FastAPI route candidate is a source observation, never a deployed endpoint.

    The exporter already had a route line, but nothing proved a *real* report drove it: the
    projection-side test only checks report/context, and a mismatch would silently degrade to
    "未观察或合同不完整" -- which looks like a rendered line in the JSON.
    """
    report = _seed_with_routes(tmp_path)
    repo = report["analysis_evidence"]["repository"]
    routes = repo["route_inventory"]
    assert routes["schema"] == "bba-python-fastapi-route-inventory-v1"
    assert routes["state"] == "observed"
    assert routes["static_candidate_count"] >= 1
    assert routes["selection_sha256"] == repo["selection_sha256"]
    assert repo["deployment_binding"] == "not_established"

    rendered = _render(tmp_path)

    assert rendered["repository_rendered"] is True
    assert rendered["route_inventory_contract_incomplete"] is False
    assert rendered["route_inventory_rendered"] is True
    assert rendered["route_inventory_static_count"] == routes["static_candidate_count"]
    assert rendered["route_inventory_mentions_fastapi"] is True
    # Both limits have to be in the sentence: not a deployment binding, and no proof that the
    # handler is ever registered or called at runtime.
    assert rendered["route_inventory_says_not_deployment"] is True
    assert rendered["route_inventory_says_no_runtime_registration"] is True
    assert rendered["html_route_inventory_not_deployment"] is True

    markdown = rendered["markdown"]
    collapsed = markdown.replace("\\", "")
    assert "已部署" not in collapsed
    assert "deployment bound" not in collapsed.lower()
    # Route literals, handler names, source paths and the source marker never survive.
    assert "/wallets" not in markdown
    assert "withdraw_wallet" not in markdown
    assert MARKER not in markdown
    for source_path in ROUTE_SOURCE_PATHS:
        assert source_path not in markdown


def test_real_report_drives_the_route_inventory_on_the_panel_card(tmp_path):
    """The panel reads the same report; the route count must appear there too.

    The panel card refuses on a stale-snapshot route inventory (the exporter already did), so
    this also pins the two surfaces to the same rule.
    """
    report = _seed_with_routes(tmp_path)
    repo = report["analysis_evidence"]["repository"]
    routes = repo["route_inventory"]
    assert routes["candidate_count"] >= 1
    assert routes["selection_sha256"] == repo["selection_sha256"]

    rendered = _render_panel(tmp_path)
    by_name = {card["name"]: card for card in rendered["cards"]}
    assert "源码静态证据 · 白盒" in by_name
    card = by_name["源码静态证据 · 白盒"]
    assert card["state"] in {"observed", "partial"}, card["detail"]
    assert re.search(rf"静态路由 {routes['candidate_count']} 条，不是部署绑定", card["detail"])
    # The route line must not swallow the neighbouring facts.
    assert "部署与站点绑定未建立" in card["detail"]
    assert re.search(r"跨文件参数绑定 \d+ 条", card["detail"])

    blob = json.dumps(rendered, ensure_ascii=False)
    assert MARKER not in blob
    assert "/wallets" not in blob
    assert "withdraw_wallet" not in blob
    for source_path in ROUTE_SOURCE_PATHS:
        assert source_path not in blob

