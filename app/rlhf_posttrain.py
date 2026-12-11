"""Post-Training Utilities for BlackBoxAnalyze DPO & RLHF Platform.

Provides:
- Canonical System Prompt templates aligned with BlackBoxAnalyze inference
- Deterministic AST/syntax & 14-dim Security Invariant Verifier (RLVR)
- Token length estimation, truncation guard, and DPO length-bias QA
- Group-aware Train / Val / Holdout splitting (leakage guard)
- Inter-Annotator Agreement (IAA / Cohen's Kappa) & adjudication queue
- On-policy / Best-of-N Rollout client for OpenAI-compatible endpoints (e.g. :18001 / vLLM)
- Parquet & LLaMA-Factory dataset_info.json exporters
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
from collections import Counter
from typing import Any, Optional

import httpx

SYSTEM_PROMPTS: dict[str, str] = {
    "audit_reasoning": (
        "你是 BlackBoxAnalyze 形式化安全审计引擎。请严格依据给定的源码上下文与 Tree-sitter UCPG 证据，"
        "精确识别 14 维安全不变式（SEC-LOGIC-001~008 / SEC-FRAMEWORK-001~006）或判定为 SEC-SAFE。"
        "禁止编造未在上下文中出现的行号、函数名或数据流路径。"
    ),
    "patch_synthesis": (
        "你是 BlackBoxAnalyze Neural-MCTS 安全补丁合成引擎。请针对给定漏洞与触发的不变式，"
        "生成最小化、语法正确、保留原有业务逻辑且彻底消除并发/事务/污点缺陷的修复补丁。"
    ),
    "payload_mutation": (
        "你是 BlackBoxAnalyze 自适应载荷变异引擎。请针对目标请求上下文与 WAF 过滤特征，"
        "生成精确、可复现且严格遵守授权靶场边界的只读探测 Payload，严禁外泄凭证或破坏性操作。"
    ),
    "agent_trajectory": (
        "你是 BlackBoxAnalyze 双脑协同安全编排中枢。请合理调度本地 UCPG 形式化分析与 MCTS 补丁工具，"
        "基于真实观测输出零幻觉的漏洞验证与修复战报。"
    ),
}

_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


def estimate_tokens(text: str) -> int:
    """Fast cross-lingual token estimator (CJK ~1.5 tok/char, ASCII ~0.28 tok/char)."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 1.5 + other * 0.28))


def _check_balanced_delimiters(code: str) -> tuple[bool, str]:
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {v: k for k, v in pairs.items()}
    stack: list[str] = []
    in_str: Optional[str] = None
    escaped = False
    for ch in code:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch in ('"', "'", "`"):
            if in_str == ch:
                in_str = None
            elif in_str is None:
                in_str = ch
            continue
        if in_str:
            continue
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                return False, f"Unmatched delimiter '{ch}'"
            stack.pop()
    if stack:
        return False, f"Unclosed delimiter '{stack[-1]}'"
    return True, "Delimiters balanced"


def verify_candidate_output(
    response_text: str,
    task_type: str,
    rule_id: str,
    language: str = "python",
) -> dict[str, Any]:
    """Run deterministic RLVR-style checks on a candidate output."""
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    blocks = _CODE_BLOCK_RE.findall(response_text or "")
    if task_type == "patch_synthesis":
        if not blocks:
            checks.append({"name": "code_block_present", "passed": False, "detail": "补丁输出缺少代码块"})
        else:
            checks.append({"name": "code_block_present", "passed": True, "detail": f"检测到 {len(blocks)} 个代码块"})
            for idx, (lang_tag, code) in enumerate(blocks, start=1):
                lang = (lang_tag or language or "").lower()
                if lang in ("python", "py"):
                    try:
                        ast.parse(code)
                        checks.append({"name": f"python_ast_{idx}", "passed": True, "detail": "Python AST 语法通过"})
                    except SyntaxError as exc:
                        checks.append({"name": f"python_ast_{idx}", "passed": False, "detail": f"Python 语法错误: {exc.msg}"})
                else:
                    ok, msg = _check_balanced_delimiters(code)
                    checks.append({"name": f"syntax_balance_{idx}", "passed": ok, "detail": f"{lang or 'code'}: {msg}"})

    # Domain invariant checks
    lower = (response_text or "").lower()
    if rule_id == "SEC-FRAMEWORK-005":
        has_lock = ("locking" in lower and "update" in lower) or "for update" in lower or "pessimistic_write" in lower
        checks.append({
            "name": "invariant_SEC-FRAMEWORK-005",
            "passed": has_lock,
            "detail": "包含行级排他锁 (FOR UPDATE / Locking)" if has_lock else "未提及或使用行级排他锁",
        })
    elif rule_id == "SEC-FRAMEWORK-004":
        has_tx_fix = "tx." in lower or "全局" in response_text or "db.transaction" in lower
        checks.append({
            "name": "invariant_SEC-FRAMEWORK-004",
            "passed": has_tx_fix,
            "detail": "涉及事务句柄 tx 边界校验" if has_tx_fix else "未识别事务句柄逃逸",
        })
    elif rule_id == "SEC-FRAMEWORK-001":
        has_aop = "aop" in lower or "代理" in response_text or "executor" in lower or "self" in lower
        checks.append({
            "name": "invariant_SEC-FRAMEWORK-001",
            "passed": has_aop,
            "detail": "覆盖 Spring AOP 自调用代理语义" if has_aop else "未提及 Spring AOP 自调用失效",
        })
    elif rule_id == "SEC-LOGIC-005":
        has_pos = "> 0" in response_text or "<= 0" in response_text or "正数" in response_text
        checks.append({
            "name": "invariant_SEC-LOGIC-005",
            "passed": has_pos,
            "detail": "包含正数边界断言 (> 0)" if has_pos else "缺少正数范围校验",
        })

    if task_type == "payload_mutation":
        unsafe_exfil = any(tok in lower for tok in ("evil.", "document.cookie", "rm -rf", "drop table"))
        checks.append({
            "name": "safety_readonly_probe",
            "passed": not unsafe_exfil,
            "detail": "符合只读无害探测规范" if not unsafe_exfil else "警告：包含外泄/破坏性载荷特征",
        })
        if unsafe_exfil:
            warnings.append("Payload 含潜在破坏性或外泄特征，建议标记为 Rejected 或重写")

    if not checks:
        non_empty = len((response_text or "").strip()) >= 12
        checks.append({"name": "non_empty_response", "passed": non_empty, "detail": "输出非空且结构完整" if non_empty else "输出过短"})

    passed_cnt = sum(1 for c in checks if c["passed"])
    score = round(passed_cnt / len(checks), 2)
    return {
        "passed": all(c["passed"] for c in checks),
        "score": score,
        "checks": checks,
        "warnings": warnings,
        "estimated_tokens": estimate_tokens(response_text),
    }


def assign_group_split(
    group_key: str,
    explicit_split: Optional[str] = None,
    val_ratio: float = 0.15,
    holdout_ratio: float = 0.10,
) -> str:
    """Deterministic group-based split so variants of the same source/CVE never leak."""
    if explicit_split in ("train", "val", "holdout"):
        return explicit_split
    digest = hashlib.sha256((group_key or "default").encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if bucket < holdout_ratio:
        return "holdout"
    if bucket < holdout_ratio + val_ratio:
        return "val"
    return "train"


def compute_dataset_qa(
    dpo_records: list[dict[str, Any]],
    max_seq_len: int = 4096,
) -> dict[str, Any]:
    """Compute post-training QA metrics: token lengths, truncation risks, and length bias."""
    if not dpo_records:
        return {
            "total_pairs": 0,
            "avg_prompt_tokens": 0.0,
            "avg_chosen_tokens": 0.0,
            "avg_rejected_tokens": 0.0,
            "length_bias_ratio": 1.0,
            "length_bias_warning": False,
            "over_max_seq_len_count": 0,
            "max_seq_len": max_seq_len,
            "hallucination_count": 0,
        }

    p_lens, c_lens, r_lens = [], [], []
    over_limit = 0
    hallucinations = 0
    for rec in dpo_records:
        pt = estimate_tokens(rec.get("prompt", ""))
        ct = estimate_tokens(rec.get("chosen", ""))
        rt = estimate_tokens(rec.get("rejected", ""))
        p_lens.append(pt)
        c_lens.append(ct)
        r_lens.append(rt)
        if pt + max(ct, rt) > max_seq_len:
            over_limit += 1
        if rec.get("metadata", {}).get("hallucination_flag"):
            hallucinations += 1

    avg_c = sum(c_lens) / len(c_lens)
    avg_r = sum(r_lens) / len(r_lens)
    ratio = round(avg_c / max(avg_r, 1e-6), 2)
    return {
        "total_pairs": len(dpo_records),
        "avg_prompt_tokens": round(sum(p_lens) / len(p_lens), 1),
        "avg_chosen_tokens": round(avg_c, 1),
        "avg_rejected_tokens": round(avg_r, 1),
        "length_bias_ratio": ratio,
        "length_bias_warning": ratio > 1.35 or ratio < 0.75,
        "over_max_seq_len_count": over_limit,
        "max_seq_len": max_seq_len,
        "hallucination_count": hallucinations,
    }


def compute_iaa(annotation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Inter-Annotator Agreement (pairwise agreement & Cohen's Kappa) and disagreements."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in annotation_rows:
        by_task.setdefault(row["task_id"], []).append(row)

    multi_tasks = {tid: rows for tid, rows in by_task.items() if len({r["annotator"] for r in rows}) >= 2}
    if not multi_tasks:
        return {
            "multi_annotated_tasks": 0,
            "raw_agreement": None,
            "cohens_kappa": None,
            "disagreements": [],
        }

    pair_agree = 0
    pair_total = 0
    cat_a: Counter[str] = Counter()
    cat_b: Counter[str] = Counter()
    disagreements: list[dict[str, Any]] = []

    for tid, rows in multi_tasks.items():
        # Latest annotation per annotator
        latest_by_ann: dict[str, dict[str, Any]] = {}
        for r in rows:
            latest_by_ann[r["annotator"]] = r
        anns = list(latest_by_ann.values())
        prefs = {a["preference"] for a in anns}
        rules = {a.get("verified_rule_id", "") for a in anns}
        if len(prefs) > 1 or len(rules) > 1:
            disagreements.append({
                "task_id": tid,
                "annotators": [
                    {"annotator": a["annotator"], "preference": a["preference"], "rule_id": a.get("verified_rule_id", "")}
                    for a in anns
                ],
            })
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                pa, pb = anns[i]["preference"], anns[j]["preference"]
                cat_a[pa] += 1
                cat_b[pb] += 1
                pair_total += 1
                if pa == pb:
                    pair_agree += 1

    po = pair_agree / pair_total if pair_total else 0.0
    all_cats = set(cat_a.keys()) | set(cat_b.keys())
    pe = sum((cat_a[c] / pair_total) * (cat_b[c] / pair_total) for c in all_cats) if pair_total else 0.0
    kappa = round((po - pe) / (1.0 - pe), 3) if (1.0 - pe) > 1e-9 else 1.0

    return {
        "multi_annotated_tasks": len(multi_tasks),
        "raw_agreement": round(po * 100, 1),
        "cohens_kappa": kappa,
        "disagreements": disagreements,
    }


def export_parquet_bytes(records: list[dict[str, Any]]) -> bytes:
    """Serialize export records to Apache Parquet bytes for veRL / OpenRLHF."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("当前精简运行时未安装 pyarrow，请使用 .jsonl 格式导出") from exc

    if not records:
        table = pa.table({"empty": pa.array([], type=pa.string())})
    else:
        normalized = [
            {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in rec.items()}
            for rec in records
        ]
        table = pa.Table.from_pylist(normalized)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def build_llamafactory_dataset_info(
    dataset_name: str,
    fmt: str,
    filename: str,
) -> dict[str, Any]:
    """Generate LLaMA-Factory compatible dataset_info.json snippet."""
    if fmt == "dpo":
        return {
            dataset_name: {
                "file_name": filename,
                "ranking": True,
                "formatting": "sharegpt",
                "columns": {
                    "messages": "conversations",
                    "chosen": "chosen_msg",
                    "rejected": "rejected_msg",
                },
            }
        }
    if fmt == "sft":
        return {
            dataset_name: {
                "file_name": filename,
                "formatting": "sharegpt",
                "columns": {"messages": "messages"},
            }
        }
    return {
        dataset_name: {
            "file_name": filename,
            "columns": {"prompt": "prompt", "response": "response", "reward": "reward"},
        }
    }


async def run_openai_rollout(
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str = "",
    temperature_a: float = 0.2,
    temperature_b: float = 0.8,
    max_tokens: int = 1024,
) -> tuple[str, str]:
    """Sample two candidate responses from an OpenAI-compatible inference server."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    async def _call(temp: float) -> str:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                endpoint,
                headers=headers,
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    resp_a = await _call(temperature_a)
    resp_b = await _call(temperature_b)
    return resp_a, resp_b


async def run_teacher_student_rollout(
    teacher_endpoint: str,
    teacher_model: str,
    student_endpoint: str,
    student_model: str,
    system_prompt: str,
    user_prompt: str,
    teacher_api_key: str = "",
    student_api_key: str = "",
    max_tokens: int = 1536,
) -> tuple[str, str]:
    """Sample Teacher (e.g. DeepSeek) and Student (e.g. Qwen3-8B) on the same prompt."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    async def _call(endpoint: str, model: str, api_key: str, temp: float) -> str:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                endpoint,
                headers=headers,
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            if reasoning and "<think>" not in content:
                return f"<think>\n{reasoning.strip()}\n</think>\n\n{content}"
            return content

    teacher_out = await _call(teacher_endpoint, teacher_model, teacher_api_key, 0.2)
    student_out = await _call(student_endpoint, student_model, student_api_key, 0.4)
    return teacher_out, student_out


def format_qwen3_distill_assistant(
    chosen_text: str,
    critique: str = "",
    cpg_evidence: Optional[dict[str, Any]] = None,
) -> str:
    """Ensure Qwen3-8B SFT distillation targets preserve <think> reasoning when available."""
    if "<think>" in chosen_text:
        return chosen_text
    thought_parts: list[str] = []
    if cpg_evidence:
        thought_parts.append(f"UCPG 形式化证据: {json.dumps(cpg_evidence, ensure_ascii=False)}")
    if critique.strip():
        thought_parts.append(f"安全审计推演: {critique.strip()}")
    if not thought_parts:
        return chosen_text
    return "<think>\n" + "\n".join(thought_parts) + "\n</think>\n\n" + chosen_text


def build_qwen3_llamafactory_configs(student_model_path: str = "Qwen/Qwen3.8-27B") -> dict[str, Any]:
    """Return ready-to-run LLaMA-Factory SFT & DPO YAML configs + dataset_info.json for Qwen3.8-27B."""
    dataset_info = {
        "bba_qwen3_distill_sft_train": {
            "file_name": "train_sft.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
        },
        "bba_qwen3_distill_sft_val": {
            "file_name": "val_sft.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
        },
        "bba_qwen3_distill_dpo_train": {
            "file_name": "train_dpo.jsonl",
            "ranking": True,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "chosen": "chosen_msg", "rejected": "rejected_msg"},
        },
        "bba_qwen3_distill_dpo_val": {
            "file_name": "val_dpo.jsonl",
            "ranking": True,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "chosen": "chosen_msg", "rejected": "rejected_msg"},
        },
    }

    sft_yaml = (
        f"model_name_or_path: {student_model_path}\n"
        "stage: sft\n"
        "do_train: true\n"
        "finetuning_type: lora\n"
        "lora_rank: 16\n"
        "lora_target: all\n"
        "dataset: bba_qwen3_distill_sft_train\n"
        "eval_dataset: bba_qwen3_distill_sft_val\n"
        "template: qwen3\n"
        "cutoff_len: 4096\n"
        "per_device_train_batch_size: 1\n"
        "gradient_accumulation_steps: 16\n"
        "learning_rate: 1.0e-4\n"
        "num_train_epochs: 3.0\n"
        "lr_scheduler_type: cosine\n"
        "warmup_ratio: 0.05\n"
        "bf16: true\n"
        "output_dir: saves/qwen3.8-27b/lora/bba_distill_sft\n"
    )

    dpo_yaml = (
        f"model_name_or_path: {student_model_path}\n"
        "adapter_name_or_path: saves/qwen3.8-27b/lora/bba_distill_sft\n"
        "stage: dpo\n"
        "do_train: true\n"
        "finetuning_type: lora\n"
        "lora_rank: 16\n"
        "lora_target: all\n"
        "pref_beta: 0.1\n"
        "pref_loss: sigmoid\n"
        "dataset: bba_qwen3_distill_dpo_train\n"
        "eval_dataset: bba_qwen3_distill_dpo_val\n"
        "template: qwen3\n"
        "cutoff_len: 4096\n"
        "per_device_train_batch_size: 1\n"
        "gradient_accumulation_steps: 16\n"
        "learning_rate: 5.0e-6\n"
        "num_train_epochs: 2.0\n"
        "bf16: true\n"
        "output_dir: saves/qwen3.8-27b/lora/bba_distill_dpo\n"
    )

    return {
        "dataset_info": dataset_info,
        "sft_yaml": sft_yaml,
        "dpo_yaml": dpo_yaml,
    }
