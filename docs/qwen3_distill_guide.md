# BlackBoxAnalyze · DeepSeek ↔ Qwen3-8B 蒸馏与协同全流程指南

当 **DeepSeek（通用认知大脑）** 在上层调度或协同本地 **Qwen3-8B（垂直专用小模型）** 时，Qwen3-8B 不能只会“自由问答”，必须完整掌握项目内部的 **4 类核心过程** 与 **结构化输入/输出契约**。

---

## 一、 双脑分工定位

| 角色 | 模型 | 核心职责 |
| :--- | :--- | :--- |
| **上层大脑 (Orchestrator)** | `DeepSeek-V4-Flash-0731` | 多轮自然语言交互、浏览器流量/DOM 意图规划、Tool Call 调度、战报综合。 |
| **本地垂直大脑 (Domain Specialist)** | `Qwen3-8B`（蒸馏后） | **毫秒级本地执行**：接收 UCPG/代码/HTTP 上下文，输出零幻觉不变式判定、AST 安全补丁、合规 WAF 探测载荷及工具调用响应。 |

---

## 二、 Qwen3-8B 必须学会的 4 类核心过程

在标注平台中，这 4 类过程已直接映射为 4 个 `task_type`，并在导出时自动注入对应的 `SYSTEM_PROMPTS` 与 `<think>` 推理链：

1. **代码审计与不变式推理（`audit_reasoning`）**
   - **输入**：源码片段 + Tree-sitter UCPG 形式化证据（`cpg_evidence`）。
   - **目标过程**：在 `<think>` 中对齐 AST 行号与 Def-Use 污点路径，最终精确归因到 14 维安全不变式（`SEC-LOGIC-001~008` / `SEC-FRAMEWORK-001~006`）或 `SEC-SAFE`。
   - **关键约束**：禁止编造上下文中不存在的行号或函数名（平台通过 `hallucination_flag` 严格拦截）。

2. **MCTS AST 补丁合成（`patch_synthesis`）**
   - **输入**：漏洞源码 + 违反的不变式编号。
   - **目标过程**：输出语法正确、最小改动、不破坏原业务逻辑的修复代码（例如 Spring `@Lock(PESSIMISTIC_WRITE)` 拆分代理、GORM `tx.Clauses(clause.Locking{Strength: "UPDATE"})`、正数校验 `> 0`）。
   - **关键约束**：导出 SFT 前会经过平台 RLVR Verifier 的语法与不变式规则校验。

3. **WAF 绕过与载荷变异（`payload_mutation`）**
   - **输入**：目标接口过滤逻辑 / 拦截特征 + Sink 点类型。
   - **目标过程**：生成针对性只读探测 Payload（如 `SEC-LOGIC-001` 二次解码绕过），并解释触发原理。
   - **关键约束**：严禁外泄凭证或破坏性操作（Verifier 自动拦截 `document.cookie` 外泄、`DROP TABLE` 等高危特征）。

4. **双脑协同 Tool-Call 轨迹（`agent_trajectory`）**
   - **输入**：多轮 `messages`（`system` → `user` → `assistant(tool_call)` → `tool(observation)`）。
   - **目标过程**：让 Qwen3-8B 学会 **什么时候该调本地 UCPG/MCTS 工具、如何读懂工具返回的 JSON 观测**，而不是跳过工具直接瞎猜。

---

## 三、 端到端蒸馏与训练整理流水线

### Step 1：汇总数据来源（补齐 DeepSeek 缺失的私有知识）
- **项目内置资产**：在平台点击 **「导入种子」**，导入 14 维不变式典型样本、`research/analysis_trace_cve_catalog_v1.json` 与 `research/pikachu_payload_catalog_v1.json`。
- **线上/靶场对比采样**：在 **「在线采样 → 蒸馏对比模式」** 中，同时调用：
  - Teacher：`http://127.0.0.1:18001/v1/chat/completions`（`DeepSeek-V4-Flash-0731`，自动保留 `reasoning_content` 为 `<think>`）
  - Student：`http://127.0.0.1:11434/v1/chat/completions`（本地 `qwen3:8b`）

### Step 2：人工 + RLVR 质检标注
- 平台自动对 A/B 输出运行 **RLVR Verifier**（语法 + 不变式 + 安全合规）。
- 若 DeepSeek 答得好：按 `1` 选 A 并打分（≥ 3.5 分）。
- 若 DeepSeek **缺少项目私有知识或答偏**：按 `4`（都差），在 **「Gold Chosen 重写」** 中填入本地 UCPG/MCTS 标准答案——导出时会自动跳过 DeepSeek 输出，直接用 Gold 真值 + `<think>` 证据训练 Qwen3-8B。

### Step 3：一键导出 Qwen3-8B 蒸馏包
在工作台点击 **「导出 / 快照」 → 「生成 Qwen3-8B 蒸馏包」**，生成目录 `artifacts/distill_qwen3/<bundle_name>/`：
- `train_sft.jsonl` / `val_sft.jsonl`（已通过幻觉拦截、≥ 3.5 分、RLVR Verifier 三道门控，且按 `group_key` 防泄漏切分）
- `train_dpo.jsonl` / `val_dpo.jsonl`（Teacher vs Student 偏好对）
- `dataset_info.json`、`qwen3_8b_lora_sft.yaml`、`qwen3_8b_lora_dpo.yaml`

### Step 4：两阶段训练（先 SFT 学会过程，再 DPO 纠正偏好）
```bash
# 阶段一：SFT 蒸馏（让 Qwen3-8B 学会 4 类过程与 <think> 推理链）
llamafactory-cli train artifacts/distill_qwen3/qwen3_8b_distill_v1/qwen3_8b_lora_sft.yaml

# 阶段二：DPO 对齐（基于 SFT LoRA，拉大 Qwen3-8B 与旧基线错误输出的差距）
llamafactory-cli train artifacts/distill_qwen3/qwen3_8b_distill_v1/qwen3_8b_lora_dpo.yaml
```
