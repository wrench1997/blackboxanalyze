# BlackBoxAnalyze: 双脑协同自动化安全审计与代码形式化验证系统

> **BlackBoxAnalyze** 是一个基于 **「通用大语言模型（DeepSeek）+ 本地垂直专用神经网络 + Tree-sitter 代码属性图形式化验证」** 的双脑协同（Dual-Brain）智能漏洞攻防与自动化修补系统。
>
> 专为解决大模型在代码审计中容易产生 **“一本正经胡说八道（Hallucination）”**、无法准确推断**并发条件竞争（TOCTOU）**、**框架级事务失效** 及 **多步状态机跳步** 等深层逻辑漏洞的痛点而设计。

---

## 🏛️ 双脑多模型协同架构全景图

系统由 **1 个远端通用认知大模型 + 3 个本地垂直专用神经网络 + 1 个确定性形式化数学引擎** 构成全闭环协同体系：

```mermaid
flowchart TD
    User([🛡️ 渗透审计员 / 安全工程师 / Chrome 浏览器插件]) --> Top

    subgraph Top [🌐 第一层: 通用认知大脑 (General Reasoning Brain)]
        DeepSeek[🧠 DeepSeek-V4-Flash-0731]
        DeepSeek --- Role1[• 自然语言多轮交互<br>• 浏览器 DOM/流量上下文理解<br>• 任务意图规划与 Tool Call 调度<br>• 极简高密度战报综合生成]
    end

    Top -->|Tool Call 标准协议 / HTTP JSON-RPC| LocalBridge
    LocalBridge[🔌 Local HTTP Bridge :8861 / MCP JSON-RPC Server]

    subgraph Local [🧬 第二层: 本地垂直专用 AI 体系 (Local Domain AI - Port 8861)]
        direction TB

        subgraph NeuralModels [🤖 本地垂直专用神经网络 (PyTorch / GPU)]
            MCTSNet[1. MCTS Policy/Value 双头网络<br>NeuralPolicyValueNet]
            MCTSNet --- MCTSDesc[• 预测 AST 变异动作先验 P(a|s)<br>• 毫秒级评估代码安全状态 V(s)<br>• 指导 PUCT 树搜索秒级收敛]

            CausalTrans[2. 因果结构代码 Transformer<br>PG417AARReasoner / PG413UGEReasoner]
            CausalTrans --- CausalDesc[• 关系图矩阵注意力 (Relational Matrix)<br>• Causal MoE 门控状态记忆网络<br>• 识别 Def-Use 变量生命周期因果矛盾]

            MutateNet[3. 自适应载荷变异策略引擎<br>AdaptivePayloadMutator]
            MutateNet --- MutateDesc[• 针对 WAF/过滤规则自适应变异<br>• 注入注释混淆、等价浮点、属性闭合]
        end

        subgraph FormalEngine [📐 确定性形式化引擎 (0 幻觉数学底座)]
            UCPG[4. Tree-sitter Universal CPG (UCPG)<br>跨语言代码属性图]
            UCPG --- UCPGDesc[• 跨 Go / Java / Python / TS 代码编译<br>• 构建 AST + CFG + DFG 拓扑图<br>• 14 维逻辑与框架不变式硬核证明]

            FrameworkSemantics[5. 框架级事务语义分析器<br>Spring & Gin/GORM Semantics]
            FrameworkSemantics --- FrameDesc[• Spring @Transactional AOP 自调用代理失效<br>• Spring 缺少行级悲观锁 (@Lock)<br>• Spring 非 Public 方法注解失效<br>• GORM db.Transaction 全局句柄泄漏<br>• GORM 缺少 clause.Locking 排他锁<br>• Gin 多协程内存状态并发竞争]
        end
    end

    LocalBridge --> Local
    Local -->|形式化 0 幻觉证明 + MCTS AST 修复补丁| LocalBridge
    LocalBridge -->|Observation / Error Fallback| Top
```

---

## 🤖 协同模型资产全景清单

| 编号 | 模型/引擎名称 | 所在模块 | 架构与技术栈 | 核心职责 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **DeepSeek-V4-Flash-0731** | `app/deepseek_orchestrator.py` | 远端通用认知大模型 (Dense/MoE) | **宏观中枢**：理解业务场景、抓包意图规划、调度本地专用工具、生成最终修复指导战报。 |
| **2** | **Neural Policy/Value Net** | `app/neural_mcts_engine.py` | 双头 Transformer 神经网络 (`NeuralPolicyValueNet`) | **秒级指导 MCTS 修复**：预测 AST 变换动作概率 $P(a\|s)$ 与状态安全评分 $V(s)$，加速代码修补。 |
| **3** | **因果代码 Transformer** | `app/pg417_aar_reasoner.py`<br>`experiments/pg411_ace_experiment.py` | 关系注意力 Transformer + 门控因果 MoE | **深度逻辑推理**：结合 AST 结构关系矩阵与 Def-Use 数据流，判定变量因果缺陷与反向折扣漏洞。 |
| **4** | **自适应载荷变异引擎** | `app/ai_probe_engine.py` | 规则驱动自适应变异机 | **黑盒穿透**：根据 WAF 拦截特征（如 403、过滤关键字），自动生成变异探测载荷。 |
| **5** | **Tree-sitter UCPG 形式化引擎** | `app/cpg_engine/universal_cpg.py`<br>`app/cpg_engine/framework_semantics.py` | 确定性代码属性图编译 + 14 维不变式求解器 | **0 幻觉数学证明**：不依赖概率猜测，提供跨文件污点流、TOCTOU 并发锁与框架事务状态的绝对证明。 |

---

## 🛡️ 14 维核心安全不变式规则库（Security Invariants）

系统内嵌跨语言（Go / Java / Python / TypeScript）的形式化不变式规则集：

### 1. 通用业务逻辑与数据流不变式 (`SEC-LOGIC`)
- **`SEC-LOGIC-001`**：**解码/过滤时序错乱（Decode After Sanitize）** —— 过滤早于二次解码，导致双重编码绕过。
- **`SEC-LOGIC-002`**：**无规范化路径前缀匹配（Unanchored Path Prefix）** —— `startsWith` 前未调用 `filepath.Abs` 导致目录穿越。
- **`SEC-LOGIC-003`**：**并发检查-使用条件竞争（TOCTOU Race Condition）** —— 余额/库存读取与扣减未加原子事务或行锁。
- **`SEC-LOGIC-004`**：**状态机非授权跳步流转（Unchecked State Machine Transition）** —— 跳过付款阶段直接触发发货。
- **`SEC-LOGIC-005`**：**负数反向算术套现（Negative Value Arithmetic Bypass）** —— 未对输入数量进行严格 $> 0$ 正数断言。
- **`SEC-LOGIC-006`**：**租户/对象级权限隔离缺失（IDOR Breach）** —— 查询仅凭外部 ID，缺少 `owner == reqUser` 校验。
- **`SEC-LOGIC-007`**：**跨文件/过程未过滤污点流（Direct Source-to-Sink Taint）** —— 入口参数跨多层直接注入 Sink。
- **`SEC-LOGIC-008`**：**危险对象反序列化（Unsafe Deserialization）** —— 外部不受信数据直接调用二进制反序列化。

### 2. 现代框架级事务与并发语义不变式 (`SEC-FRAMEWORK`)
- **`SEC-FRAMEWORK-001`**：**Spring `@Transactional` 同类自调用代理失效** —— 内部方法通过 `this.method()` 调用事务方法，绕过 AOP 代理。
- **`SEC-FRAMEWORK-002`**：**Spring `@Transactional` 缺少行级悲观锁** —— 高并发读写金融实体缺少 `@Lock(LockModeType.PESSIMISTIC_WRITE)`。
- **`SEC-FRAMEWORK-003`**：**Spring 非 Public 方法标注 `@Transactional`** —— 声明在 `private`/`protected` 上的事务被代理忽略。
- **`SEC-FRAMEWORK-004`**：**GORM `db.Transaction` 全局句柄泄漏** —— 事务闭包内部误用全局 `db` 导致操作逃逸出事务边界。
- **`SEC-FRAMEWORK-005`**：**GORM 读改写缺少行级排他锁** —— 查改余额缺少 `tx.Clauses(clause.Locking{Strength: "UPDATE"})`。
- **`SEC-FRAMEWORK-006`**：**Gin 路由内存状态并发竞争** —— 多个并发 Goroutine 在没有 `sync.Mutex` 保护下篡改全局内存状态。

---

## 📦 项目目录结构

```text
d:\workspace\blackboxanalyze\
├── app/
│   ├── cpg_engine/
│   │   ├── universal_cpg.py          # Tree-sitter 跨语言统一代码属性图 (UCPG) 引擎
│   │   ├── framework_semantics.py    # Spring Boot & Gin/GORM 框架级事务语义分析器
│   │   ├── ast_dataflow.py           # AST + CFG + DFG 图数据结构定义
│   │   └── taint_engine.py           # 跨文件过程间污点追踪分析引擎
│   ├── neural_mcts_engine.py         # Neural-Guided MCTS 事务补丁合成引擎 (AlphaGo 范式)
│   ├── deepseek_orchestrator.py      # DeepSeek 通用大脑多轮协同编排器
│   ├── agent_bridge.py               # OpenAI / DeepSeek 标准 Tool Call 调度网桥
│   ├── mcp_server.py                 # 标准 Model Context Protocol (MCP) JSON-RPC 服务端
│   ├── local_server.py               # 本地垂直 AI 专用 HTTP 桥接服务 (Port 8861)
│   └── interactive_lab_server.py     # 8 大交互式实战演练靶场 Web 平台 (Port 8888)
├── extension/                        # Chrome 浏览器侧边栏扩展 (Manifest V3)
│   ├── manifest.json                 # 扩展配置与权限声明
│   ├── interceptor.js                # MAIN-World 原生 fetch/XHR 全量流量拦截嗅探器
│   ├── content.js                    # 可视化赛博激光光标 + 自动化 DOM 探索机器人
│   ├── sidepanel.html / .js / .css   # 赛博朋克极简战报侧边栏 UI
│   └── icons/                        # 赛博神龙专属图标集 (dragon_logo.svg, icon16~128.png)
├── experiments/                      # 核心学术实验与基准测试
│   ├── pg411_ace_experiment.py       # ACE 关系矩阵注意力 Transformer 架构
│   ├── pg417_aar_experiment.py       # AAR 自动动作裁决与对抗变异实验
│   └── pg418_interactive_challenge.py # 双脑对抗演练与 MCTS 评估
├── tests/                            # 自动化全量回归测试套件
│   ├── test_neural_mcts_and_frameworks.py # Neural-MCTS 与框架语义专项测试 (13 项)
│   ├── test_agent_workflow.py        # 双脑 Tool Call 协同全链路测试 (10 项)
│   └── ...
└── README.md                         # 系统架构与使用设计手册
```

---

## 🚀 快速启动指南

### 1. 启动交互式实战演练靶场（Port 8888）
```bash
python -m app.interactive_lab_server 8888
```
访问浏览器 `http://127.0.0.1:8888` 即可进入 8 大逻辑漏洞与 Web 漏洞演练靶场。

### 2. 启动本地垂直专用 AI 引擎（Port 8861）
```bash
python -m app.local_server 8861
```
服务启动后暴露 `GET /health` 与 `POST /execute_tool`，为大模型与 Chrome 插件提供毫秒级 Tree-sitter UCPG 形式化证明与 Neural-MCTS 补丁生成服务。

### 3. 加载 Chrome 浏览器赛博神龙插件
1. 打开 Chrome 浏览器，访问 `chrome://extensions/`；
2. 开启右上角 **「开发者模式（Developer mode）」**；
3. 点击 **「加载已解压的扩展程序（Load unpacked）」**，选择项目下的 [`extension/`](file:///d:/workspace/blackboxanalyze/extension) 目录；
4. 在任何网页（如 `http://127.0.0.1:8888`）点击右上角 **🐉 赛博神龙图标** 打开侧边栏；
5. 点击 **`【🤖 自动点按与穿透审计】`** 即可亲眼见证机器人自动在页面漫游点击、实时拦截流量、本地 AI 输出 0 幻觉证明与 DeepSeek 极简战报的全过程！

---

## 🧪 自动化测试验证 (23/23 100% Passed)

运行全套核心测试套件：
```bash
pytest tests/test_neural_mcts_and_frameworks.py tests/test_agent_workflow.py -v
```

```text
tests/test_neural_mcts_and_frameworks.py::test_spring_self_invocation_detection PASSED
tests/test_neural_mcts_and_frameworks.py::test_spring_missing_pessimistic_lock PASSED
tests/test_neural_mcts_and_frameworks.py::test_spring_non_public_transactional PASSED
tests/test_neural_mcts_and_frameworks.py::test_gorm_global_handle_leak PASSED
tests/test_neural_mcts_and_frameworks.py::test_gorm_missing_row_lock PASSED
tests/test_neural_mcts_and_frameworks.py::test_gin_in_memory_state_race PASSED
tests/test_neural_mcts_and_frameworks.py::test_neural_policy_value_net_forward PASSED
tests/test_neural_mcts_and_frameworks.py::test_neural_mcts_go_transaction_patch PASSED
tests/test_neural_mcts_and_frameworks.py::test_neural_mcts_gorm_patch PASSED
tests/test_neural_mcts_and_frameworks.py::test_dispatcher_neural_mcts_remediation PASSED
tests/test_neural_mcts_and_frameworks.py::test_idor_and_deserialization_rules PASSED
tests/test_neural_mcts_and_frameworks.py::test_clean_code_zero_false_positives PASSED
tests/test_neural_mcts_and_frameworks.py::test_scope_isolation_no_false_positives PASSED
tests/test_agent_workflow.py (10/10 Passed)

============================= 23 passed in 4.35s ==============================
```

---

## 📖 读取与导出 AI 对话记录（供外部分析 / 复盘）

桌面端会在不改动原有加密存储的前提下，自动把每段独立对话与任务对话同步为明文 Markdown / JSON，放在用户数据目录下的 `readable-transcripts/`（Windows 默认 `%APPDATA%\Blackbox Analyze\readable-transcripts\`），其中包含：
- `LATEST.md`：最近一次完整对话与工具执行轨迹；
- `index.json`：全部会话索引（含轮次、工具调用数、失败步数与路径）；
- `conversations/<id>.md|json`、`tasks/<id>.md|json`：单条完整记录。

也可直接在本项目根目录用 CLI 读取或导出，方便其他 AI 直接分析：
```bash
npm --prefix desktop run conversations -- --list
npm --prefix desktop run conversations -- --latest
npm --prefix desktop run conversations -- --out ./exported-transcripts
```
在桌面端 UI 中也可使用侧边栏「⋮ → 复制完整对话 / 导出对话文件」、右侧轨迹栏「导出对话 / 打开目录」按钮或输入 `/transcript`。

---

## 📄 许可证与声明
本项目仅供网络安全防御研究、代码质量分析、教学靶场演练及学术探索使用。
