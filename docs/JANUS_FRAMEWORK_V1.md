# JANUS 联合调查框架 v1（PG-590）

> **编号**：`PG-590`。这是**框架编号**，不是实验编号——项目此前 547 个 PG 编号都是「跑一次实验」，而 PG-590 是「把散落的实验收进一套结构」。两者混用会让台账失真，故在此明确：
>
> - `PG-590` = 框架本体（本文件），无运行、无数据、无准确率
> - `PG-590-R0 … R4` = 框架下的阶段，各自仍是独立实验，必须单独取证
>
> 若某阶段改动了模型/数据/证据合同，它仍要在自己的 `research/` 产物里独立编号或复用既有编号（如 R3a 的 `collector_coordinates_v3`），**不得只挂 PG-590 就声称有结果**。
>
> 代号 **JANUS**（雅努斯）：罗马双面门神，一面看源码，一面看运行时，共同守一道门——「这条结论能不能被相信」。
>
> 本文件是**设计框架**，不是能力声明。它把已存在但分散的白盒/黑盒资产收进同一套类型化证据与阶段合同，并如实标出哪一段已实现、哪一段没有。
>
> 继承 `docs/AI_SECURITY_DESKTOP_GOAL_V2.md` 的全部硬门，不替代、不放宽。撤销或改写本框架需同步更新那份目标文档。

---

## 0. 一句话

**JANUS = 四面（S/W/P/V）+ 一中枢（证据账本）+ 三模式（源码/网站/联合）+ 七段阶段合同 + 五条权限布尔。**

它解决的问题不是「再加一个功能」，而是三个已经反复咬人的结构性缺陷：

1. **五段能力散落在三个私有 runner 里**（NodeGoat 全有、DVWA 只有容器+oracle、PyGoat 只有采集+分词），没有一个通用入口能说出「这个实现提供了哪几段、缺哪几段」。
2. **证据类型不统一**：白盒给坐标、黑盒给形状、oracle 给效果、模型给回执，四类东西混在一个 JSON 里，消费方无法判断「这条到底证明了什么」。
3. **权限靠约定不靠类型**：`finding_authority` / `execution_granted` / `accuracy_evaluated` 有时写有时忘，导致工程测试被当成准确率、页面弹窗被当成漏洞。

---

## 1. 四面（Heads）

「头」是框架里唯一能产生判断的东西。**确定性引擎和神经模型必须分开**——这是本项目此前最大的认知错误来源。

| 代号 | 名称 | 类型 | 实际身份 | 输出 | 能否给结论 |
|---|---|---|---|---|---|
| **S** | Static | **确定性**（无权重） | `ProjectCPGBuilder` + `GlobalCPGTaintEngine` + `GlobalLogicAuditor` + `browser_source_flow` + `repository_route_analysis` | 坐标、有序路径、guard 关联、业务合同候选 | **否**，只给候选 |
| **W** | Whitebox head | 神经 | PG-588 `pg588-v5-single-graph`（`3c7137dd…17adb6`） | 每脚本未校准 score | **否**，advisory |
| **P** | Page head | 神经 | `collector_coordinates_v4`（A 头，13 槽 Rule-IR） | `next_action` / `question` / `ask_reason` / `repair_action` / 槽位 | **否**，`forward_allowed` 仍 false |
| **V** | Value head | 神经 | v34.2 `bba-B-return-member-v34.2-v1.3` | selected value path 的未校准 score | **否**，advisory |

**读法**：S 是白盒的**主力**，产出可审计的静态候选；W 是把同一份匿名图喂给神经头得到的第二个未校准意见；P/V 是黑盒侧的古早代码，负责「要不要验证」与「哪个值被选中」。**四个头都不产生 finding。**

### 1.1 为什么 S 必须独立成一「面」而不并进 W

- S 的每个结论都能追到字节坐标，可以被人复核；W 只有一个 float。
- S 的失败是**确定性失败**（容量超限、解析错误、未建模关系），有明确失败码；W 的失败可能是模型没学到。
- 把两者混在一起，就会出现「CPG 投影成功」被读成「模型认出了漏洞」——历史上已经发生过。

### 1.2 头的注册表

四头的声明式注册表在 `app/audit_model_registry.py`：`role` / `family` / `checkpoint` / `pin` / `worker` / `input_contract` / `max_length`，外加 `COMMON_LIMITS`、`PROFILE_HEADS`、`LANE_HEADS`、`verify_heads()`、`describe()`（`describe()` 不含路径与权重，可直接进 UI）。

**契约**：任何头都不得声明 `finding_authority` / `execution_granted`；这条由 `tests/test_audit_model_registry.py` 强制。

---

## 2. 一中枢（Evidence Ledger）

所有面产生的证据必须落进**同一种类型**，否则跨面绑定就是空话。

### 2.1 六类原子

| 原子 | schema | 产生者 | 关键字段 |
|---|---|---|---|
| `SourceCandidate` | `bba-browser-source-flow-v3` | S（页面 JS） | `source_category`、`sink_category`、`script_index`、`source_point`、`sink_point`、`relation`、`reaching_definition_hops` |
| `RepositoryCandidate` | `bba-repository-whitebox-candidate-v4` | S（仓库源码） | `file_ref`、`line_span`、`category`、`path_complete`、`guard_association` |
| `PageObservation` | `bba-whole-web-successor-input-v3` | 黑盒采集 | 十轴 context tokens、`runtime_schema=web_observation_v2`、chunked plan |
| `HttpObservation` | 任务事件 `http_event_*` | 黑盒采集 | method / route shape / status / response shape，**无值无正文** |
| `TypedEffect` | 独立 oracle 回执 | **仅** evaluator | `effect_type`、`candidate/reference/negative/ask`、`fresh_reset`、`evidence_sha256` |
| `ModelReceipt` | 签名 `model_forward` | W / P / V | `head_role`、`model_id`、`checkpoint_sha256`、`forward_count`、`input_sha256` |

另有 `SessionContext`（`bba-task-session-import-v1`）：`auth_state` / `session_role_class` / `auth_scope_class` / 计数桶 / 分类依据，**不含 cookie 名值**。

### 2.2 三条关系，其中一条明确未实现

| 关系 | 含义 | 状态 |
|---|---|---|
| `COORDINATE_OVERLAP` | 白盒候选坐标与运行时观测落在同一位置 | **已实现**（`bba-business-contract-cpg-coordinate-association-v1`），只证明「同一位置」，**不证明值流过** |
| `DISPATCH_BINDING` | 某个 HTTP 请求确实打到该 handler | **已实现**（`bba-fixture-dispatch-cpg-scope-association-v1`），仅限授权 loopback fixture |
| `VALUE_LINEAGE` | 值真的从 source 连续流到 sink | **未实现**（见 `docs/HYBRID_RUNTIME_LINEAGE_CONTRACT_V1.md`，坐标顺序证据 `incomplete`） |

**这是框架最重要的一条约束**：`COORDINATE_OVERLAP` 不得被读成 `VALUE_LINEAGE`。任何 UI、报告、模型上下文里都必须带 `value_continuity=not_established`。

### 2.3 证据四态

每个原子必须显式处于其中一态，**没有第五种**：

- `observed` — 真的观测到了
- `not_observed` — 检查过，没有（例如「确认匿名」）
- `partial` — 有但被截断/有缺口，缺口逐桶记录
- `unavailable` — 想采但失败，必须带白名单失败码

**禁止**：用缺省值冒充 `observed`；用 `not_observed` 冒充「安全」。

---

## 3. 三模式

| 模式 | 输入 | 参与面 | 不需要什么 |
|---|---|---|---|
| `source_only` | 用户选定的授权源码（仓库/文件包） | S（+W 可选） | 不需要网站可达 |
| `website_only` | 用户授权的网站 origin | 黑盒采集 + P/V + typed oracle | 不需要后端源码 |
| `joined` | 两者都有 | S + W + P + V + 跨面关系 | 两者授权都要有 |

**关键**：网站模式**默认**分析浏览器实际交付的 HTML/DOM/JS（这是合法的客户端白盒），后端仓库是**可选增强**。没拿到后端源码时，不得声称「服务端白盒覆盖」。

---

## 4. 七段阶段合同

每一段都有固定入口、固定输出、固定失败语义。**段与段之间不共享隐式状态**。

| 段 | 名称 | 入口 | 输出 | 失败语义 |
|---|---|---|---|---|
| **G0** | 授权 | `ProductionScopeContract` / `validate_selection` / `bba-task-session-import-v1` | 精确 origin 或 file set + 授权引用 | 未授权 → **不进入 G1**，不是 `unavailable` |
| **G1** | 采集 | `BrowserSourceCapture` / `capture_loopback` / 仓库读取 | 原始材料（内存）+ 净化投影 | 容量/解析失败 → `unavailable` + 白名单码 |
| **G2** | 投影 | `tokenize_web_observation` / `analyze_source_flow` / `project_script` / `analyze_selection` | 类型化原子 + chunked plan | 任一层丢字段 → `partial`，逐桶记录 |
| **G3** | 推理 | `forward_whitebox_head` / `audit_model_worker` / `audit_candidate_model_worker` | `ModelReceipt`（含 `head_role`） | 头失败 → `status=unavailable`，**永不抛异常**，不影响其他面 |
| **G4** | 计划 | `deepseek_task_planner` / `audit_abstract_planner` | `decision=answer|call_tool|ask|assemble|repair|abstain` | 合同拒绝 → 一次文本修复，再拒 → 安全收尾 |
| **G5** | 验证 | 独立 typed oracle | `TypedEffect` + `fresh_reset` + `evidence_sha256` | 缺任一角色 → `not_evaluated`，**不得**降级为「阴性」 |
| **G6** | 报告 | `task-report-export` | Markdown / HTML（`default-src 'none'`） | 缺证据 → 该行显示 `未记录`，不省略 |

### 4.1 为什么 G3 必须「永不抛异常」

`app/audit_whitebox_head.py` 的 `_unavailable()` 把任何失败收成显式记录。原因：如果 W 头崩溃会让整条候选路径失败，那 W 就成了单点故障，运维上必然被关掉——**关掉之后又没人知道它没跑**。所以失败必须是**一等证据**。

### 4.2 为什么 G5 不能由 G3/G4 代劳

模型说「这是漏洞」和 oracle 说「这个效果发生了」是两件事。框架里 `confirmed_positive` **只能**由 G5 产生，且只对**那次 disposable 运行**成立。这条已经在报告层强制：单 lane `confirmed_positive` 会被降级为 `candidate`，因为缺同任务匹配对照。

---

## 5. 五条权限布尔

任何回执、报告、UI 卡片都必须带这五个字段，且**默认 false**：

| 字段 | 含义 | 谁能置 true |
|---|---|---|
| `finding_authority` | 可以下漏洞结论 | **无人**（当前框架内永远 false） |
| `execution_granted` | 可以发探针 | 只有服务端 trusted preflight + 任务状态 |
| `accuracy_evaluated` | 跑过独立准确率评估 | 只有独立 EVAL 流程 |
| `promotion_allowed` | 可晋级训练/记忆/catalog | **无人**（需全部硬门） |
| `training` | 本次是训练而非推理 | 训练脚本 |

**反例**：`score=0.99` 不等于 `accuracy_evaluated=true`；`forward_count=1` 不等于 `finding_authority`。

准入层比框架层更严：`app/partial_source_admission.py` 的 `FORBIDDEN_TRUE_FLAGS` 强制 **11** 个标志为 false（上表 5 个 + `full_source_admission`、`training_execution_allowed`、`raw_response_persisted`、`javascript_source_persisted`、`credentials_persisted`、`cookies_persisted`）。框架层只声明 5 个核心，是为了让每一层都能独立收紧而不必同步改名。

---

## 6. 准入等级

框架允许数据以**两个并列等级**进入训练集，互不覆盖：

| 等级 | 条件 | 标记 |
|---|---|---|
| `full_source_admission` | 源完整、七/十轴全 observed | 无额外标记 |
| `partial_source_typed_complete_v1` | **策略性** source 缺口（外部脚本不抓、URL-less runtime 脚本），但 typed/negative/fresh/隔离/隐私**完全满足** | 每行永久 `source_partial=true`、`r4_stratification_key=partial_source` |

`app/partial_source_admission.py` 实现该等级：只容忍 5 个具名缺口桶（DOM 3 + runtime 2），硬拒 8 个真实覆盖损失桶（DOM 3 + runtime 5），DOM 未匹配比例 ≤ 1/3，chunked plan 必须 `lossless=true`。

**R4 必须按 `r4_stratification_key` 分层报**，不得与全源行合并成一个数字。

---

## 7. 三模式 × 五段覆盖矩阵（真实状态）

| 实现 | G1 容器 | G2 整页捕获 | G2 分词 | G2 chunked plan | G5 typed oracle | S 白盒 |
|---|---|---|---|---|---|---|
| NodeGoat | ✅ | ✅ | ✅ | ✅ | ✅ | 仅页面 JS |
| DVWA | ✅ | ❌ | ❌ | ❌ | ✅（stored POST） | 仅页面 JS |
| PyGoat | ✅ | ✅ | ✅ | ✅ | ❌ | 仅页面 JS |
| 仓库源码 | — | — | — | — | ❌ | ✅（多文件 CPG/taint/guard） |

**这张表就是框架存在的理由**：任何一个实现都不满足全部五段，所以「跑通一个实现」永远不等于「框架可用」。

**通用采集入口不存在**——三个实现各有私有 runner、私有 schema、私有 gate 环境变量。这是 R4 之前必须解决的工程债。

---

## 8. 硬门（继承，不新增放宽）

1. **跨面绑定封顶在 `COORDINATE_OVERLAP`**，任何地方不得表述为值流。
2. **任一必需轴 `not_observed` → 目标必须 `ask_typed` + `safe_to_send=false`**。
3. **`confirmed_positive` 只对 disposable evaluator 成立**，且需 fresh reset + 同任务匹配对照。
4. **模型回执不得承载 finding**，五个权限布尔默认 false。
5. **`forward_allowed` 只能在词表零 OOV、新 embedding 行已训练、容量足够时置 true**；三条同时满足才允许，缺一不可。
6. **容量不足不许截断**：必须走 chunked（段 ≤262、`lossless=true`），flat 拉到 5,200 是错误方向。
7. **context firewall**：原始 payload / 响应正文 / cookie 名值 / evaluator 答案 / family 标签不得进入模型上下文。
8. **缺证据一律 `incomplete/not_evaluated`**，不得用平均值或工程测试替代。

---

## 9. 当前实现状态（诚实矩阵）

| 能力 | 状态 | 证据 |
|---|---|---|
| S 页面 JS source→sink | ✅ 已实现 | `bba-browser-source-flow-v3` |
| S 页面 JS CPG | ✅ 已实现 | `project_script`，`model_binding=not_registered` |
| S 仓库多文件 CPG/taint/guard | ✅ 已实现 | `analyze_selection`，`coverage=partial` |
| S 路由/CPG 坐标关联 | ✅ 已实现 | 仅 `COORDINATE_OVERLAP` |
| W 白盒头并联 | ✅ 已实现 | R2，失败永不抛异常 |
| P 头 13 槽 | ⚠️ 词表已扩（v4，20,006），**`forward_allowed=false`** | 未训练新 embedding 行 |
| V 头 | ✅ 可前向 | 未校准 |
| typed oracle | ✅ 三族（DOM-XSS / SQL / prototype） | 仅固定 fixture |
| 会话导入（auth 投影） | ✅ 已实现 | `bba-task-session-import-v1` |
| auth 轴进模型输入 | ✅ 已实现 | v4，72 个 auth token |
| **13 槽 target writer** | ✅ 已实现（1a） | 5 槽随样本变 / 6 槽 lane 常量 / 2 槽 evaluator 契约 |
| **多形状候选 lane** | ❌ **未实现**（1b） | 单形状 → `payload_shape`/`syntax_category` 无选择监督 |
| **桌面导入按钮 + partition 注入** | ❌ **未实现** | 无 IPC |
| **通用采集入口** | ❌ **未实现** | 三个私有 runner |
| **VALUE_LINEAGE** | ❌ **未实现** | 合同已写，producer 未接 |
| 模型准确率 | ❌ `not_evaluated` | 无独立 EVAL |
| 签名安装/升级/回滚 | ❌ 未验收 | 本机无 CodeSigningCert |

**这张表是全篇最重要的部分**。任何对外表述都必须与它一致。

---

## 10. 与既有文档的关系

| 文档 | 角色 |
|---|---|
| `AI_SECURITY_DESKTOP_GOAL_V2.md` | **权威目标**，本框架服从它 |
| 本文件 `JANUS_FRAMEWORK_V1.md` | 四面/中枢/阶段合同的**统一视图** |
| `MODEL_STACK_REDESIGN_V1.md` | 四头注册与 R0–R4 路线（本文件 §1 的上游） |
| `R3_TRAIN_COLLECTION_PLAN_V1.md` | R3a/R3b/R3c 采集与训练计划 |
| `HYBRID_RUNTIME_LINEAGE_CONTRACT_V1.md` | `VALUE_LINEAGE` 的详细合同（未实现） |
| `HYBRID_EVIDENCE_CONTRACT_DESIGN_V1.md` | 证据原子/关系的早期草案（本文件 §2 收敛它） |
| `WHITEBOX_BLACKBOX_CORE_ARCHITECTURE_V1.md` | 更细的实现级架构（含 IPC/存储） |
| `HYBRID_THREE_MODE_EVALUATION_DESIGN_V1.md` | 三模式配对评估协议（未预注册） |

本文件**不复制**这些文档的细节，只做收敛与索引。冲突时以 `AI_SECURITY_DESKTOP_GOAL_V2.md` 为准。

---

## 11. 主线执行序列（PG-590）

以下六项是 JANUS 的**主线**，按依赖排序。前一项不做完，后一项的产物没有意义。

| # | 项目 | 阻塞关系 | 完成判据 |
|---|---|---|---|
| 1a | **13 槽 target writer（已完成）** | 阻塞 4/5/6 | 采集器产出 13 槽 target；每槽 provenance 明确 |
| 1b-合同 | **形状/假设合同（已完成）** | 让 1b 可合法标注 | 形状进训练输入身份，同一页面两种形状不再触发审计冲突 |
| 1b-实跑 | **多形状 live cohort（已完成，sink 2）** | 产出真实多形状行 | 前置捕获 + oracle 形状角色 + Docker 采集 |
| 2 | 桌面导入按钮 + partition 注入 | 阻塞主线可用性 | `task_session_import` 被真实 IPC 调用；导入后同任务 BrowserView 携带该会话 |
| 3 | 通用采集入口 | 让 §7 矩阵自动生成 | 三个私有 runner 收敛为同一接口；矩阵由代码产出而非手写 |
| 4 | R3c-1 训练 v4 新增 14,967 行 embedding | 依赖 1a | `unknown_token_count=0`、`forward_allowed=true`、旧行为不退化 |
| 5 | R3c-2 chunked | 依赖 1a | 长页（`required_window>1024`）走 chunked，`lossless=true` |
| 6 | R4 分层评估 | 依赖 4/5 | 按 `r4_stratification_key` 分层报 worst-seed |

### 11.0 第 1a 项已完成（2026-10-30）

实测改动与证据：

| 项 | 结果 |
|---|---|
| `app/pg331_source_row.py` | `OPTIONAL_TARGET_KEYS` 新增 `ask_reason`（append-only）；`_target_tokens` 让 `ask_reason` 紧跟 `question`；新增约束「`question=none` 时 `ask_reason` 必须为 `none`」 |
| `scripts/run_desktop_nodegoat_profile_url_train.py` | 新增 `_full_rule_ir_target()` + `TARGET_SLOT_PROVENANCE` + `TARGET_SLOT_ORDER`；target 从 1 槽变 13 槽；`target_semantics` 改名 `full_rule_ir_13_slot_after_independent_typed_browser_effect` |
| `scripts/audit_desktop_nodegoat_profile_url_train.py` | 抽出 `_target_slot_mismatches()`；冲突检测改为比较完整 target canonical hash；新增 5 类失败码 |
| `tests/test_pg590_rule_ir_target_writer.py` | 23 项：13 槽数量、provenance 三类、正负差异槽集合、token 顺序、schema 接受/拒绝、审计器 8 类负例 |
| 回归 | 254 passed / 15 skipped（skip 全是 Docker/Electron opt-in） |

**13 槽的逐槽来源**（`TARGET_SLOT_PROVENANCE`，1b 后为四类）：

| 类别 | 槽 | 数量 |
|---|---|---|
| `oracle_outcome`（随样本变） | `question`、`ask_reason`、`next_action`、`probe_variant_ref`、`safe_to_send` | 5 |
| `lane_constant`（lane 固定事实） | `repair_action`、`transport_ref`、`field_role_ref`、`encoding_ref` | 4 |
| `candidate_shape`（随所评估形状变） | `syntax_category_ref`、`payload_shape_ref` | 2 |
| `evaluator_contract`（evaluator 给定） | `oracle_ref`、`negative_control_presence_ref` | 2 |

正例与匹配阴性**只在 3 个槽上不同**（`next_action`、`probe_variant_ref`、`safe_to_send`），其余 10 槽相同——这是当前单形状 lane 的客观限制，不是实现缺陷。1b 把 `syntax_category_ref` / `payload_shape_ref` 从 `lane_constant` 提升为 `candidate_shape`，这两个槽从此随「所评估的形状」变化。

### 11.1 第 1b-合同已完成（2026-10-30）：形状必须进训练输入

1b 的真实难点不是「再加一种 payload」，而是**标注合法性**。

审计器 `_identical_input_target_conflict` 的规则是：同一 model input 若对应两个不同 target，整批拒绝。单形状 lane 下没问题；一旦同一页面评估两种形状，页面 context 相同而 target 不同，就会被判矛盾。

把形状塞进页面观测轴是错的——那是把「假设」写成「观测」，还会扰动 10 轴字段清单。所以拆成两个身份：

| 字段 | 含义 | 是否改变 |
|---|---|---|
| `input_sha256` | 页面观测身份（`encode_successor` 产出） | **不变**，既有消费方零影响 |
| `candidate_probe` | 有界假设块：`shape` + 5 个抽象 ref + 参数序号桶 | 新增 |
| `train_input_sha256` | 训练样本身份 = 页面身份 + 假设 | 新增 |

审计器冲突检测改按 `train_input_sha256`；没有假设块的老行自动回退到 `input_sha256`，1b 之前的 cohort 语义完全不变。

**形状矩阵**（`app/pg590_candidate_probe.py`）：同一 sink 位置、不同语法策略，恰好一个落地；每个形状占一个**互异**的 `syntax_category_ref`，否则两个形状会塌到同一个 13 槽 target 上、模型无法区分。

| 形状 | `payload_shape_ref` | `syntax_category_ref` | 预期效果 | 期望 `link_scheme_class` |
|---|---|---|---|---|
| `javascript_uri` | `html_attribute_marker` | `expression_node` | 落地（`javascript:` scheme 执行） | `javascript` |
| `attribute_boundary` | `html_attribute_marker` | `delimiter_boundary` | 不落地（视图转义，保持惰性文本） | `relative` |
| `fragment_only` | `html_attribute_marker` | `marker` | 不落地（同文档导航，无代码） | `relative` |
| `http_absolute` | `html_attribute_marker` | `redirect_control` | 不落地（跨源导航目标，非代码） | `http` |
| `scheme_relative` | `html_attribute_marker` | `structured_value` | 不落地（协议相对 authority，非代码） | `protocol_relative` |

**三种结果必须能区分**（否则 `probe_variant_ref` 无法表达原因）：

| 结果 | `next_action` | `probe_variant_ref` | `safe_to_send` |
|---|---|---|---|
| 形状落地 | `assemble_rule_ir` | `source_attested_candidate` | `True` |
| 源码被修、形状不变 | `abstain` | `negative_control` | `False` |
| 形状本身不落地 | `abstain` | `none` | `False` |

假设块**禁止携带标签**：`effect_expected`、`oracle_ref`、`next_action`、`safe_to_send`、`target` 出现即拒绝；也禁止任何原始串（`javascript:`、`<script`、`onerror=`、字段名等）。

实测证据：

| 项 | 结果 |
|---|---|
| `app/pg590_candidate_probe.py` | 形状矩阵、假设块校验、`train_input_sha256`、三态 target |
| `scripts/run_desktop_nodegoat_profile_url_train.py` | target 委托形状合同；`TARGET_SLOT_PROVENANCE` 改四类；每行附 `candidate_probe` + `train_input_sha256`，且 `candidate_probe_in_context=false` |
| `scripts/audit_desktop_nodegoat_profile_url_train.py` | 冲突检测按 `train_input_sha256`，老行回退 `input_sha256` |
| `tests/test_pg590_rule_ir_target_writer.py` | 40 项（含「同页两形状合法」「同形状两 target 仍拒绝」「无假设块回退」） |
| 回归 | 276 passed / 15 skipped |

**1b-实跑已完成的修复**（原记录的两项都已落地）：

1. **前置捕获**：context 改为**填表之前**的 `/profile` 表单页，探针拼接在 `after_axis` 位置（实测裁定：只有 `after_axis` 会被模型实际使用），`candidate_probe_in_context` 由 false 变为真实拼接；认证 signup/login 移到独立 page，模型上下文从目标页开始。结果不再泄漏进自身输入。
2. **oracle 形状角色**：`SHAPE_ROLE_EXPECTATIONS` 为每个形状声明 `patch_kind=none` + `effect_expected` + `expected_scheme`，并新增 `shape_probes_pass` 门；旧 4 角色 cohort 语义不变。

**仍未做的**：唯一训练样例数仍远低于泛化所需（同一页面 × 5 形状 = 5 个唯一 `train_input_sha256`），需要第二个 sink/page 才能形成跨页 holdout。

### 11.2 第 1a 项的前置检查（已实测）

| 检查项 | 结果 |
|---|---|
| `app/pg331_source_row.py` 的 `TARGET_KEYS` | 8 个（含 `question`/`next_action`/`safe_to_send`） |
| 同文件 `OPTIONAL_TARGET_KEYS` | 12 个（`ask_reason` + 4 个 payload/oracle 槽 + 7 个 axis presence） |
| `ask_reason` 是否在 PG-331 schema | **1a 之前不在**，只存在于 PG-362 `SLOTS`；1a 已补 |
| `_target_tokens()` | 按 `TARGET_KEYS` 顺序发射，`ask_reason` 紧跟 `question`，其余可选槽按声明顺序 |
| NodeGoat runner 实际 target | **1a 之前** `request_typed_verification` / `abstain_no_typed_effect`（1 槽）；**1a 之后** 13 槽 |

即：**schema 原本支持 12 个语义槽，runner 只填 1 个**。缺口在采集器，不在合同。

### 11.3 第 1b-实跑已完成（2026-10-31）：第二个注入点（sink 2）

目标 `PG-590-SINK2-1` 五项完成条件全部通过，记录在
`research/pg590_sink2_stage_v1/stage.json`（status `passed_goal_sink2_fixture_cohort`）。

关键事实是只读 probe 得到的、不是推演的：**同一个提交值会同时渲染进 `a[href]` 和 `input[value]`**，
所以「sink」不是「哪个元素收到值」，而是「驱动并量测哪个元素」。

| 形状 | sink A `a[href]` | sink B `input[value]` |
|---|---|---|
| `javascript_uri` | **落地**（`href="javascript:…"`） | **不落地**（惰性文本） |
| `attribute_boundary` | **落地**（`href="" onmouseover="…"`） | **落地**（`value="" onmouseover="…"`） |
| `fragment_only` / `http_absolute` / `scheme_relative` | 不落地 | 不落地 |

- 判别性由 `javascript_uri` 承担（verdict 从 `assemble_rule_ir` 翻成 `abstain`）；
  `attribute_boundary` 两侧都落地，只由 sink 槽区分。
- 唯一训练样例 **5 → 10**（同一 `/profile` 页 × 5 形状 × 2 sink）。5 个唯一 `train_input_sha256`/sink，跨 sink 无碰撞。
- 契约：probe v2 + **第 14 槽** `sink_context_ref`（append-only，末位，provenance=`candidate_shape`）+ 词表 v8
  （20026→20028，只加 2 个 sink token，12/12 门）。13 槽语义**完全冻结**，历史 cohort 仍逐字节复现。
- 采集与审计：A `run-20261031-093925-ba470e14`（27 例，typed 12 / matched 15）、
  B `run-20261031-095426-7bf2a7a2`（27 例，typed 9 / matched 18）；两侧 `negative_violation=0`、
  `incomplete=0`、独立审计 `mismatches=0`、准入 21/21（`partial_source_typed_complete_v1`）。
- 本轮修掉四个**真实**缺陷（不是代码风格）：属性类别读错元素（读成页面第一个锚点）、
  marker 单次采样与点击竞态、审计器从 `candidate_probe` 而非行自身 sink 推槽位数（假阻断 81 项）、
  oracle 把「锚点仍带 js href」在 input sink 上也当违规（会让 sink 维失去意义）。
- 未做且不得声称：r3c2f 训练、跨页 / 跨实现泛化、模型形状选择能力。pre-probe 语料仍是
  **一个页面、一个参数**，10 个唯一样例不足以训练选择器。
- 下一步：第二个**页面级**注入点（不是同页第二个元素）→ 之后才是 sink 3（文本节点，stateful）
  或方案 D（跨实现）。

### 11.4 第 1b 的下一项已完成（2026-10-31）：页面级注入面调查，并否决「再加一页」

目标 `PG-590-PAGE2-1` 只读完成，记录在 `research/pg590_page2_probe_v1/stage.json`
（status `passed_page2_surface_probe`）与 `docs/PG590_PAGE2_SURVEY_V1.md`。

结论改变了原计划，因此单列：

1. **确认了 4 个新的页面级属性注入位置**（`/login` userName、`/signup` userName/email 三者公开无鉴权无写库；
   `/allocations/:userId` 的 `form action` 需鉴权、只读、路径参数驱动，且路径段必须以数字开头才到得了模板）。
2. **但它们都不产生新决策边界**：映射由 sink 类别决定，不由页面决定。
   NodeGoat 全站 `autoescape:false`（`server.js:137`）、CSP 整块被注释（`server.js:10` 起），
   所以换页面只是复制同一张 5×2 表。
3. 因此**不克隆 600 行采集器去加第二页**；改为把图变成可机检资产
   `app/nodegoat_surface_inventory.py`（22 个位置、5 条源码断言、12 项契约测试）。
4. `dom_form_action` 已被运行时确认，但采集器产不出该 sink 的行，所以**不晋升**：
   它只能待在 `promotion_backlog()`。测试钉死 `OBSERVED_SINK_REFS` 仍为两项，
   且 `build_candidate_probe(sink_context_ref="dom_form_action")` 必须抛错 —— 证据不得悄悄加宽合同。
5. `assert_consistent(stage)` 让清单与探针互相钉住（任何一侧多/少都抛错）。
6. 顺带纠正一条早前误判：`/memos` 的 `{{ marked(doc.memo) }}` 并非裸 sink，
   `server.js:127` 设了 `marked.setOptions({sanitize:true})`，故记为 `sanitized_by_library`，
   **不作**"安全"或"可绕过"任何一侧的断言。

下一单元因此改为 **第二个实现（默认转义）**，而不是 NodeGoat 第二页；`dom_text_node` 与 `/memos`
仍只能走 stateful 协议。

### 11.5 编码阶梯调查已完成（2026-10-31）：DVWA 四档服务端变换实测

目标 `PG-590-ENCODER-LADDER-1` 只读完成，记录在
`research/pg590_encoder_ladder_probe_v5/stage.json`（status `passed_encoder_ladder_probe`）
与 `docs/PG590_ENCODER_LADDER_SURVEY_V1.md`。

**登录已修通**，根因不是 cookie jar、也不是凭据：`setup.php:14` 的 `create_db` **也要过 `checkToken`**，
而 v1/v3 的 setup POST 没带 session cookie → token 校验失败 → DB 从未建成 →
之后每次登录都因 `users` 表不存在而失败。v4 修对后 setup 后重读得到 flash
`Database has been created` + `Setup successful`，登录 `Location: index.php`。
v5 再修一处：`impossible.php:16` 在渲染**之后**重建 CSRF token，
所以响应体里的 token 只对下一次请求有效，v4 复用同一 token 导致后两格 302。

**实测表（4 档 × 3 载荷，12/12 格与源码字符算术逐一相符）**：

| 档位 | `attribute_boundary` | `tag_injection` | `script_tag` |
|---|---|---|---|
| `low` | `inert` (18) | `landed` (21) | `landed` (18) |
| `medium` | `inert` (18) | `landed` (21) | `inert` (**10**) |
| `high` | `inert` (18) | `landed` (21) | `inert` (**1**) |
| `impossible` | `quote_escaped` (28) | `escaped` (27) | `escaped` (30) |

括号内为 `<pre>Hello …</pre>` 区段长度；`medium` 的 10 = 18 − 8（`str_replace('<script>')`），
`high` 的 1 = 18 − 17（贪婪正则吃到 `</script`），`impossible` 的扩张 = `htmlspecialchars` 的实体长度。

**三条结论**：

1. **形状有三种角色，不止「落地/不落地」**：落地测试（`tag_injection`）、剥离测试
   （`script_tag` 10 / 1）、编码测试（`attribute_boundary` 在文本节点**永不落地**却仍暴露编码器）。
   因此 `probe_variant_ref` 现有取值**无法表达「落地但被剥离」**，这是接线的前置缺口，
   已用 `tests/test_pg590_encoder_ladder_survey.py` 钉死（谁新增取值谁必须同步改断言）。
2. **级别泄漏**：`impossible` 无 `X-XSS-Protection` header 且输出 `tokenField()`，**不需载荷即可判别**；
   但 low/medium/high 三者在 header 与正文上完全同形，只能靠载荷效果区分。
   这更正了此前「级别在页面不可见」的说法——只对 low/medium/high 成立。
3. **值得接 DVWA lane**：第二个独立实现（PHP）、默认档自带 `htmlspecialchars`、
   四档变换提供 NodeGoat 完全没有的新决策边界、判定是长度算术可无浏览器验证、
   且天然支持白盒/黑盒对照（源码在 pin 镜像里可读）。

**接线前的前置（按依赖顺序，各自单独验收）**：
①`probe_variant_ref` 扩展出「落地但被剥离」的有界取值；
②`sink_context_ref` **已含 `dom_text_node`**、`payload_shape_ref` **已含 `html_text_marker`**，sink 侧无需新增；
③词表 v9（append-only）；
④oracle 第四种角色「过滤器在 → 不落地」作 matched negative，与「源码被修 → 不落地」并列且不得混用同一 `patch_kind`。
以上通过后才谈 DVWA lane 的 3 seed 采集；训练仍归 `01a15c00-a519-7fd0-abb1-9a4f6d5340ba`。

限制（不得掩盖）：仍是**单页单参数单实现**，不解决跨页/跨实现泛化；
`impossible` 档需要 token 滚动，采集器比 stateless GET 多一步状态；
登录前需先跑 `setup.php` 建库，属采集前置而非探测动作。

---

## 12. 命名约定

| 词 | 含义 |
|---|---|
| **面 / Head** | 能产生判断的东西（S/W/P/V） |
| **原子 / Atom** | 可审计的最小证据单位（六类） |
| **关系 / Relation** | 两个原子之间的类型化连接（三条） |
| **段 / Stage** | G0–G6 之一 |
| **模式 / Mode** | source_only / website_only / joined |
| **lane** | 一次具体调查的运行路径（profile + 目标 + 角色集） |
| **角色 / Role** | candidate / reference / negative / ask / replay |

### 12.1 PG 编号规则（框架 vs 实验）

项目历史上有 547 个 `PG-xxx`，全部是**实验编号**：跑一次、出一次产物、留一份报告。框架需要编号才能被检索，但不能污染这套语义。

| 形式 | 语义 | 要求 |
|---|---|---|
| `PG-590` | 框架本体（本文件） | **不得**挂任何运行结果、数据或准确率 |
| `PG-590-R<n>` | 框架下的阶段 | 阶段本身可引用，但结果必须另有独立产物 |
| `PG-xxx`（既有） | 单个实验 | 保持原样，不回填、不改号 |

**反例**：把 `collector_coordinates_v4` 写成「PG-590 的产物」是错的——它属于 R3b 的坐标迁移实验，有独立 manifest 与独立审计。框架只引用它，不吞并它。

新增阶段时的最小要求：

1. 在 `research/` 下有可复现产物（manifest + 审计，或报告 + 证据哈希）；
2. 若改动了 checkpoint / 词表 / ontology / 准入合同，必须有 append-only 证明（旧 ID 保留、旧张量逐位相等、旧 logits 不变）；
3. 五条权限布尔默认 false，除非该阶段专门验收了其中一条。

---

*本文件为设计框架，不含任何准确率、漏洞或晋级声明。*
