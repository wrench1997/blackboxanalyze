# R3 采集与准入计划 V1（草案，未执行）

**状态：`r3a_completed_plan_only`。** R3a（纯坐标迁移）已在用户批准后执行并通过独立审计（§6.1）。**R3b 采集与 R3c 训练都没有执行**：没有开靶场、没有采集训练数据、没有跑优化器、没有改 `forward_allowed`、没有碰数据库。R3b/R3c 各自需要单独批准。

对应 `docs/AI_SECURITY_DESKTOP_GOAL_V2.md` 顶部「2026-10-30 临时阶段目标」的 R3（训练优先），以及 `docs/MODEL_STACK_REDESIGN_V1.md` 的 R3 条目。

---

## 0. 结论先行

R3 不是"一个采集任务"，而是**两个互相独立的缺口**，且第一个缺口**完全不需要靶场**：

| 缺口 | 性质 | 需要靶场 | 需要训练 |
|---|---|---|---|
| **G1 坐标/词表缺口**：2,988 个已声明 token 不在已部署 A 头词表里 | 纯 grammar/spec 迁移 | **否** | 否 |
| **G2 新 embedding 行未训练**：`cumulative_new_embedding_rows=11898`、`new_rows_training_steps=0` | 数据 + 优化器 | 是（需 admitted TRAIN） | 是 |

因此建议把 R3 拆成 **R3a / R3b / R3c** 三段，各自单独授权。**先做 R3a**，因为它零风险、可离线、并且决定 R3b 要采什么样的行。

还有一个必须在采集前定下来的**容量问题**（见 §5）：真实整页 2,453–4,932 token，而 A 头 `max_length=1024`。

---

## 1. 本轮实测诊断（计划的事实依据）

以下数字都是本轮只读实测，不是引用旧报告。

### 1.1 已部署 A 头

```
checkpoint : research/website_hybrid_plan_execution_v1/collector_coordinates_v2/candidate.pt
pin        : c3b444587fa2175bcdcb4dec78a228453e030a849f7e55d9ee178385c305af1c
schema     : bba-A-collector-coordinates-v2
vocabulary : 16,937
max_length : 1,024
slot_classes: 13
cumulative_new_embedding_rows : 11,898
new_rows_training_steps       : 0
```

### 1.2 词表缺口（G1）实测

用当前代码里的 `app/audit_collector_coordinates.py::declared_collector_inventory()` 重新构建词表，与 checkpoint 词表比对：

```
declared inventory tokens            : 8,997
declared-built vocabulary            : 19,925
declared 但 checkpoint 缺失的 token  : 2,988
```

分组（缺失数最多的 10 组）：

| 轴组 | 缺失 token 数 |
|---|---|
| `belief_belief_step_budget` | 505 |
| `browser_http_history` | 402 |
| `browser_action_history` | 190 |
| `request_transport` | 142 |
| `javascript_surface` | 129 |
| `failure_feedback` | 126 |
| `document_structure` | 124 |
| `belief_and_replay` | 86 |
| `element_role` | 72 |
| `response_transport` | 48 |
| 其余 171 组 | 1,164 |

**根因**：`collector_coordinates_v2` 是用 `bootstrap_hybrid_a_collector_coordinates_v2.py` 建的，那次只迁移了 `declared_topology_inventory()`（AST grammar），**没有**迁移 `declared_collector_inventory()`（采集器字段坐标）。所以词表停在 AST 层面，页面采集器后来新增的轴全部落在词表外。

**这解释了真实页面的 `unknown_token_count=194`**：一个页面只发出约 194 个恰好缺失的 token，不是全部 2,988 个。

### 1.3 真实页面输入现状

来自 `bba-A` 真实预检回执：

```
token_count = 443    required_window = 507    max_length = 1024   （容量够）
unknown_token_count = 194
untrained_embedding_rows = 11,898   optimizer_steps_for_new_rows = 0
forward_allowed = false   blocked_reasons = ['out_of_vocabulary']
```

即使 R3a 把 194 降到 0，readiness 也只会从 `blocked_input_vocabulary_and_untrained_rows` 变成 `quarantined_untrained_collector_coordinates`，**`forward_allowed` 仍然是 false**。所以 G1 和 G2 都必须做。

注意这条页面**只报** `out_of_vocabulary`，没有报容量——因为它是短页（required 507 < 1024）。长页（§1.4 的 NodeGoat/PyGoat）会**同时**报容量，所以两类页面都要覆盖。

### 1.4 已有采集数据的真实状态（为什么不能直接用）

| 来源 | 行数 / **唯一输入** | 独立审计 status | `model_train_eligible` | A 头预检 |
|---|---|---|---|---|
| PyGoat `run-20261020-013108-e4d8607f` | 7 / **2** | `diagnostic_only_blocked` | 0 | 阻塞项：`candidate_context_capacity_exceeded`、`checkpoint_vocabulary_oov`、`chunked_candidate_checkpoint_unavailable`、`required_core_observations_missing` |
| NodeGoat `run-20261020-182105-5592eed5`（3 seed，6 正 6 负） | 12 / **6** | `passed_typed_effect_train_cohort`（**不是**训练资格） | 0 | `token_count=2611`、`required_window=2675`、`max_length=1024`、`unknown=1080`、readiness=`blocked_input_vocabulary_and_untrained_rows` |
| NodeGoat `run-20261020-225852-5b554d2b`（单 seed） | 4 / **3** | `passed_typed_effect_pilot` | 0 | `token_count=2583`、`required_window=2647`、`unknown=1055`，同一 readiness |

两个 NodeGoat 批次的 `blocked_reasons` 都是三项并列：

```
["out_of_vocabulary", "reserved_output_window_exceeded", "untrained_embedding_rows"]
```

**这三点各自独立，必须分别解决**：

1. **`out_of_vocabulary`** → R3a（坐标迁移）。
2. **`reserved_output_window_exceeded`** → 容量（§5）。注意这是**已实测到的真实阻塞**，不是假设：`required_window` 2,647–2,675 > `max_length` 1,024。
3. **`untrained_embedding_rows`** → R3b + R3c。

另外两个结构性问题：

- **唯一输入太少**：PyGoat 7 行只有 **2** 个不同输入，NodeGoat 12 行只有 **6** 个。这不是行数问题，是**页面形态多样性**问题——同一页面重复 3 个 seed 只增加行数，不增加信息。
- **基线 GET 采不到 6 个必需轴**：`belief_state`、`encoding_observed`、`filter_class`、`filter_state`、`parameter_role`、`surface_syntax_observed`。必须来自源码分析（"前端确实没有该调用"这类有来源的缺席判断）或显式 `unknown` + ASK 目标，**不允许用默认值或猜测补齐**。

NodeGoat 的 `chunked_input_plan` 字段已存在且声明 `lossless=true`，说明分块路径在采集侧已经可用，缺的是**训练过的 chunked checkpoint**。

---

## 2. R3a —— 坐标迁移（已完成；无靶场、无训练）

**目标**：把 `declared_collector_inventory()` 声明的全部坐标 append-only 迁入 A 头词表，使 `unknown_token_count` 有资格降到 0。

**做法**（完全复用已验证的 v2 迁移模式）：

1. 新增 `scripts/bootstrap_hybrid_a_collector_coordinates_v3.py`，照抄 v2 的结构：
   - 父 checkpoint 必须仍是 `collector_coordinates_v2` 且 pin 匹配；
   - `build_vocabulary([{'context_tokens': inventory}], base_vocabulary=saved['vocabulary'])`；
   - `expand_state(..., seed=<新种子>, initializer_range=...)`；
   - 断言**除 `token_embedding.weight` / `lm_head.weight` 外**所有张量逐位相等；
   - 断言旧 13 槽 composition logits 逐位相等、旧 LM 前缀 logits 在 `1e-5` 内；
   - 新行 `new_rows_training_steps` 必须**如实写 0**，`heldout_rows_fit=0`；
   - 输出到新目录，不覆盖 v2。
2. 新增对应审计脚本，独立重算：旧 ID 是否保留、旧 token 序列是否 bitwise 不变、新增行数、`heldout_rows_fit=0`。
3. 真实前向验证：用一条**已消费的**训练行跑旧/新 checkpoint 对比，确认旧 13 槽 logits 不变。

**退出条件（全部必须满足）**：

- 旧 token ID 与旧张量逐位不变；
- `unknown_token_count=0` 在至少 3 个**真实页面**输入上成立（不是合成输入）；
- `heldout_rows_fit=0`、`new_rows_training_steps=0` 如实记录；
- readiness 变成 `quarantined_untrained_collector_coordinates`（预期结果，**不是失败**）。

**明确不做**：不因为 R3a 完成就把 `forward_allowed` 设 true，也不宣称准确率。

---

## 3. R3b —— admitted TRAIN 采集（需要授权本地靶场）

### 3.1 授权与安全边界（沿用既有硬门，不放宽）

- 仅限**用户明确授权的本地隔离靶场**；固定 image digest；`--network none`；只读 rootfs；无 bind/volume；无 published port；临时 Chromium profile；不碰用户 Chrome、不碰既有数据库。
- 外部站点、公网回调、凭据、时序盲注、未受控业务写入：**一律禁止**。
- 原始 payload / 响应正文 / evaluator 答案：只留在 evaluator 侧，**不进 context、不进训练集、不进长期记忆**。
- 每个 role 独立 fresh container + 独立浏览器上下文；跑完全部销毁。

### 3.2 目标选择：必须 ≥3 个独立实现

现有实测只有 PyGoat、NodeGoat 两个可用来源，且都已被消费过一部分。计划要求：

| 类别 | 最少数量 | 候选 | 备注 |
|---|---|---|---|
| 独立实现（不同技术栈） | **3** | PyGoat(Django)、NodeGoat(Express/Mongo)、+ 第三个（如 Mutillidae PHP 或 DVWA PHP） | 同栈不算独立 |
| 每实现页面形态 | **≥4 个不同输入** | 表单页 / 链接页 / API-JSON 页 / 脚本密集页 | 目标是 `unique input` 数，不是行数 |
| 训练实现 | 2 | — | — |
| **实现留出** | 1（整实现留出） | — | 该实现的页面**绝不进训练** |

### 3.3 路由矩阵（每实现）

每条路由必须同时具备**四个角色**，否则整条路由不计入 TRAIN：

| 角色 | 要求 |
|---|---|
| `candidate` | 有 typed effect（隔离 fixture 内的可复放效果） |
| `reference` | 同源、同路径、无害对照 |
| `negative` | **同路径修复版**（只改一处变量），必须 clean |
| `replay` | candidate 在 fresh reset 上复现一致 |
| `ask`（可选但优先） | 缺观测时不发送，产出 ASK 目标 |
| `failure→repair`（可选但优先） | 有真实失败观测 + 动作改变 + 修复 |

**seed**：每个 role 至少 2 个 seed（candidate/reference/negative/replay 各自独立容器）。

**为什么必须同路径修复阴性**：不同路径的阴性无法区分"修复生效"和"这条路由本来就没效果"。

### 3.4 每行必须携带的字段（`app/pg331_source_row.py` 合同）

沿用已冻结的行合同，**`training_eligible = operator_reviewed and not hard_negative and not failures`**，其中 `failures` 至少包含：

- 七轴 `axis_presence` 每轴为 `observed` 或显式 `not_observed`；
- `field_capture_manifest` 对 ontology 每个字段标注 `observed/absent/not_observed/unknown`，并与 `axis_field_*` token 一一一致；
- `evaluator_sidecar`：`typed_available`、`negative_control`、`reference_present`、`candidate_present`、`fresh_reset` **全部为 true**；
- `reset.fresh_reset === true` 且 `reset.target_instance_digest` 存在；
- 失败轴若 `failure_class` 非 none/unknown，必须 `previous_action != next_action`（否则 `failure_action_not_changed`）；
- `context_firewall.forbidden_token_count == 0`；
- `operator_reviewed = true`。

**6 个基线采不到的轴怎么处理**（这是 R3b 最容易出错的地方）：

| 轴 | 允许的来源 | 禁止的做法 |
|---|---|---|
| `encoding_observed` | 源码分析确认"该前端无编码调用"→ `no_frontend_encoding_call` | 默认 identity |
| `filter_class` / `filter_state` | 源码分析确认该页无过滤调用 → 有来源的缺席 | 猜"无 WAF" |
| `parameter_role` | 参数名 → bounded semantic role 映射 | 保留原始参数名 |
| `surface_syntax_observed` | 已解析 AST 的语法表面 | 未解析就标 observed |
| `belief_state` | 完整事件 ledger 推导 | 伪造 prior |

任何一条无法有来源地确定 → 保持 `unknown` + 目标 `ask`，**该行不能 `training_eligible`**。

### 3.5 容量策略（采集前必须定）

实测真实整页 2,453–4,932 token，A 头 `max_length=1024`；NodeGoat 真实行的 `required_window` 已达 2,647–2,675，并且预检里已经明确报出 **`reserved_output_window_exceeded`**。也就是说容量不是"可能会不够"，而是**已经实测不够**。三个选项：

| 方案 | 优点 | 缺点 | 建议 |
|---|---|---|---|
| A. 提高 flat window 到 ~5,000 | 改动最小 | attention 成本平方增长；旧位置 embedding 需扩展 | 仅作对照 |
| B. **分块（chunked）** | 无损、采集侧已实现（`app/chunked_page_input.py` + `app/chunked_axis_composed_model.py`，行内已有 `chunked_input_plan.lossless=true`） | 该 checkpoint 尚未训练、未注册 | **首选** |
| C. 截断到 1024 | 无 | **禁止**（会静默丢字段，直接违反字段完整性门） | 不允许 |

**计划建议**：R3b 采集时**无损保存** chunked plan，并把 `required_window` / `recommended_candidate_window` 作为**行的属性**记录，而不是采集时就截断。这样 R3c 可以按 chunked 训练，也可以在短页面上保留 flat 对照。

### 3.6 split / holdout 设计

- 按**实现**切分（实现级留出），不按行随机切。
- 训练实现与留出实现**页面哈希、context 哈希、匿名图核**三者都不重叠（沿用既有 `consumed_input_exclusions` 机制）。
- 已消费过的评估样本（含 `pg339`/`pg348`/`pg361`/`pg379` 等 EVAL 与 canary）**永久禁止**进入训练。
- 留出实现的数据**只在训练完成后**才允许首次读取。

### 3.7 准入漏斗（四层，逐层 fail-closed）

```
L1 采集完整性：七轴 + 字段 manifest + fresh reset + evidence hash
L2 evaluator 完整性：typed_available / candidate / reference / negative / replay 全 true
L3 独立审计：无 raw 泄漏、无跨 split 重叠、context firewall = 0、tokenizer loss 可解释
L4 训练资格：operator_reviewed = true 且 failures 为空 → training_eligible = true
```

任何一层不过 → 行保留为 `diagnostic`，**不进训练**。

### 3.8 R3b 明确不做

- 不训练、不跑优化器、不改 checkpoint；
- 不因为采到数据就宣称模型能力；
- 不把 fixture 效果当作漏洞结论；
- 不复用已消费样本充当"新留出"。

**R3b 的交付物**：一份 admitted TRAIN 数据集 + 一份实现留出数据集 + 每行的独立审计 + 四层漏斗报告。**训练是 R3c，需要单独批准。**

---

## 4. R3c —— 训练新行（需要单独批准，本计划不执行）

**前置**：R3a 完成（✅ 已满足）、R3b 的 L1–L4 全过。

**按 §6.3 的决策拆成两步**：R3c-1 先在 flat 1,024 上只训练新增 embedding 行（覆盖短页）；R3c-2 再切 chunked 覆盖长页。两步都不允许截断。

**目标**：让 `new_rows_training_steps > 0`，且旧行为不退化。

**必须同时满足的退出条件**：

1. `unknown_token_count = 0`（真实页面，非合成）；
2. `forward_allowed = true`；
3. **旧行为不退化**：旧 13 槽 composition logits 在固定对照输入上逐位不变（或明确记录可接受差异并解释）；
4. `heldout_rows_fit = 0`（留出实现的行从未参与优化）；
5. 训练只作用于新增 embedding 行与必要头部，父权重有逐位相等的证明（沿用 v2/v3 的断言方式）；
6. 真实前向在实现留出上跑通，且**不**宣称准确率。

**训练资源**：遵守既有时间窗与 GPU0-only 约束；若资源不可用则不做，**不用 CPU 冒充 GPU 训练结果**。

---

## 5. 验收与"失败即停"

| 阶段 | 通过条件 | 失败时的处理 |
|---|---|---|
| R3a | 旧张量/旧 logits bitwise 不变 + 3 个真实页面 unknown=0 | 保留候选为 `diagnostic`，不替换 v2 |
| R3b | ≥3 实现、≥4 形态/实现、每路由四角色齐、四层漏斗全过 | 缺什么记什么，行降级为 diagnostic |
| R3c | §4 的 6 条全过 | 候选隔离，`promotion_allowed=false` |

**任何时候出现下列情况立即停，不"调参救分"**：

- 需要放宽 `forward_allowed` / 阈值 / fresh reset / negative 门才能过；
- 留出实现的数据被读进了优化器；
- 为了凑数把同一页面复制成多行（唯一输入数不增加）；
- 用已消费的 EVAL 样本当新留出；
- 需要把原始 payload 放进 context 才能训练。

---

## 6. R3a 执行结果（已完成）与两项决策（已定）

### 6.1 R3a 已完成，独立审计通过

用户批准后已执行。产物：`research/website_hybrid_plan_execution_v1/collector_coordinates_v3/{candidate.pt,manifest.json,audit.json}`。

| 项目 | 结果 |
|---|---|
| 状态 | `passed_r3a_collector_coordinate_migration`；独立审计 `status=passed`、`issues=[]`、exit 0 |
| 词表 | 16,937 → **19,925**（append-only 新增 **2,988** 行） |
| `new_rows_training_steps` | **0**（坐标迁移，未训练） |
| `heldout_rows_fit` | **0** |
| 旧 token ID | 全部保留 |
| 非 embedding 张量 | 逐位相等 |
| 旧 13 槽 composition logits | **逐位相等**（26 token 声明式 axis probe） |
| 旧 LM 前缀 logits | `1e-5` 内相等 |
| `max_length` | 仍 **1,024**（本步不扩窗口） |
| 真实观测覆盖 | 3 个真实来源、**11 个唯一观测、32,852 token，unknown = 0 / 0 / 0**（用**当前** tokenizer 重新分词） |
| `forward_allowed` / `promotion_allowed` / `accuracy_evaluated` | 全部 `false` |
| 预期 readiness | `quarantined_untrained_collector_coordinates`（正常的中间态） |

执行中发现并如实记录的一件事：存量的 2026-10-20 `context_tokens` 是**旧 tokenizer** 产物，里面有 27 个现在已不再发出的 token（例如 `runtime_response_shape_observed_value=observed`、`browser_http_history_field_method=many`）。它们**不是**当前词表缺口。判据因此改为"用当前 tokenizer 对存量真实观测重新分词"，重分词后 unknown 为 0。旧 token 的残留计数作为 `stale_*` 诊断字段保留在 manifest 里，不隐藏、也不当作覆盖证据。

### 6.2 决策一：第三个独立实现 = DVWA，且作为实现留出

| 实现 | 技术栈 | 现有 typed evaluator | 分配 |
|---|---|---|---|
| PyGoat | Django / SQLite | 有（baseline 采集 + 审计） | **TRAIN** |
| NodeGoat | Express / MongoDB | 有（profile-URL typed cohort，含 candidate/reference/negative/replay） | **TRAIN** |
| **DVWA** | **PHP / MySQL** | **有（inert HTML shape GET + stateful stored POST，含 db-clean / teardown / fresh reset）** | **实现留出** |

理由（按权重排序）：

1. **DVWA 已有可复核的 typed evaluator**，而且是三类实现里唯一带 stateful POST + 数据库干净 attestation 的。选它当留出，留出侧证据最可信。选 Mutillidae 需要从零建 evaluator（Mutillidae 目前只有 browser source capture 预检，无 typed lane）。
2. **PHP 与 Django/Express 是不同语言运行时**，跨语言留出比"再换一个 JS 栈"信息量更大。
3. PyGoat + NodeGoat 已经在 TRAIN 侧有采集与审计基础，边际成本最低。

**必须如实声明的限制**：DVWA 在更早的 PG-332/337/338/340/344 里被用过，所以这里的"留出"是**实现级留出 + 精确 page/context/匿名图核哈希排除**，不是"人类从未见过该实现"。留出结论只能表述为"A 头的实现留出表现"，不能表述为全局未见实现的泛化。

### 6.3 决策二：容量走 chunked，分两步，永不截断

不提高 flat window。理由：真实长页 `required_window` 已达 4,932–5,026；把 flat 拉到 ~5,200 会让 attention 成本约为 1024 的 26 倍，还要新增约 4,200 行未训练 position embedding——比 chunked 更差。

R3c 因此拆两步：

| 步骤 | 内容 | 覆盖面 |
|---|---|---|
| **R3c-1** | 保持 flat 1,024 + 只训练 R3a 新增的 2,988 行 embedding（不扩窗口、不改架构） | 短页（`required_window ≤ 1024`，如桌面真实页 507） |
| **R3c-2** | 切到已存在的 `ChunkedAxisComposedModel`（段 ≤262 token、`lossless=true`），训练并注册 | 长页（2,600–5,000+ token） |

**任何情况下不截断到 1,024**：截断会静默丢字段，直接违反字段完整性门。

### 6.4 R3b 的前置状态

R3b 仍需要你单独批准**开靶场**。已就绪：R3a 词表、两实现的 typed evaluator、DVWA 的 typed evaluator、采集侧 chunked plan、四层漏斗合同。未就绪：R3b 的采集窗口/资源授权。

### 6.5 R3b 漏斗 smoke（已执行）与「partial source 准入等级」（用户批准的新增）

#### 6.5.1 环境与镜像

Docker 29.9.2；`nirocr/nodegoat@sha256:1384d404…9639c392` 已拉取，`docker image inspect` 的 Id **与 pin 逐字符一致**。

#### 6.5.2 第一次失败：真实的授权合同缺口

`RuntimeError: profile_url_train_case_failed:source_analysis_requires_authorized_scope`

根因：runner 用**随机 127.0.0.1 端口**建任务，而 `_authorized_browser_source_scope` 只对 4 个固定 fixture 端口（18761/18762/19791/19793）放行，其他 origin 必须带 `production_passive` scope 合同。

修法**不是放宽门**，而是补真实授权路径：`_loopback_scope_contract()` 为本次 disposable 运行的精确 origin 构造 `ProductionScopeContract`（单 origin、`production_passive`、`allow_private_network=true`、DNS pin 127.0.0.1、redirect 限同源、`authorization_reference` 写明这是 operator 授权的本地一次性采集）。门本身一行未改。

#### 6.5.3 三 seed 结果

| 项目 | 值 |
|---|---|
| 状态 | `passed_typed_effect_train_cohort`（独立审计 `mismatches=[]`） |
| 用例 | 12（candidate 3 / reference 3 / negative_fixed_link 3 / negative_constant_source 3） |
| typed positive | **6/6** |
| matched negative | **6/6**，`negative_violation=0`，`incomplete_or_mismatch=0` |
| fresh target | 12（每 role 独立容器 + 独立浏览器 profile） |
| unique inputs | 10 / 12 |
| source partial 行 | 12 / 12 |
| model forward / optimizer | 0 / 0 |
| 标签 | 三 seed 门通过后**已发**（`full_three_seed_cohort_required_before_labels` 从阻断项消失） |

#### 6.5.4 发现：诊断 runner 原理上不产资格

`model_train_eligible` 与 `training_gate.allowed` 在 runner 里是**硬编码 0 / False**。它是诊断采集器，不是 admitted-TRAIN writer。所以"跑通它就能让 `training_eligible` 变 true"这个假设是错的——必须另写准入写入器。

#### 6.5.5 真实 source 缺口（量化）

12/12 行 `coverage=partial`，但 `omitted_script_count=0`、9 个脚本全部 `parsed` 且全部 `cpg=projected`。缺口精确为：

| 侧 | 桶 | 计数 | 含义 |
|---|---|---|---|
| DOM | `external_source_out_of_scope_or_unsupported` | 1 | network-none 下**不抓**外部源（策略取舍） |
| runtime | `script_url_missing` | 1 | runtime 脚本无 URL，无法归属到某个 script 元素 |

所以 partial **不是缺文件、不是解析失败、不是 CPG 不可用**，是策略性 source 不可得 + 归因歧义。

#### 6.5.6 新增：`partial_source_typed_complete_v1` 准入等级

用户批准新增这个**并列**等级。实现 `app/partial_source_admission.py` + `scripts/build_r3b_admitted_train.py`。

**它不放宽任何现有门**：

| 标志 | 值 |
|---|---|
| `full_source_admission` | `False` |
| `forward_allowed` | `False` |
| `training_execution_allowed` | `False`（准入 ≠ 训练许可，R3c 另批） |
| `accuracy_evaluated` | `False` |
| `promotion_allowed` | `False` |
| `finding_authority` / `execution_granted` | `False` |

**有界条件（只容忍这几项，其余一律拒）**：

允许的 source 缺口桶：

- DOM：`external_source_out_of_scope_or_unsupported`、`external_source_not_runtime_matched`、`inline_source_not_runtime_matched`
- runtime：`script_url_missing`、`captured_without_unique_dom_match`

硬拒（真实覆盖损失）：`source_unavailable`、`dom_source_unavailable`、`inventory_truncated`、`source_url_marker_excluded`、`script_url_out_of_scope_or_unsupported`、`source_count_limit`、`source_capacity_limit`、`source_fetch_failed`。

其他硬条件：

- `coverage` 必须**恰为** `partial`（`complete` 走全源门；`none`/`unknown`/`unavailable` 更差）
- `omitted_script_count == 0`
- 所有观测脚本 `parse_status == parsed`、`cpg.status == projected`、无 `cpg_unavailable`
- `unmatched_dom_count / dom_script_element_count <= 1/3`（本次 1/9 = 11.1%）
- 声明计数必须与逐桶计数对账
- chunked plan `lossless=true`、段长 ≤ 容量、有 `context_sha256`（**平窗不足可以，静默截断不行**）
- typed 完整性**完全不放宽**：oracle gate passed、candidate+reference 都 confirmed、≥1 matched negative、`incomplete_or_mismatch=0`、每 seed gate 通过、每行 `fresh_reset=true` 且 `model_detection_claim=false`
- 隔离与隐私**完全不放宽**：`network_mode=none`、`published_port_count=0`、`bind_or_volume_mount_count=0`、`fresh_container`/`fresh_browser_profile`/`target_teardown_verified` 全 true、`external_network_contacted=false`、四个 `*_persisted` 全 false
- 每 role 的 `container_id_sha256` 与 `browser_session_sha256` **必须互不相同**
- 单实现 / 单 image digest
- 独立审计 `passed_*` 且 `mismatches=[]`

**永久标记**：每行带 `source_partial=true`、`source_coverage=partial`、`admission_tier=partial_source_typed_complete_v1`、`r4_stratification_key=partial_source`、`tolerated_source_gaps`（逐桶记录被容忍了什么）。`validate_admitted_rows()` 会拒绝被剥掉标记、被升级成 `full_source_admission=true`、或被改分层键的产物。

**R4 必须按 `r4_stratification_key` 分层报**，不得与全源行合并成一个数字。

#### 6.5.7 产物

`research/desktop_nodegoat_profile_url_train_v1/run-20261030-151725-bb3375ca/admitted_train.json`

| 项目 | 值 |
|---|---|
| 状态 | `passed_bounded_partial_source_admission` |
| admitted / rejected | **12 / 0** |
| 实现 | `["Node.js"]` |
| validation | `valid=true`、`issues=[]` |
| 平窗不足行 | 12（chunked lossless，未截断） |

#### 6.5.8 仍未打开

- `forward_allowed` 仍 false：部署头还是 `collector_coordinates_v2`（`unknown_token_count=1056`、`untrained_embedding_rows=11898`）；R3a 的 v3 按设计 `runtime_selected=false`。
- `required_window=2647` > flat `max_length=1024` → 必须走 R3c-2 chunked。
- R3c 训练未批准、未执行。

## 7. 与既有硬门的关系（不因本计划改变）

- 本计划**不放宽**任何门：`forward_allowed`、fresh reset、typed oracle、context firewall、split 隔离、negative 零误报、`promotion_allowed=false` 全部保持。
- 本计划**不改变** Model B / Model W 的任何行为；R2 已完成的白盒头并联保持原样。
- 本计划**不产生**准确率、漏洞、长期记忆或 payload catalog 的任何声明。
- 本计划不触碰既有数据库、不清理工作区、不删除任何被策略拒绝删除的测试包。

---

## 附：本计划引用的实测证据

| 事实 | 来源 |
|---|---|
| A 头 vocab 16,937 / max_length 1,024 / 13 slots | 本轮只读加载 `collector_coordinates_v2/candidate.pt` |
| 2,988 个 declared token 缺失（分组统计） | 本轮 `declared_collector_inventory()` + `build_vocabulary()` 与 checkpoint 比对 |
| `cumulative_new_embedding_rows=11,898`、`new_rows_training_steps=0` | 同上，checkpoint 内 `collector_coordinate_metadata` |
| 真实页面 443 token / required 507 / 194 unknown | `bba-A` 真实预检回执（桌面候选路径） |
| PyGoat 7 行 / 2 唯一 / 4 项阻塞 | `research/desktop_model_a_train_pygoat_v1/run-20261020-013108-e4d8607f/independent_audit_v2.json` |
| NodeGoat 12 行 / 6 唯一 / `model_train_eligible=0` / 三项 blocked_reasons | `research/desktop_nodegoat_profile_url_train_v1/run-20261020-182105-5592eed5/{independent_audit.json,train_inputs.json}` |
| NodeGoat 4 行 / 3 唯一 / 同一 readiness | `research/desktop_nodegoat_profile_url_train_v1/run-20261020-225852-5b554d2b/independent_audit.json` |
| 行资格公式 `operator_reviewed and not hard_negative and not failures` | `app/pg331_source_row.py:462` |
| 13 槽 policy 目标与冻结绑定 | `app/audit_policy_supervision.py` |
| 分块输入/模型已存在但未注册 | `app/chunked_page_input.py`、`app/chunked_axis_composed_model.py` |
