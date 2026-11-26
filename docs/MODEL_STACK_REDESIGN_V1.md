# 模型栈重新设计 V1：把白盒逻辑对模型接回主线

日期：2026-10-30（Asia/Shanghai）
状态：`design_accepted_incremental`；R0 已落地，R1–R5 未完成。
权威目标仍为 `docs/AI_SECURITY_DESKTOP_GOAL_V2.md`，本文只重排模型层，不降低任何硬门。

---

## 1. 先回答“我的模型为什么没接入”

你的白盒投入**没有丢，也没有被删除**：

| 资产 | 路径 | 状态 |
|---|---|---|
| PG-584/586/588 匿名逻辑对模型（`LogicPairModelV5`，schema `pg588-logic-pairs-v5-zero-oracle`） | `research/pg588_checkpoint_final.pt` | 存在，pin `3c7137dd…17adb6` 匹配 |
| 匿名 CPG 投影（CFG/DFG/CALL/PARAM_IN/RETURN/CONTROL_TRUE/CONTROL_FALSE/CONTRACT/AST_PARENT） | `app/anonymous_logic_projection.py` | 在用 |
| 逻辑对模型定义 | `app/logic_pair_model.py` | 在用 |
| PG-580/581/583 配对挖掘 / 行为依赖 / HRL | `experiments/pg58*`、`artifacts/pg58*` | 保留 |
| PG-6x 评估机制（反事实、特征漏斗、belief regret、轨迹策略、效用排序、oracle 噪声、docker typed oracle、per-action reset） | `experiments/`、`research/pg6*` | 保留 |

它“看起来没接入”是因为三个可验证的工程原因：

### 1.1 命名把它降级成了迁移标签

任务级 preflight 走 `legacy_v1` 配置：

```
app/audit_runtime_contract.py  → profile='legacy_v1' → app/audit_model_worker.py
                                 slot A = pg384-browser-v1
                                 slot B = pg588-v5-single-graph   ← 你的白盒头
```

但回执把它写成 `legacy_v1_cpu_engineering_only`，角色字段里没有任何“白盒逻辑对”语义。于是报告和 UI 都读不出“白盒模型跑过了”。

### 1.2 每页候选路径根本不经过它

产生 `browser_candidate_receipts`、`forward_count` 的是另一条栈：

```
app/browser_source_candidate.py → axis_collector_pilot_v2
                                  slot A = bba-A-collector-coordinates-v2
                                  slot B = bba-B-return-member-v34.2-v1.3
```

两条栈互不组合：白盒头拿不到逐页候选，页面候选也拿不到白盒的 CFG/DFG/guard 证据。

### 1.3 白盒头没有独立准确率证据

白盒头的输出是 advisory（surface/routes + `logic_pair` 分数），`accuracy_evaluated=false`、`finding_authority=false`。它从未在一个 fresh、source/implementation-heldout、candidate/reference/hard-negative/ASK cohort 上被单独评分，所以不能叫 detector。

### 1.4 另一个头（A）被 fail-closed 挡住

实测（真实页面输入，pin `c3b44458…`）：

```
token_count=443  required_window=507  max_length=1024   → 容量够
unknown_token_count=194                                  → 词表不够
untrained_embedding_rows=11898  optimizer_steps_for_new_rows=0
forward_allowed=false   blocked_reasons=['out_of_vocabulary']
```

194 个未知类型全部来自**检查点冻结之后**新增的轴：`browser_http_history_*`、`browser_action_history_*`、`http_event_*`、`javascript_surface_field_*`、`runtime_schema=web_observation_v2`。

而且 `research/` 下**没有任何数据集包含 `browser_http_history` 轴**（只有 ontology/schema/vocabulary 清单命中），所以无法就地重训——这是数据缺口，不是算力缺口。

**结论**：不是“模型没接”，而是（a）白盒头被命名为 legacy 且只跑任务级一次、（b）页面候选栈用了另一个 B、（c）A 头的输入契约漂移且缺少可训练的当前契约数据、（d）四头都没有独立准确率。

---

## 2. 重新设计：三个命名头 + 一个路由 + 一份回执

把“新”“老”合并不是把两个 checkpoint 塞进同一个 forward，而是**在同一任务、同一证据契约下并联命名头**。

### 2.1 三个头

| 头 | 角色 | 家族 | 主用途 | 输入 |
|---|---|---|---|---|
| **W** | `whitebox_logic_pair` | PG-584/586/588 | 源码独立 / 联合调查的**主白盒判定头** | 匿名 CPG（9 类 typed relation）+ guard / business / library contract |
| **P** | `page_observation` | collector coordinates | 网站独立的页面/HTTP 观测头 | 整页 successor input（七轴 + HTTP/action history） |
| **V** | `value_selection` | return/member v34.2 | W 的**细化头**：只绑定 returned-call → member-read → write | 与 W 同图，仅在存在 selected value path 时激活 |

关键约束（沿用既有教训）：
- V 在没有 selected value path 时必须**精确零残余**（v34.1 的全局池化 fallback 造成过回归）。
- P 词表不匹配时必须 `forward_allowed=false`，不得降级为 UNK 前向。
- W 不得因为“图里没有 sink”就输出 safe/negative；只能 `no_effect_observed + incomplete`。

### 2.2 路由

| lane | 期望头 | 缺证据时 |
|---|---|---|
| `source_only` | W、V | 缺源码/版本绑定 → ASK |
| `website_only` | P | 缺页面捕获/HTTP 观测 → ASK |
| `joined` | W、P、V | 缺部署/路由绑定 → 只出坐标候选，不出因果 |

路由是**计划**不是观测：某头没跑就写 `not_run`，不得用另一头的结果冒充（例如用 legacy A/B 的工程前向冒充 P 的真实前向）。

### 2.3 统一回执

每条头回执只允许：

```
head_role, model_id, checkpoint_sha256, input_sha256,
forward_count, advisory_score, limits{advisory_only, accuracy_evaluated,
promotion_allowed, finding_authority, execution_authority}
```

- 永远没有 finding authority；
- 不同头的回执必须绑定同一个 `task_id` / `capture_id` / `base_revision`；
- 报告按 `head_role` 分列，不再出现“legacy_v1_cpu_engineering_only”这种既非角色又非版本的标签。

---

## 3. 迁移阶段与验收门

| 阶段 | 内容 | 退出条件（必须可复核） |
|---|---|---|
| **R0**（本轮完成） | 新增 `app/audit_model_registry.py` + 契约测试；四头 pin 校验 | 7 tests passed；四头 `present=true`、`pin_ok=true` |
| R1 | `legacy_v1` 回执新增 `head_role=whitebox_logic_pair`，保留 `legacy_v1` 兼容别名 | 既有回执消费方（store/报告/UI/测试）全部兼容 |
| R2 | 页面捕获后并联 W：同一 capture 的 script 建匿名 CPG，跑 W 一次，产出独立头回执；V 仍按 value path 条件激活 | 两条回执同 task/capture 绑定，互不覆盖；W 无 value path 时不出残余 |
| R3 | P 头重训：先补采含 `browser_http_history` 的 admitted TRAIN（源/实现留出），再训练新增 embedding 行 | `unknown_token_count=0`、`forward_allowed=true`、旧行为不退化 |
| R4 | 独立准确率：每头各自的 fresh、source/implementation-heldout、candidate/reference/hard-negative/ASK cohort | 每头单独 precision/recall/FPR/coverage，worst-seed 口径 |
| R5 | 报告/UI：能力面板按 `head_role` 展示真实 forward 与未评估状态 | 面板不再用“legacy”描述白盒头；无头结果不得显示为已评估 |

R3 之前不得声称“A 已接入”；R4 之前不得声称任何头的准确率。

---

## 4. 明确不做的事

1. 不放宽 `forward_allowed` 去让 A 硬跑（那会把 194 个未知 token 静默编码）。
2. 不把白盒头改个名字就宣称检测能力。
3. 不用 legacy 工程前向冒充页面候选前向。
4. 不在没有独立 cohort 前晋级、写长期记忆或扩 payload catalog。
5. 不删除 PG-580/581/583/6x 的旧资产；它们是评估机制来源，只做适配。

---

## 5. 本轮落地物

- `app/audit_model_registry.py`：四头声明式注册表（角色、家族、checkpoint、pin、worker、输入契约、上限）+ `verify_heads()` + `describe()`（不含路径/权重，可安全给 UI）。
- `tests/test_audit_model_registry.py`：7 项契约测试，包含“白盒头必须是 PG588 且不得被描述成 legacy”“注册表 pin 必须与 `audit_model_worker.py` 一致”“任何头都不得声明 finding/execution 权限”。
- 实测 pin 校验：

```
pg384-browser-v1                 present=True pin_ok=True  589728980 bytes  role=page_observation
pg588-v5-single-graph            present=True pin_ok=True   30980839 bytes  role=whitebox_logic_pair
bba-A-collector-coordinates-v2   present=True pin_ok=True  627760890 bytes  role=page_observation
bba-B-return-member-v34.2-v1.3   present=True pin_ok=True   58864333 bytes  role=value_selection
```

---

## 6. 下一步（按优先级）

1. **R1**：给 `legacy_v1` 回执加 `head_role`，让白盒头在报告里以正确角色出现（低风险、立刻可见）。
2. **R2（已完成）**：并联 W 头到页面候选路径，白盒 CFG/DFG + guard 与「逐页观测」在同一任务中同时可见。
   实现：`app/audit_whitebox_head_worker.py`（独立 CPU 子进程、pin 校验、逐脚本匿名 CPG 前向、白名单失败码）
   + `app/audit_whitebox_head.py`（不抛异常的包装，失败写 `status=unavailable`）
   + `app/browser_source_candidate.run_for_task` 附加 `whitebox_head` 到候选回执（不改 Model B 字段、不改签名流程）
   + `desktop/task-report-export.cjs` 与 `desktop/task-plan-presentation.js` 的独立展示行/卡。
   证据：真实双头端到端（真 store + 真 Model B forward + 真 W forward + 签名回执被接受 + 报告含 `whitebox_head`）通过；
   W 头真实前向 3/3、`head_role=whitebox_logic_pair`、`accuracy_evaluated=false`、`finding_authority=false`。
   边界：W 的分数未校准；脚本被拒绝或头不可用时只记录 `unavailable`/`input_rejected`，绝不推断「无漏洞」。
3. **R3 数据**：用已授权的本地 disposable fixture 采集含 `browser_http_history` 的 admitted TRAIN，再重训 P 头。
4. **R4**：按头独立评分。
