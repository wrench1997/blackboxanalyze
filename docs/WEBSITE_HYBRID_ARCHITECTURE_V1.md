# BlackboxAnalyze 网站驱动全自动白盒＋黑盒架构 V1

日期：2026-10-10（Asia/Shanghai）  
设计状态：可实施架构与合同蓝图；不是已部署系统或检测能力证明。

## 0. 目标与架构决策

用户输入网站地址与任务配置，系统自主探索网站，获取页面/请求/代码观测，由 DeepSeek 调度两个检测模型，建立漏洞假设，执行受控验证，根据反馈修复分析路径，生成有来源、有复放记录的报告，并支持修复后复检。

产品入口是网站。此前 `WHITEBOX_PRODUCT_GOAL_V1.md` 仅保留为白盒子系统参考，不再代表整体产品目标。后端源码为增强输入，不是启动网站审计的必填材料。旧 XSS/SQL 模型及 22 项历史 checkpoint 不作为整体交付前置。

首期采用 **模块化单体控制面＋独立执行进程**：复用 FastAPI、PostgreSQL、Chrome MV3、DeepSeek 客户端、CPG 与现有验证适配器；浏览器、源码解析和 PyTorch 推理可在独立 worker 中执行。先不引入微服务集群、多代理竞赛、另一套数据库或新的基础模型架构。

两检测模型先用 Model A/Model B 插槽表示。黑盒动作/行为分析与白盒图推理是建议分工；实际 checkpoint、模型身份、输入兼容及训练来源必须通过注册预检确认，不根据文件名或界面标签自动认定。

## 1. 总体拓扑

```mermaid
flowchart TD
    U[用户：网站、角色、可选源码] --> UI[Web 工作台 / Chrome MV3]
    UI --> API[FastAPI：任务入口与查询]
    API --> JC[任务控制器：状态 / 预算 / checkpoint]
    JC --> DISC[网站探索与观测归一化]
    DISC --> BW[浏览器与 HTTP 执行器]
    DISC --> WB[前端源码 / 可选后端 CPG]
    BW --> TG[统一目标图与来源绑定]
    WB --> TG
    TG --> DS[DeepSeek：计划与下一步选择]
    TG --> MA[Model A：已注册检测能力]
    TG --> MB[Model B：已注册检测能力]
    MA --> HY[假设与 belief 台账]
    MB --> HY
    DS --> HY
    HY --> AV[结构化动作校验与优先级队列]
    AV --> AD[来源绑定的动作适配器]
    AD --> BW
    BW --> EV[独立验证器 / typed oracle]
    EV --> HY
    EV --> ES[证据仓库与审计事件]
    HY --> RG[去重 / 结论门 / 报告生成]
    ES --> RG
    RG --> UI
    UI --> RE[人工复核 / 修复后复检]
    RE --> JC
    JC --> DB[(PostgreSQL：任务、动作、事件、结论)]
    ES --> FS[(本地受控工件：图、截图、证据、模型)]
```

DeepSeek 负责提出计划，任务控制器负责持久化与执行状态，检测模型负责其已声明的推理任务，验证器负责核验观测。模型分数、两模型一致或大模型自然语言结论都不是独立验证证据。

## 2. 现有代码与接入映射

| 现有文件/模块 | 已读取到的职责 | 架构处理 |
|---|---|---|
| `app/deepseek_orchestrator.py` | DeepSeek HTTP 客户端、native/ReAct tool call、内存会话、有限循环 | 保留客户端；新任务控制器接管长期任务、恢复与事件记录；文本 tool-call 兼容分支不直接触发执行 |
| `app/agent_bridge.py` | 工具定义与 dispatcher，CPG/污点/模型检查等入口 | 保留已有 handler；增加受任务上下文约束的 adapter 层，不把任意参数转发作为控制面 |
| `app/local_server.py` | 8861 本地工具桥 | 保留兼容入口；进入统一动作与证据合同，避免旁路 |
| `extension/content.js`、`interceptor.js`、`sidepanel.js`、`manifest.json` | MV3 UI、页面执行/观测和桥接资源 | 扩展是客户端/执行端，不是持久调度中心；侧栏关闭不丢失任务 |
| `app/v601_browser_model.py` | 有 selector/模型加载与推理路径 | 仅作候选接入，注册前验证真实 checkpoint、schema、能力与数据来源 |
| `app/logic_pair_model.py`、PG584/585/586 工件 | 图模型研究与配对评测 | 核对单网站在线输入是否可用；不把需要 fixed/diff/答案字段的训练合同搬到线上 |
| `app/cpg_engine/*`、`app/cpg_diagnostic.py` | 代码解析、图表示、诊断与规则分析 | 输出来源跨度、支持关系、unknown、覆盖与预算；禁止以无命中替代完整安全结论 |
| `app/authorized_target_session.py`、`app/lab_active_probe.py` | 已有目标绑定、受控适配与观测工具 | 包装为明确能力 action adapter；已有本地来源/目标门保留 |
| `app/db/models.py`、`app/db/session.py` | PostgreSQL/SQLAlchemy 数据与研究记录 | 新建网站审计业务表，复用连接与迁移，不把运行任务塞进训练样本表 |
| `app/main.py`、`app/research_ops.py`、`web/infer.*` | FastAPI、研究台与历史结果展示 | 新增任务工作台；研究成绩与本次实时审计独立展示 |

现有 handler 的存在只证明有组件。实际浏览器派发、两模型真实前向、端到端运行与模型能力仍需各自验收。

## 3. 八个核心模块

### 3.1 Task Controller：唯一任务控制面

- 创建任务、固定网站 origin 与角色上下文、生成 task/scan_session ID。
- 保存 scope/policy version、预算、任务配置、已完成动作、下一动作与恢复点。
- 管理 worker lease、取消、挂起、恢复、超时与部分完成。
- 在动作前检查目标、能力、前置观测、预算、依赖和幂等约束。
- 每个任务拥有独立 DeepSeek 会话上下文；进程重启从事件/摘要恢复，不共享全局 conversation_history。

### 3.2 Website Discovery：页面、接口与状态探索

- 读取 DOM/表单/导航，观察 fetch/XHR、请求形状、响应形状、脚本资源和角色状态。
- 首期通过现有 MV3 执行端接入真实浏览器；自动化 worker 是同一接口的另一实现，不另起业务逻辑。
- URL 归一化后保留 query/字段角色、方法、认证上下文与请求形状；去重不丢失业务状态。
- 请求带 session/role ID。不同角色使用隔离的浏览器上下文与凭据引用，不串用 Cookie。
- GET 不是天然无状态变化；页面提交与业务写入由 adapter capability 决定，不由模型推断许可。
- 动态页面、登录失败、限流、无法遍历的页面均计入覆盖/失败分母。

### 3.3 Source Analysis：前端白盒与后端增强

- 网站模式读取浏览器实际获得的前端脚本。脚本版本以内容 hash 和观测时间绑定。
- 源码增强模式接收可选后端快照/仓库/代码包，保存 source revision 与入口映射。
- sourcemap、调用边、动态代码与依赖解析分别记录解析来源和能力缺口。
- CPG 输出匿名 AST/CFG/DFG/CALL 等实际建模的图事实；原始坐标存证据侧。
- 单网站推理不要求用户提供修复版本、漏洞答案或 CVE 名称。若旧模型需要这些输入，则注册为不支持在线任务的研究能力，而不是填补虚构输入。
- 没有后端源码时报告 backend_source=not_provided，不推断后端已完成白盒审计。

### 3.4 Target Graph：白盒与黑盒的汇合点

节点包括 Page、Form、Endpoint、ParameterRole、Script、Function、SourceSpan、RoleContext、Hypothesis 和 EvidenceRef。

关系包括 NAVIGATES_TO、SUBMITS_TO、OBSERVED_REQUEST、LOADS_SCRIPT、CALLS、DATA_FLOW、GUARDS、HANDLED_BY、SUPPORTS/REFUTES。

每条关系都有来源和 binding_strength：

1. observed：由一次实际观测绑定，例如页面动作导致请求；
2. source_attested：由固定源码/路由配置及 hash 绑定；
3. inferred：仅为推断候选，待进一步观测。

只凭相似名称不生成可靠 HANDLED_BY；跨 origin、脚本版本、角色、源码 revision 和任务状态不混合证据。扫描中源码/资源版本变化会使相关绑定失效并触发重采集。

首期目标图以关系表/JSONB 实现，暂不增加图数据库。

### 3.5 Detector Runtime：统一双模型接入

每个模型注册：model_id、role、checkpoint hash、architecture/config hash、input_schema、output_schema、projector hash、vocabulary hash、支持任务、device、可用状态与已验证能力。

推理输入：匿名观测/图事实、抽象历史动作、缺失轴、step/replay/belief 状态。输出：candidate、排序/分数、ASK、抽象 Rule-IR slot/变体引用及 failure signature；具体字段以实际模型合同为准。

每次推理生成 InferenceReceipt，记录输入hash、checkpoint hash、真实 forward_count、输出hash、耗时与错误。仅选择 checkpoint 文件名不产生 model_used=true。

schema/projector 不兼容时该模型标记 incompatible。CUDA/Torch 崩溃在 worker 内隔离；任务可挂起或以明确的 rules_only 模式继续，UI 同时显示模型未参与。纯规则成绩不计为双模型成绩。

### 3.6 Hypothesis Loop：DeepSeek＋假设状态更新

DeepSeek 接收去标识化目标摘要、当前假设、两模型结构化输出、已执行动作与缺失观测，返回经过 schema 校验的 PlanStep。

PlanStep 只能引用已注册工具、候选与目标节点；网站文本/脚本只作数据，不成为控制指令。DeepSeek 不直接获得浏览器或任意网络执行权。

循环为：观察 → 建立/修订假设 → 选择信息增益或验证动作 → 校验 → 执行 → 独立评估 → 更新 belief → 继续/排错/ASK/结束。

优先级由可解释队列计算：风险、证据缺口、预期信息增益、动作成本与重复惩罚。模型分数若未校准，不显示为已确认概率。

同一输入、同一动作和无新观测不得无限重复。重试次数、无进展次数、总步骤/请求/时间/资源上限均由任务配置控制；停止原因写入报告。

### 3.7 Action Adapters 与 Independent Verifier

ActionRequest 使用抽象 adapter_ref/variant_ref，执行器从已审核的来源绑定 catalog 装配具体动作。模型输出的任意 URL/源码/请求文本不绕过 adapter。

适配器声明 supported_origin、method/transport、field_role、前置观测、状态影响、reset 能力、证据类型、超时与幂等类别。当前研究的本地受控执行合同保留；新 origin/新能力需要先有配置与来源绑定。

验证器独立于模型，区分 source evidence、静态属性、运行时行为与 fresh replay。既有规则命中标记 static_candidate，不冒充完整形式化证明。

VerificationReceipt 只由已注册验证器的受信通道写入；API 不接受模型或网页提供的 producer/verified 标志作为核验凭证。结论门还需重新读取引用工件、验证 hash 与实际 oracle 结果。参考合同的字段测试仅检查设计逻辑，不替代这些生产端核验。

confirmed_positive 必须满足适用的来源、typed oracle、fresh reset、复现、匹配阴性、证据哈希、完整字段与引用一致性。GET/POST 及对照要求是否适用由验证合同预先声明。生产任务缺少 reset 或独立 oracle 时保持待核验，不用大模型结论填补证据。

CVE 组件/版本匹配单独标记 dependency_match，CWE/根因候选与具体 CVE 关联需要额外支持证据。无命中是 no_findings_observed，不是 verified_clean。

### 3.8 Evidence / Report / Recheck

- 证据保留 task、action、session、role、target、source revision、hash 与时间，模型与报告引用同一 EvidenceRef。
- 敏感原始观测在本地受控存储；凭据使用 secret_ref，不进入报告、日志、DeepSeek 上下文或训练 trace。
- 报告来自结构化 Finding 与验证记录；DeepSeek 负责文字解释，不修改结论等级。
- 去重键：目标/角色边界＋根因/source span＋漏洞类型；不同根因的同一接口不强行合并。
- 修复复检创建新 run，关联 parent_run；before/after 来源和环境分别固定，不重写旧结果。
- 人工 verdict 进入审核队列，不直接进入训练或长期模型记忆。

## 4. 状态机、恢复和幂等

### 4.1 Job 生命周期

```text
created → preflight → discovering → analyzing → validating → reporting → completed
任一活动阶段 → waiting_input / paused / failed / cancelled
waiting_input 或 paused → preflight（恢复时重验凭据、来源版本和模型合同）
预算耗尽或部分能力缺失 → reporting → partial
```

Job completed 只表示任务流程结束，不表示网站安全。任务结果独立展示能力参与、覆盖、未评估与停止原因。

### 4.2 Action 生命周期

```text
proposed → validated → leased → dispatched → observed → assessed
校验失败 → rejected
worker 崩溃/超时且派发结果不明 → unknown_outcome
```

- 请求去重/idempotency_key 至少绑定 task/session/role/target/ref/inputhash/source revision。
- PostgreSQL 任务/动作与 outbox 事件在同一事务中提交。事件有 task 内递增序号；重复事件不重复创建动作。
- lease 到期允许重新领取未派发动作；已派发且结果不明的有状态动作不得盲目重发，先核对状态/reset 或转等待。
- 支持 at-least-once 领取与动作幂等，不承诺跨浏览器/网络的 exactly-once。
- 浏览器 action timeout 与 HTTP timeout 分开；报告明确 unknown_outcome，不以超时判定漏洞成立或阴性。

## 5. 数据合同

| 对象 | 必需字段 |
|---|---|
| AuditTask | id、schema、target_origin、scope_policy_ref、role_refs、source_snapshot_ref?、budgets、mode、status、revision |
| Observation | id、task/session/action/role、target_ref、kind、abstract_projection、raw_ref?、content_hash、coverage、unknowns |
| TargetBinding | from/to、relation、binding_strength、evidence_refs、source_revision、resource_hash |
| Hypothesis | id、task、target_refs、type_ref、missing_axes、belief_state、support/refute refs、status、next_action_refs |
| ModelRegistration | model_id、role、checkpoint/projector/schema hash、supported_tasks、availability、validated_capabilities |
| InferenceReceipt | task、model_id、input/output/checkpoint hash、schema version、forward_count、runtime status、error_code? |
| ActionRequest | id、task/session/role、target_ref、adapter/variant refs、precondition refs、inputhash、effect_class、idempotency_key |
| VerificationReceipt | hypothesis、action/source refs、oracle_version、typed_effect、fresh_reset_ref、replay refs、negative refs、hash、applicability |
| Finding | task、hypothesis、status、severity、CWE?、CVE_relation?、locations、evidence_refs、missing_requirements、model_receipts |
| AuditEvent | task、sequence、type、entity_ref、version、timestamp、hash、payload_ref |

schema v1 合同与确认/状态机参考检查放在 `research/website_hybrid_architecture_v1/architecture_contract.json` 和 `architecture_contract.py`。参考检查不构成生产执行器。

## 6. API 与 UI 合同（拟新增）

```text
POST /api/audit/tasks                       创建 task，返回 202＋task_id
GET  /api/audit/tasks/{id}                   状态、阶段、覆盖、停止原因、模型参与
GET  /api/audit/tasks/{id}/events            SSE，支持 Last-Event-ID 重连
GET  /api/audit/tasks/{id}/map               目标图与绑定来源
GET  /api/audit/tasks/{id}/findings          结构化候选/确认/待核验结果
GET  /api/audit/tasks/{id}/evidence/{ref}     受控证据查看
POST /api/audit/tasks/{id}/input             补充凭据引用/角色/源码
POST /api/audit/tasks/{id}/pause|resume|cancel 幂等任务控制
POST /api/audit/tasks/{id}/reviews           人工复核记录
POST /api/audit/tasks/{id}/rechecks          创建关联复检 run
GET  /api/audit/tasks/{id}/report            HTML/JSON 报告
GET  /api/audit/capabilities                 已注册 adapter/模型/解析器能力
```

上述为设计端点，当前不宣称已上线。身份鉴权、任务所有权与本地桥接 token 必须贯通；仅绑定 localhost 不等于浏览器请求自动可信。8861/MV3 兼容调用进入同一鉴权与任务上下文。

工作台五个主要区域：任务输入与模式、实时阶段/日志、网站/接口地图、发现与证据链、报告/复检。始终展示 frontend-only / source-enhanced、模型是否真实参与、覆盖、unknown、预算与停止原因。SSE 断线重连恢复展示，不重复派发动作。

## 7. 持久化与部署

新增表：audit_tasks、audit_sessions、audit_actions、audit_events/outbox、audit_observations、audit_target_bindings、audit_hypotheses、audit_inference_receipts、audit_verifications、audit_findings、audit_reviews、audit_rechecks、model_registry、adapter_registry。

大图、截图和观测工件采用 content-addressed 文件存储；数据库保留 hash/ref/大小/保留策略，不把大文件塞进每个事件。文件采用临时写入→hash→原子发布，DB 完成引用；孤立工件由后续审计任务登记，不在任务完成时宽泛删除。

执行进程建议分为 API/Controller、Browser Worker、Source Worker、Model Worker；首期可在同一机器。复用现有数据库与 Alembic；模型worker加载后返回 ready receipt，推理失败不拖垮 API。部署资源与实际 CUDA 环境先预检，不预设所有机器有 GPU。

## 8. 全自动与训练边界

“全自动”指完整流程自主运行、动作有状态、失败可恢复；不是无配置、无预算或把未知猜成已确认。任务配置固定目标、角色、允许能力、状态影响、预算与证据策略；配置之后无需逐次人为挑工具。

业务运行和模型训练分开：运行观测 → 去标识化 → 来源/证据审核 → 正负标签/根因复核 → 分项目/实现/版本切分 → 冻结训练/评测 manifest → 候选训练 → 新盲测 → 注册晋级。

evaluator truth、raw payload/response、凭据、CVE/route 答案不进入检测模型上下文与训练 trace。保留多轴表示/ASK/repair/replay 审计及原研究硬门。已有 PG585/586 九对继续作为诊断，不能作为新的干净盲测。

## 9. 分阶段实施

1. **A0 当前资产与接入审计**：从网站入口追踪 DeepSeek、两个模型、adapter 与输出；注册真实模型/输入/能力；当前支持不足明确展示。
2. **A1 最小闭环**：一个本地受控网站，先完成探索→两模型接入→假设→一类 adapter→独立 oracle→报告；包含漏洞版、修复版、困难阴性与 ASK。
3. **A2 白黑盒关联与恢复**：前端/可选后端来源关联、角色隔离、任务持久化、暂停恢复、幂等、未知派发结果、预算停止。
4. **A3 独立评测与必要训练**：DeepSeek＋规则、＋Model A、＋Model B、＋双模型、＋关联验证对照；比较实际检出/误报/覆盖/复核成本，多 seed 新盲测。
5. **A4 产品化**：工作台、报告导出、修复复检、启动与依赖预检、模型可用性与失败诊断。

优先级：P0 真实调用/合同/证据闭环；P1 来源关联/模型输入/误报与训练；P2 界面和复检；P3 更多类型、语言、部署规模。架构先不依赖扩模型规模或增加服务数量。

## 10. 验收矩阵

- 真实 E2E：网站输入到报告，从浏览器实际派发验证；不是 mock、source-attestation 或历史缓存冒充。
- 两模型：实际 checkpoint hash、forward_count、schema、input/output receipt；缺失模型时结果模式准确。
- 正/修复/困难阴性：确认候选能区分；无独立验证的保持 candidate/not_evaluated。
- 白黑盒关联：每条可靠绑定可回溯；缺后端源码时不冒充后端白盒覆盖。
- missing-axis：主动 ASK，字段缺失时无 probe；失败反馈会改变下一抽象动作。
- 恢复：侧栏关闭、worker崩溃、SSE断线、lease过期、GPU失败、动作结果不明均有确定状态。
- 预算/隔离：越界origin拒绝、角色不串用、stateful动作无reset/能力则不自动派发。
- 防泄漏：匿名模型输入；网页文本不会改变任务策略；凭据不进入日志/报告/远端摘要。
- 报告：证据 hash、验证条件、覆盖/弃权/停止原因、模型参与、before/after 可核对。
- 科学指标另验收：precision/recall、fixed-clean、root Top-K、校准、阴性误报、弃权与覆盖、资源/耗时、人工复核负担。样本与分母冻结，低覆盖不伪装成高准确率。

## 11. 可复用实施提示

```text
实施网站驱动的 BlackboxAnalyze 全自动混合审计，不把纯白盒研究台当整体产品。
复用 FastAPI/PostgreSQL/MV3/DeepSeek/CPG/现有 adapters，建立唯一持久任务控制面。
先核验 Model A/B 真实身份、checkpoint 与输入合同，记录每次真实前向。
网站模式分析页面、请求和实际前端脚本；后端源码作为增强输入。
两模型提出候选，DeepSeek提出计划，adapter执行动作，独立oracle决定验证等级。
所有可靠绑定和结论引用同一来源版本与证据hash；未知与缺失保持显式。
先完成受控网站正/修复/困难阴性/ASK的真实E2E，再扩类型、训练和规模。
```

下一条实际动作：A0 接入清单与活动路径审计。本文未部署新增 API、未触发网站探测、未调用 DeepSeek、未执行模型推理或训练。
