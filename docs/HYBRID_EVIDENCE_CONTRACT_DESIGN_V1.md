# 联合调查证据合同：实现设计 V1

状态：设计提案，尚未证明现有实现符合。继承 [总体架构 V2](HYBRID_INVESTIGATION_ARCHITECTURE_V2.md) 和目标文档全部硬门。该合同面向现有任务事件和图投影的增量适配，不要求迁移历史数据或把未知字段补成事实。

## 核心对象

### 1. EvidenceEnvelope：一个来源可核验的事实

每个生产者输出受限 envelope：

```text
schema_version, evidence_id, task_id, task_revision,
kind, producer_id, producer_version_or_digest,
scope_ref, subject_refs[], payload_digest, created_at,
evidence_refs[], coverage, observation_status,
verification_status, invalidation_dependencies[]
```

`evidence_id` 是不透明引用，引用解析器必须在服务端重新检查任务、revision、权限和时效；客户端或模型给出的 ID 不授予访问或执行权限。`payload_digest` 对确定性编码的内容计算 SHA-256，记录编码版本及算法；敏感原文不进入该通用投影。签名校验、签名者/密钥授权和来源有效期分别记录，不把 hash 或签名本身当真实性证明。`coverage` 显示解析失败、未支持、截断和不确定项；空结果不可推断安全。

现有 source snapshot、worker receipt、浏览器观察、fixture dispatch、依赖/CVE 和 evaluator 各以 adapter 显式投影；先保留原始事件为证据来源，投影不修改、补写或重新签发历史事实。旧合同缺失必需字段时投影为 `incomplete`，不能用规则猜测补齐。

### 2. Relation：有类型的可解释连接

关系字段：`relation_id`、`task_id`、`revision`、`type`、`from_ref`、`to_ref`、`supporting_evidence_refs[]`、`producer_id`、`validity`、`limitations[]`。每种关系有自己的类型、输入约束和可推出事实；图 UI 应显示其依据与不成立的推论。禁止模型直接创建事实边或修改有效性。

| 关系 | 最小支持 | 投影结论 |
| --- | --- | --- |
| `SAME_SNAPSHOT_COORDINATE_OVERLAP` | 两端同 task、同 selection 与文件 hash，坐标范围实际相交 | 仅坐标相交；跨度无序不产生 source/sink |
| `STATIC_DIRECTED_DATAFLOW` | 分析器版本、同一快照中有向节点/边序列、所有缺口和截断 | 静态路径候选；不表示动态执行 |
| `OBSERVATION_TO_FIXTURE_HANDLER` | 同任务 observation ref、验证后的 tracer 签名、授权 fixture 与 request/handler 绑定 | fixture 实际路由分派；不表示整条路径执行 |
| `ATTESTED_SOURCE_DEPENDENCY_BUILD` | 经信任策略验证的双摘要证明、source/dependency 选择和构建身份匹配 | 被签署的构建输入关联；桌面目录声明不是密码学根目录证明 |
| `GUARD_STRUCTURE_RELATION` | 当前快照中 guard 坐标、谓词形状、与路径节点的结构关系及未解析信息 | 结构事实；净化和缓解有效性仍未知 |
| `FIXTURE_ORACLE_EFFECT` | 独立 evaluator、角色和 fresh reset、typed oracle、证据哈希及完整 trace | 仅固定授权 fixture 中的 typed 效果 |

不将多个低强度关系经过传递闭包升级为高强度关系；例如同 handler 的静态路径和实际 dispatch 不能推出 `RUNTIME_VALUE_FLOW`。只有专门的可信 producer 给出独立、版本绑定的运行时值流回执后，才能增设对应类型；不由上述规则合成。项目已有 fixture-only dispatch 不能扩展到未插桩的网站。

### 3. Hypothesis：以缺口推动下一步

假设存储 `hypothesis_id`、`task_id`、`scope_refs[]`、`subject_refs[]`、`claim_kind`、`supporting_refs[]`、`contradicting_refs[]`、`missing_observations[]`、`status`、`revision`。模型可以提出假设并引用现有 evidence，但不能创建评价者 verdict。缺口由服务端根据合同计算，状态由验证器投影，不依赖模型自评；同一证据不得同时作为候选效果与独立 oracle。

调查计划的每个 action 记录可用工具引用、所需权限、预期能分辨的两种结果、预算、依赖 evidence refs、停止条件；控制器在执行前以当前版本重新验证，不允许自由网络/源码执行。结果未知的已派发动作只可标记 `unknown_outcome`，不得自动重新发送。缺少本可安全采集的数据先由受限工具补采；真正缺权限、业务选择或安全条件时 ASK。

## 失效传播及一致性

以不可变 evidence ID 加反向依赖索引实现增量失效。源码文件、依赖清单、catalog、producer 版本、任务授权、会话或部署证明变动时，先将直接依赖标记 stale，再沿依赖边标记下游关联/报告/计划不可用于当前决策；已签署的历史事件保留以供审计。不同来源的同名文件或相同 URL 不可连接。新任务 revision 若未改变某一不可变 evidence 的输入，不应无条件抹掉历史事实，但必须经过当前权限与有效性重检，不能以 revision 相同替代内容一致性。

报告读取同一事务快照或明确记录事件边界；事件窗口截断、缺分页或遗漏最新选择时显示 `incomplete`，不将缺项当成 `none`。恢复时验证引用、摘要、证据生产者和证明时效；无原文不代表证据永久有效，缺少重验材料时明确降级而非伪造或自动重放。

## 实现交接：第一批验收例

对每个例子分别固定输入、期望图边、拒绝原因、版本与输出哈希；使用独立临时数据库，禁止触碰用户数据库。先以现有实现实测判定是否支持，不将本清单视为测试已通过。

1. 同任务、同源码快照、真实路径位置重合：产生 `SAME_SNAPSHOT_COORDINATE_OVERLAP`；顺序置换不产生 source/sink 边。
2. 相同文件名但不同 task、selection 或文件哈希：不连接；报告独立呈现各自来源。
3. dispatch 在同 handler 内，静态路径存在但没有实际值流观测：只产生 dispatch 与静态边，`RUNTIME_VALUE_FLOW=unknown`。
4. guard 与路径共享定义、无关定义、未知解析分别区分；任何一种都不自动证明 guard 有效或无效。
5. 源码、lockfile 或部署证明任一变化：对应双摘要关系和其下游计划/关联 stale，旧证据保留；v1 或截断事件窗口不得恢复为强绑定。
6. 错误签名、过期 token、重放 token、缺少 observation、越范围路径与未注册目标各自拒绝；不以 UI 文本或模型答复修补回执。
7. 候选、参考、困难/修复阴性及缺观测 ASK：仅当独立 fixture oracle、fresh reset、完整角色和哈希全部齐全时才记录 fixture effect；错误控制、缺失字段或阴性违反时 blocked。
8. 源码独立、网站独立、联合分别从真实 UI 产生可审计事件，验证不越权读取另一模式材料；权限撤销、暂停、异常和重启后的未知动作均不得重发。

该合同不改变模型训练分工、既定准确率阈值或用户授权范围。多轴信息保真、逐模型新来源评估、签名发布、真实公网 DeepSeek 等均仍是独立未完成门。
