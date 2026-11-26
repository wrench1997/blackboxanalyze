# 联合证据合同：实现对照（2026-10-29）

状态：进行中；以下是源码审阅和需验证假设，不是新的 E2E 或准确率结果。实现会在并行工作中变化，以当前代码和测试为准。

1. **可复现的覆盖状态缺口。** 审阅 `app/repository_evidence_projection.py::project_route_candidate_scope_associations` 时，`state` 先判断匹配列表非空，再判断候选及路由截断；因此“找到至少一个匹配且输入截断”可能仍显示 `observed_scope_matches`，输出数量达到关联上限也未优先降级。已有匹配可以保留，但扫描不完整时应明确 `partial`；需要覆盖有匹配而候选截断、有匹配而路由截断、输出关联超上限三个例子。已通知实现对话。
   **源码级修复复核：** 实现现将三类截断置于状态判断之前，保留发现的匹配并返回 `partial`。本对话独立运行三种截断反例与尾窗连续性测试，`4 passed in 0.47s`；测试时 projection SHA-256 `490b8e3aa5901f7da431a4f2bef99e92c33a71b470ad59d082b301b9559ed599`，测试文件 SHA-256 `d8128ae9a86b59c7512305359940407e73881c7c2320aafac6db768ce73910b9`。这不证明报告、DeepSeek 或安装包端到端全部通过。
2. **需确认事件窗口不变量。** `project_repository_evidence` 在 `window_complete=false` 且仍发现源码事件时可继续投影 `static_candidates`。这是否安全取决于调用方是否保证该窗口总包含截至任务 revision 的最新相关事件，以及撤销/重选是否在同一检查中处理；不能仅由该函数片段断言缺陷。请对调用方分页和事件排序做测试，构造较新事件落在窗口外或授权撤销的例子；不具备保证时当前决策应保持 incomplete。已通知实现对话核验。
   后续只读核查：`deepseek_task_chat.py` 从 `revision - MAX_TASK_EVENT_WINDOW` 之后升序读取，并排除大于当前 revision 的事件；`AuditTaskStore._event` 在事务中将 `revision + 1` 同时写为事件 sequence。因此在序号连续、尾部查询无缺页且事件与 revision 同步时，尾窗内已有 source event 后续的 source event 不会落在被截掉的前缀中。上述“较新事件落在窗口外”只应作为异常/缺页不变量测试，不应当作正常尾窗已证实缺陷；仍需验证授权撤销事件的语义和异常数据处理。`browser_target_graph` 等另有完整事件查询路径，不能简单套用尾窗的结论。
3. **证据强度不能传递升级。** 当前正在加入的业务跨度与路径坐标相交、fixture dispatch 与 handler scope 匹配必须保留各自来源。即使两种关系均存在，也不应构造运行时值流或漏洞确认边；应有负例证明关联结果 `value_flow/path_execution=not_established`。该项仍待完整实现和测试证据。

4. **运行时对照协议审阅。** `docs/HYBRID_RUNTIME_LINEAGE_CONTRACT_V1.md` 目前要求多份回执在 task/revision 上一致；实际任务每写事件都会递增 revision。实现时需区分冻结输入的 `base_revision` 与各回执持久化的 event sequence/current revision，验证两者间没有影响授权、源码/依赖/部署的变更，而不是要求所有事件字面 revision 相等。覆盖完整声明也不能只依赖 tracer 自签，需要验证插桩清单、启动/结束标记、请求上下文和序号/丢失检测；不能验证时 incomplete。两项均为设计审阅建议，已通知实现对话，并非已确认的运行时缺陷或测试通过。

现有工程成果、限制及项目所有硬门保持不变；下一步是取得实现修复及定向回归，再按确切包和本地授权 fixture 检验联合路径。公网 DeepSeek、独立逐模型准确率和签名 Windows 交付仍各自未完成。
