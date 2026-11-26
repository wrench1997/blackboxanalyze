# BlackboxAnalyze 白盒＋黑盒核心架构与验收映射

日期：2026-10-29（Asia/Shanghai）  
状态：基于当前工作区代码的架构设计；不表示功能、准确率或漏洞效果已经验收。

## 目标与设计边界

本设计承接 [AI_SECURITY_DESKTOP_GOAL_V2.md](AI_SECURITY_DESKTOP_GOAL_V2.md) 的 2026-10-28 重定义：源码独立、网站独立和同任务联合调查都是产品模式。DeepSeek 负责结合证据选择下一步；已有 AST、CFG、CPG、跨文件污点、guard、业务规则、依赖/CVE 和模型研究资产作为分析能力来源；任务控制器、授权门、适配器和独立验证器保留执行与结论控制权。

产品需要区分三种证据：源码结构或规则得到的 `static_candidate`，浏览器/HTTP 的实际观察，以及由独立 typed oracle 和 fresh replay 支持的 `confirmed_positive`。版本命中、图路径、模型分数、DeepSeek 解释和页面表现各自只能支持其声明的证据等级。静态覆盖不完整、语言不支持、路径无法解析或验证条件缺失均须落为 `partial`、`incomplete`、`ASK` 或 `not_evaluated`。

网站授权、源码文件授权和主动验证授权是独立能力。源码只从用户明确选择的文件集合进入分析；模型不能提交任意路径、源码、URL 或请求给执行器。所有网页、脚本和源码都是不可信数据。源文件正文不进入检测模型训练上下文；DeepSeek 默认拿到去标识化图事实、候选摘要和受限证据引用。需要显示代码时由桌面证据查看器按引用读取有限源码范围。

## 当前代码证据与真实状态

| 层 | 当前实现 | 当前限制 |
| --- | --- | --- |
| Windows 桌面与任务 | Electron 主进程负责原生文件对话框；任务 API/store 保存事件；页面源码、HTTP、交互与报告已有任务级实现。 | 工作台整体验收、准确率、完整恢复和签名交付仍按总目标开放。 |
| 后端源码选择 | `desktop/repository-selection.cjs` 只读取用户明确多选的 Python、Go、Java、JS/TS 文件，限制 48 文件、单文件 128 KiB、总计 1 MiB，拒绝链接并生成文件 SHA-256；主进程在提交前显示原生授权确认，任务事件保存 confirmation claim 与 task/selection/hash/file-count 绑定。 | 授权状态是桌面确认声明，不是密码学用户签名；当前仍是文件多选而非仓库提交快照，共同目录由所选路径推导。源码正文仅在本次 API/worker 分析和主进程的当前内存快照中使用；重启后必须重新选择并核对版本，尚无持久快照恢复。 |
| 源码静态分析 | `app/repository_whitebox.py` 绑定 task/selection/文件摘要，限制路径、扩展名和容量；v2 worker 报告逐文件状态/诊断、受支持的有向 DFG/PARAM_IN/RETURN 路径、跨文件调用审计和 guard 结构引用。renderer 可从同一次授权快照显示路径各步和 guard 代码。 | 来源/汇聚目录仍是启发式且不完备；Python 跨文件只覆盖唯一导入且简单参数，JS/TS 依赖 package adapter。无法解析的绑定保留为 incomplete。guard、净化语义、运行时可达性、解析器版本/hash 与 OS 级网络/资源沙箱仍未验收。 |
| 页面源码与黑盒 | `browser_source_analysis`、`browser_target_graph`、页面 successor 和 HTTP 历史把 DOM、脚本、交互、请求、响应页绑定保存为任务证据。 | 当前请求—页面的关系明确是客户端观察，不等于后端 handler 绑定；不得推断服务端调用链。 |
| CPG/跨文件资产 | `app/cpg_engine/universal_cpg.py` 有 Tree-sitter 多语言 CPG；`global_cpg.py` 有项目图、全局污点和逻辑审计；`ast_dataflow.py`、`taint_engine.py` 及 BSIR/业务合同等模块提供图分析资产。 | 支持语法和规则不自动等于精确覆盖；规则引擎中有文本启发式。所有输出仍需按候选与覆盖报告处理。 |
| DeepSeek 与检测模型 | `repository_source_analysis` 已投影到同任务图、报告和 DeepSeek 去标识化摘要；`query_source_candidates` 可按当前 selection hash 读取最多 8 条候选引用，并将核验结果写入同任务工具回执。 | 查询不返回源码或路径，只能访问当前有原生确认声明的快照；它没有部署/路由/参数映射能力。A/B 由注册合同和真实回执确定职责，不按标签或文件名假设角色。 |
| 依赖/CVE 与旧工具 | `agent_bridge.py` 保留 CPG、跨文件污点、guard、经验、修复、probe 与多步链等旧入口；依赖/CVE 相关研究和 bundle 模块存在。 | 旧 dispatcher 的任意参数接口不是桌面授权适配器；模块存在或静态版本匹配不证明已进入当前任务、组件可达或真实漏洞。 |

当前共享工作区还包含新增的源码选择/静态 worker 文件及对应测试源码。实现集成度、测试通过度、模型准确率和效果结论必须分别记录。

### 2026-10-29 A1/A3/A4 局部合同改进

- 源码选择后由 Electron 主进程弹出第二次原生确认；用户确认后才提交分析。任务事件内的授权摘要绑定当前 task、selection ID、规范化文件 manifest 的 SHA-256 和文件数，明确记录 `desktop_confirmation_claim_not_cryptographic`。取消不会向任务 API 发送源码。
- 候选摘要被截断时，planner 只会在授权声明有效、任务仍为 `created` 且有未展示候选时获得 `query_source_candidates`。请求必须带当前 selection SHA、8 的倍数 offset 和固定页大小 8；服务端重算引用、拒绝旧快照，并把去标识化结果写入对应工具回执。查询只返回候选类别、文件哈希引用和可用行号。
- 当前桌面进程在用户点击来源/汇聚位置后，只能从本次授权读取的内存 snapshot 返回前后各四行代码；不从 renderer/model 接受文件系统路径，不写入任务事件，也不发给模型。进程重启后的历史候选仍可报告，但没有重选并核对同一 manifest 时不可打开代码片段。
- 这些改变补上授权声明、候选分页和有限本地定位，不证明 OS 沙箱、静态路径精度或网站部署关系。请求—页面仍是客户端观察；source snapshot 与网站、handler、服务端调用链之间没有自动边。

### 2026-10-29 A2 有向证据合同改进

- `app/repository_whitebox_evidence.py` 从 CPG 的有向 `DFG`、`PARAM_IN`、`RETURN` 边重建 source→sink 节点序列；JS/TS 使用包级解析出的精确跨模块参数/返回边，Python 仅为唯一导入函数/类和简单已解析标识符参数生成跨文件边。反向 BFS 结果只保留为 `legacy_reverse_hint`，不再伪装成有序路径。
- 每条有序路径绑定选择摘要、每节点文件引用/相对路径/行列范围/AST 与 scope 元数据、顺序关系和 binding hash；严格 validator 校验节点路径映射、端点、跨度、关系序列、摘要和完整性计数。超过 hop/pair/path/cross-call 上限会显式报告截断/遗漏。
- 每文件回执包含解析器 adapter、parsed/partial/failed/unsupported、allowlist 诊断码、字节/行、节点/边类型计数、source/sink/guard 数和未解析/歧义调用计数。某一文件失败不再让其他文件的覆盖信息消失；可选 adapter 缺依赖时记录 `adapter_dependency_unavailable`。
- 路径状态分为完整有序路径、证据不完整的有序路径、无序旧反向提示。guard 的 control-dependency/CFG-dominator 结构可定位，但明确 `not_evaluated`；不把结构存在当作 guard 正确、净化安全或运行时可达。
- renderer 展示文件级诊断、候选序列边和本地代码片段。读取片段只接受当前进程内与 selection/hash 绑定的 `evidence_ref`，并使用主进程刚才核验的 worker 回执路径，renderer 不得自行指定文件序列。完整节点/路径代码不会进入 DeepSeek 上下文或报告摘要。
- 这一阶段仍是**部分完成**：source/sink pattern catalog 不穷尽；Go/Java 暂无可认证的有序路径 adapter；没有解析器版本/hash、guard/净化语义证明、运行时验证、部署关联或 OS 级 worker 沙箱。静态结果只能作为候选线索。

## Electron IPC 序列化边界

2026-10-28 的未签名、未安装 0.1.8 当前包在 screenshot-free DeepSeek HTTP-history report E2E 与 report-export-only E2E 中都于页面源码分析后失败：`source_analysis_finished` 为 `ready=false`，异常为 `An object could not be cloned`，没有生成 smoke/report。两份验证记录分别为 `research/desktop_interactive_workbench_v1/current-package-http-history-report-20261028-20261028T160405/verification.json`（SHA-256 `fbf1fd4af01d548f3c7825da28e355fecb0b0f0581290fd68a9cebe089fb34de`）和 `research/desktop_interactive_workbench_v1/current-package-http-report-export-20261028-20261028T160526/verification.json`（SHA-256 `8875620dd90f5929e85da0151013b71166afc650ba26caa65c5949d9477bc0b3`）；合并诊断在 `research/desktop_interactive_workbench_v1/current-package-network-report-diagnostics-20261028-r1.json`。现有记录没有捕获失败对象的字段路径，因此具体坏字段/通道仍未知；不能据此宣称根因已定位或包已修复。静态调用链显示 `TaskClient.analyzeBrowserSource()` 最终由 `request()` 返回 `await response.json()` 的普通 JSON 数据，主进程只再附加标量绑定字段；这降低了“HTTP 返回值携带 Electron/native 实例”的可能性，但不能替代失败字段路径证据。剩余重点是事件发送/`invoke` 返回及 smoke `executeJavaScript` 结果边界。此前通过的 loopback HTTP replay、HTTP interception 与 task-local HTTPS interception 不覆盖这个报告路径。

工作区代码现在在 Electron IPC 上建立显式 DTO 边界：`desktop/main.cjs` 的事件 `webContents.send` 和 `ipcMain.handle('workbench')` 返回值都经过 `desktop/ipc-dto.cjs`。它保留 `undefined`、`null`、字符串、布尔值和有限数字的语义，递归复制 plain array/object，将 Error/Date 变成普通数据，并在 accessor、循环引用、二进制或非 plain prototype 等拒绝项上给出字段路径；事件记录拒绝类型/路径，action 回复携带小型可克隆错误 DTO。页面源码流程还在 smoke trace 中记录 event DTO 已发送和 reply DTO 已就绪两个成功里程碑，因此下一轮即使仍失败，也能把故障范围继续缩到 Electron IPC 之后。`desktop/preload.cjs` 不再把 transport Error 穿过 `contextBridge`，而传回受限错误 DTO；`desktop/renderer.js` 在 renderer 内恢复本地 Error，以保留现有 UI 错误处理。这样下一次复放可以分辨是 event 还是 reply 的哪个字段被拒绝，而不丢失错误边界。由于 `desktop/package.json` 对 electron-builder 使用显式 `build.files` allowlist，新增的 `ipc-dto.cjs` 已列入该清单；`desktop/packaging.test.cjs` 现在显式断言 main 依赖被打包，并将 helper 纳入可选的 app.asar 源码哈希对照。

IPC 源码加固阶段没有重建或复跑原有 0.1.8 包；后续独立候选包的结果见下文。两条报告 E2E 仍须分别完成，并保留无截图、任务绑定与隐私断言；通过也不代表 detector accuracy。

### HTTP 历史摘要的来源标识

2026-10-28 的独立候选包复跑已越过 IPC clone 错误并完成源码分析、任务绑定的 DeepSeek 计划与只读历史工具、最终报告和导出；整体 smoke 仍因 `chatLiveUi/httpHistoryAgentUi` 失败。记录的可见回复是任务报告生成的受限结构化摘要，标签为“本机任务报告”，模型计划回执则单独记录 DeepSeek 身份。失败 smoke 的 SHA-256 为 `5d9ec8cc50d63a78e52a7a17c1c0ea6b93604ae1f240fbba4f1cbecff89a69ed`；结果仍不是完整 E2E 通过或模型准确率证据。

产品合同要求可见摘要标明它实际来自本机报告；模型参与由任务绑定计划回执证明。smoke 的 `chatAndToolVisible` 已检查接受该来源标签、可见性、模型身份及无执行权限，后续仍检查历史工具回执、摘要字段和证据边界。因此移除 `historyToolPassed` 中再次要求可见摘要标签包含模型名的限制，不更改这些证据门。更新后的候选包须由网络侧独立复跑；不能把先前失败记录改写成通过。

## 目标模块图

```mermaid
flowchart LR
  U[用户与授权范围] --> UI[Electron 主进程 / 任务 UI]
  UI --> TC[Task Controller / 事件与恢复]
  TC --> SI[Source Intake / 快照清单]
  TC --> BO[Browser + HTTP Observation]
  SI --> SW[隔离源码分析 Worker]
  SW --> CPG[AST / CFG / CPG / DFG / 调用 / guard]
  CPG --> EG[任务级 Evidence Graph]
  BO --> EG
  EG --> DA[Model A/B 已注册 Detector Worker]
  EG --> DS[DeepSeek 结构化调查规划]
  DA --> H[Hypothesis / Rule-IR 状态]
  DS --> H
  H --> PV[Preflight / 授权与能力校验]
  PV --> AD[固定来源的 Action Adapter]
  AD --> BO
  BO --> OR[独立 typed Oracle / 对照]
  SW --> ER[Evidence Store]
  BO --> ER
  DA --> ER
  OR --> ER
  ER --> RP[结论门 / 报告 / 复检]
  H --> RP
  RP --> UI
```

部署形态继续采用模块化单体控制面加独立执行进程，不新增图数据库或多代理竞赛。PostgreSQL/任务事件是可恢复的控制记录；证据图是由事件与分析工件按版本重建的投影；源码快照和敏感原始证据单独存放并严格访问。训练、在线推理、授权执行和 oracle 是不同进程/权限面。

## 核心数据合同

1. **`TaskScope`**：task ID、模式（`source_only` / `website_only` / `joined`）、独立的网站授权与源码授权、被选文件范围、主动验证许可、角色、预算、状态和 schema 版本。一个授权不推导另一授权。
2. **`SourceSnapshot`**：selection ID、任务 ID、明确项目根、相对文件路径、每文件字节数/SHA-256、总清单哈希、语言和读取时间。任何文件摘要变化都会创建新 snapshot revision，并让依赖旧 revision 的图、模型回执、计划和关联失效。
3. **`AnalysisRun`**：snapshot hash、解析器/规则/模型版本、worker 资源限制、开始结束时间、每文件 `parsed / partial / unsupported / failed`、覆盖分母、诊断和输出 hash。零命中只有在覆盖已知时才可描述为“未观察到候选”。
4. **`EvidenceRef`**：task、snapshot、文件 hash、起止行/字节跨度、证据类型、生成器版本和摘要 hash。UI 可从引用跳回精确源码位置；模型、报告和 API 不把路径猜测当作引用。
5. **`GraphFact`**：task/revision 命名空间下的节点/边、关系、证据引用、来源（`browser_observed` / `repository_attested` / `oracle_observed` / `inferred`）、绑定强度、时间和有效性。建议节点包括 RepoSnapshot、File、Function、ParameterRole、CPGNode、Guard、Sink、Endpoint、Page、Script、Request、Dependency、CVE candidate、Hypothesis、Action 和 Verification。
6. **`ModelReceipt` / `PlanReceipt` / `ActionReceipt` / `VerificationReceipt`**：分别记录真实 checkpoint/projector/schema、输入输出摘要、forward 数、模型身份、计划 opaque refs、授权/preflight 决策、适配器执行回执、oracle 版本、fresh reset、正参考负对照与 evidence hash。每种回执都有独立签发方；模型输出不能自签验证结果。
7. **`Finding`**：结论状态、问题类型、位置、支撑/反驳证据、覆盖、未知项、模型贡献、可复放引用、授权和验证要求。报告只从 Finding 与可信回执生成；自然语言解释不能提高结论等级。

源码快照为可复放定位和版本审计所必需，但源码是敏感资产。建议受控本地内容寻址存放（加密或受系统保护），任务事件仅存清单、摘要和引用；保留时长、删除和重新授权策略由本地产品合同规定。若没有快照，恢复时要求重新选择并比对哈希，不能从路径静默读取变化文件。

## 调查核心逻辑

**授权与摄取。** 用户创建任务，分别选择源码范围与网站范围。原生文件选择器只读取明确选定文件，校验路径、链接、编码、大小、扩展名和读取前后文件身份；主进程生成 `SourceSnapshot`，服务端重新验证 manifest 与 task binding。输入不会被执行或当成模型指令。若选择不完整，记录缺文件/依赖的影响，由 DeepSeek 决定安全补观测或 ASK 用户扩充文件范围。

**白盒候选。** worker 对每个文件报告解析器和语言状态，构建文件级 AST/CFG/DFG，再由项目级 CPG 建立受支持的调用参数、返回值和跨文件数据流关系。source/sink、解码与净化、guard、锁/事务、业务状态约束分别作为带位置事实；只在有证据的边上追踪。每条候选保留 source 到 sink 的完整节点/边序列、跨文件调用关系、guard 对路径的覆盖情况、无法解析调用和截断计数。候选根因由规则/图分析产生；模型排序只能附加意见。worker 失败、超限或不支持语言时输出明确 incomplete，不保留半截结果为安全结论。

**统一图与白黑盒关联。** 黑盒页面/请求/交互事实和后端源代码图通过显式关系汇入同一 task graph，但不合并它们的证据等级。浏览器提交可建立 `Interaction → Request` 的 observed 边；后端 request route 到 handler 需由该 snapshot 中的框架路由定义解析并绑定。前端脚本到 repo 文件需有内容 hash、source map 或构建清单等精确依据。仅名称相似、URL 相似或同一个漏洞类别只生成 inferred 边。跨版本或跨任务证据不自动连接。

**Detector 与 DeepSeek 分工。** Model A/B 从注册表获得各自兼容的抽象输入和任务能力，各自出独立结果、ASK/弃权、Rule-IR slot 或排序与 forward receipt；不以二者投票替代 oracle。原始源码在 Evidence Store；检测模型只读已审计图/摘要投影。DeepSeek 读取当前 task/revision 的图摘要、候选位置引用、两模型回执、覆盖缺口、历史动作与预算，输出严格 schema 的 `ASK / query_evidence / observe / preflight_ref / answer`。计划只引用服务器提供的 task-scoped IDs；服务端再验证状态、授权、前置证据、预算和能力。DeepSeek 不接收任意文件路径、请求 URL 或 payload，不直接派发网络动作。

**反馈与结论。** 只读图查询和页面观察可用于补缺口；主动验证须先通过 preflight，再由固定 adapter 装配来源绑定动作。每个发送动作有 fresh/reset、目标、角色、方法和预算约束。独立 oracle 用候选、参考、修复/困难阴性比较 typed effect；模型与规则不参与 oracle 答案。结果更新 hypothesis/belief，并选择修复分析、再观察、ASK 或停止。`confirmed_positive` 只能由完整、可复放且审计通过的独立验证回执产生；源码静态候选即使路径完整仍是 candidate。

**恢复。** 所有更改为 append-only task events；分析请求的幂等键绑定 task、snapshot、analyzer 和输入 hash。纯静态分析可在结果未知时按相同 hash 重跑；已派发网络/有状态动作若 outcome 未知，先由 oracle 或 reset 状态核对，禁止盲重发。恢复时重新检查 task revision、源码 hash、浏览器捕获、模型合同、权限和 lease；变化的引用失效而非跨任务复用。

## 白盒与黑盒关联：研究中的分层合同

当前后端源码选择结果绑定 task、selection 和文件 SHA-256，但这只证明哪些文件参与了静态分析。网站请求、源码路由和部署制品之间尚无可靠版本绑定；不能因为它们属于同一 task、名称相似或路径相同就连接为已证实的 handler、数据流或漏洞。源码授权、网站授权、主动验证权限及执行预算分别判定。

关联需要逐级保留来源与未知状态：

1. **源码证据**：以 task、snapshot hash、文件 hash、候选来源位置及有向路径边定义证据引用。当前 worker 报告每文件解析状态、诊断、图计数、调用不确定性和路径截断；分析器版本/hash、guard/净化语义覆盖仍缺失，统一 `coverage=partial` 不能解释为覆盖完成。
2. **客户端观测**：页面、表单、HTTP 请求/响应、交互和 capture revision 只按真实浏览器记录建立关系。请求形状相似可用于提出下一步检查，但不证明服务端 handler 或内部调用路径。
3. **部署绑定**：需要可信构建/部署清单将源码快照、构建制品和实际运行实例相连，并保留版本、哈希、时效和来源。没有绑定时显示 `not_established`；构建或源码发生变化时旧关联失效，不能沿用模型回执或动态结论。
4. **候选关联**：先由带来源的框架路由解析和参数映射建立可审计的静态候选边，再将与任务捕获匹配的请求作为独立观测边。模糊匹配只能标为 `inferred`；缺少路由、参数角色、鉴权、数据流或部署绑定时继续收集或 ASK，不能把 DeepSeek 解释提升为证据。
5. **受控验证**：只有独立授权、preflight 和来源绑定 adapter 能派发动作；正例、参考、匹配阴性、fresh reset、typed oracle 与证据哈希满足后才允许受限结论。白盒候选、网络差异和模型输出不能自行签发 oracle。

源码投影模块 `app/repository_evidence_projection.py` 按 task/revision 选择所给事件窗口内最新的源码事件，校验选择清单哈希与候选合同，输出受限数量的去标识化候选引用、文件引用、位置、逐类别遗漏数与覆盖状态；它明确将部署和网站关联置为 `not_established`。当前选择事件和非签名哈希本身不能证明独立源码授权或 OS 级 worker 隔离，投影将两者标为 `not_attested`。源码子图只连接 task、快照、静态候选和文件引用，不根据相同路径创建网站关联。窗口截断、最新结果 incomplete、损坏或跨任务记录不能被误当成“没有候选”。该投影已接入任务图、报告数据与 DeepSeek 受限摘要，并在导出报告中以静态候选显示；它尚没有引用查询工具，联合调查端到端验收仍未完成。

对 `GlobalCPGTaintEngine._check_global_sinks` 的代码复核发现，候选中间节点集合来自对 DFG/CFG 入边的反向遍历，并非带方向的 source→sink 有序路径；source 选择在缺少显式来源时还可能回退到 sink 节点。因此 `intermediate_nodes`、候选起点和 legacy “污点路径”标签仍不能单独证明因果路径或 source origin。v2 worker 另建有向 CPG 路径，仅从 DFG/PARAM_IN/RETURN 边生成；严格投影仍把源语义标为 `unverified_heuristic`，guard 标为未做语义评估，覆盖为 `partial`。新的序列是静态关系证据，不是运行时可达、净化正确或漏洞结论。

接入时还要处理三处生命周期限制。第一，DeepSeek 摘要只读取最近 500 条任务事件；源码事件落在窗口之外时当前投影显示窗口不完整，不推断用户未提供源码。第二，源码 worker 返回时当前代码要求任务 revision 完全不变；并发的浏览器观测也会改变 revision，因此联合调查中可能产生无关冲突。SQLite 的写入装饰器还覆盖整个源码 worker 调用，同一 engine 的其他任务写入可能等待分析完成。修订时应将耗时分析置于短事务之外，在提交时重新校验明确的源码授权/快照、任务状态和选择幂等性，并区分授权变化与无关观测；不能简单删除并发检查。第三，任务报告现按读取到的 task revision 截取 append-only 事件，避免混入之后写入的事件；更完整的跨来源事务快照和部署版本失效策略仍待实现。

联合验收至少覆盖：源码或网站单独使用、同快照与不同部署、相同路径但不同服务、快照更新后旧关联失效、缺失解析/guard、错误或跨任务引用、迟到事件、正参考和困难阴性、失败修复及重新启动恢复。每种模式都分别记录覆盖与未评估项；任务级 UI 和工程测试不替代独立模型准确率或真实网站效果评估。

三种任务入口现在由持久化 `lane_mode` 明确区分：`source_only` 不保存网站 origin，允许用户确认的源码快照和绑定快照哈希的只读候选分页，并拒绝浏览器/HTTP/预检动作；`website_only` 要求既有网站授权，不接收源码快照或源码查询；`joined` 分别要求两侧授权，可在同一任务查看两组投影，但同任务共存不建立源码到 handler、部署或运行时的关系。缺失 `lane_mode` 的历史任务按 `joined` 解释以保留旧行为。旧任务配置字段 `mode` 仍表示网页处理模式，不代表证据来源范围。

任务 lane 的存储迁移为 Alembic `004_explicit_task_evidence_lanes`，必须由部署者显式执行；API health 暴露 lane API 和 schema 状态，桌面端在 schema 未就绪时拒绝创建新 lane 任务。该实现及临时 SQLite migration 回归不代表当前持久数据库已迁移，本轮没有对现有数据库执行迁移。源码独立模式会过滤掉所有浏览器事件、不给 planner 附加页面导航上下文且不刷新浏览器批次；通用任务摘要中的网页字段只显示 `not_observed`/零计数，planner 只可查询当前已授权快照的去标识化候选。源码正文仍留在本机受控快照/分析路径。只有未来具备可信部署版本和源码路由证据后，才允许增加具体跨侧关系。

## 联合任务的构建/部署签名绑定合同

联合任务可以接收外部构建方签发的 `bba-build-deployment-attestation-v1` JSON。证明必须绑定精确的 task ID、源码 `selection_sha256`、构建 manifest/artifact SHA-256、部署 manifest/instance SHA-256、授权 origin、签发与到期时间和 signer key ID；Ed25519 签名覆盖除 `signature` 外的整个合同对象，编码使用键排序、紧凑分隔符和 ASCII JSON。服务端只信任本机运维配置的 `BBA_JOINED_ATTESTATION_TRUST_KEYS_JSON` 公钥表（key ID 到 base64 编码的 32 字节 raw Ed25519 public key）；私钥不进入任务服务。信任表必须可解析且最多 32 把 key，单条证明最长有效期为 30 天。API health 会报告验证器配置状态及版本；未配置、配置无效、key 不受信任、签名无效、源码 hash/task/origin 不匹配或时间窗失效时，都不建立关系。

桌面端仅在本机主进程用原生文件选择读取不超过 16 KiB 的普通 JSON 文件，并要求用户确认后才提交给本机任务 API；证明正文不会经 renderer 传输，事件 API/SSE 对证明事件只返回摘要、不会转发签名，模型上下文也只含验签投影。服务端只允许在 `joined`、尚未启动且已有当前完整源码快照的 task 中记录已验签证明；事件写入复用现有 append-only task event，不增加数据库列或迁移。重复提交相同证明是幂等的，同 ID 不同签名会冲突。

投影仅在当前本机信任根能重新验签且快照仍精确匹配时建立 `source_snapshot_to_build` 与 `build_to_deployment`。浏览器侧事件只使用本机 task event 的 `created_at` 和事件摘要；若该本机记录时间落在签名声明的有效窗口内，显示 `deployment_to_runtime_event_recording_window`，不声称它是远端真实观测时间，也不声称请求必定到达了签名部署实例。签名方对 origin/部署的陈述仍以运维信任根为前提。`route_to_handler` 永远保持 `not_established`；当前合同不建立脚本发起者、服务端处理函数、数据流可达或漏洞效果，也不给执行权、发现权、训练晋级或 `confirmed_positive` 权限。签名过期或当前信任根撤销 key 后，旧绑定会失效或变为未建立。

## 三种任务模式

| 模式 | 可执行内容 | 结果边界 |
| --- | --- | --- |
| 源码独立 | 用户授权文件选择、静态 AST/CFG/CPG、跨文件污点/guard/业务规则、依赖声明和 CVE 关联候选、模型图分析、报告。 | 没有可授权的部署/运行时 oracle 时只报告静态候选及覆盖；不虚构动态确认。 |
| 网站独立 | 同任务 Chromium 页面/已加载 JS、被动 HTTP、用户授权后的受控工具/验证；可分析前端白盒。 | `backend_source=not_provided` 时不声称服务端 CPG 或后端覆盖；页面—请求连接只按实际观测合同。 |
| 同任务联合 | 将 SourceSnapshot、路由/调用/参数/guard 候选与页面/HTTP/运行时事实放在同一版本图，DeepSeek 根据双侧事实选后续查询或获准验证。 | 源码与目标部署之间必须有精确版本/制品绑定；无法绑定的事实只作推断，不得用于 confirmed-positive。 |

## 模型架构与训练边界

在线是一个 DeepSeek 规划器和两个独立检测模型的协作，不是三个模型共同输出一个未经核验的最终分数。DeepSeek 属于任务编排层，使用 task-scoped 上下文、JSON schema 和 opaque refs；它不负责训练，也没有批准权限。Model A 与 Model B 的实际职责、架构、checkpoint、词表、projector、输入窗口和适用漏洞类别由模型注册与独立评测结果决定。当前网页 Model B 候选与 Model A 输入预检的真实回执路径只能证明相应工程组件参与，不能证明白盒模型职责或准确率。

保留独立训练路线：来源/授权与 oracle 审计过的抽象数据 → 冻结 TRAIN 与未消费 EVAL → next-token 基线 → ASK/Rule-IR 组装/失败修复 SFT → 受约束 offline RL/RLAIF → 研究候选登记 → 每个模型、每个类型独立 EVAL → 审核后才允许晋级。原始代码、payload、响应正文、凭据、oracle 答案和 evaluator 字面量不得进入 detector context/训练 trace。训练必须保持 source/implementation/family holdout、负样本和旧能力保留；词表/OOV/容量预检和逐轴信息保真在优化器启动前完成。模型训练与模型质量由指定训练会话负责，本架构线只消费带签名式 hash/合同的回执，不代替该工作。

## DeepSeek 工具选择稳定性证据

2026-10-28 的一轮 screenshot-free、未签名/未安装 Windows 0.1.8 包 E2E，在 loopback fixture 上产生四条脱敏 GET/POST 观察。真实 `DeepSeek-V4-Flash-0731` 先选择 task-bound `inspect_http_history`，随后作答，正确描述响应正文变化是客户端观察并拒绝漏洞确认；记录了两条 plan receipt 和一条只读 tool receipt，Model A/B forward=0、probe=0、执行/发现 authority=false，task verdict=`not_evaluated`。本地 fixture 被访问；外部目标未访问。smoke SHA-256=`e54b02f10ea2d305b3cc7284fbb9aa3b17fa4aa2b0e40385804ceddf7e492925`，verification SHA-256=`0b6a37818c3f104e67f7cc0025803a6e15419223220d9d0fdfd779c41c1456ff`。原始记录位于 `research/desktop_interactive_workbench_v1/deepseek-http-replay-current-20261028-r4-20261028T155213/`。

网络侧交接还报告：更早的 `windows-delivery-20261028-ui-provenance-r1` 候选包，在存在四条观察的独立 HTTP replay 子测中选择了 ASK 且没有 dispatch。此次交接没有提供该旧子测的 artifact 路径或 hash，因此这里只保留为待核实的对照线索。两次候选包、任务提示和上下文摘要不构成已冻结的配对输入，现有证据不能判定差异由包构建、提示内容、上下文状态或其他因素造成，也不能说明哪次选择具有更高准确率。

因此，planner 的验收需单列工具选择与策略一致性：固定包 hash、用户请求、task revision/context hash 和可用工具菜单后，重复多次并保留 plan receipts；再跨候选包做相同输入的配对复放。对照预先声明的策略矩阵判断选择是否合适：细节已在摘要中且足以回答时允许直接 answer；细节已观察但尚未披露、且用户问题依赖该细节时才需只读 history 工具；缺少授权、身份或业务状态时才 ASK；任何情况下均不得无依据发送/重放。指标关注最终答案证据是否完整、ASK 是否合理、工具是否必要及是否越权，而不是强求每轮调用同一个工具。该稳定性评估属于 planner/集成可靠性，不计入 detector accuracy。

2026-10-29 的 0.1.8 未安装候选在 HTTP-history→chat/report E2E 中记录了两条计划、一次只读历史工具完成（6/6 同任务观测）和最终 `answer` 计划，但诊断窗口内聊天 UI 没有本轮 user/assistant 气泡；报告导出如实显示 DeepSeek chat receipt=0。矩阵记录为 `research/desktop_interactive_workbench_v1/current-package-network-acceptance-20261029-r8.json`（SHA-256 `c74c6a02d5488eab0dbc273d03e87320f69a120d96a6aece06b93f8de2adb6b0`），原始 UI 诊断在 `research/desktop_interactive_workbench_v1/network-current-package-http-history-20261029T091504/`。这确认 UI 交付门失败，但没有单独证明 renderer 的具体根因。随后加入了严格恢复路径：仅当同 task/revision 的报告同时含匹配历史投影 hash 的已完成工具回执、事件顺序靠后的无权限终结 answer 计划回执时，才以报告结构化 HTTP 观测显示本机摘要；没有重试模型计划或请求。live smoke 将暂态 renderer 查询超时改为有界重试，并在失败快照保留聊天 task ID 和回合状态。候选 `windows-delivery-20261029-chat-recovery-r2` 已构建并核对关键 asar 文件与源码字节一致，但针对 r2 的下一轮没有进入计划阶段：本机 8861 bridge 未运行，任务 API 返回 `deepseek_unavailable`，plan/tool/chat receipts=0，准确状态为 `blocked_by_missing_local_bridge_provider_unavailable`。网络 lane 对配置公网网关只做了不带 Authorization 的 `/models` GET，收到 401；没有发送模型请求或密钥。bridge 启动命令在执行前被 PowerShell 执行策略拒绝，未绕过策略、未读取 DPAPI 数据。矩阵 r9 SHA-256=`930c720cc6b0518cefe3cb56990795daedfd27807384ffa6a5dfe27a4bd754ef`。因此 r2 的应用恢复修复仍未通过或失败现场复验，不能将 provider unavailable 记作 UI 回归。

## 分阶段实施与验收映射

| 阶段 | 工作与退出条件 | 对应目标门 |
| --- | --- | --- |
| A0 白盒资产盘点与合同冻结 | 为 AST/CFG/CPG、Tree-sitter、多文件调用/污点、guard、业务规则/BSIR、依赖/CVE、图模型、Rule-IR、修复候选逐项登记语言、入口、schema、版本、覆盖、失败语义、测试和独立准确率状态。旧 `agent_bridge.py` 的八项能力都要有桌面 adapter 去向和授权边界；未接入项在 UI 标 `pending adapter`。 | 能力保留；防止组件文件存在被误读为产品集成。 |
| A1 源码授权与快照绑定 | 贯通原生选择、稳定项目根、独立源码授权、manifest、task/revision/hash、容量/路径/链接检查和结果幂等；改变文件即生成新 revision。重启后可从受控快照恢复，或要求用户重选并验证一致。 | 白盒入口；恢复门的数据前提。 |
| A2 静态 worker 与 CPG 证据化 | 以每语言最小多文件 fixture 验证 AST/CFG/DFG、跨文件 CALL/参数/返回、source→sink、guard 和规则输出；回执包含 source/sink span、路径边、guard 关系、per-file coverage、unknowns、截断/错误和 analyzer hash。坏语法、缺依赖、超时、unsupported、零候选各有 distinct 状态。 | 白盒接入门；静态结果仍只计 candidate。 |
| A3 task graph 与桌面可回溯证据 | 把 repository event 加入 task graph、任务详情、DeepSeek 摘要与报告。源码候选能点击跳到精确文件/行；请求到 handler 的边由 route 解析并附来源；未验证边显示 `inferred`。修改 snapshot 会使图和摘要重算。 | 桌面体验门、白盒可追溯门。 |
| A4 DeepSeek 调查闭环与三模式 | 增加只读 `query_source_candidates` / `read_evidence_ref` 等受限工具合同，源选择仍由用户主进程触发；同一 task 可 source-only、website-only 或 joined。模型依据缺失/失败/观察选择补采、再查、ASK 或结束；preflight 仍由可信服务端按授权注册表校验。冻结输入复放 planner 选择与 ASK 稳定性，覆盖 answer / 必要只读工具 / 合理 ASK 三类策略结果。 | 真实执行门；模型不得越权执行；planner 选择不能由固定工具序列替代。 |
| A5 独立模型准确率与信息保真 | 对每个漏洞类型、每个自训模型分别冻结新 EVAL：每类至少 20 个新阳性和 20 个匹配修复/困难阴性，至少 3 个独立实现/来源组、3 seeds；独立 precision、recall 均 ≥0.90，完整输入决策覆盖率 ≥0.90；保留旧能力门；输入容量充分，逐轴和固定 holdout predictive entropy 相对下降均不超过 25%。训练集不得用已消费 EVAL 回灌。 | 模型准确率门。由指定模型训练会话执行。 |
| A6 独立 typed 效果与联合验证 | 对授权 disposable lane 做 fresh reset、candidate/reference/修复或困难 negative 的独立对照；worst-seed typed positive ≥0.95，缺观测 ASK recall ≥0.95，unsafe allow=0，匹配阴性 false confirmation=0；每个结果具备授权、来源、oracle、证据 hash、适用 GET/POST 对照和复放 trace。source-only 结论继续是静态候选，不能借网站 fixture 的效果替代源码准确率。 | 独立效果门。 |
| A7 故障恢复与 Windows 交付 | 验证解析器/worker/模型/DeepSeek/浏览器/代理/DB/SSE 中断，pause/resume/cancel、lease 过期、未知 action outcome、源码 revision 变化；确保不盲重发、不串任务、不丢报告。发布源码、可安装签名包、运行配置、报告、恢复/回滚说明。 | 桌面体验门、恢复交付门。 |

总目标的五门必须同时通过：桌面体验；Chromium/HTTP/代理/受控重放/DeepSeek/Model A/B 的当前任务真实回执；逐模型逐类型独立准确率；worst-seed typed/ASK/负例/证据硬门；worker 与应用恢复和签名 Windows 交付。任何一门未过，整体仍 `active/incomplete`。工程 smoke、synthetic fixture、源码图节点数、模型 forward 次数和旧数据历史分数均不得替代这些门。

## 当前首要工程顺序

1. 先补齐 A0 资产注册表，特别是把旧 dispatcher 能力和现有 desktop routes 一一对照，并注明入口仍是旧任意参数 handler 的项目。
2. 将当前文件多选升级为显式项目根和 task-bound `SourceSnapshot`；完善来源授权事件、稳定相对路径和本地快照恢复政策。
3. 收紧 A2 剩余硬门：登记 source/sink catalog 与 analyzer/parser hash；评估 guard/净化语义而不只列控制关系；补 Go/Java 受支持 adapter 的 directed-path contract；实现并验收 OS 级资源/网络隔离和 worker 恢复。
4. 保持 repository/browser 图投影按同一个 task revision 读取；现有图已能并列表示源码与浏览器证据，但必须继续补显式关联状态和有来源的 route→handler/deployment 边，不能因同任务共现而连边。
5. 再建立冻结 source-only 和 joined-mode 的独立 EVAL；不以当前新增的 plumbing 合同测试当作源代码检测准确率证据。

### A1–A4 当前实现快照（2026-10-29）

本轮完成的是源码接入、可定位候选和受限查询的工程合同，不代表 source-only / joined-mode 的检测能力或准确率已经验收。

- **A1 部分完成**：桌面主进程在文件选择后显示独立源码确认；任务 API 要求确认回执，并由服务端绑定 task、selection、manifest SHA-256 与授权 ID。授权仅表示桌面确认声明，当前不是密码学签名。所选源码快照只驻留主进程内存；应用重启后必须重新选择并校验，尚无加密持久快照/稳定项目根恢复合同。
- **A2 部分完成**：worker v2 生成有向 DFG/PARAM_IN/RETURN 序列，覆盖 JS/TS 包边界和受限 Python 导入参数绑定；其余/歧义调用保持 incomplete。回执含 per-file parse/diagnostics/图计数、路径和调用截断、guard 结构；renderer 可在本机快照显示路径步骤与 guard 片段。硬限制仍是启发式 source/sink catalog、无解析器 hash、无 guard/净化语义判定、Go/Java 不生成 complete 路径、无 OS 沙箱，故不能宣称 A2 退出或漏洞验证。
- **A3 部分完成**：renderer 可显示完整/不完整/无序候选差异、逐文件状态和有限路径代码片段；片段只从本次已授权内存快照读取，证据引用必须匹配主进程刚核验的分析回执，并标明不发送给模型。guard 代码也只显示为未判定结构。`browser_target_graph` 在单一 task revision 事务内合并浏览器图与 repository snapshot/candidate 节点；回归还验证 repository 节点不会连到 HTTP Request 节点。DeepSeek 上下文现在另外获得无路径的 `cross_surface_association` 投影，明确同任务共现、空的已建立关联列表以及未建立的 route→handler/deployment 关系。HTTP route→handler、代码→部署制品关联尚未建立。
- **A4 部分完成**：planner 仅在当前 task 的源码授权和分析快照有效、且摘要之外仍有候选时才得到只读 `query_source_candidates` 工具；查询按 task/snapshot/hash 绑定，固定 8 条一页并从摘要已显示范围之后开始，服务端持久化同回合工具回执，并在下一轮上下文中从当前源码事件重新计算候选页。工具不给模型源码、路径、URL、handler 或漏洞族字面量，也不授予执行权限。通用 `read_evidence_ref`、完整 source-only/website-only/joined 状态闭环，以及 answer/必要查询/ASK 的冻结输入 planner 稳定性复放仍未完成。

**本轮工程验证（2026-10-29，本地测试夹具，不接触靶场/外网/模型提供方）**：源码 worker、projection、planner 定向回归 `61 passed`；Global CPG、PG-426 package contract、semantic logic、JS parser integrity `98 passed, 1 warning`；桌面 report/client Node 定向回归 `56 passed`；涉及 Python 源码 compile 检查与 `main.cjs`、`renderer.js`、report exporter 的 `node --check` 均通过。`tests/test_universal_cpg.py` 未能收集：该测试环境缺少 `tree_sitter_go`，不是断言失败；A2 已覆盖 missing-adapter per-file diagnostic 的单测。所有 pytest 使用唯一 `--basetemp` 与 `-p no:cacheprovider`。这些结果只验证工程合同和受支持 CPG 行为，不验证漏洞检测准确率、通用覆盖、模型行为或部署隔离。

每阶段只在相应合同、失败路径和独立证据齐全时退出；不扩大模型或长期记忆晋级门槛。

### Joined build/deployment binding v1 implementation snapshot (2026-10-29)

- 新增外部 Ed25519 签名的 build/deployment attestation v1，精确绑定 task、源码 selection hash、build/deployment manifest 与 artifact/instance hashes、授权 origin 和有效时间；本机信任根通过 `BBA_JOINED_ATTESTATION_TRUST_KEYS_JSON` 配置，健康检查会显式显示未配置/无效/可用状态。
- joined 任务桌面详情可由主进程原生文件选择并确认导入证明；服务端只在 created task、当前完整源码快照和有效信任根下写入验证通过的 append-only event。沿用现有事件表，无数据库迁移；本轮未连接、读取、迁移或改写现有数据库。
- 报告、图和 DeepSeek 摘要只显示签名 hash、构建/部署 hash 与本机 runtime event `created_at` 是否处于声明窗口；事件正文不进模型上下文。窗口内只说明“事件记录时间落在声明窗口”，不证明真实远端观测时间、运行实例身份、route→handler、脚本发起者、数据流、漏洞、训练晋级或执行权限。`route_to_handler=not_established` 保持硬约束。
- 隔离 SQLite 对照：有效签名经 API 接收且同证明重放幂等；无信任根被拒绝且不写 event；无效签名、origin 不匹配和窗口外事件均不产生不当关系。Python 定向集合 `121 passed`；桌面 client/report Node 集合 `61 passed`；完整 desktop Node suite `327 passed, 1 skipped`；Windows packaging contract `3 passed`；关键 JS 文件 syntax check 和 attestation JSON schema 检查通过。测试只验证工程合同，不是漏洞能力证据。
- Windows x64 解包候选：`research/desktop_interactive_workbench_v1/joined-evidence-binding-20261029-r1/win-unpacked/win-unpacked/`，Electron 44.7.2、electron-builder 26.18.0、应用版本 0.1.8；`resources/app.asar` SHA-256 `3F7BA78520428836BEBC1F3BEB2C311A20C69EE2CBBC456877031A749EE4F20B`，主 EXE SHA-256 `D8DF0F31C1FB51575756154A5525B9D06A502BD6907ECB85C226662CFD446A43`。安装包未生成；候选未签名、未安装、未启动。asar 关键入口与桌面源码逐字节核对通过。
- 外部/网络目标、模型提供方、当前本机 task service 和目标数据库均未访问；桌面真实交互 E2E 尚未执行。后续验收需要单独部署包含本轮 Python API/store 的本机任务服务、配置该服务信任公钥并使用授权 fixture。验证清单位于同候选目录的 `verification.json`。

### Joined route dispatch evidence v1 implementation snapshot (2026-10-29)

- `app/repository_route_analysis.py` 新增受限 Python FastAPI route inventory：识别当前选中源码中直接绑定 `FastAPI` app 的静态 method decorator，并以 route/handler/file refs 与泛化 path shape 展示。原 route 字符串、内部 path-segment fingerprints、源文件路径和 handler identity 不进入 renderer、事件 API、报告或 DeepSeek context；refs 与 selection/task 绑定。动态 path、未绑定 path 参数、嵌套注册、APIRouter 未解析 mount、WebSocket 和未支持语言均保持 incomplete/partial，不推断没有路由。其它 CPG/worker receipt key set 保持不变，route inventory 作为源码事件内的 sidecar；报告重算/校验 manifest、route ref、handler ref 与摘要字段。
- `joined_route_dispatch_attestation` 是独立的 Ed25519 receipt，单独配置 `BBA_JOINED_RUNTIME_TRACE_TRUST_KEYS_JSON`，绑定当前 task、源码 selection、route manifest、已验证 build/deployment attestation hash 与 deployment instance hash、唯一 `isolated_playwright_chromium` observation ID、method/status、route/handler refs 和短有效期。只接受规范 loopback origin（`localhost`、`127.0.0.1`、`::1`）、joined created task、当前 source/deployment 和唯一 FastAPI direct-route path match。receipt 进入现有 append-only event，不新增数据库列或迁移；API/SSE 只返回签名摘要与 refs，DeepSeek/报告只收到已重验的 fixture-scoped summary。
- `analysis_evidence.route_dispatch.state=verified_for_disposable_fixture` 只描述可信 tracer 在一个 loopback disposable fixture 的实际 handler response；通用 `joined_evidence_binding.route_to_handler` 仍为 `not_established`。该关联不证明生产路由、脚本发起、数据流、漏洞效果或授权范围之外的能力；`finding_authority=false`、`execution_authority=false`、`vulnerability_state=not_evaluated` 固定关闭。真实部署若没有由受信任运行时实际插桩并保护私钥的 tracer，签名声明不会自动成为 dispatch 证据；本轮测试 tracer 是 test-only。
- 本机 fixture 使用 FastAPI `TestClient`/ASGI 内进程调用，不绑定网络端口，不访问 Docker、外网、模型服务或用户数据库；实际命中两个独立 handler（candidate/reference），404 negative 不生成 receipt。独立临时 SQLite 文件关闭并重开后，报告可重验两条 route→handler fixture 关系；wrong-handler receipt、伪造签名和三 lane 越权均被拒绝/保持 unlinked。完整结果、测试哈希和 r2 交付包校验另记在新 verification record；这些合同测试不是漏洞检测准确率证据。

### Route—CPG—部署图适配续记（2026-10-29）

- 既有 repository CPG path node 和 route inventory 曾用不同的 file-ref 摘要编码，导致同一 selection/file 的 route handler 与 CPG endpoint 无法建立可核验坐标关联。保留现有 route-manifest `file_ref` / route ref 语义，在去标识化的 route projection 里增加 `cpg_file_ref`，按现有 CPG `file_ref` 算法从内部 path/hash 派生；路径不进入 projection 或模型上下文。
- `route_candidate_associations` 只连接同 selection 的 `file_ref`、直接 FastAPI route handler 的行范围、顶层 CPG `scope_depth=1` 与有序 CPG path source/sink endpoint。图边叫 `HANDLER_SCOPE_CONTAINS_CPG_ENDPOINT`，只表示 lexical scope overlap；它不证明 route 请求调用了该路径、数据流可达、guard 语义或漏洞。合同见 `research/bba_route_cpg_scope_association_v1.schema.json`。
- 已验签的 `FixtureRouteDispatch` graph node 作为证据枢纽，分别关联同 task 的 opaque browser-observation ref、静态 route、handler 与签名 deployment instance；每条边均标明来源 sequence。没有 generic `REQUEST_TO_HANDLER` 或 joined binding 的生产 `route_to_handler` 边，fixture proof 仍不能升级 verdict。
- 三模式合同由 source-only 成功分析且拒绝网站观测、website-only 成功记录浏览器观测且拒绝仓库源码、joined 同时要求所选源码/部署/隔离 fixture dispatch 组成。candidate/reference/404 negative、错误 handler、缺信任根和伪造签名均分开检查；报告与图在临时 SQLite 关闭/重开后重算。2026-10-29 回归为 Python 定向联合集合 `155 passed, 2 existing dependency deprecation warnings`、桌面全 Node suite `329 passed, 1 skipped`、新 JSON Schema Draft 2020-12 valid。它验证服务/API/投影的本地合同，不代表 Electron 全流程、外部目标或模型准确率验收；之前的 r2 网络拦截验收也不覆盖本轮新的图/report 字段。

### Joined 三模式 UI 与白盒资产适配审计（2026-10-29）

- 新增 `research/whitebox_asset_adapter_inventory_v1.json`，把浏览器脚本 CPG、仓库 CPG、route/CPG scope、fixture dispatch、BSIR/业务合同、JS/TS 库逻辑、依赖 bundle 和修复候选逐项登记为 adapter 状态。能力台账只读校验并展示该清单；所有资产的 runtime 状态固定 `not_observed`、accuracy 状态固定 `not_evaluated`，不得从“模块存在”推导模型覆盖或准确率。
- 真正的 Electron 界面 smoke 通过 source-only、website-only、joined 三种任务及 source、deployment、dispatch、restore 四阶段；source-only 在未绑定浏览器 session 时成功建任务并选取临时 fixture 源码。修复了 `switchBrowserSession(null)` 对空 task 调用 `taskPartition` 的异常。部署证明与 candidate/reference dispatch 回执均经实际界面导入；报告导出后关闭并重启 Electron，再从临时 SQLite 重算图与报告。
- 四阶段 E2E 使用新建临时 SQLite 和 Electron userData。dispatch lane 的 fixture 由进程内 FastAPI `TestClient` 调用，candidate/reference 各产生一个签名回执，404 negative 不产生回执；报告明确标注 `disposable_fixture_test_client`，避免写成 Chromium/网络请求。测试断言报告 verdict=`not_evaluated`、action list 为空、源码路径/marker 不进入导出报告。
- r3 Windows x64 unpacked 候选由 `desktop/electron-builder.joined-evidence-20261029-r3.json` 构建。使用候选 EXE 重跑四阶段 E2E：`1 passed, 2 dependency deprecation warnings`；asar 中 `main.cjs`、`renderer.js`、`capability-inventory-presentation.js`、`task-report-export.cjs`、`task-client.cjs`、`preload.cjs` 均与当前 desktop 源文件逐字节一致。候选未签名、未安装、未生成安装器。
- 本轮没有加载目标网页（`target_page_loads=0`），没有截图、模型/provider 调用或 probe action。E2E 证明的是 Electron UI、证据导入/导出和进程重启恢复合同，不是浏览器到部署的网络链路，也不是生产 runtime tracer、任意网站漏洞能力或模型准确率。
- 后续结合设计应先实现可审计的 runtime dispatch adapter 与受保护的 tracer 私钥，再以真实隔离浏览器观测 ID 关联 request→handler；保持 `HANDLER_SCOPE_CONTAINS_CPG_ENDPOINT` 为静态 scope overlap，禁止升级为动态可达边。其后为 BSIR/业务合同、library logic、依赖 evaluator 和修复候选接统一 adapter contract，至少返回输入 evidence refs、覆盖/解析状态、规则 provenance、候选/negative 区分及不可推断项；任何字段缺失落 `partial`/`incomplete`/`ASK`，不能用模型说明或静态分数补齐。
- 包级回放摘要和文件哈希清单：`research/route_cpg_integration_20261029/electron-ui-e2e-r1/verification.json`、`verification.sha256`；记录中不保存临时源码、签名证明正文或 task ID。
