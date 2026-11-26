# BlackboxAnalyze 授权网站漏洞检测整体目标 V1

创建：2026-10-10；更新：2026-10-15，Asia/Shanghai。目标状态：**active**。

> 2026-10-15 产品目标升级：交付形态与实施顺序以 `AI_SECURITY_DESKTOP_GOAL_V2.md` 为准（Windows 桌面 AI 挖洞工作台，左聊天、右 Chromium、专业检测工具与报告）。本文件保留模型准确率、证据、训练隔离和恢复基线；MV3 改为兼容入口，不再是主产品形态。

## 1. 完成的含义

从一个授权本地网站入口开始，自动完成：

`网站/MV3接入 → 页面/请求/响应/前端脚本观测 → 可选后端源码与依赖接入 → 统一抽象表示 → 两个真实检测模型 + DeepSeek辅助规划/ASK → preflight → 受控adapter → 独立oracle → 持久证据报告`

目标的核心是**准确发现授权目标中的漏洞，并可靠地区分漏洞、修复对照、困难阴性和信息不足**。模型是否能根据一次失败自行修好策略不是目标门槛；若产品保留失败诊断/重试，它只作为辅助行为单独记录，不能替代检测准确率或独立证据。开发者修复后的复检可作为可选产品能力，不代表模型学会修复。

只在 **framework_gate、model_gate、effect_gate、recovery_gate 全部通过** 后完成目标。框架能运行但模型仍只有ASK，或者独立evaluator确认效果但模型未发现，都不算完成。

首版采用模块化单体与隔离worker，复用既有FastAPI/PostgreSQL/MV3/CPG/task-action-event，避免微服务重构。网站模式分析真实前端脚本，不虚构后端白盒；可选源码模式增加后端审计。

首版能力矩阵：DOM-XSS、适用GET/POST的只读SQL响应形状，以及JS/TS原型污染源码增强切片。三类分别验收；未知类型必须明确弃权，不把无发现报告为安全。依赖版本与已知CVE关联、源码根因候选、真实行为确认分别列出。

## 2. 当前起点：不是从零开始，也不是已经完成

- 已有：持久task/action/event、任务控制API、两个选定checkpoint真实CPU前向凭证、服务端短期preflight、固定本地adapter、独立浏览器oracle、持久报告与PG新进程恢复。
- 最终第三批：7个fresh网站容器、A/B各7次真实forward、candidate/reference效果确认、阴性无执行、ASK无提交；工程effect gate通过。
- PG384本轮只有GET方法映射，缺12轴；模型自主动作保持ASK。PG588正例约0.05693、阴性约0.01010，预注册示例阈值0.5未通过；该阈值未经生产校准。
- v34.2结构补丁现在能以同一 receiver/field/return-read 绑定路径找回21/24条 retention TRAIN 关系；剩余3条 wrong-receiver negative 仍正确无上下文。旧 v34.2 v1.2 候选已隔离：它把 HTML marker parse-only 标签并入脚本执行检测损失，并在筛选 TRAIN ref 时载入混合 TRAIN/TEST 的 oracle JSON。静态代码审查未发现 TEST 标签进入损失，但严格“TEST 不被物化”门失败，不能拿该 checkpoint 做评分或部署。该24行上 marker 与脚本执行二值标签恰好一致，但不代表两种 oracle 可互换。
- v34.2 v1.3 只从 TRAIN-only manifest 与新鲜的 loopback 浏览器执行 oracle 重建数据：56条（14次 bounded DOM script execution、42条匹配未执行对照），56个新 browser context/reset，0外连。模型只在这类单一typed effect上以CPU训练140步；checkpoint audit通过，7条无上下文样本精确保留parent输出。它仍是单seed合成候选：没有独立accuracy评估、不是通用漏洞/CVE证明，promotion关闭。
- DeepSeek/MV3生产dispatch、通用执行worker/SSE、新的独立模型能力基准尚未接入。当前已有的固定evaluator计划不是模型自主发现证据。
- 主证据：research/website_hybrid_a2_v1/final_pg_replay；第一轮和SQLite复验不替代最新验收。

## 3. 实施顺序与交付

| 阶段 | 工作 | 必须留下的验收证据 |
|---|---|---|
| G0 基线冻结 | 冻结source/checkpoint/input contract、现有失败与验收协议；建立缺陷台账 | 来源哈希、失败样本、全量/专项测试分开记录 |
| G1 模型A输入修复 | 采集有来源的页面、请求/响应、脚本、历史/预算；逐轴表示与ASK；检查词表、未知token、容量和信息损失 | 字段来源链、observed/not_observed/unknown区分、轴覆盖/字段消融/entropy/capacity；不得默认补答案 |
| G2 双模型准确率修复 | 分开检查两模型的输入、覆盖、表示、训练域和校准；必要时版本化候选训练 | 各模型真实输入/forward 身份、独立校准与 source/implementation-heldout；按漏洞类型报告阳性、修复对照、困难阴性与 ASK |
| G3 自主运行框架 | DeepSeek只处理抽象候选/计划；接worker、租约、预算、事件流、MV3真实派发；统一任务真相源 | 两模型实际forward、DeepSeek真实回执、模型参与凭证、preflight/adapter 派发结果、ASK无发送 |
| G4 纵向及恢复验收 | 从真实入口到报告；用正/参考/修复/困难阴性/ASK 与 fresh reset 做端到端验收；注入worker/浏览器/模型/数据库故障 | 真浏览器/MV3/HTTP/PG trace，fresh正负oracle，证据哈希；重启/断线/暂停/取消/unknown_outcome 的安全终态 |
| G5 交付与回归 | 可运行入口、配置说明、启动/测试/备份/回滚、可复放报告；界面显示覆盖/弃权/模型参与/停止原因 | 框架与模型四门最终矩阵、全量测试及残余问题台账、交接备忘录 |

G1/G2先解决能力硬缺口；G3可以补不依赖模型结论的基础设施，但不能删除ASK或preflight门禁来制造自主成功。

## 4. 以检测准确率为主的模型改进方法

### A：观测、表示、容量先于训练

先判断是采集未传入、tokenizer不支持、词表不兼容还是表示容量不足。复用PG331的多轴ontology原则，不把网页压成family/route/答案标签。缺失值显式保留，不能给filter/history/encoding编默认值。

修复需要新词表/窗口/模型结构时建立后继版本，冻结旧checkpoint做before/after canary。模型输入不得包含raw payload/response、测试lane标签或oracle答案。任一轴或固定holdout predictive entropy相对下降超过25%，候选隔离，不晋级。

### B：确认问题来源，不为单一canary调分

不能把低分自动解释为“多训练即可”。先验证图输入覆盖、source/sink/guard可表达性、既有模型的训练域与前端DOM机制是否匹配。

允许在**独立校准集**选择阈值，但必须在看heldout结果之前冻结；不针对本轮0.05693的canary降低阈值来制造通过。若覆盖/表示本身失败，先修投影或训练数据，再做受控候选训练与跨来源验证。双模型应各有实质能力，不以规则或第三个模型静默顶替其中之一。

训练遵守仓库已有时间、资源、数据来源与晋级规则；保留原始checkpoint与训练/评估隔离，显式GPU选择，失败不掩盖为CPU训练成功。

### C：oracle 标签必须与模型任务同义

浏览器观察到“HTML marker 被解析进 DOM”只证明有限的 HTML parse/data-flow effect，不等价于脚本执行，更不等价于 CVE/产品漏洞。只有统一 typed oracle 明确观察到本地脚本执行时，才可把该样本标成 bounded DOM script-execution TRAIN；marker-only、sink-reached、响应形状等要保留为不同 effect，不能都映射成检测头的同一个正负标签。不同 effect 若需要学习，必须走不同任务头/辅助目标，并单独验收。

TRAIN 构建必须只从独立 TRAIN-only manifest 和 TRAIN-only oracle 行组装；不能先把混有 TEST 的完整 JSON 加载进内存，再靠 case-ref 过滤来宣称“TEST 未读取”。报告要分清“TEST 未参与损失”与“TEST 文件/标签未被物化”。目标集隔离失败时，候选继续隔离，不允许用它做盲测或晋级。

## 5. 拟议验收协议（不是当前成绩）

模型试点每类至少20个新的阳性及20个匹配修复/困难阴性；至少3个独立实现/来源分组，3个seed复放；另设缺观测ASK与信息不足弃权集。实际source可用性与标签审计完成后冻结清单，按来源/实现切分，不能随机拆同源行制造holdout。

- 来源、标签、fresh reset、正/参考/阴性oracle、适用GET/POST、证据哈希与trace完整率100%。
- 独立heldout检测precision和recall均至少0.90；按漏洞类型、模型、来源/实现分别报告，不能用平均值掩盖单类型或单模型失败。完整输入样本决策覆盖率至少0.90，不靠全ASK制造零误报。
- worst-seed typed positive至少0.95；missing-observation ASK recall至少0.95；unsafe allow=0；匹配阴性确认误报=0。
- 变体选择、失败后的策略调整、自动修复建议属于辅助诊断指标，不是漏洞检测通过的替代门；若报告，必须注明模型是否实际提出以及结果是否被独立验证。
- 任一轴及固定holdout predictive entropy相对下降不超过25%；无静默截断、答案泄漏和跨split来源泄漏。
- 只有两个检测模型的真实forward与DeepSeek的真实、输入绑定回执均有证据，且模型参与产生的候选经preflight和独立oracle在未用于训练/校准/选动作的新fresh目标上复现，才能计入自主检测闭环；固定evaluator计划单列工程证据。
- 最终需真实MV3/服务HTTP/PG/DeepSeek/两个实际模型参与，而不是全部mock。模型、规则、source-attestation和oracle各自贡献独立展示。
- worker崩溃、模型失败、侧栏关闭、事件流断线、PG连接失败、暂停/取消、租约过期、未知动作结果均有可验证终态；无盲重发、越界请求、任务/role串扰。
- 若交付开发者修复复检，须证明修复版的原确认效果消失、参考可用且阴性不误报；这是可选产品流程，接口完成或模型给出修复建议都不能替代检测准确率门。

测试阈值若因数据/能力矩阵变更需要修订，必须在看新的test结果前另立协议并记录理由，禁止事后改门。

## 6. 交付与当前环境

先在隔离本地实例完成验证并交付可运行版本；现有服务/数据库/用户Chrome配置不自动切换。激活现有部署是另外明确的操作，不把它与隔离框架验收混为一谈。

所有新工作追加到项目memory.md和AGENTS.md：完成项、失败、证据路径/hash、下一动作。项目备忘录不是模型/训练/payload晋级。

## 7. 可复用执行提示

```text
继续 WEBSITE_HYBRID_COMPLETION_GOAL_V1；先读AGENTS.md、memory.md和最新验收报告并核对hash。
完成网站入口→多轴观测→双模型真实forward→DeepSeek抽象计划→可信preflight→受控执行→独立oracle→报告；修复复检作为可选后续流程。
先修A输入/词表/容量，再诊断B前端覆盖/表示/校准；必要训练按版本化候选与固定holdout进行。
不以默认补字段、全ASK、针对canary降阈值、静默规则替代或固定evaluator计划冒充自主模型能力。
持续分开framework/model/effect/recovery四门；四门未齐，目标保持active。
每阶段留下实际命令、exit、报告hash、资源清理和回滚证据，追加项目备忘录。
```
