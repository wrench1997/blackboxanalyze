# BlackboxAnalyze 桌面工作台

在 Windows PowerShell 启动：

```powershell
Set-Location D:\workspace\blackboxanalyze\desktop
npm ci
npm start
```

`npm start` 只启动桌面 UI，不会启动 Task API、PostgreSQL 或 DeepSeek bridge。持久任务需要现成的本机服务；桌面默认访问 `127.0.0.1:8000`，DeepSeek task-bound 路径使用 `127.0.0.1:8861`。当前服务状态见下方“当前交接状态”。测试仍限明确授权的本地隔离靶场。

## 当前交接状态（2026-10-28，Asia/Shanghai）

- 源码 SQL GET/POST E2E 修复 parser 400 的误报阴性：缺 row-count 的非 2xx 观察现在保留为 `candidate` / `incomplete_response_observation`。真实 DeepSeek + Model A/B 工程链分别跑通隔离 SQL POST 与 GET；每轮 14/14 个 task-bound Chromium 动作、两个 Rule-IR 结果、能力卡和 Markdown 报告都通过。typed Boolean 效果只确认于 disposable fixture，quote-boundary 仍为 candidate；产品结论与模型准确率均 `not_evaluated`。只访问 `127.0.0.1:19793` 的 network-none/no-mount fixture，未触碰用户页面 `19791`、现有 PostgreSQL 或用户 Chrome；截图 API/PNG 为 `0/0`。证据：`research/desktop_interactive_workbench_v1/current-source-live-sql-post-20261028-r2/verification.json`。
- 最新精确包验收：修正聊天 UI 的证据来源标注后，新建的 0.1.8 x64 unpacked 候选通过 screenshot-free DeepSeek → 同源 Chromium 导航 → 两次不同 HTTP 历史投影 → Markdown 报告导出（`1 passed`）。当应用用任务报告补足不完整回答时，标签改为“本机任务报告”，不再误署 DeepSeek；报告仍为 `not_evaluated`，Model B 仅 1 次 legacy 工程 forward、Model A 0 次，不代表准确率。候选未签名、未安装；只访问 `127.0.0.1:19793` 本地 fixture，截图 API/PNG 均为 0。证据：`research/desktop_interactive_workbench_v1/windows-delivery-20261028-ui-provenance-r1/win-unpacked/` 与 `research/desktop_interactive_workbench_v1/current-source-packaged-safe-navigation-history-20261028-r2/verification.json`。

- DeepSeek 失败反馈 E2E：源码和精确 unpacked 候选均通过真实 DeepSeek 失败反馈路径。对任务内 `analyze_current_page` 注入一次测试专用 503 后，DeepSeek 改选只读 `inspect_http_history`（5 条观察）；失败动作没有重发，执行/发现授权均为 false。UI 展示 1 条失败卡、1 条完成卡，回复为“未确认漏洞”；报告 `not_evaluated`，Model A/B forward=0，准确率未评估。源码 E2E 1 passed；精确候选 E2E `1 passed, 7 deselected`（2 条 websockets/Uvicorn 弃用警告）。截图关闭的精确包报告：`research/desktop_interactive_workbench_v1/packaged-deepseek-failure-feedback-20261028-r2/smoke.json`（SHA-256 `176ec6e8c772c785808455009380482cd90b89685a08b9a979c418058af6064c`），报告仍 `not_evaluated`。重启后任务事件流/报告恢复，但 `browserBound=false`、中断动作恢复未测试；不代表浏览器会话恢复。此前精确安装 0.1.8 的 smoke 断言漏读可见标签；这次通过的是未安装 unpacked 候选，不代表 installer/签名交付完成。
- 截图偏好复核：精确候选第一次运行未传 `BBA_SMOKE_NO_SCREENSHOTS=1`，测试 harness 调用了截图 API 11 次并生成 15 个 PNG。我没有打开或展示这些图；对这批本轮新生成 PNG 的精确清理被执行策略拦截，文件仍留在 `research/desktop_interactive_workbench_v1/packaged-deepseek-failure-feedback-20261028-r1/`，没有使用其他删除方法。随后用 `BBA_SMOKE_NO_SCREENSHOTS=1` 重跑，截图 API=0、PNG=0；以后 live/package E2E 显式设置此变量。
- 精确 unpacked 候选还通过三项截图关闭的恢复 E2E：隔离 task Chromium 的加密页面与 cookie 在进程重启后按同一任务恢复；过期 preflight 收敛到 `failed` 且没有探针；过期 action 保留为 `unknown_outcome`，UI 明示不会自动重发。页面只访问一次性 loopback fixture 和临时 Task API，未调用模型/DeepSeek，也未碰现有 PostgreSQL。注意前一条 generic task/report restart smoke 的 `browserBound=false` 是不同路径；这次专门的 session-restore smoke 验证了任务绑定会话重开。证据见 `research/desktop_interactive_workbench_v1/packaged-browser-session-recovery-20261028-r1/`、`research/desktop_interactive_workbench_v1/packaged-interrupted-recovery-expired-preflight-20261028-r1/` 与 `research/desktop_interactive_workbench_v1/packaged-interrupted-recovery-expired-action-20261028-r1/`。Model A/B 测试签名回执只构造过期动作的本地恢复前提，不是真实 forward。
- 已用截图里的任务号 `93fd00cc` 精确匹配到 2026-10-27 的旧包 E2E：`research/desktop_workbench_deepseek_task_chat_v1/packaged-live-dom-post-proxy-r6-20261027/`。该任务把 `127.0.0.1:19791` 作为 network-none、只读、无挂载 disposable DOM fixture 的本机 relay；候选动作记录了 `dialog_count=1`、`expected_dialog_matches=1`，完整 run 的 7 个动作均被观察，matched fresh-reset oracle 对该 fixture 的 typed effect 通过。报告准确率仍是 `false`，Model A/B 各 1 次 forward 属于 `legacy_v1_cpu_engineering_only`；这不是生产漏洞或模型准确率结论。靶场容器已清理、19791 当前无监听；截图是在该 run 中途捕获的弹窗。当前 r2 的单独 E2E 后续验证了活动任务弹窗自动关闭，不能把旧截图当作当前 r2 的运行状态。

- 当前桌面源码与 x64 Windows 候选为 `0.1.8`。未签名 NSIS 安装包：`research/desktop_interactive_workbench_v1/windows-delivery-20261027-dialog-gate-0.1.8-r6/Blackbox Analyze-0.1.8-Setup.exe`；精确 unpacked EXE 与 `app.asar` 哈希见该目录及 9.2.133。安装包已升级到**隔离 staging 安装**以做精确包验收；staging 目录仍沿用旧名 `...0.1.5-installed-r1`，其注册版本与 EXE 哈希已核验为 0.1.8。用户常用安装未改动。
- 0.1.8 修正了 MCP 填表校验脚本语法错误、输入替换/清空验证，以及打包启动时窗口未显示导致的 BrowserView 0×0 视口竞态。源程序、精确打包候选和精确 staging 安装均通过无截图的本机 Chromium MCP 交互：读取、输入/清空、可信点击、本机 POST、返回导航；公共网址和跨源表单覆盖在派发前拒绝，字段值不进入 MCP 投影。
- 精确 staging 0.1.8 又通过同任务 alert 启动竞态 + DeepSeek 聊天/报告 E2E：授权任务开始前保留弹窗，绑定任务进入自动化后关闭匹配弹窗、页面继续；观察与关闭回执各持久化 1 条，原始消息不保存；页面与通知明确标注“客户端脚本效果观察，不是漏洞确认”。DeepSeek `DeepSeek-V4-Flash-0731` 收到 1 条受限观察回执并给出回复；没有工具/执行/发现权。最终任务已取消，报告 `not_evaluated`。附图中的 `19791` 当时无监听；E2E 使用独立的一次性 `127.0.0.1:19793` canary，未直接访问附图页面。
- 验证：`desktop npm test` 295 passed / 1 skipped；聚焦 Python 测试 8 passed / 2 skipped；精确 staging 真实 E2E 1 passed（2 条 websockets/uvicorn 弃用警告）；包归档检查 2 passed。全程截图 API 调用/图像文件均为 0；Model A/B forward=0，准确率未评估，没有漏洞确认。证据总览：`research/desktop_interactive_workbench_v1/task-bound-dialog-deepseek-installed-0.1.8-r1-20261027/verification.json`（SHA-256 `623CAFBC22B74AF6F8F9E7C272086108DB4F38EF5BD89F6155C177279B7C1F63`）。
- 本机 MCP 交互证据：源码 `.../browser-mcp-source-verified-input-r14-20261027/verification.json`；精确安装 `.../browser-mcp-installed-0.1.8-r1-20261027/verification.json`；精确 r6 候选 `.../browser-mcp-packaged-0.1.8-r6-final-20261027/verification.json`。浏览器对话/报告测试结果位于上面的 `smoke.json` 与 `startup-trace.jsonl`。
- 同任务集成 E2E 用临时 SQLite Task API 与一次性 `127.0.0.1` canary；任务、临时 Chromium profile 与测试进程已关闭。已有 DeepSeek 端口 `18001`/`8861` 未被停止；常用安装与既有 PostgreSQL 未触碰。签名发行、当前 Model A/B 能力、独立正负准确率及完整产品目标仍未验收；下方旧版本条目是历史记录，不代表当前 staging 版本。
- 当前源码报告修正后的精确 0.1.8 unpacked 候选 `research/desktop_interactive_workbench_v1/windows-delivery-20261028-current-source-report-r2/win-unpacked/` 已通过 DeepSeek 安全导航、活动任务 JavaScript 弹窗、同任务浏览器会话重启恢复、过期 preflight 失败关闭及过期动作 `unknown_outcome` 收敛的截图关闭 E2E。各路径仍为集成/恢复证据，不代表检测准确率；该候选未安装，避免覆盖当前已注册的同产品 staging 安装。完整证据见 `research/desktop_interactive_workbench_v1/packaged-current-source-safe-navigation-report-20261028-r2/verification.json` 与 `research/desktop_interactive_workbench_v1/current-source-report-r2-recovery-20261028/verification.json`。

### DeepSeek 导航后刷新同任务 HTTP 历史（2026-10-27；已纳入 0.1.8）

DeepSeek Agent 现在可在一次对话中按需重复调用只读 `inspect_http_history`：只有当前任务的脱敏历史投影哈希变化时才允许刷新；相同/缺失哈希会抑制重复检查。若页面导航后模型直接回答，系统最多提醒一次重新考虑，仍由模型决定是否调用工具，不强制派发。真实本地 DeepSeek E2E 的回执顺序为 5 条历史 → 同源导航 → 7 条新历史 → 回答；两个历史投影哈希不同，所有计划/工具回执仍无执行权与发现权。最终报告保持 `not_evaluated`，模型准确率未评估。

无截图验证：live Agent `research/desktop_interactive_workbench_v1/history-refresh-live-agent-20261027-r7/verification.json`（SHA-256 `C6B92EAC5679B37C499E21D71869EB7BBC3512A8D0EE516CEE255D3352CAEA18`）；smoke `.../smoke.json`（`91603F41FE189A04FB2A1044AA053C5ECAB7E5A222BB4C935DCCA76EA98312FF`）；restart recovery `.../restore-smoke.json`（`C8E0B84BE846C4E1901F66921F8EC18356903DDC225E8E8B7C86D2447172E22C`）。原专项 Node 套件为 281 passed/1 skipped，planner + history-refresh Python 套件为 26 passed，真实 DeepSeek/Electron/BrowserView 本地 E2E 为 1 passed。该功能已包含于 0.1.8 r6，精确 staging 包通过对话框任务竞态与 DeepSeek 回执 E2E。Model B `bba-B-return-member-v34.2-v1.3` 仅 CPU forward 1 次、未训练且未评准确率；Model A 预检被词表/未训练 embedding rows 阻断、forward=0。浏览器 alert 标记代表页面脚本效果观察，不是独立 oracle 或准确率证据。

### 历史已安装 E2E 验收候选 — r81（2026-10-23）

最新通过 workspace-only 安装/更新/回滚验收的未签名 per-user NSIS 候选：`dist/windows-delivery-20261023-r81-failure-boundary-smoke/Blackbox Analyze-0.1.7-Setup.exe`（120,508,721 bytes；SHA-256=`786181FA09135E5D3DECB73D9D8D038D484ABC98932C0356DD2335286BB6FEA3`）。对应 unpacked EXE SHA-256=`1893A4C12F6E20ADBD59306B7353F62F978791FA140F9458EAFF98CDCBB51CF0`；`app.asar` SHA-256=`7DD274D45E4E33308F8505BBAA414621F7552CA8EA51975337AC9BBD3D673AAE`。NSIS 与 EXE 未签名；它没有安装到用户常用环境。自动更新、数据迁移回滚和签名发行仍未验收。当前源码构建候选另见下节。

### 历史源码 NSIS 候选 — r7（2026-10-24；未安装）

最新桌面源码已打包为 `dist/windows-delivery-20261024-current-source-r7-nsis/Blackbox Analyze-0.1.0-Setup.exe`（120,519,470 bytes；SHA-256=`EBBCAEFA78952B7F232FC48AC9E2B0B8EC4729FAB6787E68D95C6227EEB1FC96`；`app.asar` SHA-256=`A47567643EE31D796F07F244297443C5B622677A69D3B73652B70290080B754E`）。r7 还拒绝了用标点/NUL 拆开的凭据参数名；代理回归确认请求未到本地上游。打包归档与源码的 7 个关键入口比对通过，NSIS/EXE 未签名；没有安装、启动或目视检查。它只证明当前源码已被静态装入候选包，不替代 r81 的安装生命周期验收，也不构成当前浏览器链路、模型准确率或漏洞检测的证据。完整记录：`../research/desktop_interactive_workbench_v1/current-source-r7-nsis-validation-20261024/verification.json`。

精确 r81 unpacked 程序通过真实 DeepSeek + 可见 Chromium 的隔离失败反馈 E2E：一次性注入的 `analyze_current_page` 来源分析失败写入任务回执后，DeepSeek 选择了不同的只读 `inspect_http_history` 动作，失败动作没有重发。模型最终回复包含未受任务报告支持的长度数值，因此界面以本地结构化 HTTP 历史摘要替代；摘要注明 5 条 GET 客户端观测、未发送/重放请求、未确认漏洞。烟测同时要求无重试建议、无确认漏洞或新网络动作声明、证据边界可见以及报告可导出。E2E 为 1 passed（两条现有 Uvicorn/websockets deprecation warnings）；`npm test` 为 196 passed，失败反馈相关 Node 回归为 41 passed。证据目录：`research/desktop_interactive_workbench_v1/windows-delivery-r81-deepseek-failure-feedback-20261023-r1/`；smoke SHA-256=`3C9E56AF5A3007C8AC53D2BC87DE7BFDF8ECC6B90442C9A4E003977F7114D891`；Markdown 报告 SHA-256=`E62D5966A8BFBBA537178B2EB0C87C753A7070CBB7299992F198B31B3B270DE5`；目检聊天截图 SHA-256=`86131ABDF7429114D646A8B1C857FE2628F9B20BF73F178047C4AD483DD14C55`。

本次只验证任务失败反馈与工作台显示：Model A/B forwards 为 0，漏洞准确率未评估，任务 verdict 保持 `not_evaluated`，没有漏洞探针或生产目标。模型训练/改动留在会话 `01a15c00-a519-7fd0-abb1-9a4f6d5340ba`。整体产品目标仍未完成；独立来源准确率、当前模型接入、持久 PostgreSQL 报告导出和签名发行均未验收。

### 工作树后续 — 网页静态数据流候选可见化（2026-10-24；未打入 r81 包）

源码分析视图现在显示已有同脚本 source→DOM 标记写入候选：脱敏来源类别、脚本序号、源码行列、关系类型和定义跳数。投影严格验证 flow receipt，只展示固定类别/数字，最多呈现 64 条；“未记录、分析不完整、未观察到候选”彼此区分。界面明确提示 sanitizer、完整控制流、异步/跨脚本/后端流和可利用性未评估；目标 DOM 属性未保留；没有候选不表示安全。它是静态定位线索，不是漏洞确认。

验证：Electron `npm test` 为 201 passed；`tests/test_browser_source_flow.py tests/test_browser_source_analysis.py` 为 38 passed；隔离离线 Electron UI smoke=`passed`，真实窗口截图已检查。该展示 smoke 使用合成、静态候选回执，不访问目标、数据库或模型服务（target requests=0、Model A/B=0、DeepSeek=0），因此不构成检测准确率证据。证据：`research/desktop_interactive_workbench_v1/source-flow-ui-20261024-r8/source-flow-candidate-ui.json`（SHA-256 `37547D3726854652B11FB20DAFF005BBA0986B745F1EEBB4DCF08AB6A8725DDF`）及 `source-flow-candidate-ui.png`。r81 安装候选没有重新打包，工作树改动不在该 installer 内。

静态候选现也以 task-bound、去标识化摘要进入 DeepSeek 聊天与 Agent 规划：仅含最多 16 条脱敏路径形状、来源/汇点类别、行列、关系和范围；不含源码、来源哈希或输入值，并显式保留 `finding_authority=false`、`execution_authority=false` 与未评估的净化/控制流。它只可帮助定位或选择只读观察，不会自动变成漏洞结论或探针权限。真实本地 DeepSeek 桥接 smoke 暴露了模型反复建议重做页面分析、检查空 HTTP 历史的问题；服务端现对“有静态候选但没有流量/安全导航/预检权限”的情况生成可审计的确定性答复，计划回执标记 `static_flow_no_available_observation`。该 smoke 使用内存 SQLite 和本地合成源码，没有访问目标、浏览器或持久数据库；不证明模型准确率。独立来源正负对照、当前模型身份/准确率、持久 PostgreSQL 报告和签名交付仍未验收，整体目标 active/incomplete。

### 当前源码扩展 — 显式原型操作的数据流候选（2026-10-26；未打包）

浏览器源码分析 schema v3 在保留既有 DOM 标记写入路径的同时，增加 `__proto__` / 显式 `.prototype` 成员写入与 `Object.setPrototypeOf` / `Reflect.setPrototypeOf` 的窄范围候选；只追踪原型设置操作的第二实参，并把 `JSON.parse` 视为值依赖变换。路径仍是静态候选，不判断动态键、合并库语义、净化、对象可达性、运行时污染或业务影响。去标识化行列、来源/汇点类别和源码摘要可在 UI / 报告呈现，并经 allowlist 进入 DeepSeek 的只读上下文；不扩展 Model A/B 输入词表或宣称训练模型具备此能力。原型污染的独立 typed oracle、fresh-reset E2E 和产品级确认仍未接入。

### 历史 Windows x64 安装验收候选 — r74

历史 x64 per-user NSIS 安装验收包：`dist/windows-delivery-20261023-r74-https-installer/Blackbox Analyze-0.1.0-Setup.exe`（120,503,914 bytes；SHA-256=`269FDE0C89EF72F1DEAD594BEB959EB44FD504055D46772E80D2BC61059D904B`）。它封装的 EXE 与 `app.asar` 分别为 `F3E6F5B915B06DDE108586930EB03E63F4ED344950B9EF5295BA76C8ACC01ACA` 和 `F9B0CED0A06CDF96BC36528D905CACEE2FA31E83CFD0A672CC7133544CB7A47A`，与 r74 HTTPS E2E 候选一致。版本仍是 `0.1.0`；应用和安装器均未签名。

安装到 workspace-only 临时目录后，**由安装副本本身**通过同一主窗口、隔离 Chromium 和固定 `https://127.0.0.1:19793` fixture 的 HTTPS 拦截 E2E：1 条 CONNECT tunnel 解密并转发 6 个请求，1 个范围外请求在本机被拒绝，上游错误 0；5 个暂停请求产生 15 个状态转移，允许与丢弃、GET path/query 和 URL-encoded POST 字段修改均按预期到达/未到达 fixture，脱敏断言通过。`desktop npm test` 为 194 passed；已安装包 E2E 为 1 passed、7 deselected（2 条既有 websockets/Uvicorn deprecation warnings）。NSIS 安装、启动、目视检查和卸载均成功；测试安装目录、匹配的卸载项、快捷方式、应用进程和 fixture listener 在清理后均不存在。截图与完整记录：`research/desktop_interactive_workbench_v1/windows-delivery-r74-nsis-installed-e2e-20261023/`，verification SHA-256=`311C8D0F4E703B3E359C7D06F52CD500729463E531F5501BDAD4AC5E3D198027`。

同一 r74 包内 EXE 随后通过真实 DeepSeek + 可见 Chromium 的 `dom_post` 工程集成 E2E：DeepSeek 实际返回 plan 与 feedback 回执，自主选择 `run_authorized_preflight`（`tool_sequence_forced=false`）；Model A/B 各有 1 条 forward receipt。测试在每个角色使用新的 network-none、只读、无挂载 Node 容器，共记录 7 个 Chromium 动作与 6 个独立 evaluator 角色，并显示同任务自动化卡片和隔离靶场报告。**这些 A/B 属于 `legacy_v1_cpu_engineering_only`，不是当前自训候选；反馈提出 `REPAIR` 但该 matched-oracle run 没有派发模型反馈动作。**该重复使用的工程夹具只验证工作流串联，不是未见来源的准确率评估；`accuracy_evaluated=false`，生产漏洞仍未确认。Electron stderr 另有 3 条 Mojo `WidgetHost` rejected-message 诊断；页面/报告渲染及测试断言均通过，根因未定，保留在证据中供后续 UI 烟测观察。证据：`research/desktop_interactive_workbench_v1/windows-delivery-r74-live-deepseek-20261023-r1/`，verification SHA-256=`122BF85B1C734EF67C68A2DCD5F61ADAFCB89429742C9D62D420D3A0DCFD452C`；最终报告与自动化面板截图已目视检查。

NSIS 安装烟测本身未调用模型；上段是同一包内候选程序的独立 live-run。两个 E2E 合起来证明打包/安装和 DeepSeek 工作流均可在 r74 运行，但仍不证明当前自训模型能力、独立准确率、任意网站检出或完整自主修复闭环。r74 升级/回滚未测；签名仍未配置。模型训练/改动继续留在 Codex 会话 `01a15c00-a519-7fd0-abb1-9a4f6d5340ba`。

### r70 前序 Windows x64 安装验收候选

当前 versioned x64 候选：`dist/windows-delivery-20261023-r70/win-unpacked/Blackbox Analyze.exe`（245,590,016 bytes；SHA-256=`7F0615AE9DDCD29682799BEACB96FDBF468CE0ED2C21732C46A92D70D0B42C01`）。配套 per-user NSIS installer：`dist/windows-delivery-20261023-r70-nsis/Blackbox Analyze-0.1.0-Setup.exe`（120,315,735 bytes；SHA-256=`359AE90F1788AAEE83B99B49BFE25EEE31A202590AC7563827AEBCE281353FE7`；blockmap SHA-256=`BEF9C3D11708096EA81C5CAFAA28EAECD3070560AE2261E41BAFDE507556045B`）。应用与安装器均未签名，产品版本仍是 `0.1.0`。

r70 修复终端聊天摘要：总是附加可信的本地任务回执，过滤不受证据支持的评估状态和结束后动作建议，并修整内部字段泄露；任务页脚同步显示完成状态。`desktop npm test` 为 187 passed；DeepSeek/Chromium 的 focused pytest 为 20 passed、3 个 opt-in skip。

精确 r70 unpacked 程序通过默认自然语言提示下的真实 DeepSeek、可见 Chromium 与本地 `dom_post` fresh-reset matched-suite E2E：DeepSeek 选择 `run_authorized_preflight`，`tool_sequence_forced=false`；7 个受控动作的候选/参考/匹配阴性/ASK 对照由独立 oracle 验收，报告只确认一次性靶场效果。这证明真实规划与工作台串联，不证明通用自主扫描或漏洞检出准确率；`accuracy_evaluated=false`、`model_detection_claim=false`。证据：`research/desktop_interactive_workbench_v1/windows-delivery-r70-live-deepseek-20261023-r2-autonomous/`。

由精确 r70 unpacked 候选构建的 NSIS 已在新的 workspace-only 目录安装、启动、检查并卸载；安装后的 EXE 与 `app.asar` 均匹配候选。真实 Chromium 页面可见、点击生效、外部和暂停请求被阻断；目检了桌面与 Chromium 截图。这个离线 installed smoke 中 DeepSeek 桥接和任务 API 未连接、Model A/B forward 均为 0，所以只证明安装/渲染路径，不证明已安装包的模型链路或准确率。卸载后测试安装目录、卸载注册表项、快捷方式、进程和 fixture listener 均清理；保留测试 user-data 与截图。证据：`research/desktop_interactive_workbench_v1/windows-delivery-r70-nsis-20261023-r1/verification.json`；运行产物：`dist/windows-delivery-20261023-r70-nsis-test/installed-smoke/`。

精确 r70 程序的同任务 Chromium 会话跨 Electron 进程重启恢复通过：隔离临时 SQLite、cookie 与加密页面位置均恢复，另一个任务的 cookie 不存在，未重放动作，也无探测/模型调用；“会话恢复”提示在实际窗口可见。桌面与自动化面板截图已目检。证据：`research/desktop_interactive_workbench_v1/windows-delivery-r70-session-recovery-20261023-r1/`。

r66 0.1.0 → 当前 r70 源码构建的 0.1.1 完成 workspace-only NSIS 更新与手工回滚演练：升级时 EXE/app.asar 与新候选匹配，测试 user-data marker 保留；回滚通过卸载 0.1.1 后重装 r66 0.1.0，三阶段本地 Chromium smoke 均通过。更新包为 `dist/windows-delivery-20261023-r70-update-0.1.1/Blackbox Analyze-0.1.1-Setup.exe`。这是卸载/重装式回滚，不是应用内更新或自动恢复；只验证测试数据目录，不代表生产 profile。证据：`research/desktop_interactive_workbench_v1/windows-delivery-r70-update-rollback-20261023-r1/verification.json`。r70 发行包仍未签名；独立模型准确率与一般网站覆盖仍未通过。

### r66 前一版安装验收候选

r66 修复了 r65 中截图文件存在但 smoke JSON 的 `chromiumCaptured` 仍为 `false` 的报告缺陷。其精确 NSIS workspace-only install/launch/uninstall 通过，且安装副本与 unpacked 候选匹配。证据：`research/desktop_interactive_workbench_v1/windows-delivery-r66-nsis-20261023-r1/verification.json`；细节和未覆盖项保留在下方历史记录。

### r65 前一版候选 — terminal-chat recovery

r65 NSIS 仍保留在 `dist/windows-delivery-20261023-r65-nsis/Blackbox Analyze-0.1.0-Setup.exe`（120,315,046 bytes；SHA-256=`71B758B85024A734A9FF4D110D40E4118D0CCAD5138F2625365804A451D134B4`）。r65 的真实 DeepSeek HTTP-503 fallback E2E 见 `research/desktop_interactive_workbench_v1/post-preflight-deepseek-summary-packaged-r65-20261023-r7-chat-fallback-http503/verification.json`；该回合不是准确率证据。r65 isolated install smoke 的 `chromiumCaptured` 记录缺陷已在 r66 修复。

### r64 历史工作流 / matched-oracle 验收

r64 是上一个工作流与 matched-oracle 基线候选：`dist/windows-delivery-20261023-r64/win-unpacked/Blackbox Analyze.exe`（245,590,016 bytes；SHA-256=`729FC9A051C4283F7838F71562F4E5B38A898C697316465879B635F08AF986C0`）。配套 per-user NSIS installer：`dist/windows-delivery-20261023-r64-nsis/Blackbox Analyze-0.1.0-Setup.exe`（120,314,230 bytes；SHA-256=`D99BEE6373CF622DE551E13FBFF8E8D5DA0AF3C5733B8BA6A14BEC303686E5A2`；blockmap SHA-256=`32FE322FA48B6A56D8D43C7931A0600B0D09E2CC0A8F5A3ADCB35CC05F45AD48`）。r64 证据不替代 r65 的安装验证。

r64 desktop `npm test` 通过 182/182。真实 DeepSeek-V4-Flash-0731 + 可见 Chromium 的同包 open-ended E2E 通过：未强制工具顺序，记录 2 个新鲜隔离上下文动作，模型的 REPAIR 反馈触发一次已登记安全对照动作；无独立 oracle，因此保持 `not_evaluated`，模型准确率未评估。

同一 r64 包的 matched-suite E2E 通过：7 个动作卡与新鲜隔离 Chromium 会话齐全，候选正例 2/2、参考正例 2/2、匹配阴性 2/2（误报 0）、ASK 1/1（未发送）。DeepSeek 返回 REPAIR，但这条测试由独立评估流程派发正负对照，不派发 REPAIR（`feedback_action_dispatched=false`）。任务报告只确认本次隔离 DOM 效果；生产漏洞、真实业务影响和模型准确率均未评估。聊天摘要、自动化回执与最终报告截图已目检，用户可见文案不再暴露 `Oracle`、`typed effect` 或内部任务状态枚举。

持久任务 API 已在 `http://127.0.0.1:8000/api/audit/tasks/health` 返回 HTTP 200 `ready` 和 `deepseek-plan-json-schema-v1`；Alembic 已是 `003_website_audit_tasks (head)`，没有执行备份或迁移。`/health` 不是此服务的路由，会返回 404。

2026-10-23 11:24 维护复核曾发现 Docker Desktop、PostgreSQL 容器和任务 API 均未运行；按用户授权启动 Docker 后，既有数据库容器自动恢复健康，仓库启动脚本也已将 API 恢复为 loopback `127.0.0.1:8000`，计划合同检查通过。数据库仍在 003，无迁移或数据写入。现有 PostgreSQL 容器原配置将 5432 发布到 `0.0.0.0` 与 `::`；此处未改防火墙或容器配置，非可信网络使用前需确认主机防火墙限制。

证据：`research/desktop_interactive_workbench_v1/windows-delivery-r64-20261023-r1/verification.json`；installer 验收：`research/desktop_interactive_workbench_v1/windows-delivery-r64-nsis-20261023-r1/verification.json`，本地 smoke 截图与报告留在 `desktop/dist/windows-delivery-20261023-r64-nsis-test/installed-smoke/`；open-ended：`research/desktop_interactive_workbench_v1/packaged-dom-post-natural-agent-r64-20261023-r3/`；matched：`research/desktop_interactive_workbench_v1/packaged-dom-post-matched-r64-20261023-r5/`。自动化/匹配套件仅为授权 loopback fixture 的端到端证据，不代表任意网站检出能力。

#### r58 历史候选

历史 r58 versioned x64 应用与对应 NSIS 安装包记录如下：`dist/windows-delivery-20261023-r58/win-unpacked/Blackbox Analyze.exe`（245,590,016 bytes；SHA-256=`822F4B9A28DB9C3D34B644345B40B0C40D69065E4437D2B2163EF2D5DB221438`）。同目录封装的 per-user installer：`dist/windows-delivery-20261023-r58-nsis/Blackbox Analyze-0.1.0-Setup.exe`（120,311,102 bytes；SHA-256=`A1CDF2B7FFCEFFE4CE48E7EB2E73092BA922E118643F84E6C61CF078A917696C`；blockmap SHA-256=`02F72963C8173379A4DCB7F92D04DBF5DE8C0A063C8B25926EF1347B2AA26275`）。应用与安装器均未签名。

r58 包含安全 HTML 报告导出。`npm test` 为 174 passed；精确 r58 包的桌面 smoke 与 HTML 导出 E2E 均通过；在版本化临时目录完成一次安装、启动和卸载后，精确安装程序的同两项 E2E 也通过。应用和安装器均未签名；更新与回滚仍未验证。报告导出在 1200px 与 390px 视口检查过布局；HTML 无脚本和外链资源，使用严格 CSP。记录：`research/desktop_interactive_workbench_v1/windows-delivery-r58-20261023-r1/verification.json`。

精确 r58 包的 DeepSeek→受控 Chromium→独立 oracle 同任务 E2E 也通过：DeepSeek-V4-Flash-0731 选择 `analyze_current_page → inspect_http_history → run_authorized_preflight`；预检复用了同一页面捕获，并在同一任务报告中显示结果。独立 evaluator 在 7 个新鲜隔离上下文完成候选 2/2、参考 2/2、匹配阴性 2/2（误报 0）和 ASK 1/1（未发送）；容器为 `network=none`、只读 root、无挂载，完成后已清理。截图已目检。`confirmed_positive` 只表示一次性靶场 DOM typed effect 通过正负对照，不表示生产站点漏洞或模型准确率。

匹配 oracle run 中，DeepSeek `REPAIR` 回执改变了抽象动作，但 evaluator 独立运行固定对照，因此这次没有派发后续模型动作（`feedback_action_dispatched=false`）；不能把 evaluator 角色冒充成模型选择。另一次单独的 r58 开放式运行中，真实 DeepSeek 选择 `ASSEMBLE → REPAIR`，反馈动作实际派发为受限 hard-negative 安全对照；candidate 与 safe-control 两个动作都在不同 fresh container 中被可见 Chromium 观察。该任务以 `partial` / `not_evaluated` 结束，没有独立 oracle，也没有漏洞确认。两个 run 的 Model A/B 各实际 forward 一次，但身份仍是 `legacy_v1_cpu_engineering_only`，不是当前训练候选，准确率未评估；两个分支互不拼接成一次 oracle 结果。完整记录：`research/desktop_interactive_workbench_v1/windows-delivery-r58-20261023-r1/verification.json`（SHA-256 `d3ba10794f71a07c6773d6526b1407824634d0e0db30b2a9699d323457fa723f`）；matched 报告与截图：`research/desktop_interactive_workbench_v1/packaged-dom-post-matched-r58-20261023-r1/`；开放式报告与截图：`research/desktop_interactive_workbench_v1/live-deepseek-dom-post-open-ended-r58-20261023-r1/`。

#### r54 历史候选

r54 应用：`dist/windows-delivery-20261023-r54/win-unpacked/Blackbox Analyze.exe`（245,590,016 bytes；SHA-256=`6B2BEB0211878D85BC038AAFB1D8730FC51F2F9F0676C7887766EF2905EEFCEE`）。对应的 NSIS 安装包为 `dist/windows-delivery-20261023-r54-nsis/Blackbox Analyze-0.1.0-Setup.exe`（120,306,533 bytes；SHA-256=`9FF067EBD6F66C3BC20D57E6AFAD295334854B1992B8BF6B1205A6BAA9D6D83D`；blockmap SHA-256=`DF0CB3AB315D507F6E6E3F290A9CA8808AECDC2BD1850CECBADB4260E3B03380`）。

r54 NSIS 输入/产物核验：`research/desktop_interactive_workbench_v1/windows-installer-r54-20261023/verification.json`（SHA-256 `D136711772B52DA3D975D31ED126778ED3938C163DC4BA72E2817561531DDB1B`）；打包合同回归 `node --test packaging.test.cjs` 为 1 passed。

精确 r54 应用包的 task-bound HTTP interception E2E 通过：暂停、允许、丢弃，以及 GET path/query 和 POST form 修改均到达预期的 loopback fixture；丢弃请求没有到达目标。 smoke diagnostic 现报告 renderer 页面 origin 与任务 origin 相符。测试结果为 1 passed、7 deselected、2 条既有 websockets/Uvicorn deprecation warnings；应用实际截图已检查。它是工程拦截证据，Model A/B forwards=0、finding=`not_evaluated`、accuracy=false，不代表漏洞检测能力。验收记录：`research/desktop_interactive_workbench_v1/packaged-interception-r54-20261023-r1/verification.json`。

DeepSeek 开放式调查和独立 matched-oracle 两项仍由 r52 的精确包证据支持，未在 r54 重跑；r54 的变更仅是 smoke 诊断来源修正及其断言。r53 是实际完成隔离安装/启动/卸载验收的 installer；r54 的安装、更新和回滚尚未验收。不要把 r52 的模型/Oracle 证据、r53 的安装证据或 r54 的拦截证据合并成一次完整产品验收。

### r52 DeepSeek 开放式调查证据

精确 r52 包通过真实 DeepSeek-V4-Flash-0731 + 可见 Chromium 的开放式本地 DOM-POST 闭环：模型先选 ASSEMBLE，读到真实执行反馈后改为 REPAIR，并触发一个不同的 hard-negative 安全对照动作；smoke 未强制固定工具顺序。左聊天、右 Chromium 与下方自动化回执均在实际包截图中复核。该次运行未执行独立 oracle，报告保持 `not_evaluated`；Model A/B 是 legacy CPU engineering forward，不代表准确率。证据：`research/desktop_interactive_workbench_v1/packaged-deepseek-dom-post-open-ended-r52-20261023/`。

### r52 独立 matched-oracle 证据

同一 r52 包的单独 fresh run 通过：7 个可见 Chromium 动作卡全部回报；candidate 2/2、reference 2/2、匹配 hard-negative 2/2 且误报 0，ASK 1/1 保持未发送；独立 oracle 报告仅确认 disposable DOM-POST fixture 的 typed effect，最终报告实际显示在视口中。该结果不是生产漏洞或模型准确率证据。证据与截图：`research/desktop_interactive_workbench_v1/packaged-deepseek-dom-post-matched-r52-20261023-r2/`。

当时的持久任务 API 是另一个独立阻塞项：`127.0.0.1:8000` 的 `/api/audit/tasks/health` 返回 HTTP 200 `ready`，但旧进程缺少 `planner_contract_version=deepseek-plan-json-schema-v1`。该状态已于 2026-10-23 08:23 通过刷新本机 API 进程解决；当前 API 返回完整合同版本，数据库保持 Alembic 003 且三张任务表存在，无需迁移。最新状态见 `research/api_migration_backup_20261023/task_api_live/api-refresh-20261023.json`。

### r52 task-bound HTTP interception E2E — 2026-10-23

精确 r52 unpacked 包通过真实 Electron/Chromium 本机拦截回归：同一任务内可暂停请求、允许/丢弃，并编辑 GET path、GET query 与 POST form 后继续发送；允许请求到达 loopback fixture，丢弃请求未到达，报告持久化 5 个请求 / 15 个状态迁移（4 continued、1 dropped、3 个修改请求）。实际面板和三个编辑器截图已检查。

运行命令为 `python -m pytest -q tests/test_desktop_task_listing.py -k test_desktop_node_client_real_http_and_recovery`，结果 1 passed、7 deselected。该轮仅用临时 SQLite API 与 `127.0.0.1:19793` 合成页面；未触碰持久 PostgreSQL 或外部网站，Model A/B forward 为 0，漏洞准确率保持 `not_evaluated`。这是 HTTP 拦截证据，不包含 HTTPS 解密/MITM，也不证明漏洞检测能力。

验收记录：`research/desktop_interactive_workbench_v1/packaged-interception-r52-20261023-r2/verification.json`（SHA-256 `E01717E307A545EDFE5C9D888F6009994D6454933833245260B91C0089CEEE94`）。初次 r1 只因 compact smoke 缺少 `task_local_proxy` 汇总字段而触发通用测试断言失败；测试现已按 compact/full 分支区分，fresh r2 通过。诊断 JSON 中 `about:` 与 renderer localhost origin 不一致，作为非权威 smoke 诊断记录；后续如复用需刷新诊断来源。

### r53 Windows NSIS 安装包候选 — 2026-10-23

用 `electron-builder 26.18.0 --prepackaged` 将已通过 r52 精确包 E2E 的 `windows-delivery-20261023-r52/win-unpacked` 封装为 `desktop/dist/windows-delivery-20261023-r53/Blackbox Analyze-0.1.0-Setup.exe`（120,306,441 bytes；SHA-256 `78BB46BBC2FF201EC7AEF869E5F916961BCF0706925D4BC9D081869D92284DA7`）；差分 blockmap 已生成。`node --test packaging.test.cjs` 为 1 passed。

该包是 unsigned、per-user NSIS 候选；打包验证本身未安装，随后在全新项目内隔离目录完成一次 per-user 安装、已安装程序 E2E 启动和静默卸载。安装期间实际创建的卸载注册项与桌面快捷方式均由官方卸载器清除；测试目录、测试用户数据、Chromium fixture 和本机监听器均已恢复/清理。此项证明 r53 可安装并运行拦截工程路径，不证明更新/回滚、签名发布或漏洞准确率。

安装/启动/卸载验收：`research/desktop_interactive_workbench_v1/installed-interception-r53-20261023-r1/verification.json`（SHA-256 `4A8C111AD3BF5BB499C1D11D060E0F776F04196A60B7BF35EFE77D145EABD071`）。NSIS 构建记录仍为 `research/desktop_interactive_workbench_v1/windows-installer-r53-20261023/verification.json`（SHA-256 `2BB70CBF7E9BA7C220C30268373910092DD45F6C3941CF7140D836F91E968B86`）。更新/回滚、签名发布和独立检测准确率仍未验收。

### Smoke 诊断来源修正 — 2026-10-23

修正拦截烟测中 `webContents.getURL()` 偶发回报 `about:blank`、与 renderer 实际 localhost 页面不一致的问题：烟测诊断现在从 renderer 读取 `location.href`；回归明确要求页面 origin 与任务授权 origin 一致、URL 有效且 browser-task 绑定正确。首次新断言确实抓到了旧诊断错误；source Electron fresh rerun 为 1 passed、7 deselected。该修正已打入 r54，并由精确 r54 packaged E2E 复验。请求暂停/编辑/放行/丢弃仍是本机 fixture 工程流程，Model A/B forward 为 0、准确率未评估。

证据：`research/desktop_interactive_workbench_v1/source-interception-diagnostic-20261023-r2/verification.json`（SHA-256 `B49E7F25D02B1586102387AA733508F859B1F783396B686187A071055C3B2CB4`）。该 smoke-only 修正不改变 r52 的 DeepSeek/Oracle 证据；现已包含在 r54，r53 保持原样。另：在实际 Electron 界面里，DeepSeek 生成的计划说明曾把 one-shot preflight 描述成会运行独立 oracle；这不符合执行合同。r9 的工具卡不再展示模型生成的计划文案，改为明确的来源/范围描述，并直说该预检不运行独立 oracle、不确认漏洞。准确范围通过精确 r9 `win-unpacked` 副本的真实 DeepSeek + 可见 Chromium E2E：`analyze_current_page → run_authorized_preflight`，同一 capture 复用；Model A/B 工程 forward 各 1 次，DeepSeek 抽象规划选择 `ASSEMBLE / http_post`，可见 Chromium 对本地 disposable `source_post` fixture 执行一次 POST（200），反馈后 `ABSTAIN`。这个单次 run 的独立 oracle 未运行、任务为 `partial`、准确率未评估；它证明模型规划/adapter/显示链路，不证明漏洞发现能力。证据：`research/desktop_interactive_workbench_v1/packaged-agent-preflight-source-post-ui-fix-r9-20261022-1620/`。

r10 在“模型与能力”页增加当前任务的回执状态账本：DeepSeek、Chromium 观察、A/B 同任务 forward 与独立 typed oracle 保持在首屏；adapter 执行、CPG/CVE/SCA 和多步/WAF 状态可展开查看。卡片只依据本任务持久回执，缺失维持未观察/未评估。r10 精确 `win-unpacked` 副本的 Electron E2E 验证了此渲染与展开交互；该显示夹具为合成回执，Model A/B、provider 和 probe 调用均为 0，不是能力/准确率结果。证据：`research/desktop_interactive_workbench_v1/packaged-capabilities-ui-r10-20261022-1744/`。该验证不是安装测试，r10 未安装。

r11 是更新后的 x64 `win-unpacked` 回归候选（`dist\windows-delivery-20261022-r11\win-unpacked\Blackbox Analyze.exe`，245,590,016 bytes，SHA-256=`68FBFBF0779681497610C5972E84A67D384CF37028C59CA620B2B55A3B47C882`），用于验证新建任务后任务行会自动滚入可见区域。精确 r11 程序的 Electron E2E 实际创建了临时 SQLite 任务、绑定 loopback Chromium 页面并记录 1 条被动 HTTP 观测：`1 passed`；没有写入持久 PostgreSQL，没有模型/provider/probe 调用，结论为 `not_evaluated`。截图和完整回执见 `research/desktop_interactive_workbench_v1/packaged-task-create-ui-r11-20261022-1804/`。r11 仅构建了免安装运行目录，没有构建安装包，也未安装；在当时记录中，r10 是最新 NSIS 安装包候选。

r8 的路径/查询拦截、报告导出和同任务恢复证据仍有效，位于 `research/desktop_interactive_workbench_v1/packaged-intercept-query-edit-r8-20261022/`；旧的 r1–r8 与 `dist\` 顶层产物均保留。r9 未安装。

这轮还修复了隔离 SQLite 并发写入时的任务 revision 竞争：SQLite 不实现 `SELECT .. FOR UPDATE`，观测、交互和拦截事件可能同时读到旧 revision。`AuditTaskStore` 现在按 SQLite Engine 串行化事件写入；PostgreSQL 继续使用原有行锁。真实 PostgreSQL 不需要重启来应用这条 SQLite 专用分支；其它 SQLite API 进程需从当前源码重启。桌面安装包不包含 task API，因此 API/schema 仍由部署方单独管理。

从源码重建：在 Windows 安装 Node.js 后，于本目录运行 `npm ci` 和 `npm run dist:win`，产物默认写入 `dist\` 顶层并覆盖同名 unpacked/installer 输出。要保留现有交付候选，改用唯一版本化输出目录，例如：`.\node_modules\.bin\electron-builder.cmd --win nsis --x64 --config.directories.output=dist/windows-delivery-YYYYMMDD-rN --publish never`。首次构建可能需要从 npm/electron-builder 官方分发源下载依赖与 Windows 打包工具。

安装包只包含桌面应用，不会安装、启动或修改任务 API、DeepSeek bridge、数据库、系统代理、证书或用户 Chrome。开发/本机部署时，从仓库根目录运行 `python scripts/run_desktop_task_api.py` 启动现有 FastAPI，绑定仅限 `127.0.0.1:8000`；它先读取根目录 `.env`（已有进程环境变量优先），不运行迁移或自动建表。使用持久任务前仍须备份并核验 Alembic revision；Alembic 003 只在数据库落后时单独应用。DeepSeek 对话还需本机 bridge（默认 `127.0.0.1:8861`）及其已配置的上游服务。工作台分别显示 Bridge 与任务 API 状态：8861 健康仅代表桥接进程可达，不代表上游模型已验证；任务 API 的只读 `/api/audit/tasks/health` 会检查数据库连接和 `audit_tasks` / `audit_actions` / `audit_events` 三张核心表，并返回 Agent JSON 计划合同版本。旧任务 API 即使数据库可用，也会在 Agent 计划前被识别为合同过旧并给出重启提示；普通对话与只读已存任务仍可用。API、表结构或 bridge 不可用时，应用仍可打开本地界面，并显示对应故障类别。

打开现有授权本地靶场，例如 `http://127.0.0.1:18761/candidate`。当前仅接受 127.0.0.1 的 18761、18762、19791、19793 四个靶场端口，任务绑定后不能跨 origin。不会启动或修改原有服务、数据库、系统代理、证书和用户 Chrome。未启动目标时显示加载失败；19793 只在 smoke 过程中临时提供工程页面，不是常驻靶场。

- 本机聊天连续性已用截图关闭的真实 Electron harness 验证：原生 safeStorage 可用，两条 task transcript 跨进程重启恢复且不串线；中断 prompt 回到输入框、不自动发送。执行 `python -m pytest -q tests/test_desktop_task_chat_history_e2e.py` 可重跑；E2E 不访问靶场/Task API/DeepSeek，不调用模型或探针，也不生成截图。证据：`research/desktop_interactive_workbench_v1/task-chat-history-native-e2e-20261028-r2/verification.json`。
- 当前源码的同任务 HTML 证据报告已通过截图关闭 Electron E2E：报告绑定同一任务的页面捕获、文档响应与 5 条 HTTP 元数据，CSP 禁止主动内容，结论保持 `not_evaluated`；Model A/B、DeepSeek、准确率与漏洞确认均未运行/未评估。证据：`research/desktop_interactive_workbench_v1/source-task-report-export-20261028-r2/verification.json`；这不是安装包或 PostgreSQL 报告持久化验收。
- 当前源码的 task-bound Agent/Chromium 路径也已通过新鲜无截图 E2E：DeepSeek 选择只读 `navigate_safe_link`，沿同源 GET 从 `/` 到 `/details`，完成页面/source 观察并导出证据报告；任务代理拒绝 1 个范围外请求。报告维持 `not_evaluated`，没有独立 oracle；Model B 5 次工程前向、Model A 0 次，准确率未评估。验证记录：`research/desktop_interactive_workbench_v1/current-source-safe-navigation-report-20261028-r3/verification.json`。这次使用 `19793` disposable fixture，不是用户截图中的 `19791` 页面。

## 当前可用

- 左对话 / 右真实 Chromium / 底部工具区；可拖动分栏，分隔条支持方向键。
- 左侧保持自然语言对话；工具计划、进度、成功/失败回执显示在下方“自动化”面板，不把内部 JSON 塞进聊天。Agent 可继续使用页面/脚本摘要、HTTP 历史、同源导航等只读工具；只有任务 API 对当前任务、当前页面与固定 disposable fixture 返回匹配的服务端准入回执时，才可调用一次 `run_authorized_preflight`。预检先由当前可见 Chromium 执行一个有界候选动作；正常工作流中，只有反馈计划改变抽象动作且命中唯一登记的 `DOM_FORM_SAFE_CONTROL`，才会在新鲜 BrowserView 中追加一次安全对照动作。`ASK`、`ABSTAIN`、未改变的计划、不支持的反馈计划或执行不确定均不触发额外派发。每个动作都经过 task-bound、新鲜隔离上下文和服务端 receipt 校验；回执进入下方面板，终态摘要由任务服务保存的有界执行回执生成。不扩大到任意网站/路由，也不自动重试。独立 matched-oracle 套件只在单独启用的本地评估路径中运行；它从已观察候选开始，由 evaluator 固定调度正例、参考、阴性与 ASK 角色，不由模型反馈授权。结果只说明 disposable fixture 的 typed effect 对照，不确认生产漏洞或模型准确率。
- 隔离浏览器会话、导航/刷新、手动交互、同任务 HTTP 历史、已访问路径、请求/响应头详情、观测 JSON 导出和任务证据 Markdown 导出。
- 任务绑定后，每个 Electron Chromium 会话都会配置独立的临时 `127.0.0.1` 回环代理；它只接受当前任务绑定的授权 origin，并显示就绪状态、转发/拒绝/上游错误计数。HTTP 使用精确源站转发；HTTPS 仅对固定本机靶场端口解密 HTTP/1.1，任务隔离 Chromium 会话只固定信任该次生成的短时叶证书，上游 TLS 仍验证服务端证书。代理不记录 URL、头值或正文，不改动 Windows 系统代理或证书存储，也不会接管用户 Chrome。
- 使用“请求拦截”：先绑定尚未启动的授权任务并开启拦截；同源无正文 GET 可暂停后原样放行、丢弃，或在明确确认后修改路径/唯一现有查询参数；也可修改 UTF-8 URL-encoded POST 中恰好出现一次的既有字段。每个编辑动作只发送一次修改请求，敏感输入不会写入 UI 确认、任务事件或报告。HTTPS 使用任务专属代理和当前隔离 Chromium Session；r74 已在固定 loopback HTTPS fixture 的同一主窗口验证 pause/allow/drop 与上述 GET/POST 编辑，不扩展为公网或任意目标扫描。
- HTTP 历史详情另有独立的手动 GET 重放：只允许当前任务尚未启动、当前 Chromium 与目标同 origin 时，从当前 HTTP 历史选择已完成的 GET；先确认发送基线，再可为一个恰好出现一次的非敏感查询参数发送变体。每次都需显式确认；敏感查询键会阻止重放。它使用同一隔离 Chromium session 与 Cookie，不复制自定义头或请求体，不跟随重定向；最多 8 次/当前应用任务会话，单次 5 秒、响应体最多读取 64 KiB。正文与临时 SHA-256 只在主进程内存中比较，界面只显示 HTTP 状态、响应类型/长度桶和对照结果；持久化的只有路径、查询键、响应形状等普通浏览器观测，并明确标作非漏洞证据。未知结果不自动重试；这不是 Agent 探针、独立 oracle、系统代理或 HTTPS MITM。
- 暂停阻断后续请求、取消进行中的对话请求；停止为当前调查终态，重新启动应用开始新调查。
- DeepSeek 对话支持最多 16 条进程内多轮历史；持久任务会绑定到 `127.0.0.1:8861/v1/chat/completions` 上的 `DeepSeek-V4-Flash-0731`，未绑定时只作普通聊天。任务摘要只发送去标识化抽象 token/计数，不发网页源码或正文。一次用户请求最多自动串联六次受约束工具调用并在每步后重新规划：`analyze_current_page` 读取当前 Chromium DOM/同源脚本、运行冻结 Model B 候选 CPU 前向并记录 Model A 输入预检；`inspect_http_history` 仅整理本任务最多 20 条已观察 HTTP 摘要；`navigate_safe_link` 只能使用最新捕获中绑定的同源 GET 候选，到达新页后自动采集页面与模型回执。页面分析与 HTTP 历史各限一次，导航只能沿不同的新鲜候选继续。工具选择由本机白名单复核，重复动作被阻止。另有严格 server-attested 的单次 `run_authorized_preflight` 工程路径：只接受匹配的 disposable fixture 能力，不等于一般网站主动扫描；未知/失败/终态不重试，成功或失败终态的任务回执会以去标识化摘要呈现在聊天区；之后的普通聊天也可读取任务历史中的有界预检回执，但没有新的工具执行权。HTTP 历史 Agent 工具仍只读，不发/改/重放请求，不带正文、查询值或头值。A 当前仍被词表/未训练嵌入行阻止，不会前向。工具区的 Chromium CDP 请求阶段拦截可原样放行、丢弃，或在用户确认后修改当前授权 origin 的无正文 GET 路径/恰好一次出现的现有查询参数值；独立手动重放只针对用户选中的 GET/单参数变体，二者都不编辑 POST、请求头或正文。两项客户端工具都不是 HTTPS 系统代理；手动重放的响应差异仅是有界内存摘要，不是 typed oracle 或漏洞确认。
- “源码分析”读取当前页面的 DOM 结构与 Chromium 主框架中已解析的同源 JavaScript；AST 定位语法表面，与同任务 HTTP 元数据组成持久关系视图，不需要后端仓库。
- 同源脚本已接既有匿名 CPG 构建器；候选运行会真实前向 Model B v34.2 v1.3，并在同一任务回执中预检 Model A 网页输入的词表/容量。预检发现 Model A 当前候选不具备推理条件，因此不会执行 A forward。
- “模型与能力”页按当前任务的 DeepSeek、Chromium、A/B、adapter 与独立 oracle 回执显示状态；跨文件污点、CVE/SCA、多步反馈等细项可展开。没有回执时显示未观察/未评估，不把候选 forward、浏览器交互或工具签收涂成漏洞检出；模型准确率仍需独立评估。
- 任务详情可导出 Markdown 或 HTML 证据报告：导出前重读任务与报告并核对同一 revision/status；包含任务范围、回执计数、独立 oracle 证据、HTTP/Chromium 路径形状、页面捕获、脚本解析/CPG 状态及结构化 typed-effect 评估。匹配到 oracle 执行源码摘要时，可列出相同摘要下的静态语法位置；这不证明 source-to-sink 数据流。完整 matched-control suite 通过时，报告会列出 fresh-reset、各 lane 状态和 action/evidence 对应关系。产品漏洞确认、严重性、真实业务影响和模型准确率仍明确未确认/未评估；单 lane positive 仍为 candidate。

## 接入边界与剩余能力

已接通的 task-bound Agent 纵向切片包括真实 DeepSeek JSON 计划、桌面白名单 adapter、本轮最多六次受约束工具调用、每步后重规划、task-bound 回执和最终自然语言答复。另有一个范围严格更窄的主动工程路径：只有 task API 为当前捕获页返回匹配的固定 disposable-fixture 准入时，Agent 才可调用一次 `run_authorized_preflight`；该路径先执行一个有界候选动作，再由真实动作反馈重新规划；只有签名反馈计划精确命中唯一登记的 `DOM_FORM_SAFE_CONTROL`，才允许通过当前可见 BrowserView 执行一个安全对照动作。ASK、ABSTAIN、未登记策略和未知执行结果都不会扩展派发。终态摘要由任务服务保存的有界回执生成，不做模型二次总结，不重试任务。最新 `dom_form` live E2E 证实了 `analyze_current_page → run_authorized_preflight` 复用同一可见页面捕获、真实 DeepSeek 选择 `ASSEMBLE → candidate → REPAIR / DOM_FORM_SAFE_CONTROL`、旧版工程 Model A/B CPU profile 各一次前向，以及 Electron BrowserView 上 candidate + hard-negative 两个已观察动作；fresh capture/source/origin 绑定有效，反馈 receipt hash 贯穿第二动作，任务为 `partial`、oracle=`not_evaluated`、准确率未评估。它只证明一个固定本地 matched-safe 工程路径；不是独立 oracle、漏洞确认、通用网站扫描或模型准确率证据。`source_post` live E2E 仍只执行一次有界 POST（200），反馈为 `ABSTAIN`，没有后续派发；其 legacy engineering profile 也不代表当前冻结候选模型晋级或准确率。历史只读 E2E 另证明页面、HTTP 历史、同源导航和工具失败重规划；其 Model B 做 CPU 候选前向、Model A forward=0、网络动作=0。函数调用 API 在当前本机 vLLM 服务没有 `--tool-call-parser`，因此沿用经验证可用的 JSON object 输出模式，由本机严格限制动作；不改远端服务配置。A800 手册中的 DeepSeek 路径已按 `D:\workspace\genvideos\其他AI操作手册-DeepSeek-A800.md` 验证返回 `OK`；这不等于本机桌面任务持久 API 已就绪。部署状态会变化；需要持久任务时，以 `/api/audit/tasks/health` 的当前读回为准。数据库备份、revision 核验与 Alembic 迁移由部署方显式执行，桌面安装包不会自动启动服务或迁移数据库。

仍未接入：普通产品流程的通用多步自主检测与可恢复暂停/检查点（启动仍受固定 preflight/adapter 限制；“停止”会发送一次同任务取消请求，未确认时如实显示且不自动重发）、授权策略以外的主动探测、Model A 真实 forward/双模型推理协同、Windows 全局系统代理、HTTPS 手动重放/响应差异、通用请求头/任意正文编辑与重放、HTTP 正文分析、后端源码选择和跨脚本/完整污点桌面适配。当前任务专属代理已支持固定本机靶场上的隔离 HTTP 转发与 HTTPS 解密；这不是全局代理、用户 Chrome 代理或通用目标 MITM。HTTPS 已通过真实 Electron/Chromium fixture E2E 验证导航、POST 解密转发和任务 Session 证书信任；r74 又在同一真实主窗口验证 HTTPS 暂停/放行/丢弃及 GET/POST 有界编辑。该交互证据仅覆盖固定 loopback fixture。HTTP 目前仅支持无正文同源 GET 的受控路径/单查询值编辑，以及 UTF-8 URL-encoded POST 的单个既有字段编辑；它们不是通用流量修改或主动扫描能力。固定 fixture 的单次预检是受限工程能力，不替代这些产品能力。持久 Chromium 会话已按任务隔离；仅 `created` 任务允许用户显式恢复原页面及该任务登录态，`started` / 终态任务仍只恢复记录，不重放动作。报告已有结构化 typed-effect 字段，但它不会把隔离 canary 写成产品漏洞；真实目标的完整漏洞/CVE 报告仍缺目标侧独立 oracle、数据流与业务影响证据。以上工具面板显示真实缺口，不展示模拟发现。已有后端检测资产按目标 V2 接入，不移除。

对话消息会发送至配置的 DeepSeek 服务。失败时输入保留在编辑框，只有用户再次点击发送才会创建新请求；不会自动重试。未绑定调查任务的普通聊天历史只留在当前应用进程内；绑定任务的聊天按任务加密保存在本机，重启后恢复。smoke 支持 `BBA_SMOKE_EVIDENCE_DIR` 写入独立证据目录，默认路径仍为 `desktop/evidence`。

### 从网页本身开始分析

打开授权页面，在“任务”页创建/绑定任务，然后选择“源码分析 → 分析当前页面”。结果展示脚本路径/版本、AST 源位置、DOM 结构数量以及“查看源码与网络关系”。不必上传仓库；页面本身已交付给浏览器的代码就是本步骤的输入。

脚本通过 Chromium CDP 读取，不额外请求脚本/source map，不读取跨源脚本、子框架或 sourceURL 伪造路径。当前上限为 32 个脚本、单脚本 128 KiB、合计 512 KiB；漏读、超限、解析失败明确显示为 partial，不静默截断。静态报告只保留 DOM/文档结构和脚本语法摘要，不读取表单值或整页正文。为让 DeepSeek 识别“订单”“账户”等页面入口，主进程会在 Agent 规划期间临时加入最多 64 个当前页、可见、安全同源 GET 链接的名称（每项最多 96 个字符；邮箱、长号码、URL 和长标识会脱敏）；不会发送 href/查询值、DOM 正文、脚本或表单值。标签作为不可信网页文本，仅在本次规划请求内发送给配置的 DeepSeek，不写入任务事件或报告；导航、页面交互或任务切换会清除它们。脚本原文仅在桌面和本机任务服务内存中解析，不写数据库、不发给 DeepSeek 或训练流程；持久化仅包含路径、内容版本、语法类别与位置。此事件是客户端观察，不是服务端 attestation/preflight 回执。

`innerHTML` 常量写入仍被登记为 `dom_markup_write`；`textContent` 单独登记为 `dom_text_write`。这不是污点/漏洞判定。任务关系视图绑定 Page/Script/Request 与事件序号，不推断某脚本发出了某请求或某后端函数处理了它。报告仍只接受独立 oracle，源码分析不会创建检测动作或启用网络执行。

### 检查当前网页输入并运行 Model B 候选

选择“源码分析 → A 输入预检 · B 候选推理”。这会重新读取当前页面：Model A 先得到含已测 DOM/导航/脚本计数、AST 规模、任务预算和明确缺失轴的匿名多轴网页输入，并只做 pinned checkpoint 的词表/容量检查；随后冻结的 `bba-B-return-member-v34.2-v1.3` 对每个同源脚本真实 CPU forward，展示输入形状、值选择关系与未校准分数。两者的输入契约分别记录；同一任务回执包含 Model A 预检和 Model B 前向，不伪装成双模型已运行。

当前 Model A 检查会阻止 forward：代表性工程页面有 2 个 OOV token、7 个核心观测轴缺失；其 pinned collector checkpoint 累计有 11,898 个未训练新增嵌入行（新增坐标训练步数为 0）。主要问题不是 token 容量（代表样例 226/1024），而是词表覆盖和训练状态。A 的值与 B 分数都不能当成漏洞结论；B 仍待独立准确率验收，不派发探针。

基础 CPG 诊断采用 `anonymous_owned_token_class_initializer_v2_decl_groups`，会将顶层 `const` / `let` / `var` 及多 declarator 结构保留为匿名声明组；源码页逐脚本显示节点/边、词法归属计数、已知表示缺口数量与“模型未接入”状态，展开详情可查看缺口字段。B 推理采用与其训练匹配的 v34.2 返回/成员值路径投影，二者分开展示。基础 CPG 目前不是 Model B 输入，也不产生漏洞结论。原始源码不作为神经输入：worker 输出匿名 CPG 摘要，不读训练/TEST/EVAL 数据，不训练、不运行目标 JS。B checkpoint 与 TRAIN-only receipt 必须匹配固定身份；没有 checkpoint 或推理失败会报错，不换成旧模型或规则分数。

请求/完成/失败分别保存为任务事件。成功请求重复提交会返回已有回执；同一 capture 的 pending、失败或进程结果未知不会自动重跑。当前暂停/停止阻断新的浏览器动作，但不强杀已请求的纯 CPU 推理；其完成只保留证据，不触发后续探针。任务级统一取消仍待接通。

### 持久任务浏览

底部“任务”页已连接既有 FastAPI 任务 API，支持分页列表、为地址栏本地目标创建任务、查看持久状态/事件/模型回执及独立验证状态。默认 API 为 `http://127.0.0.1:8000`，可用环境变量 `BBA_TASK_API_ORIGIN` 指定其他本机 HTTP origin。任务记录由现有后端存储；桌面不会自动建表、迁移或改用 SQLite。后端未运行、表缺失或存储不可用时明确报错。

从地址栏创建任务会自动将当前 Chromium 绑定到该任务 origin；也可在任务详情中绑定匹配且尚未启动的本机任务。首次绑定会补记当前隔离会话内已观察到的同源网络基线，之后的任务切换不会复制旧任务历史。绑定后，已完成的浏览器请求会以有界批次写入现有任务事件表，记录方法、路径、查询参数名、资源类型和 HTTP 状态/网络错误；新版客户端还附带受限响应形状（MIME 类别、声明长度桶、重定向状态码序列）及请求形状（媒体类型、正文结构、项数/长度桶、编码链、字符集类别、抽象参数角色/位置/形状/值类型/顺序与投影完整度）。参数字段名与值只在本机进程内用于分类，事件只保存有限抽象类别；不会保存查询值、表单键和值、文件路径、头值、原始 MIME/长度、重定向 URL 或请求/响应正文。传输错误只映射为有限类别。缺少上传数据时标记“未观测”，不会推断空正文；通用网络错误不会冒充探针失败反馈或漏洞证据。旧客户端没有形状字段时保持“未观测”，不会推断无重定向。事件明确标为 `client_observation_not_vulnerability_evidence`，不作为模型回执或漏洞结论。每批使用幂等 ID；写入失败会保留待写数据并阻止切换任务，直到重试成功。自动持久化只适用于 `created` 状态的任务，事件会增加任务 revision，但不会启动 worker 或改变执行授权。

此页仍未接入普通产品流程的检测启动；创建/绑定只保存任务和人工浏览的请求元数据，不发送检测探针。顶部暂停/停止仅控制本地浏览器与对话，不代表远程任务控制。桌面重启后会用用户数据目录中的 task ID 重新读取任务、事件、报告并恢复只读 SSE 订阅。若任务仍为 `created`，用户可再点“恢复隔离 Chromium 会话”恢复该任务的授权页面和隔离登录态；不会重启任务或重放动作。若任务停在 `preflight`、`discovering`、`analyzing`、`validating` 或 `reporting`，桌面会先核对当前任务 API 合同与 worker/action 租约，再用 revision 条件请求中断恢复；合同过旧或租约仍有效时只等待/阻止恢复，不修改任务。过期的 preflight 会失败关闭；已派发但结果不确定的动作会标记 `unknown_outcome`，任务以 `partial` / `not_evaluated` 收尾，绝不自动重发。恢复期间保留已记录观测；已暂停或终态任务只恢复记录，不恢复可能重复执行的页面动作。

绑定任务后，桌面通过 FastAPI 已有的只读 SSE 事件端点订阅该任务的持久事件；事件按 task ID 与连续 revision 校验，并实时更新任务时间线与状态。连接中断时按最后收到的游标退避重连，不重放任何动作；服务端终态会停止订阅，无法恢复的游标/协议错误显示“重新同步事件”入口。下次启动会自动重连上次查看的任务记录；恢复浏览器会话的条件与操作见下方“恢复与回滚”。

HTTP 历史在隔离会话内被动采集状态、耗时、MIME、重定向和已筛选的头字段；请求/响应正文不采集。常见凭据头按名称隐藏，未登记的自定义头只显示字段名，查询值与片段默认遮蔽。原始头值不写任务事件、数据库或导出 JSON；同任务 HTTP 摘要仅保留路由形状、敏感键计数与抽象响应形状，DeepSeek 也只收到这些有界字段。

“请求拦截”页的暂停、放行/丢弃与受限编辑已在 HTTP 上验证，并由 r74 在固定 HTTPS loopback fixture 的同一主窗口 BrowserView 上复验：无请求体 GET 可在明确确认后修改路径或唯一现有查询参数；也支持明确确认后改写 `application/x-www-form-urlencoded` UTF-8 POST 中恰好出现一次的现有字段，并将原请求继续发送一次。其它字段与请求头保留原样；若原请求有 `Content-Length`，会按修改后的字节数更新。新字段值仅在编辑框和本次内存操作中可见；确认框不会回显，事件与报告只记原正文长度、`modified_component` 等操作元数据，查询值、表单字段名和正文内容不落盘。服务器可能因 POST 产生状态变化，使用前须确认授权和目标状态可丢弃；结果未知时不会自动重发，应检查目标与网络历史。HTTPS 经任务专属 MITM/解密代理进入同一拦截路径；r74 验证了 HTTPS 的暂停、修改、放行与丢弃，但仅针对固定本机 fixture。HTTPS 手动重放/响应差异仍未验收。此能力不是通用代理，不支持任意头或 JSON/multipart 正文修改、通用重放或响应差异。

Model A 的 whole-page successor 输入与 DeepSeek 任务摘要另有 `browser_http_history` 轴：最多取当前任务最近 500 条事件，保留其中最近 20 条 HTTP 观测；事件序列有缺口时 fail-closed，窗口更早的事件被省略时显式记录 `window_truncated`。每条请求只有在桌面端已收到同任务页面捕获的成功回执后，且 Chromium 的请求帧仍是该捕获的精确主框架时，才会带 `page_capture_id`；导航、重载和子框架请求不会继承该关联。模型输入只看到 `current_source_capture`、`other_source_capture`、`same_task_unbound` 或 `unknown`，不看到原始捕获 ID。这个关联仅表示客户端观察到请求来自已捕获的主框架，不指出由哪个脚本发起、不证明数据流，也不填充当前页面的 `response_shape_observed`。

对完整主框架文档导航，桌面端还会尝试把实际 `mainFrame` 请求与随后成功提交的 Chromium 页面捕获关联：请求事件必须属于同一顶层 frame-tree node，导航 URL 与观察到的请求 URL 精确匹配；随后 `did-frame-navigate` 仍校验提交时的 process/routing 身份、frame tree 和当前页面，再结合任务内 source-capture 回执追加 `browser_response_page_binding_batch`。这样允许 Chromium 在导航期间切换渲染进程，但不会把不同 frame tree 或 URL 的请求拼在一起。后端只接受该任务里已保存且完成的 `mainFrame` 请求和 source capture；记录是单独 append-only 事件，不回写旧 HTTP 事件。歧义、缺失或页面切换都保持未关联。Model A 的 v5 successor 可将此响应页关系作为当前捕获的请求方法/响应形状来源；它只说明哪条被观察到的文档响应提交成了该页面，不表示由哪个脚本发起、哪个服务端函数处理或发现了漏洞。Model A 仍因候选词表 OOV 被预检阻断、没有 forward；Model B 继续只接收 JavaScript 图输入，不消费该 HTTP 轴。

对浏览器实际提交的同源表单，桌面端还会尝试把可信 DOM `submit` 动作与精确匹配的方法、主框架导航请求绑定。仅当动作唯一、来自同一已捕获页面、导航 URL/主框架请求 URL 与方法相符、请求成功完成且后续响应页捕获已提交时，服务端才接受这条关系；多候选、方法不符或旧客户端保持 `ambiguous` / `not_observed`。证据图将其标成 `FORM_SUBMIT_ASSOCIATED_WITH_DOCUMENT_REQUEST`。Model A 的 successor 仅接收 `matched_unique`、`ambiguous`、`not_observed` 或 `invalid` 分类 token；报告与模型都不收到动作/观测 UUID 或表单值。这是同任务交互关联，不证明字段值流向、脚本发起、后端处理或漏洞；XHR/Fetch 表单提交不会误当作文档导航。

## 测试与截图

```powershell
npm test
npm run smoke
```

测试 Python task broker 到真实 Electron/Chromium 可见 WebView 的单条受控 GET：

```powershell
$env:BBA_TASK_BOUND_GET_VISIBLE_CHROMIUM_E2E='1'
python -m pytest -q -s tests/test_audit_browser_http_execution.py::test_task_bound_get_transport_reaches_real_electron_webview_when_opted_in
Remove-Item Env:BBA_TASK_BOUND_GET_VISIBLE_CHROMIUM_E2E
```

该 opt-in E2E 仅对 network-none、无挂载的 disposable `dom_matched_suite_v1` fixture 运行，使用临时 SQLite 和一次性 Electron profile；它会打开独立 Electron 测试窗口，不使用用户 Chrome、持久 PostgreSQL、DeepSeek 或检测模型。通过只证明固定 `/app.js` GET 经过任务绑定的 Chromium Session 并写入去值化回执，不证明扫描器已接入、漏洞准确率或一般网站支持。

任务专属 HTTPS 代理有单独的真实 Electron/Chromium 集成验证：

```powershell
npm run test:task-local-proxy-https-session
```

此专项命令只测传输层：临时 `127.0.0.1` HTTPS fixture、一次性 Electron profile、任务 Session 的精确叶证书信任、HTTPS 页面/POST 解密转发，以及系统证书存储不变；不启动 DeepSeek、任务 API、检测模型或 Docker。该测试的 UI 是单独隔离窗口。实际主窗口的 task/page/interception 集成由下方 r74 精确候选 E2E 验收。

HTTPS 集成报告与实际界面截图：`research/desktop_interactive_workbench_v1/https-mitm-session-e2e-20261023-r4/`。

r71 Windows 候选：`desktop/dist/windows-delivery-20261023-r71-https/win-unpacked/Blackbox Analyze.exe`（Electron 44.7.2 x64 / electron-builder 26.18.0），245,590,016 bytes，SHA-256 `F5BED7488EBB002D4720671C3554588A0BAE634ABA6AE7CBD51A0BBC5F7FEA58`；`app.asar` SHA-256 `D3B01EACEDC0BC4823A590DDB12AA4AA4C58CFC9CFCD622C85DB0D0591A5A43B`。干净依赖暂存副本 `npm test` 193/193；精确候选 smoke 渲染 Chromium、点击本地 fixture 成功，外部与 paused 请求被阻断。候选仍 unsigned/uninstalled；没有 NSIS、安装/回滚、DeepSeek/task API 或模型准确率验收。
精确候选还从自身 `app.asar` 加载证书模块并成功生成 `127.0.0.1` 非 CA 叶证书；HTTPS transport E2E 则实际通过任务 Session 解密/转发 2 个 loopback 请求（0 reject、0 upstream error）。报告：`research/desktop_interactive_workbench_v1/windows-delivery-r71-https-smoke-20261023-r2/verification.json` SHA-256 `84025147FAA812B61DBEE6D17B3746A73B9492580E699B0E4F6F35DCC06ECE3C`；E2E：`research/desktop_interactive_workbench_v1/https-mitm-session-e2e-20261023-r4/verification.json` SHA-256 `AC24B4A49F16A9BAF50CB60CB0BF5A417353C452F7852C769B3D5B83BFFFCCCB`。未覆盖 HTTPS pause/edit/replay，也未证明网站到报告或漏洞准确率。

### r74：真实主窗口 HTTPS 请求拦截 E2E（2026-10-23）

r74 unpacked Windows 候选在真实主窗口完成 task-bound E2E：同一任务、授权 origin、隔离 Chromium BrowserView 与任务代理均绑定到 `https://127.0.0.1:19793`。HTTPS 建立 1 条 CONNECT tunnel，解密并转发 6 条请求；1 条范围外请求被拒，0 上游错误。五条请求产生 15 个拦截状态转移：原样放行到达 fixture（HTTP 200）、GET 路径编辑、GET 唯一查询值编辑、URL-encoded POST 单字段编辑都成功；丢弃请求未到达 fixture。编辑确认与 UI/报告 redaction 检查通过。
E2E 命令：`python -m pytest -q -s tests/test_desktop_task_listing.py -k test_desktop_node_client_real_http_and_recovery`；精确候选结果 `1 passed, 7 deselected`，有 2 条既有 websockets/Uvicorn 弃用警告。干净依赖暂存副本 `npm test` 为 `194/194`。r72/r73 曾因 fixture 的自签 leaf 被 Electron 上游 TLS 拒绝（`UNABLE_TO_VERIFY_LEAF_SIGNATURE`）失败；改成一次性测试 CA + loopback leaf 后通过，且上游 TLS 校验仍开启。
候选：`desktop/dist/windows-delivery-20261023-r74-https-e2e/win-unpacked/Blackbox Analyze.exe`，245,590,016 bytes，Electron 44.7.2 x64 / electron-builder 26.18.0；EXE SHA-256 `F3E6F5B915B06DDE108586930EB03E63F4ED344950B9EF5295BA76C8ACC01ACA`，`app.asar` SHA-256 `F9B0CED0A06CDF96BC36528D905CACEE2FA31E83CFD0A672CC7133544CB7A47A`。unsigned/uninstalled，无 NSIS installer。Model A/B forwards=0，漏洞准确率与漏洞 verdict 均未评估。
验证记录：`research/desktop_interactive_workbench_v1/windows-delivery-r74-https-e2e-20261023/verification.json`（SHA-256 `706AC60756D184EA4847BDC81249DAF84AD0BB7BECB535B35E4CA67243771179`）；`smoke.json` SHA-256 `8BA6D9B733A7CCFA93511BC5E38D4AB408CBD4AF3D1E90A88713226AD4B5A6B9`。主窗口截图 `https-task-intercept-main-window.png` 与 GET/POST 编辑器截图保存在同目录。HTTPS 手动重放/响应差异、通用网站扫描、模型准确率、签名/安装/升级回滚仍待验收。

独立复测“每任务 Chromium profile、跨进程恢复、Cookie 隔离、左聊天/下方自动化”的真实 Electron 流程：

```powershell
python scripts/run_desktop_task_browser_session_recovery_e2e.py
```

runner 只使用临时本机页面、FastAPI 与 SQLite；截图中的聊天/工具卡明确标为界面测试，不产生 DeepSeek、模型或漏洞回执。

仅在一次性隔离靶场中验证“任务 Start → 双模型回执 → 受限计划 → 本机 adapter → 持久观察”时，可运行：

```powershell
python scripts/run_desktop_preflight_adapter_e2e.py
```

该 rehearsal 使用临时 SQLite、network-none 的匹配 fixture、实际 Chrome 与 CPU `legacy_v1` A/B forward；规划器是明确标注的脚本 test double，不调用 DeepSeek。单次 canary 观察仍是 `not_evaluated`，不能据此报告漏洞发现或准确率。

仅验证本机 CDP 拦截按钮与真实继续/丢弃路径时，使用独立临时 profile/证据目录并跳过 8861 健康请求：

```powershell
$run = "D:\workspace\blackboxanalyze\research\desktop_interception_e2e\run-$((Get-Date -Format yyyyMMdd-HHmmss))"
$env:BBA_DESKTOP_E2E='1'
$env:BBA_DESKTOP_TEST_USER_DATA_DIR=Join-Path $run 'profile'
$env:BBA_SMOKE_EVIDENCE_DIR=$run
$env:BBA_SMOKE_INTERCEPT='1'
$env:BBA_SMOKE_OFFLINE_BACKEND='1'
npm run smoke
```

smoke 临时启动 19793 本地工程页面并打开短暂应用窗口，验证真实网页点击、网络200、目标页无 Node/桌面 bridge、外部请求及暂停请求被阻断、模型面板可切换；在显式 `BBA_SMOKE_TASKS=1` 下还会经真实 loopback FastAPI/临时 SQLite 验证任务绑定、元数据批量写入、查询值不落盘、独立验证仍为 `not_evaluated`，服务端断开一次 SSE 后按 durable cursor 恢复，以及源码页按钮实际读取/解析 `/app.js` 并持久化请求所属页面与精确主框架文档响应→页面捕获关系。桌面任务测试还会点击“导出任务证据报告”，用 smoke 专属确定性保存位置验证真实 IPC → task API → Markdown 写入路径；正常应用仍使用原生 Save dialog。默认 smoke 不调用检测模型。设置 `BBA_SMOKE_INTERCEPT=1` 可在本机 19793 工程页验证任务绑定后的 CDP 拦截 UI：一条请求实际放行、一条请求实际丢弃且未到达目标；该分支使用仅存在于 smoke 内存的临时任务、不联系后端/8861、Model A/B forward=0、准确率未评估。设置 `BBA_SMOKE_OFFLINE_BACKEND=1` 可显式跳过 smoke 的 8861 健康请求。显式设置 `BBA_SMOKE_MODEL_B=1` 时运行真实 B 候选前向和 A 输入预检，但仍不验证漏洞准确率。仅当确认 DeepSeek 8861 bridge 没有监听时，才可设置 `BBA_SMOKE_CHAT_FAILURE=1`，验证聊天连接失败后输入保留且不产生回复；此分支会尝试一次真实 loopback 请求，不制造 provider 回执。退出后关闭页面服务和应用。默认结果写入 `D:\workspace\blackboxanalyze\desktop\evidence`；设置 `BBA_SMOKE_EVIDENCE_DIR` 可写入独立目录，避免覆盖既有证据。捕获标志仅表示截图 API 返回了图片，仍需查看实图。`source-panel.png`、`task-panel.png` 和 `workbench.png` 只捕获主 UI，不含原生子浏览器；`source-window.png` / `desktop-task-window.png` 是仅本应用窗口的合成图。

任务 API 离线 UI 专项：`BBA_DESKTOP_E2E=1 python -m pytest -vv -s tests/test_desktop_task_api_offline_ui.py` 使用临时 userData 和随机关闭的 loopback task API 端口；只对本机 8861 bridge `/health` 与该关闭端口做只读健康检查，不调用 DeepSeek 模型、不连接 PostgreSQL或靶场。前台打开 Electron，验证顶部正确显示任务 API 未连接、任务面板给出本机服务启动提示，不暴露 `fetch failed`/`ECONNREFUSED` 或 Electron IPC 包装错误，也不切换到临时数据库。该用例保存 `task-api-offline-window.png` 供目检，Model A/B、provider 与 probe 均为 0。

任务专属 Chromium 回环代理的精确包回归：先用唯一空证据目录构建后，设置 `BBA_DESKTOP_E2E=1`、`BBA_DESKTOP_STAGED_PACKAGE=1`、`BBA_DESKTOP_EXECUTABLE` 指向该 `win-unpacked` 程序、`BBA_SMOKE_REQUIRE_RENDERED_CHROMIUM=1` 和 `BBA_SMOKE_EVIDENCE_DIR`，再运行 `python -m pytest -q tests/test_desktop_task_listing.py -k test_desktop_node_client_real_http_and_recovery`。测试会检查固定本机 fixture 请求确实经过会话代理、进程退出后临时监听端口关闭，并保存主窗口、HTTP 代理卡与 Chromium 页面截图；不使用持久 PostgreSQL、DeepSeek、Model A/B 或外部网站。

task-bound Chromium HTTP Session 合同专项（从 `desktop/` 运行 `npm run test:task-browser-http-session`）：启动隐藏 Electron `<webview>`，仅连接一次性 `127.0.0.1` 页面与临时 userData，检查 `task-browser-http.cjs` 使用与该 webview 相同 partition 的 `Session.fetch`，GET/POST 继承该会话 cookie、请求体受限、手动重定向不跟随。不会连接任务 API、PostgreSQL、DeepSeek、A800 或外部网站；此专项只验证 transport/browser-session 合同，不代表 active scanner 已接入、独立 oracle 已运行或发现准确率通过。若需保存 JSON 结果，可预先指定空目录 `BBA_SMOKE_EVIDENCE_DIR`。

真实 source-bound POST → 可见 Chromium task-event broker 专项（明确 opt-in）：临时 SQLite API、一个 `network=none` 且无挂载的全新 Node fixture、任务隔离且实际显示的 Electron Chromium；Model A/B 各一次真实本地 forward，DeepSeek 产生父计划与回执后重规划，只有源准入的固定 loopback `POST /echo` 能进入浏览器 broker。报告与任务事件只保留签名元数据/哈希，不保留请求或响应正文；oracle 与准确率仍为 `not_evaluated`。不连接持久 PostgreSQL、不训练、不接触用户 Chrome 或外部网站。该专项会调用本机模型及已配置 DeepSeek endpoint，产生 CPU/服务算力消耗。

经普通左侧聊天发起的 Agent → 一次性授权预检 → 可见 BrowserView source-bound POST E2E 已通过，证据位于 `research/desktop_interactive_workbench_v1/agent-chat-preflight-source-post-20261022-062158/`。它额外覆盖了两项真实错误恢复：已完成预检回执不能再误按导航回执读取 `capture_id`；任务进入终态 `partial` 后，Agent 必须停止重规划工具。旧版无工具 DeepSeek 总结曾错误称预检未执行；后续改为依据任务服务回执生成最终摘要，见下方 2026-10-22 修复验收。该用例只用一次当前可见 Chromium 会话动作和 fresh disposable fixture，task=`partial`、oracle=`not_evaluated`、准确率未评估、后续派发=0。

Agent 先调用页面分析、再决定调用预检时，工作台会复用仍与当前任务、页面、浏览器代次和主框架绑定的同一个响应捕获 ID；主文档响应只允许绑定一次，不能为第二次捕获伪造新绑定。导航、框架切换或可信页面交互会使缓存失效。这个顺序的真实 DeepSeek 回归通过，证据位于 `research/desktop_interactive_workbench_v1/agent-chat-preflight-source-post-cache-final-20261022-071441/`，结果明确记录 `analyze_current_page → run_authorized_preflight` 和 capture ID 复用；它仍是工程路径验证，不是准确率或漏洞确认。

2026-10-22 的 fresh `dom_form` live E2E 复现并修复了左侧聊天把已执行预检说成“当前无权限/尚未执行”的反馈矛盾：成功/失败终态都从任务服务保存的受限回执生成确定性摘要，并把工具卡意图标为“执行前计划”。报告位于 `research/desktop_interactive_workbench_v1/agent-chat-summary-final-20261022-074359/live-visible-preflight-e2e.json`，smoke 位于同目录；DeepSeek plan 仍真实调用，终态总结不再重复请求模型。测试 `1 passed`；一次性 network-none fixture 已清理；oracle/准确率未评估、training=false。

```powershell
$env:BBA_VISIBLE_BROWSER_LIVE_PREFLIGHT_E2E='1'
$env:BBA_VISIBLE_BROWSER_LIVE_PROFILE='source_post'
$env:BBA_SMOKE_AGENT_PREFLIGHT_CHAT='1'
$env:BBA_SMOKE_VISIBLE_PREFLIGHT='0'
$env:BBA_VISIBLE_BROWSER_LIVE_FORCE_PAGE_ANALYSIS='1' # also exercise analyze -> preflight capture reuse
$run=Join-Path 'D:\workspace\blackboxanalyze\research\desktop_interactive_workbench_v1' ('live-source-post-visible-'+(Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Path $run | Out-Null
$env:BBA_VISIBLE_BROWSER_LIVE_EVIDENCE_DIR=$run
python -m pytest --rootdir=tests tests/test_audit_browser_execution.py::test_live_preflight_reaches_the_same_visible_chromium_when_explicitly_enabled -vv -s
```

`BBA_VISIBLE_BROWSER_LIVE_EVIDENCE_DIR` 必须是一个新的空目录。`dom_form`（默认）保留原 DOM 路径；`source_post` 只切换到匹配的 HTTP POST 合成来源。开启 `BBA_SMOKE_AGENT_PREFLIGHT_CHAT` 后，测试从正常左侧聊天提交任务，经真实 DeepSeek 规划、服务端匹配的单次预检、当前可见 Chromium 和最终无工具聊天；不得同时启用旧的直接预检入口。这个专项只证明本机 task-bound 工程执行链路，不是 XSS/SQL 漏洞验证或模型准确率验收。2026-10-22 的通过证据记录在 `agent-chat-preflight-source-post-20261022-062158/`。

真实 loopback + 独立 SQLite + Electron 的集成验收命令：

```powershell
$env:BBA_DESKTOP_E2E='1'
python -m pytest tests/test_desktop_task_listing.py tests/test_audit_task_store.py -q
```

如需连同真实 B 前向验证桌面按钮与持久回执：

```powershell
$env:BBA_DESKTOP_E2E='1'
$env:BBA_SMOKE_MODEL_B='1'
python -m pytest tests/test_desktop_task_listing.py::test_desktop_node_client_real_http_and_recovery -q
```

真实 DeepSeek + Electron Agent 页面源码路径（明确 opt-in；发出 task-bound JSON 计划，走当前页面源码分析、Model A 输入预检与 Model B 候选前向，随后按模型计划继续只读工具/回答；使用隔离 SQLite，只接触临时 `127.0.0.1:19793` 工程页，不接触现有 PostgreSQL 或其它靶场业务路由；会消耗 DeepSeek 服务算力和本机 CPU）：

```powershell
$env:BBA_DESKTOP_E2E='1'
$env:BBA_SMOKE_CHAT_LIVE='1'
$env:BBA_SMOKE_EVIDENCE_DIR="D:\workspace\blackboxanalyze\research\desktop_workbench_deepseek_task_chat_v1\ui-live-$((Get-Date -Format yyyyMMdd-HHmmss))"
python -m pytest tests/test_desktop_task_listing.py::test_desktop_node_client_real_http_and_recovery -q
```

检查输出目录内 `smoke.json`、`restore-smoke.json`、`deepseek-chat-window.png` 和 `deepseek-agent-tool-window.png`。聊天/计划正文不会写入任务事件或 smoke JSON；持久报告中会有真实 DeepSeek 的计划回执、绑定当前页面捕获的只读工具回执、Model B 候选回执及普通聊天回执。计划可在工具后继续重规划；每轮最多六次受约束工具调用。页面分析和 HTTP 历史工具各限一次；同源安全导航会自动采集新页面、脚本与模型回执，Agent 可继续选择新捕获页上的不同链接。Model A 仅输入预检，`model_receipts` 仍为空，漏洞 verdict 仍是 `not_evaluated`，动作数为 0。测试不会自动启动隧道或 provider；8861 与其配置的 upstream 必须已就绪。

预检结束后，聊天会再请求一次同任务、无工具权限的 DeepSeek 文字总结；若 DeepSeek 不可用，聊天退回本机执行回执，不会重放预检。自动化面板与任务报告仍是执行状态的权威来源。若当前调查轮次已结束，UI 会移除模型提出的“在同一任务继续规划”建议，并标明需要新建授权调查。

2026-10-23 的 r65 packaged DOM-POST smoke 验证了这条完整对话路径：真实 `DeepSeek-V4-Flash-0731` task-bound chat 回执 1 条，`tools_offered=false`，执行/漏洞权限均为 false；精确 r65 Windows package 启动了真实 Chromium 与 network-none 本地 fixture。该轮 verdict=`not_evaluated`、准确率未评估；A/B 各一次 legacy v1 CPU forward 不是当前模型准确率证据。证据：`research/desktop_interactive_workbench_v1/post-preflight-deepseek-summary-packaged-r65-20261023-r1/verification.json`。

真实 DeepSeek + Electron HTTP 历史 Agent 分支（opt-in；先基于工程页已记录的 HTTP 观测发一次 JSON 计划，执行只读投影并请求一次摘要回答；隔离 SQLite/临时 `127.0.0.1:19793`，不触碰现有 PostgreSQL，不发送、重放或修改网站请求）：

```powershell
$env:BBA_DESKTOP_E2E='1'
$env:BBA_SMOKE_CHAT_HTTP_HISTORY='1'
$env:BBA_SMOKE_EVIDENCE_DIR="D:\workspace\blackboxanalyze\research\desktop_workbench_http_agent_v1\live-smoke-$((Get-Date -Format yyyyMMdd-HHmmss))"
python -m pytest tests/test_desktop_task_listing.py::test_desktop_node_client_real_http_and_recovery -q
```

检查 `smoke.json`、`deepseek-chat-window.png`、`deepseek-agent-tool-window.png`。真实回执只含 task/turn、HTTP 投影 SHA-256、观测计数和权限分类；该工程 smoke 不参与训练或漏洞准确率。

该工程页面不参与训练/独立准确率评估。`desktop/evidence/source-model-b-receipt.json` 保留该次真实回执、A 输入预检与安全源摘要，`source-model-b-window.png` 为实际应用合成截图；Model A forward 明确为 0，预检失败不会被 B 结果替代。

### 2026-10-21 联机验收记录

DeepSeek A800 的唯一启动说明在 `D:\workspace\genvideos\其他AI操作手册-DeepSeek-A800.md`。根目录 `D:\workspace\blackboxanalyze\start.ps1` 按该配置建立 `127.0.0.1:18001 → 远端 127.0.0.1:8001` SSH 隧道，先用 `/v1/models` 核对模型身份，再复用唯一、可识别且健康的 `app.local_server` 8861 桥接；未知或多重端口占用会 fail closed。8861 `/health` 只证明桥接进程可达，不代表 A800 上游在线。2026-10-22 一次真实 E2E 正是因 tunnel 未启动而收到 502 `connection_error`；运行 `start.ps1` 恢复隧道并确认模型身份后，r8 DOM 和 POST E2E 均通过。桌面测试不会自动启动 SSH 或 provider。

当前源码的真实 Electron/Chromium + SQLite + DeepSeek 页面路径已通过：一个 task-bound 请求中实际发生 3 次规划（页面源码工具、HTTP 历史工具、最终 answer）、2 个只读工具回执；Model B 在 CPU 实际前向 5 次，Model A 因词表/未训练嵌入只做预检（forward=0），无探针或网络动作，准确率未评估。独立 HTTP 历史分支也通过：真实模型选择 `inspect_http_history`，实际读取 5/5 条本任务请求摘要，不含正文/参数值且不发送请求。验收目录分别为 `research/desktop_interactive_workbench_v1/live-agent-final-20261021-113036/` 与 `research/desktop_interactive_workbench_v1/live-http-agent-final-20261021-113551/`；实际窗口截图已检查。

这两条是只读工程 fixture 上的真实模型互动验收，不代表漏洞准确率。Model A 仍未前向、Model B 候选未校准；失败工具回执驱动的真实 provider 重规划目前只有合同/单元测试证据，尚无实时故障注入验收。整体目标仍未完成。

## 恢复与回滚

需要保留登录态时，在任务面板选择“为地址栏目标新建隔离任务”；页面会在新任务的独立 profile 中打开，不复制其他任务的 cookies。单独使用地址栏打开页面仍支持无后端的临时浏览。

每个持久任务使用独立的 Electron `persist:` Chromium partition，避免同源不同任务共享 cookies/localStorage；任务浏览器数据只留在本机用户数据目录。最近查看的任务 ID 保存在 `last-audit-task.json`；上次页面 URL 单独使用 Electron `safeStorage`（Windows OS-backed encryption）加密保存，不发给任务 API、DeepSeek、模型或报告。恢复任务后必须由用户点击“恢复隔离 Chromium 会话”；只有状态仍为 `created` 的任务可重新绑定并打开上次页面。已启动/终态任务只恢复记录与事件流，不重放不确定动作。若本机安全加密不可用、页面记录损坏或范围不符，恢复会 fail closed，让用户在地址栏重新打开授权页面。

退出应用会关闭 Chromium WebContents 和进行中的对话请求，但不会删除任务隔离 profile；这是为保留登录态而设计的本机数据保留。在任务详情里可以显式点击“清除登录态”删除单个任务的 cookies、站点存储、cache 与加密页面位置；当前绑定任务必须先切换，避免清理正在使用的浏览器上下文。清理不会删除服务端任务、事件或报告。服务端任务/事件/报告仍由既有 FastAPI/PostgreSQL 持有；未更改既有后端入口，无需切回部署。初版新增文件集中于本目录，未替换原 Web/MV3 UI。通过 `package-lock.json` + `npm ci` 重建；不要为回滚删除用户数据库或整个项目。Windows 安装包详见上文“Windows 安装版”；当前安装包未签名。

#### Task-report confirmation and export

A signed single-lane oracle positive is preserved as an observation but appears as `candidate` in the task report until the same task supplies the complete matched-control suite (candidate/reference positive, matched negative, ASK not evaluated, fresh isolated evidence). A cross-task evaluation suite cannot confirm a single task. The export now includes a bounded structured typed-effect assessment and source-hash-correlated static locations; it deliberately keeps product vulnerability, data-flow, impact, severity, and model-accuracy claims unconfirmed.

DeepSeek failures retain only a bounded allowlist of failure category and bridge/upstream HTTP statuses; raw provider error bodies are not persisted. The task timeline and exported evidence summary can distinguish an unavailable bridge from a completed task-bound plan. The same-task E2E report schema v2 separately records whether a plan was requested, a valid plan receipt completed, and a read-only tool receipt completed. Older v1 diagnostic artifacts are preserved as written.

首次 task-bound 计划若被严格 JSON/权限合同拒绝，桌面端不会重发计划或执行工具，而是最多回退一次到普通、无工具权限的 DeepSeek 对话；回复明确说明“计划未通过校验、没有执行工具”，并给出下一步。后续计划失败则只根据本轮已经保存的只读观测总结，不重放工具。该恢复路径已用实际 r16 unpacked app、确定性首计划失败注入和真实 DeepSeek 文本回答完成 packaged Electron E2E；证据位于 `research/desktop_interactive_workbench_v1/packaged-initial-plan-fallback-r16c-20261022-1911/`。该场景没有执行浏览器动作或漏洞探测，也没有评估准确率。

## r18 历史候选与完整链路验收（2026-10-22）

当时最新的 staged x64 unpacked 候选为 r18：`dist/windows-delivery-20261022-r18/win-unpacked/Blackbox Analyze.exe`；对应 NSIS 安装包见上文。两个文件均未签名，安装程序未安装。精确 r18 unpacked 在 `research/desktop_interactive_workbench_v1/packaged-r18-dispatch-diagnostic-20261022-2045/` 完成一次真实 DeepSeek → 可见 Chromium → task-bound adapter → 独立 matched oracle E2E：候选、参考、hard-negative 各 2 个角色，ASK 1 个，共 7 个 fresh disposable 容器/浏览器会话；正负对照与 ASK 行为均与固定 typed oracle 一致，6 个 evaluator 角色由独立 evaluator 调度。容器为 `network none`、无挂载、只读根文件系统，结束后全部清理。此轮用 `DeepSeek-V4-Flash-0731`，任务 worker 的 legacy 工程模型 A/B 各有 1 次前向；页面候选 Model A 仍因词表/未训练 embedding 阻塞、forward=0。虽收到 `REPAIR` 反馈计划，`model_feedback_actions_observed=0`、没有第二个模型动作派发。fixture verdict=`confirmed_positive` 只代表本地 typed effect，生产漏洞与模型准确率均未评估。该次 E2E 为诊断而临时启用了本机 CDP 调试端口；没有改动打包代码或持久服务。

首轮 r18 测试曾因 harness 仅等待 45 秒而过早失败：授权计划约在 task 创建后 49 秒才落盘，尚无 adapter failure receipt。测试已改成“planner/model 观察最多 180 秒、授权计划落盘后 adapter dispatch 最多 60 秒”。随后一次无 CDP 重复运行在严格本地验证时停于 `deepseek_plan_contract_rejected`：页面只读分析已完成，未建 preflight job、未发探针、oracle 未运行；此前确实没有放宽权限合同或重发计划。
为降低格式波动而不削弱安全门，`app/deepseek_task_planner.py` 现在请求严格 `json_schema` 输出：工具枚举按服务端当前能力生成，导航参数有独立精确形状；既有 `_normalize_plan`、任务 capability 校验与候选 ID 绑定仍是最终门，未增加自动重试。8861 的 `DeepSeek-V4-Flash-0731` 对严格 schema 的无任务探针通过，记录在 `research/desktop_interactive_workbench_v1/deepseek-json-schema-live-probe-20261022/`。
随后以精确 r18 `win-unpacked` 程序（未签名、未安装），连接当前源代码启动的临时 FastAPI + SQLite，再次完成无 CDP 的真实 DeepSeek + 可见 Chromium E2E：`analyze_current_page → run_authorized_preflight`，任务绑定和独立 matched oracle 完成；候选正例 2/2、参考 2/2、匹配阴性 2/2（误报 0）、ASK 1/1 未发送，7 个 fresh BrowserView/容器角色均观察成功。Model A/B 工程前向各一次 CPU 属于 `legacy_v1_cpu_engineering_only`，不是当前训练候选；反馈计划重复 `ASSEMBLE` 未改变动作，因此没有模型授权的后续浏览器动作。fixture typed effect 只证明这个隔离靶场，不是生产漏洞、业务影响或模型准确率。
本次完整回执与截图在 `research/desktop_interactive_workbench_v1/packaged-r18-json-schema-live-e2e-20261022/`（verification SHA-256=`d74259fe83cd40a5fcdbfa0ef4e7c35f2b7bcc369d0f5fb29dea2d8c538ccaa3`）；报告/工具面板截图已目检。持久 API `127.0.0.1:8000` 仍健康、任务表为空，但 PID 29316 于 17:45 启动，尚未加载这次 planner 源码更新。为应用更新的重启命令在工具执行前被平台策略拒绝，进程没有停止，PostgreSQL 未修改；真实客户端 E2E 使用临时 API/SQLite。整体 repeatability、当前训练模型准确率、生产网站扫描和已安装/签名交付仍未验收。

r17 的 POST 字段编辑、持久拦截记录、Markdown 报告和只读恢复 E2E 仍是有效历史证据：`research/desktop_interactive_workbench_v1/packaged-intercept-post-form-r17-20261022/`。它只覆盖本机 disposable fixture 工程链路，不代表任意网站扫描或漏洞准确率。

## r20 手工 GET 重放交付候选（2026-10-22）

r20 由当前桌面源码构建，包含 HTTP 历史详情内的 task-bound 手工 GET baseline/单参数变体比较入口。保留 r18/r19 历史产物，未覆盖既有候选。`electron-builder` 26.18.0 / Electron 44.7.2 构建成功，`description` / `author` 元数据已补齐；NSIS 安装器与 unpacked app 均未签名，安装器未执行。

精确 r20 `win-unpacked\Blackbox Analyze.exe` 通过隔离 Electron/Chromium E2E：只连接临时 `127.0.0.1:19793` fixture；用户逐次确认基线和变体，二者均 HTTP 200，临时正文对比为 `changed`；只持久化 2 条去值化观察，task verdict=`not_evaluated`，模型 forward=0、probe action=0、provider call=0。截图已检查。这是手工 HTTP 工程工具验收，不是 Agent 探针、漏洞判定、模型准确率或安装器安装/回滚验收。

验证：`npm test --prefix desktop` = 151 passed；精确 r20 packaged pytest = 1 passed, 7 deselected（2 条既有 websockets/Uvicorn deprecation warnings）。证据目录 `research/desktop_interactive_workbench_v1/packaged-manual-http-replay-r20-20261022/`；verification SHA-256=`2E4640A3AC9DCFF1C5739686649B474F3F90518FBC17A3470862687ECF839A6E`，smoke SHA-256=`F696248002FE5B343CB7FA0318A28F6D44C58ECE04C32BED8762B69D160FDC58`，screenshot SHA-256=`8BAE68B6B781AF8F4E04E62C22025E59B02CB863DFDC2CF862DFDBECE40FAD16`。整体目标仍 active/incomplete；真实准确率、当前训练模型 dispatch、签名安装和更新/回滚仍是开放门。

精确 r20 unpacked 还通过 task-bound Chromium 会话重启恢复测试：Electron 关闭后重新启动，恢复同一 `created` 任务、加密保存的位置和任务专属 cookie；不重放任何动作，其他任务 cookie 不存在。`browser-session-setup.json` / `browser-session-restore.json` 与 UI 截图均在 `research/desktop_interactive_workbench_v1/packaged-r20-session-recovery-20261022/`，verification SHA-256=`D3483B7F40DE5634D32486446B53E9C3A762F80775CAD83A6A2DC662964ABC23`。这仍是临时 SQLite＋本机 cookie fixture 的恢复工程验收；不代表生产站登录态长期有效，也没有运行 NSIS 安装/卸载或更新/回滚。

## r21 手工重放证据送入 Agent 上下文（2026-10-22）

r21 在手工 GET 基线/变体旁保存严格、去值化的比较回执，并将其作为同任务 HTTP 历史的客户端线索交给 DeepSeek 规划器。unknown/not-observed 不会被降成“相同”或空正文；缺少先前同任务基线、路由形状不匹配或回执字段非法时，投影会撤销比较结论并标为 `inconclusive`。DeepSeek 提示明确要求不得把响应差异当成漏洞/业务效果证明，也不得要求用户粘贴正文、查询值或头值。

测试：`npm test` = 152 passed；相关 Python 回归 = 85 passed；精确 r21 unpacked 的隔离 Electron/Chromium GET 重放 E2E = 1 passed。基线与变体各收到 HTTP 200，正文变化；只持久化 2 条去值化、同路由绑定观察，独立结论仍为 `not_evaluated`，Model A/B、provider 和探针调用均为 0。源代码与精确 r21 包证据分别在 `research/desktop_interactive_workbench_v1/manual-replay-comparison-source-e2e-20261022/`、`research/desktop_interactive_workbench_v1/packaged-manual-replay-comparison-r21-20261022/`。截图已目检。

额外的精确 r21 live DeepSeek UI smoke 没有完成其严格要求的 `inspect_http_history` 工具流：模型从任务上下文中的既有 5 条 GET 摘要直接回答，安全地指出这些是客户端观察且没有发送/重放/修改请求；plan receipt 为 `decision=answer`，没有工具回执/独立聊天回执，因此该 smoke 记为失败，不将它当作工具执行证据。要验证工具派发，应在后续夹具中提出初始摘要未包含、只能通过历史投影回答的具体问题。证据与截图：`research/desktop_interactive_workbench_v1/packaged-deepseek-http-history-r21-20261022/`。该失败不改变手工重放 E2E 的通过结果；整套产品目标仍 active/incomplete，模型准确率、全自动扫描和安装器安装/回滚均未验收。

## r22 DeepSeek 对照答复与 Windows 候选（2026-10-22）

r22 在用户可见回复层把已知的内部枚举/字段名改为自然中文，同时保留原始持久化回执不变；DeepSeek 的规划提示也要求用“独立验证”等普通表达。手工同源 GET 基线/变体在 disposable `127.0.0.1:19793` fixture 中都返回 200，响应正文有变化，状态码、内容类型和长度不变。模型从同任务已有摘要直接给出安全的 `answer`，没有为重复已知事实多调 HTTP 历史工具；回复说明这只是客户端观察，不能确认漏洞，并建议只读后续检查。2 次确认提示已脱敏，2 条去值化观察持久化，查询值没有落盘；任务仍为 `not_evaluated`，Model A/B forward=0、probe=0，准确率未评估。

验证：`npm test --prefix desktop` = 153 passed；`tests/test_deepseek_task_planner.py` 与 `tests/test_desktop_task_listing.py` = 31 passed（2 条已有 websockets/Uvicorn deprecation warnings）；源码真实 DeepSeek/Chromium E2E = 1 passed；精确 r22 unpacked E2E = 1 passed。实际 r22 截图已目检：左侧是简明中文分析，右侧 Chromium fixture，底部为基线/变体细节。r7–r12 迭代暴露了 smoke 断言对中文措辞过窄、并且先于底部 HTTP 详情刷新计算通过状态的问题；已按真实用户可见 UI 修正后由源码 r13 与精确 r22 分别通过。证据目录：`research/desktop_interactive_workbench_v1/manual-replay-deepseek-source-e2e-r13-20261022/`、`research/desktop_interactive_workbench_v1/packaged-manual-replay-deepseek-r22-20261022/`；该交付目录 `verification.json` SHA-256=`762E2B9726D6304A566C05A66CE649CB22E7C637D2F70B49A63B2D4E8BCF15ED`。

r22 安装器 SHA-256=`052318CB47ED97279047C23CDA932FB9088FE0197C764EEC09F5BA7848124265`；unpacked executable SHA-256=`D2F706F65C0761B50A6F1C5AD21F21DB75CE744E3406F356284BB82BB565BE93`。两者均 unsigned；安装器未执行或安装。当前 8000 任务 API 的 PID 29316 仍早于计划合同：root health=`ok`、任务 health=`ready`，但响应缺少 `planner_contract_version`。PostgreSQL Alembic 003、必要任务表和现有迁移前备份已由此前只读证据确认，因此本轮没有重复迁移或数据库写入。精确进程刷新此前遭执行策略拒绝，未改走其他进程控制方式；需要通过获准路径重载，再核对合同字段。整体自动扫描、模型漏洞准确率、安装/更新/回滚仍未验收，产品目标 active/incomplete。


## r26 Safe-navigation DeepSeek/Chromium/report E2E（2026-10-23；unsigned candidate）

r25 曾被 smoke 错判失败：真实 DeepSeek 完成页面分析和同源导航后又读取一次只读 HTTP history；旧验收把 2 张工具卡和模型名标签写死。更新后的 smoke 改为校验同任务、同 turn 的实际计划/工具顺序，接受 2–3 个 allowlisted 只读工具、最多一次 `inspect_http_history`，同时检查历史投影分类、观测计数、SHA-256 和不含原始 path。r25 原始失败保持为失败记录。

精确 r26 x64 unpacked app 通过真实 Electron + Chromium + DeepSeek-V4-Flash-0731 对本地 loopback fixture 的 E2E：`python -m pytest -q tests/test_desktop_task_listing.py -k test_desktop_node_client_real_http_and_recovery` → 1 passed, 7 deselected（2 条既有 websockets/Uvicorn 弃用警告）；`npm test` → 156 passed。该轮模型选择 `analyze_current_page → navigate_safe_link → answer`：最终任务报告 plan=3、completed tool=2、failure=0、chat receipt=0；Model B 候选 CPU forward=5；Model A preflight 有记录但 forward=0，当前模型仍因 `blocked_input_vocabulary_and_untrained_rows` 被阻塞。没有发 probe；准确率未评估；报告状态 `not_evaluated`。r26 这次没有选取可选 HTTP-history 工具，因此更新的 optional-history 多工具分支尚未在通过的 exact-package 运行中单独复测。

候选目录 `dist/windows-delivery-20261023-r26/`；NSIS 安装器 SHA-256=`8F3EBAF08E8430FD20FD5EF9F47B72E85DB618210E6B33E2954E722EBCDA4136`，unpacked exe SHA-256=`B948BA15DAC42831FAF17B0EA4F2696E3BF93C36F8B3F4346A6CC59565DFE2D8`。两者均 unsigned，未安装。E2E 证据：`research/desktop_interactive_workbench_v1/packaged-agent-safe-navigation-r26-20261023/`；smoke SHA-256=`67CBE3A4F83C82077BD5F62063DEB1DA0DF497F462E3257F2A159635D43F8BBB`，报告 SHA-256=`614B488E3D8EC353B2CC9C354CF84ED0FEBDB1FCB23A86CB4C30CAC801CA614A`。完整桌面截图显示实际 BrowserView 页面并通过 rendered gate；单独 Chromium capture 失败且为黑图，不作为渲染证据。持久 PostgreSQL/task API、PID 29316、用户 Chrome 和模型 checkpoint 均未触碰。整体目标仍 active/incomplete：Model A 可用推理、准确率、任意网站覆盖和签名安装/升级/回滚仍待完成。


## r27 真实 HTTP-history 多步 Agent 候选（2026-10-23）

在 r26 的页面分析/同源导航 E2E 后，新增 smoke-only `BBA_SMOKE_AGENT_SAFE_NAV_HISTORY=1`，要求 DeepSeek 在打开详情页后调用真实任务内只读 HTTP 历史工具。精确 r27 unpacked Windows app + Chromium + 实际 DeepSeek + 最终证据报告通过：工具顺序为 `analyze_current_page → navigate_safe_link → inspect_http_history`，末尾由结构化任务历史摘要作答。history 读取 7/7 条任务摘要，包含 `/details` GET 200 HTML 与 `/details.js` GET 200 JavaScript；无请求重放/探针。测试 `1 passed, 7 deselected`（2 条既有 websockets/Uvicorn deprecation warnings），`npm test` 156 passed。最终报告 plan=4、工具完成=3、失败=0、独立 chat receipt=0，verdict=`not_evaluated`、准确率未评估。

Model B 候选有 5 次 CPU forward；Model A 仍因 `blocked_input_vocabulary_and_untrained_rows` 阻塞、forward=0；这不是漏洞检出率证据。截图已目检；完整桌面图显示左侧 history 摘要、右侧 `/details` Chromium、下方只读 history 自动化回执。独立 BrowserView capture 仍黑图，勿将其当视觉验收证据。

候选 `dist/windows-delivery-20261023-r27/` 未签名、未安装。安装器 SHA-256=`BFE2C0740FEE33A9AA4074093153A586D66FFF0091369A8B88A0E15D982B645C`；unpacked exe SHA-256=`EF25E1902A8D5B6277A1E07DE91EF3DADEE08C5633AB423D5B7F8682CEEAE3DC`。证据目录 `research/desktop_interactive_workbench_v1/packaged-agent-safe-navigation-history-r27-20261023/`；smoke SHA-256=`EA7776B58398E5091CF5C91CA68BBEE17FF336DC6DF3B132CDFC5ED849331017`；report SHA-256=`F96D40BB4FF9B1C1195263A189859FF1E4962D6245A8D0AE29A732A40EB10F38`。目标仍 active/incomplete；Model A/B准确率、fresh-reset matched oracle、签名安装/更新/回滚仍未验收。

### 2026-10-23 — Capability-panel smoke data is explicitly synthetic

The UI-only capability smoke inserts a synthetic task fixture to check layout; it does not call a model/provider, create a persistent task, or run a probe. Its panel now labels the fixture `界面测试样例 · 合成回执` and says it is display-only, while real task details retain `当前任务 · 真实回执`. Verified both the isolated/offline smoke and a read-only rendered UI check against the live loopback API. The live API is health-ready but its planner contract is outdated; plan dispatch is rejected before POST. Evidence: `research/desktop_interactive_workbench_v1/task-api-contract-ui-labelled-20261023-0020/verification.json`.

## r28 current-source Windows package and matched-oracle E2E — 2026-10-23

Candidate: desktop/dist/windows-delivery-20261023-r28/. The exact unpacked app was built from the current desktop source. node --test packaging.test.cjs passed (1 test). The staged NSIS installer is 120,293,592 bytes, SHA-256 82C90F156A1B63B9710B324CF76E8D8A23BA8CC04BD3334F81DB9C20E49FDF5E; the unpacked Blackbox Analyze.exe is 245,590,016 bytes, SHA-256 6377E9AE32715E5E223F4B95F15104BAF00E69B8AAABA1E922F291DA2FE39121. Both are unsigned; the package has not been installed.

Exact r28 package E2E with local DeepSeek, visible Electron Chromium, and the authorized network-none fixture passed: python -m pytest -q tests/test_audit_browser_execution.py -k live, with BBA_VISIBLE_BROWSER_LIVE_MATCHED_SUITE_E2E=1 and BBA_DESKTOP_EXECUTABLE set to the r28 win-unpacked executable: 1 passed, 7 deselected, two existing websockets/Uvicorn deprecation warnings. Report: research/desktop_interactive_workbench_v1/packaged-agent-preflight-matched-r28-20261023/live-visible-preflight-e2e.json, SHA-256 A5CB6A97DB645B5377C98BCA452CF59A24DA07A398EDDC631FB324960BB3419F. Smoke SHA-256 1478D35BEBD0360AE37D32973D1B278CEF2C9006D1D641DDB9823DDA85F9EABD.

Evidence: provider-reported DeepSeek-V4-Flash-0731 issued task-bound plan and feedback receipts. Both A and B each forwarded once, but only through legacy v1 CPU engineering profiles, not the current trained candidate. DeepSeek returned ASSEMBLE again after the first action, action_changed=false, so no model-directed follow-up action was dispatched. The independent same-task fresh-reset evaluator then recorded six roles (two candidate, two reference, two hard-negative) plus one observe-only action across seven fresh containers/browser contexts; network=none, read-only root, no mounts, source/origin binding matched, one expected dialog, and zero blocked requests. The evaluator confirmed only the disposable fixture effect; task verdict confirmed_positive does not establish a production website vulnerability or model accuracy. Training=false and accuracy_evaluated=false.

A separate run with the matched suite disabled ended after one candidate action because real DeepSeek repeated ASSEMBLE; the service rejected the unchanged follow-up and did not send it. The generic smoke expected two actions and failed action-set completeness. This is preserved separately at research/desktop_interactive_workbench_v1/packaged-agent-preflight-matched-r28-20261023/diagnostics/feedback-noop-default/; do not turn the matched evaluator's six actions into model-selected follow-up evidence.

The actual Electron screenshots visible-browser-execution-window.png and visible-browser-final-report-window.png were inspected: left chat and same-task Chromium are visible; the lower automation and finding panels distinguish the fixture oracle result from unconfirmed production status. Remaining delivery gates: signed install, upgrade/rollback, current trained A/B candidate and accuracy, and the stale persistent task API contract.

## r31: DeepSeek feedback no-op and evaluator-continuation semantics (2026-10-23)

The task-bound preflight receipt now preserves feedback_action_changed as true, false, or null; the UI no longer guesses a missing value. An unchanged ASSEMBLE/REPAIR plan is a visible safe stop with no repeated dispatch. ASK and ABSTAIN are described as their own terminal choices. When a matched evaluator independently runs its fixed controls, the summary states that those evaluator roles continued separately rather than saying the whole task stopped. The live smoke checks oracle status from the task-bound structured receipt instead of requiring one exact natural-language enum string. The non-matched two-action follow-up branch remains valid when DeepSeek actually changes its action.

Checks: Python focused browser/preflight/planner suite = 46 passed, 3 skipped; desktop npm test = 157 passed; node syntax checks passed; packaging closure test = 1 passed. Exact r31 Windows x64 NSIS candidate is in desktop/dist/windows-delivery-20261023-r31/. Installer SHA-256 3B8BA838CF422BF23331AD025D061D39B8F65A5C214A09C5C65CAC9ACB6AA1EC; unpacked executable SHA-256 61972468A5D32589681F0053DEB742F4873A779FA2D90BE87E8E6F51A11D91F3. Both are unsigned and uninstalled.

Exact r31 non-matched DeepSeek + visible Chromium E2E passed: one candidate action, feedback ASSEMBLE with action_changed=false, zero follow-up dispatches, worker safely rejected the duplicate plan, task partial, oracle and accuracy not evaluated. The UI clearly says the feedback action did not change and no duplicate was dispatched. Report SHA-256 41BBCCA2F4D6C3265B69088FD6D2BD48928EED96D1F65C47513CC572ABB87C07; smoke SHA-256 EA18B2EA17D39D9664147B1DB278B947ADD7AADAFD9FC8354AF39881B2543B94.

Exact r31 matched-suite E2E passed: DeepSeek again did not add a model-directed follow-up, while the independent evaluator separately recorded six candidate/reference/hard-negative roles plus observe-only, seven fresh isolated contexts total. Its confirmed_positive applies only to the disposable fixture; accuracy_evaluated=false and training=false. The final UI makes the independent evaluator continuation explicit. Report SHA-256 B1290EAFA9B400FD834D5EC13899D80448F1CC5B696457F1DE5625B75DC97130; smoke SHA-256 DF463DCA51269CAE0BCEA09F29B0863F15F49359E42DE367B10C291E1612D382. Screenshots for both outcomes were inspected.

Earlier r29/r30 live attempts exposed brittle smoke assumptions (exact response wording and assuming every non-matched run must have zero follow-ups); these were corrected using structured receipts and separate one-/two-action assertions. r31 now passes both real DeepSeek branches. This remains engineering/integration evidence, not vulnerability accuracy or production-site evidence.

PostgreSQL recheck: Alembic is already at 003_website_audit_tasks head; audit_tasks, audit_actions, and audit_events exist with 0 rows. An existing 18,530,942,267-byte cluster dump is present; no new backup, migration, or database write was needed. PID 29316 still owns 127.0.0.1:8000: root health is ok and task health is ready, but the task-health body omits planner_contract_version although current source includes it. The previously attempted process-control action was rejected by execution policy; no alternate route was used, so the running API contract remains stale.

Remaining: refresh PID 29316 only through an approved process-control path; signed install/update/rollback; current trained Model A/B forwards and independent accuracy gates. Overall goal remains active/incomplete.

Evidence directories: research/desktop_interactive_workbench_v1/feedback-action-stop-r31-20261023/ (non-matched report and smoke above) and research/desktop_interactive_workbench_v1/feedback-matched-summary-r31-20261023/ (matched report and smoke above).

## r64 NSIS version upgrade and manual rollback rehearsal (2026-10-23)

Built an unsigned 0.1.1 NSIS package from the same r64 feature source with only the package version metadata changed. In a fresh workspace-only install path, installed the 0.1.0 r64 package, ran its local smoke, installed 0.1.1 over that same path, then verified 0.1.1 and ran the installed-app smoke again. Both smokes passed: the local Chromium fixture click worked, external and paused requests stayed blocked, and model forwards were 0 with accuracy not evaluated.

The rollback rehearsal uninstalled 0.1.1, verified the test install and registration were removed, reinstalled the known-good 0.1.0 package, verified its executable matched the r64 candidate, and passed the rolled-back app smoke. A test-only user-data marker survived update, uninstall, and reinstall. The final test install, registry record, shortcuts, and processes were removed; smoke evidence and test user data remain under desktop/dist/windows-delivery-20261023-r64-update-rollback-test/.

Packaging contract: node --test packaging.test.cjs passed 1/1. Full record: research/desktop_interactive_workbench_v1/windows-delivery-r64-update-rollback-20261023-r1/verification.json, SHA-256 0DD4E1AC726C01613E991EB460D31DAF2330A202E2231D5CE4AC89B82EFDDA4C. This is a manual uninstall/reinstall rollback rehearsal, not an automatic updater or downgrade. Version 0.1.1 changes only metadata; no migration or changed feature code was exercised. The installer is unsigned, production-profile preservation was not tested, and no model accuracy or general website-detection claim follows from these local smokes.

## r44 stale task-API contract is explicit in the Windows candidate

The task-health route still answers HTTP 200 `ready` without the current `planner_contract_version`. The health strip previously called this state “任务服务可用” while separately showing an old planner contract; it now says “任务 API 可达” and keeps “计划合同过旧” distinct, matching the composer warning that Agent tasks cannot continue until the local API is updated. `tests/test_desktop_task_api_ready_ui.py` can exercise both the source UI and an explicitly staged Windows candidate.

Candidate: `dist/windows-delivery-20261023-r44/win-unpacked/Blackbox Analyze.exe`, x64 Electron 44.7.2 / electron-builder 26.18.0, SHA-256 `5AA1B66C965F3DDBA6425938391C2EAF99883F94DC65E1045A0CAD4C5481891C`, unsigned and not installed. The exact r44 executable passed the live read-only API UI test (`1 passed`); the shown model/feature cards are a marked synthetic display fixture, with zero provider calls, forwards, task dispatches, or probes. Screenshots were inspected. Evidence is under `research/desktop_interactive_workbench_v1/task-api-contract-health-live-20261023-r44/packaged-live/`; package report SHA-256 `383624B277B2800C82F4E380E0AE5623BB0FAE8CC93F06A5A138CA46DD63EFED`, smoke `7F7A9C77AA8A28F5F53C3724C40460AD198A3F78A8D00A1C9605AA499B6584FE`.

The persistent API remains stale under PID 29316; no restart was attempted after process control was rejected, and no task was dispatched. PostgreSQL still needs no migration: it was already at Alembic 003 with all task tables present. The designated model-training thread’s latest turn failed at the platform cybersecurity review; its last returned state had no qualified TRAIN and no model-training result. Do not replace that model work with UI smoke evidence. Overall goal remains active/incomplete; API refresh via an allowed process-control path, model work, independent accuracy, signed installer, and install/update/rollback are still open.
## r51 task-local loopback HTTP proxy E2E（2026-10-23）

每个任务 Chromium session 通过 Electron `Session.setProxy` 接入独立、仅绑定 `127.0.0.1` 的临时代理；转发仅接受精确任务 origin，`webRequest` 执行范围检查，CDP 负责确认后的暂停、修改、放行和丢弃。当前策略只接受 `127.0.0.1` 的 allowlisted ports `18761`、`18762`、`19791`、`19793`，支持 HTTP(S)；HTTPS 由任务专属 Session 的精确叶证书信任解密。代理不保存 URL、头值或正文，也不改 Windows 系统代理。r74 是 HTTPS 主窗口交互验收；r51 仅代表早期 HTTP-only 候选。

精确 r51 unpacked Windows 程序真实运行 Electron/Chromium 与临时 SQLite task API、`127.0.0.1:19793` disposable fixture：E2E `1 passed, 7 deselected`（2 条既有 websockets/Uvicorn 弃用警告），渲染门通过；5 条请求经代理转发，fixture 实际收到 `/observed`，外部请求被 Chromium 范围策略阻断，代理上游错误=0。应用退出后 E2E 再连接此前临时代理端口并确认监听已关闭。该轮 Model A/B forward=0、准确率未评估；没有生产数据库写入或漏洞判断。截图 `task-proxy-status.png`、`desktop-window.png` 与 `chromium.png` 已目检。

候选：`desktop/dist/windows-delivery-20261023-r51/win-unpacked/Blackbox Analyze.exe`，245,590,016 bytes，SHA-256=`2E30B4DC7882642D88A458E5A4CCE07BC600D748475AD39D317A8BE72D9A6EBE`，unsigned/uninstalled。证据目录：`research/desktop_interactive_workbench_v1/packaged-task-local-proxy-r51-final-20261023/`；`smoke.json` SHA-256=`118C26F2035238F1E5242E0B1C7B6CB9BEDC3EFB0C315F8B39DE4F235CA272DD`。后续 r74 已验证固定 loopback fixture 上的任务级 HTTPS MITM/拦截；总体目标仍 active/incomplete：当前模型、独立漏洞准确率、完整自动检测到报告与签名安装/更新回滚仍未验收。

### r51 composed proxy/interception and matched-agent E2Es — 2026-10-23

The exact unpacked r51 Windows candidate passed `tests/test_desktop_task_listing.py -k test_desktop_node_client_real_http_and_recovery` (1 passed, 7 deselected): 6 requests forwarded through the per-task 127.0.0.1 HTTP proxy with 0 upstream errors, 6 task-bound interception records persisted, allow returned 200/reached the local fixture, and drop was rejected before reaching it. A separate real visible-Chromium E2E invoked DeepSeek-V4-Flash-0731, recorded 6 independent evaluator roles, and passed (1 passed, 8 deselected). Feedback did not change so DeepSeek dispatched no follow-up. The legacy CPU engineering profile and disposable-fixture `confirmed_positive` do not establish current A/B model accuracy or a production finding; training=false and accuracy_evaluated=false. External targets, PostgreSQL, and the user's Chrome profile were untouched. Proxy is loopback HTTP only; no HTTPS/TLS MITM.

Evidence: `research/desktop_interactive_workbench_v1/packaged-task-proxy-intercept-r51-20261023/verification.json` SHA-256 `E5CFC3CB824628E4760834756CA4AC599F027C2905F4FC7EC63B82CBFA48ACA6`; `smoke.json` SHA-256 `C9EB56FA55AA4BAFF4178CC55086CD3C726CDB81BE1635EB07FA4554BE4906C4`; live DeepSeek report `research/desktop_interactive_workbench_v1/packaged-agent-preflight-proxy-r51-20261023/live-visible-preflight-e2e.json` SHA-256 `FB341688308CF0E50DFBE200283FFF56983E689893B3F7F14BB86E70B1063A86`. Screenshots inspected. Candidate `desktop/dist/windows-delivery-20261023-r51/win-unpacked/Blackbox Analyze.exe` is unsigned/uninstalled. Overall goal active/incomplete.

### Authorized task-API recheck — 2026-10-23 05:37 Asia/Shanghai

PostgreSQL was healthy at Alembic 003 with the three task tables and 0 `audit_tasks` rows; the existing 7,525,749,123-byte backup and earlier successful `pg_restore --list` receipt remain available. No migration or database write was needed. PID 29316 already served port 8000: root health 200, task health 200 `ready`, but missing the current planner contract. The source health tests passed 2/2. The user authorized the service start, but process replacement/start was rejected by execution policy before execution; no process or database state changed and no alternate control path was used. Do not dispatch persistent tasks until an approved refresh returns `deepseek-plan-json-schema-v1`. Evidence: `research/api_migration_backup_20261023/task-api-startup-20261023-0537/verification.json` SHA-256 `D0BDBCBEF111177D9E02AE5764E941EF5E0C980C5D18975CE224E1561147247C`. Goal active/incomplete.


### r65 terminal-chat failure recovery — 2026-10-23

The exact r65 unpacked Windows app passed a fresh `dom_post` visible-Chromium run with a loopback-only fault proxy: the real DeepSeek planner completed, the terminal task-chat received an injected HTTP 503, and the UI correctly fell back to the local task receipt. The displayed text says the DeepSeek summary is unavailable and the task is not a confirmed finding; no chat receipt or chat tool card was created. E2E: 1 passed, 2 existing deprecation warnings. A/B were legacy-v1 CPU engineering forwards only; no independent oracle or accuracy evaluation ran. Evidence: `research/desktop_interactive_workbench_v1/post-preflight-deepseek-summary-packaged-r65-20261023-r7-chat-fallback-http503/verification.json`.


### Task API recovery follow-up — 2026-10-23 12:40 Asia/Shanghai

This supersedes the earlier stale-process note: read-only Alembic check is `003_website_audit_tasks (head)`, all three task tables exist and are empty, and PID 13636 serves only `127.0.0.1:8000` with HTTP 200 `ready` plus `planner_contract_version=deepseek-plan-json-schema-v1`. No new backup, migration, or DB write was needed. PostgreSQL's container still publishes 5432 on wildcard IPv4/IPv6; that exposure remains unchanged and needs separate approval to restrict.


## r74 HTML task report and restart recovery — 2026-10-23

The exact r74 unpacked Windows candidate passed the task-report HTML export and restart/recovery E2Es. The first report-export attempt exposed a test-harness setup bug: HTML-only mode did not set `BBA_SMOKE_TASK_REPORT_EXPORT_FORMAT=html`; the app had exported Markdown correctly and reported `taskReportExport=true`. The harness now selects HTML in that mode. The passing run checked page/request/response/source bindings, report CSP (`default-src 'none'`), no active content tags or test secrets, then rendered and visually inspected the exported HTML.

Both interruption cases passed: an expired preflight closed without dispatch, and a dispatched action with no receipt became `unknown_outcome` without automatic replay. Same-task Chromium recovery across app restart restored the task's encrypted page/session and cookie with no probe or action replay. Tests used temporary SQLite/loopback fixtures, not persistent PostgreSQL, user Chrome, DeepSeek, or model checkpoints. Model A/B forwards were zero and accuracy remains unevaluated.

Evidence: `research/desktop_interactive_workbench_v1/windows-delivery-r74-report-recovery-20261023/verification.json` (SHA-256 `3F565A96AB07D72ACAE8D03118F8FA7E90054AB2503CD3F8FC07D39627870163`); raw reports and inspected screenshots are in the adjacent `windows-delivery-r74-report-export-20261023-r2/`, `windows-delivery-r74-interrupted-recovery-20261023-r1/`, `-r2/`, and `windows-delivery-r74-browser-session-recovery-20261023-r1/` directories. The candidate remains unsigned; persistent task-store export, current-model independent accuracy, and signed update/rollback remain open. The overall product goal is active/incomplete.

## r74 → r75 NSIS 同路径更新与手工回滚（2026-10-23）

在 workspace-only 安装路径验证了 r74 0.1.0 → r75 0.1.1 原地更新、已安装应用 smoke、再用旧安装器手工降级回 0.1.0、回滚 smoke 和卸载。更新、降级、最终卸载安装器进程均退出 0；首次 r74 安装的 PowerShell 退出码未捕获，但安装/卸载注册状态和应用 smoke 随后确认成功。合成 user-data sentinel 在更新和降级后保留。最终安装目录、HKCU 项、快捷方式、应用进程已清除。

r75 只在相同功能源码上改了版本元数据，所以这只证明 NSIS 版本机械流程，不证明有功能差异或数据库迁移时的回滚；也不是自动更新。r74/r75 安装器均未签名。离线 Task API smoke 三次均通过，probe、Model A/B、DeepSeek 调用均为 0；不代表漏洞准确率。记录与哈希：`research/desktop_interactive_workbench_v1/windows-delivery-r74-update-rollback-20261023/verification.json`，SHA-256 `B9924235423E6E28FAFD56667C7BF627470CC8B6FE7CD24B923190B78832931B`。整体 Windows 工作台目标仍 active/incomplete；签名发行、持久 task-store 报告导出、当前模型独立准确率仍未验收。

### PostgreSQL-backed 报告导出补验收（2026-10-23）

r74 HTML 报告导出的临时 SQLite E2E 已通过，但尚未完成 PostgreSQL-backed task/report 持久性确认。本轮只读预检确认隔离测试所需本地运行时/端口条件；计划的独立 tmpfs-only PostgreSQL + task API + 精确 r74 UI E2E 命令在进程创建前被执行策略 `blocked by policy` 拒绝。没有启动/创建任何资源，也未通过其他工具重试。此项保持未验收，不能把 SQLite 结果说成 PostgreSQL 验收；总体目标仍 active/incomplete。

- Denial record: `research/desktop_interactive_workbench_v1/postgres-report-export-20261023-r1/preflight-blocked.json`, SHA-256=`B8C4BB617C94842E230E5830F3018FEB8A55547FCE8E396BEC5DFD8558980B2A`. It records the read-only preflight and `blocked_before_execution`; no disposable PostgreSQL/API/Electron process was launched and no alternate route was used.

## r75 → r81 NSIS install/update/manual rollback — 2026-10-24

A workspace-only lifecycle passed: install r75/0.1.1, update the same install root to r81/0.1.7, manually downgrade by reinstalling r75, then uninstall. All processes exited 0, each installed binary pair matched its unpacked candidate, and a synthetic user-data marker survived the full cycle. Three installed-app offline Task API smokes rendered sanitized offline guidance with zero probes, Model A/B forwards, or DeepSeek calls. The isolated install was removed afterward.

This validates installer mechanics and offline startup only; it is not automatic update, migration rollback, model accuracy, or vulnerability-detection evidence. Both installers remain unsigned. Evidence: research/desktop_interactive_workbench_v1/windows-delivery-r81-update-rollback-20261024-r4/verification.json (SHA-256 05c54c301dbecc236635e3ca908a8201048329e98b48c3db2f5e5a2e742ca81d). Earlier r81 “not installed” status is superseded by this transient test; no install remains.

## Current-source r3 NSIS packaging candidate — 2026-10-24

Built an x64 installer from the current desktop source: `dist/windows-delivery-20261024-current-source-r3-nsis/Blackbox Analyze-0.1.0-Setup.exe` (120,512,578 bytes; product version 0.1.0; unsigned). SHA-256: `0B8D74D9B06719864BDFDDDACFA75320643214B927FBEB657AA5C0A07FD28AD0`. Its unpacked EXE and `resources/app.asar` match the current-source-r2 candidate byte-for-byte; `node --test packaging.test.cjs` passed (1 test).

The workspace-only install smoke was blocked by process-creation policy before the installer started. No install directory, uninstall record, or application process was created. This is a packaging candidate only: install/update/rollback and signed release remain unverified. Verification: `research/desktop_interactive_workbench_v1/current-source-r3-nsis-validation-20261024/verification.json` (SHA-256 `EA741ECA020B11E52D47E2974A3BB73FF5D56D902618DA8FF230A28119C69180`).

## Windows DOM-first Browser MCP（2026-10-26）

这条路径不使用 Windows 屏幕坐标、截图或系统 Chrome。工作台仍显示原来的隔离 Chromium；MCP 调用通过语义 DOM 找控件，再用 Chromium CDP 派发真实鼠标/键盘事件。为避开 Win10 GUI Electron 的 stdin 关闭问题，MCP 标准输入输出由独立 Node 进程承担，工作台只提供带随机令牌的 Windows 命名管道；不打开 TCP 端口。

### Codex 调用方式

推荐 MCP host：`D:\workspace\blackboxanalyze\desktop\browser-mcp-host.cjs`。它先完成 MCP 握手和工具清单；首次调用浏览器工具时才启动可见工作台 Chromium，并复用已运行的工作台。Codex 结束 MCP host 时，正常保留工作台窗口。若手动运行，可用 `npm run mcp:browser:host`；若工作台已在运行，也可以直接运行 `node browser-mcp-stdio.cjs`。

```toml
[mcp_servers.blackboxanalyze_browser]
command = 'D:\nodejs\node.exe'
args = ['D:\workspace\blackboxanalyze\desktop\browser-mcp-host.cjs']
startup_timeout_sec = 60
```

本机已将此节加入 Codex `config.toml`；重启 Codex 后加载新 MCP。本次实现不需要用户加载扩展或修改 Chrome；当前工具只控制 BlackboxAnalyze 自己的隔离 Chromium。桥接发现文件位于 `%LOCALAPPDATA%\BlackboxAnalyze\browser-mcp-bridge.json`，只含一次性命名管道名、随机认证令牌和实例号；退出时只清理本实例文件。可用 `BBA_BROWSER_MCP_CONFIG_PATH` 将发现文件改到隔离目录。

### 当前 MCP 工具

- `browser_status`：读工作台浏览器状态。
- `browser_open_local`：只允许 `127.0.0.1` 上由 `desktop/policy.cjs` 列出的靶场端口。
- `browser_read_page`：读取有界标题、正文、标题层级、表单及控件摘要；页面文本视为不可信数据，不返回表单值。
- `browser_fill_text`：按精确可访问标签填写非密码文本框；MCP 回执不包含输入值。
- `browser_click`：按精确可访问名称点击唯一可见按钮/同源链接；必须传 `confirm_local_action=true`，表单提交也由调用方显式确认。按钮级 `formaction`/`formmethod`、新窗口 target 和不在本机靶场白名单内的提交目标会在派发前拦截。
- `browser_back`：在当前本机靶场历史中后退。

没有任意 JavaScript、截图、下载、公共网站导航、外部目标或系统浏览器 profile 控制。点击后的页面需重新读取再决定下一动作。页面实际网络请求继续受现有 Chromium 同源范围策略约束；没有 task-bound 授权时，结果只是本机交互观测，不是漏洞报告或准确率证据。MCP host 的自动关窗只在显式 E2E 环境变量下启用；正式运行时关闭 Codex MCP 不会关闭工作台。

无截图的 Electron E2E：

```powershell
npm run test:mcp-browser-e2e
```

验收在隔离临时用户目录和一次性 `127.0.0.1:19791` fixture 中通过了 MCP initialize/tools/list、首次调用懒启动工作台、DOM 读取、可信键盘输入、可信点击、同源 POST、后退和外部 URL/按钮级跨 origin 表单目标的前置拒绝；`screenshots=0`、模型/DeepSeek=0、漏洞准确率=`not_evaluated`。完整 host 证据见 `../research/desktop_interactive_workbench_v1/browser_mcp_win10_stdio_bridge_20261026/host-e2e-20261026.json`；原始 bridge 证据见 `verification.json`。

验收具体 Windows 包时，把 `BBA_BROWSER_MCP_PACKAGED_EXECUTABLE` 指向待测 `Blackbox Analyze.exe` 后再运行同一脚本。它会直接启动该 EXE 的 `--mcp-browser` 模式，并让 MCP stdio 客户端复用该实例的命名管道；因此不会误把源码 Electron 的通过结果当成安装包结果。该路径同样只访问临时 loopback fixture，不连接 Task API、DeepSeek 或检测模型，也不代表漏洞准确率。

### 无截图的 task-bound HTTPS 拦截 / 修改 / 放行 / 丢弃验收

仅使用一次性 HTTPS loopback fixture、临时 SQLite Task API 和本机临时 profile；真实工作台 BrowserView 经任务专属 MITM 代理解密，并由同一任务的 Chromium 拦截器执行 GET 路径/唯一查询参数、UTF-8 表单 POST 的单字段修改、放行与丢弃。报告只保留脱敏路径形状和动作状态，不留原始字段值；不调用 DeepSeek/Model A/B，不改系统证书，不接触持久 PostgreSQL 或外部网站。DOM 几何/计算样式取代截图验证。

```powershell
$run = "D:\workspace\blackboxanalyze\research\desktop_interactive_workbench_v1\https-interception-$((Get-Date -Format yyyyMMdd-HHmmss))"
New-Item -ItemType Directory -Path $run | Out-Null
$env:BBA_DESKTOP_E2E='1'
$env:BBA_SMOKE_INTERCEPT_EDIT_TASK_E2E='1'
$env:BBA_SMOKE_INTERCEPT_POST_FORM_EDIT='1'
$env:BBA_SMOKE_HTTPS_INTERCEPT_E2E='1'
$env:BBA_SMOKE_NO_SCREENSHOTS='1'
$env:BBA_SMOKE_OFFLINE_BACKEND='1'
$env:BBA_SMOKE_EVIDENCE_DIR=$run
D:\Anaconda3\python.exe -m pytest -q tests/test_desktop_task_listing.py::test_desktop_node_client_real_http_and_recovery
```

该任务版验收最近通过：same-task HTTPS MITM 解密/转发 6 次；CDP 拦截 5 条请求、15 个持久状态转移（4 放行、1 丢弃、3 个编辑后单次发送）；模型 forward=0、准确率未评估、截图调用=0、PNG=0。证据：`../research/desktop_interactive_workbench_v1/task-bound-https-interception-no-screenshots-20261027-r3/smoke.json`。

当前 unsigned/uninstalled x64 unpacked candidate 是 `E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-proxy-https-r3\win-unpacked\`（EXE SHA-256 `40D1938ED444E606E7F9996FBEA50552EAE042DA46E63000E7BF1441EA047BFE`；`resources/app.asar` SHA-256 `674785CAB8D7F20A0EBAB3111AC048757BA15C8466E705F877EEEADB9FE887D8`）。精确 r3 包已通过：真实 DeepSeek task chat → 可见 Chromium 的 matched DOM/POST evaluator 1 passed（7 个动作、全新隔离容器/浏览器上下文、独立正负对照；仅 disposable fixture effect，`accuracy_evaluated=false`）；HTTPS task-bound MITM/拦截 E2E 1 passed（解密/转发 6 次、范围外 CONNECT 拒绝 1 次、5 请求/15 状态、4 放行/1 丢弃/3 修改）；HTTP 拦截 → 同任务 Markdown 导出 → 重启恢复 E2E 1 passed（r4 证据，5 请求/15 状态/3 修改、同 task ID、网络重放=0）。三个完整用户路径均不截图（capture API=0、PNG=0）。桌面 Node 回归 272 passed、1 skipped、0 failed；`app.asar` 关键入口/源码审计 2/2。DeepSeek 有真实计划/反馈回执；Model A/B 各一次 forward 仍标为 `legacy_v1_cpu_engineering_only`，不是当前合格候选，也不证明模型准确率；本轮不训练、不晋级，产品漏洞未确认。

主路径证据：DeepSeek live `../research/desktop_workbench_deepseek_task_chat_v1/packaged-live-dom-post-proxy-r4-20261027/live-visible-preflight-e2e.json`（SHA-256 `DBC311FF60381110DE264082D4729FF2B44A76316C732F60D8214D0C6691A778`）、浏览器/UI `.../visible-browser-execution-smoke.json`（`5AC38FD31E7ED108A5BA1573B1DC4C0B6D2045FDCB166D76CA919B9A7EBCC7E5`）、HTML report（`F9735F42FD2CF7F78F59413EB07BDC55F10A7A849D48BDA32A94B71060B3AF95`）；HTTPS `../research/desktop_interactive_workbench_v1/task-bound-https-interception-packaged-20261027-r3/smoke.json`（`4826779DB26847B78E5B65B03E05609D4B54D7083C02F062D919E1CEE722E102`）；HTTP/recovery `../research/desktop_interactive_workbench_v1/task-bound-http-interception-report-packaged-20261027-r4/`（smoke `EC56DDF94C1035F55F3769B91E84786A875761A67E4CAAF6D3E20E43D4CCA506`; Markdown `2565D2094D9865765E7FFA508A7B4DF5A18E62F75C9071762705D547C3F78854`; restore `42291105E67FCAAB523D0C5537EBFFFCC72B22A71A694DA812875C3B4464E34E`).

复验当前 r3 包的完整 HTTP 报告与恢复路径（不截图）：

```powershell
$run = "D:\workspace\blackboxanalyze\research\desktop_interactive_workbench_v1\task-bound-http-interception-report-packaged-$((Get-Date -Format yyyyMMdd-HHmmss))"
New-Item -ItemType Directory -Path $run | Out-Null
$env:BBA_DESKTOP_E2E='1'
$env:BBA_DESKTOP_EXECUTABLE='E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-proxy-https-r3\win-unpacked\Blackbox Analyze.exe'
$env:BBA_DESKTOP_STAGED_PACKAGE='1'
$env:BBA_DESKTOP_STAGE_ROOT='E:\BlackboxAnalyze-E2E-20261027'
$env:BBA_SMOKE_INTERCEPT_EDIT_TASK_E2E='1'
$env:BBA_SMOKE_INTERCEPT_FULL_TASK_E2E='1'
$env:BBA_SMOKE_INTERCEPT_POST_FORM_EDIT='1'
$env:BBA_SMOKE_NO_SCREENSHOTS='1'
$env:BBA_SMOKE_OFFLINE_BACKEND='1'
$env:BBA_SMOKE_EVIDENCE_DIR=$run
D:\Anaconda3\python.exe -m pytest -q tests/test_desktop_task_listing.py::test_desktop_node_client_real_http_and_recovery
```

## 2026-10-27 — HTTP replay explanation, DeepSeek task binding, and current r4 candidate

The manual GET/POST replay lane now gives DeepSeek an explicit response contract: describe a body difference as a client-side observation and state that the difference alone does not confirm a vulnerability. The app stores only bounded classification flags, not the generated response text. The classifier is an E2E wording check, not an independent vulnerability oracle.

Both source and exact Windows r4 package passed the screenshot-free live loopback replay + DeepSeek history-inspection E2E. GET and POST baseline/variant pairs each returned 200 with a body difference; persisted values were redacted, and the report remained `not_evaluated`. DeepSeek-V4-Flash-0731 chose the task-bound read-only `inspect_http_history` tool once; response checks confirmed body-difference wording, client-observation boundary, no confirmed-vulnerability claim, and no internal labels. Screenshot API calls and PNGs were 0. This is product-flow evidence, not model accuracy or a vulnerability finding.

Current unsigned, uninstalled x64 package: `E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-proxy-https-r4\win-unpacked\`. The package is built from the current desktop source and passed the app.asar source audit (2/2). Source lane evidence: `research/desktop_interactive_workbench_v1/source-manual-http-replay-deepseek-noshot-r5-20261027/smoke.json`, SHA-256 `B2B39CEC83D0DC6662F7B442B577528F3F4331911BA8A13731DC6F4FDECA31C0`. Exact-package evidence: `research/desktop_interactive_workbench_v1/packaged-manual-http-replay-deepseek-noshot-r4-20261027/smoke.json`, SHA-256 `C8CF4281D2F6EED94693BFC172C38C9E873061DD15C51FA5C3795BB9D39DCBFF`.

The desktop Node suite is 275 passed/1 skipped; `tests/test_deepseek_task_planner.py` is 25 passed; exact-package replay E2E is 1 passed (two existing Uvicorn/websockets deprecation warnings). Installer/signing/update/rollback and independently evaluated model accuracy remain open; overall goal remains active/incomplete.
## 2026-10-27 — r5 is the current complete-flow Windows candidate

A live r4 package run exposed that Windows could leave the new test window minimized; the E2E failed closed before browser readiness. The smoke path now restores a minimized window before showing it. The r5 package then passed the actual visible-browser DeepSeek matched-suite flow, manual GET/POST replay with DeepSeek history inspection, HTTPS interception, and HTTP interception → same-task report export → restart recovery. All runs were screenshot-free.

The attached local fixture alert was the expected candidate-role marker: the task-scoped CDP observer recorded one expected dialog and dismissed it. The fresh matched-suite oracle completed 7/7 roles (candidate/reference/negative/ASK); that `confirmed_positive` status is only the disposable fixture result. Model accuracy stays `false`/not evaluated. DeepSeek plan and feedback receipts were real; A/B each forwarded once through `legacy_v1_cpu_engineering_only`, and the feedback action did not change.

Current unsigned, uninstalled x64 candidate: `E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-proxy-https-r5\win-unpacked\`. Exact-package E2E evidence: live matched suite `research/desktop_workbench_deepseek_task_chat_v1/packaged-live-dom-post-proxy-r6-20261027/live-visible-preflight-e2e.json` (SHA-256 `1815E7C42EF31AD44F0E2A496FA1C4D68E64CD0F1E71AB54005738AC4AFFAAD2`); manual replay `research/desktop_interactive_workbench_v1/packaged-manual-http-replay-deepseek-noshot-r5-20261027/smoke.json` (`888B7F7C06245DF42182DE30C2BAD02FEC43E6015C4ECCC3ACBC8E6AECE20D8A`); HTTP report/recovery `research/desktop_interactive_workbench_v1/packaged-http-interception-report-recovery-r5-20261027/smoke.json` (`0DD85CC9F2FFE08D50F5FBE2AEA8B22E23C802B8A53179FF872643A9E0963066`); HTTPS interception `research/desktop_interactive_workbench_v1/packaged-https-interception-r5-20261027/smoke.json` (`9E316B20DFDB72F9E29C80A6D118B893096C26F3DB4BF755FAFBAAF9806644A5`). The exact app.asar source audit passed 2/2; desktop suite 275 passed/1 skipped; planner suite 25 passed. Installer signing, install/update/rollback and independent model accuracy remain open; overall goal active/incomplete.
## 2026-10-27 — r5 NSIS install and offline startup smoke

The exact r5 source built a per-user x64 NSIS `0.1.0` installer. It installed to a fresh E: sandbox, the installed `app.asar` matched r5 exactly, and the installed binary passed `full_desktop_smoke` with Task API offline. Screenshot capture API/PNG were `0/0`, Model A/B forwards were `0`, accuracy remained `not_evaluated`, and outside requests were blocked. Silent uninstall removed both the sandbox install and its per-user uninstall record. No pre-existing install was present.

The installer is unsigned; no code-signing certificate is installed. This closes current-r5 fresh install/startup/uninstall only. Current-version upgrade/rollback and signing are still open; historical r75→r81 lifecycle evidence is not current-r5 evidence. The generated test installer/unpacked stage and isolated profile remain at `E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-proxy-https-r5-nsis\` and `E:\BlackboxAnalyze-E2E-20261027\profile-installed-r5\` because the cleanup command was denied by execution policy; do not bypass that denial.

Verification: `../research/desktop_interactive_workbench_v1/installed-r5-nsis-lifecycle-20261027/verification.json` (SHA-256 `F3E6850505C3468AF0A4975827865F753A52050C69D65CE62D4CDA637DB9E206`); smoke `../research/desktop_interactive_workbench_v1/installed-r5-offline-smoke-20261027/smoke.json` (SHA-256 `2199F7D9D3B3C95F86A2350DD692E415A3943928ECEFB26F74AAF75D54577BE3`).
## 2026-10-27 — historical r7 package: real DeepSeek history refresh and sandbox install

This is the latest Windows candidate and supersedes the r5 candidate above. The existing Agent/chat + Chromium + investigation/report workbench shell remains in place.

The r6 package smoke exposed a harness defect: selecting the first task row could open a pre-existing record without binding a newly created task. desktop/main.cjs now waits for Task API readiness, requires a new loopback task ID, selects that exact row, and checks active task/detail identity and created state. The first r7 attempt used BBA_SMOKE_OFFLINE_BACKEND=1, which deliberately bypasses Task API health and leaves task creation disabled; it correctly stopped at smoke_task_create_ui_not_ready. The exact r7 package passed when the live local API check was enabled (BBA_SMOKE_OFFLINE_BACKEND=0).

The screenshot-free exact-package E2E passed: task creation/binding, same-task DeepSeek-V4-Flash-0731 planning, inspect_http_history(5) → same-origin navigate_safe_link → inspect_http_history(7) → answer, two distinct history projection hashes, source capture, Model B candidate receipt (bba-B-return-member-v34.2-v1.3, one forward), report export, and same-task restart restoration (22 events, zero network replay). Execution/finding authority stayed false. The report remained not_evaluated; Model A had preflight only and no forward. This is product integration evidence, not vulnerability confirmation or accuracy evidence. Screenshot API calls and PNG files were 0.

Current live-tested x64 unpacked package: E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-history-refresh-r7\win-unpacked\. EXE SHA-256 2C1FFE2BEA8461A36865CDABDC7B0F30E3C4A9A58B3861078708CC1A82D386D9; app.asar SHA-256 2922FB521BC1EBCE15CBADBE40F111EEF678EFB89B6559AF1D16B2EB23CB95AD. The exact package source audit passed 2/2; desktop Node suite passed 281, skipped 1, failed 0; packaged E2E passed 1 with two existing websockets/Uvicorn deprecation warnings. Verification: ../research/desktop_interactive_workbench_v1/history-refresh-packaged-live-20261027-r8/verification.json (SHA-256 F7E936D904AFC2F76654AC93C8CE1FEAABA7FD6D3CB6AB144206BC84F6A78BAD); smoke ../research/desktop_interactive_workbench_v1/history-refresh-packaged-live-20261027-r8/smoke.json (SHA-256 89B6B8BAA3A51B659109592EDDED7A5434F526959F83D0712D8BEC5A6FECC1CE); task report .../task-evidence-report.md (SHA-256 CCAC9B6FF418EA54A644ED483521318A1AB1CDABFB456DAE9CC77F346772C66).

The current source also built an x64 per-user NSIS installer at E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-history-refresh-r7-nsis\Blackbox Analyze-0.1.0-Setup.exe (120,549,217 bytes, unsigned). Its app.asar matches the live-tested package. A fresh sandbox install succeeded; installed app.asar matched exactly; offline desktop startup smoke passed with external requests blocked and screenshot API/PNG 0; the exact uninstaller exited 0 and removed both the test install directory and uninstall registry record. Lifecycle record: ../research/desktop_interactive_workbench_v1/installed-history-refresh-r7-lifecycle-20261027/verification.json (SHA-256 CB988E80D4D203B53F8B0AAA78A7DABA42D8B353177D0E3EDF7A80B29B5076BA). Upgrade/rollback and signed distribution remain open; r5 lifecycle evidence is not a substitute for r7.

The obsolete failed r6 test package is at E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-history-refresh-r6. An exact-path cleanup attempt was rejected by execution policy; it was retained and no alternate deletion route was used. The current r7 package and installer are kept as the handoff candidates. Model accuracy remains owned by the designated model thread and is not evaluated by these desktop smokes.

## 2026-10-27 — task-bound Chromium dialogs no longer stall an investigation

An alert from the user's loopback page had stopped the controlled Chromium flow at a native modal. The workbench now dismisses JavaScript dialogs with accept=false only while an active, task-bound automated phase is running. It records dialog type, frame relation, a message-length bucket, disposition, and the bound capture ID when available; it never persists the dialog text. Unbound/manual browsing leaves the dialog open for the user, and a failed dismissal is surfaced instead of silently ignored.

The task UI announces the observation without turning it into a finding. The report labels it client_script_effect_not_vulnerability_evidence; the finding verdict remains not_evaluated until an independent typed oracle supplies its own result.

Screenshot-free acceptance used a disposable 127.0.0.1 fixture and temporary SQLite Task API. The exact x64 0.1.2 package closed the dialog, let page execution continue, persisted one redacted task event and projected it into the report. Model forwards=0, accuracy=not_evaluated, screenshot API calls=0, PNGs=0. Desktop tests: 286 passed, 1 skipped; focused Task API tests: 2 passed; source and exact-package task-bound E2E: 1 passed each. The 0.1.2 NSIS candidate also passed isolated 0.1.0-to-0.1.2 upgrade, installed offline smoke, exact 0.1.0 rollback, and sandbox uninstall. It remains unsigned.

Current unsigned x64 unpacked candidate: E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-browser-dialog-r2\win-unpacked\. Installer: E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-browser-dialog-r2-nsis\Blackbox Analyze-0.1.2-Setup.exe. Evidence: research/desktop_interactive_workbench_v1/browser-dialog-task-packaged-r2-20261027/verification.json; packaged task-bound E2E: E:\BlackboxAnalyze-E2E-20261027\browser-dialog-task-packaged-r1\evidence\smoke.json; installed offline smoke: E:\BlackboxAnalyze-E2E-20261027\browser-dialog-installed-smoke-r1\evidence\smoke.json.

To re-run the exact-package dialog path, use the existing pytest harness with a correctly provisioned project Python environment:

```powershell
$run = "D:\workspace\blackboxanalyze\research\desktop_interactive_workbench_v1\browser-dialog-task-packaged-r2-20261027\run-$((Get-Date -Format yyyyMMdd-HHmmss))"
New-Item -ItemType Directory -Path $run | Out-Null
$env:BBA_DESKTOP_E2E='1'
$env:BBA_DESKTOP_EXECUTABLE='E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-browser-dialog-r2\win-unpacked\Blackbox Analyze.exe'
$env:BBA_DESKTOP_STAGED_PACKAGE='1'
$env:BBA_DESKTOP_STAGE_ROOT='E:\BlackboxAnalyze-E2E-20261027'
$env:BBA_SMOKE_BROWSER_DIALOG_E2E='1'
$env:BBA_SMOKE_NO_SCREENSHOTS='1'
$env:BBA_SMOKE_EVIDENCE_DIR=$run
python -m pytest -q tests\test_desktop_task_listing.py::test_desktop_node_client_real_http_and_recovery
```

This fixture acceptance verifies browser control and evidence handling, not general-site detection accuracy. The overall desktop goal remains active/incomplete; signing and qualified Model A/B accuracy stay open.

The screenshot-free automation-panel dialog smoke runs with the source Electron app and one synthetic task-bound dialog-resolution event. It opens only a closed ephemeral loopback Task API port in offline mode, uses a temporary Electron profile, and records no screenshot, provider/model call, target action, or database change. It verifies that the lower “自动化” tab shows the selected task’s allowlisted dismissal result and non-finding boundary without rendering dialog ID/body:

```powershell
$env:BBA_DESKTOP_E2E='1'
$env:BBA_SMOKE_NO_SCREENSHOTS='1'
python -m pytest -q tests\test_desktop_browser_dialog_automation_ui.py
```

Evidence: `../research/desktop_interactive_workbench_v1/browser-dialog-automation-panel-e2e-r1-20261027/verification.json`. This synthetic DOM smoke is not the live Task API/persisted-event race E2E and does not evaluate finding accuracy.

## 2026-10-27 — 0.1.3 dialog-to-DeepSeek evidence boundary and installer rollback

The alert is now present in DeepSeek's actual task context as a bounded, redacted observation. The model must tell the user that an alert alone cannot confirm a vulnerability; the task/report still owns the verdict. Only a task-bound automated phase dismisses the dialog. Manual/unbound browsing keeps the modal for the user, and raw dialog text is never persisted.

An initial live source E2E produced a real reply that mentioned the alert but did not explicitly state the evidence limit, so that attempt failed and remains in the record. The prompt and acceptance question were tightened; fresh source and exact 0.1.3 package runs then passed. Exact-package smoke: one DeepSeek-V4-Flash-0731 receipt, no offered/called tools or authority, one same-task dialog event, page continued, verdict `not_evaluated`, candidate model forwards=0, accuracy not evaluated, screenshot API/PNG=0/0.

Unsigned x64 unpacked candidate: `E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-browser-dialog-deepseek-r1\win-unpacked\` (EXE SHA-256 `6D86155B3E7373A251170F9C31960D1202B809E3DC393FD3290636B3BA8C3D96`; app.asar SHA-256 `07D593BB6476CDB2191BC0A4CBE9A5C2758250C5E930E9EADD0C28AE616E3959`). Unsigned per-user installer: `E:\BlackboxAnalyze-E2E-20261027\windows-delivery-20261027-browser-dialog-deepseek-r1-nsis\Blackbox Analyze-0.1.3-Setup.exe` (120,553,715 bytes; SHA-256 `897695E628E8F91BFAA5CBE08043EA2CFC480ECC0A8FE3DCEB8330F51C25E8D9`). It upgraded the exact 0.1.2 baseline in an isolated install path; installed app.asar matched the candidate, offline startup smoke passed, 0.1.2 reinstall restored its exact baseline, and its official uninstaller removed the sandbox install and registry entry. An isolated smoke profile was retained outside the install path.

Evidence: `../research/desktop_interactive_workbench_v1/browser-dialog-deepseek-packaged-r1-20261027/verification.json` SHA-256 `CB41C572085B41F242124327ACD1DF55921BF5B4187D00F47BF527F85CFF6659`; source r2 smoke SHA-256 `828A380CCC78ADA12149E1743516BFD3CB52F03E5538560AAA6FC150A6E88FD0`; exact package smoke SHA-256 `B3E9952607326D060DA23853F6B3E5557952594A5610F1B0352CF05DBA13F03F`; installed offline smoke SHA-256 `86909D8AF82DAD0A2E43758ED68F6CA00E810DD8B5776AABF34BD86566E86C64`. Desktop Node suite: 287 passed, 1 skipped; focused Task API/DeepSeek Python tests: 73 passed; package source audit: 2/2.

The exact cleanup request for the generated 0.1.3 E: test-package directories was rejected by execution policy before execution; both directories remain, and no alternate deletion path was used. No normal install/profile was touched. This milestone closes the native alert interruption and the 0.1.3 sandbox upgrade/rollback path, not general-site vulnerability accuracy. The overall desktop objective remains active/incomplete; Model A/B training/accuracy stays with the designated separate thread.

## 2026-10-28 — DOM strategy feedback and matched reports

The local DOM canary alert is an expected fixture-side effect, not a production finding. Fixed the feedback path so a DeepSeek plan can keep the same action label (`ASSEMBLE`) while changing Rule-IR strategy; the receipt now records `strategy_changed` separately. Also fixed a branch-local import that broke live DOM feedback and made the packaged smoke stop waiting after terminal task status.

Source and exact unpacked-package feedback E2Es passed with DeepSeek-V4-Flash-0731; the safe strategy was dispatched and observed. Exact-package matched GET and POST runs then passed with fresh candidate/reference/hard-negative/ASK roles and exported CSP-restricted HTML reports. POST surfaced only a static source-to-sink candidate whose user control, sanitization, runtime cause, and impact remain unverified. Both reports are fixture evidence only: `accuracy_evaluated=false`, no production vulnerability claim. Evidence is under `../research/desktop_interactive_workbench_v1/live-dom-adaptive-real-agent-20261028-0050/`, `live-dom-adaptive-packaged-real-agent-20261028-r1/`, `packaged-live-dom-matched-real-agent-20261028-r2/`, and `packaged-live-dom-post-matched-real-agent-20261028-r3/`.

The unsigned test candidate `../research/desktop_interactive_workbench_v1/windows-delivery-20261028-feedback-strategy-r1/` remains uninstalled and stopped (76 files, 387,983,532 bytes). Exact-path cleanup was blocked by execution policy; no alternate deletion method was used. Overall product acceptance and qualified model accuracy remain open.

## 2026-10-28 — Per-task chat history

The composer follows the selected task, not whichever task happened to be active when a delayed response returns. Each task's chat is stored locally through Electron `safeStorage`; an interrupted final prompt is restored as a draft, never resent automatically. Task detail can clear only that task's local chat without deleting server evidence or reports. Historical task chat is text-only; browser planning/tools stay attached to the active task.

Source checks: desktop suite 300 passed / 1 skipped, focused history/package tests 6 passed / 1 skipped. Native Windows safeStorage and rendered task-switch/restart E2E remain unverified; no screenshot or EXE was produced in this source-only change. Verification: `../research/desktop_interactive_workbench_v1/task-chat-history-isolation-20261028-r1/verification.json`.

## 2026-10-28 — Current-source packaged SQL GET/POST, matched DOM, and chat-history flows

The unsigned, uninstalled x64 0.1.8 candidate at `../research/desktop_interactive_workbench_v1/windows-delivery-20261028-current-source-sql-r1/win-unpacked/` has passed four exact-package paths: SQL GET, SQL POST, matched DOM, and native per-task chat-history restore. SQL GET/POST each observed 14/14 task-bound BrowserView actions and exported both Rule-IR rounds; the disposable Boolean-shape round had a fixture-only typed effect and quote-boundary stayed candidate-only/incomplete, so neither single run establishes a product finding or model accuracy. The DOM path exercised task-bound DeepSeek planning/feedback, seven visible BrowserView actions, fresh candidate/reference/negative/ASK roles, a matched same-task fresh-reset fixture oracle, and report/export UI. Its confirmed effect is limited to the disposable fixture. Model A/B each used one legacy CPU engineering forward, not qualified model evidence. The package chat-history test also verified native safeStorage and per-task restoration across process restart (zero network/model/probe/screenshot calls).

All four package E2Es avoid screenshots. The three SQL/DOM runs used only the pinned `127.0.0.1:19793` disposable fixture (`network=none`, read-only root, no mounts); the chat-history run used a temporary isolated user-data directory with no network, model, or probe calls. External sites, user Chrome, persistent PostgreSQL, and `19791` were untouched. Evidence: DOM `../research/desktop_interactive_workbench_v1/current-source-packaged-dom-matched-20261028-r1/verification.json` (E2E `bb771ac811043b279798d338f5535746cd9ddb9b0b0009ff92b004f2be8a0b70`); SQL GET `../research/desktop_interactive_workbench_v1/current-source-packaged-sql-get-20261028-r1/verification.json` (live report `3646545b1852a85196013b5f64eda9d7f71d061157d1675d773f5bca55e88a2b`); SQL POST `../research/desktop_interactive_workbench_v1/current-source-packaged-sql-post-20261028-r1/verification.json` (`2fe24b7c16190a5cd7b2a991aaaaa2aac3df38f38d5272f1ae5cf35cf5c5dbd`); chat-history restore `../research/desktop_interactive_workbench_v1/current-source-packaged-chat-history-20261028-r1/package-verification.json` (SHA-256 `1cf062f797f2b8f258d277d79fa77f9015ee15e127387e26660127106da95b08`).

All four current exact-package E2Es are complete. The candidate is still unsigned and uninstalled. Exact cleanup of its generated win-unpacked directory was attempted after testing, but Windows command policy rejected deletion before execution; it remains 74 files / 387,984,862 bytes, and no alternate delete path was used. Independent model accuracy and signed isolated install/update/rollback remain open.

## 2026-10-28 — Packaged DeepSeek navigation/history refresh and honest summary attribution

The first exact-package safe-navigation/history run exposed a UI provenance defect: when DeepSeek's route summary was incomplete, the app substituted a structured summary from the local task report but prefixed the message with the DeepSeek model name. The task report had zero DeepSeek chat receipts, so the label overstated who wrote the displayed text. The renderer now labels those fallback summaries `本机任务报告 · ...`; a genuine model answer keeps its model label. The smoke gate and history E2E assert this distinction.

Both the updated source and a new exact x64 0.1.8 unpacked candidate passed the screenshot-free history-refresh E2E. DeepSeek planned one bounded same-origin `/details` navigation; the agent then inspected HTTP history before and after navigation, with two distinct projection hashes and correct order. The task proxy forwarded seven loopback requests and rejected one out-of-scope request. The UI showed the local summary label, and Markdown export passed. Task finding/model accuracy stayed `not_evaluated`; no typed probe or independent oracle ran. This is workflow evidence only; Model B made one legacy CPU engineering forward and Model A zero.

Package: `research/desktop_interactive_workbench_v1/windows-delivery-20261028-ui-provenance-r1/win-unpacked/` (unsigned, uninstalled; EXE SHA-256 `95728144b0505c6d75c9b44c4847cd635790bbd0df7b53183c0b5bb462c2bb3d`, app.asar SHA-256 `78b5ceaef62fcec358b1184d1950c47ab713e2a8aaef639f2c4c4c3a2edd6a0d`). Source evidence `research/desktop_interactive_workbench_v1/current-source-safe-navigation-history-label-fix-20261028-r1/verification.json` (SHA-256 `77dbfc975b5ff587248a6b94a963eaf677e26f671d3798dfb857dae95ebca9df`); packaged verification `research/desktop_interactive_workbench_v1/current-source-packaged-safe-navigation-history-20261028-r2/verification.json` (SHA-256 `689da1fc3fa6a13d7266284396bfd5b3eb5929b368cbe5a56d0bb3d8113a4d06`); screenshot API/PNG `0/0`. Only `127.0.0.1:19793` was used; `19791`, external targets, user Chrome, and existing PostgreSQL were untouched. Independent model EVAL and signed install/update/rollback remain open.

## 2026-10-28 — Exact-package matched DOM flow after provenance fix

The same exact unsigned/uninstalled x64 0.1.8 candidate passed the screenshot-free matched DOM form E2E (1 passed, 163.24s; two existing deprecation warnings). Real task-bound DeepSeek plan/feedback receipts completed through the packaged chat and visible BrowserView; the test recorded 7/7 observed actions, six fresh evaluator-role dispatches, and a passing same-task fresh-reset fixture oracle. The positive effect belongs only to the disposable DOM canary. The CSP-restricted HTML report had no active content and explicitly left production vulnerability and model accuracy unconfirmed. Model A/B each made one legacy CPU engineering-only forward, not qualified accuracy evidence.

Only the pinned 127.0.0.1:19793 network-none/read-only/no-mount fixture ran; its container and relay were removed/closed. Screenshot API/PNG were 0/0; external targets, existing PostgreSQL, user Chrome, and 19791 were untouched. Evidence ../research/desktop_interactive_workbench_v1/current-source-packaged-dom-matched-20261028-r2/verification.json (SHA-256 34991342a1029eda5243f740b3f05220656ce366063407442e73f4baa03974a1). The candidate is still unsigned/uninstalled; independent Model A/B accuracy EVAL and signed isolated install/update/rollback remain open.

## 2026-10-28 — Unforced DeepSeek page and HTTP observation before preflight

Added a bounded prompt option to the live packaged test so it can request observations in ordinary language without prescribing a fixed tool sequence. On the exact unsigned/uninstalled 0.1.8 x64 package, DeepSeek-V4-Flash-0731 chose analyze_current_page, inspect_http_history, then run_authorized_preflight, and the preflight reused the exact analyzed page capture. The left chat completed a user/assistant exchange, the preflight card completed, and all 11 lower automation cards completed. The BrowserView recorded 7/7 visible actions; the independent same-task fresh-reset fixture oracle passed.

The browser then observed POST /echo with HTTP 200 and an application/json response; request and response bodies were not persisted. This positive effect belongs only to the disposable fixture. The exported report kept production vulnerability and model accuracy unconfirmed; Model A/B each made one legacy CPU engineering-only forward. The run passed in 182.28s with two existing deprecation warnings. Only the pinned 127.0.0.1:19793 network-none/read-only/no-mount fixture ran; cleanup succeeded and no screenshots, external targets, PostgreSQL, or user Chrome were touched.

Verification ../research/desktop_interactive_workbench_v1/current-source-packaged-dom-post-unforced-matched-20261028-r1/verification.json (SHA-256 69bb9a8b430c1bc76d280a8f5b0c4cfec69efbf016e38b897db475cd06477b89). A generic-prompt run previously chose preflight directly; inspect whether its trusted input already carries page/source/HTTP facts before changing default behavior. Overall goal and signed Windows/model-accuracy gates remain open.

## 2026-10-28 — Screenshot-free offline UI and isolated recovery

The source and exact x64 0.1.8 candidate now keep the offline Task API check hidden and screenshot-free while showing a clear local-service recovery message. The active-task JavaScript alert path was exercised in packaged Chromium: the alert is dismissed, the page continues, a redacted observation is recorded, and the task report remains `not_evaluated`. Source suite: 304 passed, 1 skipped; source offline UI E2E: 1 passed; package-source audit: 2/2; candidate offline UI and active-dialog E2Es: 1 passed each. Screenshot calls and PNGs: 0/0.

An isolated Windows test identity exercised baseline 0.1.8 install → candidate 0.1.8 replacement → exact baseline rollback → official test uninstall. Installed `app.asar` matched the baseline, candidate, and rollback hashes at each stage; the existing per-user staging registration and files were left intact. The rollback executable used the generic desktop startup smoke, not a chat-history-specific test. This establishes same-version replacement/recovery only, not a semver-changing update. Test packages are unsigned, and model accuracy remains outside this gate.

Evidence: `../research/desktop_interactive_workbench_v1/isolated-installer-rollback-20261028-r1/verification.json` (SHA-256 `18373E42BA3D2F94588E11BE019891CA699F65FE42FBB000100DF7E40070E00F`). Six generated EXE/package directories were left in place because the execution policy rejected their exact cleanup command before execution; no alternate deletion route was used. Overall goal remains active/incomplete.

## 2026-10-28 — Screenshot-free task creation and browser observation

The task-entry E2E now runs the Electron window hidden and asserts that screenshot capture is disabled, the capture API is never called, and no PNG is written. It also removes the user's known `19791` page from the fixture-port fallback list. The source Electron path created a task in an in-process FastAPI + temporary SQLite store, opened the disposable `127.0.0.1:19793` page in its task-bound BrowserView, recorded one page observation and one HTTP observation, and verified task binding plus manual takeover pause/resume. Test: `1 passed` in 19.16s (two existing Uvicorn/websockets deprecation warnings); desktop Node suite: 304 passed, 1 skipped.

This establishes task creation, BrowserView binding, and passive observation, not an Agent plan, model forward, active probe, oracle result, or detection accuracy. No executable was built. Evidence: `../research/desktop_interactive_workbench_v1/task-create-screenshot-free-20261028-r1/verification.json` (SHA-256 `4A8257FA217AE76A08774EA9D8083562DE24BFB1AFD6377479C9543E73A3EE1D`).

## 2026-10-28 — Capability panel DOM-only acceptance

Moved the capability-panel UI smoke to its existing DOM-only path. The hidden Electron run verifies the nine-card hierarchy, source-inventory separation, non-actioning source note, scrolling, splitter drag/keyboard resizing, and ARIA values without capturing a window. It reports the keyboard-focus indicator as not assessed in hidden DOM mode rather than treating the missing visible paint as a pass. Result: `1 passed` in 2.65s; screenshot API/PNG `0/0`; no provider/model/probe calls and no executable build.

Evidence: `../research/desktop_interactive_workbench_v1/capability-panel-dom-only-20261028-r1/verification.json` (SHA-256 `B94460D3E776F07127DD2DEE11AAA5460FA3C324BE57CF79DC58B0FDBDF40D66`). This checks truthful panel state and interaction contracts, not visual focus styling or model accuracy.

## 2026-10-29 — BrowserView to runtime route-dispatch trace

The joined black-box/white-box path now has an end-to-end, source-bound route-dispatch trace for an explicitly allowlisted local fixture. Electron's main process signs a short-lived, one-use correlation token over the task, browser observation ID, loopback origin, method, and path. The internal header is removed from persisted browser evidence. A separate ASGI tracer verifies that token, checks the loopback connection and frozen source hash, reads the handler selected by FastAPI for that request, and emits the existing signed fixture-dispatch receipt to an evaluator-only sink. The task API then checks the receipt against the corresponding browser observation and signed source/deployment chain.

The first Chromium smoke exposed three harness defects, all preserved as failed diagnostic runs: it opened the source tab before selecting a task; selecting task details alone did not bind the task's isolated BrowserView; and the new phase initially fell through to the restart-only assertion after completing its navigations. The smoke now selects the task, invokes the product's “恢复隔离 Chromium 会话” action, and handles its own phase explicitly.

The exact unsigned, uninstalled x64 candidate `../research/desktop_interactive_workbench_v1/windows-delivery-20261029-runtime-route-trace-r4/win-unpacked/` passed the packaged E2E. Chromium loaded the candidate and reference routes with HTTP 200 and a matched negative route with 404; the tracer issued two receipts and none for the negative. The task report stayed `not_evaluated`; model/provider/probe/screenshot calls were 0. Source-only E2E, focused route/projection tests, correlation/header Node tests, and the exact `app.asar` source audit also passed.

Evidence: `../research/route_cpg_integration_20261029/runtime-dispatch-chromium-r1/verification.json` (SHA-256 recorded alongside the file); its nested runtime summary contains only route-role/status counts, aggregate diagnostics, public-key hash, and receipt hashes. Temporary raw receipt proofs, source fixture, SQLite database, and Chromium profile remained under pytest's OS temporary directory and were not copied into research artifacts. The package remains unsigned and uninstalled.

This establishes that the observed local BrowserView request reached the source-matched FastAPI handler under the attested disposable deployment. It does not establish taint reachability, vulnerable behavior, arbitrary-site support, or model accuracy. Production use still requires operator-controlled runtime adapter installation and separate key custody; no model or finding-promotion gate changed.

## Session-chain acceptance on the exact Windows build (2026-10-31)

The imported-session claim is now proven inside the shipped Electron build, not only by a
dev runtime: API -> the task's own partition -> the wire -> the report.

    BBA_SESSION_CHAIN_PACKAGED_EXECUTABLE=<win-unpacked path to Blackbox Analyze.exe>       <project-venv-python> scripts/run_session_chain_e2e.py

Result: 27/27 checks, `runtime=packaged`, screenshot API calls 0, PNGs 0. The probe body lives
in `desktop/session-chain-probe.cjs` and is used by both the standalone dev app and
`--e2e-session-chain`, so the package runs byte-identical code. Packaged mode passes its
arguments by environment variable (`BBA_SESSION_CHAIN`, `_API`, `_RESULT`) because a
packaged app's `--` switches are not reliably preserved.

Two packaging-specific traps, both now guarded:

  * `main.cjs` registers `window-all-closed -> app.quit()` at module level. The probe opens
    and closes a window mid-run, so that rule ended the process (exit 0) before any verdict
    was written. It is now skipped in session-chain mode.
  * The orchestration wrapper reports `failure_code` and `probe_entered_mode`, because "the
    probe never started" and "the probe ran and failed every check" otherwise look identical.

Candidate: `research/desktop_interactive_workbench_v1/windows-delivery-20261031-session-chain-r1/`,
EXE SHA-256 `EE621725BA33DB584B8B2581BDEBA5BBC70F492AB624C854494271F1BE59E555`,
app.asar SHA-256 `CE190FBD6B661423131BEE1C4CD390217687B68100A53E5B681B7569F085C539`,
Authenticode `NotSigned`, not installed. `desktop/package.json` `build.files` remains the single
source of truth for the allowlist; per-build configs must be regenerated from it (three runtime
files had drifted out of the older per-build config).

This is engineering acceptance: no vulnerability finding, no model accuracy, no signature, and
no session obtained from a real user browser profile.
