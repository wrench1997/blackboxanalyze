# 浏览器进程级隔离（容器 PoC）

这是 P0-a（HTTP/WS 已阻断、UDP 未隔离）之后的隔离验证。它**不是**把 Electron BrowserView 直接搬进容器，而是一个独立的、可证明出口边界的 Chromium 宿主，用于外部授权站点的观察/自动化。

## 拓扑

```
host
 ├─ sink（普通 bridge 网络，发布 UDP/HTTP）
 └─ internal Docker network（无默认路由）
      ├─ browser（Chromium，只有 internal 网卡）
      ├─ proxy（只允许 bba-target:8080 的 HTTP）
      └─ target（本地夹具，HTTP + UDP）
```

- browser 只有 `internal` 网络。`ip route` 只有 `172.x.0.0/16`，没有 `default`。
- 所有 HTTP/WS 必须走 proxy；proxy 只放行 target origin，其他请求 403。
- WebRTC/UDP 无法到达另一个 bridge 网络上的 sink；host Chrome 对同一 sink 的阳性对照能收到 4 个包。
- Chromium 的 DevTools 只监听容器内 `127.0.0.1:9222`，由容器内 `probe-container.cjs` 驱动；不给隔离网络发布端口。

## 实测（2026-11-05）

最终报告：[`report-2026-11-05T17-53-23-918Z.json`](../research/browser_isolation_container_20261106/report-2026-11-05T17-53-23-918Z.json)，13/13 passed，SHA-256 `296B8F880A1E125A5ED2F56AB2D9721F48FB849C75FE9A1525973FAE50667B5B`。

| 检查 | 结果 |
|---|---|
| browser `ip route` | 仅 `172.19.0.0/16`，无 default |
| browser 直接访问单独网络中的本机测试 sink | fail |
| 经 proxy 访问 target | 200 |
| proxy 转发 / 拒绝 | 3 / 9 |
| target 内部 WebRTC UDP | 4 |
| browser → 外部 sink UDP | 0 |
| host Chrome → 同一 sink UDP（阳性对照） | 4 |

## 运行

```powershell
# 只需要一次（需要网络，安装 Debian chromium）
docker build -t bba-chromium-isolation:20261106 browser-isolation

# 每次验收：自动创建/清理自己的容器和网络
$env:NODE_PATH='<playwright node_modules>'
node browser-isolation/run-probe.cjs

# 纯准入合同测试
node --test browser-isolation/attestation.test.cjs
```

脚本只清理自己创建的 `bba-iso-*` 容器和网络，不停止用户已有的容器。

这条基础探针的 target 与 browser 位于同一 internal 网络，因此它只验证对另一网络中测试 sink 的隔离，不能证明所有 HTTP 都经过代理。宿主探针另外把 target 与 browser 放在不同网络；两者都不足以证明完整授权范围、DNS 固定或请求预算，生产入口继续关闭。

`scoped-container-probe.cjs` 是仅允许 `bba-target:8080` 本机夹具的实验：HTTP 代理使用已校验的范围合同及目标 IP，阻止排除路径、敏感查询、非只读方法并限制进程内请求数。真实容器 Chromium 的负例确认被拦请求没有到达目标。它不支持 HTTPS，预算没有跨进程持久化，深度、全部重定向及响应边界尚未在容器端完成验证；不能以此开放生产入口或当作漏洞证据。

`persistent-budget-container-probe.cjs` 在同一类本机夹具中，通过容器私有 Unix socket 和宿主管理的 `docker exec` 管道，将请求预算记入隔离的真实任务 API/SQLite。代理须先收到有效回执才转发；新代理继续消费同一任务预算，通道断开则拒绝。该通道只接入 fixture，尚未接入生产任务生命周期；同用户或容器被攻陷的对手不在此测试隔离保证内。HTTPS、页面源码采集和正式发布门仍未完成。

`source-capture-fixture-probe.cjs` 在同一隔离本机夹具中监听 Chromium 的主帧网络事件，并读取浏览器实际收到的 `/app.js` 响应；不重新请求源码，报告仅保留路径、长度、哈希和固定类型的网络状态。当前只覆盖单个外部脚本样例，内联脚本等未覆盖；结果尚未写入任务源码证据，也不能视为漏洞发现。

## 容器宿主（host.cjs）

`host.cjs` 把上面的拓扑封装成可调用的宿主：

- target 只接 egress 网络；proxy 同时接 internal + egress；browser 只接 internal。
- `open(url)` 先走 `attestation.cjs` 的准入合同，未通过直接拒绝。
- `act({type:'click'|'fill'|'navigate'|'screenshot'|'snapshot'|'probe'})` 通过 `docker exec` 在容器内用 CDP 执行；不给隔离网络发布 CDP 端口。
- click/fill 使用 `Input.dispatchMouseEvent` / `Input.insertText`，页面侧确认 `event.isTrusted === true`；回执里的 `classification` 固定为 `client_control_receipt_not_vulnerability_evidence`，不能冒充 typed 证据。
- 截图用 `docker cp` 取回并计算 SHA-256；动作回执包含 URL、标题、页面文本、trusted 标记和截图哈希。

实测 `host-probe.cjs` **10/10 passed**：click/fill 回执、截图 11,944 B、browser→egress target UDP `0→0`、host Chrome 阳性对照 `0→4`。报告见 `research/browser_isolation_host_20261106/`。

## 外部模式（非 fixture target）

`host.start({url})` 会把目标 origin 的 host/port 写进 proxy allowlist，不再启动 `bba-target` fixture：

- browser 仍然只接 internal 网络；
- proxy 接 internal + egress，只放行任务 origin；
- 无 default route；
- `127.0.0.1`/`localhost` 的本地任务会被 `host-service` 明确拒绝（`container_browser_local_target_unsupported`）：本地靶场继续走 Electron BrowserView，容器不接管本地 typed 证据。
- 外部模式实测 **7/7**：非 fixture 主机名 `external-target:8080` 只在 egress 网络，browser 经 proxy 打开；click/fill trusted；截图哈希；越界 origin 被 proxy 拒绝（`forwarded=2, denied=18`）。报告见 `research/browser_isolation_external_20261106/`。
- 已加 HTTPS CONNECT allowlist，但**尚未用真实 TLS 目标验证**，不能写成“HTTPS 已验证”。

## 任务绑定的隔离服务（host-service.cjs）

`host-service.cjs` 在宿主和调用方之间加了一层任务绑定：

- 只监听 `127.0.0.1` 随机端口，所有请求必须带 `x-bba-isolation-token`；
- `/open` 先读取本机任务 API 的任务，要求 URL origin 等于任务的 `target_origin`，lane 为 `website_only`/`joined`，状态为 `created`；
- 同时要求**网络证明 + 宿主动作证明**，缺一即拒绝；
- `/act` 只接受 `navigate/click/fill/screenshot/snapshot/probe`；回执写入本地 JSONL，并固定标 `classification=client_control_receipt_not_vulnerability_evidence`、`ledger=local_receipt_log_not_task_evidence`；
- 不把容器动作写成任务台账的 `browser_action_batch`：容器输入虽是 CDP trusted input，但账本契约仍只属于 Electron 执行面。

实测 `service-probe.cjs` **13/13 passed**：无 token 401、无 hostReport / 错 task / 错 origin 均拒绝、有效任务可打开、click/fill trusted、截图哈希、收据 4 行、关闭清理。报告见 `research/browser_isolation_service_20261106/`。

## 准入合同

`attestation.cjs` 只做纯判断，分两道门：

- **网络证明**：容器报告必须 `status=passed`、包含 `internalNetwork`、无 default route、proxy 有转发/拒绝、browser 的 UDP 增量=0、host 阳性对照有 UDP；
- **宿主动作证明**：host 报告必须 `status=passed`、click/fill/screenshot 回执通过、截图哈希与大小有效、browser→egress target UDP=0、host 阳性对照有 UDP；
- 报告超过 7 天视为 stale；
- **即使两道报告都有效，外部 origin 也只允许 `container_chromium` 宿主，不允许 Electron BrowserView**。当前产品还没有接上这个宿主，所以外部自动化仍然关闭。

## 边界

- 这是 **Linux Chromium 容器**，不是 Electron BrowserView；不能产出 `electron_visible_browserview` typed 证据。
- 容器里的浏览器没有用户 profile、凭据、扩展或下载；每次临时容器。
- Docker/镜像分发是额外依赖；release 门禁不变。
- 当前只证明“容器网络边界 + 外部观测宿主可运行”，还没有把容器宿主接到工作台的 UI/工具循环；下一步是 CDP 中继 + 截图/动作 API + 任务绑定，而不是直接放行 Electron 外部自动化。
