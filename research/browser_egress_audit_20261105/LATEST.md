# P0-a 浏览器出口审计（2026-11-05）

## 结论

现有 Electron 工作台的 app-owned Chromium **只阻断了 HTTP / beacon / WebSocket，没有阻断 WebRTC UDP**。

截图里的“外部网络已阻断”如果指全协议，**不成立**；准确说法应是：

> HTTP/WS 出站已阻断；WebRTC UDP 未隔离。

## 实测

| 轮次 | 模式 | Electron HTTP | Electron WS | Electron UDP | 对照 HTTP | 对照 WS | 对照 UDP |
|---|---|---|---|---|---|---|---|
| 1–5 | baseline | 0 | 0 | **4** | 2 | 1 | 4 |
| 6–7 | `--force-webrtc-ip-handling-policy=disable_non_proxied_udp` | 0 | 0 | **4** | 2 | 1 | 4 |

- 页面内部 `fetch('/ok')` 均返回 200，证明探测代码确实在真实 webview 里执行。
- 越界 HTTP / beacon / WS 的请求数在 Electron 会话里全部为 0；普通 Chrome 对照为 2 / 1 / 1，证明检测器有效。
- WebRTC 的 STUN 请求在 Electron 和 Chrome 里都到达本地 UDP sink：每次 4 个 20 字节包，源端口不同。
- Electron 44.7.2 / Chromium 152.0.7977.149。
- 即使 `app.commandLine.hasSwitch('force-webrtc-ip-handling-policy') === true` 且值为 `disable_non_proxied_udp`，UDP 仍然为 4。**不要继续把该参数当作隔离证明。**
- **任务绑定会话也复测过**：真实本地任务 API + 真实 per-task proxy，`task-2026-11-05T17-40-49-793Z.json`（SHA-256 `0F7E4BFA1B231F2C684191CD3AE56C97B3C7CF95E894C1E7E3E6146A1414D0F1`）：HTTP/WS 0/0，UDP 4；对照 2/1/4。截图里的任务绑定会话不是例外。

最终报告：[`report-2026-11-05T11-30-37-372Z.json`](report-2026-11-05T11-30-37-372Z.json)
SHA-256 `6F1E95AF72BB0EC79423C6EFF30300D05348CCD7E784CA20F5A3E97874F71CA9`

脚本：[`scripts/run_browser_egress_audit.cjs`](../../scripts/run_browser_egress_audit.cjs)

```powershell
$env:NODE_PATH='<playwright node_modules>'
node scripts/run_browser_egress_audit.cjs                 # baseline
node scripts/run_browser_egress_audit.cjs --webrtc-policy # 策略参数对照
```

## 对“复用 Electron 浏览器主机”的影响

- 复用仍然是最短路径：任务绑定、动作回执、HTTP 历史、DOM/源码分析都在，不需要再写一套 Playwright。
- 但只能把它当 **HTTP/WS 边界**，不能当全协议隔离：
  - 本地夹具 / 明确可信页面：可以继续用于观测；
  - 外部授权站点自动化：在补上进程级网络隔离前，不应开放，也不应写成“已隔离”。
- 需要的下一步是**网络命名空间/容器或等价的进程级出口控制**，不是继续加 Chromium flag。仅靠 `webRequest` 与 `--force-webrtc-*` 已被实测否定。

## 边界

本轮只访问 `127.0.0.1`，没有公网请求、没有用户 profile、没有任务数据库；只启动临时 Electron 实例和普通 Chrome 对照。UDP 泄漏是安全边界发现，不是漏洞结论或模型准确率证据。

## 已落实的状态层纠正（2026-11-05）

- 浏览器标题栏新增常驻告警：**`HTTP/WS 已阻断 · UDP 未隔离`**，`title` 写明 P0-a 的 0/0/4 结果和外部自动化关闭。真实窗口截图：`isolation-ui-2026-11-05T12-51-40-817Z.png`（SHA-256 `F9774540D9F1CEA979A397A5A5FB1EF476A508FF50CCE335401E7AEA5C2AC709`）。
- `mcpBrowserStatus.network_isolation` 现在返回 `{ scope: 'http_ws_only', non_http_egress: 'unverified', external_automation_allowed: false }`。
- 外部 origin 的 `run_authorized_preflight` 在 Electron 主进程被拒绝，错误码 `external_browser_automation_requires_network_isolation`；本地四个允许端口不受影响。
- 新增 `desktop/network-isolation-presentation.js`（UMD，main + renderer 共用）与 `desktop/network-isolation-presentation.test.cjs`。
- 桌面测试：**457 passed / 1 skipped / 0 failed**（新增 2 条断言；`packaging.test.cjs` 已把新文件加入 `build.files`）。

关键哈希：`network-isolation-presentation.js` `ADA0707A974114B29880E947C7B2C459FA91EBD6239C10F05EC2BB22F8CA6FBF`；`network-isolation-presentation.test.cjs` `7876FADC6BB380C83000565E1E834822FED2CBB4D5A804A4E55FDF16CADA0409`；`main.cjs` `EE4C06502D77E2AE6CEC7778836BA06D65B27ECF08CB5AB8A6A7C4CE6C16706F`；`renderer.js` `EF18DF543E0EDED45CAE90773C2985A06953E6727061724A34A3486042933F67`；`index.html` `084941E88FA64A3CD50C643F499DE4A264CC3C48904F7771DA7E516A30AC1D05`；`workbench-controls.css` `047C485AD6846A0BD2E3C31AF0ABFABD81599B42C78B96CFED6FA3B908C0C256`。
