# 跑 GUI 进程：超时必杀，结果必读

## 问题

Electron / 任何带窗口的进程，主进程抛未捕获异常时会弹**模态对话框**并挂住。
命令行只看到进程不退出，`$LASTEXITCODE` 是空的。用户不点"确定"，就永远没有结果。

2026-11-16 实测：`verify_statement_window_rows.cjs` 抛 `Buffer.from(undefined)`，
弹框后进程挂住，我连续两轮把它当成"还在跑"，还基于它往下走。

加日志文件**不够**——日志只在进程真的走到写日志那行时才有。模态框弹出时，
事件循环已经停了。

## 修法：两层

### 第一层：脚本内置看门狗

GUI 脚本自己带一个硬超时。到点就写日志、`app.exit(124)`。
这样即使某一步卡住，进程也会自己死，不会等人点确定。

```js
const BUDGET_MS = Number(process.env.BBA_GUI_BUDGET_MS || 600000);
const watchdog = setTimeout(() => {
  logLine('WATCHDOG_TIMEOUT');
  process.exit(124);          // 124 = timeout，和 GNU timeout 一致
}, BUDGET_MS);
watchdog.unref?.();
```

### 第二层：外层强制超时

**永远不要**直接 `& electron.exe ...` 然后等。用 `scripts/run-gui-with-timeout.ps1`：

- `Start-Process` 拿进程句柄
- `Wait-Process -Timeout N` 等
- 超时就 `Stop-Process -Force`
- **无论怎么结束，都读日志文件并报退出码**

它返回三种确定状态之一：

| 退出码 | 含义 |
|---|---|
| 0 | 正常结束 |
| 124 | 看门狗超时 |
| 其他 | 进程真实退出码 |
| 137 | 外层强杀（挂住了） |

## 检查清单

跑 GUI 进程前问：

1. 它有看门狗吗？
2. 我是用 `run-gui-with-timeout.ps1` 跑的吗？
3. 我读日志文件了吗？

三条都是"是"，才允许说"跑完了"。
