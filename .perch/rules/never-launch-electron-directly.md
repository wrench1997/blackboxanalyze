# 不要直接启动 Electron

## 规则

**任何 Electron 脚本，一律用 `scripts/run_electron.py` 启动。永远不要直接 `& electron.exe xxx.cjs`。**

```powershell
$py = "research\desktop_interactive_workbench_v1\python-runtime-20261028-r1\Scripts\python.exe"
& $py scripts\run_electron.py --name <标签> --budget <秒> --stall <秒> -- <脚本.cjs> [参数...]
```

## 它保证什么

| 保证 | 做法 |
|---|---|
| 不会无限跑 | `--budget` 到点强杀整棵进程树 |
| 不会静默挂住 | `--stall` 秒无输出即判 `hung` 并强杀 |
| 一定留下判决 | 返回前写 `research/supervised_runs/latest-<name>.json` |
| **不会留下窗口** | 结束时扫一遍本仓库的 `.cjs` Electron 进程，全部杀掉 |

最后一条是关键。`taskkill /T` 杀整棵树通常已经够，但**兜底扫描**保证即使子进程脱钩也不会留在屏幕上。

## 为什么

2026-11-16 实测：`scratch/ui-shot.cjs` 被启动两次，两次都跑了几个小时没退出，屏幕上留着窗口。
`Get-CimInstance` 查到 **8 个孤儿进程**（两组，各 4 个：主进程 + GPU + network + renderer）。

根因不是某个 bug，是**这类脚本天生没有退出保证**：
- 没有 watchdog
- 没有 `app.quit()` 兜底
- 主进程的未处理 Promise 拒绝**不会让 Electron 退出**（只打警告）

实测对照：

```
直接跑 _orphan_test.cjs（开窗不退出）
  -> 进程一直活着，窗口留在屏幕上

经 run_electron.py --budget 25 --stall 8
  -> verdict=hung, 9.23s, 之后零个 .cjs Electron 进程
```

## 另一个已修的坑

Electron 主进程里 `app.whenReady().then(() => { throw ... })` 只产生
`UnhandledPromiseRejectionWarning`，**进程不退出**。实测挂了 20.76 秒直到被杀。

修法（`scripts/_electron_guard.cjs`）：

```js
process.on('unhandledRejection', (r) => { console.error(r); process.exit(70); });
process.on('uncaughtException',  (e) => { console.error(e); process.exit(70); });
```

实测：20.76s 挂住 → **0.51s 退出，exit 70**。

## 检查清单

启动 Electron 前问：

1. 我用 `run_electron.py` 了吗？
2. `--budget` 和 `--stall` 设了吗？
3. 跑完我查了 `latest-<name>.json` 吗？
4. 跑完我确认没有 `.cjs` Electron 进程残留了吗？

四条都是"是"，才允许说"跑完了"。
