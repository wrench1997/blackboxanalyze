# 长任务必须走 run_supervised.py

## 规则

**任何预计超过 60 秒、或可能挂住的命令，一律用 `scripts/run_supervised.py` 跑。**

不要直接 `& python.exe xxx.py`，不要 `| Out-String`，不要 `Start-Process` 裸等。

```powershell
$py = "research\desktop_interactive_workbench_v1\python-runtime-20261028-r1\Scripts\python.exe"
& $py scripts\run_supervised.py --name <标签> --budget <秒> --stall <秒> -- <命令...>
```

## 它保证什么

每条命令结束前，一定有一个结果文件写到 `research/supervised_runs/latest-<name>.json`，
里面是五种判决之一：

| verdict | 退出码 | 含义 |
|---|---|---|
| `ok` | 0 | 预算内正常退出 |
| `failed` | 1 | 预算内非零退出 |
| `timeout` | 124 | 超预算被强杀 |
| `hung` | 125 | 连续 `--stall` 秒无输出，被判定挂住并强杀 |
| `crashed` | 126 | 运行器自身没能启动或监管 |

**`hung` 是这条规则的核心。** 它解决的就是"进程弹了模态框、没人点确定、我永远拿不到结果"。

## 为什么

2026-11-16 一天内踩了三次同一个坑：

1. Electron 主进程抛 `Buffer.from(undefined)` → 弹模态框 → 进程挂住。我连续两轮把它当成"还在跑"。
2. torch 训练 CPU 只用了 0.48 秒、跑了 56 秒无输出 → 实际卡住，不是慢。
3. `| Out-String` 提前关闭管道 → 把成功变成假非零退出码。

三次的共同点：**进程不结束，我就无法判断状态**。这不是"多加点日志"能解决的，
因为模态框弹出时事件循环已经停了，日志那行根本执行不到。

## 实测

```
selftest-hang : verdict=hung, 5.19s, exit 125   ← sleep 300 被 5 秒判定挂住
selftest-ok   : verdict=ok,   exit 0
selftest-fail : verdict=failed, exit 3
browser-verify: verdict=ok,   75.6s, exit 0     ← 198 行 Electron 验证
```

## 检查清单

跑长任务前问三句：

1. 我用 `run_supervised.py` 了吗？
2. `--budget` 和 `--stall` 设了吗？
3. 我读 `latest-<name>.json` 了吗？

三条都是"是"，才允许说"跑完了"。
