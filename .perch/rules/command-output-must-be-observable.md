# 命令输出必须可观测

## 硬规则

**任何命令，如果它的失败我看不到，就不要那样跑。**

具体：

1. **不要用会吞掉输出的管道**。`| Out-String`、`| Select-Object -First N` 在进程被提前
   关闭时会伪造非零退出码，也可能截断真正的错误。要么不接管道，要么先写文件再读。
2. **长命令一律 `*> $log`，然后读 `$log`**，不要靠终端回显。
3. **GUI 进程（Electron / 带窗口的程序）的崩溃不进 stdout**。主进程未捕获异常会弹模态
   对话框，命令行只能看到一个挂住的进程。所以：
   - 脚本里必须有 `process.on('uncaughtException')` / `app.on('render-process-gone')`
     之类，把错误写进日志文件；
   - 启动时加 `--enable-logging` 或把 stderr 重定向到文件；
   - 跑完必须**主动检查日志文件非空**，而不是假设"没输出就是成功"。
4. **`Stopped before this step finished` 不是结果**。那是取消，不是失败也不是成功。
   必须重跑并拿到真实退出码。
5. **报数前先确认产物存在**。`Test-Path` 一下输出文件，再读它。

## 为什么

2026-11-16：`verify_statement_window_rows.cjs` 在 Electron 主进程里抛
`TypeError: Buffer.from(undefined)`，弹了个模态对话框，命令行只看到进程挂住。我连续
两轮把它当成"还在跑"，还基于它往下走。根因是行数据里没有 `script` 字段——这个错误
如果第一时间把 stderr 写进文件并读，一眼就能看到。

## 检查清单

跑任何命令前问一句：**如果它现在崩了，我怎么知道？**

答不上来，就先改跑法。
