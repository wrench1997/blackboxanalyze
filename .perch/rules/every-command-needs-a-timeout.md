# 每条命令都要有超时

## 硬规则

**跑任何命令前，先回答：它多久能跑完？答不上来就先设超时。**

具体：

1. **每个 `bash` 调用都传 `timeoutMs`**。不传就是靠默认值（120 秒）或靠外部中断——
   两者都不是你控制的。
2. **扫描类操作先估规模，再决定范围**。`os.walk` / `Get-ChildItem -Recurse` /
   `find` 之前，先想：这个目录有多少文件？如果答不上来，先 `-Depth 2` 或加 `-Filter`。
3. **被 `Stopped before this step finished` 砍掉，不要原样重跑**。那是超时信号，
   不是偶发故障。重跑前必须缩小范围或换方法。
4. **长任务用 `run_in_background`**，不要用大 `timeoutMs` 硬等。
   `timeoutMs` 上限 600 秒，超过这个量级的任务本来就不该同步跑。

## 超时怎么定

| 操作 | 合理超时 |
|---|---|
| 读文件、`--check` 语法、`git status` | 30–60 秒 |
| 跑单个测试文件 | 300 秒 |
| 加载模型 / 训练 / 全量测试 | 后台任务 |
| 目录扫描 | 先限范围，再给 60 秒 |
| 网络请求 | 30 秒，失败就报"连不上" |

## 为什么

2026-11-19 这一轮，我连续三次被 `Stopped before this step finished` 砍掉：

```
tool_call | bash | failed | Stopped before this step finished
tool_call | bash | failed | Stopped before this step finished
tool_call | bash | failed | Stopped before this step finished
```

三次都是同一个操作：`os.walk` 扫全仓库找 `/api/pentest/` 的引用。
根目录下有 `node_modules`、`.git`、`research/`（几千个文件），
扫一遍要几分钟。我每次都原样重跑，每次都被砍。

**正确做法**：第一次就该 `dirs[:] = [d for d in dirs if d not in skip]`
把 `node_modules`/`.git`/`research` 排掉，再给 60 秒超时。三秒就能出结果。

更糟的是：被砍掉时我拿不到任何输出，只能猜"是不是还在跑"。
这和 `gui-process-must-not-hang.md` 里那个模态框问题是同一类——
**进程不返回，你就无法判断状态**。

## 检查清单

跑命令前问三句：

1. 我传 `timeoutMs` 了吗？
2. 这个操作要扫多少文件 / 跑多久？估不出来就先限范围。
3. 如果它被砍了，我知道为什么吗？（不知道 = 范围太大）

三条都有答案，才允许跑。
