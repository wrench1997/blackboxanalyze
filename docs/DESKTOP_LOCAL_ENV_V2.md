# 桌面工作台本机环境

在仓库根目录执行：

```powershell
& .\scripts\start_desktop_v2_environment.ps1
```

脚本使用单独的 `bba-desktop-v2-postgres` 容器和 `bba-desktop-v2-postgres-data` 数据卷，PostgreSQL 只监听 `127.0.0.1:15432`。密码随机生成，并使用当前 Windows 用户的 DPAPI 加密后保存在 `%LOCALAPPDATA%\BlackboxAnalyzeV2`；不要把该文件加入仓库或复制为明文。脚本只对自己标记且容器、端口、卷身份符合合同的数据库运行迁移，不接管同名陌生资源。

任务 API 使用 `127.0.0.1:8000`，本地工具桥接使用 `127.0.0.1:8861`。如果端口已由其他进程占用，脚本会停止并报告错误；重复执行会识别本环境的已有进程，不重启它们。数据库配置、任务数据和日志会保留，脚本不会清理旧环境或删除用户数据。

`GET http://127.0.0.1:8000/api/audit/tasks/health` 应返回 `ready`，并应包含 `deepseek_provider=public_gateway` 与 `deepseek_provider_status=configured`。`GET http://127.0.0.1:8861/health` 只证明本地桥接进程在线。

## DeepSeek 提供方：公网直连（当前默认）

产品直接访问用户指定的公网网关 `http://112.111.7.91:7980/deepseek/v1/chat/completions`，Bearer 鉴权，不经 SSH、不经 8861 桥。配置只有两个环境变量：

```powershell
# 写入当前 Windows 用户环境（新开的进程才会继承）
[Environment]::SetEnvironmentVariable('BBA_DEEPSEEK_PROVIDER','public_gateway','User')
[Environment]::SetEnvironmentVariable('BBA_DEEPSEEK_API_KEY','<gateway key>','User')

# 撤销
Remove-ItemProperty -Path 'HKCU:\Environment' -Name BBA_DEEPSEEK_API_KEY
```

- 不设置时默认是 `loopback_8861`（旧桥接路径，需要另起 `app.local_server` 与隧道）。
- **已运行的进程不会拿到新值**：它们的环境块在 spawn 时固定。需要环境变量时可以重新从注册表读：`[Environment]::GetEnvironmentVariable('BBA_DEEPSEEK_API_KEY','User')`，这样命令串和日志里也不会出现明文。
- 用户环境变量是 `HKCU\Environment` 里的明文，同用户下任何进程可读；这比 DPAPI 文件弱，是按用户明确要求做的选择。此前的 `%LOCALAPPDATA%\BlackboxAnalyzeV2\deepseek-gateway-key.dpapi` 属于上一个 Windows 用户，已不可用。
- 网关是**公网 HTTP，无 TLS**：Bearer 凭据与请求内容在传输中可读。用户已知悉并明确选择该连接方式，**不得**描述成加密通道。
- 上游不可用时 API 返回失败终态（`deepseek_unavailable` 等），不使用模拟回答替代；provider 身份与任务回执应通过 `/report` 里的 `provider` 字段单独验证，而不是只看 health 标签。

本环境使用 `research/desktop_interactive_workbench_v1/python-runtime-20261028-r1`，它继承本机 Anaconda 环境并单独安装页面解析器。若 Anaconda 或该目录被移动，需要重建并核验该运行时。现有 Windows 0.1.8 测试包仍是未签名、未安装的候选；环境健康检查不代表模型准确率或完整产品验收通过。
