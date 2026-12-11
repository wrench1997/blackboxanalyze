# 管理版控制端 Docker 部署指南

管理版控制端（账号分配、批量建号、终端审批/拉黑/强制下线、心跳 + SSE 实时指令推送、全局测试范围策略、托管模型代理与每日配额、客户端操作审计日志与 Web 管理后台）已支持纯 Docker 容器部署，默认监听容器与宿主机 `0.0.0.0:8900`，放行公网端口后即可直接对外提供服务。

## 1. 一键启动（Docker Compose）

在仓库根目录执行：

```bash
docker compose -f docker-compose.control.yml up -d --build
```

查看运行状态与健康检查：

```bash
docker compose -f docker-compose.control.yml ps
docker compose -f docker-compose.control.yml logs -f control
```

## 2. 暴露公网端口与安全配置

1. 确保云主机安全组或本机防火墙放行 TCP `8900`（或自定义的 `BBA_CONTROL_PORT`）。
2. 如需修改初始管理员密码、固定对外展示地址或收紧 CORS 跨域来源，可创建 `.env`（或直接在命令行传入环境变量）：

```bash
BBA_CONTROL_PORT=8900
BBA_ADMIN_PASSWORD=请替换为强密码
BBA_PUBLIC_URL=http://你的公网IP:8900
BBA_TRUST_PROXY=0
# 生产环境建议限定 Web 管理后台域名，留空则默认 *
BBA_CORS_ORIGINS=https://ctrl.example.com
```

重新加载启动：

```bash
docker compose -f docker-compose.control.yml up -d --build
```

> 若前置了 Nginx / Caddy HTTPS 反向代理，建议设置 `BBA_PUBLIC_URL=https://你的域名`、`BBA_TRUST_PROXY=1` 与 `BBA_CORS_ORIGINS=https://你的域名`。**公网生产部署强烈建议启用 HTTPS 反向代理**（注意关闭代理对 SSE 的响应缓冲，如 Nginx 设置 `proxy_buffering off;` 以保证 `/api/auth/events` 实时指令推送与流式模型代理秒级到达）。

## 3. 登录控制台与客户端连接

- **管理员浏览器访问**：`http://你的公网IP:8900/admin`（默认账号 `admin`，未设置 `BBA_ADMIN_PASSWORD` 时初始密码为 `Admin@123456`，首次登录后请立即修改）。
- **管理版客户端 EXE 连接**：打开「Blackbox Analyze 管理版」，填写验证地址 `http://你的公网IP:8900`（或反向代理域名）并点击「测试连接」，使用管理员分配的账号密码即可登录。
- **核心管控能力说明**：
  - **心跳 + SSE 实时推送**：默认心跳校验间隔为 `60` 秒（支持 `5–3600` 秒自定义），配合 `/api/auth/events` 实时指令通道，管理员踢下线、停用账号或拉黑设备均可秒级锁定客户端。
  - **托管模型代理模式**：在「策略与模型下发」开启「控制端代理模式」后，上游模型 API Key 仅保存在服务端，客户端通过 `/api/llm/v1` 中转调用，支持按账号设置每日请求次数与 Token 上限。
  - **终端设备审批与范围管控**：可开启新终端设备审批（待批准前禁止登录）、下发允许测试白名单/禁止黑名单（支持域名、`*.通配符`、IPv4 CIDR、URL 前缀）以及最低客户端版本号拦截。
  - **数据持久化与备份恢复**：用户、设备、策略与审计日志保存在 Docker 命名卷 `bba_control_data`（容器内 `/data/control-store.json`）中，并在控制台「控制台与分发设置」支持全量 JSON 备份导出与恢复。
