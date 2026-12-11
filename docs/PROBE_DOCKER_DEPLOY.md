# 外置 Docker 深度 CVE 探测环境部署指南（不打包进客户端）

`blackboxanalyze` 采用**瘦客户端 + 外置 Docker 探针 Sidecar**架构：  
Electron 安装包仅保留内置轻量工具与 [`pentest/probe-client.cjs`](../pentest/probe-client.cjs)，所有重型探测引擎（`httpx` / `nuclei` / `trivy`）与模板库均运行在独立的 Docker 容器中，**零安装包体积膨胀**。

## 架构概览

```
[Electron 桌面端 / Agent bba_cve_probe]
        │  (HTTP JSON, scope-gate.cjs 强校验)
        ▼
[Docker Desktop: bba-probe-worker (0.0.0.0:8910)]
   ├── httpx   深度组件/框架指纹识别
   ├── nuclei  安全受控 CVE 模板验证 (强制 -etags dos,fuzz,bruteforce,intrusive)
   ├── trivy   代码/锁文件 SCA 漏洞扫描
   └── host.docker.internal 映射（容器可直接探测 Windows 本机测试靶场）
```

## 本机 Windows Docker Desktop 快速启动

在仓库根目录执行：

```powershell
docker compose -f docker-compose.probe.yml up -d --build
```

如果在 Windows 上开启了本地代理（如 `127.0.0.1:7897`），也可直接运行一键预拉取脚本（先走宿主机代理缓存 `httpx / nuclei / trivy` 压缩包再构建镜像，速度更快）：

```powershell
powershell -ExecutionPolicy Bypass -File probe-stack/setup-windows.ps1
```

验证服务在线：

```powershell
Invoke-RestMethod http://127.0.0.1:8910/api/probe/health
```

首次使用如需拉取 Nuclei 官方社区模板库与 Trivy 漏洞库（如本机走代理可配置 `HTTP_PROXY`/`HTTPS_PROXY` 环境变量）：

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8910/api/probe/update-feeds -ContentType 'application/json' -Body '{"targets":["nuclei","trivy"]}'
```

模板与缓存保存在持久化命名卷 `bba_probe_templates` 与 `bba_probe_trivy` 中，重启容器无需重复下载。

## 可选配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `BBA_PROBE_PORT` | `8910` | 容器宿主机映射端口（避开 `8900` 管理控台端口） |
| `BBA_PROBE_TOKEN` | 空（本机免鉴权） | 局域网共享时建议设置 Bearer Token |
| `BBA_REWRITE_LOOPBACK_HOST` | `host.docker.internal` | 自动把目标 `127.0.0.1` / `localhost` 重写为宿主机网桥并保留原始 `Host` 头 |
| `BBA_PROBE_URL` | `http://127.0.0.1:8910` | 客户端/内核连接的探针地址（局域网共享可设为 `http://<宿主机IP>:8910`） |
| `HTTP_PROXY` / `HTTPS_PROXY` | 空 | 供容器内更新 Nuclei 模板与 Trivy DB 时使用代理 |

如需自建 OOB 外带交互回调节点（用于 Log4Shell 等盲打回连验证），可追加启动 `--profile oob`：

```powershell
docker compose -f docker-compose.probe.yml --profile oob up -d
```

## 安全边界

1. 所有针对目标网站的 `fingerprint` 与 `verify` 调用均在宿主机侧通过 [`pentest/scope-gate.cjs`](../pentest/scope-gate.cjs) 校验授权范围；
2. 探针容器全部使用非特权用户（`probe`）+ `cap_drop: [ALL]` + `no-new-privileges:true`；
3. 容器接口只接受结构化参数与 `spawn(..., { shell: false })`，严禁拼接 Shell 命令，并强制追加 `-etags dos,fuzz,bruteforce,intrusive`。
