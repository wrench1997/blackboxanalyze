# Scope contract 与 capture 的 origin 表示法

写于 2026-11-20。这份文档存在的原因：同一个 origin 在三个地方有三种写法，而代码里
没有任何一处说明，只能靠试错发现。

## 三个地方，三种形式

| 位置 | 形式 | 例子 | 谁写 |
|---|---|---|---|
| `audit_tasks.target_origin` | **无端口** | `https://example.com` | `origin(target_url)` 规范化后落库 |
| `scope_contract.base_origins[]` | **带端口** | `https://example.com:443` | `canonical_origin()` |
| `BrowserSourceCapture.origin` | **无端口** | `https://example.com` | 采集器传当前页面 origin |

## 为什么不一样

`target_origin` 和 capture 的 `origin` 是**页面身份**：浏览器里 `location.origin`
不带默认端口，两者必须逐字相等才能通过 `source_origin_mismatch` 检查。

`base_origins` 是**授权范围**：`canonical_origin()` 把 scheme 的默认端口显式写出来，
这样 `https://example.com` 和 `https://example.com:443` 不会因为写法不同被当成两个范围。

## 实践规则

- 建任务时：`target_url` 用完整 URL（`https://example.com/`），`base_origins` 用
  `canonical_origin()` 的结果（带 `:443`）。
- 提交 capture 时：`origin` 用 `urlsplit(page_url).scheme + '://' + hostname`，
  **不要带端口**。
- 不要手工拼 `base_origins`：用 `app.production_web_mode.canonical_origin()`。

## 代码位置

- `app/production_web_mode.py::canonical_origin` — 补默认端口，用于 scope
- `app/audit_task_store.py::origin` — 不补端口，用于 target_origin
- `app/browser_source_analysis.py::analyze_capture` — 逐字比较 capture origin 与
  `task['target_origin']`，不一致即 `source_origin_mismatch`

## 相关：scope contract 的 16 个必填字段

`ProductionScopeContract.from_mapping` 要求字段集**完全相等**，少一个多一个都拒。
完整列表（全部必填）：

```
scope_id, authorization_reference, base_origins, dns_pins, mode,
redirect_origins, excluded_path_prefixes, approved_idempotent_routes,
approved_stateful_routes, allow_private_network, max_requests, max_depth,
max_redirects, max_concurrency, max_request_body_bytes, max_response_body_bytes
```

从 2026-11-20 起，缺字段时错误信息会列出 `missing=` 和 `unknown=`，不再只回
`invalid_scope_contract`。

## 相关：DNS pin 与私有地址

`allow_private_network: false` 时，任何解析到私有/保留地址段的 DNS pin 都会被拒
（`private or special DNS pins require explicit authorization`）。

本机跑代理时，`socket.getaddrinfo()` 常返回 `198.18.x.x`（fake-IP 段），属于保留地址。
这种情况要么设 `allow_private_network: true`，要么 pin 真实公网 IP。
