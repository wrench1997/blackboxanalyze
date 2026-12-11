'use strict';
/**
 * Customizations store for Blackbox Analyze desktop workbench:
 *   - MCP servers (stdio / sse / streamable-http)
 *   - Skills (discovered from global & workspace SKILL.md roots + custom user skills)
 *   - Reverse engineering plugins (IDA Pro, Ghidra, Radare2, Frida, JADX, Binary Ninja, x64dbg, custom)
 *   - Token budget breakdown across Skills, MCP, and RE plugins
 */
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const http = require('node:http');
const https = require('node:https');
const { spawn } = require('node:child_process');
const { randomUUID } = require('node:crypto');

const TOKEN_BUDGET_DEFAULT = 20000;

const BUILTIN_PENTEST_SKILLS = Object.freeze([
  {
    slug: 'web-recon-surface',
    name: 'web-recon-surface',
    description: 'Web 资产测绘与攻击面发现：梳理目标页面、外链脚本、隐藏接口、目录路径与技术栈指纹，区分静态线索与已验证事实。',
    defaultEnabled: true,
    content: `---
name: web-recon-surface
description: Web 资产测绘与攻击面发现：梳理目标页面、外链脚本、隐藏接口、目录路径与技术栈指纹，区分静态线索与已验证事实。
---

# Web 资产测绘与攻击面发现

## 适用场景
首次接触授权 Web 目标，需要快速摸清业务入口、前端脚本、API 路由、登录态边界与高价值测试点。

## 执行步骤
1. 先确认目标上下文与授权范围，优先通过 \`bba_analyze_page\` / \`bba_page_observations\` 获取当前页结构与已加载脚本。
2. 使用 \`bba_fetch_source\`（带 \`pattern\` 参数）在同源或已捕获外链 JS 中检索 \`/api/\`、\`fetch(\`、\`axios\`、\`router\`、\`redirect\`、\`token\`、\`admin\` 等敏感路由与鉴权逻辑。
3. 必要时调用 \`bba_pentest\`（只读信息收集类动作）核查端口与目录表面，严禁把未验证的 403/302 直接报告为漏洞。
4. 输出结构化攻击面清单：入口 URL、鉴权要求、参数来源、疑似高风险接口与下一步验证优先级。
`,
  },
  {
    slug: 'cve-intel-lookup',
    name: 'cve-intel-lookup',
    description: '离线全量 NVD/KEV + 联网实时 CVE 情报检索与验证流程（覆盖 WordPress 第三方插件、中间件、系统组件与开源依赖）。',
    defaultEnabled: true,
    content: `---
name: cve-intel-lookup
description: 离线全量 NVD/KEV + 联网实时 CVE 情报检索与验证流程（覆盖 WordPress 第三方插件、中间件、系统组件与开源依赖）。
---

# CVE 情报检索与漏洞验证工作流

## 核心原则
禁止仅因核心组件（如 \`wordpress\`）模板未命中就断定"无已知 CVE"——WordPress / 现代 Web 应用大量漏洞位于**第三方插件、主题、前端库或外部组件**。必须依次执行"指纹提取 → 全量离线检索 → 联网实时补充 → 无害化/只读验证"。

## 执行步骤
1. **自动提取技术栈与插件版本**：
   - 将抓取到的响应头、HTML 正文、路径探测结果（含 \`readme.txt\` / \`?ver=\`）传给 \`bba_vuln_intel(action="fingerprint", observation=...)\`。
   - 对 WordPress 目标，关注 HTML 中的 \`/wp-content/plugins/<slug>/?ver=X.Y.Z\`、\`/wp-content/themes/<slug>/?ver=X.Y.Z\` 及 \`<meta name="generator">\`。
2. **全量离线 NVD + CISA KEV 检索**：
   - 若仅需内置模板与默认口令，使用 \`bba_vuln_intel(action="plan", component_id=..., version=...)\`（也会同时附带 NVD/KEV 命中）。
   - **针对 WordPress 第三方插件、主题或任意软件**：调用 \`bba_vuln_intel(action="search", product="<slug>", version="<ver>", ecosystem="wordpress-plugin")\`，或用 \`query\` 全文检索关键词/CVE 编号（支持 FTS5 与数字段版本区间比对，识别 \`match="affected"\`）。
3. **联网实时补全**：
   - 当离线库未覆盖最新披露或需要核对官网公告时，调用 \`bba_vuln_intel(action="online_search", product="<slug>", version="<ver>", ecosystem="wordpress-plugin")\`（或传 \`cve_id\` / \`query\` / \`npm\`/\`pypi\`/\`packagist\` 等生态），实时查询 WPVulnerability API / NVD API 2.0 / OSV.dev，不接触目标本身。
4. **验证与报告边界**：
   - 版本匹配（\`match="affected"\`）或 CISA KEV 标记仅代表**已知影响版本的线索**，不能直接作为已利用结论。
   - 有内置模板的组件可调用 \`bba_vuln_confirm\` 跑无害化验证；其余 CVE 需通过只读探针或受权测试确认可达性与真实条件后，再调用 \`bba_record_finding\` 写入证据面板。
`,
  },
  {
    slug: 'bizlogic-idor-race',
    name: 'bizlogic-idor-race',
    description: '业务逻辑与越权审计（IDOR / 并发竞态 / 流程绕过）：联动双账号隔离检测与并发重放工具验证真实逻辑缺陷。',
    defaultEnabled: true,
    content: `---
name: bizlogic-idor-race
description: 业务逻辑与越权审计（IDOR / 并发竞态 / 流程绕过）：联动双账号隔离检测与并发重放工具验证真实逻辑缺陷。
---

# 业务逻辑与越权审计（IDOR / 并发竞态）

## 适用场景
测试订单、优惠券、余额扣减、审批流、用户资料查询/修改等接口的水平/垂直越权与并发竞争条件。

## 执行步骤
1. **越权（IDOR / L11）**：识别对象标识符（\`id\`、\`user_id\`、\`order_no\`、\`tenant_id\`），调用 \`bba_logic_idor_check\` 对比双账号响应差异，核对是否真正读写了他人数据而非返回缓存/空对象。
2. **并发竞态（Race / L10/L15）**：针对一次性核销、领券、提现、状态翻转接口，使用 \`bba_logic_race_check\` 发送受控并发请求，观察是否出现超发或重复成功。
3. **状态机与参数篡改**：检查金额、数量、折扣、步骤编号是否仅在前端校验；确认后端不变量是否被打破。
4. 仅在观察到明确状态越界或跨账号数据泄露时定性为已确认漏洞，并保留对照请求证据。
`,
  },
  {
    slug: 'js-reverse-dom-taint',
    name: 'js-reverse-dom-taint',
    description: '前端 JS 逆向与跨脚本污染追踪：定位压缩打包代码中的原型链污染、DOM XSS、开放重定向与加密签名函数。',
    defaultEnabled: true,
    content: `---
name: js-reverse-dom-taint
description: 前端 JS 逆向与跨脚本污染追踪：定位压缩打包代码中的原型链污染、DOM XSS、开放重定向与加密签名函数。
---

# 前端 JS 逆向与跨脚本污染追踪

## 适用场景
分析 Webpack/Vite 打包后的压缩脚本，追查跨脚本写入、原型链污染、DOM 注入、开放重定向或前端签名算法。

## 执行步骤
1. 调用 \`bba_explain_crossing\` 读取跨脚本写入位置与危险键守卫检查状态。
2. 使用 \`bba_fetch_source\` 配合 \`pattern\` 在大体积 bundle 中精确定位 sink（\`innerHTML\`、\`location.replace\`、\`Object.assign\`、\`merge\`、\`eval\` 等），避免盲目截取前几千字符。
3. 遇到 URL 跳转判定时，必须调用 \`bba_resolve_url\` 验证 protocol-relative（如 \`//evil.example\`）等浏览器解析语义。
4. 静态无法确定的运行时绑定（如框架挂载实例或包装函数），使用只读 \`bba_eval_in_page\` 直接读取真实函数实现。
`,
  },
  {
    slug: 'api-auth-audit',
    name: 'api-auth-audit',
    description: 'API 接口与认证鉴权安全测试：核查未授权访问、JWT/Cookie 缺陷、批量赋值（Mass Assignment）与 SSRF/重定向边界。',
    defaultEnabled: true,
    content: `---
name: api-auth-audit
description: API 接口与认证鉴权安全测试：核查未授权访问、JWT/Cookie 缺陷、批量赋值（Mass Assignment）与 SSRF/重定向边界。
---

# API 接口与认证鉴权安全测试

## 适用场景
审计 REST / GraphQL / RPC 接口的认证绕过、权限提升、敏感字段泄露与服务端请求边界。

## 执行步骤
1. 枚举需鉴权接口，核对去除/替换 Cookie、Authorization、自定义 Header 后的真实响应码与响应体。
2. 检查 JWT 算法声明（\`alg: none\` / RS256-HS256 混淆）、过期校验与密钥强度；检查 Cookie 的 \`HttpOnly\`、\`Secure\`、\`SameSite\`。
3. 排查响应体是否泄露多余敏感字段（手机号、内部 ID、哈希、调试堆栈），以及提交体是否允许修改 \`role\`、\`is_admin\`、\`status\` 等受保护字段。
4. 所有结论均须区分「静态猜测」与「实际观测到的响应证据」。
`,
  },
  {
    slug: 'pentest-report-export',
    name: 'pentest-report-export',
    description: '标准化渗透测试报告编写：按证据边界整理风险等级、复现路径与修复建议，并调用 bba_export_pdf_report 导出 PDF。',
    defaultEnabled: true,
    content: `---
name: pentest-report-export
description: 标准化渗透测试报告编写：按证据边界整理风险等级、复现路径与修复建议，并调用 bba_export_pdf_report 导出 PDF。
---

# 标准化渗透测试报告编写

## 适用场景
阶段性或完整安全调查结束后，输出可直接交付研发或安全负责人的中文渗透/审计报告。

## 报告结构要求
1. **结论先行**：概述目标范围、已确认漏洞数、待进一步验证线索数与整体风险评级。
2. **严守证据边界**：明确区分「已证实漏洞」「静态高危线索」「环境/配置建议」，禁止把健康检查或推测夸大为漏洞。
3. **逐项要素**：漏洞名称、严重等级、影响资产/接口、复现步骤、实测证据（脱敏后的请求/响应或代码位置）、根本原因与可执行修复代码建议。
4. 当操作者要求导出文档时，调用 \`bba_export_pdf_report\` 生成 A4 中文 PDF 报告并告知保存位置。
`,
  },
  {
    slug: 'binary-reverse-analysis',
    name: 'binary-reverse-analysis',
    description: '二进制逆向分析（IDA Pro / Ghidra / Radare2）：协助反编译伪代码、交叉引用追踪、协议加解密还原与内存破坏审计。',
    defaultEnabled: false,
    content: `---
name: binary-reverse-analysis
description: 二进制逆向分析（IDA Pro / Ghidra / Radare2）：协助反编译伪代码、交叉引用追踪、协议加解密还原与内存破坏审计。
---

# 二进制逆向分析（IDA / Ghidra / Radare2）

## 适用场景
分析 ELF / PE / Mach-O 可执行文件、SO/DLL 动态库、固件或客户端核心加密模块。

## 执行步骤
1. 优先确认「设置 → 逆向分析插件」中已启用的工具（IDA Pro MCP、GhidraMCP、Radare2/Rizin 或 Binary Ninja MCP）。
2. 先做基础画像：架构、保护机制（NX / Canary / PIE / RELRO / ASLR）、导入表（\`strcpy\`、\`memcpy\`、\`system\`、\`popen\`、加密库 API）与关键字符串。
3. 通过字符串交叉引用（Xref）定位核心处理函数，结合反编译伪代码还原输入源（Socket / File / IPC）到危险 sink 的数据流。
4. 对发现的缓冲区溢出、命令注入、硬编码密钥或校验绕过给出精确地址、函数名与最小化验证思路。
`,
  },
  {
    slug: 'android-apk-frida',
    name: 'android-apk-frida',
    description: 'Android APK 逆向与 Frida 动态插桩：结合 JADX 反编译与 Frida Hook 审计组件导出、WebView 漏洞、证书绑定与签名算法。',
    defaultEnabled: false,
    content: `---
name: android-apk-frida
description: Android APK 逆向与 Frida 动态插桩：结合 JADX 反编译与 Frida Hook 审计组件导出、WebView 漏洞、证书绑定与签名算法。
---

# Android APK 逆向与 Frida 动态插桩

## 适用场景
对 Android APK / DEX / SO 进行静态反编译审计与运行时动态 Hook 分析。

## 执行步骤
1. 使用 JADX 反编译目标 APK，优先审计 \`AndroidManifest.xml\`（\`exported="true"\` 的 Activity/Service/Receiver/Provider、DeepLink、\`debuggable\`、\`allowBackup\`、\`usesCleartextTraffic\`）。
2. 检查 \`WebView\` 配置（\`setJavaScriptEnabled\`、\`addJavascriptInterface\`、\`setAllowFileAccessFromFileURLs\`）与明文硬编码密钥/API 端点。
3. 需要绕过 SSL Pinning、Root 检测或提取运行时加解密明文时，编写最小化 Frida JS Hook 脚本，仅输出关键入参与返回值，避免破坏目标进程稳定性。
`,
  },
  {
    slug: 'ssh-remote-triage',
    name: 'ssh-remote-triage',
    description: 'SSH 远程主机安全核查与取证：在已切换的 SSH 远程主机上排查监听端口、进程、权限配置、Web 服务与异常日志。',
    defaultEnabled: false,
    content: `---
name: ssh-remote-triage
description: SSH 远程主机安全核查与取证：在已切换的 SSH 远程主机上排查监听端口、进程、权限配置、Web 服务与异常日志。
---

# SSH 远程主机安全核查与取证

## 适用场景
通过输入框上方「SSH 主机」或「设置 → SSH 远程登录」切换到目标 Linux/Unix 主机后，开展主机配置审计、靶场排查或应急取证。

## 执行步骤
1. 默认以**只读命令**优先，通过 \`ssh <alias> "<cmd>"\` 收集系统版本、监听端口（\`ss -tulpn\`）、运行进程（\`ps aux\`）与关键 Web/数据库配置文件。
2. 核查高危配置：空口令/弱权限 SSH 密钥、SUID 异常二进制、计划任务（\`crontab\` / \`/etc/cron*\`）、明文凭据文件与对外暴露的未鉴权管理端口。
3. 任何会修改远程系统状态的命令必须先向操作者说明影响范围并获得确认。
`,
  },
  {
    slug: 'red-team-pentest-flow',
    name: 'red-team-pentest-flow',
    description: '红队七阶段全流程渗透：资产测绘 → 端口服务 → Web 枚举 → 漏洞验证（14 个攻击族）→ 初始访问 → 提权横向 → 证据报告，每步标明能做到与做不到。',
    defaultEnabled: true,
    content: `---
name: red-team-pentest-flow
description: 红队七阶段全流程渗透：资产测绘 → 端口服务 → Web 枚举 → 漏洞验证（14 个攻击族）→ 初始访问 → 提权横向 → 证据报告，每步标明能做到与做不到。
---

# 红队七阶段全流程渗透

## 两套引擎，别搞混

| 层 | 工具 | 打什么 |
|---|---|---|
| 网络层 | \`bba_pentest\` | 端口、服务指纹、路径枚举、弱口令 |
| 应用层 | \`bba_pen_test\` | SQLi、SSTI、XSS、SSRF、XXE、命令注入、越权、CSRF 链 |

网络层先跑找入口，应用层再打验漏洞。把「端口 3306 开着」和「SQL 注入成功」混为一谈是最常见的错误。

## 铁律

1. **先验证扫描有效，再相信结果。** \`port_scan\` 自带 fake-ip 检测和对照端口自检，抛 \`scan_environment_invalid\` 是保护不是失败。
2. **\`findings\` 不等于 \`confirmed\`。** 探测到差异叫发现，能复现才叫确认。
3. **\`skipped\` 里的项是没测的，不是安全的。**
4. **没跑的阶段必须写进报告。**
5. **不碰授权范围外的目标。** 用户没给目标就问。

## 七阶段 × 能力

| # | 阶段 | 工具 | 覆盖度 |
|---|---|---|---|
| 1 | 资产测绘 | \`bba_pentest action=ip_recon\` | 部分：DNS/CDN/证书/源站；无子域名枚举、无旁站、无社工 |
| 2 | 端口 + 服务 | \`bba_pentest action=port_scan\` | 部分：26 端口 + 15 协议指纹；无全端口、无 UDP |
| 3 | Web 枚举 | \`bba_pentest action=recon\` + \`bba_pen_test action=scan\` | 好：27 条路径 + 真实爬虫 + 参数提取 |
| 4 | 漏洞验证 | \`bba_pen_test action=run\` + 三个 logic 工具 | 好：14 攻击族 + IDOR/CSRF 链 + 白盒 CPG |
| 5 | 初始访问 | \`bba_pentest action=auth\` | 部分：只有 Web 表单弱口令 |
| 6 | 提权横向 | \`bba_pentest action=post\` | 解析 only：无执行器 |
| 7 | 报告 | \`bba_pentest action=playbook\` | 报告有，持久化无 |

## 执行步骤

### 第 0 步：确认能力
\`\`\`
bba_pentest_help       # 网络层七个动作
bba_pen_test_help      # 应用层 14 个攻击族
\`\`\`
两个都不碰目标。任一失败 = 插件没加载，直接报错。

### 第 1 步：资产测绘
\`\`\`
bba_pentest  action=ip_recon  target_url=<目标>
\`\`\`
判断三件事：IP 是不是 \`198.18.0.0/15\`（fake-ip，扫描无效）、\`cdn.cdn_detected\`（有 CDN 要先找源站）、\`tls.hostname_matches_san\`（证书覆盖）。

找源站：\`candidate_ips\` 传用户从 SecurityTrails/Censys/FOFA 拿到的历史 IP。

**做不到**：子域名枚举、旁站、C 段、历史 DNS、GitHub 泄露、社工。

### 第 2 步：端口扫描
\`\`\`
bba_pentest  action=port_scan  host=<主机名或真实IP>  ports=[...]
\`\`\`
扫描前自动做 fake-ip 检测 + 对照端口 12345 自检；若本地 DNS 返回 fake-ip 会自动走 DoH 拿真实 IP，并在 L4 TUN 代理拦截时切换 L7 实测核验（\`scan_mode=l7_proxy_verified\`）。仅在直接传入纯 \`198.18.x.x\` fake-ip 字面量且无法定位真实目标时抛 \`scan_environment_invalid\`。返回带 \`resolution\` 和 \`control_probe\` 作为证据。

\`open_ports[].service_hint\` 只是按端口号猜的名字。真指纹看 \`probe_results[].reachable\` / \`product\` / \`banner\`。

**做不到**：全端口、UDP、精确版本号。

### 第 3 步：Web 枚举（两层都跑）

**3a 固定路径**
\`\`\`
bba_pentest  action=recon  target_url=<目标>  dns_pins=[<真实IP>]
\`\`\`
\`dns_pins\` 必填非空 IP 数组。特殊段还要 \`allow_private_network: true\`。

**3b 真实爬虫**
\`\`\`
bba_pen_test  action=scan  target_url=<目标>
\`\`\`
会真爬站，提取带参数的请求和表单。**这是找注入点的关键** —— 固定路径探测找不到 \`?id=1\` 这种。

可选传 \`source_code\`：给了就走白盒 CPG 污点分析。

### 第 4 步：漏洞验证

**4a 应用层真实探测**
\`\`\`
bba_pen_test  action=run  target_url=<目标>  confirm_stateful=true
\`\`\`
**唯一会向目标发攻击载荷的动作。** \`confirm_stateful: true\` 是硬性要求。

14 个攻击族：\`reflected_xss\`、\`stored_xss\`、\`dom_xss_surface\`、\`sql_injection\`、\`ssti\`、\`command_injection\`、\`ssrf_internal\`、\`xxe_local_entity\`、\`path_traversal\`、\`open_redirect\`、\`authorization_object\`、\`parameter_tampering\`、\`workflow_state_machine\`、\`logic_boundary\`。

可选：\`manifest\`/\`analysis\`（传回 scan 结果省一次爬取）、\`enable_exploit_chains\`（找 IDOR/CSRF 链）、\`compare_blackbox\`（黑盒白盒交叉验证）、\`max_react_turns\`（1-5）。

**4b 逻辑专项**
\`\`\`
bba_logic_race_check    # 条件竞争
bba_logic_idor_check    # 越权 / IDOR
bba_drive_xss           # XSS 浏览器内驱动验证
\`\`\`

**4c 只找链**
\`\`\`
bba_pen_test  action=chains  target_url=<目标>
\`\`\`

### 第 5 步：初始访问
\`\`\`
bba_pentest  action=auth  target_url=<登录口URL>  username=<用户名>  passwords=[...]
\`\`\`
**只在用户给了凭据时跑。** 不要自己编密码表。结果 \`found.index\` 是第几个密码成功，密码本身不记录。

**做不到**：WebShell 投放、CVE 利用拿 shell、云凭证利用、服务协议弱口令。

### 第 6 步：提权 + 横向
**没有执行器。** 只解析用户贴回的主机输出：
\`\`\`
bba_pentest  action=post  collected={ identity: "...", kernel: "...", sudo_rights: "..." }
\`\`\`
11 个采集器：\`identity\`、\`kernel\`、\`os_release\`、\`sudo_rights\`、\`suid\`、\`writable_paths\`、\`cron\`、\`users\`、\`listening\`、\`capabilities\`、\`docker_sock\`。

**做不到**：远程执行、内网扫描、Pass-the-Hash、域控攻击、Windows 提权。

### 第 7 步：报告
\`\`\`
bba_pentest  action=playbook  target_url=<目标>  dns_pins=[...]  host=<主机>  ports=[80,443]
\`\`\`
\`confirmed\` 才是结论，\`lead\` 是线索，\`observed_negative\` 是「试了没成」不是「安全」，\`gaps\` 里的阶段没跑必须写。

**权限维持完全没有。**

## 输出格式

\`\`\`
扫完了。<一句话结论>

能确认的：
· <confirmed，带证据>

只是线索（未验证）：
· <lead>

没做到的（本项目没有这个能力）：
· <对应阶段，说明缺什么>

下一步：<具体动作>
\`\`\`

**「没做到的」不能省。** 用户看到「扫完了」会以为全查过了。

## 什么时候停下问用户

- 没给目标 → 问，不要猜
- 出现 \`scan_environment_invalid\` → 若误传了 \`198.18.x.x\` fake-ip 字面量则改传真实域名或真实 IP；否则确认代理或 DoH 状态
- 要跑 \`bba_pen_test action=run\` → 明确告诉用户这会发攻击载荷，确认后再跑
- 需要凭据但没给 → 问，不要编
- 用户要的能力本项目没有 → 直说没有，不要用相近工具假装
`,
  },
]);

const BUILTIN_RE_PLUGINS = Object.freeze([
  {
    id: 'ida-pro-mcp',
    name: 'IDA Pro MCP',
    category: '反编译',
    transport: 'http-mcp',
    endpoint: 'http://127.0.0.1:13337/mcp',
    command: '',
    args: [],
    binaryCandidates: ['ida64.exe', 'ida.exe', 'idat64.exe'],
    description: '连接 IDA Pro / Hex-Rays 反编译服务，支持函数反编译、交叉引用、重命名与结构体恢复。',
    capabilities: ['反编译伪代码', '交叉引用', '符号重命名', '段/导入表查询'],
    builtin: true,
    enabled: false,
  },
  {
    id: 'ghidra-mcp',
    name: 'GhidraMCP',
    category: '反编译',
    transport: 'http-mcp',
    endpoint: 'http://127.0.0.1:8080',
    command: '',
    args: [],
    binaryCandidates: ['ghidraRun.bat', 'analyzeHeadless.bat', 'analyzeHeadless'],
    description: '对接 Ghidra / GhidraMCP 桥接插件，执行无头二进制分析、反编译与控制流图提取。',
    capabilities: ['无头分析', '伪代码反编译', '函数列表', '字符串与引用'],
    builtin: true,
    enabled: false,
  },
  {
    id: 'radare2-r2pipe',
    name: 'Radare2 / Rizin',
    category: '反汇编',
    transport: 'cli',
    endpoint: '',
    command: 'r2',
    args: ['-q', '-c'],
    binaryCandidates: ['r2', 'radare2', 'rizin'],
    description: '轻量级命令行逆向框架，支持 ELF/PE/Mach-O 反汇编、ROP 链搜索与二进制信息提取。',
    capabilities: ['快速反汇编', '节区/符号解析', '字符串检索', 'ROP Gadget'],
    builtin: true,
    enabled: false,
  },
  {
    id: 'frida-runtime',
    name: 'Frida 动态插桩',
    category: '动态插桩',
    transport: 'cli',
    endpoint: '',
    command: 'frida',
    args: [],
    binaryCandidates: ['frida', 'frida-ps', 'frida-trace'],
    description: '动态二进制插桩与 Hook 引擎，支持进程附加、SSL Pinning 绕过、加密参数捕获与内存读取。',
    capabilities: ['进程附加', '函数 Hook', '流量/明文捕获', '内存读写'],
    builtin: true,
    enabled: false,
  },
  {
    id: 'jadx-decompiler',
    name: 'JADX Android 反编译',
    category: '移动逆向',
    transport: 'cli',
    endpoint: '',
    command: 'jadx',
    args: [],
    binaryCandidates: ['jadx', 'jadx.bat', 'jadx-cli'],
    description: '将 APK / DEX / AAR 反编译为可读 Java 源码，辅助审计 Android Manifest、组件导出与签名逻辑。',
    capabilities: ['APK/DEX 反编译', 'Manifest 解析', '资源提取', '敏感 API 定位'],
    builtin: true,
    enabled: false,
  },
  {
    id: 'binja-mcp',
    name: 'Binary Ninja MCP',
    category: '反编译',
    transport: 'http-mcp',
    endpoint: 'http://127.0.0.1:9009/mcp',
    command: '',
    args: [],
    binaryCandidates: ['binaryninja.exe', 'binaryninja'],
    description: '通过 Binary Ninja MCP 桥接读取 LLIL/MLIL/HLIL 中间语言与类型推断结果。',
    capabilities: ['HLIL/MLIL 视图', '类型恢复', '数据流切片', '交叉引用'],
    builtin: true,
    enabled: false,
  },
  {
    id: 'x64dbg-bridge',
    name: 'x64dbg / WinDbg 调试桥',
    category: '动态调试',
    transport: 'http-mcp',
    endpoint: 'http://127.0.0.1:8888',
    command: '',
    args: [],
    binaryCandidates: ['x64dbg.exe', 'x32dbg.exe', 'cdb.exe', 'windbg.exe'],
    description: '连接 Windows PE 调试器插件，支持断点管理、寄存器快照、调用栈与内存转储。',
    capabilities: ['断点控制', '寄存器观测', '调用栈回溯', '内存转储'],
    builtin: true,
    enabled: false,
  },
]);

function estimateTokens(text) {
  const s = String(text || '');
  if (!s) return 0;
  // Approximate BPE token count: CJK chars ~1.3 chars/token, ASCII ~4 chars/token.
  let cjk = 0;
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    if (code >= 0x4e00 && code <= 0x9fff) cjk++;
  }
  const other = s.length - cjk;
  return Math.max(1, Math.ceil(cjk * 0.75 + other / 4));
}

function parseSkillFrontmatter(content, fallbackName) {
  const raw = String(content || '');
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  let name = fallbackName;
  let description = '';
  if (match) {
    const fmLines = match[1].replace(/\r\n?/g, '\n').split('\n');
    for (let i = 0; i < fmLines.length; i++) {
      const line = fmLines[i];
      const nameMatch = line.match(/^name:\s*["']?(.+?)["']?\s*$/);
      if (nameMatch && nameMatch[1].trim()) {
        name = nameMatch[1].trim();
        continue;
      }
      const descMatch = line.match(/^description:\s*(.*)$/);
      if (descMatch) {
        let val = descMatch[1].trim();
        if (/^[>|][+-]?$/.test(val)) {
          const folded = [];
          for (let j = i + 1; j < fmLines.length; j++) {
            const next = fmLines[j];
            if (/^[A-Za-z0-9_-]+:\s*/.test(next) && !/^\s+/.test(next)) break;
            if (next.trim()) folded.push(next.trim());
            i = j;
          }
          val = folded.join(' ');
        } else {
          val = val.replace(/^["'](.*)["']$/, '$1');
        }
        if (val) description = val;
      }
    }
  }
  if (!description) {
    const body = match ? raw.slice(match[0].length) : raw;
    const firstLine = body.split(/\r?\n/).map(l => l.trim()).find(l => l && !l.startsWith('#'));
    description = (firstLine || '自定义技能说明').slice(0, 220);
  }
  return { name, description };
}

function commandExists(cmd) {
  return new Promise(resolve => {
    const target = String(cmd || '').trim();
    if (!target) return resolve({ found: false, resolvedPath: '' });
    if (path.isAbsolute(target) || target.includes('/') || target.includes('\\')) {
      try {
        if (fs.statSync(target).isFile()) return resolve({ found: true, resolvedPath: target });
      } catch { /* fall through */ }
      return resolve({ found: false, resolvedPath: '' });
    }
    const checker = process.platform === 'win32' ? 'where.exe' : 'which';
    let out = '';
    const child = spawn(checker, [target], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
    const timer = setTimeout(() => { try { child.kill(); } catch {} resolve({ found: false, resolvedPath: '' }); }, 2500);
    child.stdout.on('data', d => { out += String(d); });
    child.on('error', () => { clearTimeout(timer); resolve({ found: false, resolvedPath: '' }); });
    child.on('exit', code => {
      clearTimeout(timer);
      const first = out.split(/\r?\n/).map(s => s.trim()).find(Boolean) || '';
      resolve({ found: code === 0 && Boolean(first), resolvedPath: first });
    });
  });
}

function probeHttpEndpoint(urlString, timeoutMs = 4000) {
  return new Promise(resolve => {
    let parsed;
    try { parsed = new URL(urlString); } catch {
      return resolve({ ok: false, status: 0, error: 'invalid_url' });
    }
    if (!['http:', 'https:'].includes(parsed.protocol)) {
      return resolve({ ok: false, status: 0, error: 'unsupported_protocol' });
    }
    const mod = parsed.protocol === 'https:' ? https : http;
    const started = Date.now();
    const req = mod.request(parsed, { method: 'GET', timeout: timeoutMs }, res => {
      res.resume();
      resolve({
        ok: res.statusCode >= 200 && res.statusCode < 500,
        status: res.statusCode || 0,
        latencyMs: Date.now() - started,
      });
    });
    req.on('timeout', () => { req.destroy(); resolve({ ok: false, status: 0, error: 'timeout' }); });
    req.on('error', err => resolve({ ok: false, status: 0, error: String(err?.code || err?.message || 'unreachable').slice(0, 120) }));
    req.end();
  });
}

function probeStdioMcp(command, args = [], env = {}, timeoutMs = 4500) {
  return new Promise(resolve => {
    const started = Date.now();
    let settled = false;
    const done = payload => {
      if (settled) return;
      settled = true;
      resolve(payload);
    };
    let child;
    try {
      child = spawn(command, Array.isArray(args) ? args : [], {
        env: { ...process.env, ...(env || {}) },
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
        shell: process.platform === 'win32' && /\.(cmd|bat)$/i.test(command),
      });
    } catch (err) {
      return done({ ok: false, error: String(err?.message || err).slice(0, 160) });
    }
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      try { child.kill(); } catch {}
      // If process stayed alive waiting on stdio without crashing, note it as running/timeout
      done({ ok: false, error: 'mcp_handshake_timeout', stderr: stderr.slice(0, 200), latencyMs: Date.now() - started });
    }, timeoutMs);
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', chunk => {
      stdout += chunk;
      const lines = stdout.split(/\r?\n/);
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('{')) continue;
        try {
          const msg = JSON.parse(trimmed);
          if (msg && msg.id === 1 && (msg.result || msg.error)) {
            clearTimeout(timer);
            try { child.kill(); } catch {}
            if (msg.error) {
              return done({ ok: false, error: String(msg.error.message || 'mcp_init_error'), latencyMs: Date.now() - started });
            }
            const info = msg.result?.serverInfo || {};
            return done({
              ok: true,
              serverName: info.name || '',
              serverVersion: info.version || '',
              protocolVersion: msg.result?.protocolVersion || '',
              latencyMs: Date.now() - started,
            });
          }
        } catch { /* wait for more data */ }
      }
    });
    child.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-400); });
    child.on('error', err => {
      clearTimeout(timer);
      done({ ok: false, error: String(err?.code || err?.message || 'spawn_failed').slice(0, 160) });
    });
    child.on('exit', code => {
      clearTimeout(timer);
      if (!settled) {
        done({ ok: false, error: `exited_${code}`, stderr: stderr.slice(0, 200), latencyMs: Date.now() - started });
      }
    });
    try {
      const initReq = JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'initialize',
        params: {
          protocolVersion: '2024-11-05',
          capabilities: {},
          clientInfo: { name: 'blackbox-analyze', version: '0.1.15' },
        },
      }) + '\n';
      child.stdin.write(initReq);
    } catch (err) {
      clearTimeout(timer);
      try { child.kill(); } catch {}
      done({ ok: false, error: String(err?.message || err).slice(0, 160) });
    }
  });
}

function createCustomizationsStore({ userDataDir, homeDir = os.homedir(), getWorkspacePath = () => process.cwd() }) {
  const storeFile = path.join(userDataDir, 'customizations.json');
  const customSkillsDir = path.join(userDataDir, 'skills');
  const exportedMcpFile = path.join(userDataDir, 'mcp-servers.json');

  function ensureDir(dir) {
    fs.mkdirSync(dir, { recursive: true });
  }

  function readState() {
    try {
      const raw = JSON.parse(fs.readFileSync(storeFile, 'utf8'));
      if (raw && typeof raw === 'object') {
        const cp = raw.customPrompt && typeof raw.customPrompt === 'object' ? raw.customPrompt : {};
        return {
          schema: 'bba-customizations-v1',
          mcpServers: Array.isArray(raw.mcpServers) ? raw.mcpServers : [],
          skillStates: raw.skillStates && typeof raw.skillStates === 'object' ? raw.skillStates : {},
          rePluginStates: raw.rePluginStates && typeof raw.rePluginStates === 'object' ? raw.rePluginStates : {},
          customRePlugins: Array.isArray(raw.customRePlugins) ? raw.customRePlugins : [],
          customPrompt: {
            enabled: Boolean(cp.enabled),
            content: typeof cp.content === 'string' ? cp.content : '',
          },
        };
      }
    } catch { /* fresh store */ }
    return {
      schema: 'bba-customizations-v1',
      mcpServers: [],
      skillStates: {},
      rePluginStates: {},
      customRePlugins: [],
      customPrompt: {
        enabled: false,
        content: '',
      },
    };
  }

  function writeState(state) {
    ensureDir(userDataDir);
    fs.writeFileSync(storeFile, JSON.stringify(state, null, 2), 'utf8');
    // Also export standard mcpServers JSON so external tools / kernel plugins can consume it.
    const enabledMap = {};
    for (const srv of state.mcpServers) {
      if (!srv || srv.enabled === false) continue;
      if (srv.transport === 'stdio') {
        enabledMap[srv.name] = {
          command: srv.command,
          args: Array.isArray(srv.args) ? srv.args : [],
          ...(srv.env && Object.keys(srv.env).length ? { env: srv.env } : {}),
        };
      } else {
        enabledMap[srv.name] = {
          transport: srv.transport,
          url: srv.url,
          ...(srv.headers && Object.keys(srv.headers).length ? { headers: srv.headers } : {}),
        };
      }
    }
    try {
      fs.writeFileSync(exportedMcpFile, JSON.stringify({ mcpServers: enabledMap }, null, 2), 'utf8');
    } catch { /* best-effort export */ }
  }

  function scanSkillsDir(dirPath, scope) {
    const out = [];
    if (!dirPath || !fs.existsSync(dirPath)) return out;
    let entries = [];
    try { entries = fs.readdirSync(dirPath, { withFileTypes: true }); } catch { return out; }
    for (const entry of entries) {
      if (!entry.isDirectory() || entry.name.startsWith('.')) continue;
      const skillFile = path.join(dirPath, entry.name, 'SKILL.md');
      if (!fs.existsSync(skillFile)) continue;
      let content = '';
      try { content = fs.readFileSync(skillFile, 'utf8'); } catch { continue; }
      const { name, description } = parseSkillFrontmatter(content, entry.name);
      const id = `${scope}:${entry.name}`;
      // Prompt metadata overhead (name + description + path pointer) vs full content tokens.
      const metaTokens = estimateTokens(`${name}: ${description}`);
      const fullTokens = estimateTokens(content);
      out.push({
        id,
        slug: entry.name,
        name,
        description,
        scope,
        filePath: skillFile,
        content: scope === 'Custom' ? content : undefined,
        tokens: metaTokens,
        fullTokens,
        editable: scope === 'Custom',
      });
    }
    return out;
  }

  function syncDshSkills(stateOverride = null) {
    const state = stateOverride || readState();
    const dshSkillsRoot = path.join(homeDir, '.dsh', 'skills');
    try { ensureDir(dshSkillsRoot); } catch { return; }
    for (const builtin of BUILTIN_PENTEST_SKILLS) {
      const id = `Builtin:${builtin.slug}`;
      const enabled = typeof state.skillStates[id] === 'boolean'
        ? state.skillStates[id]
        : builtin.defaultEnabled !== false;
      const targetDir = path.join(dshSkillsRoot, builtin.slug);
      const targetFile = path.join(targetDir, 'SKILL.md');
      try {
        if (enabled) {
          ensureDir(targetDir);
          const existing = fs.existsSync(targetFile) ? fs.readFileSync(targetFile, 'utf8') : null;
          if (existing !== builtin.content) fs.writeFileSync(targetFile, builtin.content, 'utf8');
        } else if (fs.existsSync(targetDir)) {
          fs.rmSync(targetDir, { recursive: true, force: true });
        }
      } catch { /* best-effort sync into ~/.dsh/skills */ }
    }
    for (const item of scanSkillsDir(customSkillsDir, 'Custom')) {
      const enabled = state.skillStates[item.id] !== false;
      const targetDir = path.join(dshSkillsRoot, item.slug);
      const targetFile = path.join(targetDir, 'SKILL.md');
      try {
        if (enabled) {
          ensureDir(targetDir);
          const body = fs.readFileSync(item.filePath, 'utf8');
          const existing = fs.existsSync(targetFile) ? fs.readFileSync(targetFile, 'utf8') : null;
          if (existing !== body) fs.writeFileSync(targetFile, body, 'utf8');
        } else if (fs.existsSync(targetDir)) {
          fs.rmSync(targetDir, { recursive: true, force: true });
        }
      } catch { /* best-effort sync into ~/.dsh/skills */ }
    }
  }

  syncDshSkills();

  function listSkills() {
    const state = readState();
    const workspace = getWorkspacePath() || process.cwd();
    const roots = [
      { dir: customSkillsDir, scope: 'Custom' },
      { dir: path.join(workspace, '.bba', 'skills'), scope: 'Workspace' },
      { dir: path.join(workspace, '.codex', 'skills'), scope: 'Workspace' },
      { dir: path.join(homeDir, '.bba', 'skills'), scope: 'Global' },
      { dir: path.join(homeDir, '.dsh', 'skills'), scope: 'Global' },
    ];
    const seen = new Set();
    const managedSlugs = new Set(BUILTIN_PENTEST_SKILLS.map(b => b.slug.toLowerCase()));
    const skills = [];

    for (const builtin of BUILTIN_PENTEST_SKILLS) {
      const id = `Builtin:${builtin.slug}`;
      seen.add(id.toLowerCase());
      const enabled = typeof state.skillStates[id] === 'boolean'
        ? state.skillStates[id]
        : builtin.defaultEnabled !== false;
      skills.push({
        id,
        slug: builtin.slug,
        name: builtin.name,
        description: builtin.description,
        scope: 'Builtin',
        filePath: `builtin://skills/${builtin.slug}/SKILL.md`,
        tokens: estimateTokens(`${builtin.name}: ${builtin.description}`),
        fullTokens: estimateTokens(builtin.content),
        editable: false,
        builtin: true,
        enabled,
      });
    }

    for (const root of roots) {
      const dshMirrorDir = path.join(homeDir, '.dsh', 'skills');
      for (const item of scanSkillsDir(root.dir, root.scope)) {
        if (root.scope === 'Custom') managedSlugs.add(item.slug.toLowerCase());
        if (root.dir === dshMirrorDir && managedSlugs.has(item.slug.toLowerCase())) continue;
        const dedupeKey = `${item.scope}:${item.slug.toLowerCase()}`;
        if (seen.has(dedupeKey)) continue;
        seen.add(dedupeKey);
        const enabled = state.skillStates[item.id] !== false;
        skills.push({ ...item, enabled });
      }
    }
    const order = { Builtin: 0, Custom: 1, Workspace: 2, Global: 3 };
    skills.sort((a, b) => (order[a.scope] ?? 9) - (order[b.scope] ?? 9) || a.name.localeCompare(b.name));
    return skills;
  }

  function toggleSkill(id, enabled) {
    const state = readState();
    state.skillStates[String(id)] = Boolean(enabled);
    writeState(state);
    syncDshSkills(state);
    return { id: String(id), enabled: Boolean(enabled) };
  }

  function readSkillContent(id) {
    const found = listSkills().find(s => s.id === id);
    if (!found) throw new Error('skill_not_found');
    if (found.builtin) {
      const builtin = BUILTIN_PENTEST_SKILLS.find(b => `Builtin:${b.slug}` === id);
      return { ...found, content: builtin ? builtin.content : '' };
    }
    const content = fs.readFileSync(found.filePath, 'utf8');
    return { ...found, content };
  }

  function saveCustomSkill({ slug, name, description, content }) {
    const cleanName = String(name || '').trim();
    if (!cleanName) throw new Error('skill_name_required');
    const rawSlug = String(slug || cleanName).toLowerCase().replace(/[^a-z0-9-_]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64);
    const finalSlug = rawSlug || `skill-${Date.now()}`;
    const targetDir = path.join(customSkillsDir, finalSlug);
    ensureDir(targetDir);
    let body = String(content || '').trim();
    if (!body.startsWith('---')) {
      const desc = String(description || '自定义安全分析技能').replace(/\r?\n/g, ' ').trim();
      body = `---\nname: ${cleanName}\ndescription: ${desc}\n---\n\n${body || `# ${cleanName}\n\n在此编写技能指令。`}\n`;
    }
    const filePath = path.join(targetDir, 'SKILL.md');
    fs.writeFileSync(filePath, body, 'utf8');
    const id = `Custom:${finalSlug}`;
    const state = readState();
    state.skillStates[id] = true;
    writeState(state);
    syncDshSkills(state);
    return { id, slug: finalSlug, name: cleanName, filePath };
  }

  function deleteCustomSkill(id) {
    const raw = String(id || '');
    if (!raw.startsWith('Custom:')) throw new Error('only_custom_skills_deletable');
    const slug = raw.slice('Custom:'.length);
    if (!slug || slug.includes('..') || slug.includes('/') || slug.includes('\\')) {
      throw new Error('invalid_skill_slug');
    }
    const targetDir = path.join(customSkillsDir, slug);
    if (fs.existsSync(targetDir)) {
      fs.rmSync(targetDir, { recursive: true, force: true });
    }
    const mirrorDir = path.join(homeDir, '.dsh', 'skills', slug);
    if (fs.existsSync(mirrorDir)) {
      try { fs.rmSync(mirrorDir, { recursive: true, force: true }); } catch { /* ignore */ }
    }
    const state = readState();
    delete state.skillStates[raw];
    writeState(state);
    return { deleted: true, id: raw };
  }

  function normalizeMcpServer(input) {
    const name = String(input?.name || '').trim().slice(0, 80);
    if (!name) throw new Error('mcp_name_required');
    const transport = ['stdio', 'sse', 'streamable-http'].includes(input?.transport) ? input.transport : 'stdio';
    const command = String(input?.command || '').trim();
    const url = String(input?.url || '').trim();
    if (transport === 'stdio' && !command) throw new Error('mcp_command_required');
    if (transport !== 'stdio') {
      try {
        const u = new URL(url);
        if (!['http:', 'https:'].includes(u.protocol)) throw new Error('bad');
      } catch { throw new Error('mcp_url_invalid'); }
    }
    const args = Array.isArray(input?.args)
      ? input.args.map(v => String(v)).filter(Boolean)
      : String(input?.args || '').trim().split(/\s+/).filter(Boolean);
    const env = input?.env && typeof input.env === 'object' && !Array.isArray(input.env) ? input.env : {};
    const headers = input?.headers && typeof input.headers === 'object' && !Array.isArray(input.headers) ? input.headers : {};
    return {
      id: String(input?.id || '').trim() || `mcp-${randomUUID().slice(0, 8)}`,
      name,
      transport,
      command,
      args,
      env,
      url,
      headers,
      description: String(input?.description || '').trim().slice(0, 240),
      enabled: input?.enabled !== false,
      source: String(input?.source || 'user'),
      updatedAt: Date.now(),
    };
  }

  function listMcpServers() {
    const state = readState();
    return state.mcpServers.map(s => ({
      ...s,
      tokens: estimateTokens(`${s.name} ${s.description || ''} ${s.command || s.url || ''}`) + 60,
    }));
  }

  function saveMcpServer(input) {
    const normalized = normalizeMcpServer(input);
    const state = readState();
    const idx = state.mcpServers.findIndex(s => s.id === normalized.id || s.name.toLowerCase() === normalized.name.toLowerCase());
    if (idx >= 0) state.mcpServers[idx] = { ...state.mcpServers[idx], ...normalized, id: state.mcpServers[idx].id };
    else state.mcpServers.push(normalized);
    writeState(state);
    return normalized;
  }

  function toggleMcpServer(id, enabled) {
    const state = readState();
    const target = state.mcpServers.find(s => s.id === id);
    if (!target) throw new Error('mcp_not_found');
    target.enabled = Boolean(enabled);
    target.updatedAt = Date.now();
    writeState(state);
    return target;
  }

  function deleteMcpServer(id) {
    const state = readState();
    const before = state.mcpServers.length;
    state.mcpServers = state.mcpServers.filter(s => s.id !== id);
    writeState(state);
    return { deleted: state.mcpServers.length < before, id };
  }

  async function testMcpServer(input) {
    const server = input?.id
      ? readState().mcpServers.find(s => s.id === input.id) || input
      : input;
    if (!server) throw new Error('mcp_not_found');
    if (server.transport === 'stdio') {
      const check = await commandExists(server.command);
      if (!check.found) {
        return { ok: false, state: 'command_not_found', error: `未找到可执行文件：${server.command}` };
      }
      const probe = await probeStdioMcp(check.resolvedPath || server.command, server.args, server.env);
      return {
        ...probe,
        resolvedPath: check.resolvedPath,
        state: probe.ok ? 'ready' : 'error',
      };
    }
    const probe = await probeHttpEndpoint(server.url);
    return {
      ...probe,
      state: probe.ok ? 'ready' : 'unreachable',
    };
  }

  function listRePlugins() {
    const state = readState();
    const builtins = BUILTIN_RE_PLUGINS.map(base => {
      const override = state.rePluginStates[base.id] || {};
      return {
        ...base,
        endpoint: typeof override.endpoint === 'string' ? override.endpoint : base.endpoint,
        command: typeof override.command === 'string' ? override.command : base.command,
        args: Array.isArray(override.args) ? override.args : base.args,
        notes: typeof override.notes === 'string' ? override.notes : '',
        enabled: typeof override.enabled === 'boolean' ? override.enabled : base.enabled,
        lastStatus: override.lastStatus || null,
        tokens: estimateTokens(`${base.name} ${base.description} ${(base.capabilities || []).join(' ')}`),
      };
    });
    const customs = state.customRePlugins.map(item => ({
      ...item,
      builtin: false,
      tokens: estimateTokens(`${item.name} ${item.description || ''}`),
    }));
    return [...builtins, ...customs];
  }

  function saveRePlugin(input) {
    const state = readState();
    const id = String(input?.id || '').trim();
    const isBuiltin = BUILTIN_RE_PLUGINS.some(p => p.id === id);
    if (isBuiltin) {
      const prev = state.rePluginStates[id] || {};
      state.rePluginStates[id] = {
        ...prev,
        ...(typeof input.endpoint === 'string' ? { endpoint: input.endpoint.trim() } : {}),
        ...(typeof input.command === 'string' ? { command: input.command.trim() } : {}),
        ...(Array.isArray(input.args) ? { args: input.args.map(String) } : {}),
        ...(typeof input.notes === 'string' ? { notes: input.notes.trim().slice(0, 300) } : {}),
        ...(typeof input.enabled === 'boolean' ? { enabled: input.enabled } : {}),
      };
      writeState(state);
      return listRePlugins().find(p => p.id === id);
    }
    const name = String(input?.name || '').trim().slice(0, 80);
    if (!name) throw new Error('re_plugin_name_required');
    const record = {
      id: id || `re-${randomUUID().slice(0, 8)}`,
      name,
      category: String(input?.category || '自定义逆向').trim().slice(0, 32),
      transport: ['http-mcp', 'cli', 'stdio'].includes(input?.transport) ? input.transport : 'cli',
      endpoint: String(input?.endpoint || '').trim(),
      command: String(input?.command || '').trim(),
      args: Array.isArray(input?.args)
        ? input.args.map(String).filter(Boolean)
        : String(input?.args || '').trim().split(/\s+/).filter(Boolean),
      description: String(input?.description || '自定义逆向分析插件').trim().slice(0, 260),
      capabilities: Array.isArray(input?.capabilities) ? input.capabilities.map(String) : ['自定义逆向分析'],
      notes: String(input?.notes || '').trim().slice(0, 300),
      enabled: input?.enabled !== false,
      builtin: false,
      lastStatus: null,
    };
    const idx = state.customRePlugins.findIndex(p => p.id === record.id);
    if (idx >= 0) state.customRePlugins[idx] = { ...state.customRePlugins[idx], ...record };
    else state.customRePlugins.push(record);
    writeState(state);
    return record;
  }

  function toggleRePlugin(id, enabled) {
    const state = readState();
    const isBuiltin = BUILTIN_RE_PLUGINS.some(p => p.id === id);
    if (isBuiltin) {
      state.rePluginStates[id] = { ...(state.rePluginStates[id] || {}), enabled: Boolean(enabled) };
      writeState(state);
      return { id, enabled: Boolean(enabled) };
    }
    const found = state.customRePlugins.find(p => p.id === id);
    if (!found) throw new Error('re_plugin_not_found');
    found.enabled = Boolean(enabled);
    writeState(state);
    return { id, enabled: Boolean(enabled) };
  }

  function deleteRePlugin(id) {
    if (BUILTIN_RE_PLUGINS.some(p => p.id === id)) throw new Error('cannot_delete_builtin_plugin');
    const state = readState();
    const before = state.customRePlugins.length;
    state.customRePlugins = state.customRePlugins.filter(p => p.id !== id);
    writeState(state);
    return { deleted: state.customRePlugins.length < before, id };
  }

  async function detectRePlugin(id) {
    const all = listRePlugins();
    const targets = id ? all.filter(p => p.id === id) : all;
    const state = readState();
    const results = [];
    for (const plugin of targets) {
      let status = { state: 'not_found', detail: '未检测到本机工具或服务', checkedAt: Date.now() };
      if (plugin.endpoint) {
        const httpRes = await probeHttpEndpoint(plugin.endpoint, 2500);
        if (httpRes.ok) {
          status = { state: 'ready', detail: `服务在线 (HTTP ${httpRes.status}, ${httpRes.latencyMs}ms)`, checkedAt: Date.now() };
        } else {
          status = { state: 'unreachable', detail: `端点未响应 (${httpRes.error || 'offline'})`, checkedAt: Date.now() };
        }
      }
      if (status.state !== 'ready') {
        const candidates = [plugin.command, ...(plugin.binaryCandidates || [])].filter(Boolean);
        for (const bin of candidates) {
          const check = await commandExists(bin);
          if (check.found) {
            status = {
              state: plugin.endpoint ? 'installed' : 'ready',
              detail: `已检测到本机程序：${check.resolvedPath}`,
              resolvedPath: check.resolvedPath,
              checkedAt: Date.now(),
            };
            break;
          }
        }
      }
      if (plugin.builtin) {
        state.rePluginStates[plugin.id] = { ...(state.rePluginStates[plugin.id] || {}), lastStatus: status };
      } else {
        const custom = state.customRePlugins.find(p => p.id === plugin.id);
        if (custom) custom.lastStatus = status;
      }
      results.push({ id: plugin.id, status });
    }
    writeState(state);
    return results;
  }

  function getCustomPrompt() {
    const state = readState();
    const enabled = Boolean(state.customPrompt?.enabled);
    const content = String(state.customPrompt?.content || '');
    const tokens = enabled && content.trim() ? estimateTokens(content) : 0;
    return { enabled, content, tokens };
  }

  function saveCustomPrompt({ enabled, content } = {}) {
    const state = readState();
    const nextEnabled = typeof enabled === 'boolean' ? enabled : Boolean(state.customPrompt?.enabled);
    const nextContent = typeof content === 'string'
      ? content.slice(0, 20000)
      : String(state.customPrompt?.content || '');
    state.customPrompt = { enabled: nextEnabled, content: nextContent };
    writeState(state);
    const tokens = nextEnabled && nextContent.trim() ? estimateTokens(nextContent) : 0;
    return { enabled: nextEnabled, content: nextContent, tokens };
  }

  function getSummary() {
    const skills = listSkills();
    const mcpServers = listMcpServers();
    const rePlugins = listRePlugins();
    const customPrompt = getCustomPrompt();
    const skillsTokens = skills.filter(s => s.enabled).reduce((acc, s) => acc + s.tokens, 0);
    const mcpTokens = mcpServers.filter(s => s.enabled).reduce((acc, s) => acc + s.tokens, 0);
    const reTokens = rePlugins.filter(p => p.enabled).reduce((acc, p) => acc + p.tokens, 0);
    const customPromptTokens = customPrompt.tokens || 0;
    const totalTokens = skillsTokens + mcpTokens + reTokens + customPromptTokens;
    const budget = TOKEN_BUDGET_DEFAULT;
    return {
      budget: {
        used: totalTokens,
        limit: budget,
        percent: Number(((totalTokens / budget) * 100).toFixed(1)),
        breakdown: [
          { key: 'skills', label: 'Skills', tokens: skillsTokens, count: skills.filter(s => s.enabled).length, percent: Number(((skillsTokens / budget) * 100).toFixed(1)) },
          { key: 'mcp', label: 'MCP', tokens: mcpTokens, count: mcpServers.filter(s => s.enabled).length, percent: Number(((mcpTokens / budget) * 100).toFixed(1)) },
          { key: 'rePlugins', label: '插件', tokens: reTokens, count: rePlugins.filter(p => p.enabled).length, percent: Number(((reTokens / budget) * 100).toFixed(1)) },
          ...(customPromptTokens > 0 ? [{ key: 'customPrompt', label: '自定义提示词', tokens: customPromptTokens, count: 1, percent: Number(((customPromptTokens / budget) * 100).toFixed(1)) }] : []),
        ],
      },
      skills,
      mcpServers,
      rePlugins,
      customPrompt,
      exportedMcpFile,
    };
  }

  function buildRuntimeContextBlock(sshActiveEnv = null) {
    const lines = [];
    const customPrompt = getCustomPrompt();
    const skills = listSkills().filter(s => s.enabled);
    const mcpServers = listMcpServers().filter(s => s.enabled);
    const rePlugins = listRePlugins().filter(p => p.enabled);

    if (customPrompt.enabled && customPrompt.content.trim()) {
      lines.push('[Custom Prompt]');
      lines.push(customPrompt.content.trim());
    }

    if (sshActiveEnv && sshActiveEnv.mode === 'ssh' && sshActiveEnv.alias) {
      const target = sshActiveEnv.alias;
      const remoteDir = sshActiveEnv.remoteDir ? ` (remote workdir: ${sshActiveEnv.remoteDir})` : '';
      lines.push(`[Active Execution Environment: SSH Remote Host "${target}"${remoteDir}]`);
      lines.push(`When executing shell commands or inspecting remote files for this investigation, run them on "${target}" via \`ssh ${target} "<command>"\` unless the operator explicitly asks for a local machine action.`);
    }

    if (mcpServers.length) {
      lines.push('[Enabled MCP Servers]');
      for (const s of mcpServers.slice(0, 20)) {
        const target = s.transport === 'stdio' ? `${s.command} ${(s.args || []).join(' ')}`.trim() : s.url;
        lines.push(`- ${s.name} (${s.transport}): ${target}${s.description ? ` — ${s.description}` : ''}`);
      }
    }

    if (rePlugins.length) {
      lines.push('[Enabled Reverse Engineering Plugins]');
      for (const p of rePlugins.slice(0, 15)) {
        const target = p.endpoint || p.command || 'configured';
        lines.push(`- ${p.name} [${p.category}] (${target}): ${p.description}`);
      }
    }

    if (skills.length) {
      lines.push('[Enabled Skills — read SKILL.md before following a relevant skill]');
      for (const s of skills.slice(0, 25)) {
        lines.push(`- ${s.name} (${s.filePath}): ${s.description}`);
      }
    }

    return lines.join('\n');
  }

  return {
    getSummary,
    listSkills,
    toggleSkill,
    readSkillContent,
    saveCustomSkill,
    deleteCustomSkill,
    listMcpServers,
    saveMcpServer,
    toggleMcpServer,
    deleteMcpServer,
    testMcpServer,
    listRePlugins,
    saveRePlugin,
    toggleRePlugin,
    deleteRePlugin,
    detectRePlugin,
    getCustomPrompt,
    saveCustomPrompt,
    buildRuntimeContextBlock,
    exportedMcpFile,
  };
}

module.exports = {
  createCustomizationsStore,
  parseSkillFrontmatter,
  estimateTokens,
  BUILTIN_RE_PLUGINS,
  BUILTIN_PENTEST_SKILLS,
};
