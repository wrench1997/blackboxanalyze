# BlackBoxAnalyze 小脑（Qwen3.8-27B LoRA `pg588`）训练数据结构与 CVE 框架盲区分析报告

> 审计范围：`a800:/mnt/nvme/bba-qwen38-migrate/data_src/pg588_src_train.jsonl`、本地 `research/pg417_aar_dataset_v1.json`、`app/cpg_engine/framework_semantics.py` 及盲测评测报告 `eval_src_zeroshot.json` / `eval_src_pg588_lora.json`。

---

## 一、 现有训练数据结构诊断

### 1. 小脑 SFT 源码审计集 (`pg588_src_train.jsonl`)
- **样本规模**：`616` 行（`308` 组 `vulnerable` / `clean` 配对），验证集 `84` 行（`42` 对），盲测集 `pg588_src_blind29.jsonl` `58` 行（`29` 对）。
- **消息结构**：
  - `system`：固定为 JavaScript/TypeScript 专家审计提示词；
  - `user`：`CODE_SLICE:` 包裹的单个代码切片（最大 `7,522` 字符）；
  - `assistant`：极简二元 JSON（仅 `{"verdict":"vulnerable"}` 或 `{"verdict":"clean"}`，各占 50%），**不包含框架识别、CWE 编号、不变式归因、漏洞成因解释与最小化修复建议**。
- **文件扩展名分布**：`.js`（1,397 次）、`.ts`（98 次）、`.mjs`（36 次）、`.c`（16 次）、`.cjs`（16 次）、`.tsx`（8 次）、`.rs`（5 次）、`.cpp`（2 次）——**Java / Python / Go / PHP 几乎为 0**。
- **框架与漏洞模式分布（训练集命中频次）**：
  - `js_npm_proto_merge`（原型链污染/属性合并）：`263`
  - `cmd_injection`：`87`
  - `express_koa_node`：`86`
  - `ssrf_path_traversal`：`74`
  - `auth_idor_jwt_toctou`：`25`
  - `nextjs_react_vue`：`11`
  - `sql_injection`：`4`
  - `spring_java`：`2`（仅偶发关键字）
  - `django_flask_fastapi_py`：`0`
  - `gin_gorm_go`：`0`
  - `laravel_thinkphp_php`：`0`

### 2. 本地对抗样本集 (`research/pg417_aar_dataset_v1.json`)
- **规模**：`10,000` 行（`train: 6000`, `dev: 1200`, `holdout: 2800`）。
- **结构缺陷**：全部为 9 类合成逻辑不变式（`SEC-SAFE` + `SEC-LOGIC-001~008`），**不包含真实 Web/ORM/序列化框架 API 语义或真实 CVE 模式**。

### 3. 确定性框架语义分析器 (`app/cpg_engine/framework_semantics.py`)
- 目前仅覆盖 **Spring `@Transactional` 自调用 / 缺少 `@Lock`（`SEC-FRAMEWORK-001/002`）** 与 **Gin/GORM `db.Transaction` 句柄泄漏 / 排他锁 / `sync.Mutex`（`SEC-FRAMEWORK-004~006`）**，对大量高频框架 CVE（如 SpEL 注入、MyBatis `${}`、Jackson/SnakeYAML 反序列化、Jinja2 SSTI、Django RawSQL/mark_safe、Next.js Middleware 绕过、ThinkPHP RCE、Mongoose NoSQL 注入等）缺乏覆盖。

### 4. 当前小脑盲测基线 (`pg588_src_blind29.jsonl`)
- `qwen38-27b`（基座 Zero-Shot）：`single_v_recall = 17/29 (58.6%)`，`single_f_clean = 15/29 (51.7%)`，`both_sides_correct = 4/29 (13.8%)`，`avg_margin = 0.0617`
- 旧版 `pg588` LoRA：`single_v_recall = 20/29 (69.0%)`，`single_f_clean = 16/29 (55.2%)`，`both_sides_correct = 7/29 (24.1%)`，`pair_ties = 20/29`，`avg_margin = 0.1024`
- **关键问题**：二元短标签导致模型输出缺乏语义锚定，且遇多框架代码完全无从下手。

---

## 二、 扫不到的 5 大核心 CVE 框架生态与 36 类增补模式

| 框架生态 | 覆盖模式（共 36 类真实 CVE / 框架安全模式） |
| :--- | :--- |
| **1. Java / Spring** (8 类) | Spring `@Transactional` 自调用代理失效 (`SEC-FRAMEWORK-001`)、缺少 `@Lock(PESSIMISTIC_WRITE)` TOCTOU (`SEC-FRAMEWORK-002`)、SpEL 表达式注入 (`CVE-2022-22963`)、DataBinder 批量赋值 (`CVE-2022-22965`)、Spring Security 路径匹配认证绕过 (`CVE-2023-34034`)、MyBatis `${}` SQL 注入、Jackson/SnakeYAML 不安全反序列化 (`CVE-2022-1471`)、Java XXE / Log4j JNDI (`CVE-2021-44228`) |
| **2. Python / Django / Flask / FastAPI** (8 类) | Jinja2 `render_template_string` SSTI、Django `RawSQL`/`extra()` SQL 注入、Django `mark_safe` XSS、FastAPI SQLAlchemy `text(f"...")` SQL 注入、FastAPI IDOR 缺失租户校验 (`SEC-LOGIC-006`)、`pickle.loads` / `yaml.load` RCE、`subprocess(shell=True)` 命令注入、`tarfile.extractall` ZipSlip 与 SSRF / TOCTOU (`SEC-LOGIC-003/005`) |
| **3. Go / Gin / GORM** (7 类) | GORM 事务闭包误用全局 `db` (`SEC-FRAMEWORK-004`)、GORM 缺少 `clause.Locking{Strength:"UPDATE"}` (`SEC-FRAMEWORK-005`)、GORM `db.Raw(fmt.Sprintf)` & `db.Order` SQL 注入、Gin 路由并发状态竞争 (`SEC-FRAMEWORK-006`)、`filepath.Join` 未做 `Abs` 前缀校验 (`SEC-LOGIC-002`)、`html/template.HTML` 绕过转义 XSS、Go `exec.Command("sh","-c",...)` & SSRF |
| **4. PHP / Laravel / ThinkPHP** (6 类) | PHP `unserialize()` POP 链反序列化 RCE、Laravel `DB::raw`/`whereRaw` SQL 注入、Blade `{!! !!}` 未转义 XSS、ThinkPHP 动态控制器/方法调用 RCE (`CVE-2018-20062`)、PHP 本地文件包含 LFI (`include($page)`)、PHP SSRF 与弱类型 `==` 认证绕过 |
| **5. Modern JS / TS 框架** (7 类) | Next.js Middleware `x-middleware-subrequest` 鉴权绕过 (`CVE-2025-29927`)、Next.js Server Action IDOR/SSRF、React `dangerouslySetInnerHTML` / `javascript:` href XSS、Vue `v-html` / SSR 模板注入、Express/Mongoose `$ne`/`$where` NoSQL 注入、Express/NestJS JWT `alg: none` / `jwt.decode` 未验签、GraphQL Resolver IDOR & `vm.runInNewContext` 沙箱逃逸 |

---

## 三、 训练与评测结果（GPU 3 单卡 LoRA 实测对比）

### 1. 训练执行摘要
- **硬件隔离**：全程严格仅使用 `a800` **GPU 3**（`CUDA_VISIBLE_DEVICES=3`），0–2 号卡及 4–7 号卡均未受影响。
- **训练配置**：`swift sft` on `Qwen3.8-27B`（`bf16`，`lora_rank=16`，`lora_alpha=32`，`max_length=2560`，`lr=8e-5`，`3 epochs` / `183 steps`，耗时 `2h 19m 52s`，峰值显存 `57.55 GiB`）。
- **数据集规模**：`combined_train.jsonl`（`962` 条 = 原 `616` JS/TS + 新 `346` 多框架 CVE）、`combined_val.jsonl`（`154` 条），`token_acc` 最高升至 **`93.3%`**（第 180 步 `loss = 0.305`）。
- **部署路径**：`/mnt/nvme/bba-qwen38-migrate/out_pg588_multifw/v0-20261203-100005/checkpoint-183`，已更新至 `/mnt/nvme/bba-qwen38-migrate/serve_gpu3_vllm_w4a16.sh`（原脚本已备份为 `.bak`），端口 `8002`（`qwen38-27b` / `pg384` / `pg588`）。

### 2. 多框架 CVE 盲测对比 (`multifw_blind_eval.jsonl`, 34 对)

| 模型版本 | 漏洞召回 (`single_v_recall`) | 修复误报抑制 (`single_f_clean`) | 双侧全对 (`both_sides_correct`) | 成对排序方向 (`pair_direction`) | 平均 Margin |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen38-27b` 基座 (Zero-Shot) | 34/34 (100.0%) | 16/34 (47.1%) | 16/34 (47.1%) | 23/34 (67.6%) | 0.0261 |
| 旧版 `pg588` LoRA (仅 JS/TS) | 34/34 (100.0%) | 20/34 (58.8%) | 20/34 (58.8%) | 24/34 (70.6%) | 0.2208 |
| **新版 `pg588` (`checkpoint-183`)** | **33/34 (97.1%)** | **31/34 (91.2%)** | **30/34 (88.2%)** | **25/34 (73.5%)** | **0.2363** |

#### 分生态双侧全对率 (`both_sides_correct`) 对比

| 框架生态 | 测试对数 | 基座 Zero-Shot | 旧版 `pg588` | **新版 `pg588` (`checkpoint-183`)** |
| :--- | :---: | :---: | :---: | :---: |
| `go_gin_gorm` (Go/Gin/GORM) | 7 | 3/7 (42.9%) | 4/7 (57.1%) | **7/7 (100.0%)** |
| `python_web` (Django/Flask/FastAPI) | 8 | 4/8 (50.0%) | 7/8 (87.5%) | **8/8 (100.0%)** |
| `modern_js_ts` (Next.js/React/Vue/Mongoose/GQL) | 7 | 6/7 (85.7%) | 3/7 (42.9%) | **6/7 (85.7%)** |
| `php_laravel` (Laravel/Blade/ThinkPHP) | 5 | 1/5 (20.0%) | 3/5 (60.0%) | **4/5 (80.0%)** |
| `java_spring` (Spring/MyBatis/Jackson/SpEL) | 7 | 2/7 (28.6%) | 3/7 (42.9%) | **5/7 (71.4%)** |

### 3. 原生 JS/TS 盲测回归验证 (`pg588_src_blind29.jsonl`, 29 对)

| 模型版本 | `single_v_recall` | `single_f_clean` | `both_sides_correct` | `pair_direction_p_vuln` | `pair_ties` | `avg_margin` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧版 `pg588` LoRA | 20/29 (69.0%) | 16/29 (55.2%) | 7/29 (24.1%) | 7/29 (24.1%) | 20 | 0.1024 |
| **新版 `pg588` (`checkpoint-183`)** | 19/29 (65.5%) | **17/29 (58.6%)** | **8/29 (27.6%)** | **12/29 (41.4%)** | **9** | **0.1460** |

