# GitHub / A800 演示发布约定

本项目把代码、演示靶场、抽象数据和模型权重分开发布。Git 仓库是可复现的源代码入口；A800 只是训练/推理缓存，不是唯一的事实来源。

## 明天演示的最小发布集

PG-388 前端演示不依赖大模型权重即可启动：

```powershell
$env:PG388_PYTHON_IMAGE_DIGEST='sha256:<reviewed-python-digest>'
$env:PG388_NODE_BASE_IMAGE='node:20.11.1-alpine3.19@sha256:<reviewed-node-digest>'
docker compose -f docker-compose.pg388.yml -p pg388demo up -d
```

打开 `http://localhost:3000/pg388`。展示所需的抽象报告和数据集列在
`research/pg388_demo_asset_manifest_v1.json`，不会包含原始 payload、wire、响应正文、凭据或外部回调。

页面里的 “MODEL READINESS / STRUCTURED RULE-IR” 面板会直接展示 11-slot 组合计划、840 条
train/holdout 轨迹和当前硬门；它明确标出 optimizer 未启动，不把 wiring smoke 冒充为漏洞能力。

当前 `/pg388` 还展示 66 个 4.13 逻辑案例（56 core + 10 supplemental）、两实现 holdout 和
120 条 fresh-role typed Rule-IR 诊断投影；typed observation 仍不是 train permission，投影明确为
`evaluator_diagnostic`，没有 train/implementation-holdout split。

历史 28-case token CPU smoke 仍登记为诊断资产：420/420 train/holdout、train-only vocab=75、unknown gap=0；但 worst ASK recall=`0.0`、logic invariant=`0.042857`、state transition=`0.064286`，因此不能宣传为模型已经学会逻辑漏洞或通用 payload 生成。

另有 `mean_boundary` / `anchor_mean_boundary` pooling 对照，结果仍是 seed-unstable、逻辑不变量头接近随机；它们用于定位模型结构问题，不是能力或训练晋级证据。

结构化 11-slot 组合 decoder 目前只登记了 plan（`research/pg388_logic_composed_candidate_plan_v1.json`），因 typed/fresh/operator-review 硬门未齐而保持 optimizer 未启动；其他 AI 不应把该 plan 当 checkpoint 或能力结果。

源码克隆可以立即用于前端演示；接收方应以 `git ls-remote --heads origin main` 返回的提交和资产清单 SHA 为准。截至本说明更新时，仓库还没有名为 `v0.1-demo` 的 GitHub Release；Release 下载命令只在该 Release 实际创建后使用。

## 大文件分层

| 层 | 放什么 | 接收方如何拿到 |
| --- | --- | --- |
| GitHub `main` | 源码、Docker 配置、schema、README、审计报告、manifest | `git clone` |
| GitHub Release | 明天实际展示所需的少量抽象数据集和一个候选 checkpoint | Release asset 下载后校验 SHA-256 |
| A800 缓存 | 训练时需要的工作副本、临时 checkpoint | 训练前从归档/Release 复制；训练后重新计算哈希 |
| 长期归档/对象存储 | 全量历史数据、多个 checkpoint、超过 Release 单文件限制的文件 | 通过 manifest 中的受控地址或人工发放 |

不要把唯一一份权重或数据集只放在 A800。远端 GPU 可能被回收、重装或被其他作业占用；canonical copy 必须保留在本地归档或受控对象存储中。

## 其他 AI 的接收流程

推送成功后，接收方可以按下面流程获取同一份演示材料：

```bash
git clone https://github.com/wrench1997/blackboxanalyze.git
cd .\blackboxanalyze
git lfs install
git lfs pull
powershell -ExecutionPolicy Bypass -File scripts/verify_demo_assets.ps1 \
  -ManifestPath research/pg388_demo_asset_manifest_v1.json \
  -Root . \
  -AllowMissingOptional
```

这一步会校验 Git 中的源码/小型报告，并明确列出尚未下载的可选 checkpoint；它不会把缺失的权重伪装成已验证。若之后发布了 `v0.1-demo`，先运行：

```bash
gh release download v0.1-demo -R wrench1997/blackboxanalyze -D .
```

然后去掉 `-AllowMissingOptional` 重新校验，才可把 checkpoint 当作演示输入。

没有 GitHub CLI 时，也可以从 Release 页面逐个下载，然后运行同一个校验脚本。校验失败时不要训练或启动演示。

## A800 复制规则

A800 上的工作目录应至少保留：

```text
checkpoint.pt
dataset.json
manifest.json
SHA256SUMS
```

复制完成后先校验，训练完成后再校验 checkpoint；报告中记录 dataset、runner、vocabulary、rules 和 checkpoint 的 SHA-256。A800 上的文件不自动成为训练集、长期记忆或 payload catalog。

## 安全边界

- 只发布抽象逻辑漏洞样本和受控本地靶场代码。
- 原始攻击字符串、原始响应、网络 wire、凭据、外连地址和 evaluator 答案不进入仓库或模型上下文。
- PG-385/PG-386 的过滤反馈只能解释为本地 canary 证据，不能宣传为任意网址 WAF 绕过或通用 payload 能力。
- 任意 release asset 进入训练前，仍需通过对应 dataset/audit/rules hash gate。

## 2026-08-10 交接冻结

当前 `origin/main` 是公开 GitHub 仓库。可直接随仓库分发的是源码、Docker 演示配置、抽象数据、审计报告和 `research/pg388_demo_asset_manifest_v1.json`；新增的 PG-388 多表面候选计划明确为 `blocked_surface_source_contract`，不会启动 optimizer。

本地 `artifacts/` 中约 51.3 GiB 的历史/候选权重仍保持被 `.gitignore` 排除。按你的展示授权，本次额外公开三份最新候选权重（PG-384 抽象组合、PG-385 过滤修复、PG-386 fixture decoder head），均通过 Git LFS；其余历史权重仍不上传，避免超出仓库配额。它们都是 candidate-only，本地 canary 研究结果，不代表通用 WAF 绕过或任意 payload 能力。

本次仅例外发布一份 PG-384 抽象 Rule-IR composition checkpoint：
`artifacts/pg384-binding-composition-a800/pg375_seed_38101.pt`，通过 Git LFS，SHA-256=`8fa769c3dbc91c1a803733ac56e038847e29f5477655c7e6d5077cb7ab879b4d`。它是可选的 candidate-only 权重，前端不依赖它，不能用于宣称通用漏洞或 payload 能力。公司拉取后先执行 `git lfs install`、`git lfs pull`，再运行资产校验；未安装 LFS 时请使用 `-AllowMissingOptional`。

同时公开：

- PG-385 filter SFT：`artifacts/pg385-filter-sft/pg370_seed_38003.pt`，SHA-256=`f6265ecd19acb1d53c8debba5cb9ca8002bd9b2edc3e0c183dee75b8fddec98f`。
- PG-386 fixture decoder head：`artifacts/pg386-fixture-payload-decoder/pg386_payload_head_seed_38603.pt`，SHA-256=`ea57370656898b03b3988ddbe2fa94c69f126baf7dacd3e7451612e977d13827`。

如果你停留在 `D:\workspace`，`git lfs pull` 会报 `Not in a Git repository`；请使用 `git -C .\blackboxanalyze lfs pull`，或先进入克隆目录。
