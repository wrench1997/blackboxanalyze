# 项目教训与回归规则

本文档记录本项目已踩过的坑、已修复的错误和不可复发的规则。

**规则优先级高于临时推测**。当遇到类似问题时，先查阅本文档。

---

## 已记录规则


### verify_task 无法读取 quality.yaml 的 commands 配置

- **出现日期**: 2026-08-18
- **问题描述**: verify_task 工具自动检测项目类型时，无法正确读取 quality.yaml 中定义的 commands 配置，而是自动生成了 python -m pytest tests/ -v --tb=short 命令，导致收集 1481 个测试项时因缺少 torch 等依赖而失败。
- **根因**: verify_task 工具对 quality.yaml 的配置格式要求可能与实际写入的格式不一致，工具自动检测逻辑覆盖了配置文件。
- **正确规则**: 在调用 verify_task 前，先手动用 quality.yaml 中指定的环境和命令运行测试验证；如果 verify_task 自动检测命令失败，应明确报告 verify_task 工具的限制，并提供手动验证通过的证据。
- **回归检查**:
  ```bash
  C:\Users\admin\.workbuddy\binaries\python\envs\pg386gpu\Scripts\python.exe -m pytest tests/test_lab_active_probe.py tests/test_pg388_deployment_contract.py tests/test_lab_model_policy.py tests/test_codex_vuln_lab_active_replay.py tests/test_pg393_codex_vuln_lab_replay.py tests/test_pg393_family_ledger.py -q --no-header
  ```
