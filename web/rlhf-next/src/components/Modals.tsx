"use client";

import React, { useEffect, useState } from "react";
import { Camera, Download, X } from "lucide-react";
import type { PlatformMeta } from "@/lib/types";

interface ModalWrapperProps {
  open: boolean;
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}

function ModalWrapper({ open, title, onClose, children }: ModalWrapperProps) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-3xl max-h-[90vh] overflow-y-auto rounded-2xl bg-[#0b1120] border border-white/15 p-5 shadow-2xl space-y-4">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <h3 className="text-sm font-semibold text-white">{title}</h3>
          <button
            onClick={onClose}
            className="p-1 rounded-lg bg-white/5 hover:bg-white/10 text-slate-400 hover:text-white"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

export function RolloutModal({
  open,
  meta,
  onClose,
  onCreated,
  onToast,
}: {
  open: boolean;
  meta: PlatformMeta | null;
  onClose: () => void;
  onCreated: () => void;
  onToast: (msg: string, err?: boolean) => void;
}) {
  const [endpoint, setEndpoint] = useState("http://127.0.0.1:18001/v1/chat/completions");
  const [model, setModel] = useState("DeepSeek-V4-Flash-0731");
  const [apiKey, setApiKey] = useState("");
  const [distillMode, setDistillMode] = useState(true);
  const [studentEndpoint, setStudentEndpoint] = useState("http://127.0.0.1:11434/v1/chat/completions");
  const [studentModel, setStudentModel] = useState("qwen3.8:27b");
  const [studentKey, setStudentKey] = useState("");
  const [title, setTitle] = useState("");
  const [taskType, setTaskType] = useState("audit_reasoning");
  const [ruleId, setRuleId] = useState("SEC-LOGIC-003");
  const [language, setLanguage] = useState("go");
  const [prompt, setPrompt] = useState("");
  const [contextCode, setContextCode] = useState("");
  const [ta, setTa] = useState(0.2);
  const [tb, setTb] = useState(0.8);
  const [loading, setLoading] = useState(false);

  const handleRun = async () => {
    setLoading(true);
    try {
      const url = distillMode ? "/api/rlhf/distill/rollout" : "/api/rlhf/rollout";
      const body = distillMode
        ? {
            teacher_endpoint: endpoint,
            teacher_model: model,
            teacher_api_key: apiKey,
            student_endpoint: studentEndpoint,
            student_model: studentModel,
            student_api_key: studentKey,
            task_type: taskType,
            title: title || "DeepSeek -> Qwen3.8-27B 蒸馏对比",
            rule_id: ruleId,
            language,
            prompt,
            context_code: contextCode,
          }
        : {
            endpoint,
            model,
            api_key: apiKey,
            title: title || "在线采样对比任务",
            task_type: taskType,
            rule_id: ruleId,
            language,
            prompt,
            context_code: contextCode,
            temperature_a: ta,
            temperature_b: tb,
          };
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(await res.text());
      onToast(distillMode ? "Teacher vs Student 蒸馏采样完成，已入队" : "在线采样完成，已加入待标注队列");
      onClose();
      onCreated();
    } catch (e: unknown) {
      onToast(`采样失败: ${e instanceof Error ? e.message : String(e)}`, true);
    } finally {
      setLoading(false);
    }
  };

  return (
    <ModalWrapper open={open} title="在线模型采样 / DeepSeek → Qwen3.8-27B 蒸馏对比" onClose={onClose}>
      <label className="flex items-center gap-2 text-xs text-cyan-300 cursor-pointer">
        <input
          type="checkbox"
          checked={distillMode}
          onChange={(e) => setDistillMode(e.target.checked)}
        />
        <span>开启蒸馏对比模式（A = DeepSeek Teacher，B = 本地 Qwen3.8-27B Student）</span>
      </label>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        <input
          value={endpoint}
          onChange={(e) => setEndpoint(e.target.value)}
          placeholder="Teacher / OpenAI 兼容接口 URL"
          className="px-3 py-2 rounded-xl bg-[#070b15] border border-white/10 text-xs text-slate-200 outline-none"
        />
        <input
          value={model}
          onChange={(e) => setModel(e.target.value)}
          placeholder="Teacher 模型 ID"
          className="px-3 py-2 rounded-xl bg-[#070b15] border border-white/10 text-xs text-slate-200 outline-none"
        />
        {distillMode && (
          <>
            <input
              value={studentEndpoint}
              onChange={(e) => setStudentEndpoint(e.target.value)}
              placeholder="Student (Qwen3.8-27B) 接口 URL"
              className="px-3 py-2 rounded-xl bg-[#070b15] border border-cyan-500/30 text-xs text-slate-200 outline-none"
            />
            <input
              value={studentModel}
              onChange={(e) => setStudentModel(e.target.value)}
              placeholder="Student 模型 ID (如 qwen3.8:27b)"
              className="px-3 py-2 rounded-xl bg-[#070b15] border border-cyan-500/30 text-xs text-slate-200 outline-none"
            />
          </>
        )}
        <input
          type="password"
          value={apiKey}
          onChange={(e) => setApiKey(e.target.value)}
          placeholder="Teacher API Key（本地服务可留空）"
          className="px-3 py-2 rounded-xl bg-[#070b15] border border-white/10 text-xs text-slate-200 outline-none"
        />
        {distillMode && (
          <input
            type="password"
            value={studentKey}
            onChange={(e) => setStudentKey(e.target.value)}
            placeholder="Student API Key（Ollama 可留空）"
            className="px-3 py-2 rounded-xl bg-[#070b15] border border-cyan-500/30 text-xs text-slate-200 outline-none"
          />
        )}
        <input
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="任务标题"
          className="px-3 py-2 rounded-xl bg-[#070b15] border border-white/10 text-xs text-slate-200 outline-none"
        />
        <select
          value={taskType}
          onChange={(e) => setTaskType(e.target.value)}
          className="px-3 py-2 rounded-xl bg-[#070b15] border border-white/10 text-xs text-slate-200 outline-none"
        >
          {meta &&
            Object.entries(meta.task_types).map(([k, v]) => (
              <option key={k} value={k}>
                {v.label}
              </option>
            ))}
        </select>
        <select
          value={ruleId}
          onChange={(e) => setRuleId(e.target.value)}
          className="px-3 py-2 rounded-xl bg-[#070b15] border border-white/10 text-xs text-slate-200 outline-none"
        >
          {meta?.invariants.map((inv) => (
            <option key={inv.id} value={inv.id}>
              {inv.id} · {inv.name}
            </option>
          ))}
        </select>
      </div>
      <textarea
        rows={2}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="输入审计 / 补丁 / Payload 生成 Prompt..."
        className="w-full rounded-xl bg-[#070b15] border border-white/10 p-3 text-xs text-slate-200 outline-none"
      />
      <textarea
        rows={4}
        value={contextCode}
        onChange={(e) => setContextCode(e.target.value)}
        placeholder="上下文代码或 HTTP 请求（可选）..."
        className="w-full rounded-xl bg-[#070b15] border border-white/10 p-3 text-xs font-mono text-slate-200 outline-none"
      />
      <div className="flex items-center gap-3">
        <label className="text-xs text-slate-400">
          Temp A{" "}
          <input
            type="number"
            step="0.1"
            value={ta}
            onChange={(e) => setTa(Number(e.target.value))}
            className="w-16 px-2 py-1 rounded bg-[#070b15] border border-white/10 text-slate-200"
          />
        </label>
        <label className="text-xs text-slate-400">
          Temp B{" "}
          <input
            type="number"
            step="0.1"
            value={tb}
            onChange={(e) => setTb(Number(e.target.value))}
            className="w-16 px-2 py-1 rounded bg-[#070b15] border border-white/10 text-slate-200"
          />
        </label>
        <input
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
          placeholder="语言"
          className="w-24 px-2 py-1 rounded bg-[#070b15] border border-white/10 text-xs text-slate-200"
        />
        <button
          onClick={handleRun}
          disabled={loading}
          className="ml-auto px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white disabled:opacity-50"
        >
          {loading ? "采样中..." : "生成 A/B 并入队"}
        </button>
      </div>
    </ModalWrapper>
  );
}

export function ImportModal({
  open,
  meta,
  onClose,
  onCreated,
  onToast,
}: {
  open: boolean;
  meta: PlatformMeta | null;
  onClose: () => void;
  onCreated: () => void;
  onToast: (msg: string, err?: boolean) => void;
}) {
  const [title, setTitle] = useState("");
  const [taskType, setTaskType] = useState("audit_reasoning");
  const [ruleId, setRuleId] = useState("SEC-LOGIC-003");
  const [language, setLanguage] = useState("python");
  const [prompt, setPrompt] = useState("");
  const [code, setCode] = useState("");
  const [respA, setRespA] = useState("");
  const [respB, setRespB] = useState("");
  const [jsonl, setJsonl] = useState("");

  const createSingle = async () => {
    try {
      const res = await fetch("/api/rlhf/tasks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          task_type: taskType,
          rule_id: ruleId,
          language,
          prompt,
          context_code: code,
          response_a: respA,
          response_b: respB,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      onToast("任务创建成功");
      onClose();
      onCreated();
    } catch (e: unknown) {
      onToast(`创建失败: ${e instanceof Error ? e.message : String(e)}`, true);
    }
  };

  const importBatch = async () => {
    try {
      const res = await fetch("/api/rlhf/import/jsonl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: jsonl }),
      });
      if (!res.ok) throw new Error(await res.text());
      const d = await res.json();
      onToast(`批量导入 ${d.inserted} 条任务`);
      onClose();
      onCreated();
    } catch (e: unknown) {
      onToast(`导入失败: ${e instanceof Error ? e.message : String(e)}`, true);
    }
  };

  return (
    <ModalWrapper open={open} title="新建标注任务 / 批量导入 JSONL" onClose={onClose}>
      <div className="rounded-xl bg-white/[0.02] border border-white/10 p-3.5 space-y-2.5">
        <div className="text-xs font-semibold text-slate-200">方式一：新建单条 DPO/RLHF 任务</div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <input
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="任务标题"
            className="px-3 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200"
          />
          <select
            value={taskType}
            onChange={(e) => setTaskType(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200"
          >
            {meta &&
              Object.entries(meta.task_types).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.label}
                </option>
              ))}
          </select>
          <select
            value={ruleId}
            onChange={(e) => setRuleId(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200"
          >
            {meta?.invariants.map((inv) => (
              <option key={inv.id} value={inv.id}>
                {inv.id}
              </option>
            ))}
          </select>
          <input
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            placeholder="语言"
            className="px-3 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200"
          />
        </div>
        <textarea
          rows={2}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Prompt..."
          className="w-full rounded-lg bg-[#070b15] border border-white/10 p-2.5 text-xs text-slate-200"
        />
        <textarea
          rows={2}
          value={code}
          onChange={(e) => setCode(e.target.value)}
          placeholder="上下文代码（可选）..."
          className="w-full rounded-lg bg-[#070b15] border border-white/10 p-2.5 text-xs font-mono text-slate-200"
        />
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <textarea
            rows={3}
            value={respA}
            onChange={(e) => setRespA(e.target.value)}
            placeholder="候选输出 A..."
            className="w-full rounded-lg bg-[#070b15] border border-white/10 p-2.5 text-xs text-slate-200"
          />
          <textarea
            rows={3}
            value={respB}
            onChange={(e) => setRespB(e.target.value)}
            placeholder="候选输出 B..."
            className="w-full rounded-lg bg-[#070b15] border border-white/10 p-2.5 text-xs text-slate-200"
          />
        </div>
        <button
          onClick={createSingle}
          className="px-4 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white"
        >
          创建任务
        </button>
      </div>

      <div className="rounded-xl bg-white/[0.02] border border-white/10 p-3.5 space-y-2.5">
        <div className="text-xs font-semibold text-slate-200">方式二：批量粘贴 JSONL</div>
        <textarea
          rows={3}
          value={jsonl}
          onChange={(e) => setJsonl(e.target.value)}
          placeholder='{"prompt":"...", "response_a":"...", "response_b":"...", "rule_id":"SEC-LOGIC-003"}'
          className="w-full rounded-lg bg-[#070b15] border border-white/10 p-2.5 text-xs font-mono text-slate-200"
        />
        <button
          onClick={importBatch}
          className="px-4 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
        >
          批量导入 JSONL
        </button>
      </div>
    </ModalWrapper>
  );
}

export function ExportModal({
  open,
  meta,
  onClose,
  onSnapshotCreated,
  onToast,
}: {
  open: boolean;
  meta: PlatformMeta | null;
  onClose: () => void;
  onSnapshotCreated: () => void;
  onToast: (msg: string, err?: boolean) => void;
}) {
  const [format, setFormat] = useState("dpo");
  const [taskType, setTaskType] = useState("all");
  const [split, setSplit] = useState("all");
  const [minMargin, setMinMargin] = useState("1");
  const [includeSys, setIncludeSys] = useState(true);
  const [snapName, setSnapName] = useState("");
  const [bundleName, setBundleName] = useState("qwen3_8_27b_distill_v1");
  const [bundleResult, setBundleResult] = useState<string | null>(null);
  const [preview, setPreview] = useState<{
    count: number;
    dataset_sha256: string;
    jsonl: string;
    llamafactory_dataset_info: Record<string, unknown>;
  } | null>(null);

  const query = `format=${encodeURIComponent(format)}&task_type=${encodeURIComponent(
    taskType
  )}&split=${encodeURIComponent(split)}&min_margin=${encodeURIComponent(
    minMargin
  )}&include_system_prompt=${includeSys}`;

  useEffect(() => {
    if (!open) return;
    fetch(`/api/rlhf/export?${query}`)
      .then((r) => r.json())
      .then(setPreview)
      .catch(() => {});
  }, [open, query]);

  const freezeSnapshot = async () => {
    if (!snapName.trim()) {
      onToast("请输入快照名称（如 v1.0-dpo-train）", true);
      return;
    }
    try {
      const res = await fetch("/api/rlhf/snapshots", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: snapName.trim(),
          format,
          split,
          min_margin: Number(minMargin),
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const d = await res.json();
      onToast(`已冻结快照 ${d.name} (${d.record_count} 条)`);
      setSnapName("");
      onSnapshotCreated();
    } catch (e: unknown) {
      onToast(`冻结失败: ${e instanceof Error ? e.message : String(e)}`, true);
    }
  };

  return (
    <ModalWrapper open={open} title="导出训练集 & 冻结版本快照" onClose={onClose}>
      <div className="flex flex-wrap items-center gap-2">
        <select
          value={format}
          onChange={(e) => setFormat(e.target.value)}
          className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200"
        >
          <option value="dpo">DPO Pairwise (TRL / OpenRLHF)</option>
          <option value="llamafactory_dpo">LLaMA-Factory DPO</option>
          <option value="qwen3_distill_sft">Qwen3.8-27B 蒸馏 SFT (含 &lt;think&gt;)</option>
          <option value="rlhf_reward">RLHF Reward Model</option>
          <option value="sft">SFT Gold Messages</option>
        </select>

        <select
          value={taskType}
          onChange={(e) => setTaskType(e.target.value)}
          className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200"
        >
          <option value="all">全部类型</option>
          {meta &&
            Object.entries(meta.task_types).map(([k, v]) => (
              <option key={k} value={k}>
                {v.label}
              </option>
            ))}
        </select>

        <select
          value={split}
          onChange={(e) => setSplit(e.target.value)}
          className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200"
        >
          <option value="all">全部切分</option>
          <option value="train">train</option>
          <option value="val">val</option>
          <option value="holdout">holdout</option>
        </select>

        <select
          value={minMargin}
          onChange={(e) => setMinMargin(e.target.value)}
          className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200"
        >
          <option value="1">Margin ≥ 1</option>
          <option value="2">Margin ≥ 2</option>
          <option value="3">Margin = 3</option>
        </select>

        <label className="flex items-center gap-1.5 text-xs text-slate-300">
          <input
            type="checkbox"
            checked={includeSys}
            onChange={(e) => setIncludeSys(e.target.checked)}
          />
          含 System
        </label>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <a
          href={`/api/rlhf/export?${query}&file_format=jsonl&download=1`}
          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white"
        >
          <Download className="w-3.5 h-3.5" /> 下载 .jsonl
        </a>
        <a
          href={`/api/rlhf/export?${query}&file_format=parquet&download=1`}
          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
        >
          <Download className="w-3.5 h-3.5" /> 下载 .parquet
        </a>

        <div className="ml-auto flex items-center gap-1.5">
          <input
            value={snapName}
            onChange={(e) => setSnapName(e.target.value)}
            placeholder="快照名 (如 v1.0-dpo)"
            className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200 w-36"
          />
          <button
            onClick={freezeSnapshot}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-purple-600 hover:bg-purple-500 text-xs font-semibold text-white"
          >
            <Camera className="w-3.5 h-3.5" /> 冻结快照
          </button>
        </div>
      </div>

      {preview && (
        <div className="space-y-2">
          <div className="rounded-xl bg-cyan-950/20 border border-cyan-500/30 p-3 space-y-2">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="text-xs font-semibold text-cyan-200">
                DeepSeek → Qwen3.8-27B 一键蒸馏包（含 SFT + DPO + LLaMA-Factory YAML）
              </span>
              <div className="flex items-center gap-1.5">
                <input
                  value={bundleName}
                  onChange={(e) => setBundleName(e.target.value)}
                  className="px-2.5 py-1 rounded-lg bg-[#070b15] border border-white/10 text-xs text-slate-200 w-40"
                />
                <button
                  onClick={async () => {
                    try {
                      const res = await fetch("/api/rlhf/distill/export-bundle", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                          bundle_name: bundleName.trim() || "qwen3_8_27b_distill_v1",
                          min_margin: Number(minMargin),
                          include_think: true,
                        }),
                      });
                      if (!res.ok) throw new Error(await res.text());
                      const d = await res.json();
                      setBundleResult(
                        `已导出至 ${d.output_dir} (SFT train=${d.manifest.counts.train_sft}, DPO train=${d.manifest.counts.train_dpo})`
                      );
                      onToast("Qwen3.8-27B 蒸馏包导出成功");
                    } catch (e: unknown) {
                      onToast(`导出失败: ${e instanceof Error ? e.message : String(e)}`, true);
                    }
                  }}
                  className="px-3 py-1 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white"
                >
                  生成 Qwen3.8-27B 蒸馏包
                </button>
              </div>
            </div>
            {bundleResult && <div className="text-[11.5px] font-mono text-emerald-300">{bundleResult}</div>}
          </div>
          <div className="text-xs font-mono text-slate-400">
            可导出样本: <b className="text-white">{preview.count}</b> · SHA256:{" "}
            {preview.dataset_sha256}
          </div>
          <details>
            <summary className="cursor-pointer text-xs text-indigo-300">
              查看 LLaMA-Factory dataset_info.json 配置
            </summary>
            <pre className="mt-1.5 rounded-xl bg-[#040710] border border-white/10 p-3 text-[11px] font-mono text-cyan-200 overflow-x-auto">
              {JSON.stringify(preview.llamafactory_dataset_info, null, 2)}
            </pre>
          </details>
          <pre className="rounded-xl bg-[#040710] border border-white/10 p-3 text-[11.5px] font-mono text-slate-300 max-h-64 overflow-auto whitespace-pre-wrap">
            {preview.jsonl || "(暂无符合筛选条件的已标注数据)"}
          </pre>
        </div>
      )}
    </ModalWrapper>
  );
}
