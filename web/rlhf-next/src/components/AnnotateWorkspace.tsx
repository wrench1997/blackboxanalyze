"use client";

import React from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Cpu,
  GitCompare,
  Send,
  Wrench,
  XCircle,
} from "lucide-react";
import type {
  PlatformMeta,
  Preference,
  RLHFAnnotation,
  RLHFTask,
  VerifierResult,
} from "@/lib/types";
import { MarkdownCodeView } from "./MarkdownCodeView";

interface AnnotateWorkspaceProps {
  meta: PlatformMeta;
  task: RLHFTask;
  annotations: RLHFAnnotation[];
  taskIndex: number;
  totalInQueue: number;
  annotatedInQueue: number;
  blindMode: boolean;
  diffMode: boolean;
  onToggleDiff: () => void;
  onPrev: () => void;
  onNext: () => void;
  verifier: { A: VerifierResult; B: VerifierResult } | null;
  preference: Preference | null;
  onSelectPreference: (p: Preference) => void;
  dimensions: Record<"A" | "B", Record<string, number>>;
  onSetDimension: (side: "A" | "B", key: string, val: number) => void;
  onApplyPreset: (side: "A" | "B", val: number) => void;
  margin: number;
  onMarginChange: (m: number) => void;
  verifiedRuleId: string;
  onRuleChange: (r: string) => void;
  hallucinationFlag: boolean;
  onHallucinationChange: (v: boolean) => void;
  goldOverride: string;
  onGoldChange: (v: string) => void;
  critique: string;
  onCritiqueChange: (v: string) => void;
  onSubmit: () => void;
  submitting: boolean;
  onRunSkill: (toolName: string) => void;
  skillRunning: string | null;
  skillResult: { tool_name: string; source: string; result: unknown } | null;
}

function avgScore(scores: Record<string, number>): string {
  const vals = Object.values(scores);
  if (!vals.length) return "3.00";
  return (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(2);
}

function pillColor(v: number, active: boolean): string {
  if (!active) {
    return "bg-white/[0.03] border-white/10 text-slate-400 hover:border-indigo-400/50 hover:text-slate-100";
  }
  if (v <= 2) return "bg-rose-500/25 border-rose-400 text-rose-200 shadow-sm shadow-rose-500/20";
  if (v === 3) return "bg-amber-500/25 border-amber-400 text-amber-200 shadow-sm shadow-amber-500/20";
  return "bg-emerald-500/25 border-emerald-400 text-emerald-200 shadow-sm shadow-emerald-500/20";
}

export function AnnotateWorkspace({
  meta,
  task,
  annotations,
  taskIndex,
  totalInQueue,
  annotatedInQueue,
  blindMode,
  diffMode,
  onToggleDiff,
  onPrev,
  onNext,
  verifier,
  preference,
  onSelectPreference,
  dimensions,
  onSetDimension,
  onApplyPreset,
  margin,
  onMarginChange,
  verifiedRuleId,
  onRuleChange,
  hallucinationFlag,
  onHallucinationChange,
  goldOverride,
  onGoldChange,
  critique,
  onCritiqueChange,
  onSubmit,
  submitting,
  onRunSkill,
  skillRunning,
  skillResult,
}: AnnotateWorkspaceProps) {
  const pct = totalInQueue ? Math.round((annotatedInQueue / totalInQueue) * 100) : 0;
  const typeLabel = meta.task_types[task.task_type]?.label || task.task_type;
  const latestAnn = annotations[0];

  const renderCard = (side: "A" | "B") => {
    const isChosen =
      (side === "A" && preference === "A_BETTER") || (side === "B" && preference === "B_BETTER");
    const isRejected =
      (side === "A" && preference === "B_BETTER") || (side === "B" && preference === "A_BETTER");
    const modelName = side === "A" ? task.model_a : task.model_b;
    const bodyText = side === "A" ? task.response_a : task.response_b;
    const otherText = side === "A" ? task.response_b : task.response_a;
    const ver = verifier?.[side];

    return (
      <div
        className={`rounded-2xl border backdrop-blur-md p-4 flex flex-col gap-3 transition-all ${
          isChosen
            ? "bg-emerald-950/20 border-emerald-400/70 shadow-lg shadow-emerald-500/10"
            : isRejected
            ? "bg-[#0b101d]/80 border-rose-500/35 opacity-85"
            : "bg-[#0b1120]/90 border-white/10"
        }`}
      >
        <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-white/10">
          <div className="flex items-center gap-2">
            <span className="text-sm font-semibold text-white">候选输出 {side}</span>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-white/5 border border-white/10 text-slate-300">
              {blindMode ? "盲测隐藏" : modelName}
            </span>
          </div>
          <div className="flex items-center gap-2.5">
            <span className="text-xs text-slate-400">
              均分 <b className="text-slate-100 font-mono">{avgScore(dimensions[side] || {})}</b>/5
            </span>
            <button
              onClick={() => onSelectPreference(side === "A" ? "A_BETTER" : "B_BETTER")}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition ${
                isChosen
                  ? "bg-emerald-500 text-white shadow-md shadow-emerald-500/25"
                  : "bg-indigo-600/90 hover:bg-indigo-500 text-white"
              }`}
            >
              选 {side} ({side === "A" ? "1" : "2"})
            </button>
          </div>
        </div>

        {/* Auto RLVR Verifier Pills */}
        {ver && (
          <div className="flex flex-wrap gap-1.5">
            {ver.checks.map((c, idx) => (
              <span
                key={idx}
                title={c.detail}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-mono border ${
                  c.passed
                    ? "bg-emerald-500/10 border-emerald-400/30 text-emerald-300"
                    : "bg-rose-500/10 border-rose-400/30 text-rose-300"
                }`}
              >
                {c.passed ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                {c.name}
              </span>
            ))}
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-white/5 border border-white/10 text-slate-400">
              ~{ver.estimated_tokens} tok
            </span>
          </div>
        )}

        {/* Markdown / Diff Body */}
        <div className="rounded-xl bg-[#060a14] border border-white/5 p-3.5 min-h-[160px] max-h-[360px] overflow-y-auto">
          <MarkdownCodeView
            text={bodyText}
            diffOtherText={otherText}
            diffSide={side}
            diffMode={diffMode}
          />
        </div>

        {/* 1-Click Presets */}
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="text-[11px] text-slate-400 mr-1">一键打分:</span>
          {[5, 4, 3, 1].map((preset) => (
            <button
              key={preset}
              onClick={() => onApplyPreset(side, preset)}
              className="px-2 py-0.5 rounded-md text-[11px] bg-white/5 border border-white/10 text-slate-300 hover:border-indigo-400/50 hover:text-white transition"
            >
              全 {preset} 分
            </button>
          ))}
        </div>

        {/* 1-5 Segmented Pill Rubrics */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 bg-white/[0.02] border border-white/5 rounded-xl p-2.5">
          {meta.reward_dimensions.map((d) => {
            const cur = dimensions[side]?.[d.key] ?? 3;
            return (
              <div key={d.key} title={d.desc} className="space-y-1">
                <div className="flex items-center justify-between text-[11.5px]">
                  <span className="text-slate-300 truncate">{d.label}</span>
                  <span className="font-mono font-semibold text-white">{cur}</span>
                </div>
                <div className="grid grid-cols-5 gap-1">
                  {[1, 2, 3, 4, 5].map((v) => (
                    <button
                      key={v}
                      onClick={() => onSetDimension(side, d.key, v)}
                      className={`py-1 rounded-md border text-xs font-semibold transition ${pillColor(
                        v,
                        cur === v
                      )}`}
                    >
                      {v}
                    </button>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  return (
    <div className="space-y-4 pb-12">
      {/* Progress & Navigation Bar */}
      <div className="rounded-xl bg-[#0b1120]/90 border border-white/10 px-4 py-2.5 flex items-center gap-3 flex-wrap">
        <span className="text-xs font-mono text-slate-300 whitespace-nowrap">
          第 {taskIndex + 1}/{totalInQueue} 条 · 已标 {annotatedInQueue} ({pct}%)
        </span>
        <div className="flex-1 min-w-[120px] h-2 rounded-full bg-[#050811] border border-white/10 overflow-hidden">
          <div
            className="h-full bg-gradient-to-r from-indigo-500 via-cyan-400 to-emerald-400 transition-all duration-300"
            style={{ width: `${pct}%` }}
          />
        </div>
        <div className="flex items-center gap-1.5">
          <button
            onClick={onToggleDiff}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs border transition ${
              diffMode
                ? "bg-cyan-500/20 border-cyan-400/50 text-cyan-200"
                : "bg-white/5 border-white/10 text-slate-300 hover:border-white/25"
            }`}
          >
            <GitCompare className="w-3.5 h-3.5" />
            高亮差异
          </button>
          <button
            onClick={onPrev}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-white/5 border border-white/10 text-slate-300 hover:border-white/25"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> 上一条
          </button>
          <button
            onClick={onNext}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-white/5 border border-white/10 text-slate-300 hover:border-white/25"
          >
            跳过 <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Prompt & Code Context Card */}
      <div className="rounded-2xl bg-[#0b1120]/90 border border-white/10 p-4 space-y-3">
        <div className="flex items-center gap-2 flex-wrap">
          <span
            className={`px-2 py-0.5 rounded-full text-[11px] font-mono border ${
              task.status === "annotated"
                ? "bg-emerald-500/10 border-emerald-400/40 text-emerald-300"
                : "bg-amber-500/10 border-amber-400/40 text-amber-300"
            }`}
          >
            {task.status === "annotated" ? "已标注" : "待标注"}
          </span>
          <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-indigo-500/15 border border-indigo-400/30 text-indigo-300">
            {typeLabel}
          </span>
          <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-purple-500/15 border border-purple-400/30 text-purple-300">
            {task.rule_id}
          </span>
          <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-white/5 border border-white/10 text-slate-300">
            {task.language} · {task.split}
          </span>
          <span className="text-xs text-slate-500 ml-auto font-mono truncate max-w-xs">
            {task.source_origin}
          </span>
        </div>

        <h2 className="text-base font-semibold text-white">{task.title}</h2>
        <div className="rounded-xl bg-indigo-950/25 border-l-2 border-indigo-400 px-3.5 py-2.5 text-sm text-slate-200 whitespace-pre-wrap">
          {task.prompt}
        </div>

        {task.context_code && (
          <div className="rounded-xl bg-[#040710] border border-white/10 py-2 overflow-x-auto font-mono text-[12px]">
            {task.context_code.split("\n").map((line, i) => (
              <div key={i} className="flex px-3 hover:bg-white/[0.03]">
                <span className="w-8 shrink-0 text-right pr-3 text-slate-600 select-none">
                  {i + 1}
                </span>
                <span className="text-slate-200 whitespace-pre">{line}</span>
              </div>
            ))}
          </div>
        )}

        {task.cpg_evidence && Object.keys(task.cpg_evidence).length > 0 && (
          <details className="group">
            <summary className="cursor-pointer text-xs text-cyan-300 hover:text-cyan-200 select-none">
              展开 Tree-sitter UCPG / 形式化证据上下文
            </summary>
            <pre className="mt-2 rounded-xl bg-[#050a14] border border-dashed border-cyan-500/30 p-3 font-mono text-[11.5px] text-cyan-200 overflow-x-auto">
              {JSON.stringify(task.cpg_evidence, null, 2)}
            </pre>
          </details>
        )}

        {/* BlackBoxAnalyze Tools & Skills Bar */}
        <div className="pt-2 border-t border-white/10 space-y-2">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="inline-flex items-center gap-1 text-[11.5px] text-cyan-300 font-medium">
              <Wrench className="w-3.5 h-3.5" /> 调用项目 Skill / 工具 (记录轨迹供 Qwen3-8B 学习):
            </span>
            {[
              ["deep_cpg_symbolic_audit", "UCPG 形式化审计"],
              ["mcts_ast_remediate", "MCTS AST 补丁"],
              ["adaptive_probe_mutate", "WAF 载荷变异"],
              ["cross_file_taint_tracer", "跨文件污点追踪"],
            ].map(([name, label]) => (
              <button
                key={name}
                disabled={skillRunning !== null}
                onClick={() => onRunSkill(name)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11.5px] bg-cyan-500/10 border border-cyan-400/30 text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-50 transition"
              >
                <Cpu className="w-3 h-3" />
                {skillRunning === name ? "执行中..." : label}
              </button>
            ))}
          </div>
          {skillResult && (
            <div className="rounded-xl bg-[#040812] border border-cyan-500/30 p-2.5 space-y-1.5">
              <div className="flex items-center justify-between text-[11px] font-mono text-cyan-300">
                <span>
                  Skill: <b>{skillResult.tool_name}</b> · 来源: {skillResult.source} (已写入多轮轨迹)
                </span>
                <button
                  onClick={() =>
                    onGoldChange(
                      `[Skill ${skillResult.tool_name} 实证]\n` +
                        JSON.stringify(skillResult.result, null, 2)
                    )
                  }
                  className="px-2 py-0.5 rounded bg-emerald-600/80 hover:bg-emerald-500 text-white text-[11px]"
                >
                  填入 Gold Chosen
                </button>
              </div>
              <pre className="text-[11px] font-mono text-slate-300 max-h-36 overflow-auto whitespace-pre-wrap">
                {JSON.stringify(skillResult.result, null, 2)}
              </pre>
            </div>
          )}
        </div>
      </div>

      {/* Side-by-Side A/B Comparison */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {renderCard("A")}
        {renderCard("B")}
      </div>

      {/* DPO Decision & Critique Panel */}
      <div className="rounded-2xl bg-[#0b1120]/95 border border-white/10 p-4 space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          {(
            [
              ["A_BETTER", "1 · A 更优 (Chosen=A)"],
              ["B_BETTER", "2 · B 更优 (Chosen=B)"],
              ["TIE_BOTH_GOOD", "3 · 平局都好"],
              ["BOTH_BAD", "4 · 都差 (建议重写 Gold)"],
            ] as [Preference, string][]
          ).map(([val, label]) => {
            const active = preference === val;
            return (
              <button
                key={val}
                onClick={() => onSelectPreference(val)}
                className={`px-3.5 py-2 rounded-xl text-xs font-semibold border transition ${
                  active
                    ? val === "BOTH_BAD"
                      ? "bg-rose-500/25 border-rose-400 text-rose-100"
                      : val === "TIE_BOTH_GOOD"
                      ? "bg-indigo-500/25 border-indigo-400 text-indigo-100"
                      : "bg-emerald-500/25 border-emerald-400 text-emerald-100"
                    : "bg-white/5 border-white/10 text-slate-300 hover:border-white/25"
                }`}
              >
                {label}
              </button>
            );
          })}

          <div className="ml-auto flex items-center gap-2 text-xs text-slate-400">
            <span>偏好强度</span>
            <select
              value={margin}
              onChange={(e) => onMarginChange(Number(e.target.value))}
              className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-slate-200 text-xs outline-none"
            >
              <option value={1}>1 - 轻微优势</option>
              <option value={2}>2 - 明显更优</option>
              <option value={3}>3 - 压倒性更优</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <label className="text-xs text-slate-300 space-y-1 block">
            <span>确认安全不变式编号</span>
            <select
              value={verifiedRuleId}
              onChange={(e) => onRuleChange(e.target.value)}
              className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/10 text-slate-200 text-xs outline-none"
            >
              {meta.invariants.map((inv) => (
                <option key={inv.id} value={inv.id}>
                  {inv.id} · {inv.name}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-2 text-xs text-slate-300 pt-5 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={hallucinationFlag}
              onChange={(e) => onHallucinationChange(e.target.checked)}
              className="rounded accent-rose-500"
            />
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
            <span>存在「幻觉 / 编造 AST 行号或不存在函数」</span>
          </label>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="space-y-1">
            <label className="text-[11.5px] text-slate-400">
              Gold Chosen 重写（可选，填则优先作为 DPO Chosen 与 SFT 目标）
            </label>
            <textarea
              rows={2}
              value={goldOverride}
              onChange={(e) => onGoldChange(e.target.value)}
              placeholder="若两个候选都有瑕疵，可直接写入标准答案..."
              className="w-full rounded-xl bg-[#070b15] border border-white/10 p-2.5 text-xs text-slate-200 placeholder:text-slate-600 outline-none focus:border-indigo-500/60"
            />
          </div>
          <div className="space-y-1">
            <label className="text-[11.5px] text-slate-400">
              审校批注 / Critique（用于 Reward Model 归因）
            </label>
            <textarea
              rows={2}
              value={critique}
              onChange={(e) => onCritiqueChange(e.target.value)}
              placeholder="简述 A/B 差异原因..."
              className="w-full rounded-xl bg-[#070b15] border border-white/10 p-2.5 text-xs text-slate-200 placeholder:text-slate-600 outline-none focus:border-indigo-500/60"
            />
          </div>
        </div>

        <div className="flex items-center justify-between gap-3 pt-1">
          <span className="text-xs text-slate-500 font-mono">
            {latestAnn
              ? `已存 ${annotations.length} 条记录 · SHA256: ${latestAnn.record_sha256.slice(0, 12)}...`
              : "快捷键: 1/2/3/4 选偏好 · Ctrl+Enter 提交并下一条"}
          </span>
          <button
            onClick={onSubmit}
            disabled={submitting}
            className="inline-flex items-center gap-2 px-5 py-2 rounded-xl text-xs font-semibold bg-gradient-to-r from-emerald-600 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-white shadow-lg shadow-emerald-500/20 disabled:opacity-50 transition"
          >
            <Send className="w-3.5 h-3.5" />
            {submitting ? "提交中..." : "提交标注并下一条 (Ctrl+Enter)"}
          </button>
        </div>
      </div>
    </div>
  );
}
