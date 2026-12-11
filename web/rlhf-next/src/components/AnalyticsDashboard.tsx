"use client";

import React from "react";
import { Award, CheckCircle2, Layers, ShieldAlert, TrendingUp } from "lucide-react";
import type {
  DatasetSnapshot,
  IAAReport,
  PlatformMeta,
  PlatformStats,
  QAReport,
} from "@/lib/types";

interface AnalyticsDashboardProps {
  meta: PlatformMeta | null;
  stats: PlatformStats | null;
  qa: QAReport | null;
  iaa: IAAReport | null;
  snapshots: DatasetSnapshot[];
}

export function AnalyticsDashboard({
  meta,
  stats,
  qa,
  iaa,
  snapshots,
}: AnalyticsDashboardProps) {
  if (!stats) {
    return (
      <div className="p-8 text-center text-sm text-slate-400">正在加载后训练数据看板...</div>
    );
  }

  return (
    <div className="space-y-5 pb-12">
      {/* Top KPI Cards */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        {[
          { label: "总标注任务", value: stats.total_tasks, icon: Layers, color: "text-indigo-400" },
          { label: "已完成标注", value: stats.annotated_tasks, icon: CheckCircle2, color: "text-emerald-400" },
          { label: "队列完成率", value: `${stats.completion_rate}%`, icon: TrendingUp, color: "text-cyan-400" },
          { label: "A / B 均分", value: `${stats.avg_reward_a} / ${stats.avg_reward_b}`, icon: Award, color: "text-amber-400" },
          { label: "幻觉拦截", value: stats.hallucination_reports, icon: ShieldAlert, color: "text-rose-400" },
        ].map((card, i) => (
          <div
            key={i}
            className="rounded-2xl bg-[#0b1120]/90 border border-white/10 p-4 flex flex-col justify-between"
          >
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>{card.label}</span>
              <card.icon className={`w-4 h-4 ${card.color}`} />
            </div>
            <div className="text-2xl font-bold text-white mt-2 font-mono">{card.value}</div>
          </div>
        ))}
      </div>

      {/* Leaderboard & Task Type */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-2xl bg-[#0b1120]/90 border border-white/10 p-4">
          <h3 className="text-sm font-semibold text-white mb-3">模型 DPO 胜率榜 (Leaderboard)</h3>
          <div className="space-y-2.5">
            {Object.entries(stats.model_leaderboard || {}).map(([model, rec]) => {
              const total = rec.wins + rec.losses + rec.ties;
              const rate = total ? Math.round((rec.wins / total) * 100) : 0;
              return (
                <div key={model} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono text-slate-200">{model}</span>
                    <span className="text-slate-400 font-mono">
                      {rec.wins}W / {rec.losses}L / {rec.ties}T · <b className="text-emerald-300">{rate}%</b>
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-indigo-500 to-emerald-400"
                      style={{ width: `${rate}%` }}
                    />
                  </div>
                </div>
              );
            })}
            {Object.keys(stats.model_leaderboard || {}).length === 0 && (
              <p className="text-xs text-slate-500">暂无对战标注数据</p>
            )}
          </div>
        </div>

        <div className="rounded-2xl bg-[#0b1120]/90 border border-white/10 p-4">
          <h3 className="text-sm font-semibold text-white mb-3">按项目任务类型分布</h3>
          <table className="w-full text-xs">
            <thead>
              <tr className="text-slate-400 border-b border-white/10">
                <th className="py-2 text-left font-medium">任务类型</th>
                <th className="py-2 text-right font-medium">总样本</th>
                <th className="py-2 text-right font-medium">已标注</th>
                <th className="py-2 text-right font-medium">完成率</th>
              </tr>
            </thead>
            <tbody>
              {stats.by_task_type.map((r) => {
                const label = meta?.task_types[r.task_type]?.label || r.task_type;
                const rate = r.total ? `${Math.round((r.annotated / r.total) * 100)}%` : "0%";
                return (
                  <tr key={r.task_type} className="border-b border-white/5 text-slate-200">
                    <td className="py-2">{label}</td>
                    <td className="py-2 text-right font-mono">{r.total}</td>
                    <td className="py-2 text-right font-mono">{r.annotated}</td>
                    <td className="py-2 text-right font-mono text-cyan-300">{rate}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Post-Training QA & IAA */}
      {qa && (
        <div className="rounded-2xl bg-[#0b1120]/90 border border-white/10 p-4 space-y-3">
          <h3 className="text-sm font-semibold text-white">后训练质检 &amp; 多人一致性 (Post-Training QA &amp; IAA)</h3>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <div className="rounded-xl bg-white/[0.03] border border-white/5 p-3">
              <div className="text-[11px] text-slate-400">Prompt / Chosen / Rej 均 Token</div>
              <div className="text-sm font-mono font-semibold text-white mt-1">
                {qa.avg_prompt_tokens} / {qa.avg_chosen_tokens} / {qa.avg_rejected_tokens}
              </div>
            </div>
            <div className="rounded-xl bg-white/[0.03] border border-white/5 p-3">
              <div className="text-[11px] text-slate-400">Chosen / Rejected 长度比</div>
              <div
                className={`text-sm font-mono font-semibold mt-1 ${
                  qa.length_bias_warning ? "text-amber-300" : "text-emerald-300"
                }`}
              >
                {qa.length_bias_ratio}x {qa.length_bias_warning ? "⚠️ 偏差偏大" : "✅ 健康"}
              </div>
            </div>
            <div className="rounded-xl bg-white/[0.03] border border-white/5 p-3">
              <div className="text-[11px] text-slate-400">超 {qa.max_seq_len} Token 样本</div>
              <div className="text-sm font-mono font-semibold text-white mt-1">
                {qa.over_max_seq_len_count}
              </div>
            </div>
            <div className="rounded-xl bg-white/[0.03] border border-white/5 p-3">
              <div className="text-[11px] text-slate-400">Train / Val / Holdout</div>
              <div className="text-sm font-mono font-semibold text-cyan-300 mt-1">
                {qa.split_counts?.train || 0} / {qa.split_counts?.val || 0} / {qa.split_counts?.holdout || 0}
              </div>
            </div>
            <div className="rounded-xl bg-white/[0.03] border border-white/5 p-3">
              <div className="text-[11px] text-slate-400">IAA Kappa / 一致率</div>
              <div className="text-sm font-mono font-semibold text-purple-300 mt-1">
                {iaa?.cohens_kappa ?? "-"} ({iaa?.raw_agreement ?? "-"}%)
              </div>
            </div>
          </div>
          {iaa && iaa.disagreements.length > 0 && (
            <div className="text-xs text-amber-300">
              ⚠️ 存在 {iaa.disagreements.length} 条多人标注分歧待仲裁:{" "}
              {iaa.disagreements.map((d) => d.task_id).join(", ")}
            </div>
          )}
        </div>
      )}

      {/* Dataset Snapshots */}
      <div className="rounded-2xl bg-[#0b1120]/90 border border-white/10 p-4">
        <h3 className="text-sm font-semibold text-white mb-3">
          不可变数据集版本快照 (Dataset Snapshots)
        </h3>
        {snapshots.length === 0 ? (
          <p className="text-xs text-slate-500">
            暂无冻结快照，可在「导出 / 快照」中一键冻结 SHA-256 不可变版本。
          </p>
        ) : (
          <div className="space-y-2">
            {snapshots.map((s) => (
              <div
                key={s.snapshot_id}
                className="flex items-center justify-between gap-3 rounded-xl bg-white/[0.03] border border-white/5 px-3 py-2 text-xs"
              >
                <div>
                  <span className="font-semibold text-white">{s.name}</span>
                  <span className="ml-2 font-mono text-indigo-300">{s.format}</span>
                  <span className="ml-2 font-mono text-slate-400">split={s.split}</span>
                </div>
                <div className="font-mono text-slate-400">
                  {s.record_count} 条 · SHA256: {s.dataset_sha256.slice(0, 12)}...
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
