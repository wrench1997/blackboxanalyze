"use client";

import React from "react";
import { Search } from "lucide-react";
import type { PlatformMeta, RLHFTask } from "@/lib/types";

interface TaskSidebarProps {
  meta: PlatformMeta | null;
  tasks: RLHFTask[];
  total: number;
  currentTaskId: string | null;
  statusFilter: string;
  typeFilter: string;
  ruleFilter: string;
  search: string;
  onStatusChange: (v: string) => void;
  onTypeChange: (v: string) => void;
  onRuleChange: (v: string) => void;
  onSearchChange: (v: string) => void;
  onSelectTask: (id: string) => void;
}

export function TaskSidebar({
  meta,
  tasks,
  total,
  currentTaskId,
  statusFilter,
  typeFilter,
  ruleFilter,
  search,
  onStatusChange,
  onTypeChange,
  onRuleChange,
  onSearchChange,
  onSelectTask,
}: TaskSidebarProps) {
  return (
    <aside className="w-full lg:w-[320px] shrink-0 border-r border-white/10 bg-[#070b15] flex flex-col h-full">
      <div className="p-3 border-b border-white/10 space-y-2">
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
          <input
            value={search}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="搜索标题、代码、Task ID..."
            className="w-full pl-8 pr-2.5 py-1.5 rounded-lg bg-white/5 border border-white/10 text-xs text-slate-200 placeholder:text-slate-500 outline-none focus:border-indigo-500/60"
          />
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <select
            value={statusFilter}
            onChange={(e) => onStatusChange(e.target.value)}
            className="px-2 py-1.5 rounded-lg bg-[#0d1323] border border-white/10 text-xs text-slate-200 outline-none"
          >
            <option value="all">全部状态</option>
            <option value="pending">待标注</option>
            <option value="annotated">已标注</option>
          </select>

          <select
            value={typeFilter}
            onChange={(e) => onTypeChange(e.target.value)}
            className="px-2 py-1.5 rounded-lg bg-[#0d1323] border border-white/10 text-xs text-slate-200 outline-none"
          >
            <option value="all">全部类型</option>
            {meta &&
              Object.entries(meta.task_types).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.label}
                </option>
              ))}
          </select>
        </div>

        <select
          value={ruleFilter}
          onChange={(e) => onRuleChange(e.target.value)}
          className="w-full px-2 py-1.5 rounded-lg bg-[#0d1323] border border-white/10 text-xs text-slate-200 outline-none"
        >
          <option value="all">全部 14 维安全不变式</option>
          {meta?.invariants.map((inv) => (
            <option key={inv.id} value={inv.id}>
              {inv.id} · {inv.name}
            </option>
          ))}
        </select>

        <div className="flex items-center justify-between text-[11px] text-slate-400 pt-0.5">
          <span>
            队列 <b className="text-slate-200">{tasks.length}</b> / 总计 {total}
          </span>
          <span className="font-mono">J/K 切换 · 1-4 快选</span>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
        {tasks.map((t) => {
          const active = t.task_id === currentTaskId;
          const typeLabel = meta?.task_types[t.task_type]?.label || t.task_type;
          return (
            <button
              key={t.task_id}
              onClick={() => onSelectTask(t.task_id)}
              className={`w-full text-left p-2.5 rounded-xl border transition ${
                active
                  ? "bg-indigo-500/15 border-indigo-400/50 shadow-sm shadow-indigo-500/10"
                  : "bg-white/[0.02] border-white/5 hover:border-white/15 hover:bg-white/[0.04]"
              }`}
            >
              <div className="flex items-center justify-between gap-1.5 mb-1">
                <span
                  className={`px-1.5 py-0.5 rounded-full text-[10px] font-mono border ${
                    t.status === "annotated"
                      ? "text-emerald-300 border-emerald-400/40 bg-emerald-500/10"
                      : "text-amber-300 border-amber-400/40 bg-amber-500/10"
                  }`}
                >
                  {t.status === "annotated" ? "已标注" : "待标注"}
                </span>
                <span className="px-1.5 py-0.5 rounded-full text-[10px] font-mono text-purple-300 border border-purple-400/30 bg-purple-500/10">
                  {t.rule_id}
                </span>
              </div>
              <div className="text-xs font-medium text-slate-100 line-clamp-2 leading-snug">
                {t.title}
              </div>
              <div className="text-[11px] text-slate-500 mt-1 truncate">{typeLabel}</div>
            </button>
          );
        })}
      </div>
    </aside>
  );
}
