"use client";

import React from "react";
import {
  BarChart3,
  Database,
  Download,
  Eye,
  EyeOff,
  Plus,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";

interface TopNavProps {
  dbBackend: string;
  annotator: string;
  onAnnotatorChange: (v: string) => void;
  blindMode: boolean;
  onToggleBlind: () => void;
  viewMode: "annotate" | "stats";
  onToggleView: () => void;
  onImportSeeds: () => void;
  onOpenRollout: () => void;
  onOpenImport: () => void;
  onOpenExport: () => void;
}

export function TopNav({
  dbBackend,
  annotator,
  onAnnotatorChange,
  blindMode,
  onToggleBlind,
  viewMode,
  onToggleView,
  onImportSeeds,
  onOpenRollout,
  onOpenImport,
  onOpenExport,
}: TopNavProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-[#070b16]/85 backdrop-blur-xl px-5 py-2.5 flex items-center justify-between gap-3 flex-wrap">
      <div className="flex items-center gap-3">
        <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-indigo-500 via-blue-500 to-cyan-400 flex items-center justify-center shadow-lg shadow-indigo-500/25">
          <ShieldCheck className="w-4.5 h-4.5 text-white" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-[15px] font-semibold tracking-tight text-white">
              BlackBoxAnalyze Alignment Studio
            </h1>
            <span className="px-2 py-0.5 text-[11px] font-mono rounded-full bg-indigo-500/15 border border-indigo-400/30 text-indigo-300">
              DPO · RLHF · RLVR
            </span>
            <span
              className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-mono rounded-full bg-emerald-500/10 border border-emerald-400/30 text-emerald-300"
              title="Active LLM Dataset Database Backend"
            >
              <Database className="w-3 h-3" />
              {dbBackend.toUpperCase()}
            </span>
          </div>
        </div>
      </div>

      <div className="flex items-center gap-2 flex-wrap">
        <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/5 border border-white/10 text-xs">
          <span className="text-slate-400">标注员</span>
          <input
            value={annotator}
            onChange={(e) => onAnnotatorChange(e.target.value)}
            className="bg-transparent text-slate-100 outline-none w-28 font-mono text-xs"
          />
        </div>

        <button
          onClick={onToggleBlind}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
            blindMode
              ? "bg-indigo-500/20 border-indigo-400/40 text-indigo-200"
              : "bg-white/5 border-white/10 text-slate-300 hover:border-white/25"
          }`}
        >
          {blindMode ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
          盲测 {blindMode ? "开" : "关"}
        </button>

        <button
          onClick={onImportSeeds}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white/5 border border-white/10 text-slate-200 hover:border-white/25 hover:bg-white/10 transition"
        >
          <Sparkles className="w-3.5 h-3.5 text-amber-400" />
          导入种子
        </button>

        <button
          onClick={onOpenRollout}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white/5 border border-white/10 text-slate-200 hover:border-cyan-400/40 hover:bg-cyan-500/10 transition"
        >
          <Zap className="w-3.5 h-3.5 text-cyan-400" />
          在线采样
        </button>

        <button
          onClick={onOpenImport}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white/5 border border-white/10 text-slate-200 hover:border-white/25 transition"
        >
          <Plus className="w-3.5 h-3.5" />
          新建
        </button>

        <button
          onClick={onOpenExport}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white/5 border border-white/10 text-slate-200 hover:border-emerald-400/40 hover:bg-emerald-500/10 transition"
        >
          <Download className="w-3.5 h-3.5 text-emerald-400" />
          导出 / 快照
        </button>

        <button
          onClick={onToggleView}
          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 text-white shadow-md shadow-indigo-500/20 transition"
        >
          <BarChart3 className="w-3.5 h-3.5" />
          {viewMode === "annotate" ? "看板 & QA" : "返回标注"}
        </button>
      </div>
    </header>
  );
}
