"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Sparkles } from "lucide-react";
import type {
  DatasetSnapshot,
  IAAReport,
  PlatformMeta,
  PlatformStats,
  Preference,
  QAReport,
  RLHFAnnotation,
  RLHFTask,
  VerifierResult,
} from "@/lib/types";
import { TopNav } from "@/components/TopNav";
import { TaskSidebar } from "@/components/TaskSidebar";
import { AnnotateWorkspace } from "@/components/AnnotateWorkspace";
import { AnalyticsDashboard } from "@/components/AnalyticsDashboard";
import { ExportModal, ImportModal, RolloutModal } from "@/components/Modals";

export default function AlignmentStudioPage() {
  const [meta, setMeta] = useState<PlatformMeta | null>(null);
  const [tasks, setTasks] = useState<RLHFTask[]>([]);
  const [total, setTotal] = useState(0);
  const [currentTaskId, setCurrentTaskId] = useState<string | null>(null);
  const [currentDetail, setCurrentDetail] = useState<{
    task: RLHFTask;
    annotations: RLHFAnnotation[];
  } | null>(null);
  const [verifier, setVerifier] = useState<{ A: VerifierResult; B: VerifierResult } | null>(null);

  // Filters & UI modes
  const [annotator, setAnnotator] = useState("security-auditor");
  const [blindMode, setBlindMode] = useState(true);
  const [diffMode, setDiffMode] = useState(false);
  const [viewMode, setViewMode] = useState<"annotate" | "stats">("annotate");
  const [statusFilter, setStatusFilter] = useState("pending");
  const [typeFilter, setTypeFilter] = useState("all");
  const [ruleFilter, setRuleFilter] = useState("all");
  const [search, setSearch] = useState("");

  // Annotation form state
  const [preference, setPreference] = useState<Preference | null>(null);
  const [manualScored, setManualScored] = useState(false);
  const [dimensions, setDimensions] = useState<Record<"A" | "B", Record<string, number>>>({
    A: {},
    B: {},
  });
  const [margin, setMargin] = useState(2);
  const [verifiedRuleId, setVerifiedRuleId] = useState("SEC-LOGIC-003");
  const [hallucinationFlag, setHallucinationFlag] = useState(false);
  const [goldOverride, setGoldOverride] = useState("");
  const [critique, setCritique] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [skillRunning, setSkillRunning] = useState<string | null>(null);
  const [skillResult, setSkillResult] = useState<{
    tool_name: string;
    source: string;
    result: unknown;
  } | null>(null);

  // Analytics & Modals
  const [stats, setStats] = useState<PlatformStats | null>(null);
  const [qa, setQa] = useState<QAReport | null>(null);
  const [iaa, setIaa] = useState<IAAReport | null>(null);
  const [snapshots, setSnapshots] = useState<DatasetSnapshot[]>([]);
  const [rolloutOpen, setRolloutOpen] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [toast, setToast] = useState<{ msg: string; err: boolean } | null>(null);

  const showToast = useCallback((msg: string, err = false) => {
    setToast({ msg, err });
    setTimeout(() => setToast(null), 3500);
  }, []);

  const defaultDims = useCallback(
    (val = 3) => {
      const obj: Record<string, number> = {};
      for (const d of meta?.reward_dimensions || []) obj[d.key] = val;
      return obj;
    },
    [meta]
  );

  const loadTasks = useCallback(
    async (selectFirst = false) => {
      const params = new URLSearchParams();
      if (statusFilter !== "all") params.set("status", statusFilter);
      if (typeFilter !== "all") params.set("task_type", typeFilter);
      if (ruleFilter !== "all") params.set("rule_id", ruleFilter);
      if (search.trim()) params.set("search", search.trim());

      const res = await fetch(`/api/rlhf/tasks?${params.toString()}`);
      const data = await res.json();
      const list: RLHFTask[] = data.tasks || [];
      setTasks(list);
      setTotal(data.total || 0);
      if (list.length === 0) {
        setCurrentTaskId(null);
        setCurrentDetail(null);
      } else if (selectFirst || !list.some((t) => t.task_id === currentTaskId)) {
        setCurrentTaskId(list[0].task_id);
      }
    },
    [statusFilter, typeFilter, ruleFilter, search, currentTaskId]
  );

  const loadAnalytics = useCallback(async () => {
    const [s, q, i, sn] = await Promise.all([
      fetch("/api/rlhf/stats").then((r) => r.json()),
      fetch("/api/rlhf/qa").then((r) => r.json()),
      fetch("/api/rlhf/iaa").then((r) => r.json()),
      fetch("/api/rlhf/snapshots").then((r) => r.json()),
    ]);
    setStats(s);
    setQa(q);
    setIaa(i);
    setSnapshots(sn.snapshots || []);
  }, []);

  useEffect(() => {
    fetch("/api/rlhf/meta")
      .then((r) => r.json())
      .then((m: PlatformMeta) => setMeta(m))
      .catch((e) => showToast(`连接后端失败: ${e.message}`, true));
  }, [showToast]);

  useEffect(() => {
    if (meta) loadTasks(true);
  }, [meta, statusFilter, typeFilter, ruleFilter, search]);

  useEffect(() => {
    if (!currentTaskId || !meta) return;
    setVerifier(null);
    setSkillResult(null);
    fetch(`/api/rlhf/tasks/${encodeURIComponent(currentTaskId)}`)
      .then((r) => r.json())
      .then((detail) => {
        setCurrentDetail(detail);
        const latest: RLHFAnnotation | undefined = detail.annotations?.[0];
        if (latest) {
          setPreference(latest.preference);
          setManualScored(true);
          setMargin(latest.margin || 2);
          setVerifiedRuleId(latest.verified_rule_id || detail.task.rule_id);
          setHallucinationFlag(Boolean(latest.hallucination_flag));
          setGoldOverride(latest.gold_override || "");
          setCritique(latest.critique || "");
          setDimensions({
            A: { ...defaultDims(3), ...(latest.dimensions?.A || {}) },
            B: { ...defaultDims(3), ...(latest.dimensions?.B || {}) },
          });
        } else {
          setPreference(null);
          setManualScored(false);
          setMargin(2);
          setVerifiedRuleId(detail.task.rule_id);
          setHallucinationFlag(false);
          setGoldOverride("");
          setCritique("");
          setDimensions({ A: defaultDims(3), B: defaultDims(3) });
        }
      });

    fetch(`/api/rlhf/tasks/${encodeURIComponent(currentTaskId)}/verify`, { method: "POST" })
      .then((r) => r.json())
      .then((v) => setVerifier(v))
      .catch(() => {});
  }, [currentTaskId, meta, defaultDims]);

  const handleSelectPreference = useCallback(
    (pref: Preference) => {
      setPreference(pref);
      if (!manualScored) {
        if (pref === "A_BETTER") setDimensions({ A: defaultDims(4), B: defaultDims(2) });
        else if (pref === "B_BETTER") setDimensions({ A: defaultDims(2), B: defaultDims(4) });
        else if (pref === "TIE_BOTH_GOOD") setDimensions({ A: defaultDims(4), B: defaultDims(4) });
        else if (pref === "BOTH_BAD") setDimensions({ A: defaultDims(1), B: defaultDims(1) });
      }
    },
    [manualScored, defaultDims]
  );

  const handleSubmit = useCallback(async () => {
    if (!currentTaskId) return;
    if (!preference) {
      showToast("请先选择偏好裁决（快捷键 1 / 2 / 3 / 4）", true);
      return;
    }
    const avg = (side: "A" | "B") => {
      const vals = Object.values(dimensions[side]);
      return vals.length ? Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(2)) : 3.0;
    };
    setSubmitting(true);
    try {
      const res = await fetch(`/api/rlhf/tasks/${encodeURIComponent(currentTaskId)}/annotate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          annotator: annotator.trim() || "security-auditor",
          mode: "dpo_rlhf",
          preference,
          margin,
          gold_override: goldOverride,
          reward_a: avg("A"),
          reward_b: avg("B"),
          dimensions,
          verified_rule_id: verifiedRuleId,
          critique,
          hallucination_flag: hallucinationFlag,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      showToast(`已保存 (SHA256: ${data.record_sha256.slice(0, 12)}...)`);
      await loadTasks(true);
    } catch (e: unknown) {
      showToast(`提交失败: ${e instanceof Error ? e.message : String(e)}`, true);
    } finally {
      setSubmitting(false);
    }
  }, [
    currentTaskId,
    preference,
    dimensions,
    annotator,
    margin,
    goldOverride,
    verifiedRuleId,
    critique,
    hallucinationFlag,
    showToast,
    loadTasks,
  ]);

  const navigate = useCallback(
    (delta: number) => {
      if (!tasks.length) return;
      const idx = tasks.findIndex((t) => t.task_id === currentTaskId);
      const next = Math.max(0, Math.min(tasks.length - 1, idx + delta));
      if (next !== idx) setCurrentTaskId(tasks[next].task_id);
    },
    [tasks, currentTaskId]
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = document.activeElement?.tagName;
      if (e.ctrlKey && e.key === "Enter") {
        e.preventDefault();
        handleSubmit();
        return;
      }
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "1") handleSelectPreference("A_BETTER");
      else if (e.key === "2") handleSelectPreference("B_BETTER");
      else if (e.key === "3") handleSelectPreference("TIE_BOTH_GOOD");
      else if (e.key === "4") handleSelectPreference("BOTH_BAD");
      else if (e.key === "j" || e.key === "J") navigate(1);
      else if (e.key === "k" || e.key === "K") navigate(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [handleSubmit, handleSelectPreference, navigate]);

  const importSeeds = async () => {
    try {
      const res = await fetch("/api/rlhf/import/project-seeds", { method: "POST" });
      const d = await res.json();
      showToast(`已导入 ${d.inserted} 条项目种子任务（跳过 ${d.skipped} 条）`);
      await loadTasks(true);
    } catch (e: unknown) {
      showToast(`导入失败: ${e instanceof Error ? e.message : String(e)}`, true);
    }
  };

  const taskIdx = tasks.findIndex((t) => t.task_id === currentTaskId);
  const annotatedInQueue = tasks.filter((t) => t.status === "annotated").length;

  return (
    <div className="min-h-screen flex flex-col bg-[#050811]">
      <TopNav
        dbBackend={meta?.database?.backend || "connecting"}
        annotator={annotator}
        onAnnotatorChange={setAnnotator}
        blindMode={blindMode}
        onToggleBlind={() => setBlindMode((v) => !v)}
        viewMode={viewMode}
        onToggleView={() => {
          const next = viewMode === "annotate" ? "stats" : "annotate";
          setViewMode(next);
          if (next === "stats") loadAnalytics();
        }}
        onImportSeeds={importSeeds}
        onOpenRollout={() => setRolloutOpen(true)}
        onOpenImport={() => setImportOpen(true)}
        onOpenExport={() => setExportOpen(true)}
      />

      <div className="flex-1 flex flex-col lg:flex-row overflow-hidden lg:h-[calc(100vh-57px)]">
        <TaskSidebar
          meta={meta}
          tasks={tasks}
          total={total}
          currentTaskId={currentTaskId}
          statusFilter={statusFilter}
          typeFilter={typeFilter}
          ruleFilter={ruleFilter}
          search={search}
          onStatusChange={setStatusFilter}
          onTypeChange={setTypeFilter}
          onRuleChange={setRuleFilter}
          onSearchChange={setSearch}
          onSelectTask={setCurrentTaskId}
        />

        <main className="flex-1 overflow-y-auto p-5 bg-[radial-gradient(ellipse_at_top,_rgba(79,70,229,0.08),transparent_55%)]">
          {viewMode === "stats" ? (
            <AnalyticsDashboard
              meta={meta}
              stats={stats}
              qa={qa}
              iaa={iaa}
              snapshots={snapshots}
            />
          ) : currentDetail && meta ? (
            <AnnotateWorkspace
              meta={meta}
              task={currentDetail.task}
              annotations={currentDetail.annotations}
              taskIndex={Math.max(0, taskIdx)}
              totalInQueue={tasks.length}
              annotatedInQueue={annotatedInQueue}
              blindMode={blindMode}
              diffMode={diffMode}
              onToggleDiff={() => setDiffMode((v) => !v)}
              onPrev={() => navigate(-1)}
              onNext={() => navigate(1)}
              verifier={verifier}
              preference={preference}
              onSelectPreference={handleSelectPreference}
              dimensions={dimensions}
              onSetDimension={(side, key, val) => {
                setManualScored(true);
                setDimensions((prev) => ({
                  ...prev,
                  [side]: { ...prev[side], [key]: val },
                }));
              }}
              onApplyPreset={(side, val) => {
                setManualScored(true);
                setDimensions((prev) => ({ ...prev, [side]: defaultDims(val) }));
              }}
              margin={margin}
              onMarginChange={setMargin}
              verifiedRuleId={verifiedRuleId}
              onRuleChange={setVerifiedRuleId}
              hallucinationFlag={hallucinationFlag}
              onHallucinationChange={setHallucinationFlag}
              goldOverride={goldOverride}
              onGoldChange={setGoldOverride}
              critique={critique}
              onCritiqueChange={setCritique}
              onSubmit={handleSubmit}
              submitting={submitting}
              skillRunning={skillRunning}
              skillResult={skillResult}
              onRunSkill={async (toolName) => {
                if (!currentTaskId) return;
                setSkillRunning(toolName);
                try {
                  const res = await fetch("/api/rlhf/tools/execute", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                      task_id: currentTaskId,
                      tool_name: toolName,
                      attach_to_trajectory: true,
                    }),
                  });
                  if (!res.ok) throw new Error(await res.text());
                  const d = await res.json();
                  setSkillResult(d);
                  showToast(`已调用 ${toolName} (${d.source}) 并写入多轮轨迹`);
                } catch (e: unknown) {
                  showToast(`Skill 调用失败: ${e instanceof Error ? e.message : String(e)}`, true);
                } finally {
                  setSkillRunning(null);
                }
              }}
            />
          ) : (
            <div className="rounded-2xl bg-[#0b1120]/80 border border-white/10 p-12 text-center max-w-xl mx-auto mt-12 space-y-4">
              <Sparkles className="w-10 h-10 text-indigo-400 mx-auto" />
              <h2 className="text-lg font-semibold text-white">当前队列暂无待标注任务</h2>
              <p className="text-sm text-slate-400">
                点击下方按钮一键导入 BlackBoxAnalyze 专属审计、MCTS 补丁、WAF 载荷与双脑轨迹种子数据。
              </p>
              <button
                onClick={importSeeds}
                className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20"
              >
                一键导入项目种子数据
              </button>
            </div>
          )}
        </main>
      </div>

      <RolloutModal
        open={rolloutOpen}
        meta={meta}
        onClose={() => setRolloutOpen(false)}
        onCreated={() => loadTasks(true)}
        onToast={showToast}
      />
      <ImportModal
        open={importOpen}
        meta={meta}
        onClose={() => setImportOpen(false)}
        onCreated={() => loadTasks(true)}
        onToast={showToast}
      />
      <ExportModal
        open={exportOpen}
        meta={meta}
        onClose={() => setExportOpen(false)}
        onSnapshotCreated={loadAnalytics}
        onToast={showToast}
      />

      {toast && (
        <div
          className={`fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-xl border text-xs font-medium shadow-xl backdrop-blur-md ${
            toast.err
              ? "bg-rose-950/90 border-rose-400/50 text-rose-100"
              : "bg-emerald-950/90 border-emerald-400/50 text-emerald-100"
          }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
}
