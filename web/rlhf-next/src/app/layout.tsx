import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "BlackBoxAnalyze · RLHF & DPO Alignment Studio",
  description: "面向代码审计、MCTS 补丁合成与 WAF 载荷变异的 LLM 后训练标注与质检平台",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN" className="dark">
      <body className="min-h-screen bg-[#050811] text-slate-200 selection:bg-indigo-500/30 selection:text-indigo-200">
        {children}
      </body>
    </html>
  );
}
