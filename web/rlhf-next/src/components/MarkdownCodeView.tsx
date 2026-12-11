"use client";

import React from "react";

interface MarkdownCodeViewProps {
  text: string;
  diffOtherText?: string;
  diffSide?: "A" | "B";
  diffMode?: boolean;
}

export function MarkdownCodeView({ text, diffOtherText, diffSide, diffMode }: MarkdownCodeViewProps) {
  if (diffMode && diffOtherText !== undefined) {
    const lines = text.split("\n");
    const otherSet = new Set(diffOtherText.split("\n"));
    const uniqueClass =
      diffSide === "A"
        ? "bg-sky-500/10 border-l-2 border-sky-400 text-sky-100"
        : "bg-amber-500/10 border-l-2 border-amber-400 text-amber-100";

    return (
      <div className="font-mono text-[12.5px] leading-relaxed space-y-0.5">
        {lines.map((line, i) => (
          <div
            key={i}
            className={`px-2 py-0.5 rounded-r whitespace-pre-wrap break-words ${
              otherSet.has(line) ? "text-slate-300 border-l-2 border-transparent" : uniqueClass
            }`}
          >
            {line || " "}
          </div>
        ))}
      </div>
    );
  }

  const parts = text.split(/(```[\s\S]*?```)/g);
  return (
    <div className="space-y-2.5 text-[13.5px] leading-relaxed text-slate-200">
      {parts.map((part, idx) => {
        if (part.startsWith("```") && part.endsWith("```")) {
          const inner = part.slice(3, -3).replace(/^[a-zA-Z0-9_+-]*\n/, "");
          return (
            <pre
              key={idx}
              className="rounded-lg bg-[#03060c] border border-white/10 p-3 overflow-x-auto font-mono text-[12px] text-cyan-100 shadow-inner"
            >
              <code>{inner}</code>
            </pre>
          );
        }
        return (
          <div key={idx} className="space-y-1.5">
            {part.split(/\n{2,}/).map((para, pIdx) => (
              <p key={pIdx} className="whitespace-pre-wrap break-words">
                {renderInlineTokens(para)}
              </p>
            ))}
          </div>
        );
      })}
    </div>
  );
}

function renderInlineTokens(text: string): React.ReactNode[] {
  const tokens = text.split(/(`[^`\n]+`|\*\*[^*]+\*\*)/g);
  return tokens.map((tok, i) => {
    if (tok.startsWith("`") && tok.endsWith("`")) {
      return (
        <code
          key={i}
          className="px-1.5 py-0.5 mx-0.5 rounded bg-indigo-500/15 border border-indigo-400/25 font-mono text-[12px] text-indigo-200"
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    if (tok.startsWith("**") && tok.endsWith("**")) {
      return (
        <strong key={i} className="font-semibold text-white">
          {tok.slice(2, -2)}
        </strong>
      );
    }
    return <React.Fragment key={i}>{tok}</React.Fragment>;
  });
}
