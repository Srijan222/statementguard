"use client";

import React, { useRef, useState } from "react";
import {
  AlertOctagon,
  Cpu,
  Github,
  Loader2,
  ShieldCheck,
  Upload,
  Zap,
} from "lucide-react";
import type { HealthInfo, PresetId, SSEStage } from "@/lib/api";

interface TopBarProps {
  activePreset: PresetId | null;
  isLoading: boolean;
  sseStage: SSEStage | null;
  sseMessage: string;
  health: HealthInfo | null;
  onSelectPreset: (id: PresetId) => void;
  onUploadFile: (file: File) => void;
}

const PRESETS: {
  id: PresetId;
  label: string;
  dot: string;
  hint: string;
}[] = [
  { id: "A", label: "Clean PDF", dot: "bg-emerald-400", hint: "Authentic 3-page baseline" },
  { id: "B", label: "Vector Edit", dot: "bg-rose-400", hint: "Incremental save + Courier +$100k" },
  { id: "C", label: "Photo Splice", dot: "bg-amber-400", hint: "Math-consistent Q98-on-Q70 scan" },
  { id: "D", label: "Missing Page", dot: "bg-sky-400", hint: "Incomplete packet + stip chase" },
];

const STAGES: { key: SSEStage; label: string }[] = [
  { key: "extracting", label: "Extract" },
  { key: "l1_l4_forensics", label: "L1-L4" },
  { key: "spreading", label: "Spread" },
  { key: "chase_agent", label: "Chase" },
  { key: "complete", label: "Done" },
];

function stageIndex(stage: SSEStage | null): number {
  if (!stage) return -1;
  return STAGES.findIndex((s) => s.key === stage);
}

export default function TopBar({
  activePreset,
  isLoading,
  sseStage,
  sseMessage,
  health,
  onSelectPreset,
  onUploadFile,
}: TopBarProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const curIdx = stageIndex(sseStage);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) onUploadFile(f);
  };

  return (
    <header
      className="relative flex h-auto min-h-[54px] flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2"
      style={{ zIndex: "var(--z-header)" }}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      {/* Brand mark */}
      <div className="flex items-center gap-2.5">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-sky-400/30 bg-sky-400/10 text-sky-300">
          <ShieldCheck className="h-[17px] w-[17px]" strokeWidth={2} />
        </div>
        <div className="leading-none">
          <div className="flex items-center gap-2">
            <span className="text-[14px] font-semibold tracking-tight text-slate-100">
              StatementGuard
            </span>
            <span className="hidden font-mono-num text-[10px] font-medium text-[var(--text-muted)] sm:inline">
              v0.2
            </span>
          </div>
          <div className="mt-1 flex items-center gap-1.5 text-[10.5px]">
            {health?.cuda_available ? (
              <span className="inline-flex items-center gap-1 text-emerald-400/95" title="Connected to live CUDA GPU backend">
                <Zap className="h-2.5 w-2.5" />
                <span className="font-mono-num">
                  {health.gpu_name?.replace("NVIDIA GeForce ", "") || "CUDA GPU"}
                </span>
              </span>
            ) : health ? (
              <span className="inline-flex items-center gap-1 text-[var(--text-secondary)]" title="Running locally on CPU">
                <Cpu className="h-2.5 w-2.5" />
                <span className="font-mono-num">CPU Local</span>
              </span>
            ) : (
              <span
                className="inline-flex items-center gap-1 text-sky-300/90"
                title="GPU scales to zero when idle — wakes automatically when you run a preset or upload a statement"
              >
                <Zap className="h-2.5 w-2.5" />
                <span className="font-mono-num">On-Demand GPU</span>
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Unified Segmented Preset Track */}
      <nav
        aria-label="Synthetic test presets"
        className="flex flex-wrap items-center gap-0.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-1"
      >
        {PRESETS.map((p) => {
          const isActive = activePreset === p.id;
          return (
            <button
              key={p.id}
              type="button"
              disabled={isLoading}
              title={p.hint}
              onClick={() => onSelectPreset(p.id)}
              className={`press-btn inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[12px] font-medium disabled:cursor-not-allowed disabled:opacity-45 ${
                isActive
                  ? "bg-[var(--bg-elevated)] text-white ring-1 ring-inset ring-[var(--border-strong)]"
                  : "text-[var(--text-secondary)] hover:bg-[var(--bg-surface)] hover:text-slate-100"
              }`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${isActive ? p.dot : `${p.dot} opacity-55`}`} />
              <span>{p.label}</span>
              <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
                {p.id}
              </span>
            </button>
          );
        })}
      </nav>

      {/* Pipeline Status + Primary Upload Action */}
      <div className="flex items-center gap-2.5">
        {sseStage && isLoading && (
          <div
            className="hidden items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 lg:flex"
            title={sseMessage}
          >
            <Loader2 className="h-3 w-3 animate-spin text-sky-400" />
            <div className="flex items-center gap-1.5">
              {STAGES.map((st, idx) => {
                const done = curIdx > idx;
                const active = curIdx === idx;
                return (
                  <React.Fragment key={st.key}>
                    <span
                      className={`font-mono-num text-[10px] ${
                        active
                          ? "font-semibold text-sky-300"
                          : done
                          ? "text-emerald-400"
                          : "text-[var(--text-muted)]"
                      }`}
                    >
                      {st.label}
                    </span>
                    {idx < STAGES.length - 1 && (
                      <span className="h-1 w-1 rounded-full bg-slate-700" />
                    )}
                  </React.Fragment>
                );
              })}
            </div>
          </div>
        )}

        {sseStage === "error" && !isLoading && (
          <span className="hidden items-center gap-1 font-mono-num text-[10.5px] text-rose-400 lg:inline-flex">
            <AlertOctagon className="h-3 w-3" /> Error
          </span>
        )}

        <a
          href="https://github.com/Srijan222/statementguard"
          target="_blank"
          rel="noopener noreferrer"
          title="View source & benchmarks on GitHub"
          className="press-btn hidden items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-slate-100 sm:inline-flex"
        >
          <Github className="h-3.5 w-3.5" />
          <span className="hidden md:inline">GitHub</span>
        </a>

        <input
          ref={inputRef}
          type="file"
          accept=".pdf,.png,.jpg,.jpeg,.webp,application/pdf,image/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onUploadFile(f);
            e.target.value = "";
          }}
        />
        <button
          type="button"
          disabled={isLoading}
          onClick={() => inputRef.current?.click()}
          className={`press-btn inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-[12px] font-semibold disabled:cursor-not-allowed disabled:opacity-45 ${
            dragging
              ? "border-sky-400 bg-sky-400/20 text-white"
              : "border-sky-400/35 bg-sky-500/15 text-sky-100 hover:border-sky-400/60 hover:bg-sky-500/25 hover:text-white"
          }`}
        >
          <Upload className="h-3.5 w-3.5" />
          <span>{dragging ? "Drop statement" : "Upload statement"}</span>
        </button>
      </div>
    </header>
  );
}
