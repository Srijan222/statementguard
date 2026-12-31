"use client";

import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  ExternalLink,
  FlaskConical,
  Loader2,
  Play,
  ShieldBan,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  fetchStackAudit,
  runBenchmarkSuite,
  type AnalyzePresetId,
  type BenchmarkSuiteResult,
  type StackComponent,
} from "@/lib/api";

interface EvalStackTabProps {
  onLoadPreset: (id: AnalyzePresetId) => void;
}

function statusChip(status: StackComponent["status"]) {
  switch (status) {
    case "active":
      return "border-emerald-500/30 bg-emerald-500/12 text-emerald-300";
    case "optional":
      return "border-sky-400/25 bg-sky-400/10 text-sky-300";
    case "excluded":
      return "border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-secondary)]";
    default:
      return "border-rose-500/35 bg-rose-500/12 text-rose-300";
  }
}

const VERIFIED_SCORES = [
  { label: "AgamiAI exact math", value: "100%", sub: "1,620 / 1,620 rows" },
  { label: "RealText-V2 test AUC", value: "0.9868", sub: "R16-2m (PR 0.9870)" },
  { label: "TDoc-2.8M pixel AUC", value: "0.8551", sub: "R14b median (0.07% edits)" },
  { label: "KORIE matched ctrl", value: "0.6961", sub: "R15 ADCD-Net FT (n=336)" },
];

export default function EvalStackTab({ onLoadPreset }: EvalStackTabProps) {
  const [components, setComponents] = useState<StackComponent[]>([]);
  const [bench, setBench] = useState<BenchmarkSuiteResult | null>(null);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    fetchStackAudit()
      .then((d) => setComponents(d.components))
      .catch(() => {});
  }, []);

  const handleRun = async () => {
    setRunning(true);
    setErr(null);
    try {
      const res = await runBenchmarkSuite();
      setBench(res);
      setComponents(res.stack_audit);
    } catch (e) {
      setErr((e as Error).message || "Failed to run benchmark");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="panel-enter space-y-3.5">
      {/* Verified Public Benchmark Snapshot */}
      <section className="overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div className="border-b border-[var(--border-subtle)] px-4 py-2.5">
          <h3 className="text-[12.5px] font-semibold text-slate-100">
            Verified Public Benchmarks
          </h3>
          <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
            Zero-leakage local RTX 4060 scores recorded in BENCHMARK_RESULTS.md.
          </p>
        </div>
        <div className="grid grid-cols-2 gap-px bg-[var(--border-subtle)]">
          {VERIFIED_SCORES.map((s) => (
            <div key={s.label} className="bg-[var(--bg-surface)] px-3.5 py-2.5">
              <p className="text-[10.5px] text-[var(--text-secondary)]">{s.label}</p>
              <p className="mt-0.5 font-mono-num text-[15px] font-semibold text-slate-100">
                {s.value}
              </p>
              <p className="font-mono-num text-[9.5px] text-[var(--text-muted)]">{s.sub}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Live Self-Benchmark Suite */}
      <section className="overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-2.5">
          <div className="flex items-center gap-2">
            <FlaskConical className="h-3.5 w-3.5 text-sky-400" />
            <h3 className="text-[12.5px] font-semibold text-slate-100">
              Live Self-Test (A to D + L4)
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => onLoadPreset("L4")}
              className="press-btn rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[10.5px] font-medium text-amber-200 hover:bg-amber-500/20"
            >
              Load L4
            </button>
            <button
              type="button"
              onClick={() => onLoadPreset("CM")}
              className="press-btn rounded-md border border-violet-400/30 bg-violet-400/10 px-2 py-1 text-[10.5px] font-medium text-violet-200 hover:bg-violet-400/20"
            >
              Load Clone
            </button>
            <button
              type="button"
              disabled={running}
              onClick={handleRun}
              className="press-btn inline-flex items-center gap-1 rounded-md border border-sky-400/40 bg-sky-500/15 px-2.5 py-1 text-[11px] font-semibold text-sky-100 hover:bg-sky-500/25 disabled:opacity-45"
            >
              {running ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Play className="h-3 w-3" />
              )}
              {running ? "Running" : "Run suite"}
            </button>
          </div>
        </div>

        {err && <p className="px-4 py-2 text-[11.5px] text-rose-300">{err}</p>}

        {bench ? (
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 px-4 py-2 font-mono-num text-[11px]">
              <span className="font-semibold text-emerald-300">
                {bench.passed}/{bench.total} passed ({(bench.pass_rate * 100).toFixed(0)}%)
              </span>
              <span className="text-[var(--text-secondary)]">
                {(bench.total_latency_ms / 1000).toFixed(1)}s total
              </span>
            </div>
            <div className="divide-y divide-[var(--border-subtle)]">
              {bench.cases.map((c) => (
                <div key={c.id} className="px-4 py-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      {c.passed ? (
                        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      ) : (
                        <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                      )}
                      <span className="truncate text-[12px] font-semibold text-slate-100">
                        {c.id} · {c.label}
                      </span>
                    </div>
                    <span className="shrink-0 font-mono-num text-[10px] text-[var(--text-muted)]">
                      {c.latency_ms}ms · risk {c.risk_score}
                    </span>
                  </div>
                  <p className="mt-0.5 pl-5 font-mono-num text-[10px] text-[var(--text-secondary)]">
                    {c.actual_verdict} · recon {(c.reconciliation_rate * 100).toFixed(1)}% ·{" "}
                    {c.continuity_ok ? "continuity OK" : "gap"}
                  </p>
                  <p className="mt-0.5 pl-5 text-[10.5px] text-[var(--text-muted)]">{c.detail}</p>
                </div>
              ))}
            </div>
            <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 py-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-slate-200">
                  {bench.external_benchmark.name}
                </span>
                <a
                  href={bench.external_benchmark.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono-num text-[10px] text-sky-400 hover:underline"
                >
                  Dataset <ExternalLink className="h-2.5 w-2.5" />
                </a>
              </div>
              <p className="mt-0.5 text-[10.5px] text-[var(--text-secondary)]">
                {bench.external_benchmark.note}
              </p>
            </div>
          </div>
        ) : (
          <div className="px-4 py-5 text-center text-[12px] text-[var(--text-secondary)]">
            Run the live suite to execute Presets A to D (including the Page 2 stip merge) plus the L4 Domain Risk stress fixture against the backend.
          </div>
        )}
      </section>

      {/* Open-Source License Audit */}
      <section className="overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div className="flex items-center gap-2 border-b border-[var(--border-subtle)] px-4 py-2.5">
          <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
          <h3 className="text-[12.5px] font-semibold text-slate-100">
            Open-Source Stack & License Audit
          </h3>
        </div>
        <div className="divide-y divide-[var(--border-subtle)]">
          {components.map((comp) => (
            <div key={comp.name} className="flex items-start justify-between gap-3 px-4 py-2.5">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-1.5">
                  {comp.status === "excluded" && <ShieldBan className="h-3 w-3 text-[var(--text-muted)]" />}
                  <span className="text-[12px] font-semibold text-slate-100">{comp.name}</span>
                  <span className="font-mono-num text-[9.5px] text-[var(--text-muted)]">{comp.license}</span>
                </div>
                <p className="mt-0.5 text-[11px] leading-snug text-[var(--text-secondary)]">
                  {comp.detail}
                </p>
              </div>
              <span
                className={`shrink-0 rounded border px-1.5 py-0.5 font-mono-num text-[9.5px] font-semibold uppercase ${statusChip(
                  comp.status
                )}`}
              >
                {comp.status}
              </span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
