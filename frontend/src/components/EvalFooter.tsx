"use client";

import React from "react";
import { Activity, CheckCircle2, Clock, Coins, Link2, XCircle } from "lucide-react";
import type { EvalMetrics } from "@/lib/api";

interface EvalFooterProps {
  metrics: EvalMetrics | null;
}

export default function EvalFooter({ metrics }: EvalFooterProps) {
  return (
    <footer
      className="flex min-h-[34px] flex-wrap items-center justify-between gap-x-5 gap-y-1 border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-1.5 font-mono-num text-[10.5px]"
      style={{ zIndex: "var(--z-dock)" }}
    >
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1">
        <div className="flex items-center gap-1.5">
          <Activity className="h-3 w-3 text-sky-400" />
          <span className="text-[var(--text-muted)]">Recon</span>
          <strong
            className={
              !metrics
                ? "text-[var(--text-muted)]"
                : metrics.reconciliation_rate >= 0.999
                ? "text-emerald-400"
                : "text-rose-400"
            }
          >
            {metrics ? `${(metrics.reconciliation_rate * 100).toFixed(1)}%` : "—"}
          </strong>
        </div>

        <div className="flex items-center gap-1.5">
          {metrics ? (
            metrics.continuity_ok ? (
              <CheckCircle2 className="h-3 w-3 text-emerald-400" />
            ) : (
              <XCircle className="h-3 w-3 text-rose-400" />
            )
          ) : (
            <CheckCircle2 className="h-3 w-3 text-[var(--text-muted)]" />
          )}
          <span className="text-[var(--text-muted)]">Continuity</span>
          <strong
            className={
              !metrics
                ? "text-[var(--text-muted)]"
                : metrics.continuity_ok
                ? "text-emerald-400"
                : "text-rose-400"
            }
          >
            {metrics ? (metrics.continuity_ok ? "PASS" : "GAP") : "—"}
          </strong>
        </div>

        <div className="flex items-center gap-1.5">
          <Link2 className="h-3 w-3 text-sky-400" />
          <span className="text-[var(--text-muted)]">Citations</span>
          <strong className={metrics ? "text-slate-100" : "text-[var(--text-muted)]"}>
            {metrics ? `${(metrics.citation_coverage * 100).toFixed(0)}%` : "—"}
          </strong>
        </div>

        <div className="flex items-center gap-1.5">
          <Clock className="h-3 w-3 text-[var(--text-secondary)]" />
          <span className="text-[var(--text-muted)]">Latency / pg</span>
          <strong className={metrics ? "text-slate-100" : "text-[var(--text-muted)]"}>
            {metrics ? `${metrics.latency_per_page_ms.toLocaleString()} ms` : "—"}
          </strong>
        </div>

        <div className="flex items-center gap-1.5">
          <Coins className="h-3 w-3 text-amber-400" />
          <span className="text-[var(--text-muted)]">Est. / 1k pgs</span>
          <strong className={metrics ? "text-slate-100" : "text-[var(--text-muted)]"}>
            {metrics ? `$${metrics.est_cost_per_1k_pages_usd.toFixed(2)}` : "—"}
          </strong>
        </div>
      </div>

      <span className="hidden text-[10px] text-[var(--text-muted)] md:inline">
        Permissive Open Source · Zero AGPL · Decimal Math
      </span>
    </footer>
  );
}
