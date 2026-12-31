"use client";

import React, { useMemo } from "react";
import { Calculator, Crosshair } from "lucide-react";
import type { BBox, SpreadMetric } from "@/lib/api";

interface SpreadTableProps {
  metrics: SpreadMetric[];
  debtService: string;
  onDebtServiceChange: (val: string) => void;
  onFocusCitations: (boxes: BBox[], label: string) => void;
}

/** Exact integer-cent BigInt parser to guarantee zero float drift for DSCR recalculation. */
function parseToCents(raw: string | null | undefined): bigint | null {
  if (!raw) return null;
  const clean = raw.replace(/[$,\s]/g, "");
  const m = /^(-)?(\d+)(?:\.(\d{1,2}))?$/.exec(clean);
  if (!m) return null;
  const neg = m[1] === "-";
  const dollars = BigInt(m[2]);
  const cents = BigInt((m[3] || "").padEnd(2, "0"));
  const total = dollars * 100n + cents;
  return neg ? -total : total;
}

function formatRatioFromCents(
  numCents: bigint,
  denCents: bigint
): { ratioStr: string; status: "ok" | "warn" | "flag"; policy: string } {
  if (denCents <= 0n) {
    return { ratioStr: "—", status: "warn", policy: "Enter debt service" };
  }
  const neg = numCents < 0n;
  const absNum = neg ? -numCents : numCents;
  const scaled = (absNum * 100n + denCents / 2n) / denCents;
  const whole = scaled / 100n;
  const frac = (scaled % 100n).toString().padStart(2, "0");
  const signed = `${neg ? "-" : ""}${whole}.${frac}x`;

  const signedScaled = neg ? -scaled : scaled;
  if (signedScaled >= 125n) {
    return { ratioStr: signed, status: "ok", policy: "APPROVE (≥ 1.25x)" };
  }
  if (signedScaled >= 100n) {
    return { ratioStr: signed, status: "warn", policy: "REVIEW (1.00–1.24x)" };
  }
  return { ratioStr: signed, status: "flag", policy: "DECLINE (< 1.00x)" };
}

function statusText(status: "ok" | "warn" | "flag") {
  if (status === "ok") return "text-emerald-300";
  if (status === "warn") return "text-amber-300";
  return "text-rose-300";
}

const PRIMARY_KEYS = new Set(["total_deposits", "net_cash_flow", "estimated_dscr", "policy_status"]);

export default function SpreadTable({
  metrics,
  debtService,
  onDebtServiceChange,
  onFocusCitations,
}: SpreadTableProps) {
  const netMetric = metrics.find((m) => m.key === "net_cash_flow");

  const recalc = useMemo(() => {
    const netCents = parseToCents(netMetric?.raw_value);
    const debtCents = parseToCents(debtService);
    if (netCents === null || debtCents === null || debtCents <= 0n) return null;
    return formatRatioFromCents(netCents, debtCents);
  }, [netMetric?.raw_value, debtService]);

  const rows = useMemo(
    () =>
      metrics.map((m) => {
        if (recalc && m.key === "estimated_dscr") {
          return { ...m, value: recalc.ratioStr, status: recalc.status };
        }
        if (recalc && m.key === "policy_status") {
          return { ...m, value: recalc.policy, status: recalc.status };
        }
        return m;
      }),
    [metrics, recalc]
  );

  const primary = rows.filter((r) => PRIMARY_KEYS.has(r.key));
  const secondary = rows.filter((r) => !PRIMARY_KEYS.has(r.key));

  return (
    <section className="panel-enter overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      {/* Header with inline debt-service input */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-2.5">
        <div className="flex items-center gap-2">
          <Calculator className="h-3.5 w-3.5 text-sky-400" />
          <h3 className="text-[12.5px] font-semibold text-slate-100">
            Cash-Flow Spread & DSCR
          </h3>
        </div>

        <label className="flex items-center gap-1.5 text-[11px] text-[var(--text-secondary)]">
          <span>Debt service / mo</span>
          <div className="flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-0.5 focus-within:border-sky-400/70">
            <span className="font-mono-num text-[11px] text-[var(--text-muted)]">$</span>
            <input
              type="text"
              inputMode="decimal"
              value={debtService}
              onChange={(e) => onDebtServiceChange(e.target.value)}
              className="w-16 bg-transparent pl-0.5 font-mono-num text-[11.5px] text-white outline-none"
              aria-label="Monthly debt service amount"
            />
          </div>
        </label>
      </div>

      {/* Primary 2x2 Underwriting Summary Grid */}
      {primary.length > 0 && (
        <div className="grid grid-cols-2 gap-px border-b border-[var(--border-subtle)] bg-[var(--border-subtle)]">
          {primary.map((m) => {
            const clickable = m.citations.length > 0;
            return (
              <button
                key={m.key}
                type="button"
                disabled={!clickable}
                onClick={() => clickable && onFocusCitations(m.citations, m.label)}
                className={`press-btn group flex flex-col justify-between gap-1 bg-[var(--bg-surface)] px-4 py-3 text-left ${
                  clickable ? "hover:bg-[var(--bg-elevated)]" : "cursor-default"
                }`}
              >
                <div className="flex w-full items-center justify-between gap-1">
                  <span className="text-[11px] text-[var(--text-secondary)]">{m.label}</span>
                  {clickable && (
                    <span className="inline-flex items-center gap-0.5 font-mono-num text-[9.5px] text-[var(--text-muted)] opacity-0 transition-opacity group-hover:opacity-100">
                      <Crosshair className="h-2.5 w-2.5 text-sky-400" />
                      {m.citations.length}
                    </span>
                  )}
                </div>
                <span
                  className={`font-mono-num text-[16px] font-semibold tracking-tight ${statusText(
                    m.status
                  )}`}
                >
                  {m.value}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Secondary Supporting Rows */}
      <div className="divide-y divide-[var(--border-subtle)]">
        {secondary.map((m) => {
          const clickable = m.citations.length > 0;
          return (
            <button
              key={m.key}
              type="button"
              disabled={!clickable}
              onClick={() => clickable && onFocusCitations(m.citations, m.label)}
              className={`press-btn group flex w-full items-center justify-between gap-3 px-4 py-2 text-left ${
                clickable ? "hover:bg-[var(--bg-elevated)]/70" : "cursor-default"
              }`}
            >
              <div className="flex min-w-0 items-center gap-2">
                <span className="truncate text-[12px] text-[var(--text-secondary)] group-hover:text-slate-100">
                  {m.label}
                </span>
                {clickable && (
                  <span className="hidden items-center gap-0.5 font-mono-num text-[9.5px] text-sky-300 group-hover:inline-flex">
                    <Crosshair className="h-2.5 w-2.5" />
                    {m.citations.length}
                  </span>
                )}
              </div>

              <span className={`shrink-0 font-mono-num text-[12px] font-semibold ${statusText(m.status)}`}>
                {m.value}
              </span>
            </button>
          );
        })}
      </div>

      <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 py-1.5 text-[10.5px] text-[var(--text-muted)]">
        Click any figure to jump to and pulse its source rows. Exact integer-cent BigInt / Decimal math.
      </div>
    </section>
  );
}
