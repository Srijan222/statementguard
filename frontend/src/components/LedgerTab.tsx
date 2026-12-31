"use client";

import React, { useMemo, useState } from "react";
import { Crosshair, Download, Search } from "lucide-react";
import type { BBox, TransactionRow } from "@/lib/api";

interface LedgerTabProps {
  transactions: TransactionRow[];
  documentName: string;
  onFocusRow: (box: BBox, label: string, color: string) => void;
}

type FilterMode = "all" | "credits" | "debits" | "flagged";

/** Exact BigInt integer-cent formatter (zero JS float rounding). */
function parseCents(raw: string): bigint {
  const clean = raw.replace(/[$,\s]/g, "");
  const m = /^(-)?(\d+)(?:\.(\d{1,2}))?$/.exec(clean);
  if (!m) return 0n;
  const neg = m[1] === "-";
  const val = BigInt(m[2]) * 100n + BigInt((m[3] || "").padEnd(2, "0"));
  return neg ? -val : val;
}

function fmtCents(cents: bigint, dashIfZero = true): string {
  if (dashIfZero && cents === 0n) return "—";
  const neg = cents < 0n;
  const abs = neg ? -cents : cents;
  const whole = (abs / 100n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  const frac = (abs % 100n).toString().padStart(2, "0");
  return `${neg ? "-" : ""}${whole}.${frac}`;
}

export default function LedgerTab({ transactions, documentName, onFocusRow }: LedgerTabProps) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<FilterMode>("all");

  const brokenCount = useMemo(
    () => transactions.filter((t) => !t.reconciled).length,
    [transactions]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return transactions.filter((t) => {
      if (filter === "credits" && parseCents(t.credit) <= 0n) return false;
      if (filter === "debits" && parseCents(t.debit) <= 0n) return false;
      if (filter === "flagged" && t.reconciled) return false;
      if (!q) return true;
      return (
        t.date.toLowerCase().includes(q) ||
        t.description.toLowerCase().includes(q) ||
        t.debit.includes(q) ||
        t.credit.includes(q) ||
        t.balance.includes(q)
      );
    });
  }, [transactions, query, filter]);

  const totals = useMemo(() => {
    let dr = 0n;
    let cr = 0n;
    for (const tx of filtered) {
      dr += parseCents(tx.debit);
      cr += parseCents(tx.credit);
    }
    return { dr, cr };
  }, [filtered]);

  const exportCsv = () => {
    const header = ["row_id", "page", "date", "description", "debit", "credit", "balance", "reconciled"];
    const lines = [
      header.join(","),
      ...filtered.map((t) =>
        [
          t.row_id,
          t.page,
          `"${t.date}"`,
          `"${t.description.replaceAll('"', '""')}"`,
          t.debit,
          t.credit,
          t.balance,
          t.reconciled,
        ].join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(documentName || "statement").replace(/\.[^.]+$/, "")}_ledger.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="panel-enter overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      {/* Search + CSV */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-3.5 py-2.5">
        <div className="relative min-w-[160px] flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter date, vendor, amount"
            aria-label="Filter transactions"
            className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] py-1.5 pr-2.5 pl-8 text-[12px] text-slate-100 placeholder:text-[var(--text-muted)] focus:border-sky-400/70 focus:outline-none"
          />
        </div>

        <button
          type="button"
          onClick={exportCsv}
          className="press-btn inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-[11px] font-medium text-slate-200 hover:border-[var(--border-strong)] hover:text-white"
        >
          <Download className="h-3 w-3" />
          Export CSV
        </button>
      </div>

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 px-3.5 py-1.5">
        <div className="flex items-center gap-1">
          {(
            [
              ["all", `All (${transactions.length})`],
              ["credits", "Credits"],
              ["debits", "Debits"],
              ["flagged", `Broken (${brokenCount})`],
            ] as [FilterMode, string][]
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setFilter(key)}
              className={`press-btn rounded-md px-2 py-0.5 font-mono-num text-[10.5px] ${
                filter === key
                  ? key === "flagged" && brokenCount > 0
                    ? "bg-rose-500/20 text-rose-200"
                    : "bg-[var(--bg-hover)] text-white"
                  : "text-[var(--text-secondary)] hover:text-slate-100"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
          {filtered.length} rows
        </span>
      </div>

      {/* Exact Table */}
      <div className="max-h-[520px] overflow-auto">
        <table className="w-full border-collapse text-left text-[11.5px]">
          <thead
            className="sticky top-0 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] font-mono-num text-[9.5px] uppercase tracking-wider text-[var(--text-muted)]"
            style={{ zIndex: "var(--z-sticky)" }}
          >
            <tr>
              <th className="px-3 py-2 font-medium">Date</th>
              <th className="px-2 py-2 font-medium">Description</th>
              <th className="px-2 py-2 text-right font-medium">Debit</th>
              <th className="px-2 py-2 text-right font-medium">Credit</th>
              <th className="px-3 py-2 text-right font-medium">Balance</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {filtered.map((tx) => (
              <tr
                key={tx.row_id}
                onClick={() =>
                  onFocusRow(
                    tx.bbox,
                    `${tx.date} · ${tx.description}`,
                    tx.reconciled ? "#38bdf8" : "#f43f5e"
                  )
                }
                className={`group cursor-pointer transition-colors ${
                  tx.reconciled
                    ? "hover:bg-[var(--bg-elevated)]"
                    : "bg-rose-500/[0.08] hover:bg-rose-500/[0.15]"
                }`}
              >
                <td className="whitespace-nowrap px-3 py-2 font-mono-num text-[10.5px] text-[var(--text-secondary)]">
                  <span className="inline-flex items-center gap-1.5">
                    {!tx.reconciled && <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />}
                    {tx.date.replace(", 2026", "")}
                    <span className="text-[9.5px] text-[var(--text-muted)]">P{tx.page}</span>
                  </span>
                </td>
                <td
                  title={tx.description}
                  className="max-w-[225px] truncate px-2 py-2 text-slate-200 group-hover:text-white"
                >
                  {tx.description}
                </td>
                <td className="whitespace-nowrap px-2 py-2 text-right font-mono-num text-rose-300">
                  {fmtCents(parseCents(tx.debit))}
                </td>
                <td className="whitespace-nowrap px-2 py-2 text-right font-mono-num text-emerald-300">
                  {fmtCents(parseCents(tx.credit))}
                </td>
                <td className="whitespace-nowrap px-3 py-2 text-right font-mono-num text-slate-100">
                  <span className="inline-flex items-center gap-1">
                    {fmtCents(parseCents(tx.balance), false)}
                    <Crosshair className="h-2.5 w-2.5 text-sky-400 opacity-0 transition-opacity group-hover:opacity-100" />
                  </span>
                </td>
              </tr>
            ))}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={5} className="px-4 py-10 text-center text-[12px] text-[var(--text-secondary)]">
                  No transactions match the current filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Exact BigInt Totals Footer */}
      <div className="flex items-center justify-between gap-3 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70 px-3.5 py-2 font-mono-num text-[10.5px]">
        <span className="text-[var(--text-muted)]">Filtered totals (exact cents)</span>
        <div className="flex items-center gap-4">
          <span className="text-rose-300">Dr ${fmtCents(totals.dr, false)}</span>
          <span className="text-emerald-300">Cr ${fmtCents(totals.cr, false)}</span>
        </div>
      </div>
    </section>
  );
}
