"use client";

import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Crosshair,
  MinusCircle,
  ShieldAlert,
  ShieldCheck,
  ShieldQuestion,
} from "lucide-react";
import type { Anomaly, BBox, LayerResult } from "@/lib/api";

interface VerdictPanelProps {
  verdict: string;
  riskScore: number;
  layers: LayerResult[];
  activePlugins: string[];
  hardwareMode: string;
  onFocusBox: (boxes: BBox[], label: string, color: string) => void;
}

const LAYER_META: Record<string, { short: string; title: string; sub: string }> = {
  L1_PDF: { short: "L1", title: "PDF Structure", sub: "EOF markers, producer & font drift" },
  L2_VISUAL: { short: "L2", title: "Visual Forensics", sub: "ELA, SRM, Ghost & DualNet v5-R3" },
  L3_MATH: { short: "L3", title: "Ledger Math", sub: "Exact Decimal balance & continuity" },
  L4_DOMAIN: { short: "L4", title: "Domain Rules", sub: "Sunday rails, round spikes, MCA" },
};

function verdictTheme(verdict: string) {
  const v = verdict.toUpperCase();
  if (v === "PASS") {
    return {
      tint: "bg-emerald-500/[0.06]",
      border: "border-emerald-500/25",
      text: "text-emerald-300",
      stroke: "#10b981",
      tier: "LOW RISK",
      Icon: ShieldCheck,
    };
  }
  if (v.includes("INCOMPLETE")) {
    return {
      tint: "bg-sky-500/[0.06]",
      border: "border-sky-500/25",
      text: "text-sky-300",
      stroke: "#38bdf8",
      tier: "STIP NEEDED",
      Icon: ShieldQuestion,
    };
  }
  if (v.includes("SPLICE") || v.includes("REVIEW")) {
    return {
      tint: "bg-amber-500/[0.07]",
      border: "border-amber-500/25",
      text: "text-amber-300",
      stroke: "#f59e0b",
      tier: "HIGH RISK",
      Icon: AlertTriangle,
    };
  }
  return {
    tint: "bg-rose-500/[0.07]",
    border: "border-rose-500/25",
    text: "text-rose-300",
    stroke: "#f43f5e",
    tier: "CRITICAL",
    Icon: ShieldAlert,
  };
}

function statusPill(status: LayerResult["status"]) {
  switch (status) {
    case "pass":
      return {
        label: "PASS",
        dot: "bg-emerald-400",
        cls: "bg-emerald-500/12 text-emerald-300 border-emerald-500/25",
        Icon: CheckCircle2,
      };
    case "warn":
      return {
        label: "WARN",
        dot: "bg-amber-400",
        cls: "bg-amber-500/12 text-amber-300 border-amber-500/25",
        Icon: AlertTriangle,
      };
    case "flag":
      return {
        label: "FLAG",
        dot: "bg-rose-400",
        cls: "bg-rose-500/15 text-rose-300 border-rose-500/30",
        Icon: ShieldAlert,
      };
    default:
      return {
        label: "N/A",
        dot: "bg-slate-500",
        cls: "bg-slate-500/10 text-[var(--text-secondary)] border-[var(--border-subtle)]",
        Icon: MinusCircle,
      };
  }
}

export default function VerdictPanel({
  verdict,
  riskScore,
  layers,
  activePlugins,
  hardwareMode,
  onFocusBox,
}: VerdictPanelProps) {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showEngines, setShowEngines] = useState(false);

  const theme = verdictTheme(verdict);
  const VerdictIcon = theme.Icon;

  const flaggedLayers = useMemo(
    () => layers.filter((l) => l.status === "flag" || l.status === "warn"),
    [layers]
  );

  // Concise executive rationale (1 clean sentence, zero jargon soup)
  const rationale = useMemo(() => {
    const totAnoms = layers.reduce((acc, l) => acc + l.anomalies.length, 0);
    if (totAnoms === 0 && verdict.toUpperCase() === "PASS") {
      return "All applicable checks passed with clean structure and balanced running math.";
    }
    if (verdict.toUpperCase().includes("INCOMPLETE")) {
      return "Date or balance gap detected between pages. Request the missing statement page below.";
    }
    const names = flaggedLayers.map((l) => LAYER_META[l.layer]?.title || l.layer).join(" and ");
    return `${totAnoms} finding${totAnoms === 1 ? "" : "s"} raised by ${names || "forensic checks"}. Click any item to pulse its source region.`;
  }, [layers, verdict, flaggedLayers]);

  // Crisp precision arc gauge
  const radius = 27;
  const circ = 2 * Math.PI * radius;
  const dashOffset = circ * (1 - Math.max(0, Math.min(100, riskScore)) / 100);

  const toggle = (key: string) =>
    setExpanded((prev) => ({ ...prev, [key]: !(prev[key] ?? true) }));

  const handleAnomalyClick = (a: Anomaly) => {
    if (!a.bbox) return;
    setSelectedId(a.id);
    onFocusBox([a.bbox], a.title, a.severity === "critical" ? "#f43f5e" : "#f59e0b");
  };

  return (
    <section className="panel-enter overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      {/* Executive Verdict Header */}
      <div className={`flex items-center justify-between gap-4 border-b px-4 py-3 ${theme.border} ${theme.tint}`}>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <VerdictIcon className={`h-[18px] w-[18px] shrink-0 ${theme.text}`} strokeWidth={2.1} />
            <h2 className={`truncate text-[16px] font-semibold tracking-tight ${theme.text}`}>
              {verdict}
            </h2>
          </div>
          <p className="mt-1 max-w-[44ch] text-[12px] leading-relaxed text-[var(--text-secondary)]">
            {rationale}
          </p>
        </div>

        {/* Precision Risk Score Gauge */}
        <div className="relative flex h-[68px] w-[68px] shrink-0 items-center justify-center">
          <svg className="h-[68px] w-[68px] -rotate-90" viewBox="0 0 64 64" aria-hidden="true">
            <circle
              cx="32"
              cy="32"
              r={radius}
              fill="none"
              stroke="rgba(226,232,240,0.10)"
              strokeWidth="4.5"
            />
            <circle
              cx="32"
              cy="32"
              r={radius}
              fill="none"
              stroke={theme.stroke}
              strokeWidth="4.5"
              strokeLinecap="round"
              strokeDasharray={circ}
              strokeDashoffset={dashOffset}
              style={{ transition: "stroke-dashoffset 550ms var(--ease-out)" }}
            />
          </svg>
          <div className="absolute flex flex-col items-center leading-none">
            <span className="font-mono-num text-[17px] font-bold text-white">{riskScore}</span>
            <span className="mt-0.5 font-mono-num text-[8px] font-medium tracking-wider text-[var(--text-muted)]">
              / 100
            </span>
          </div>
        </div>
      </div>

      {/* 4-Layer Instant Agreement Strip */}
      <div className="grid grid-cols-4 divide-x divide-[var(--border-subtle)] border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70">
        {layers.map((ly) => {
          const pill = statusPill(ly.status);
          const meta = LAYER_META[ly.layer] || { short: ly.layer, title: ly.layer, sub: "" };
          return (
            <button
              key={`strip-${ly.layer}`}
              type="button"
              onClick={() => ly.anomalies.length > 0 && toggle(ly.layer)}
              className="press-btn flex flex-col items-center justify-center gap-1 px-2 py-2 hover:bg-[var(--bg-elevated)]/60"
            >
              <span className="font-mono-num text-[10px] font-medium text-[var(--text-muted)]">
                {meta.short}
              </span>
              <span className="inline-flex items-center gap-1 font-mono-num text-[10.5px] font-semibold text-slate-200">
                <span className={`h-1.5 w-1.5 rounded-full ${pill.dot}`} />
                {pill.label}
              </span>
            </button>
          );
        })}
      </div>

      {/* Expandable Evidence Rows */}
      <div className="divide-y divide-[var(--border-subtle)]">
        {layers.map((ly) => {
          const pill = statusPill(ly.status);
          const PillIcon = pill.Icon;
          const info = LAYER_META[ly.layer] || { short: ly.layer, title: ly.layer, sub: "" };
          const hasAnoms = ly.anomalies.length > 0;
          const isOpen = expanded[ly.layer] ?? (ly.status === "flag" || ly.status === "warn");

          return (
            <div key={ly.layer}>
              <button
                type="button"
                onClick={() => hasAnoms && toggle(ly.layer)}
                className={`flex w-full items-start justify-between gap-3 px-4 py-2.5 text-left transition-colors ${
                  hasAnoms ? "hover:bg-[var(--bg-elevated)]/60" : "cursor-default"
                }`}
              >
                <div className="flex min-w-0 items-start gap-2">
                  <span className="mt-0.5 text-[var(--text-muted)]">
                    {hasAnoms ? (
                      isOpen ? (
                        <ChevronDown className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5" />
                      )
                    ) : (
                      <span className={`mt-1 block h-1.5 w-1.5 rounded-full ${pill.dot} opacity-75`} />
                    )}
                  </span>
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-[12.5px] font-semibold text-slate-100">
                        {info.title}
                      </span>
                      {hasAnoms && (
                        <span className="rounded bg-[var(--bg-hover)] px-1.5 py-0.5 font-mono-num text-[9.5px] text-[var(--text-secondary)]">
                          {ly.anomalies.length}
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 text-[11px] leading-snug text-[var(--text-secondary)]">
                      {ly.summary}
                    </p>
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2.5 pt-0.5">
                  <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
                    {ly.latency_ms}ms
                  </span>
                  <span
                    className={`inline-flex min-w-[56px] items-center justify-center gap-1 rounded border px-1.5 py-0.5 font-mono-num text-[9.5px] font-semibold ${pill.cls}`}
                  >
                    <PillIcon className="h-2.5 w-2.5" />
                    {pill.label}
                  </span>
                </div>
              </button>

              {hasAnoms && isOpen && (
                <div className="space-y-1.5 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 px-4 py-2.5">
                  {ly.anomalies.map((a) => {
                    const clickable = Boolean(a.bbox);
                    const isSel = selectedId === a.id;
                    return (
                      <button
                        key={a.id}
                        type="button"
                        disabled={!clickable}
                        onClick={() => handleAnomalyClick(a)}
                        className={`press-btn flex w-full items-start justify-between gap-3 rounded-lg border px-3 py-1.5 text-left ${
                          isSel
                            ? "border-sky-400/60 bg-sky-400/10"
                            : a.severity === "critical"
                            ? "border-rose-500/20 bg-rose-500/[0.045] hover:border-rose-400/45 hover:bg-rose-500/[0.08]"
                            : "border-amber-500/20 bg-amber-500/[0.045] hover:border-amber-400/45 hover:bg-amber-500/[0.08]"
                        } disabled:cursor-default`}
                      >
                        <div className="min-w-0">
                          <p
                            className={`text-[11.5px] font-semibold ${
                              a.severity === "critical" ? "text-rose-200" : "text-amber-200"
                            }`}
                          >
                            {a.title}
                          </p>
                          <p className="mt-0.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                            {a.detail}
                          </p>
                        </div>
                        {a.bbox && (
                          <span className="inline-flex shrink-0 items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono-num text-[9.5px] text-sky-300">
                            <Crosshair className="h-2.5 w-2.5" />
                            P{a.bbox.page}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Collapsible Engine Runtime Strip (keeps header uncluttered!) */}
      <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 py-1.5">
        <button
          type="button"
          onClick={() => setShowEngines((v) => !v)}
          className="flex w-full items-center justify-between text-left font-mono-num text-[10px] text-[var(--text-muted)] hover:text-[var(--text-secondary)]"
        >
          <span>{hardwareMode}</span>
          <span>
            {activePlugins.length} active engines {showEngines ? "▾" : "▸"}
          </span>
        </button>
        {showEngines && (
          <div className="mt-1.5 flex flex-wrap gap-1 pb-1">
            {activePlugins.map((pl) => (
              <span
                key={pl}
                className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono-num text-[9.5px] text-[var(--text-secondary)]"
              >
                {pl}
              </span>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
