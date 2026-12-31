"use client";

import React, { useRef, useState } from "react";
import {
  Check,
  CheckCheck,
  ChevronDown,
  ChevronRight,
  Copy,
  FilePlus2,
  Loader2,
  MessageSquare,
  Upload,
} from "lucide-react";
import type { ChaseState } from "@/lib/api";

interface ChaseDrawerProps {
  chaseState: ChaseState;
  isUploadingStip: boolean;
  isPresetD: boolean;
  onSimulatePresetDPage2: () => void;
  onUploadStipFile: (file: File) => void;
}

type LangKey = "en" | "taglish" | "es";

const LANGS: { key: LangKey; label: string }[] = [
  { key: "en", label: "English" },
  { key: "taglish", label: "Taglish" },
  { key: "es", label: "Spanish" },
];

export default function ChaseDrawer({
  chaseState,
  isUploadingStip,
  isPresetD,
  onSimulatePresetDPage2,
  onUploadStipFile,
}: ChaseDrawerProps) {
  const isAwaiting = chaseState.status === "AWAITING_STIP";
  const [open, setOpen] = useState(isAwaiting);
  const [lang, setLang] = useState<LangKey>("en");
  const [copied, setCopied] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const isExpanded = isAwaiting ? true : open;
  const msg = chaseState.messages?.[lang] || chaseState.messages?.en || "";

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(msg);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard blocked in restricted contexts
    }
  };

  const badgeCls =
    chaseState.status === "AWAITING_STIP"
      ? "border-sky-400/35 bg-sky-400/12 text-sky-300"
      : chaseState.status === "COMPLETE"
      ? "border-emerald-500/30 bg-emerald-500/12 text-emerald-300"
      : "border-rose-500/35 bg-rose-500/12 text-rose-300";

  return (
    <section
      className={`panel-enter overflow-hidden rounded-xl border bg-[var(--bg-surface)] ${
        isAwaiting ? "border-sky-400/40" : "border-[var(--border-subtle)]"
      }`}
    >
      <button
        type="button"
        onClick={() => !isAwaiting && setOpen((v) => !v)}
        className={`flex w-full items-center justify-between gap-2 px-4 py-2.5 text-left transition-colors ${
          isAwaiting ? "cursor-default" : "hover:bg-[var(--bg-elevated)]/60"
        }`}
      >
        <div className="flex items-center gap-2">
          {!isAwaiting &&
            (isExpanded ? (
              <ChevronDown className="h-3.5 w-3.5 text-[var(--text-muted)]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[var(--text-muted)]" />
            ))}
          <MessageSquare className="h-3.5 w-3.5 text-emerald-400" />
          <span className="text-[12.5px] font-semibold text-slate-100">
            Borrower Stip Chase
          </span>
          <span className="hidden font-mono-num text-[10px] text-[var(--text-muted)] sm:inline">
            LangGraph
          </span>
        </div>

        <span className={`rounded border px-2 py-0.5 font-mono-num text-[9.5px] font-semibold ${badgeCls}`}>
          {chaseState.status}
        </span>
      </button>

      {isExpanded && (
        <div className="border-t border-[var(--border-subtle)]">
          {chaseState.missing_slots.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 px-4 py-2">
              <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
                Missing:
              </span>
              {chaseState.missing_slots.map((slot) => (
                <span
                  key={slot}
                  className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 font-mono-num text-[10px] text-amber-200"
                >
                  {slot}
                </span>
              ))}
            </div>
          )}

          {/* Language Selector + Copy */}
          <div className="flex items-center justify-between gap-2 px-4 py-2.5">
            <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5">
              {LANGS.map((l) => (
                <button
                  key={l.key}
                  type="button"
                  onClick={() => setLang(l.key)}
                  className={`press-btn rounded px-2.5 py-1 text-[11px] font-medium ${
                    lang === l.key
                      ? "bg-emerald-500/20 text-emerald-200"
                      : "text-[var(--text-secondary)] hover:text-white"
                  }`}
                >
                  {l.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleCopy}
              className="press-btn inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-[var(--border-strong)] hover:text-white"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-emerald-400" />
                  <span className="text-emerald-300">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  Copy message
                </>
              )}
            </button>
          </div>

          {/* WhatsApp Preview Bubble */}
          <div className="whatsapp-bg mx-4 mb-3 rounded-lg border border-emerald-950/70 p-3">
            <div className="mb-2 flex items-center gap-2 text-[10.5px] text-[var(--text-secondary)]">
              <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-600 text-[9px] font-bold text-white">
                SG
              </span>
              <span className="font-medium text-slate-100">StatementGuard Bot</span>
              {chaseState.drafted_by && (
                <span className="rounded border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 font-mono-num text-[9px] text-emerald-300">
                  {chaseState.drafted_by}
                </span>
              )}
              <span className="ml-auto font-mono-num text-[9.5px] text-[var(--text-muted)]">WhatsApp</span>
            </div>

            <div className="ml-auto max-w-[94%] rounded-lg rounded-tr-sm bg-[#005c4b] px-3 py-2 text-[12px] leading-relaxed text-[#e9edef]">
              <p className="whitespace-pre-wrap">{msg}</p>
              <div className="mt-1 flex items-center justify-end gap-1 font-mono-num text-[9px] text-[#a7dcd1]">
                <span>Just now</span>
                <CheckCheck className="h-3 w-3 text-[#53bdeb]" />
              </div>
            </div>
          </div>

          {/* Stip Resolution Actions */}
          {isAwaiting && (
            <div className="flex flex-wrap items-center gap-2 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 px-4 py-3">
              {isPresetD && (
                <button
                  type="button"
                  disabled={isUploadingStip}
                  onClick={onSimulatePresetDPage2}
                  className="press-btn inline-flex flex-1 items-center justify-center gap-1.5 rounded-md border border-emerald-400/45 bg-emerald-500/20 px-3 py-2 text-[12px] font-semibold text-emerald-100 hover:bg-emerald-500/30 disabled:opacity-45"
                >
                  {isUploadingStip ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <FilePlus2 className="h-3.5 w-3.5" />
                  )}
                  <span>
                    {isUploadingStip
                      ? "Merging and re-auditing"
                      : "Upload Page 2 to resolve"}
                  </span>
                </button>
              )}

              <input
                ref={fileRef}
                type="file"
                accept=".pdf,application/pdf"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onUploadStipFile(f);
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                disabled={isUploadingStip}
                onClick={() => fileRef.current?.click()}
                className="press-btn inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-[12px] font-medium text-slate-200 hover:border-[var(--border-strong)] hover:text-white disabled:opacity-45"
              >
                <Upload className="h-3.5 w-3.5" />
                Attach stip PDF
              </button>
            </div>
          )}

          {/* Compact Transition Timeline */}
          {chaseState.audit_log && chaseState.audit_log.length > 0 && (
            <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/40 px-4 py-2.5">
              <p className="mb-1.5 font-mono-num text-[9.5px] uppercase tracking-wider text-[var(--text-muted)]">
                State transitions
              </p>
              <ol className="space-y-1 font-mono-num text-[10px] text-[var(--text-secondary)]">
                {chaseState.audit_log.slice(-4).map((entry, i) => (
                  <li key={`${entry}-${i}`} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400/80" />
                    <span className="break-words">{entry}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
