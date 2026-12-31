"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertOctagon,
  Download,
  FileText,
  FlaskConical,
  ListOrdered,
  ShieldCheck,
} from "lucide-react";
import TopBar from "@/components/TopBar";
import DocumentViewer, { type HighlightTarget } from "@/components/DocumentViewer";
import VerdictPanel from "@/components/VerdictPanel";
import SpreadTable from "@/components/SpreadTable";
import ChaseDrawer from "@/components/ChaseDrawer";
import LedgerTab from "@/components/LedgerTab";
import EvalStackTab from "@/components/EvalStackTab";
import EvalFooter from "@/components/EvalFooter";
import {
  fetchHealth,
  streamAnalyze,
  uploadStip,
  type AnalysisResponse,
  type AnalyzePresetId,
  type BBox,
  type HealthInfo,
  type PresetId,
  type SSEStage,
  type TransactionRow,
} from "@/lib/api";

type RightTab = "forensics" | "ledger" | "eval";
type MobilePane = "document" | "panel";

export default function WorkbenchPage() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [activePreset, setActivePreset] = useState<AnalyzePresetId | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploadingStip, setIsUploadingStip] = useState(false);
  const [sseStage, setSseStage] = useState<SSEStage | null>(null);
  const [sseMessage, setSseMessage] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [currentPage, setCurrentPage] = useState(1);
  const [highlight, setHighlight] = useState<HighlightTarget | null>(null);
  const [debtService, setDebtService] = useState("4500");
  const [rightTab, setRightTab] = useState<RightTab>("forensics");
  const [mobilePane, setMobilePane] = useState<MobilePane>("document");

  const abortRef = useRef<AbortController | null>(null);
  const healthFetchedRef = useRef(false);

  const allAnomalies = useMemo(
    () => (analysis ? analysis.layers.flatMap((l) => l.anomalies) : []),
    [analysis]
  );

  const runAnalysis = useCallback(
    async (opts: { preset?: AnalyzePresetId; file?: File }) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      setErrorMsg(null);
      setIsLoading(true);
      setHighlight(null);
      setSseStage("extracting");
      setSseMessage("Uploading document and starting pipeline");
      setActivePreset(opts.preset ?? null);
      setRightTab("forensics");

      // Wake/query backend health lazily only when the user actually runs an analysis
      if (!healthFetchedRef.current) {
        healthFetchedRef.current = true;
        fetchHealth()
          .then(setHealth)
          .catch(() => {
            healthFetchedRef.current = false;
          });
      }

      try {
        const res = await streamAnalyze({
          preset: opts.preset,
          file: opts.file,
          monthlyDebtService: debtService,
          signal: ctrl.signal,
          onEvent: (ev) => {
            setSseStage(ev.stage);
            setSseMessage(ev.message);
          },
        });
        setAnalysis(res);
        const firstCrit = res.layers
          .flatMap((l) => l.anomalies)
          .find((a) => a.severity === "critical" && a.bbox);
        setCurrentPage(firstCrit?.bbox?.page ?? 1);
      } catch (err) {
        if ((err as Error).name === "AbortError") return;
        setSseStage("error");
        setErrorMsg((err as Error).message || "Failed to run analysis");
      } finally {
        setIsLoading(false);
      }
    },
    [debtService]
  );

  const handleFocusBoxes = useCallback((boxes: BBox[], label: string, color = "#38bdf8") => {
    if (!boxes.length) return;
    setCurrentPage(boxes[0].page);
    setHighlight({ boxes, label, color, pulseKey: Date.now() });
    setMobilePane("document");
  }, []);

  const handleSelectRowFromCanvas = useCallback((row: TransactionRow) => {
    setHighlight({
      boxes: [row.bbox],
      label: `${row.date} · ${row.description}`,
      color: row.reconciled ? "#38bdf8" : "#f43f5e",
      pulseKey: Date.now(),
    });
    setRightTab("ledger");
  }, []);

  const handleStipUpload = useCallback(
    async (opts: { file?: File; usePresetDPage2?: boolean }) => {
      if (!analysis) return;
      setIsUploadingStip(true);
      setErrorMsg(null);
      try {
        const updated = await uploadStip({
          applicationId: analysis.application_id,
          file: opts.file,
          usePresetDPage2: opts.usePresetDPage2,
        });
        setAnalysis(updated);
        setHighlight(null);
        setCurrentPage(2 <= updated.pages.length ? 2 : 1);
      } catch (err) {
        setErrorMsg((err as Error).message || "Failed to merge stip page");
      } finally {
        setIsUploadingStip(false);
      }
    },
    [analysis]
  );

  const exportAuditJson = useCallback(() => {
    if (!analysis) return;
    const blob = new Blob([JSON.stringify(analysis, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${analysis.application_id}_audit.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [analysis]);

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[var(--bg-canvas)] text-slate-100">
      <TopBar
        activePreset={
          activePreset && activePreset !== "L4" && activePreset !== "CM"
            ? (activePreset as PresetId)
            : null
        }
        isLoading={isLoading}
        sseStage={sseStage}
        sseMessage={sseMessage}
        health={health}
        onSelectPreset={(id) => runAnalysis({ preset: id })}
        onUploadFile={(file) => runAnalysis({ file })}
      />

      {errorMsg && (
        <div className="flex items-center justify-between gap-2 border-b border-rose-500/35 bg-rose-950/60 px-4 py-1.5 text-[12px] text-rose-100">
          <div className="flex items-center gap-2">
            <AlertOctagon className="h-3.5 w-3.5 shrink-0 text-rose-400" />
            <span>{errorMsg}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorMsg(null)}
            className="font-mono-num text-[10.5px] text-rose-300 hover:text-white"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Mobile Pane Switcher */}
      <div className="flex border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 md:hidden">
        <div className="grid w-full grid-cols-2 gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5">
          <button
            type="button"
            onClick={() => setMobilePane("document")}
            className={`inline-flex items-center justify-center gap-1.5 rounded py-1 text-[12px] font-medium ${
              mobilePane === "document" ? "bg-[var(--bg-hover)] text-white" : "text-[var(--text-secondary)]"
            }`}
          >
            <FileText className="h-3.5 w-3.5" />
            Document
          </button>
          <button
            type="button"
            onClick={() => setMobilePane("panel")}
            className={`inline-flex items-center justify-center gap-1.5 rounded py-1 text-[12px] font-medium ${
              mobilePane === "panel" ? "bg-[var(--bg-hover)] text-white" : "text-[var(--text-secondary)]"
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            Inspector
          </button>
        </div>
      </div>

      {/* Main Split-Screen Evidence Workbench (55% Optical Viewer | 45% Forensic Inspector) */}
      <main className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden md:grid-cols-[55fr_45fr]">
        <div className={`min-h-0 overflow-hidden ${mobilePane === "panel" ? "hidden md:block" : "block"}`}>
          <DocumentViewer
            pages={analysis?.pages ?? []}
            transactions={analysis?.transactions ?? []}
            anomalies={allAnomalies}
            copyMovePairs={analysis?.copy_move_pairs ?? []}
            currentPage={currentPage}
            onPageChange={setCurrentPage}
            highlight={highlight}
            isLoading={isLoading}
            sseMessage={sseMessage}
            documentName={analysis?.document_name ?? ""}
            onSelectPreset={(id) => runAnalysis({ preset: id })}
            onUploadFile={(file) => runAnalysis({ file })}
            onHoverSelectRow={handleSelectRowFromCanvas}
          />
        </div>

        <aside
          className={`flex min-h-0 flex-col overflow-hidden bg-[var(--bg-canvas)] ${
            mobilePane === "document" ? "hidden md:flex" : "flex"
          }`}
        >
          {/* Inspector Tab Bar */}
          <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2">
            <div className="flex items-center gap-1">
              {(
                [
                  { id: "forensics" as RightTab, label: "Forensics", Icon: ShieldCheck, disabled: false },
                  { id: "ledger" as RightTab, label: "Ledger", Icon: ListOrdered, disabled: !analysis, badge: analysis?.transactions.length },
                  { id: "eval" as RightTab, label: "Eval & Stack", Icon: FlaskConical, disabled: false },
                ] as const
              ).map((tab) => {
                const TIcon = tab.Icon;
                const active = rightTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    disabled={tab.disabled}
                    onClick={() => setRightTab(tab.id)}
                    className={`press-btn inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 text-[11.5px] font-medium disabled:opacity-35 ${
                      active
                        ? "bg-[var(--bg-elevated)] text-white ring-1 ring-inset ring-[var(--border-strong)]"
                        : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]/50 hover:text-slate-100"
                    }`}
                  >
                    <TIcon className={`h-3.5 w-3.5 ${active ? "text-sky-300" : ""}`} />
                    {tab.label}
                    {"badge" in tab && tab.badge !== undefined && (
                      <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
                        {tab.badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            {analysis && (
              <button
                type="button"
                onClick={exportAuditJson}
                title="Download full Forensic Audit JSON"
                className="press-btn inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[10.5px] font-medium text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-white"
              >
                <Download className="h-3 w-3" />
                Export JSON
              </button>
            )}
          </div>

          <div className="min-h-0 flex-1 space-y-3.5 overflow-y-auto p-3.5 sm:p-4">
            {isLoading && !analysis ? (
              /* Clean structural skeleton during initial load */
              <div className="space-y-3.5">
                <div className="h-[140px] rounded-xl border border-[var(--border-subtle)] skeleton-shimmer" />
                <div className="h-[220px] rounded-xl border border-[var(--border-subtle)] skeleton-shimmer" />
                <div className="h-[160px] rounded-xl border border-[var(--border-subtle)] skeleton-shimmer" />
              </div>
            ) : rightTab === "eval" ? (
              <EvalStackTab onLoadPreset={(id) => runAnalysis({ preset: id })} />
            ) : rightTab === "ledger" && analysis ? (
              <LedgerTab
                transactions={analysis.transactions}
                documentName={analysis.document_name}
                onFocusRow={(box, label, color) => handleFocusBoxes([box], label, color)}
              />
            ) : analysis ? (
              <>
                <VerdictPanel
                  verdict={analysis.verdict}
                  riskScore={analysis.risk_score}
                  layers={analysis.layers}
                  activePlugins={analysis.active_plugins}
                  hardwareMode={analysis.hardware_mode}
                  onFocusBox={(boxes, label, color) => handleFocusBoxes(boxes, label, color)}
                />

                <SpreadTable
                  metrics={analysis.spread_metrics}
                  debtService={debtService}
                  onDebtServiceChange={setDebtService}
                  onFocusCitations={(boxes, label) => handleFocusBoxes(boxes, label, "#38bdf8")}
                />

                <ChaseDrawer
                  chaseState={analysis.chase_state}
                  isUploadingStip={isUploadingStip}
                  isPresetD={activePreset === "D"}
                  onSimulatePresetDPage2={() => handleStipUpload({ usePresetDPage2: true })}
                  onUploadStipFile={(file) => handleStipUpload({ file })}
                />
              </>
            ) : (
              /* Informative empty state teaching the workflow */
              <div className="flex h-full min-h-[280px] flex-col items-center justify-center rounded-xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-surface)]/45 px-6 text-center">
                <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)] text-sky-300">
                  <ShieldCheck className="h-5 w-5" />
                </div>
                <p className="text-[14px] font-semibold text-slate-100">
                  Inspector ready
                </p>
                <p className="mt-1 max-w-[34ch] text-[12px] leading-relaxed text-[var(--text-secondary)]">
                  Pick a preset or drop a statement on the left. Click any anomaly, metric, or row to highlight exact normalized coordinates.
                </p>
                <button
                  type="button"
                  onClick={() => setRightTab("eval")}
                  className="press-btn mt-4 rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-3 py-1.5 text-[11.5px] font-medium text-slate-200 hover:bg-[var(--bg-hover)] hover:text-white"
                >
                  Open Eval & Stack
                </button>
              </div>
            )}
          </div>
        </aside>
      </main>

      <EvalFooter metrics={analysis?.eval_metrics ?? null} />
    </div>
  );
}
