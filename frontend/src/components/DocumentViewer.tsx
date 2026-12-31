"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  ExternalLink,
  Eye,
  FileText,
  Flame,
  Keyboard,
  Loader2,
  Maximize2,
  Minus,
  Plus,
  ScanLine,
  ShieldAlert,
  Upload,
  Zap,
} from "lucide-react";
import type { Anomaly, BBox, ClonePairSchema, PageAsset, PresetId, TransactionRow } from "@/lib/api";
import { resolveArtifactUrl } from "@/lib/api";

type HeatmapMode = "off" | "ela" | "ghost" | "srm" | "neural" | "adcd" | "unet";

export interface HighlightTarget {
  boxes: BBox[];
  label?: string;
  color?: string;
  pulseKey: number;
}

interface DocumentViewerProps {
  pages: PageAsset[];
  transactions: TransactionRow[];
  anomalies: Anomaly[];
  copyMovePairs?: ClonePairSchema[];
  currentPage: number;
  onPageChange: (page: number) => void;
  highlight: HighlightTarget | null;
  isLoading: boolean;
  sseMessage: string;
  documentName: string;
  onSelectPreset: (id: PresetId) => void;
  onUploadFile: (file: File) => void;
  onHoverSelectRow?: (row: TransactionRow) => void;
}

/** Draw clean L-bracket corners around a forensic anomaly without covering interior digits. */
function drawCornerBrackets(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  len: number
) {
  const c = Math.max(4, Math.min(len, w * 0.35, h * 0.38));
  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + c);
  ctx.lineTo(x, y);
  ctx.lineTo(x + c, y);
  // Top-right
  ctx.moveTo(x + w - c, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + c);
  // Bottom-right
  ctx.moveTo(x + w, y + h - c);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - c, y + h);
  // Bottom-left
  ctx.moveTo(x + c, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - c);
  ctx.stroke();
}

const STATIC_SAMPLES = [
  { file: "preset_a_clean.pdf", label: "Preset A (Clean PDF)", dot: "bg-emerald-400" },
  { file: "preset_b_vector_edit.pdf", label: "Preset B (Vector Edit)", dot: "bg-rose-400" },
  { file: "preset_c_photo_splice.jpg", label: "Preset C (Photo Splice)", dot: "bg-amber-400" },
  { file: "preset_d_missing_page.pdf", label: "Preset D (Missing P2)", dot: "bg-sky-400" },
  { file: "preset_d_missing_page2.pdf", label: "Preset D (Page 2)", dot: "bg-sky-300" },
  { file: "eval_l4_domain_risk.pdf", label: "L4 Risk PDF", dot: "bg-orange-400" },
  { file: "eval_copy_move_clone.jpg", label: "Copy-Move JPG", dot: "bg-violet-400" },
];
const SAMPLE_FILE_SET = new Set(STATIC_SAMPLES.map((s) => s.file));

export default function DocumentViewer({
  pages,
  transactions,
  anomalies,
  copyMovePairs = [],
  currentPage,
  onPageChange,
  highlight,
  isLoading,
  sseMessage,
  documentName,
  onSelectPreset,
  onUploadFile,
  onHoverSelectRow,
}: DocumentViewerProps) {
  const [showRows, setShowRows] = useState(true);
  const [showFlags, setShowFlags] = useState(true);
  const [heatmapMode, setHeatmapMode] = useState<HeatmapMode>("off");
  const [elaOpacity, setElaOpacity] = useState(0.65);
  const [zoom, setZoom] = useState(1.0);
  const [isDragOver, setIsDragOver] = useState(false);
  const [showKeys, setShowKeys] = useState(false);
  const [hoveredRow, setHoveredRow] = useState<{ row: TransactionRow; x: number; y: number } | null>(null);

  const stageRef = useRef<HTMLDivElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [imgSize, setImgSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [fitBaseW, setFitBaseW] = useState<number>(720);
  const [loadElapsedS, setLoadElapsedS] = useState(0);
  const pulseStartRef = useRef<number>(0);

  useEffect(() => {
    if (!isLoading) {
      setLoadElapsedS(0);
      return;
    }
    const t0 = performance.now();
    const id = window.setInterval(() => {
      setLoadElapsedS((performance.now() - t0) / 1000);
    }, 200);
    return () => window.clearInterval(id);
  }, [isLoading]);

  const activePage = useMemo(
    () => pages.find((p) => p.page === currentPage) || pages[0] || null,
    [pages, currentPage]
  );

  const pageRows = useMemo(
    () => transactions.filter((t) => t.page === (activePage?.page ?? 1)),
    [transactions, activePage]
  );
  const pageAnomalies = useMemo(
    () => anomalies.filter((a) => a.bbox && a.bbox.page === (activePage?.page ?? 1)),
    [anomalies, activePage]
  );
  const pageClones = useMemo(
    () => copyMovePairs.filter((c) => c.page === (activePage?.page ?? 1)),
    [copyMovePairs, activePage]
  );
  const firstCritical = useMemo(
    () => anomalies.find((a) => a.severity === "critical" && a.bbox) || anomalies.find((a) => a.bbox) || null,
    [anomalies]
  );

  const activeHeatmapUrl = useMemo(() => {
    if (!activePage || heatmapMode === "off") return null;
    if (heatmapMode === "ela") return activePage.ela_url;
    if (heatmapMode === "ghost") return activePage.ghost_url || null;
    if (heatmapMode === "srm") return activePage.srm_url || null;
    if (heatmapMode === "neural") return activePage.neural_url || null;
    if (heatmapMode === "adcd") return activePage.adcd_url || null;
    if (heatmapMode === "unet") return activePage.unet_url || null;
    return null;
  }, [activePage, heatmapMode]);

  const activeHighlights = useMemo(() => {
    if (!highlight || !activePage) return [];
    return highlight.boxes.filter((b) => b.page === activePage.page);
  }, [highlight, activePage]);

  // Reset heatmap & zoom when switching to a different document
  const prevDocRef = useRef<string>(documentName);
  useEffect(() => {
    if (prevDocRef.current !== documentName) {
      prevDocRef.current = documentName;
      setHeatmapMode("off");
      setZoom(1.0);
      setHoveredRow(null);
    }
  }, [documentName]);

  // Reset heatmap if active mode is unavailable on newly loaded document
  useEffect(() => {
    if (heatmapMode === "adcd" && !activePage?.adcd_url) setHeatmapMode("off");
    if (heatmapMode === "unet" && !activePage?.unet_url) setHeatmapMode("off");
  }, [activePage?.adcd_url, activePage?.unet_url, heatmapMode]);

  // Track stage inner width so Fit (100%) and Zoom (60%-200%) truly scale the page
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const measure = () => {
      const pad = window.innerWidth >= 640 ? 48 : 32;
      const avail = Math.max(320, Math.min(780, Math.floor(stage.clientWidth - pad)));
      setFitBaseW(avail);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(stage);
    return () => ro.disconnect();
  }, []);

  // Smoothly scroll highlighted box into center view
  useEffect(() => {
    if (!highlight) return;
    pulseStartRef.current = performance.now();
    if (!activeHighlights.length || !stageRef.current || !imgRef.current) return;
    const first = activeHighlights[0];
    const targetY = first.y0 * imgRef.current.clientHeight;
    const container = stageRef.current;
    container.scrollTo({
      top: Math.max(0, targetY - container.clientHeight * 0.36 + 28),
      behavior: "smooth",
    });
  }, [highlight, activeHighlights]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const k = e.key.toLowerCase();
      if (e.key === "ArrowLeft" && currentPage > 1) onPageChange(currentPage - 1);
      else if (e.key === "ArrowRight" && currentPage < pages.length) onPageChange(currentPage + 1);
      else if (k === "e") setHeatmapMode((m) => (m === "ela" ? "off" : "ela"));
      else if (k === "g" && activePage?.ghost_url) setHeatmapMode((m) => (m === "ghost" ? "off" : "ghost"));
      else if (k === "s" && activePage?.srm_url) setHeatmapMode((m) => (m === "srm" ? "off" : "srm"));
      else if (k === "n" && activePage?.neural_url) setHeatmapMode((m) => (m === "neural" ? "off" : "neural"));
      else if (k === "a" && activePage?.adcd_url) setHeatmapMode((m) => (m === "adcd" ? "off" : "adcd"));
      else if (k === "u" && activePage?.unet_url) setHeatmapMode((m) => (m === "unet" ? "off" : "unet"));
      else if (k === "r") setShowRows((v) => !v);
      else if (k === "f") setShowFlags((v) => !v);
      else if (e.key === "=" || e.key === "+") setZoom((z) => Math.min(2.0, Math.round((z + 0.15) * 100) / 100));
      else if (e.key === "-") setZoom((z) => Math.max(0.6, Math.round((z - 0.15) * 100) / 100));
      else if (e.key === "0") setZoom(1.0);
      else if (e.key === "?") setShowKeys((v) => !v);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [currentPage, pages.length, onPageChange, activePage]);

  // Pixel-locked canvas sizing via ResizeObserver (tracks zoom cleanly)
  useEffect(() => {
    const img = imgRef.current;
    if (!img) return;
    const sync = () => {
      const rect = img.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setImgSize({ w: rect.width, h: rect.height });
      }
    };
    sync();
    const ro = new ResizeObserver(sync);
    ro.observe(img);
    return () => ro.disconnect();
  }, [activePage?.image_url, zoom]);

  // Interactive hover detection over extracted transaction rows
  const handleStageMouseMove = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      if (!imgRef.current || !showRows || !pageRows.length) {
        if (hoveredRow) setHoveredRow(null);
        return;
      }
      const rect = imgRef.current.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / rect.width;
      const ny = (e.clientY - rect.top) / rect.height;
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) {
        if (hoveredRow) setHoveredRow(null);
        return;
      }
      const hit = pageRows.find(
        (tx) => nx >= tx.bbox.x0 && nx <= tx.bbox.x1 && ny >= tx.bbox.y0 && ny <= tx.bbox.y1
      );
      if (hit) {
        setHoveredRow({ row: hit, x: e.clientX - rect.left, y: e.clientY - rect.top });
      } else if (hoveredRow) {
        setHoveredRow(null);
      }
    },
    [pageRows, showRows, hoveredRow]
  );

  const handleStageClick = useCallback(() => {
    if (hoveredRow && onHoverSelectRow) {
      onHoverSelectRow(hoveredRow.row);
    }
  }, [hoveredRow, onHoverSelectRow]);

  // Render crisp HTML5 Canvas forensic overlays
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || imgSize.w === 0 || imgSize.h === 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(imgSize.w * dpr);
    canvas.height = Math.round(imgSize.h * dpr);
    canvas.style.width = `${imgSize.w}px`;
    canvas.style.height = `${imgSize.h}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    const draw = (now: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, imgSize.w, imgSize.h);
      const W = imgSize.w;
      const H = imgSize.h;

      // 1. Extracted Transaction Rows (hairline subtle wash; stronger on hover)
      if (showRows) {
        ctx.save();
        for (const tx of pageRows) {
          const x = tx.bbox.x0 * W;
          const y = tx.bbox.y0 * H;
          const bw = Math.max(2, (tx.bbox.x1 - tx.bbox.x0) * W);
          const bh = Math.max(2, (tx.bbox.y1 - tx.bbox.y0) * H);
          const isHov = hoveredRow?.row.row_id === tx.row_id;
          ctx.fillStyle = !tx.reconciled
            ? "rgba(244, 63, 94, 0.10)"
            : isHov
            ? "rgba(56, 189, 248, 0.14)"
            : "rgba(56, 189, 248, 0.03)";
          ctx.strokeStyle = !tx.reconciled
            ? "rgba(244, 63, 94, 0.65)"
            : isHov
            ? "rgba(56, 189, 248, 0.85)"
            : "rgba(56, 189, 248, 0.22)";
          ctx.lineWidth = isHov ? 1.5 : 0.85;
          ctx.fillRect(x, y, bw, bh);
          ctx.strokeRect(x, y, bw, bh);
        }
        ctx.restore();
      }

      // 2. Tamper & Domain Flags (clean L-brackets + non-overlapping outer tags)
      if (showFlags) {
        ctx.save();
        ctx.font = '600 9.5px "IBM Plex Mono", ui-monospace, monospace';
        const placedRects: { x: number; y: number; w: number; h: number }[] = [];
        const overlaps = (
          a: { x: number; y: number; w: number; h: number },
          b: { x: number; y: number; w: number; h: number }
        ) => a.x < b.x + b.w + 3 && a.x + a.w + 3 > b.x && a.y < b.y + b.h + 3 && a.y + a.h + 3 > b.y;

        const shortLabel = (a: Anomaly): string => {
          const prefix = a.layer.split("_")[0];
          const t = a.title;
          if (/font outlier/i.test(t)) return `${prefix} Font`;
          if (/baseline y-drift/i.test(t)) {
            const m = /([0-9.]+pt)/i.exec(t);
            return `${prefix} Drift ${m ? m[1] : ""}`.trim();
          }
          if (/running balance break/i.test(t)) {
            const m = /(Δ\s*\$[0-9,.]+)/.exec(t);
            return `${prefix} ${m ? m[1] : "Math break"}`;
          }
          if (/ela compression/i.test(t)) {
            const m = /(Z=[0-9.]+σ)/.exec(t);
            return `${prefix} ELA ${m ? m[1] : "splice"}`;
          }
          if (/adcd-net/i.test(t)) {
            const m = /([0-9]+%)/.exec(t);
            return `${prefix} ADCD ${m ? m[1] : "hit"}`;
          }
          if (/unetr34/i.test(t)) {
            const m = /([0-9]+%)/.exec(t);
            return `${prefix} UNet ${m ? m[1] : "hit"}`;
          }
          if (/dualnet|forensiccnn/i.test(t)) {
            const m = /([0-9]+%)/.exec(t);
            return `${prefix} CNN ${m ? m[1] : "hit"}`;
          }
          if (/copy-move/i.test(t)) return `${prefix} Clone`;
          if (/sunday/i.test(t)) return `${prefix} Sunday`;
          if (/round-number/i.test(t)) return `${prefix} Round $1k`;
          if (/mca/i.test(t)) return `${prefix} MCA`;
          if (/date range/i.test(t)) return `${prefix} Gap`;
          if (/balance jump/i.test(t)) return `${prefix} Jump`;
          return `${prefix} ${t.slice(0, 14)}`;
        };

        // Pass 1: crisp fill + hairline dashed outline + bold L-brackets
        for (const a of pageAnomalies) {
          if (!a.bbox) continue;
          const x = a.bbox.x0 * W;
          const y = a.bbox.y0 * H;
          const bw = Math.max(6, (a.bbox.x1 - a.bbox.x0) * W);
          const bh = Math.max(6, (a.bbox.y1 - a.bbox.y0) * H);
          const isCrit = a.severity === "critical";
          const col = isCrit ? "#f43f5e" : "#f59e0b";
          ctx.fillStyle = isCrit ? "rgba(244, 63, 94, 0.11)" : "rgba(245, 158, 11, 0.09)";
          ctx.fillRect(x, y, bw, bh);
          ctx.strokeStyle = isCrit ? "rgba(244, 63, 94, 0.45)" : "rgba(245, 158, 11, 0.45)";
          ctx.lineWidth = 1;
          ctx.strokeRect(x, y, bw, bh);
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.1;
          drawCornerBrackets(ctx, x, y, bw, bh, 10);
        }

        // Pass 2: collision-free pills tucked strictly outside numeric ink whenever possible
        for (const a of pageAnomalies) {
          if (!a.bbox) continue;
          const x = a.bbox.x0 * W;
          const y = a.bbox.y0 * H;
          const bw = Math.max(6, (a.bbox.x1 - a.bbox.x0) * W);
          const bh = Math.max(6, (a.bbox.y1 - a.bbox.y0) * H);
          const isCrit = a.severity === "critical";
          const tag = shortLabel(a);
          const tw = ctx.measureText(tag).width + 10;
          const th = 15;
          const rightAlign = x + bw - tw;
          const isTopZone = y < H * 0.30;
          const isBottomZone = y + bh > H * 0.78;
          const optAbove = { x: Math.min(Math.max(4, rightAlign), W - tw - 4), y: y - th - 8 };
          const optAboveLeft = { x: Math.min(Math.max(4, x), W - tw - 4), y: y - th - 8 };
          const optBelow = { x: Math.min(Math.max(4, rightAlign), W - tw - 4), y: y + bh + 8 };
          const optBelowLeft = { x: Math.min(Math.max(4, x), W - tw - 4), y: y + bh + 8 };
          const optLeft = { x: x - tw - 11, y: y + (bh - th) / 2 };
          const optRight = { x: x + bw + 11, y: y + (bh - th) / 2 };
          const ordered = isBottomZone
            ? [optBelow, optBelowLeft, optRight, optLeft, optAbove, optAboveLeft]
            : isTopZone
            ? [optAbove, optAboveLeft, optLeft, optBelow, optRight, optBelowLeft]
            : [optLeft, optAbove, optBelow, optRight, optAboveLeft, optBelowLeft];
          const candidates = ordered.filter(
            (c) => c.y >= 3 && c.y + th <= H - 3 && c.x >= 3 && c.x + tw <= W - 3
          );

          const chosen =
            candidates.find((c) => placedRects.every((p) => !overlaps({ ...c, w: tw, h: th }, p))) ||
            candidates[0] || { x: Math.max(4, Math.min(W - tw - 4, x)), y: Math.max(4, y - th - 6) };

          placedRects.push({ ...chosen, w: tw, h: th });
          // Rounded micro-pill
          const r = 3;
          ctx.beginPath();
          ctx.roundRect(chosen.x, chosen.y, tw, th, r);
          ctx.fillStyle = isCrit ? "rgba(15, 10, 14, 0.90)" : "rgba(18, 13, 8, 0.90)";
          ctx.fill();
          ctx.strokeStyle = isCrit ? "rgba(244, 63, 94, 0.85)" : "rgba(245, 158, 11, 0.85)";
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.fillStyle = isCrit ? "#ffe4e6" : "#fef3c7";
          ctx.fillText(tag, chosen.x + 5, chosen.y + 10.6);
        }
        ctx.restore();
      }

      // 2b. Copy-Move Clone Connectors
      if (showFlags && pageClones.length > 0) {
        ctx.save();
        for (const cp of pageClones) {
          const sx = cp.src.x0 * W;
          const sy = cp.src.y0 * H;
          const sw = Math.max(4, (cp.src.x1 - cp.src.x0) * W);
          const sh = Math.max(4, (cp.src.y1 - cp.src.y0) * H);
          const dx = cp.dst.x0 * W;
          const dy = cp.dst.y0 * H;
          const dh = Math.max(4, (cp.dst.y1 - cp.dst.y0) * H);
          ctx.strokeStyle = "#a78bfa";
          ctx.fillStyle = "rgba(167, 139, 250, 0.14)";
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 3]);
          ctx.fillRect(sx, sy, sw, sh);
          ctx.strokeRect(sx, sy, sw, sh);
          ctx.beginPath();
          ctx.moveTo(sx, sy + sh / 2);
          ctx.quadraticCurveTo(Math.max(12, sx - 36), (sy + dy + sh) / 2, dx, dy + dh / 2);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 3. Smooth Click-to-Highlight Pulse Ring
      const elapsed = Math.max(0, now - pulseStartRef.current);
      const keepAnimating = activeHighlights.length > 0 && elapsed < 2400;

      if (activeHighlights.length > 0) {
        const pulse = keepAnimating ? 0.5 + 0.5 * Math.sin(elapsed / 120) : 0.25;
        const baseColor = highlight?.color || "#38bdf8";

        ctx.save();
        for (const bb of activeHighlights) {
          const pad = 3.5 + (keepAnimating ? pulse * 3.0 : 1.0);
          const x = bb.x0 * W;
          const y = bb.y0 * H;
          const bw = Math.max(6, (bb.x1 - bb.x0) * W);
          const bh = Math.max(6, (bb.y1 - bb.y0) * H);
          ctx.strokeStyle = baseColor;
          ctx.globalAlpha = keepAnimating ? 0.55 + 0.45 * pulse : 0.85;
          ctx.lineWidth = 2.0 + pulse * 1.1;
          ctx.strokeRect(x - pad, y - pad, bw + pad * 2, bh + pad * 2);
          // Subtle fill so underlying figures remain razor-sharp while pulsing
          ctx.globalAlpha = keepAnimating ? 0.04 + 0.035 * pulse : 0.04;
          ctx.fillStyle = baseColor;
          ctx.fillRect(x, y, bw, bh);
        }
        ctx.restore();
      }

      if (keepAnimating) {
        rafId = requestAnimationFrame(draw);
      }
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [imgSize, pageRows, pageAnomalies, pageClones, activeHighlights, showRows, showFlags, highlight, hoveredRow]);

  const heatModes: { mode: HeatmapMode; label: string; title: string; enabled: boolean; activeCls: string }[] = [
    { mode: "off", label: "Off", title: "Hide forensic heatmap", enabled: true, activeCls: "bg-[var(--bg-hover)] text-white" },
    { mode: "ela", label: "ELA", title: "JPEG Q90 Error Level Analysis (E)", enabled: Boolean(activePage?.ela_url), activeCls: "bg-amber-500/20 text-amber-200" },
    { mode: "ghost", label: "Ghost", title: "Multi-Quality JPEG Ghost Spread (G)", enabled: Boolean(activePage?.ghost_url), activeCls: "bg-orange-500/20 text-orange-200" },
    { mode: "srm", label: "SRM", title: "SRM 5x5 Noise Residual (S)", enabled: Boolean(activePage?.srm_url), activeCls: "bg-emerald-500/20 text-emerald-200" },
    { mode: "neural", label: "CNN", title: "RTX 4060 DualNet v5-R3 Heatmap (N)", enabled: Boolean(activePage?.neural_url), activeCls: "bg-violet-500/20 text-violet-200" },
    ...(activePage?.adcd_url
      ? [{ mode: "adcd" as HeatmapMode, label: "ADCD", title: "MIT ICCV 2025 ADCD-Net DCT Map (A)", enabled: true, activeCls: "bg-rose-500/20 text-rose-200" }]
      : []),
    ...(activePage?.unet_url
      ? [{ mode: "unet" as HeatmapMode, label: "UNet", title: "Apache-2.0 UNetR34 10ch Pixel Map (U)", enabled: true, activeCls: "bg-fuchsia-500/20 text-fuchsia-200" }]
      : []),
  ];

  const renderedW = Math.round(fitBaseW * zoom);

  return (
    <section
      className="relative flex h-full min-h-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-stage)]"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragOver(true);
      }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragOver(false);
        const f = e.dataTransfer.files?.[0];
        if (f) onUploadFile(f);
      }}
    >
      {/* Clean Minimal Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            disabled={!activePage}
            onClick={() => setShowRows((v) => !v)}
            className={`press-btn inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium disabled:cursor-default disabled:opacity-35 ${
              showRows
                ? "border-sky-400/40 bg-sky-400/12 text-sky-200"
                : "border-[var(--border-subtle)] bg-transparent text-[var(--text-secondary)] hover:text-white"
            }`}
          >
            <ScanLine className="h-3 w-3" />
            Rows
          </button>

          <button
            type="button"
            disabled={!activePage}
            onClick={() => setShowFlags((v) => !v)}
            className={`press-btn inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium disabled:cursor-default disabled:opacity-35 ${
              showFlags
                ? "border-rose-400/40 bg-rose-400/12 text-rose-200"
                : "border-[var(--border-subtle)] bg-transparent text-[var(--text-secondary)] hover:text-white"
            }`}
          >
            <ShieldAlert className="h-3 w-3" />
            Flags
            {pageAnomalies.length > 0 && (
              <span className="font-mono-num text-[10px] text-rose-300">
                {pageAnomalies.length}
              </span>
            )}
          </button>

          {/* Segmented Forensic Heatmap Selector */}
          <div className="inline-flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5">
            {heatModes.map((hm) => (
              <button
                key={hm.mode}
                type="button"
                disabled={!hm.enabled}
                onClick={() => setHeatmapMode(hm.mode)}
                title={hm.title}
                className={`press-btn inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono-num text-[10.5px] disabled:opacity-30 ${
                  heatmapMode === hm.mode
                    ? hm.activeCls
                    : "text-[var(--text-secondary)] hover:text-white"
                }`}
              >
                {hm.mode === "ela" && <Flame className="h-2.5 w-2.5" />}
                {hm.label}
              </button>
            ))}
          </div>

          {heatmapMode !== "off" && (
            <label className="ml-0.5 inline-flex items-center gap-1.5 text-[10px] text-[var(--text-secondary)]">
              <Eye className="h-3 w-3" />
              <input
                type="range"
                min={0.2}
                max={0.95}
                step={0.05}
                value={elaOpacity}
                onChange={(e) => setElaOpacity(parseFloat(e.target.value))}
                className="h-1 w-14 accent-amber-400"
                aria-label="Heatmap Opacity"
              />
            </label>
          )}
        </div>

        {/* Right: Jump to First Flag + File Name */}
        <div className="flex items-center gap-2">
          {firstCritical?.bbox && (
            <button
              type="button"
              onClick={() => {
                if (!firstCritical.bbox) return;
                onPageChange(firstCritical.bbox.page);
                pulseStartRef.current = performance.now();
              }}
              className="press-btn inline-flex items-center gap-1 rounded-md border border-rose-400/35 bg-rose-400/10 px-2 py-1 font-mono-num text-[10px] font-medium text-rose-200 hover:bg-rose-400/20"
            >
              <Crosshair className="h-3 w-3" />
              Focus P{firstCritical.bbox.page}
            </button>
          )}
          {activePage && (
            <span className="hidden rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1.5 py-0.5 font-mono-num text-[10.5px] text-[var(--text-muted)] xl:inline">
              Z{" "}
              <span className={activePage.ela_max_z >= 4.8 ? "text-rose-400" : "text-[var(--text-secondary)]"}>
                {activePage.ela_max_z.toFixed(1)}σ
              </span>
            </span>
          )}
        </div>
      </div>

      {/* Main Optical Drafting Stage */}
      <div
        ref={stageRef}
        className={`optical-grid relative flex-1 overflow-auto p-4 sm:p-6 ${
          isDragOver ? "ring-2 ring-inset ring-sky-400/70" : ""
        }`}
      >
        {/* Live Scan-Beam Loading Overlay */}
        {isLoading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#07090d]/82 px-6 backdrop-blur-[2px]" style={{ zIndex: "var(--z-popover)" }}>
            <div className="pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-sky-400/70 scan-beam" />
            <div className="flex h-11 w-11 items-center justify-center rounded-full border border-sky-400/40 bg-sky-400/12 text-sky-300">
              {loadElapsedS >= 2.5 ? (
                <Zap className="h-5 w-5 animate-pulse text-emerald-300" />
              ) : (
                <Loader2 className="h-5 w-5 animate-spin" />
              )}
            </div>
            <div className="max-w-sm text-center">
              <p className="text-[13px] font-semibold text-slate-100">
                {loadElapsedS >= 2.5
                  ? "Activating on-demand GPU…"
                  : "Auditing document across 4 layers"}
              </p>
              <p className="mt-1 font-mono-num text-[11px] text-sky-300">
                {sseMessage || "Initializing pipeline"} · {loadElapsedS.toFixed(1)}s
              </p>
              {loadElapsedS >= 2.5 && (
                <p className="mt-1.5 text-[10.5px] leading-relaxed text-[var(--text-secondary)]">
                  First request wakes the serverless Tesla T4 (~10–15s). It sleeps back to $0/hr after 60s idle to save cost.
                </p>
              )}
            </div>
          </div>
        )}

        {activePage ? (
          <div className="mx-auto flex min-w-fit flex-col items-center gap-2.5">
            {/* Subtle Document Spec Header */}
            <div
              className="flex shrink-0 items-center justify-between gap-3 px-0.5 font-mono-num text-[10.5px] text-[var(--text-muted)]"
              style={{ width: `${renderedW}px` }}
            >
              <span className="min-w-0 flex-1 truncate text-[var(--text-secondary)]">
                {documentName}
              </span>
              {SAMPLE_FILE_SET.has(documentName.split(" ")[0]) && (
                <a
                  href={`/samples/${documentName.split(" ")[0]}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  title="Open raw synthetic sample file (zero GPU cost)"
                  className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-sky-300 hover:border-sky-400/50 hover:text-sky-200"
                >
                  Open original <ExternalLink className="h-2.5 w-2.5" />
                </a>
              )}
              <span className="shrink-0 whitespace-nowrap">
                {activePage.width}×{activePage.height} · 150 DPI
                {activePage.neural_max_prob ? ` · CNN ${(activePage.neural_max_prob * 100).toFixed(0)}%` : ""}
              </span>
            </div>

            {/* Paper Frame + Heatmap + Pixel-Locked Canvas */}
            <div
              ref={frameRef}
              onMouseMove={handleStageMouseMove}
              onMouseLeave={() => setHoveredRow(null)}
              onClick={handleStageClick}
              className={`relative shrink-0 overflow-hidden rounded-sm bg-white ${
                hoveredRow ? "cursor-pointer" : "cursor-default"
              }`}
              style={{
                width: `${renderedW}px`,
                boxShadow: "0 20px 60px rgba(0, 0, 0, 0.72), 0 0 0 1px rgba(226, 232, 240, 0.14)",
              }}
            >
              <img
                ref={imgRef}
                src={resolveArtifactUrl(activePage.image_url)}
                alt={`${documentName} page ${activePage.page}`}
                onLoad={() => {
                  const rect = imgRef.current?.getBoundingClientRect();
                  if (rect) setImgSize({ w: rect.width, h: rect.height });
                }}
                className="block h-auto w-full select-none"
                draggable={false}
              />

              {activeHeatmapUrl && (
                <img
                  src={resolveArtifactUrl(activeHeatmapUrl)}
                  alt={`${heatmapMode.toUpperCase()} forensic heatmap`}
                  style={{ opacity: elaOpacity }}
                  className="pointer-events-none absolute inset-0 h-full w-full"
                  draggable={false}
                />
              )}

              <canvas ref={canvasRef} className="pointer-events-none absolute inset-0" />

              {/* Crisp Hover Transaction Tooltip */}
              {hoveredRow && (
                <div
                  className="pointer-events-none absolute max-w-[260px] rounded-md border border-[var(--border-strong)] bg-[#0b0e14]/95 px-2.5 py-2 text-left text-[10.5px] text-slate-100 backdrop-blur-sm"
                  style={{
                    zIndex: "var(--z-popover)",
                    left: Math.min(Math.max(8, hoveredRow.x + 12), Math.max(8, imgSize.w - 268)),
                    top: Math.max(8, hoveredRow.y - 68),
                  }}
                >
                  <div className="flex items-center justify-between gap-2 font-mono-num text-[9.5px]">
                    <span className="text-[var(--text-secondary)]">{hoveredRow.row.date}</span>
                    <span className={hoveredRow.row.reconciled ? "text-emerald-400" : "text-rose-400 font-semibold"}>
                      {hoveredRow.row.reconciled ? "Balanced" : "Math break"}
                    </span>
                  </div>
                  <p className="mt-0.5 truncate font-medium text-white">
                    {hoveredRow.row.description}
                  </p>
                  <div className="mt-1 flex items-center gap-3 font-mono-num text-[10px]">
                    {Number(hoveredRow.row.debit) > 0 && (
                      <span className="text-rose-300">-{hoveredRow.row.debit}</span>
                    )}
                    {Number(hoveredRow.row.credit) > 0 && (
                      <span className="text-emerald-300">+{hoveredRow.row.credit}</span>
                    )}
                    <span className="ml-auto text-slate-200">Bal {hoveredRow.row.balance}</span>
                  </div>
                </div>
              )}
            </div>
          </div>
        ) : (
          /* Refined Workbench Welcome Canvas */
          <div className="mx-auto flex h-full max-w-xl flex-col items-center justify-center py-6 text-center">
            <input
              ref={fileInputRef}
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
              onClick={() => fileInputRef.current?.click()}
              className="press-btn group mb-6 flex w-full flex-col items-center gap-2.5 rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-surface)]/70 px-8 py-10 hover:border-sky-400/50 hover:bg-sky-400/[0.04]"
            >
              <div className="flex h-11 w-11 items-center justify-center rounded-lg border border-sky-400/30 bg-sky-400/10 text-sky-300">
                <Upload className="h-5 w-5" />
              </div>
              <p className="text-[15px] font-semibold tracking-tight text-slate-100">
                Drop a bank statement to inspect
              </p>
              <p className="max-w-sm text-[12.5px] leading-relaxed text-[var(--text-secondary)]">
                Accepts digital PDFs or photographed JPG/PNG scans. Runs real PDF forensics, ELA + neural splice maps, exact Decimal math, and banking rules locally.
              </p>
            </button>

            <div className="grid w-full grid-cols-1 gap-2 sm:grid-cols-2">
              {[
                {
                  id: "A" as PresetId,
                  title: "Clean Baseline",
                  meta: "PDF · 3 pages · 45 rows",
                  dot: "bg-emerald-400",
                },
                {
                  id: "B" as PresetId,
                  title: "Vector Edit",
                  meta: "2 %%EOF · Courier +$100k",
                  dot: "bg-rose-400",
                },
                {
                  id: "C" as PresetId,
                  title: "Photo Splice",
                  meta: "Q98-on-Q70 skewed scan",
                  dot: "bg-amber-400",
                },
                {
                  id: "D" as PresetId,
                  title: "Missing Page",
                  meta: "Oct 10 to 21 gap · stip chase",
                  dot: "bg-sky-400",
                },
              ].map((card) => (
                <button
                  key={card.id}
                  type="button"
                  onClick={() => onSelectPreset(card.id)}
                  className="press-btn flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-3 text-left hover:border-[var(--border-strong)] hover:bg-[var(--bg-elevated)]"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className={`h-1.5 w-1.5 rounded-full ${card.dot}`} />
                      <span className="text-[12.5px] font-semibold text-slate-100">{card.title}</span>
                    </div>
                    <p className="mt-0.5 pl-3.5 font-mono-num text-[10.5px] text-[var(--text-secondary)]">
                      {card.meta}
                    </p>
                  </div>
                  <span className="font-mono-num text-[11px] font-medium text-[var(--text-muted)]">
                    {card.id}
                  </span>
                </button>
              ))}
            </div>

            {/* Zero-GPU Static Sample File Browser */}
            <div className="mt-4 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]/55 px-3.5 py-2.5 text-left">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
                  <FileText className="h-3 w-3 text-sky-300" />
                  Inspect Raw Sample Documents
                </span>
                <span className="font-mono-num text-[9.5px] text-emerald-400/90">
                  $0 CDN · zero GPU wake
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {STATIC_SAMPLES.map((s) => (
                  <a
                    key={s.file}
                    href={`/samples/${s.file}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    title={`Open /samples/${s.file} in new tab`}
                    className="inline-flex items-center gap-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 font-mono-num text-[10px] text-[var(--text-secondary)] transition-colors hover:border-sky-400/45 hover:text-slate-100"
                  >
                    <span className={`h-1.5 w-1.5 rounded-full ${s.dot}`} />
                    {s.label}
                    <ExternalLink className="h-2.5 w-2.5 opacity-60" />
                  </a>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Docked Bottom Optical Control Strip (never obscures statement totals) */}
      {activePage && (
        <div
          className="flex shrink-0 items-center justify-center border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5"
          style={{ zIndex: "var(--z-dock)" }}
        >
          <div className="flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1.5 py-0.5">
            {/* Page Nav */}
            <button
              type="button"
              disabled={currentPage <= 1}
              onClick={() => onPageChange(currentPage - 1)}
              className="press-btn rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-white disabled:opacity-30"
              aria-label="Previous page"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <span className="min-w-[54px] text-center font-mono-num text-[11px] text-slate-200">
              {activePage.page} / {pages.length}
            </span>
            <button
              type="button"
              disabled={currentPage >= pages.length}
              onClick={() => onPageChange(currentPage + 1)}
              className="press-btn rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-white disabled:opacity-30"
              aria-label="Next page"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>

            <span className="mx-1 h-4 w-px bg-[var(--border-subtle)]" />

            {/* Zoom Controls */}
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.6, Math.round((z - 0.15) * 100) / 100))}
              className="press-btn rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-white"
              aria-label="Zoom out"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1.0)}
              className="press-btn min-w-[44px] rounded px-1 py-0.5 text-center font-mono-num text-[10.5px] text-slate-200 hover:bg-[var(--bg-hover)]"
              title="Reset zoom to fit (0)"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2.0, Math.round((z + 0.15) * 100) / 100))}
              className="press-btn rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-white"
              aria-label="Zoom in"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1.0)}
              className="press-btn rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-white"
              aria-label="Fit page"
              title="Fit to width (0)"
            >
              <Maximize2 className="h-3 w-3" />
            </button>

            <span className="mx-1 h-4 w-px bg-[var(--border-subtle)]" />

            {/* Shortcut Legend Popover */}
            <div className="relative">
              <button
                type="button"
                onClick={() => setShowKeys((v) => !v)}
                className={`press-btn rounded p-1 ${showKeys ? "bg-[var(--bg-hover)] text-sky-300" : "text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-white"}`}
                aria-label="Keyboard shortcuts"
                title="Keyboard shortcuts (?)"
              >
                <Keyboard className="h-3.5 w-3.5" />
              </button>
              {showKeys && (
                <div
                  className="panel-enter absolute right-0 bottom-9 w-52 rounded-lg border border-[var(--border-strong)] bg-[#0f131b] p-3 text-[11px] text-[var(--text-secondary)]"
                  style={{ boxShadow: "0 12px 32px rgba(0,0,0,0.6)", transformOrigin: "bottom right" }}
                >
                  <p className="mb-2 font-mono-num text-[9.5px] font-semibold uppercase tracking-wider text-slate-300">
                    Shortcuts
                  </p>
                  <div className="space-y-1 font-mono-num text-[10px]">
                    {[
                      ["← / →", "Prev / next page"],
                      ["E / G / S", "ELA / Ghost / SRM"],
                      ["N / A / U", "CNN / ADCD / UNet"],
                      ["R / F", "Rows / Flags"],
                      ["+ / - / 0", "Zoom / Fit"],
                    ].map(([k, d]) => (
                      <div key={k} className="flex items-center justify-between gap-2">
                        <kbd className="rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1.5 py-0.5 text-[9.5px] text-slate-200">
                          {k}
                        </kbd>
                        <span>{d}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
