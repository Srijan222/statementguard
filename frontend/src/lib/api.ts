export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/$/, "") || "http://localhost:8000";

export type PresetId = "A" | "B" | "C" | "D";
export type AnalyzePresetId = PresetId | "L4" | "CM";

export interface ClonePairSchema {
  page: number;
  src: BBox;
  dst: BBox;
  score: number;
}

export interface StackComponent {
  name: string;
  category: string;
  license: string;
  status: "active" | "optional" | "excluded" | "missing" | "violation";
  detail: string;
}

export interface EvalCaseResult {
  id: string;
  label: string;
  filename: string;
  expected_verdict: string;
  actual_verdict: string;
  passed: boolean;
  risk_score: number;
  reconciliation_rate: number;
  continuity_ok: boolean;
  latency_ms: number;
  layers: Record<string, string>;
  detail: string;
}

export interface BenchmarkSuiteResult {
  passed: number;
  total: number;
  pass_rate: number;
  total_latency_ms: number;
  cases: EvalCaseResult[];
  external_benchmark: {
    name: string;
    url: string;
    status: string;
    note: string;
  };
  stack_audit: StackComponent[];
}

export interface BBox {
  page: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface PageAsset {
  page: number;
  width: number;
  height: number;
  image_url: string;
  ela_url: string | null;
  srm_url?: string | null;
  ghost_url?: string | null;
  neural_url?: string | null;
  adcd_url?: string | null;
  unet_url?: string | null;
  ela_max_z: number;
  ela_mean_residual: number;
  neural_max_prob?: number;
  clone_count?: number;
}

export interface TransactionRow {
  row_id: string;
  page: number;
  date: string;
  description: string;
  debit: string; // Exact Decimal string from backend
  credit: string;
  balance: string;
  bbox: BBox;
  reconciled: boolean;
  debit_bbox?: BBox | null;
  credit_bbox?: BBox | null;
  balance_bbox?: BBox | null;
}

export interface Anomaly {
  id: string;
  layer: "L1_PDF" | "L2_VISUAL" | "L3_MATH" | "L4_DOMAIN";
  severity: "info" | "warn" | "critical";
  title: string;
  detail: string;
  bbox: BBox | null;
}

export interface LayerResult {
  layer: string;
  status: "pass" | "warn" | "flag" | "na";
  score: number;
  latency_ms: number;
  summary: string;
  anomalies: Anomaly[];
}

export interface SpreadMetric {
  key: string;
  label: string;
  value: string;
  status: "ok" | "warn" | "flag";
  citations: BBox[];
  raw_value?: string | null;
}

export interface ChaseState {
  application_id: string;
  status: "COMPLETE" | "AWAITING_STIP" | "ESCALATED";
  missing_slots: string[];
  messages: {
    en: string;
    taglish: string;
    es: string;
  };
  audit_log?: string[];
  drafted_by?: string;
}

export interface EvalMetrics {
  reconciliation_rate: number;
  continuity_ok: boolean;
  citation_coverage: number;
  total_latency_ms: number;
  latency_per_page_ms: number;
  est_cost_per_1k_pages_usd: number;
}

export interface AnalysisResponse {
  application_id: string;
  verdict: string;
  risk_score: number;
  pages: PageAsset[];
  transactions: TransactionRow[];
  layers: LayerResult[];
  spread_metrics: SpreadMetric[];
  chase_state: ChaseState;
  eval_metrics: EvalMetrics;
  document_name: string;
  file_type: "pdf" | "image";
  monthly_debt_service: string;
  hardware_mode: string;
  active_plugins: string[];
  copy_move_pairs?: ClonePairSchema[];
}

export interface PresetInfo {
  id: PresetId;
  name: string;
  filename: string;
  file_type: "pdf" | "image";
  expected_verdict: string;
  description: string;
}

export interface HealthInfo {
  status: string;
  service: string;
  cuda_available: boolean;
  gpu_name: string | null;
  enable_docshield: boolean;
  docshield_status: string;
  ocr_engine: string;
  ocr_device: string;
  vlm_provider: string;
}

export type SSEStage =
  | "extracting"
  | "l1_l4_forensics"
  | "spreading"
  | "chase_agent"
  | "complete"
  | "error";

export interface SSEEventPayload {
  stage: SSEStage;
  message: string;
  application_id?: string;
  result?: AnalysisResponse;
}

export function resolveArtifactUrl(relativeUrl: string): string {
  if (relativeUrl.startsWith("http://") || relativeUrl.startsWith("https://")) {
    return relativeUrl;
  }
  return `${API_BASE}${relativeUrl}`;
}

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchPresets(): Promise<PresetInfo[]> {
  const res = await fetch(`${API_BASE}/presets`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch presets (${res.status})`);
  return res.json();
}

export async function fetchStackAudit(): Promise<{ components: StackComponent[] }> {
  const res = await fetch(`${API_BASE}/stack-audit`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch stack audit (${res.status})`);
  return res.json();
}

export async function runBenchmarkSuite(): Promise<BenchmarkSuiteResult> {
  const res = await fetch(`${API_BASE}/eval/run`, { method: "POST" });
  if (!res.ok) throw new Error(`Benchmark suite failed (${res.status})`);
  return res.json();
}

export async function streamAnalyze(opts: {
  preset?: AnalyzePresetId;
  file?: File;
  monthlyDebtService?: string;
  onEvent: (ev: SSEEventPayload) => void;
  signal?: AbortSignal;
}): Promise<AnalysisResponse> {
  const params = new URLSearchParams();
  if (opts.preset) params.set("preset", opts.preset);
  if (opts.monthlyDebtService) params.set("monthly_debt_service", opts.monthlyDebtService);

  const url = `${API_BASE}/analyze${params.toString() ? `?${params.toString()}` : ""}`;
  let body: FormData | undefined;
  if (opts.file) {
    body = new FormData();
    body.append("file", opts.file);
  }

  const res = await fetch(url, {
    method: "POST",
    body,
    signal: opts.signal,
  });

  if (!res.ok || !res.body) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `Analyze request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: AnalysisResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";

    for (const chunk of chunks) {
      const dataLines = chunk
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trim());
      if (!dataLines.length) continue;

      const payload = JSON.parse(dataLines.join("\n")) as SSEEventPayload;
      opts.onEvent(payload);
      if (payload.stage === "error") {
        throw new Error(payload.message || "Analysis pipeline error");
      }
      if (payload.stage === "complete" && payload.result) {
        finalResult = payload.result;
      }
    }
  }

  if (!finalResult) {
    throw new Error("Stream ended before returning AnalysisResponse");
  }
  return finalResult;
}

export async function uploadStip(opts: {
  applicationId: string;
  file?: File;
  usePresetDPage2?: boolean;
}): Promise<AnalysisResponse> {
  const qs = opts.usePresetDPage2 ? "?use_preset_d_page2=true" : "";
  const url = `${API_BASE}/applications/${encodeURIComponent(opts.applicationId)}/upload-stip${qs}`;
  let body: FormData | undefined;
  if (opts.file) {
    body = new FormData();
    body.append("file", opts.file);
  }
  const res = await fetch(url, { method: "POST", body });
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `Stip upload failed (${res.status})`);
  }
  return res.json();
}
