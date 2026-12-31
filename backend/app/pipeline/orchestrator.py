"""End-to-end 4-layer forensic orchestrator & SSE stage emitter."""

from __future__ import annotations

import re
import time
from decimal import Decimal
from typing import Callable, Optional

from app.config import settings
from app.pipeline.chase_agent import run_chase_agent
from app.pipeline.extractor import extract_document
from app.pipeline.l1_pdf_structure import run_l1_pdf_structure
from app.pipeline.l2_visual import DocShieldAdapter, run_l2_visual
from app.pipeline.l3_ledger_math import run_l3_ledger_math
from app.pipeline.l4_domain_rules import run_l4_domain_rules
from app.pipeline.renderer import render_document
from app.pipeline.spreader import compute_spread
from app.schemas import AnalysisResponse, EvalMetrics, LayerResult, PageAsset
from app.store import ApplicationRecord, store

StageCallback = Callable[[str, str], None]


def _fuse_verdict(
    l1: LayerResult,
    l2: LayerResult,
    l3: LayerResult,
    l4: LayerResult,
    missing_gaps: list[dict],
    file_type: str,
) -> tuple[str, int, bool]:
    """Fuse L1–L4 layer results into ``(verdict, risk_score, has_tamper_flag)``."""
    l1_flag = l1.status == "flag"
    l2_flag = l2.status == "flag"
    l3_flag = l3.status == "flag"
    l4_flag = l4.status == "flag"

    # Distinguish pure missing-page incomplete packet from active forgery
    has_row_break = any(a.id.startswith("l3-rowbreak-") or a.id.startswith("l3-closing-mismatch-") for a in l3.anomalies)
    is_pure_incomplete = bool(missing_gaps) and not l1_flag and not l2_flag and not has_row_break and not l4_flag

    if l1_flag and (has_row_break or l3_flag):
        score = max(88, min(100, int(0.42 * l1.score + 0.42 * l3.score + 0.16 * max(l2.score, l4.score)) + 25))
        return "FLAGGED: TAMPERING", score, True

    if l1_flag:
        score = max(85, min(100, l1.score + 20))
        return "FLAGGED: TAMPERING", score, True

    if l2_flag:
        # Visual splice (especially raster photo where L1 is N/A and L3 arithmetic passes)
        base = max(78, min(98, l2.score + 22))
        if has_row_break:
            return "FLAGGED: TAMPERING", max(86, base), True
        return "FLAGGED: VISUAL SPLICE", base, True

    if has_row_break:
        return "FLAGGED: TAMPERING", max(80, min(96, l3.score + 18)), True

    if l4_flag:
        return "FLAGGED: DOMAIN RISK", max(65, min(92, l4.score + 20)), True

    if is_pure_incomplete:
        return "INCOMPLETE", max(45, min(68, l3.score)), False

    # Check minor warnings
    warns = sum(1 for ly in (l1, l2, l3, l4) if ly.status == "warn")
    if warns > 0:
        max_s = max(ly.score for ly in (l1, l2, l3, l4))
        return "REVIEW", min(55, max(20, max_s)), False

    # Clean pass!
    clean_score = min(12, max(0, max(l1.score, l2.score, l3.score, l4.score)))
    return "PASS", clean_score, False


_ACCT_RE = re.compile(
    r"(?:Account\s*(?:Number|No\.?|#)|Business\s+Checking|Current\s+Account)[^\d\n]{0,18}([•*\dX-]{4,24})",
    re.IGNORECASE,
)


def _extract_account_label(page_metas: list) -> str:
    if not page_metas:
        return "your account"
    raw = re.sub(r"\(cid:\d+\)", "•", page_metas[0].raw_text or "")
    m = _ACCT_RE.search(raw)
    if m:
        digits = "".join(c for c in m.group(1) if c.isdigit())
        if len(digits) >= 4:
            return f"Account •••• {digits[-4:]}"
    return "your account"


def _estimate_cost_per_1k_pages(gpu_used: bool) -> float:
    """Realistic self-hosted unit economics estimate ($ / 1,000 pages)."""
    if settings.vlm_provider != "none":
        return 1.85
    if gpu_used:
        return 0.62  # Self-hosted consumer/T4-class GPU amortized compute
    return 0.24  # Pure CPU self-hosted (pdfplumber + pikepdf + OpenCV ELA + RapidOCR)


def run_analysis(
    record: ApplicationRecord,
    *,
    on_stage: Optional[StageCallback] = None,
    version_tag: str = "v1",
) -> AnalysisResponse:
    """Run rendering, extraction, L1–L4 forensics, Decimal spreading, and LangGraph chase agent."""
    t_start = time.perf_counter()

    def emit(stage: str, msg: str) -> None:
        if on_stage is not None:
            on_stage(stage, msg)

    out_dir = store.artifact_dir(record.application_id)

    # Stage 1: Unified 150 DPI rendering + transaction extraction
    emit("extracting", "Rendering pages at 150 DPI and extracting structured ledger rows...")
    rendered_pages = render_document(
        record.file_bytes,
        record.file_type,
        record.application_id,
        out_dir,
        dpi=settings.render_dpi,
        version_tag=version_tag,
    )
    transactions, page_metas, extract_engine = extract_document(
        record.file_bytes,
        record.file_type,
        rendered_pages,
    )

    # Stage 2: 4-Layer Forensic Suite (L1-L4)
    emit("l1_l4_forensics", "Running L1 PDF structure, L2 ELA/visual, L3 Decimal math, and L4 domain rules...")
    l1 = run_l1_pdf_structure(record.file_bytes, record.file_type)
    l2, ela_results, docshield_dev, copy_move_pairs, cnn_dev = run_l2_visual(
        rendered_pages,
        record.application_id,
        out_dir,
        file_type=record.file_type,
        version_tag=version_tag,
    )
    l3, reconciliation_rate, continuity_ok, missing_gaps = run_l3_ledger_math(transactions, page_metas)
    l4 = run_l4_domain_rules(transactions)

    verdict, risk_score, has_tamper_flag = _fuse_verdict(l1, l2, l3, l4, missing_gaps, record.file_type)

    # Stage 3: Exact Decimal cash-flow spreading with bbox citations
    emit("spreading", "Computing exact Decimal cash-flow spread and DSCR citations...")
    spread_metrics = compute_spread(transactions, monthly_debt_service=record.monthly_debt_service)

    # Stage 4: LangGraph Borrower Chase State Machine (dynamic account label, zero PII leak!)
    emit("chase_agent", "Evaluating stip completeness via LangGraph chase state machine...")
    chase_state = run_chase_agent(
        application_id=record.application_id,
        missing_gaps=missing_gaps,
        has_tamper_flag=has_tamper_flag,
        account_label=_extract_account_label(page_metas),
        prior_log=record.chase_history,
        stip_uploads=record.stip_uploads,
    )

    # Assemble PageAssets pairing rendered PNG + ELA heatmap PNG
    ela_by_page = {e.page: e for e in ela_results}
    pages: list[PageAsset] = []
    for rp in rendered_pages:
        ela = ela_by_page.get(rp.page)
        pages.append(
            PageAsset(
                page=rp.page,
                width=rp.width,
                height=rp.height,
                image_url=rp.image_url,
                ela_url=ela.ela_url if ela else None,
                srm_url=ela.srm_url if ela else None,
                ghost_url=ela.ghost_url if ela else None,
                neural_url=ela.neural_url if ela else None,
                adcd_url=ela.adcd_url if ela else None,
                unet_url=ela.unet_url if ela else None,
                ela_max_z=ela.max_z if ela else 0.0,
                ela_mean_residual=ela.mean_residual if ela else 0.0,
                neural_max_prob=ela.neural_max_prob if ela else 0.0,
                clone_count=ela.clone_count if ela else 0,
            )
        )

    # EvalMetrics: Citation Coverage = fraction of spread metrics (with >0 basis) carrying valid [0..1] bbox citations
    metrics_with_basis = [m for m in spread_metrics if m.key != "nsf_count" or m.raw_value != "0"]
    cited_count = sum(1 for m in metrics_with_basis if len(m.citations) > 0)
    citation_coverage = round(cited_count / len(metrics_with_basis), 4) if metrics_with_basis else 1.0

    total_ms = max(1, int((time.perf_counter() - t_start) * 1000))
    per_page_ms = max(1, int(round(total_ms / max(len(pages), 1))))

    active_plugins = [extract_engine, "pikepdf+pdfplumber", "ELA+SRM+Ghost", "LangGraph"]
    if cnn_dev:
        active_plugins.append(f"DualNet v5-R3 ({cnn_dev.replace('NVIDIA GeForce ', '')})")
    if any(e.adcd_url for e in ela_results):
        active_plugins.append("ADCD-Net (MIT ICCV'25)")
    if any(e.unet_url for e in ela_results):
        active_plugins.append("UNetR34-10ch (R14c)" if settings.r14_use_r14c_ft else "UNetR34-10ch (R14b)")
    if docshield_dev:
        active_plugins.append("DocShield-0.8B")
    if chase_state.drafted_by.startswith("Pydantic AI"):
        active_plugins.append("Pydantic AI (Ollama)")

    if cnn_dev and "CPU" not in cnn_dev:
        hardware_mode = f"GPU active ({cnn_dev.replace('NVIDIA GeForce ', '')})"
    elif docshield_dev:
        hardware_mode = f"GPU active ({docshield_dev.replace('NVIDIA GeForce ', '')})"
    elif settings.enable_docshield:
        hardware_mode = "CPU (ELA/math) · GPU VLM ready"
    else:
        hardware_mode = "CPU (local)"

    eval_metrics = EvalMetrics(
        reconciliation_rate=reconciliation_rate,
        continuity_ok=continuity_ok,
        citation_coverage=citation_coverage,
        total_latency_ms=total_ms,
        latency_per_page_ms=per_page_ms,
        est_cost_per_1k_pages_usd=_estimate_cost_per_1k_pages(bool(docshield_dev or cnn_dev)),
    )

    response = AnalysisResponse(
        application_id=record.application_id,
        verdict=verdict,
        risk_score=risk_score,
        pages=pages,
        transactions=transactions,
        layers=[l1, l2, l3, l4],
        spread_metrics=spread_metrics,
        chase_state=chase_state,
        eval_metrics=eval_metrics,
        document_name=record.document_name,
        file_type="pdf" if record.file_type == "pdf" else "image",
        monthly_debt_service=record.monthly_debt_service,
        hardware_mode=hardware_mode,
        active_plugins=active_plugins,
        copy_move_pairs=copy_move_pairs,
    )

    record.missing_gaps = missing_gaps
    record.chase_history = list(chase_state.audit_log)
    record.latest_response = response
    store.save(record)
    store.record_analysis(total_ms, is_stip=(version_tag != "v1"))

    emit("complete", f"Analysis complete: {verdict} (Risk {risk_score}/100)")
    return response
