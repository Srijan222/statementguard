"""StatementGuard FastAPI SSE Server."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from decimal import Decimal, InvalidOperation
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from app.config import settings
from app.pipeline.chase_agent import merge_stip_pdf_pages
from app.pipeline.eval_runner import get_stack_audit, run_benchmark_suite
from app.pipeline.forensic_cnn import ForensicCNNAdapter
from app.pipeline.l2_visual import DocShieldAdapter
from app.pipeline.orchestrator import run_analysis
from app.pipeline.renderer import is_pdf_bytes
from app.schemas import AnalysisResponse, PresetInfo
from app.store import ApplicationRecord, store

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _is_allowed_upload(data: bytes) -> tuple[bool, str]:
    """Validate actual magic bytes (%PDF, JPEG, PNG, WebP) — never trust file extension alone."""
    if data.startswith(b"%PDF-"):
        return True, "pdf"
    if data.startswith(b"\xff\xd8\xff"):
        return True, "image"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return True, "image"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True, "image"
    return False, "unknown"


app = FastAPI(
    title="StatementGuard API",
    version="0.2.0",
    description="4-Layer Financial Document Firewall & Underwriting Workbench",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=settings.cors_origin_regex,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    try:
        response = await call_next(request)
    except Exception as exc:
        store.record_error()
        logger.exception("Unhandled error on %s %s [req=%s]: %s", request.method, request.url.path, req_id, exc)
        response = JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": req_id},
        )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Request-ID"] = req_id
    return response

PRESET_CATALOG: dict[str, PresetInfo] = {
    "A": PresetInfo(
        id="A",
        name="Clean PDF",
        filename="preset_a_clean.pdf",
        file_type="pdf",
        expected_verdict="PASS",
        description="Authentic 3-page statement (single %%EOF, consistent Helvetica, 45 exact Decimal rows).",
    ),
    "B": PresetInfo(
        id="B",
        name="Vector Edit",
        filename="preset_b_vector_edit.pdf",
        file_type="pdf",
        expected_verdict="FLAGGED: TAMPERING",
        description="Incremental update (2+ %%EOF), Smallpdf/Canva /Producer, Courier +0.5pt +$100k edit on Page 2.",
    ),
    "C": PresetInfo(
        id="C",
        name="Photo Splice",
        filename="preset_c_photo_splice.jpg",
        file_type="image",
        expected_verdict="FLAGGED: VISUAL SPLICE",
        description="Skewed photographed Q70 scan with Q98 math-consistent deposit & balance splice (L1 N/A, L3 pass, L2 ELA flags).",
    ),
    "D": PresetInfo(
        id="D",
        name="Missing Page",
        filename="preset_d_missing_page.pdf",
        file_type="pdf",
        expected_verdict="INCOMPLETE",
        description="Incomplete packet missing Page 2 (Oct 10 → Oct 21 gap + balance jump). Triggers LangGraph stip chase.",
    ),
}


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _parse_debt_service(raw: Optional[str]) -> Decimal:
    if not raw:
        return settings.default_monthly_debt_service
    try:
        val = Decimal(raw.replace("$", "").replace(",", "").strip())
        return val if val > Decimal("0.00") else settings.default_monthly_debt_service
    except InvalidOperation:
        return settings.default_monthly_debt_service


@app.get("/health")
def health() -> dict:
    cuda_available = False
    gpu_name = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "status": "ok",
        "version": "0.2.0",
        "service": settings.app_name,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "neural_model": ForensicCNNAdapter.active_model_name(),
        "enable_docshield": settings.enable_docshield,
        "docshield_status": DocShieldAdapter.status_label(),
        "ocr_engine": settings.ocr_engine,
        "ocr_device": settings.ocr_device,
        "vlm_provider": settings.vlm_provider,
    }


@app.get("/metrics")
def metrics() -> dict:
    """Lightweight operational metrics snapshot for health dashboards & autoscalers."""
    return {
        "service": settings.app_name,
        "neural_model": ForensicCNNAdapter.active_model_name(),
        **store.metrics_snapshot(),
    }


@app.get("/presets", response_model=list[PresetInfo])
def list_presets() -> list[PresetInfo]:
    return list(PRESET_CATALOG.values())


@app.get("/stack-audit")
def stack_audit() -> dict:
    """Return honest license & runtime installation status for every stack component."""
    return {"components": get_stack_audit()}


@app.post("/eval/run")
async def eval_run() -> dict:
    """Run live self-benchmark across Presets A–D (+ stip merge) and L4 Domain Risk stress fixture."""
    return await asyncio.to_thread(run_benchmark_suite)


@app.post("/analyze")
async def analyze(
    preset: Optional[str] = Query(default=None, description="A | B | C | D | L4"),
    monthly_debt_service: Optional[str] = Query(default=None),
    debt_service_form: Optional[str] = Form(default=None),
    file: Optional[UploadFile] = File(default=None),
) -> StreamingResponse:
    """Stream SSE progress events and final ``AnalysisResponse`` payload."""
    debt_svc = _parse_debt_service(monthly_debt_service or debt_service_form)

    if preset is not None:
        key = preset.upper().strip()
        if key == "L4":
            sample_path = settings.samples_dir / "eval_l4_domain_risk.pdf"
            if not sample_path.is_file():
                raise HTTPException(status_code=500, detail="eval_l4_domain_risk.pdf missing. Run generate_presets.py.")
            file_bytes = sample_path.read_bytes()
            doc_name = sample_path.name
            file_type = "pdf"
            preset_id: Optional[str] = "L4"
        elif key == "CM":
            sample_path = settings.samples_dir / "eval_copy_move_clone.jpg"
            if not sample_path.is_file():
                raise HTTPException(status_code=500, detail="eval_copy_move_clone.jpg missing. Run generate_presets.py.")
            file_bytes = sample_path.read_bytes()
            doc_name = sample_path.name
            file_type = "image"
            preset_id = "CM"
        elif key not in PRESET_CATALOG:
            raise HTTPException(status_code=400, detail=f"Unknown preset '{preset}'. Use A, B, C, D, L4, or CM.")
        else:
            info = PRESET_CATALOG[key]
            sample_path = settings.samples_dir / info.filename
            if not sample_path.is_file():
                raise HTTPException(status_code=500, detail=f"Preset file missing: {sample_path.name}. Run generate_presets.py.")
            file_bytes = sample_path.read_bytes()
            doc_name = info.filename
            file_type = info.file_type
            preset_id = key
    elif file is not None:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds 25 MB limit.")
        ok_magic, detected_type = _is_allowed_upload(file_bytes)
        if not ok_magic:
            raise HTTPException(
                status_code=415,
                detail="Unsupported media type. Upload a valid PDF, JPEG, PNG, or WebP document.",
            )
        doc_name = file.filename or "upload"
        file_type = detected_type
        preset_id = None
    else:
        raise HTTPException(status_code=400, detail="Provide either multipart 'file' or '?preset=A|B|C|D'.")

    app_id = f"app_{uuid.uuid4().hex[:10]}"
    record = ApplicationRecord(
        application_id=app_id,
        document_name=doc_name,
        file_bytes=file_bytes,
        file_type=file_type,
        monthly_debt_service=debt_svc,
        preset_id=preset_id,
    )
    store.save(record)

    async def event_stream() -> AsyncGenerator[str, None]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[dict]] = asyncio.Queue()

        def on_stage(stage: str, message: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, {"stage": stage, "message": message, "application_id": app_id})

        def worker() -> None:
            try:
                resp = run_analysis(record, on_stage=on_stage, version_tag="v1")
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "stage": "complete",
                        "message": f"Completed: {resp.verdict}",
                        "application_id": app_id,
                        "result": resp.model_dump(mode="json"),
                    },
                )
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"stage": "error", "message": str(exc), "application_id": app_id},
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(worker))
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                # Avoid sending duplicate bare 'complete' line before full result payload
                if item.get("stage") == "complete" and "result" not in item:
                    continue
                yield _sse_event(item)
        finally:
            await task

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/applications/{application_id}/upload-stip", response_model=AnalysisResponse)
async def upload_stip(
    application_id: str,
    use_preset_d_page2: bool = Query(default=False),
    file: Optional[UploadFile] = File(default=None),
) -> AnalysisResponse:
    """Merge an uploaded missing statement page, resume LangGraph, and re-audit L1–L4."""
    record = store.get(application_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Application '{application_id}' not found.")

    if use_preset_d_page2:
        stip_path = settings.samples_dir / "preset_d_missing_page2.pdf"
        if not stip_path.is_file():
            raise HTTPException(status_code=500, detail="preset_d_missing_page2.pdf not found.")
        stip_bytes = stip_path.read_bytes()
        stip_name = stip_path.name
    elif file is not None:
        stip_bytes = await file.read()
        if not stip_bytes:
            raise HTTPException(status_code=400, detail="Uploaded stip file is empty.")
        if len(stip_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Stip file exceeds 25 MB limit.")
        ok_magic, det_t = _is_allowed_upload(stip_bytes)
        if not ok_magic or det_t != "pdf":
            raise HTTPException(status_code=415, detail="Stip page uploads must be valid PDF files.")
        stip_name = file.filename or "stip_page.pdf"
    else:
        raise HTTPException(status_code=400, detail="Provide a stip PDF file or ?use_preset_d_page2=true.")

    if record.file_type != "pdf" or not is_pdf_bytes(stip_bytes, stip_name):
        raise HTTPException(status_code=400, detail="Stip page merging currently requires PDF packets.")

    try:
        merged_bytes = merge_stip_pdf_pages(record.file_bytes, stip_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to merge stip page: {exc}")

    record.file_bytes = merged_bytes
    record.stip_uploads += 1
    record.document_name = f"{record.document_name} + {stip_name}"
    record.chase_history.append(f"upload_stip: Merged '{stip_name}' in chronological order (attempt #{record.stip_uploads})")

    version_tag = f"v{record.stip_uploads + 1}"
    return await asyncio.to_thread(run_analysis, record, version_tag=version_tag)


@app.get("/files/{application_id}/{filename}")
def get_artifact(application_id: str, filename: str) -> FileResponse:
    path = store.resolve_artifact(application_id, filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})
