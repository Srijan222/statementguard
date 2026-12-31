"""Stateful LangGraph borrower-chase & stip resolution agent.

Tracks document completeness across states:
  ``AWAITING_STIP`` -> ``COMPLETE`` (upon valid stip upload)
  or ``ESCALATED`` (when tamper signals fire).

Provides deterministic multilingual WhatsApp templates (EN / Taglish / ES)
plus an optional ``pydantic-ai`` / LLM adapter gated by ``WHATSAPP_LLM_PROVIDER``.
"""

from __future__ import annotations

import io
import logging
from decimal import Decimal
from typing import Literal, Optional, TypedDict

import pdfplumber
import pikepdf
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app.config import settings
from app.pipeline.extractor import DATE_START_RE, PAGE_OF_RE
from app.pipeline.l4_domain_rules import parse_tx_date
from app.schemas import ChaseState

logger = logging.getLogger(__name__)


class StipCopyOutput(BaseModel):
    en: str
    taglish: str
    es: str


class ChaseGraphState(TypedDict):
    application_id: str
    account_label: str
    missing_gaps: list[dict]
    has_tamper_flag: bool
    stip_uploads: int
    status: Literal["COMPLETE", "AWAITING_STIP", "ESCALATED"]
    missing_slots: list[str]
    messages: dict[str, str]
    audit_log: list[str]
    drafted_by: str


def _fmt_gap_summary(gaps: list[dict]) -> tuple[str, str, str]:
    """Return (page_label, date_range, bal_gap_str) from L3 missing gap metadata."""
    if not gaps:
        return "Page 2", "the missing date range", "an unexplained balance jump"
    g = gaps[0]
    pg_num = g.get("expected_missing_page") or 2
    s_date = g.get("start_date") or "prior closing date"
    e_date = g.get("end_date") or "next opening date"
    raw_gap = g.get("balance_gap") or ""
    if raw_gap:
        dec = Decimal(raw_gap)
        sign = "+" if dec >= 0 else "-"
        gap_str = f"{sign}${abs(dec):,.2f}"
    else:
        gap_str = "an unreconciled amount"
    return f"Page {pg_num}", f"{s_date} to {e_date}", gap_str


def _deterministic_messages(gaps: list[dict], account_label: str, status: str) -> dict[str, str]:
    if status == "COMPLETE":
        return {
            "en": (
                f"Hi! Thanks for sending the complete statement for {account_label}. "
                "All pages, dates, and balances are now verified with 100% continuity. "
                "Your file has moved to final underwriting review. No further documents needed!"
            ),
            "taglish": (
                f"Hi! Salamat sa pag-send ng kumpletong bank statement para sa {account_label}. "
                "Verified na po lahat ng pages, dates, at balances with 100% continuity. "
                "Nasa final underwriting review na po ang application ninyo. Wala na pong kailangang i-upload!"
            ),
            "es": (
                f"¡Hola! Gracias por enviar el estado de cuenta completo de {account_label}. "
                "Todas las páginas, fechas y saldos están verificados con 100% de continuidad. "
                "Su expediente pasó a revisión final de suscripción. ¡No se requieren más documentos!"
            ),
        }

    if status == "ESCALATED":
        return {
            "en": (
                f"Hello, we could not verify the uploaded statement for {account_label} because of formatting or integrity discrepancies. "
                "Please re-download the original, unmodified PDF directly from your online banking portal (no screenshots or editors) and reply here."
            ),
            "taglish": (
                f"Hi! Hindi po namin ma-verify ang na-upload na statement para sa {account_label} dahil may nakitang discrepancies sa file. "
                "Paki-download po ulit ang original PDF directly from your online banking portal (walang screenshots or editors) at i-send po ulit dito."
            ),
            "es": (
                f"Hola, no pudimos verificar el estado de cuenta de {account_label} debido a discrepancias de integridad en el archivo. "
                "Por favor descargue nuevamente el PDF original directamente desde su banca en línea (sin capturas ni editores) y envíelo por aquí."
            ),
        }

    pg_label, date_range, gap_str = _fmt_gap_summary(gaps)
    return {
        "en": (
            f"Hi! Quick update on your {account_label} review: we received your October statement, "
            f"but *{pg_label}* appears to be missing ({date_range}, balance gap of *{gap_str}*). "
            f"Could you reply with the PDF photo/file of {pg_label} so we can finish verifying your cash flow today? Thank you!"
        ),
        "taglish": (
            f"Hi! Quick update lang po sa {account_label} application ninyo: natanggap namin ang October statement, "
            f"pero mukhang kulang po ang *{pg_label}* ({date_range}, may balance gap na *{gap_str}*). "
            f"Pwede ninyo po bang i-send dito ang original PDF o malinaw na copy ng {pg_label} para matapos na po natin ang review today? Salamat!"
        ),
        "es": (
            f"¡Hola! Actualización rápida sobre su solicitud ({account_label}): recibimos su estado de cuenta de octubre, "
            f"pero parece faltar la *{pg_label}* ({date_range}, diferencia de saldo de *{gap_str}*). "
            f"¿Podría enviarnos el PDF original o una copia clara de la {pg_label} para completar la verificación hoy? ¡Gracias!"
        ),
    }


def _try_pydantic_ai_copy(gaps: list[dict], account_label: str, status: str) -> tuple[Optional[dict[str, str]], str]:
    """Optional Pydantic AI drafting adapter gated by WHATSAPP_LLM_PROVIDER.

    Supports BOTH cloud keys (OpenAI/Gemini) AND 100% open-source local servers
    (Ollama / vLLM) via ``OPENAI_BASE_URL`` + ``WHATSAPP_MODEL_NAME``.
    """
    if settings.whatsapp_llm_provider != "pydantic_ai":
        return None, "deterministic-template"
    if not (settings.openai_api_key or settings.openai_base_url or settings.gemini_api_key):
        return None, "deterministic-template"
    try:
        import os

        os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
        os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
        from pydantic_ai import Agent  # MIT

        if settings.openai_base_url:
            os.environ["OPENAI_BASE_URL"] = settings.openai_base_url
            os.environ["OPENAI_API_KEY"] = settings.openai_api_key or "ollama"
            model_name = settings.whatsapp_model_name or "openai:qwen3:4b"
            drafter_label = f"Pydantic AI · {model_name.replace('openai:', '')} (Ollama local)"
        elif settings.openai_api_key:
            model_name = settings.whatsapp_model_name or "openai:gpt-4o-mini"
            drafter_label = f"Pydantic AI · {model_name}"
        else:
            model_name = settings.whatsapp_model_name or "google-gla:gemini-2.0-flash"
            drafter_label = f"Pydantic AI · {model_name}"

        agent = Agent(
            model_name,
            output_type=StipCopyOutput,
            system_prompt=(
                "Write concise, friendly SMB underwriting WhatsApp follow-up messages "
                "in English (en), Taglish (taglish), and Spanish (es). Preserve exact dates, page labels, and amounts. "
                "Keep each message under 320 characters. No markdown headings or thinking tags."
            ),
        )
        pg_label, date_range, gap_str = _fmt_gap_summary(gaps)
        prompt = f"Status={status}, Account={account_label}, Missing={pg_label}, Dates={date_range}, BalanceGap={gap_str}"
        result = agent.run_sync(prompt)
        return result.output.model_dump(), drafter_label
    except Exception as exc:
        logger.warning("Pydantic AI drafting unavailable, falling back to deterministic templates: %s", exc)
        return None, "deterministic-template"


def _node_audit_packet(state: ChaseGraphState) -> dict:
    log = list(state.get("audit_log", []))
    if state["has_tamper_flag"]:
        log.append("audit_packet: Tamper anomaly detected -> ESCALATED")
        return {"status": "ESCALATED", "missing_slots": [], "audit_log": log}
    if state["missing_gaps"]:
        slots = []
        for g in state["missing_gaps"]:
            pg = g.get("expected_missing_page") or 2
            s = g.get("start_date") or "?"
            e = g.get("end_date") or "?"
            slots.append(f"Page {pg} ({s} – {e})" if s != "?" else f"Page {pg}")
        log.append(f"audit_packet: Missing continuity slot(s) {slots} -> AWAITING_STIP")
        return {"status": "AWAITING_STIP", "missing_slots": slots, "audit_log": log}
    if state.get("stip_uploads", 0) > 0:
        log.append("audit_packet: Stip resolved & continuity closed -> COMPLETE")
    else:
        log.append("audit_packet: Full packet verified -> COMPLETE")
    return {"status": "COMPLETE", "missing_slots": [], "audit_log": log}


def _route_after_audit(state: ChaseGraphState) -> str:
    if state["status"] == "AWAITING_STIP":
        return "draft_stip_request"
    if state["status"] == "ESCALATED":
        return "escalate_tamper"
    return "finalize_complete"


def _node_draft_stip(state: ChaseGraphState) -> dict:
    msgs, drafter = _try_pydantic_ai_copy(state["missing_gaps"], state["account_label"], "AWAITING_STIP")
    if msgs is None:
        msgs = _deterministic_messages(state["missing_gaps"], state["account_label"], "AWAITING_STIP")
    log = list(state["audit_log"]) + [f"draft_stip_request: Generated EN/Taglish/ES stip copy ({drafter})"]
    return {"messages": msgs, "drafted_by": drafter, "audit_log": log}


def _node_escalate(state: ChaseGraphState) -> dict:
    msgs = _deterministic_messages(state["missing_gaps"], state["account_label"], "ESCALATED")
    log = list(state["audit_log"]) + ["escalate_tamper: Routed to manual fraud review queue"]
    return {"messages": msgs, "drafted_by": "deterministic-template", "audit_log": log}


def _node_complete(state: ChaseGraphState) -> dict:
    msgs = _deterministic_messages(state["missing_gaps"], state["account_label"], "COMPLETE")
    log = list(state["audit_log"]) + ["finalize_complete: Ready for credit decision"]
    return {"messages": msgs, "drafted_by": "deterministic-template", "audit_log": log}


def _build_chase_graph():
    graph = StateGraph(ChaseGraphState)
    graph.add_node("audit_packet", _node_audit_packet)
    graph.add_node("draft_stip_request", _node_draft_stip)
    graph.add_node("escalate_tamper", _node_escalate)
    graph.add_node("finalize_complete", _node_complete)
    graph.add_edge(START, "audit_packet")
    graph.add_conditional_edges(
        "audit_packet",
        _route_after_audit,
        {
            "draft_stip_request": "draft_stip_request",
            "escalate_tamper": "escalate_tamper",
            "finalize_complete": "finalize_complete",
        },
    )
    graph.add_edge("draft_stip_request", END)
    graph.add_edge("escalate_tamper", END)
    graph.add_edge("finalize_complete", END)
    return graph.compile()


_CHASE_APP = _build_chase_graph()


def run_chase_agent(
    application_id: str,
    missing_gaps: list[dict],
    has_tamper_flag: bool,
    *,
    account_label: str = "Business Checking •••• 4821",
    prior_log: Optional[list[str]] = None,
    stip_uploads: int = 0,
) -> ChaseState:
    init_state: ChaseGraphState = {
        "application_id": application_id,
        "account_label": account_label,
        "missing_gaps": missing_gaps,
        "has_tamper_flag": has_tamper_flag,
        "stip_uploads": stip_uploads,
        "status": "COMPLETE",
        "missing_slots": [],
        "messages": {},
        "drafted_by": "deterministic-template",
        "audit_log": list(prior_log or []),
    }
    final_state = _CHASE_APP.invoke(init_state)
    return ChaseState(
        application_id=application_id,
        status=final_state["status"],
        missing_slots=final_state["missing_slots"],
        messages=final_state["messages"],
        audit_log=final_state["audit_log"],
        drafted_by=final_state.get("drafted_by", "deterministic-template"),
    )


def _page_sort_key(pdf_bytes: bytes, page_idx: int) -> tuple[int, str, int]:
    """Extract chronological sort key (printed page number, earliest tx date, fallback idx)."""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        text = pdf.pages[page_idx].extract_text() or ""
    m_pg = PAGE_OF_RE.search(text)
    printed_num = int(m_pg.group(1)) if m_pg else 999
    earliest = "9999-99-99"
    for line in text.splitlines():
        m_d = DATE_START_RE.match(line.strip())
        if m_d:
            d = parse_tx_date(f"{m_d.group('mon').title()[:3]} {int(m_d.group('day')):02d}, {m_d.group('year')}" if m_d.group("mon") else m_d.group(0))
            if d is not None:
                earliest = min(earliest, d.isoformat())
    return (0 if earliest != "9999-99-99" else 1, earliest, printed_num)


def merge_stip_pdf_pages(existing_pdf_bytes: bytes, uploaded_pdf_bytes: bytes) -> bytes:
    """Merge existing statement PDF + uploaded stip PDF in chronological page order via pikepdf."""
    sources: list[tuple[tuple[int, str, int], bytes, int]] = []

    with pikepdf.open(io.BytesIO(existing_pdf_bytes)) as p1:
        for i in range(len(p1.pages)):
            key = _page_sort_key(existing_pdf_bytes, i)
            sources.append((key, existing_pdf_bytes, i))

    with pikepdf.open(io.BytesIO(uploaded_pdf_bytes)) as p2:
        for i in range(len(p2.pages)):
            key = _page_sort_key(uploaded_pdf_bytes, i)
            sources.append((key, uploaded_pdf_bytes, i))

    # Sort chronologically by earliest transaction date on page, then printed page number
    sources.sort(key=lambda item: item[0])

    merged = pikepdf.Pdf.new()
    # Keep open handles alive until save completes
    handles: list[pikepdf.Pdf] = []
    cache: dict[int, pikepdf.Pdf] = {}
    try:
        for _, raw, idx in sources:
            rid = id(raw)
            if rid not in cache:
                h = pikepdf.open(io.BytesIO(raw))
                cache[rid] = h
                handles.append(h)
            merged.pages.append(cache[rid].pages[idx])

        # Preserve authentic bank producer metadata from the original packet
        with pikepdf.open(io.BytesIO(existing_pdf_bytes)) as orig:
            for k in ("/Author", "/Producer", "/Title", "/Creator"):
                if k in orig.docinfo:
                    merged.docinfo[k] = orig.docinfo[k]

        out = io.BytesIO()
        merged.save(out)
        return out.getvalue()
    finally:
        for h in handles:
            h.close()
        merged.close()
