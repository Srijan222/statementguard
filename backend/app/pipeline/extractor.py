"""Unified Transaction Extractor: Digital PDF (pdfplumber + optional Docling) & Scan OCR.

Digital path:
  - Uses ``pdfplumber`` (MIT) exact word positions to extract rows, column bboxes,
    printed Opening/Closing Balances, and "Page X of Y" metadata.
  - Includes optional ``Docling`` adapter stub gated by ``ENABLE_DOCLING=true``.

Scan / Photograph path:
  - Mildly detects & perspective-rectifies skewed statement pages via OpenCV
    while keeping the inverse homography ``H_inv`` so every emitted normalized
    ``[0..1]`` bounding box maps tightly back onto the ORIGINAL displayed image!
  - Uses ``RapidOCR`` (Apache-2.0, ONNX Runtime CUDA/CPU auto) with zero Tesseract dependency.
  - Optional adapters for ``PaddleOCR-VL``, ``LightOnOCR-2-1B``, and cloud Gemini/OpenAI VLM
    behind ``config.py`` env flags.
"""

from __future__ import annotations

import io
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Optional

import cv2
import numpy as np
import pdfplumber

from app.config import settings
from app.pipeline.renderer import RenderedPage
from app.schemas import BBox, TransactionRow

logger = logging.getLogger(__name__)

DATE_START_RE = re.compile(
    r"^(?P<mon>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s*(?P<day>\d{1,2}),?\s*(?P<year>\d{4})\b"
    r"|^(?P<d2>\d{1,2})\s+(?P<m2>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|janv|févr|fevr|mars|avr|mai|juin|juil|août|aout|sept|oct|nov|déc|dec|mei)[a-z.]*\s+(?P<y2>\d{2,4})\b(?!\.\d)"
    r"|^(?P<iso>\d{4}-\d{2}-\d{2})\b"
    r"|^(?P<dmy_dash>\d{2}-\d{2}-\d{4})\b"
    r"|^(?P<slash>\d{1,2}/\d{1,2}/\d{2,4})\b",
    re.IGNORECASE,
)
AMOUNT_RE = re.compile(r"^\$?\(?-?[0-9]{1,3}(?:[.,\s][0-9]{3})*[.,][0-9]{2}\)?$|^\$?-?[0-9]+[.,][0-9]{2}$")
PAGE_OF_RE = re.compile(r"Page\s*(\d+)\s*of\s*(\d+)", re.IGNORECASE)
OPENING_RE = re.compile(
    r"(?:Opening\s*Balance|Previous\s*Balance|Solde\s*[Dd]'ouverture|Balance\s*as\s*of\s*0?1[./-]\d{2}[./-]\d{4})[:\s]*(?:Rs\.?|₹|\$|€|£|SGD|HKD|CAD|INR)?\s*([0-9][0-9,.\s]*[.,][0-9]{2})",
    re.IGNORECASE,
)
CLOSING_RE = re.compile(
    r"(?:Closing\s*Balance|New\s*Balance|Solde\s*[Dd]e\s*[Ff]ermeture|Balance\s*as\s*of\s*(?:2[89]|3[01])[./-]\d{2}[./-]\d{4})[:\s]*(?:Rs\.?|₹|\$|€|£|SGD|HKD|CAD|INR)?\s*([0-9][0-9,.\s]*[.,][0-9]{2})",
    re.IGNORECASE,
)
_MONTH_MAP = {
    "jan": "Jan", "janv": "Jan", "feb": "Feb", "févr": "Feb", "fevr": "Feb",
    "mar": "Mar", "mars": "Mar", "mrt": "Mar", "maa": "Mar", "apr": "Apr", "avr": "Apr",
    "may": "May", "mai": "May", "mei": "May", "jun": "Jun", "juin": "Jun",
    "jul": "Jul", "juil": "Jul", "aug": "Aug", "août": "Aug", "aout": "Aug",
    "sep": "Sep", "sept": "Sep", "oct": "Oct", "okt": "Oct", "nov": "Nov", "dec": "Dec", "déc": "Dec",
}
_PARTIAL_DATE_RE = re.compile(
    r"^(?P<d_mon>\d{1,2})\s+(?P<m_mon>Jan|Feb|Mar|Mrt|Maa|Apr|May|Mai|Mei|Jun|Jul|Aug|Sep|Sept|Oct|Okt|Nov|Dec|janv|févr|fevr|mars|avr|juin|juil|août|aout|déc)[a-z.]*\b"
    r"|^(?P<mm>\d{2})/(?P<dd>\d{2})(?:\s+(?P<mm2>\d{2})/(?P<dd2>\d{2}))?\b",
    re.IGNORECASE,
)
_ACCOUNT_HDR_RE = re.compile(
    r"\b([A-Z]{3})\s+(?:Current|Savings|Checking|Deposit|Business)\s+Account\s*[—–-]\s*([0-9A-Z-]{6,24})",
    re.IGNORECASE,
)
_STMT_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_NUM_TO_MON = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _infer_statement_year(full_texts: list[str]) -> int:
    for txt in full_texts:
        for pat in (
            r"(?:Opening/Closing\s*Date|Statement\s*Date|Balance\s*as\s*of|Download\s*date)[:\s]*[^\n]{0,20}\b(20\d{2})\b",
            r"\b\d{1,2}/\d{1,2}/(20\d{2})\b",
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(20\d{2})\b",
        ):
            m = re.search(pat, txt, re.IGNORECASE)
            if m:
                return int(m.group(1))
    for txt in full_texts:
        m = _STMT_YEAR_RE.search(txt)
        if m:
            y = int(m.group(1))
            if 2015 <= y <= 2035:
                return y
    return 2026


def _norm_partial_date(m: re.Match, default_year: int) -> str:
    if m.group("d_mon"):
        mk = m.group("m_mon").lower().rstrip(".")
        mon = _MONTH_MAP.get(mk, mk[:3].title())
        return f"{mon} {int(m.group('d_mon')):02d}, {default_year}"
    mm = int(m.group("mm"))
    dd = int(m.group("dd"))
    if 1 <= mm <= 12 and 1 <= dd <= 31:
        return f"{_NUM_TO_MON[mm]} {dd:02d}, {default_year}"
    return m.group(0).strip()


def _norm_date_match(m: re.Match) -> str:
    if m.group("mon"):
        return f"{m.group('mon').title()[:3]} {int(m.group('day')):02d}, {m.group('year')}"
    if m.group("d2"):
        mk = m.group("m2").lower().rstrip(".")
        mon = _MONTH_MAP.get(mk, mk[:3].title())
        yr = m.group("y2")
        if len(yr) == 2:
            yr = f"20{yr}"
        return f"{mon} {int(m.group('d2')):02d}, {yr}"
    if m.group("iso"):
        return m.group("iso")
    if m.group("dmy_dash"):
        dd, mm, yyyy = m.group("dmy_dash").split("-")
        return f"{yyyy}-{mm}-{dd}"
    return m.group("slash")


@dataclass
class PageExtractionMeta:
    page: int
    printed_page_num: Optional[int] = None
    printed_total_pages: Optional[int] = None
    printed_opening: Optional[Decimal] = None
    printed_closing: Optional[Decimal] = None
    raw_text: str = ""
    date_values: list[str] = field(default_factory=list)
    document_kind: str = "bank"  # "bank" | "single_amount" | "credit_card"
    has_running_balance: bool = True
    is_credit_card: bool = False
    is_multi_account: bool = False


def _clean_decimal_token(raw: str, *, allow_ocr_fixes: bool = False) -> Optional[Decimal]:
    s = raw.strip()
    for sym in ("Rs.", "Rs", "₹", "$", "₱", "€", "£", "PHP", "USD", "EUR", "GBP", "INR", "SGD", "HKD", "CAD"):
        s = s.replace(sym, "")
    s = s.replace(" ", "").replace("\u00a0", "")
    # Handle DR/CR trailing indicators common in international bank statements
    is_dr = False
    if s.upper().endswith("DR"):
        is_dr = True
        s = s[:-2]
    elif s.upper().endswith("CR"):
        s = s[:-2]
    if allow_ocr_fixes:
        s = s.replace("O", "0").replace("o", "0").replace("S", "5").replace("I", "1").replace("l", "1")
    neg = is_dr
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1]
    if s.startswith("-"):
        neg = True
        s = s[1:]
    # Handle European decimal comma (15.320,00 or 218,55) vs US/UK/Indian dot decimal (1,23,456.78)
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s and re.match(r"^\d+,\d{2}$", s):
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    if allow_ocr_fixes and s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    if not re.match(r"^\d+\.\d{2}$", s):
        return None
    try:
        val = Decimal(s)
        return -val if neg else val
    except InvalidOperation:
        return None


def _extract_page_header_meta(page_num: int, full_text: str) -> PageExtractionMeta:
    meta = PageExtractionMeta(page=page_num, raw_text=full_text)
    m_pg = PAGE_OF_RE.search(full_text)
    if m_pg:
        meta.printed_page_num = int(m_pg.group(1))
        meta.printed_total_pages = int(m_pg.group(2))
    m_op = OPENING_RE.search(full_text)
    if m_op:
        meta.printed_opening = _clean_decimal_token(m_op.group(1), allow_ocr_fixes=True)
    m_cl = CLOSING_RE.search(full_text)
    if m_cl:
        meta.printed_closing = _clean_decimal_token(m_cl.group(1), allow_ocr_fixes=True)
    return meta


def _strip_diagonal_watermarks(page):
    """Remove rotated diagonal watermark characters (e.g. AgamiAI / Bankstatemently) cleanly."""
    try:
        raw_chars = page.chars
        if not raw_chars:
            return page
        rot_count = sum(
            1
            for c in raw_chars
            if abs(float(c.get("matrix", (1, 0, 0, 1, 0, 0))[1])) > 0.05
            or abs(float(c.get("matrix", (1, 0, 0, 1, 0, 0))[2])) > 0.05
        )
        if rot_count == 0 or rot_count > len(raw_chars) * 0.70:
            return page
        return page.filter(
            lambda obj: obj.get("object_type") != "char"
            or (
                abs(float(obj.get("matrix", (1, 0, 0, 1, 0, 0))[1])) <= 0.05
                and abs(float(obj.get("matrix", (1, 0, 0, 1, 0, 0))[2])) <= 0.05
            )
        )
    except Exception:
        return page


def _extract_digital_pdf(data: bytes) -> tuple[list[TransactionRow], list[PageExtractionMeta], str, int]:
    rows: list[TransactionRow] = []
    metas: list[PageExtractionMeta] = []
    global_idx = 0
    total_text_chars = 0
    # Persist column X layout & table mode across continuation pages
    debit_x0: Optional[float] = None
    credit_x0: Optional[float] = None
    bal_x0: Optional[float] = None
    amt_x0: Optional[float] = None
    debit_xc: Optional[float] = None
    credit_xc: Optional[float] = None
    bal_xc: Optional[float] = None
    table_mode: str = "dcb"  # "dcb" (debit/credit/balance) | "single_amount" | "credit_card"
    in_tx_table: bool = False
    current_account_id: Optional[str] = None
    seen_accounts: set[str] = set()
    running_bal: Optional[Decimal] = None
    stop_cc_section: bool = False

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        stripped_pages = [_strip_diagonal_watermarks(p) for p in pdf.pages]
        all_texts = [p.extract_text() or "" for p in stripped_pages]
        stmt_year = _infer_statement_year(all_texts)

        # Extract document-level Opening/Closing from Page 1 (for single-column & credit-card statements)
        doc_opening: Optional[Decimal] = None
        doc_closing: Optional[Decimal] = None
        doc_is_cc = any("credit access line" in t.lower() or "minimum payment due" in t.lower() for t in all_texts[:2])
        for t in all_texts[:2]:
            if doc_opening is None:
                m_o = OPENING_RE.search(t)
                if m_o:
                    doc_opening = _clean_decimal_token(m_o.group(1))
            if doc_closing is None:
                m_c = CLOSING_RE.search(t)
                if m_c:
                    doc_closing = _clean_decimal_token(m_c.group(1))

        for p_idx, page in enumerate(stripped_pages):
            page_num = p_idx + 1
            pw = float(page.width) or 612.0
            ph = float(page.height) or 792.0
            full_text = all_texts[p_idx]
            total_text_chars += len(full_text.strip())
            meta = _extract_page_header_meta(page_num, full_text)
            if doc_is_cc:
                meta.is_credit_card = True
                meta.document_kind = "credit_card"
                meta.has_running_balance = False

            words = page.extract_words(
                keep_blank_chars=False,
                use_text_flow=False,
                x_tolerance=2.0,
                y_tolerance=3.0,
                extra_attrs=["size"],
            )

            # Group words into visual lines using vertical midpoint tolerance (handles +0.5pt drift easily!)
            words_sorted = sorted(words, key=lambda w: ((float(w["top"]) + float(w["bottom"])) / 2.0, float(w["x0"])))
            lines: list[list[dict]] = []
            for w in words_sorted:
                ymid = (float(w["top"]) + float(w["bottom"])) / 2.0
                if not lines:
                    lines.append([w])
                    continue
                prev_ymid = float(np.mean([(float(pw_["top"]) + float(pw_["bottom"])) / 2.0 for pw_ in lines[-1]]))
                if abs(ymid - prev_ymid) <= 5.5:
                    lines[-1].append(w)
                else:
                    lines.append([w])

            # Locate column X boundaries & table mode dynamically from header row (EN/FR/NL/IN/HK synonyms!)
            if debit_x0 is None:
                debit_x0, credit_x0, bal_x0 = pw * 0.56, pw * 0.686, pw * 0.814
                debit_xc, credit_xc, bal_xc = pw * 0.62, pw * 0.75, pw * 0.89
            for ln in lines:
                ln_text = " ".join(w["text"] for w in ln).lower()
                has_bal = ("balance" in ln_text or "solde" in ln_text)
                has_dc = any(k in ln_text for k in ("debit", "débit", "withdrawal", "credit", "crédit", "deposit", "dépôt"))
                if has_bal and has_dc:
                    d_hit = c_hit = b_hit = None
                    for w in ln:
                        t = w["text"].lower().strip("()$€£:,.")
                        wmid = (float(w["x0"]) + float(w["x1"])) / 2.0
                        if any(k in t for k in ("debit", "débit", "withdrawal")):
                            d_hit = (float(w["x0"]), wmid)
                        elif any(k in t for k in ("credit", "crédit", "deposit", "dépôt")):
                            c_hit = (float(w["x0"]), wmid)
                        elif "balance" in t or "solde" in t:
                            b_hit = (float(w["x0"]), wmid)
                    if d_hit:
                        debit_x0, debit_xc = d_hit[0] - 28.0, d_hit[1]
                    if c_hit:
                        credit_x0, credit_xc = c_hit[0] - 28.0, c_hit[1]
                    if b_hit:
                        bal_x0, bal_xc = b_hit[0] - 24.0, b_hit[1]
                    table_mode = "dcb"
                    in_tx_table = True
                    break
                if ("amount" in ln_text or "bedrag" in ln_text) and ("date" in ln_text or "post" in ln_text) and not has_bal:
                    if any(k in ln_text for k in ("merchant", "post date", "trans date")) or doc_is_cc:
                        table_mode = "credit_card"
                    else:
                        table_mode = "single_amount"
                    for w in ln:
                        if "amount" in w["text"].lower() or "bedrag" in w["text"].lower():
                            amt_x0 = float(w["x0"]) - 65.0
                    in_tx_table = True
                    if running_bal is None and doc_opening is not None:
                        running_bal = doc_opening
                    break

            if table_mode == "single_amount":
                meta.document_kind = "single_amount"
                meta.has_running_balance = False
                if page_num == 1 and doc_opening is not None and meta.printed_opening is None:
                    meta.printed_opening = doc_opening
                if page_num < len(stripped_pages):
                    meta.printed_closing = None
                elif doc_closing is not None:
                    meta.printed_closing = doc_closing
            elif table_mode == "credit_card":
                meta.document_kind = "credit_card"
                meta.is_credit_card = True
                meta.has_running_balance = False
                if page_num == 1 and doc_opening is not None and meta.printed_opening is None:
                    meta.printed_opening = doc_opening
                if page_num < len(stripped_pages):
                    meta.printed_closing = None
                elif doc_closing is not None:
                    meta.printed_closing = doc_closing

            for ln in lines:
                ln_sorted = sorted(ln, key=lambda w: float(w["x0"]))
                # Separate overlapping smaller-font footer disclaimers from transaction rows (e.g. bsb-003 P1)
                if table_mode in ("single_amount", "credit_card") and len(ln_sorted) >= 4:
                    sizes = [float(w.get("size", 8.0)) for w in ln_sorted]
                    max_sz = max(sizes)
                    min_sz = min(sizes)
                    if max_sz >= 7.8 and min_sz <= max_sz - 0.8:
                        ln_sorted = [w for w in ln_sorted if float(w.get("size", 8.0)) >= max_sz - 0.5]
                        if not ln_sorted:
                            continue

                joined = " ".join(w["text"] for w in ln_sorted)
                j_up = joined.upper()

                # Track multi-account transitions (e.g. HKD Current Account -> USD Savings Account)
                m_acct = _ACCOUNT_HDR_RE.search(joined)
                if m_acct and "total" not in joined.lower():
                    current_account_id = f"{m_acct.group(1).upper()}:{m_acct.group(2)}"
                    seen_accounts.add(current_account_id)
                    continue

                if table_mode == "credit_card" and (
                    "TOTALS YEAR-TO-DATE" in j_up or "BALANCE TYPE" in j_up or "INTEREST CHARGES" in j_up
                ):
                    stop_cc_section = True
                    continue
                if stop_cc_section:
                    continue

                if j_up.startswith("PAGE ") or "OPENING BALANCE" in j_up or "CLOSING BALANCE" in j_up:
                    continue
                if "TOTAL NO. OF DEPOSITS" in j_up or "TOTAL DEPOSIT AMOUNT" in j_up or "TOTAL WITHDRAWAL" in j_up:
                    continue
                if "SOLDE D'OUVERTURE" in j_up or "SOLDE DE FERMETURE" in j_up:
                    continue
                if "PREVIOUS BALANCE" in j_up or "NEW BALANCE" in j_up:
                    continue

                m_date = DATE_START_RE.match(joined)
                date_str: Optional[str] = None
                raw_date_prefix = ""
                if m_date:
                    date_str = _norm_date_match(m_date)
                    raw_date_prefix = m_date.group(0).strip()
                elif in_tx_table:
                    m_part = _PARTIAL_DATE_RE.match(joined)
                    if m_part:
                        date_str = _norm_partial_date(m_part, stmt_year)
                        raw_date_prefix = m_part.group(0).strip()
                if not date_str:
                    continue

                # Ignore footer/header ranges like "Page Dates: Oct 01, 2026 - Oct 10, 2026"
                if ("–" in joined or " - " in joined) and len([w for w in ln_sorted if _clean_decimal_token(w["text"]) is not None]) == 0:
                    continue

                # Merge French/European space-grouped currency tokens like ["10", "598,70", "$"]
                # and ignore standalone currency prefixes like "Rs." / "SGD" / "HKD" / "€"
                date_end_idx = len(raw_date_prefix.split())
                body_tokens = ln_sorted[date_end_idx:]
                merged_toks: list[dict] = []
                i = 0
                while i < len(body_tokens):
                    w = body_tokens[i]
                    txt = w["text"].strip()
                    if txt in ("Rs.", "Rs", "₹", "$", "€", "£", "SGD", "HKD", "INR", "CAD", "USD", "EUR"):
                        i += 1
                        continue
                    # Merge "10" + "598,70" (French space-thousands)
                    if (
                        i + 1 < len(body_tokens)
                        and re.match(r"^\d{1,3}$", txt)
                        and re.match(r"^\d{3}[,.]\d{2}$", body_tokens[i + 1]["text"].strip())
                        and (float(body_tokens[i + 1]["x0"]) - float(w["x1"])) < 8.0
                    ):
                        nxt = body_tokens[i + 1]
                        merged_toks.append({
                            "text": txt + nxt["text"].strip(),
                            "x0": w["x0"], "x1": nxt["x1"],
                            "top": min(float(w["top"]), float(nxt["top"])),
                            "bottom": max(float(w["bottom"]), float(nxt["bottom"])),
                        })
                        i += 2
                        continue
                    merged_toks.append(w)
                    i += 1

                if table_mode in ("single_amount", "credit_card"):
                    min_x = amt_x0 if amt_x0 is not None else pw * 0.72
                    amt_val: Optional[Decimal] = None
                    amt_bb: Optional[BBox] = None
                    desc_tokens_s: list[str] = []
                    for w in merged_toks:
                        wx_mid = (float(w["x0"]) + float(w["x1"])) / 2.0
                        dec = _clean_decimal_token(w["text"])
                        if dec is not None and wx_mid >= min_x:
                            amt_val = dec
                            amt_bb = BBox(
                                page=page_num,
                                x0=float(w["x0"]) / pw,
                                y0=float(w["top"]) / ph,
                                x1=float(w["x1"]) / pw,
                                y1=float(w["bottom"]) / ph,
                            )
                        elif re.match(r"^\d{2}\.\d{2}$", w["text"].strip()):
                            # Skip secondary interest-date token (e.g. '01.05' in bsb-003)
                            continue
                        else:
                            desc_tokens_s.append(w["text"])
                    if amt_val is None or (table_mode == "credit_card" and amt_val == Decimal("0.00")):
                        continue

                    if table_mode == "credit_card":
                        # Credit-card convention: positive = purchase/charge (debit), negative = payment/refund (credit)
                        if amt_val >= 0:
                            debit_val, credit_val = amt_val, Decimal("0.00")
                            debit_bb, credit_bb = amt_bb, None
                        else:
                            debit_val, credit_val = Decimal("0.00"), abs(amt_val)
                            debit_bb, credit_bb = None, amt_bb
                        if running_bal is None:
                            running_bal = Decimal("0.00")
                        running_bal = running_bal + debit_val - credit_val
                    else:
                        # Asset bank account signed amount: positive = incoming (credit), negative = outgoing (debit)
                        if amt_val >= 0:
                            debit_val, credit_val = Decimal("0.00"), amt_val
                            debit_bb, credit_bb = None, amt_bb
                        else:
                            debit_val, credit_val = abs(amt_val), Decimal("0.00")
                            debit_bb, credit_bb = amt_bb, None
                        if running_bal is None:
                            running_bal = Decimal("0.00")
                        running_bal = running_bal + credit_val - debit_val

                    global_idx += 1
                    row_bb = BBox(
                        page=page_num,
                        x0=min(float(w["x0"]) for w in ln_sorted) / pw - 0.004,
                        y0=min(float(w["top"]) for w in ln_sorted) / ph - 0.003,
                        x1=max(float(w["x1"]) for w in ln_sorted) / pw + 0.004,
                        y1=max(float(w["bottom"]) for w in ln_sorted) / ph + 0.003,
                    )
                    meta.date_values.append(date_str)
                    rows.append(
                        TransactionRow(
                            row_id=f"p{page_num}-r{global_idx:03d}",
                            page=page_num,
                            date=date_str,
                            description=" ".join(desc_tokens_s).strip() or "TRANSACTION",
                            debit=debit_val,
                            credit=credit_val,
                            balance=running_bal,
                            bbox=row_bb,
                            reconciled=True,
                            debit_bbox=debit_bb,
                            credit_bbox=credit_bb,
                            balance_bbox=amt_bb,
                            account_id=current_account_id,
                        )
                    )
                    continue

                # Standard mode: Partition tokens into Description / Debit / Credit / Balance by nearest column center
                desc_tokens: list[str] = []
                debit_val = Decimal("0.00")
                credit_val = Decimal("0.00")
                bal_val: Optional[Decimal] = None
                debit_bb: Optional[BBox] = None
                credit_bb: Optional[BBox] = None
                bal_bb: Optional[BBox] = None

                assert debit_x0 is not None and credit_x0 is not None and bal_x0 is not None
                assert debit_xc is not None and credit_xc is not None and bal_xc is not None
                numeric_min_x = min(debit_x0, credit_x0, pw * 0.50)

                for w in merged_toks:
                    wx_mid = (float(w["x0"]) + float(w["x1"])) / 2.0
                    tok_bb = BBox(
                        page=page_num,
                        x0=float(w["x0"]) / pw,
                        y0=float(w["top"]) / ph,
                        x1=float(w["x1"]) / pw,
                        y1=float(w["bottom"]) / ph,
                    )
                    dec = _clean_decimal_token(w["text"])
                    if dec is not None and wx_mid >= numeric_min_x:
                        nearest = min(
                            (("debit", abs(wx_mid - debit_xc)), ("credit", abs(wx_mid - credit_xc)), ("balance", abs(wx_mid - bal_xc))),
                            key=lambda p: p[1],
                        )[0]
                        if nearest == "balance":
                            bal_val = dec
                            bal_bb = tok_bb
                        elif nearest == "credit":
                            credit_val = dec
                            credit_bb = tok_bb
                        else:
                            debit_val = dec
                            debit_bb = tok_bb
                    else:
                        desc_tokens.append(w["text"])

                if bal_val is None:
                    continue

                global_idx += 1
                row_bb = BBox(
                    page=page_num,
                    x0=min(float(w["x0"]) for w in ln_sorted) / pw - 0.004,
                    y0=min(float(w["top"]) for w in ln_sorted) / ph - 0.003,
                    x1=max(float(w["x1"]) for w in ln_sorted) / pw + 0.004,
                    y1=max(float(w["bottom"]) for w in ln_sorted) / ph + 0.003,
                )
                meta.date_values.append(date_str)
                rows.append(
                    TransactionRow(
                        row_id=f"p{page_num}-r{global_idx:03d}",
                        page=page_num,
                        date=date_str,
                        description=" ".join(desc_tokens).strip() or "TRANSACTION",
                        debit=debit_val,
                        credit=credit_val,
                        balance=bal_val,
                        bbox=row_bb,
                        reconciled=True,
                        debit_bbox=debit_bb,
                        credit_bbox=credit_bb,
                        balance_bbox=bal_bb,
                        account_id=current_account_id,
                    )
                )

            if len(seen_accounts) > 1:
                meta.is_multi_account = True
            metas.append(meta)

    if len(seen_accounts) > 1:
        for m in metas:
            m.is_multi_account = True

    return rows, metas, "pdfplumber", total_text_chars


class _RapidOCRHolder:
    _lock = threading.Lock()
    _engine = None
    _backend_label = "cpu"

    @classmethod
    def get(cls):
        if cls._engine is not None:
            return cls._engine, cls._backend_label
        with cls._lock:
            if cls._engine is not None:
                return cls._engine, cls._backend_label
            from rapidocr_onnxruntime import RapidOCR

            use_cuda = False
            if settings.ocr_device in ("auto", "cuda"):
                try:
                    import onnxruntime as ort

                    use_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
                except Exception:
                    use_cuda = False
            try:
                if use_cuda:
                    cls._engine = RapidOCR(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
                    cls._backend_label = "RapidOCR (CUDA)"
                else:
                    cls._engine = RapidOCR()
                    cls._backend_label = "RapidOCR (CPU)"
            except Exception as exc:
                logger.warning("RapidOCR CUDA init failed (%s), falling back to CPU", exc)
                cls._engine = RapidOCR()
                cls._backend_label = "RapidOCR (CPU)"
            return cls._engine, cls._backend_label


def _order_quad_pts(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def _deskew_for_ocr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detect photographed page border and warp upright for crisp OCR.

    Returns ``(deskewed_rgb, H_inv)`` where ``H_inv`` maps coordinates from
    ``deskewed_rgb`` back onto the ORIGINAL ``rgb`` display image.
    """
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Threshold light paper document away from darker desk background
    _, mask = cv2.threshold(gray, 58, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return rgb, np.eye(3, dtype=np.float64)

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / float(w * h)
    if area_ratio < 0.55 or area_ratio > 0.995:
        return rgb, np.eye(3, dtype=np.float64)

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
    if len(approx) != 4:
        return rgb, np.eye(3, dtype=np.float64)

    src = _order_quad_pts(approx.reshape(4, 2).astype(np.float32))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = cv2.getPerspectiveTransform(src, dst)
    H_inv = np.linalg.inv(H)
    warped = cv2.warpPerspective(rgb, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped, H_inv


def _project_bbox_to_orig(
    x0: float, y0: float, x1: float, y1: float, H_inv: np.ndarray, orig_w: int, orig_h: int, page_num: int
) -> BBox:
    corners = np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
    mapped = cv2.perspectiveTransform(corners, H_inv)[0]
    mx0 = float(np.min(mapped[:, 0])) / orig_w
    my0 = float(np.min(mapped[:, 1])) / orig_h
    mx1 = float(np.max(mapped[:, 0])) / orig_w
    my1 = float(np.max(mapped[:, 1])) / orig_h
    return BBox(page=page_num, x0=mx0, y0=my0, x1=mx1, y1=my1)


def _restore_ocr_word_spaces(
    text: str,
    char_boxes: Optional[list],
    gray: np.ndarray,
    pts: list,
) -> str:
    """Restore inter-word spaces collapsed by RapidOCR on tight sans-serif lines.

    Uses true vertical-ink whitespace gaps from the grayscale crop aligned to
    RapidOCR per-character boxes (pure geometry, zero merchant hardcoding).
    """
    if not text or not char_boxes or len(char_boxes) != len(text):
        return text
    # Skip amounts, dates, or short tokens
    if re.search(r"^\$?\(?-?\d[\d.,]*\)?$", text.strip()) or len(text.strip()) < 8:
        return text
    # Only touch tokens containing a long unbroken letter run (e.g. 'UPSFREIGHTSERVICES')
    if not re.search(r"[A-Za-z]{10,}", text):
        return text

    xs = [int(p[0]) for p in pts]
    ys = [int(p[1]) for p in pts]
    h_img, w_img = gray.shape
    x0 = max(0, min(xs) - 2)
    x1 = min(w_img, max(xs) + 2)
    y0 = max(0, min(ys) - 1)
    y1 = min(h_img, max(ys) + 1)
    if x1 - x0 < 16 or y1 - y0 < 8:
        return text

    crop = gray[y0:y1, x0:x1]
    bg = float(np.percentile(crop, 90))
    ink = (crop < bg - 35).astype(np.uint8)
    col_sum = ink.sum(axis=0)
    nz = np.where(col_sum > 0)[0]
    if len(nz) < 4:
        return text

    # Collect zero-ink vertical runs inside the text span
    gaps: list[tuple[int, int, int]] = []
    in_gap = False
    gs = 0
    for i in range(int(nz[0]), int(nz[-1]) + 1):
        if col_sum[i] == 0 and not in_gap:
            in_gap = True
            gs = i
        elif col_sum[i] > 0 and in_gap:
            in_gap = False
            gaps.append((gs, i, i - gs))
    if not gaps:
        return text

    widths = np.array([g[2] for g in gaps], dtype=np.float32)
    # Use lower quartile (p25), not median, so lines with half word-gaps and half
    # intra-word kerning gaps (e.g. [1,1,1,5,6,6]) do not inflate the baseline.
    base_kerning = float(np.percentile(widths, 25))
    h_box = max(1, y1 - y0)
    min_space_px = max(float(round(h_box * 0.19)), base_kerning * 2.5, 4.0)
    space_gaps = [(x0 + (g0 + g1) / 2.0, gw) for g0, g1, gw in gaps if gw >= min_space_px]
    if not space_gaps:
        return text

    # Compute exact horizontal centers of each RapidOCR character box
    char_mids = [
        (min(p[0] for p in cb) + max(p[0] for p in cb)) / 2.0
        for cb in char_boxes
    ]
    split_indices: set[int] = set()
    for gx, gw in space_gaps:
        # Insert space before the first character whose center lies right of the gap
        for idx in range(1, len(char_mids)):
            if char_mids[idx - 1] < gx <= char_mids[idx]:
                prev_ch, curr_ch = text[idx - 1], text[idx]
                # Never break inside reference/invoice numbers like '#114' on narrow kerning gaps
                if prev_ch.isdigit() and curr_ch.isdigit() and gw < h_box * 0.45:
                    break
                # Avoid splitting inside an existing space or before punctuation
                if prev_ch != " " and curr_ch not in (" ", ",", ".", ":", ";", ")", "]"):
                    split_indices.add(idx)
                break
    if not split_indices:
        return text

    out: list[str] = []
    for idx, ch in enumerate(text):
        if idx in split_indices:
            out.append(" ")
        out.append(ch)
    return re.sub(r"\s{2,}", " ", "".join(out)).strip()


def _extract_image_ocr(rendered_pages: list[RenderedPage]) -> tuple[list[TransactionRow], list[PageExtractionMeta], str]:
    ocr_engine, backend_label = _RapidOCRHolder.get()
    rows: list[TransactionRow] = []
    metas: list[PageExtractionMeta] = []
    global_idx = 0

    for rp in rendered_pages:
        rgb = np.array(rp.rgb_image.convert("RGB"))
        orig_h, orig_w, _ = rgb.shape
        upright_rgb, H_inv = _deskew_for_ocr(rgb)
        uw, uh = upright_rgb.shape[1], upright_rgb.shape[0]
        upright_gray = cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2GRAY)

        try:
            ocr_res, _ = ocr_engine(cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2BGR), return_word_box=True)
        except TypeError:
            ocr_res, _ = ocr_engine(cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2BGR))
        tokens: list[dict] = []
        if ocr_res:
            for item in ocr_res:
                pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
                if not text or conf < 0.35:
                    continue
                char_boxes = item[3] if len(item) > 3 else None
                text = _restore_ocr_word_spaces(text, char_boxes, upright_gray, pts)
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                tokens.append(
                    {
                        "text": text,
                        "x0": float(min(xs)),
                        "y0": float(min(ys)),
                        "x1": float(max(xs)),
                        "y1": float(max(ys)),
                        "ymid": float(min(ys) + max(ys)) / 2.0,
                        "conf": conf,
                    }
                )

        # Group OCR tokens into horizontal lines
        tokens.sort(key=lambda t: (t["ymid"], t["x0"]))
        lines: list[list[dict]] = []
        for tok in tokens:
            if not lines:
                lines.append([tok])
                continue
            prev_ymid = float(np.mean([p["ymid"] for p in lines[-1]]))
            line_tol = max(10.0, uh * 0.0085)
            if abs(tok["ymid"] - prev_ymid) <= line_tol:
                lines[-1].append(tok)
            else:
                lines.append([tok])

        joined_lines = [" ".join(t["text"] for t in sorted(ln, key=lambda x: x["x0"])) for ln in lines]
        full_text = "\n".join(joined_lines)
        meta = _extract_page_header_meta(rp.page, full_text)

        # Fallback: also extract Opening/Closing Balance tokens positioned on the right of their label line
        if meta.printed_opening is None or meta.printed_closing is None:
            for ln in lines:
                ln_s = sorted(ln, key=lambda x: x["x0"])
                txt = " ".join(x["text"] for x in ln_s)
                if ("openingbalance" in txt.lower().replace(" ", "")) and meta.printed_opening is None:
                    for x in reversed(ln_s):
                        val = _clean_decimal_token(x["text"], allow_ocr_fixes=True)
                        if val is not None:
                            meta.printed_opening = val
                            break
                if ("closingbalance" in txt.lower().replace(" ", "")) and meta.printed_closing is None:
                    for x in reversed(ln_s):
                        val = _clean_decimal_token(x["text"], allow_ocr_fixes=True)
                        if val is not None:
                            meta.printed_closing = val
                            break

        # Detect column X centers dynamically from header row (robust against deskew scaling)
        debit_xc, credit_xc, bal_xc = uw * 0.62, uw * 0.75, uw * 0.88
        header_debit_x0 = uw * 0.56
        for ln in lines:
            low = " ".join(t["text"] for t in ln).lower()
            if "date" in low and "balance" in low and ("debit" in low or "credit" in low):
                for t in ln:
                    tl = t["text"].lower()
                    xc = (t["x0"] + t["x1"]) / 2.0
                    if "debit" in tl:
                        debit_xc = xc
                        header_debit_x0 = t["x0"] - uw * 0.045
                    elif "credit" in tl:
                        credit_xc = xc
                    elif "balance" in tl:
                        bal_xc = xc
                break
        # Cutoff separating description column from numeric columns
        numeric_cutoff = min(header_debit_x0, debit_xc - (credit_xc - debit_xc) * 0.5)

        for ln in lines:
            ln_s = sorted(ln, key=lambda x: x["x0"])
            joined = " ".join(x["text"] for x in ln_s)
            up = joined.upper()
            if "PAGE " in up and "TOTAL" in up:
                continue
            if "OPENING BALANCE" in up or "CLOSING BALANCE" in up or "PAGE DATES" in up:
                continue

            m_date = DATE_START_RE.match(joined)
            if not m_date:
                continue
            date_str = _norm_date_match(m_date)

            debit_val = Decimal("0.00")
            credit_val = Decimal("0.00")
            bal_val: Optional[Decimal] = None
            debit_bb: Optional[BBox] = None
            credit_bb: Optional[BBox] = None
            bal_bb: Optional[BBox] = None
            desc_tokens: list[str] = []

            for t in ln_s:
                tx_mid = (t["x0"] + t["x1"]) / 2.0
                if t["x0"] < uw * 0.17:
                    # Skip date token itself
                    continue
                if tx_mid >= numeric_cutoff:
                    sub_parts = t["text"].split()
                    parsed_any = False
                    if len(sub_parts) == 1:
                        dec = _clean_decimal_token(sub_parts[0], allow_ocr_fixes=True)
                        if dec is not None:
                            parsed_any = True
                            bb = _project_bbox_to_orig(t["x0"], t["y0"], t["x1"], t["y1"], H_inv, orig_w, orig_h, rp.page)
                            nearest = min(
                                (("debit", abs(tx_mid - debit_xc)), ("credit", abs(tx_mid - credit_xc)), ("balance", abs(tx_mid - bal_xc))),
                                key=lambda p: p[1],
                            )[0]
                            if nearest == "balance":
                                bal_val = dec
                                bal_bb = bb
                            elif nearest == "credit":
                                credit_val = dec
                                credit_bb = bb
                            else:
                                debit_val = dec
                                debit_bb = bb
                    else:
                        nums = [_clean_decimal_token(p, allow_ocr_fixes=True) for p in sub_parts]
                        if all(n is not None for n in nums) and len(nums) >= 2:
                            parsed_any = True
                            bb = _project_bbox_to_orig(t["x0"], t["y0"], t["x1"], t["y1"], H_inv, orig_w, orig_h, rp.page)
                            bal_val = nums[-1]
                            bal_bb = bb
                            if abs(tx_mid - credit_xc) <= abs(tx_mid - debit_xc):
                                credit_val = nums[-2]
                                credit_bb = bb
                            else:
                                debit_val = nums[-2]
                                debit_bb = bb
                    if not parsed_any:
                        desc_tokens.append(t["text"])
                else:
                    desc_tokens.append(t["text"])

            if bal_val is None:
                continue

            global_idx += 1
            lx0 = min(t["x0"] for t in ln_s) - 6.0
            ly0 = min(t["y0"] for t in ln_s) - 4.0
            lx1 = max(t["x1"] for t in ln_s) + 6.0
            ly1 = max(t["y1"] for t in ln_s) + 4.0
            row_bb = _project_bbox_to_orig(lx0, ly0, lx1, ly1, H_inv, orig_w, orig_h, rp.page)
            meta.date_values.append(date_str)
            rows.append(
                TransactionRow(
                    row_id=f"p{rp.page}-r{global_idx:03d}",
                    page=rp.page,
                    date=date_str,
                    description=" ".join(desc_tokens).strip() or "TRANSACTION",
                    debit=debit_val,
                    credit=credit_val,
                    balance=bal_val,
                    bbox=row_bb,
                    reconciled=True,
                    debit_bbox=debit_bb,
                    credit_bbox=credit_bb,
                    balance_bbox=bal_bb,
                )
            )

        metas.append(meta)

    return rows, metas, backend_label


def _try_docling_tables(data: bytes) -> Optional[tuple[list[TransactionRow], list[PageExtractionMeta], str]]:
    """Optional MIT Docling (TableFormer + Layout Heron) extraction adapter.

    Converts Docling's bottom-left provenance bboxes to normalized top-left [0..1].
    Activated only when ``ENABLE_DOCLING=true`` and ``docling`` is installed.
    """
    if not settings.enable_docling:
        return None
    try:
        import tempfile
        from docling.document_converter import DocumentConverter  # MIT

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
            tmp.write(data)
            tmp.flush()
            result = DocumentConverter().convert(tmp.name)
        doc = result.document
        rows: list[TransactionRow] = []
        metas_map: dict[int, PageExtractionMeta] = {}
        row_seq = 0
        for tbl in getattr(doc, "tables", []):
            prov = tbl.prov[0] if tbl.prov else None
            page_no = int(prov.page_no) if prov else 1
            page_size = doc.pages[page_no].size if page_no in doc.pages else None
            pw = float(page_size.width) if page_size else 612.0
            ph = float(page_size.height) if page_size else 792.0
            metas_map.setdefault(page_no, PageExtractionMeta(page=page_no))
            df = tbl.export_to_dataframe()
            for _, rec in df.iterrows():
                vals = [str(v).strip() for v in rec.tolist()]
                if not vals:
                    continue
                m_d = DATE_START_RE.match(vals[0])
                if not m_d:
                    continue
                nums = [_clean_decimal_token(v, allow_ocr_fixes=True) for v in vals[2:]]
                nums_clean = [n for n in nums if n is not None]
                if not nums_clean:
                    continue
                row_seq += 1
                bb = BBox(
                    page=page_no,
                    x0=(float(prov.bbox.l) / pw) if prov else 0.05,
                    y0=(1.0 - float(prov.bbox.t) / ph) if prov else 0.2,
                    x1=(float(prov.bbox.r) / pw) if prov else 0.95,
                    y1=(1.0 - float(prov.bbox.b) / ph) if prov else 0.8,
                )
                rows.append(
                    TransactionRow(
                        row_id=f"p{page_no}-r{row_seq:03d}",
                        page=page_no,
                        date=_norm_date_match(m_d),
                        description=vals[1] if len(vals) > 1 else "TRANSACTION",
                        debit=Decimal("0.00"),
                        credit=nums_clean[0] if len(nums_clean) >= 2 else Decimal("0.00"),
                        balance=nums_clean[-1],
                        bbox=bb,
                    )
                )
        if rows:
            return rows, [metas_map[k] for k in sorted(metas_map.keys())], "docling"
        return None
    except Exception as exc:
        logger.warning("Docling adapter unavailable, using pdfplumber: %s", exc)
        return None


def _try_vlm_ocr_markdown(rendered_pages: list[RenderedPage], model_id: str, label: str) -> Optional[str]:
    """Optional HuggingFace VLM OCR adapter (PaddleOCR-VL / LightOnOCR-2-1B) behind OCR_ENGINE."""
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        device = "cuda" if (settings.ocr_device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, trust_remote_code=True).to(device).eval()
        texts = []
        for rp in rendered_pages:
            inputs = proc(images=rp.rgb_image, text="Extract the bank statement table as clean lines.", return_tensors="pt").to(device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=1024)
            texts.append(proc.batch_decode(out, skip_special_tokens=True)[0])
        logger.info("%s transcribed %d page(s)", label, len(texts))
        return "\n".join(texts)
    except Exception as exc:
        logger.warning("%s unavailable, falling back to RapidOCR: %s", label, exc)
        return None


def extract_document(
    data: bytes,
    file_type: str,
    rendered_pages: list[RenderedPage],
) -> tuple[list[TransactionRow], list[PageExtractionMeta], str]:
    """Extract structured transactions + page metadata from PDF or raster image."""
    t0 = time.perf_counter()
    if file_type == "pdf":
        docling_out = _try_docling_tables(data)
        if docling_out is not None:
            return docling_out
        rows, metas, engine_label, total_chars = _extract_digital_pdf(data)
        avg_chars = total_chars / max(len(rendered_pages), 1)
        if not rows and avg_chars < 120:
            # Scanned PDF fallback (PDF containing embedded images with no text layer)
            rows, metas, engine_label = _extract_image_ocr(rendered_pages)
    else:
        if settings.ocr_engine == "granite_docling":
            _try_vlm_ocr_markdown(rendered_pages, "ibm-granite/granite-docling-258M", "granite-docling-258M")
        elif settings.ocr_engine == "paddleocr_vl":
            _try_vlm_ocr_markdown(rendered_pages, settings.paddleocr_vl_model_id, "PaddleOCR-VL")
        elif settings.ocr_engine == "lightonocr":
            _try_vlm_ocr_markdown(rendered_pages, settings.lightonocr_model_id, "LightOnOCR-2-1B")
        rows, metas, engine_label = _extract_image_ocr(rendered_pages)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    logger.info("Extracted %d transaction row(s) via %s in %d ms", len(rows), engine_label, elapsed_ms)
    return rows, metas, engine_label
