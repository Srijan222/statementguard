"""Deterministic synthetic bank statement generator for StatementGuard.

Generates zero-PII SMB bank statement presets in ``backend/samples/``:
  - preset_a_clean.pdf         : Authentic 3-page baseline (single %%EOF, Helvetica, exact Decimal math)
  - preset_b_vector_edit.pdf   : Incremental update (2+ %%EOF), Smallpdf/Canva /Producer, Courier +0.5pt +$100k edit on P2
  - preset_c_photo_splice.jpg  : Math-consistent Q98-on-Q70 splice on P1 with perspective warp, vignette & noise
  - preset_d_missing_page.pdf  : Incomplete packet (Pages 1 & 3 only -> Oct 10 -> Oct 21 gap + balance jump)
  - preset_d_missing_page2.pdf : Missing Page 2 isolated for live borrower stip upload
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pikepdf
import pypdfium2 as pdfium
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
PAGE_W, PAGE_H = letter  # 612.0 x 792.0 pt
TWO_DP = Decimal("0.01")

# Fixed table geometry (ReportLab bottom-up coordinates, points)
MARGIN_L = 36.0
MARGIN_R = 576.0
TABLE_TOP_Y = 594.0
HEADER_H = 22.0
ROW_H = 25.0
ROWS_PER_PAGE = 15

COL_DATE_X0, COL_DATE_X1 = MARGIN_L, 108.0
COL_DESC_X0, COL_DESC_X1 = 108.0, 342.0
COL_DEBIT_X0, COL_DEBIT_X1 = 342.0, 420.0
COL_CREDIT_X0, COL_CREDIT_X1 = 420.0, 498.0
COL_BAL_X0, COL_BAL_X1 = 498.0, MARGIN_R

CREDIT_RIGHT_X = 492.0
DEBIT_RIGHT_X = 414.0
BAL_RIGHT_X = 570.0
DATE_LEFT_X = 42.0
DESC_LEFT_X = 114.0

BANK_NAME = "METRO PACIFIC BUSINESS BANK"
ACCOUNT_HOLDER = "Harborline Roasters LLC"
ACCOUNT_ADDRESS = "418 Maritime Way, Suite 220, Seattle, WA 98104"
ACCOUNT_MASK = "Business Checking •••• 4821"
PERIOD_LABEL = "October 1, 2026 – October 31, 2026"
OPENING_BALANCE = Decimal("42850.00")

# Preset B target: Page 2 (index 1), row index 4 (5th row on page 2)
PRESET_B_PAGE_IDX = 1
PRESET_B_ROW_IDX = 4
PRESET_B_DELTA = Decimal("100000.00")

# Preset C target: Page 1 (index 0), row index 14 (last row on page 1, Oct 10)
PRESET_C_PAGE_IDX = 0
PRESET_C_ROW_IDX = 14
PRESET_C_DELTA = Decimal("10000.00")


@dataclass(frozen=True)
class TxSpec:
    tx_date: date
    description: str
    debit: Decimal
    credit: Decimal


@dataclass(frozen=True)
class ComputedTx:
    tx_date: date
    description: str
    debit: Decimal
    credit: Decimal
    balance: Decimal


def q(val: Decimal) -> Decimal:
    return val.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def fmt_amt(val: Decimal) -> str:
    return f"{q(val):,.2f}"


def fmt_usd(val: Decimal) -> str:
    return f"${q(val):,.2f}"


def fmt_date(d: date) -> str:
    return d.strftime("%b %d, %Y")


def build_transactions() -> list[TxSpec]:
    """45 realistic SMB transactions across Oct 2026 (zero Sunday ACH/Wire/Payroll, zero round-$1k spikes, zero MCA)."""
    d = Decimal
    z = d("0.00")
    specs = [
        # Page 1: Oct 01 - Oct 10, 2026 (15 rows)
        TxSpec(date(2026, 10, 1), "STRIPE MERCHANT PAYOUT #9012", z, d("4827.45")),
        TxSpec(date(2026, 10, 1), "WESTSIDE COMMERCIAL LEASE", d("4250.00"), z),
        TxSpec(date(2026, 10, 2), "SQUARE POS SETTLEMENT", z, d("3194.20")),
        TxSpec(date(2026, 10, 2), "PACIFIC GREEN COFFEE IMPORT", d("3480.75"), z),
        TxSpec(date(2026, 10, 3), "WHOLE FOODS INV #8821", z, d("6412.88")),
        TxSpec(date(2026, 10, 5), "TOAST ONLINE ORDERS BATCH", z, d("2738.64")),
        TxSpec(date(2026, 10, 5), "COMMERCE ELECTRIC UTILITY", d("684.32"), z),
        TxSpec(date(2026, 10, 6), "SYSCO RESTAURANT SUPPLY", d("1942.50"), z),
        TxSpec(date(2026, 10, 6), "STRIPE MERCHANT PAYOUT #9041", z, d("5218.30")),
        TxSpec(date(2026, 10, 7), "UPS FREIGHT SERVICES", d("528.90"), z),
        TxSpec(date(2026, 10, 7), "LOCAL CAFE WHOLESALE #114", z, d("2385.10")),
        TxSpec(date(2026, 10, 8), "GUSTO PAYROLL DISBURSEMENT", d("8420.15"), z),
        TxSpec(date(2026, 10, 9), "METROPOLITAN WATER DEPT", d("312.40"), z),
        TxSpec(date(2026, 10, 9), "SQUARE POS SETTLEMENT", z, d("4112.75")),
        TxSpec(date(2026, 10, 10), "CARD SETTLEMENT BATCH #408", z, d("2945.15")),
        # Page 2: Oct 12 - Oct 20, 2026 (15 rows; Oct 11 is Sunday)
        TxSpec(date(2026, 10, 12), "STRIPE MERCHANT PAYOUT #9088", z, d("5486.90")),
        TxSpec(date(2026, 10, 12), "PACKAGING WORLD LLC INV #332", d("1265.40"), z),
        TxSpec(date(2026, 10, 13), "CITY BAKERY WHOLESALE #209", z, d("3714.60")),
        TxSpec(date(2026, 10, 13), "COMCAST BUSINESS FIBER", d("249.99"), z),
        TxSpec(date(2026, 10, 14), "NORTHWEST GROCERS ACH #774", z, d("3842.60")),
        TxSpec(date(2026, 10, 14), "EQUIPMENT MAINT ROASTER CO", d("890.00"), z),
        TxSpec(date(2026, 10, 15), "TOAST ONLINE ORDERS BATCH", z, d("2619.85")),
        TxSpec(date(2026, 10, 15), "INSURANCE PREMIUM LIBERTY", d("1145.00"), z),
        TxSpec(date(2026, 10, 16), "SQUARE POS SETTLEMENT", z, d("4328.40")),
        TxSpec(date(2026, 10, 16), "PACIFIC GREEN COFFEE IMPORT", d("4125.60"), z),
        TxSpec(date(2026, 10, 17), "CARD SETTLEMENT BATCH #419", z, d("3156.25")),
        TxSpec(date(2026, 10, 19), "STRIPE MERCHANT PAYOUT #9124", z, d("4912.35")),
        TxSpec(date(2026, 10, 19), "SYSCO RESTAURANT SUPPLY", d("1688.20"), z),
        TxSpec(date(2026, 10, 20), "HARBOR HOTEL WHOLESALE #55", z, d("2847.90")),
        TxSpec(date(2026, 10, 20), "GUSTO PAYROLL TAX DEPOSIT", d("2184.75"), z),
        # Page 3: Oct 21 - Oct 31, 2026 (15 rows; Oct 25 is Sunday)
        TxSpec(date(2026, 10, 21), "WHOLE FOODS INV #8904", z, d("5834.12")),
        TxSpec(date(2026, 10, 21), "FEDEX GROUND LOGISTICS", d("612.80"), z),
        TxSpec(date(2026, 10, 22), "GUSTO PAYROLL DISBURSEMENT", d("8395.60"), z),
        TxSpec(date(2026, 10, 22), "STRIPE MERCHANT PAYOUT #9167", z, d("4629.55")),
        TxSpec(date(2026, 10, 23), "SQUARE POS SETTLEMENT", z, d("3891.40")),
        TxSpec(date(2026, 10, 23), "COLUMBIA BEAN SUPPLIERS", d("2975.30"), z),
        TxSpec(date(2026, 10, 24), "CARD SETTLEMENT BATCH #431", z, d("2764.80")),
        TxSpec(date(2026, 10, 26), "TOAST ONLINE ORDERS BATCH", z, d("3048.95")),
        TxSpec(date(2026, 10, 26), "SEATTLE SANITATION UTILITY", d("198.45"), z),
        TxSpec(date(2026, 10, 27), "SOUNDVIEW CAFE GROUP #612", z, d("4276.30")),
        TxSpec(date(2026, 10, 28), "QUICKBOOKS SOFTWARE SUB", d("185.00"), z),
        TxSpec(date(2026, 10, 28), "STRIPE MERCHANT PAYOUT #9205", z, d("4418.70")),
        TxSpec(date(2026, 10, 29), "PACIFIC ROASTING PARTS INC", d("1340.25"), z),
        TxSpec(date(2026, 10, 30), "SQUARE POS SETTLEMENT", z, d("3984.65")),
        TxSpec(date(2026, 10, 31), "CARD SETTLEMENT BATCH #445", z, d("2652.10")),
    ]
    assert len(specs) == ROWS_PER_PAGE * 3
    for s in specs:
        assert s.tx_date.weekday() != 6, f"Sunday tx not allowed in clean preset: {s}"
        if s.credit > 0:
            assert s.credit % Decimal("1000") != 0, f"Round deposit not allowed: {s}"
    return specs


def compute_ledger(specs: Iterable[TxSpec], opening: Decimal) -> list[ComputedTx]:
    bal = q(opening)
    out: list[ComputedTx] = []
    for s in specs:
        bal = q(bal + q(s.credit) - q(s.debit))
        out.append(ComputedTx(s.tx_date, s.description, q(s.debit), q(s.credit), bal))
    return out


def row_baseline_y(row_idx: int) -> float:
    """Exact PDF bottom-up baseline y coordinate for text inside a table row."""
    row_top = TABLE_TOP_Y - HEADER_H - row_idx * ROW_H
    return row_top - 16.0


def row_rect_bottom_up(row_idx: int) -> tuple[float, float, float, float]:
    row_top = TABLE_TOP_Y - HEADER_H - row_idx * ROW_H
    return (MARGIN_L, row_top - ROW_H, MARGIN_R, row_top)


def draw_statement_pdf(
    output_path: Path,
    computed: list[ComputedTx],
    opening_balance: Decimal,
    *,
    producer: str = "Metro Pacific Statement Engine 2.4",
    author: str = "Metro Pacific Business Bank",
    title: str = "Monthly Business Checking Statement - October 2026",
) -> None:
    """Render a crisp 3-page statement PDF using a single Helvetica font family."""
    total_pages = len(computed) // ROWS_PER_PAGE
    c = canvas.Canvas(str(output_path), pagesize=letter, pageCompression=0)
    c.setAuthor(author)
    c.setTitle(title)
    c.setCreator(producer)
    c.setSubject("Synthetic SMB Bank Statement - Zero PII")
    # Also set producer string on the underlying PDF doc info
    c._doc.info.producer = producer

    page_opening = q(opening_balance)
    for p_idx in range(total_pages):
        page_rows = computed[p_idx * ROWS_PER_PAGE : (p_idx + 1) * ROWS_PER_PAGE]
        page_credits = sum((r.credit for r in page_rows), Decimal("0.00"))
        page_debits = sum((r.debit for r in page_rows), Decimal("0.00"))
        page_closing = page_rows[-1].balance

        # Top navy masthead
        c.setFillColor(colors.HexColor("#0F172A"))
        c.rect(0, PAGE_H - 76, PAGE_W, 76, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#38BDF8"))
        c.rect(0, PAGE_H - 79, PAGE_W, 3, fill=1, stroke=0)

        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 15)
        c.drawString(MARGIN_L, PAGE_H - 36, BANK_NAME)
        c.setFont("Helvetica", 8.5)
        c.setFillColor(colors.HexColor("#CBD5E1"))
        c.drawString(MARGIN_L, PAGE_H - 54, "Commercial Deposit Statement  |  Treasury Services  |  Member FDIC")

        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 10)
        c.drawRightString(MARGIN_R, PAGE_H - 36, f"Page {p_idx + 1} of {total_pages}")
        c.setFont("Helvetica", 8.5)
        c.setFillColor(colors.HexColor("#CBD5E1"))
        c.drawRightString(MARGIN_R, PAGE_H - 54, PERIOD_LABEL)

        # Account details (left) & Page Summary box (right)
        c.setFillColor(colors.HexColor("#F8FAFC"))
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.setLineWidth(0.75)
        c.roundRect(MARGIN_L, 616, 286, 76, 4, fill=1, stroke=1)
        c.roundRect(334, 616, MARGIN_R - 334, 76, 4, fill=1, stroke=1)

        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(MARGIN_L + 12, 673, ACCOUNT_HOLDER)
        c.setFont("Helvetica", 8.2)
        c.setFillColor(colors.HexColor("#334155"))
        c.drawString(MARGIN_L + 12, 658, ACCOUNT_ADDRESS)
        c.drawString(MARGIN_L + 12, 642, ACCOUNT_MASK)
        c.drawString(
            MARGIN_L + 12,
            627,
            f"Page Dates: {fmt_date(page_rows[0].tx_date)} – {fmt_date(page_rows[-1].tx_date)}",
        )

        # Right summary box
        summary_items = [
            ("Opening Balance:", fmt_usd(page_opening)),
            ("Total Credits (+):", fmt_usd(page_credits)),
            ("Total Debits (-):", fmt_usd(page_debits)),
            ("Closing Balance:", fmt_usd(page_closing)),
        ]
        sy = 674
        for idx, (lbl, val) in enumerate(summary_items):
            is_last = idx == len(summary_items) - 1
            c.setFont("Helvetica-Bold" if is_last else "Helvetica", 8.5)
            c.setFillColor(colors.HexColor("#0F172A") if is_last else colors.HexColor("#475569"))
            c.drawString(346, sy, lbl)
            c.drawRightString(MARGIN_R - 12, sy, val)
            sy -= 15.5

        # Transaction section heading
        c.setFont("Helvetica-Bold", 9)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.drawString(MARGIN_L, 602, "ACCOUNT ACTIVITY  (Amounts in USD)")

        # Table header
        c.setFillColor(colors.HexColor("#1E293B"))
        c.rect(MARGIN_L, TABLE_TOP_Y - HEADER_H, MARGIN_R - MARGIN_L, HEADER_H, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 8.5)
        hy = TABLE_TOP_Y - 14.5
        c.drawString(DATE_LEFT_X, hy, "Date")
        c.drawString(DESC_LEFT_X, hy, "Description")
        c.drawRightString(DEBIT_RIGHT_X, hy, "Debit ($)")
        c.drawRightString(CREDIT_RIGHT_X, hy, "Credit ($)")
        c.drawRightString(BAL_RIGHT_X, hy, "Balance ($)")

        # Rows
        for r_idx, tx in enumerate(page_rows):
            x0, y0, x1, y1 = row_rect_bottom_up(r_idx)
            bg = "#F8FAFC" if r_idx % 2 == 1 else "#FFFFFF"
            c.setFillColor(colors.HexColor(bg))
            c.rect(x0, y0, x1 - x0, y1 - y0, fill=1, stroke=0)
            c.setStrokeColor(colors.HexColor("#E2E8F0"))
            c.setLineWidth(0.5)
            c.line(x0, y0, x1, y0)

            by = row_baseline_y(r_idx)
            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont("Helvetica", 8.5)
            c.drawString(DATE_LEFT_X, by, fmt_date(tx.tx_date))
            c.drawString(DESC_LEFT_X, by, tx.description)
            if tx.debit > 0:
                c.drawRightString(DEBIT_RIGHT_X, by, fmt_amt(tx.debit))
            if tx.credit > 0:
                c.drawRightString(CREDIT_RIGHT_X, by, fmt_amt(tx.credit))
            c.drawRightString(BAL_RIGHT_X, by, fmt_amt(tx.balance))

        # Outer table border & crisp vertical column dividers
        table_bottom_y = TABLE_TOP_Y - HEADER_H - ROWS_PER_PAGE * ROW_H
        c.setStrokeColor(colors.HexColor("#94A3B8"))
        c.setLineWidth(0.8)
        c.rect(MARGIN_L, table_bottom_y, MARGIN_R - MARGIN_L, TABLE_TOP_Y - table_bottom_y, fill=0, stroke=1)
        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.setLineWidth(0.5)
        for vx in (COL_DATE_X1, COL_DESC_X1, COL_DEBIT_X1, COL_CREDIT_X1):
            c.line(vx, table_bottom_y, vx, TABLE_TOP_Y - HEADER_H)

        # Page footer summary box
        c.setFillColor(colors.HexColor("#F1F5F9"))
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.setLineWidth(0.6)
        c.rect(MARGIN_L, 142, MARGIN_R - MARGIN_L, 32, fill=1, stroke=1)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(MARGIN_L + 10, 154, f"PAGE {p_idx + 1} TOTALS")
        c.drawRightString(DEBIT_RIGHT_X, 154, fmt_amt(page_debits))
        c.drawRightString(CREDIT_RIGHT_X, 154, fmt_amt(page_credits))
        c.drawRightString(BAL_RIGHT_X, 154, fmt_amt(page_closing))

        # Notice & compliance footer
        c.setFillColor(colors.HexColor("#64748B"))
        c.setFont("Helvetica", 7.2)
        c.drawString(
            MARGIN_L,
            52,
            "IMPORTANT: Please examine this statement promptly and report discrepancies within 30 days. "
            "ACH and Wire items post on banking business days only.",
        )
        c.drawString(
            MARGIN_L,
            39,
            "Metro Pacific Business Bank  •  Synthetic Test Statement (Zero Real PII)  •  Support: 800-555-0199",
        )
        c.drawRightString(MARGIN_R, 39, f"REF: MPBB-202610-4821-P{p_idx + 1}")

        page_opening = page_closing
        c.showPage()

    c.save()


def _parse_startxref(raw: bytes) -> int:
    m = re.findall(rb"startxref\s+(\d+)", raw)
    if not m:
        raise ValueError("Missing startxref in base PDF")
    return int(m[-1])


def _parse_trailer_size_and_root(raw: bytes) -> tuple[int, str, str]:
    size_m = re.findall(rb"/Size\s+(\d+)", raw)
    root_m = re.findall(rb"/Root\s+(\d+\s+\d+\s+R)", raw)
    info_m = re.findall(rb"/Info\s+(\d+\s+\d+\s+R)", raw)
    if not size_m or not root_m:
        raise ValueError("Missing /Size or /Root in PDF trailer")
    info_ref = info_m[-1].decode("ascii") if info_m else ""
    return int(size_m[-1]), root_m[-1].decode("ascii"), info_ref


def generate_preset_b(clean_path: Path, out_path: Path, computed: list[ComputedTx]) -> None:
    """Create Preset B via real ISO-32000-1 incremental PDF update (2+ %%EOF markers).

    1. Modifies Page 2's target deposit in-place inside an incrementally appended
       /Contents stream (using Courier font shifted +0.5pt vertically) so pdfplumber
       extracts the exact altered amount (+$100,000.00) with NO ghost digits behind it,
       while leaving subsequent running balances un-updated so L3 flags the exact row.
    2. Sets /Producer to "Smallpdf / Canva PDF Editor" in a new /Info object.
    3. Appends an authentic incremental xref section + trailer (/Prev) + %%EOF.
    """
    raw_orig = clean_path.read_bytes()
    orig_startxref = _parse_startxref(raw_orig)
    orig_size, root_ref, orig_info_ref = _parse_trailer_size_and_root(raw_orig)

    # Read object numbers & font entries inside the open pikepdf context
    font_entries: list[str] = []
    with pikepdf.open(clean_path) as pdf:
        page2 = pdf.pages[PRESET_B_PAGE_IDX]
        page2_objgen = page2.objgen
        contents_objgen = page2.Contents.objgen
        orig_stream_bytes = page2.Contents.read_bytes()
        info_objgen = pdf.trailer.Info.objgen if "/Info" in pdf.trailer else None
        parent_ref = f"{page2.Parent.objgen[0]} {page2.Parent.objgen[1]} R"
        mediabox = " ".join(f"{float(v):g}" for v in page2.MediaBox)
        if "/Font" in page2.Resources:
            for fk, fv in page2.Resources["/Font"].items():
                if hasattr(fv, "objgen") and fv.objgen != (0, 0):
                    font_entries.append(f"{fk} {fv.objgen[0]} {fv.objgen[1]} R")
                else:
                    base_font = str(fv.get("/BaseFont", "/Helvetica"))
                    encoding = str(fv.get("/Encoding", "/WinAnsiEncoding"))
                    font_entries.append(
                        f"{fk} << /Type /Font /Subtype /Type1 /BaseFont {base_font} /Encoding {encoding} >>"
                    )

    target_tx = computed[PRESET_B_PAGE_IDX * ROWS_PER_PAGE + PRESET_B_ROW_IDX]
    orig_amt_str = fmt_amt(target_tx.credit)
    tampered_amt_str = fmt_amt(target_tx.credit + PRESET_B_DELTA)
    orig_by = row_baseline_y(PRESET_B_ROW_IDX)
    shifted_by = orig_by + 0.5  # +0.5pt vertical baseline drift

    # Remove the original credit amount text operation so pdfplumber sees only the forged Courier string
    orig_text = orig_stream_bytes.decode("latin-1")
    pattern = re.compile(
        rf"BT\s+[^E]*?\({re.escape(orig_amt_str)}\)\s*Tj\s*ET",
        re.DOTALL,
    )
    new_text, count = pattern.subn("", orig_text, count=1)
    if count != 1:
        # Fallback: replace just the literal string inside its Tj block (ReportLab emits Tm + Tj)
        literal_pat = re.compile(rf"\({re.escape(orig_amt_str)}\)\s*Tj")
        new_text, count = literal_pat.subn("() Tj", orig_text, count=1)
        if count != 1:
            raise RuntimeError(f"Could not locate target deposit '{orig_amt_str}' on Page 2 stream")

    # Estimate Courier 8.5pt width (fixed-pitch 0.6 * font_size per glyph)
    courier_size = 8.5
    tampered_width = len(tampered_amt_str) * (courier_size * 0.6)
    tampered_x = CREDIT_RIGHT_X - tampered_width

    # Append visible forged deposit drawn in Courier shifted +0.5pt vertically
    injected_ops = (
        "\nq\n"
        "0.06 0.09 0.16 rg\n"
        "BT\n"
        f"/F_Tamper {courier_size:.2f} Tf\n"
        f"1 0 0 1 {tampered_x:.2f} {shifted_by:.2f} Tm\n"
        f"({tampered_amt_str}) Tj\n"
        "ET\n"
        "Q\n"
    )
    updated_stream_bytes = (new_text + injected_ops).encode("latin-1")

    courier_obj_id = orig_size
    page2_res_obj_id = orig_size + 1
    next_id = orig_size + 2

    # Incremental update payload
    buf = io.BytesIO()
    buf.write(raw_orig)
    if not raw_orig.endswith(b"\n"):
        buf.write(b"\n")

    offsets: dict[int, int] = {}

    def write_obj(obj_id: int, body: bytes) -> None:
        offsets[obj_id] = buf.tell()
        buf.write(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.write(body)
        if not body.endswith(b"\n"):
            buf.write(b"\n")
        buf.write(b"endobj\n")

    # 1. Courier Type1 font object
    write_obj(
        courier_obj_id,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    )

    # 2. Updated Resources dict for Page 2 adding /F_Tamper
    font_entries.append(f"/F_Tamper {courier_obj_id} 0 R")
    fonts_str = " ".join(font_entries)
    write_obj(
        page2_res_obj_id,
        f"<< /ProcSet [ /PDF /Text /ImageB /ImageC /ImageI ] /Font << {fonts_str} >> >>".encode("ascii"),
    )

    # 3. Updated Contents stream object (same obj ID as Page 2's original Contents!)
    c_id = contents_objgen[0]
    stream_header = f"<< /Length {len(updated_stream_bytes)} >>\nstream\n".encode("ascii")
    write_obj(c_id, stream_header + updated_stream_bytes + b"\nendstream")

    # 4. Updated Page 2 dict referencing new /Resources
    p_id = page2_objgen[0]
    write_obj(
        p_id,
        (
            f"<< /Type /Page /Parent {parent_ref} /MediaBox [ {mediabox} ] "
            f"/Contents {c_id} 0 R /Resources {page2_res_obj_id} 0 R >>"
        ).encode("ascii"),
    )

    # 5. Updated /Info dict advertising Smallpdf / Canva PDF Editor
    if info_objgen is not None:
        info_id = info_objgen[0]
        info_ref = f"{info_id} 0 R"
    else:
        info_id = next_id
        next_id += 1
        info_ref = f"{info_id} 0 R"

    write_obj(
        info_id,
        (
            b"<< /Author (Metro Pacific Business Bank) "
            b"/Title (Monthly Business Checking Statement - October 2026) "
            b"/Creator (Smallpdf Online PDF Editor) "
            b"/Producer (Smallpdf / Canva PDF Editor) "
            b"/Subject (Synthetic SMB Bank Statement - Modified) "
            b"/ModDate (D:20261102141822-07'00') >>"
        ),
    )

    # Write incremental xref subsections (one per contiguous object id)
    xref_pos = buf.tell()
    buf.write(b"xref\n")
    for obj_id in sorted(offsets.keys()):
        buf.write(f"{obj_id} 1\n".encode("ascii"))
        buf.write(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))

    new_size = max(next_id, max(offsets.keys()) + 1)
    trailer = (
        f"trailer\n<< /Size {new_size} /Root {root_ref} /Info {info_ref} /Prev {orig_startxref} >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    buf.write(trailer)

    out_path.write_bytes(buf.getvalue())

    # Sanity-verify via pikepdf that the incremental update parses cleanly
    with pikepdf.open(out_path) as check:
        assert len(check.pages) == 3
        assert "Smallpdf" in str(check.docinfo.get("/Producer", ""))


def _render_pdf_page_rgb(pdf_path: Path, page_idx: int, dpi: int = 150) -> np.ndarray:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = doc[page_idx]
        bitmap = page.render(scale=dpi / 72.0)
        pil_img = bitmap.to_pil().convert("RGB")
        return np.array(pil_img)
    finally:
        doc.close()


def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def _pdf_box_to_px(
    x0_pt: float, y0_pt: float, x1_pt: float, y1_pt: float, img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    """Convert ReportLab bottom-up PDF points to pixel box (x0, y0, x1, y1)."""
    sx = img_w / PAGE_W
    sy = img_h / PAGE_H
    px0 = max(0, int(round(x0_pt * sx)))
    px1 = min(img_w, int(round(x1_pt * sx)))
    py0 = max(0, int(round((PAGE_H - y1_pt) * sy)))
    py1 = min(img_h, int(round((PAGE_H - y0_pt) * sy)))
    return px0, py0, px1, py1


def generate_preset_c(
    clean_path: Path,
    out_path: Path,
    specs: list[TxSpec],
    tmp_dir: Path,
) -> None:
    """Create Preset C: authentic skewed Q68 smartphone photo with math-consistent Q98 spliced patches."""
    dpi = 150
    base_rgb = _render_pdf_page_rgb(clean_path, PRESET_C_PAGE_IDX, dpi=dpi)
    h, w, _ = base_rgb.shape

    # Render an altered math-consistent statement PDF (Page 1 last row +$10,000.00)
    altered_specs = list(specs)
    target = altered_specs[PRESET_C_ROW_IDX]
    altered_specs[PRESET_C_ROW_IDX] = TxSpec(
        tx_date=target.tx_date,
        description=target.description,
        debit=target.debit,
        credit=q(target.credit + PRESET_C_DELTA),
    )
    altered_computed = compute_ledger(altered_specs, OPENING_BALANCE)
    altered_pdf = tmp_dir / "_tmp_preset_c_source.pdf"
    draw_statement_pdf(altered_pdf, altered_computed, OPENING_BALANCE)
    altered_rgb = _render_pdf_page_rgb(altered_pdf, PRESET_C_PAGE_IDX, dpi=dpi)
    altered_pdf.unlink(missing_ok=True)

    # Apply identical subtle handheld perspective warp & vignette to both source layers
    pad_x = 18
    pad_y = 18
    cw, ch = w + pad_x * 2, h + pad_y * 2
    src_pts = np.float32([[pad_x, pad_y], [pad_x + w, pad_y], [pad_x + w, pad_y + h], [pad_x, pad_y + h]])
    dst_pts = np.float32([
        [pad_x + 14, pad_y + 10],
        [pad_x + w - 8, pad_y + 2],
        [pad_x + w - 2, pad_y + h - 12],
        [pad_x + 6, pad_y + h - 4],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    nx = (xx - cw * 0.48) / (cw * 0.55)
    ny = (yy - ch * 0.44) / (ch * 0.58)
    vignette = np.clip(1.0 - 0.14 * (nx * nx + ny * ny), 0.80, 1.0)[..., None]
    rng = np.random.default_rng(20261031)

    def _warp_and_light(img_rgb: np.ndarray, add_noise: bool) -> np.ndarray:
        canvas_rgb = np.full((ch, cw, 3), 24, dtype=np.uint8)
        canvas_rgb[pad_y : pad_y + h, pad_x : pad_x + w] = img_rgb
        warped = cv2.warpPerspective(
            canvas_rgb, M, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(24, 28, 36)
        )
        lit = warped.astype(np.float32) * vignette
        if add_noise:
            lit += rng.normal(0.0, 0.7, size=lit.shape).astype(np.float32)
        return np.clip(np.round(lit), 0, 255).astype(np.uint8)

    # Real forgery flow:
    # 1. Authentic photo is captured/saved at JPEG Q=70 (uniform baseline compression)
    # 2. Forger splices edited numeric patches compressed at JPEG Q=98 onto the Q=70 photo
    # 3. Exported at high quality (Q=98, 4:4:4) preserving the sharp Q98-vs-Q70 ELA mismatch
    photo_base_q70 = _jpeg_roundtrip(_warp_and_light(base_rgb, add_noise=True), quality=70)
    # Wait: use clean Q=98 splice overlay (slightly higher local sensor texture preserved vs smoothed Q=70 photo)
    splice_src_q98 = _jpeg_roundtrip(_warp_and_light(altered_rgb, add_noise=False), quality=98)

    # Also compute warped mask of the exact spliced numeric patches
    patch_boxes_pt = [
        (COL_CREDIT_X0 + 2, row_rect_bottom_up(PRESET_C_ROW_IDX)[1] + 2, COL_BAL_X1 - 2, row_rect_bottom_up(PRESET_C_ROW_IDX)[3] - 2),
        (COL_CREDIT_X0 + 2, 144.0, COL_BAL_X1 - 2, 172.0),
        (465.0, 620.0, 566.0, 666.0),
    ]
    mask = np.zeros((ch, cw), dtype=np.uint8)
    for bx0, by0, bx1, by1 in patch_boxes_pt:
        px0, py0, px1, py1 = _pdf_box_to_px(bx0, by0, bx1, by1, w, h)
        mask[pad_y + py0 : pad_y + py1, pad_x + px0 : pad_x + px1] = 255
    warped_mask = cv2.warpPerspective(mask, M, (cw, ch), flags=cv2.INTER_NEAREST)

    spliced = photo_base_q70.copy()
    spliced[warped_mask > 127] = splice_src_q98[warped_mask > 127]

    # Save with Q=98 (standard high-quality export from image editor) so Q70 vs Q98 ELA signature remains unmistakable
    Image.fromarray(spliced).save(out_path, format="JPEG", quality=98, subsampling=0)


def generate_preset_d(clean_path: Path, missing_out: Path, page2_out: Path) -> None:
    """Split Preset A into Pages [1, 3] (incomplete packet) and isolated [2] (stip upload)."""
    with pikepdf.open(clean_path) as pdf:
        # Incomplete packet: Page 1 (Oct 1-10) + Page 3 (Oct 21-31)
        inc = pikepdf.Pdf.new()
        inc.pages.append(pdf.pages[0])
        inc.pages.append(pdf.pages[2])
        inc.docinfo["/Author"] = "Metro Pacific Business Bank"
        inc.docinfo["/Producer"] = "Metro Pacific Statement Engine 2.4"
        inc.docinfo["/Title"] = "Monthly Business Checking Statement - October 2026"
        inc.save(missing_out)

        # Missing Page 2 isolated
        p2 = pikepdf.Pdf.new()
        p2.pages.append(pdf.pages[1])
        p2.docinfo["/Author"] = "Metro Pacific Business Bank"
        p2.docinfo["/Producer"] = "Metro Pacific Statement Engine 2.4"
        p2.docinfo["/Title"] = "Monthly Business Checking Statement - Page 2 of 3"
        p2.save(page2_out)


def build_l4_stress_transactions() -> list[TxSpec]:
    """Synthetic L4 Domain Risk stress statement (clean math/PDF, severe domain red flags)."""
    d = Decimal
    z = d("0.00")
    return [
        # Sunday clearing date (Oct 11, 2026 IS a Sunday!)
        TxSpec(date(2026, 10, 5), "STRIPE MERCHANT PAYOUT #8101", z, d("5000.00")),  # round $1k #1
        TxSpec(date(2026, 10, 6), "WESTSIDE COMMERCIAL LEASE", d("4200.00"), z),
        TxSpec(date(2026, 10, 7), "MERCHANT CASH ADVANCE DAILY DEBIT #1", d("485.00"), z),  # MCA #1
        TxSpec(date(2026, 10, 8), "MERCHANT CASH ADVANCE DAILY DEBIT #2", d("485.00"), z),  # MCA #2
        TxSpec(date(2026, 10, 9), "WHOLE FOODS INV #9910", z, d("6000.00")),  # round $1k #2
        TxSpec(date(2026, 10, 9), "MERCHANT CASH ADVANCE DAILY DEBIT #3", d("485.00"), z),  # MCA #3
        TxSpec(date(2026, 10, 11), "GUSTO PAYROLL ACH DISBURSEMENT", d("6125.50"), z),  # SUNDAY PAYROLL/ACH!
        TxSpec(date(2026, 10, 12), "CASH DEPOSIT BRANCH #14", z, d("4000.00")),  # round $1k #3
        TxSpec(date(2026, 10, 13), "COMMERCE ELECTRIC UTILITY", d("540.25"), z),
        TxSpec(date(2026, 10, 14), "MERCHANT CASH ADVANCE DAILY DEBIT #4", d("485.00"), z),  # MCA #4
        TxSpec(date(2026, 10, 15), "TOAST ONLINE ORDERS BATCH", z, d("2418.75")),
        TxSpec(date(2026, 10, 16), "SYSCO RESTAURANT SUPPLY", d("1380.40"), z),
        TxSpec(date(2026, 10, 17), "SQUARE POS SETTLEMENT", z, d("3184.20")),
        TxSpec(date(2026, 10, 19), "KABBAGE WORKING CAP ADVANCE DEBIT", d("625.00"), z),  # MCA stack #2
        TxSpec(date(2026, 10, 20), "STRIPE MERCHANT PAYOUT #8142", z, d("3642.90")),
    ]


def generate_copy_move_fixture(clean_path: Path, out_path: Path) -> None:
    """Create eval_copy_move_clone.jpg: clones one numeric credit cell pixel-for-pixel onto another row.

    Same background photo & JPEG quality (no Q-table mismatch), isolating Copy-Move clone detection!
    """
    base_rgb = _render_pdf_page_rgb(clean_path, 0, dpi=150)
    h, w, _ = base_rgb.shape
    rng = np.random.default_rng(77412)
    noisy = np.clip(base_rgb.astype(np.float32) + rng.normal(0.0, 1.2, base_rgb.shape), 0, 255).astype(np.uint8)
    # Row index 4 (Oct 03, WHOLE FOODS INV #8821 credit 6,412.88) -> clone onto Row index 10 (Oct 07 credit cell)
    _, src_y0, _, src_y1 = row_rect_bottom_up(4)
    _, dst_y0, _, dst_y1 = row_rect_bottom_up(10)
    sx0, sy0, sx1, sy1 = _pdf_box_to_px(COL_CREDIT_X0 + 4, src_y0 + 3, COL_CREDIT_X1 - 3, src_y1 - 3, w, h)
    dx0, dy0, dx1, dy1 = _pdf_box_to_px(COL_CREDIT_X0 + 4, dst_y0 + 3, COL_CREDIT_X1 - 3, dst_y1 - 3, w, h)
    # Match exact slice shape
    ph = min(sy1 - sy0, dy1 - dy0)
    pw = min(sx1 - sx0, dx1 - dx0)
    cloned = noisy.copy()
    cloned[dy0 : dy0 + ph, dx0 : dx0 + pw] = noisy[sy0 : sy0 + ph, sx0 : sx0 + pw]
    Image.fromarray(cloned).save(out_path, format="JPEG", quality=92, subsampling=0)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_transactions()
    computed = compute_ledger(specs, OPENING_BALANCE)

    preset_a = SAMPLES_DIR / "preset_a_clean.pdf"
    preset_b = SAMPLES_DIR / "preset_b_vector_edit.pdf"
    preset_c = SAMPLES_DIR / "preset_c_photo_splice.jpg"
    preset_d = SAMPLES_DIR / "preset_d_missing_page.pdf"
    preset_d_p2 = SAMPLES_DIR / "preset_d_missing_page2.pdf"
    eval_l4 = SAMPLES_DIR / "eval_l4_domain_risk.pdf"
    eval_clone = SAMPLES_DIR / "eval_copy_move_clone.jpg"

    draw_statement_pdf(preset_a, computed, OPENING_BALANCE)
    generate_preset_b(preset_a, preset_b, computed)
    generate_preset_c(preset_a, preset_c, specs, SAMPLES_DIR)
    generate_preset_d(preset_a, preset_d, preset_d_p2)
    draw_statement_pdf(
        eval_l4,
        compute_ledger(build_l4_stress_transactions(), Decimal("28500.00")),
        Decimal("28500.00"),
        title="L4 Domain Risk Stress Test - October 2026",
    )
    generate_copy_move_fixture(preset_a, eval_clone)

    print("Generated StatementGuard presets:")
    for path in (preset_a, preset_b, preset_c, preset_d, preset_d_p2, eval_l4, eval_clone):
        size_kb = path.stat().st_size / 1024.0
        extra = ""
        if path.suffix.lower() == ".pdf":
            raw = path.read_bytes()
            eof_count = raw.count(b"%%EOF")
            with pikepdf.open(path) as pdf:
                pages = len(pdf.pages)
                prod = str(pdf.docinfo.get("/Producer", ""))
            extra = f" | pages={pages} | %%EOF={eof_count} | Producer={prod!r}"
        else:
            with Image.open(path) as im:
                extra = f" | size={im.width}x{im.height} | mode={im.mode}"
        print(f"  - {path.name} ({size_kb:.1f} KB){extra}")

    p1_close = computed[14].balance
    p2_close = computed[29].balance
    p3_close = computed[44].balance
    total_credits = sum((t.credit for t in computed), Decimal("0.00"))
    total_debits = sum((t.debit for t in computed), Decimal("0.00"))
    net_cf = total_credits - total_debits
    dscr = (net_cf / Decimal("4500.00")).quantize(Decimal("0.01"))
    print(f"Ledger summary (Preset A): opening={fmt_usd(OPENING_BALANCE)} credits={fmt_usd(total_credits)} debits={fmt_usd(total_debits)} net={fmt_usd(net_cf)} dscr={dscr}x")
    print(f"Page closings: P1={fmt_usd(p1_close)} | P2={fmt_usd(p2_close)} | P3={fmt_usd(p3_close)}")


if __name__ == "__main__":
    main()
