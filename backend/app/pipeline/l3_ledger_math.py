"""Layer 3: Exact Decimal Ledger Math, Cross-Page Continuity & Date-Gap Detection.

Never uses Python ``float`` for balance checks or totals — all comparisons run
in ``decimal.Decimal`` with tolerance ``Decimal("0.01")``.
"""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Optional

from app.pipeline.extractor import PageExtractionMeta
from app.pipeline.l4_domain_rules import parse_tx_date
from app.schemas import Anomaly, BBox, LayerResult, TransactionRow

TOLERANCE = Decimal("0.01")
MAX_GAP_DAYS = 5


def run_l3_ledger_math(
    transactions: list[TransactionRow],
    page_metas: list[PageExtractionMeta],
) -> tuple[LayerResult, float, bool, list[dict]]:
    """Return ``(LayerResult, reconciliation_rate, continuity_ok, missing_gaps)``."""
    t0 = time.perf_counter()
    anomalies: list[Anomaly] = []
    missing_gaps: list[dict] = []
    continuity_ok = True
    score = 0

    meta_by_page = {m.page: m for m in page_metas}

    # If no transactions could be extracted, surface a clear warning rather than faking 100% pass
    if not transactions:
        elapsed = int((time.perf_counter() - t0) * 1000)
        return (
            LayerResult(
                layer="L3_MATH",
                status="warn",
                score=25,
                latency_ms=elapsed,
                summary="No structured transaction rows extracted for Decimal ledger verification.",
                anomalies=[
                    Anomaly(
                        id="l3-no-rows",
                        layer="L3_MATH",
                        severity="warn",
                        title="No rows extracted",
                        detail="Could not parse transaction rows from the uploaded document.",
                        bbox=None,
                    )
                ],
            ),
            0.0,
            False,
            [],
        )

    # 1. Cross-page printed Opening/Closing balance continuity + date gaps (> 5 days)
    sorted_pages = sorted(meta_by_page.keys())
    txs_by_page: dict[int, list[TransactionRow]] = {}
    for tx in transactions:
        txs_by_page.setdefault(tx.page, []).append(tx)

    for idx in range(1, len(sorted_pages)):
        prev_p = sorted_pages[idx - 1]
        curr_p = sorted_pages[idx]
        prev_meta = meta_by_page[prev_p]
        curr_meta = meta_by_page[curr_p]
        prev_txs = txs_by_page.get(prev_p, [])
        curr_txs = txs_by_page.get(curr_p, [])

        prev_close: Optional[Decimal] = (
            prev_meta.printed_closing if prev_meta.printed_closing is not None else (prev_txs[-1].balance if prev_txs else None)
        )
        curr_open: Optional[Decimal] = curr_meta.printed_opening
        # Reset continuity check cleanly when consecutive pages belong to different sub-accounts (e.g. HKD -> USD)
        cross_account = bool(
            prev_txs
            and curr_txs
            and prev_txs[-1].account_id
            and curr_txs[0].account_id
            and prev_txs[-1].account_id != curr_txs[0].account_id
        )
        if curr_open is None and curr_txs:
            first = curr_txs[0]
            if curr_meta.is_credit_card:
                curr_open = first.balance - first.debit + first.credit
            else:
                curr_open = first.balance - first.credit + first.debit

        bal_gap: Optional[Decimal] = None
        if not cross_account and prev_close is not None and curr_open is not None:
            bal_gap = curr_open - prev_close
            if abs(bal_gap) > TOLERANCE:
                continuity_ok = False
                jump_bbox = curr_txs[0].bbox if curr_txs else (prev_txs[-1].bbox if prev_txs else None)
                anomalies.append(
                    Anomaly(
                        id=f"l3-continuity-p{prev_p}-p{curr_p}",
                        layer="L3_MATH",
                        severity="critical",
                        title=f"Cross-page balance jump (P{prev_p} → P{curr_p})",
                        detail=(
                            f"Page {prev_p} closing balance ${prev_close:,.2f} does not match "
                            f"Page {curr_p} opening balance ${curr_open:,.2f} "
                            f"(gap: {'+' if bal_gap >= 0 else '-'}${abs(bal_gap):,.2f})."
                        ),
                        bbox=jump_bbox,
                    )
                )
                score += 35

        # Date gap check between last tx of prev_p and first tx of curr_p
        prev_last_d = parse_tx_date(prev_txs[-1].date) if prev_txs else None
        curr_first_d = parse_tx_date(curr_txs[0].date) if curr_txs else None
        gap_days = (curr_first_d - prev_last_d).days if (prev_last_d and curr_first_d) else 0
        if gap_days > MAX_GAP_DAYS:
            continuity_ok = False
            gap_label = f"{prev_txs[-1].date} → {curr_txs[0].date}"
            anomalies.append(
                Anomaly(
                    id=f"l3-dategap-p{prev_p}-p{curr_p}",
                    layer="L3_MATH",
                    severity="critical",
                    title=f"Missing date range: {gap_days - 1} day(s) ({gap_label})",
                    detail=(
                        f"Page {prev_p} ends on {prev_txs[-1].date} and Page {curr_p} resumes on "
                        f"{curr_txs[0].date} (gap of {gap_days} days > {MAX_GAP_DAYS}-day threshold). "
                        f"Likely missing intermediate statement page."
                    ),
                    bbox=curr_txs[0].bbox,
                )
            )
            score += 25
            missing_gaps.append(
                {
                    "from_page": prev_p,
                    "to_page": curr_p,
                    "start_date": prev_txs[-1].date,
                    "end_date": curr_txs[0].date,
                    "gap_days": gap_days,
                    "prev_closing": str(prev_close) if prev_close is not None else "",
                    "next_opening": str(curr_open) if curr_open is not None else "",
                    "balance_gap": str(bal_gap) if bal_gap is not None else "",
                    "expected_missing_page": (
                        (prev_meta.printed_page_num + 1)
                        if (prev_meta.printed_page_num and curr_meta.printed_page_num and curr_meta.printed_page_num > prev_meta.printed_page_num + 1)
                        else prev_p + 1
                    ),
                }
            )

    # Also catch explicit printed page-number skips (e.g. Page 1 of 3 -> Page 3 of 3) even if dates were tight
    for idx in range(1, len(sorted_pages)):
        pm = meta_by_page[sorted_pages[idx - 1]]
        cm = meta_by_page[sorted_pages[idx]]
        if pm.printed_page_num and cm.printed_page_num and cm.printed_page_num > pm.printed_page_num + 1:
            already = any(g["from_page"] == pm.page and g["to_page"] == cm.page for g in missing_gaps)
            if not already:
                continuity_ok = False
                missing_gaps.append(
                    {
                        "from_page": pm.page,
                        "to_page": cm.page,
                        "start_date": "",
                        "end_date": "",
                        "gap_days": 0,
                        "prev_closing": str(pm.printed_closing or ""),
                        "next_opening": str(cm.printed_opening or ""),
                        "balance_gap": "",
                        "expected_missing_page": pm.printed_page_num + 1,
                    }
                )

    # 2. Row-by-row exact Decimal running balance reconciliation
    reconciled_count = 0
    row_breaks = 0
    prev_tx: Optional[TransactionRow] = None

    for tx in transactions:
        meta = meta_by_page.get(tx.page)
        is_cc = bool(meta and meta.is_credit_card)
        is_new_account = bool(
            prev_tx is not None
            and tx.account_id
            and prev_tx.account_id
            and tx.account_id != prev_tx.account_id
        )
        is_first_on_page = prev_tx is None or prev_tx.page != tx.page or is_new_account

        if is_first_on_page:
            # Verify first row on page against that page's printed opening balance (if present & single-account)
            if meta and meta.printed_opening is not None and not is_new_account:
                expected = (meta.printed_opening + tx.debit - tx.credit) if is_cc else (meta.printed_opening + tx.credit - tx.debit)
                diff = tx.balance - expected
                ok = abs(diff) <= TOLERANCE
            else:
                ok = True
            tx.reconciled = ok
        else:
            expected = (prev_tx.balance + tx.debit - tx.credit) if is_cc else (prev_tx.balance + tx.credit - tx.debit)
            diff = tx.balance - expected
            ok = abs(diff) <= TOLERANCE
            tx.reconciled = ok

        if tx.reconciled:
            reconciled_count += 1
        else:
            row_breaks += 1
            diff_val = tx.balance - expected
            target_bbox: BBox = tx.credit_bbox if (tx.credit > 0 and tx.credit_bbox) else (tx.balance_bbox or tx.bbox)
            prev_ref = prev_tx.balance if prev_tx else (meta.printed_opening if meta and meta.printed_opening is not None else Decimal("0.00"))
            anomalies.append(
                Anomaly(
                    id=f"l3-rowbreak-{tx.row_id}",
                    layer="L3_MATH",
                    severity="critical",
                    title=f"Running balance break on {tx.date} (Δ ${abs(diff_val):,.2f})",
                    detail=(
                        f"Row {tx.row_id} ('{tx.description}'): prev ${prev_ref:,.2f} "
                        f"+ credit ${tx.credit:,.2f} - debit ${tx.debit:,.2f} = expected ${expected:,.2f}, "
                        f"but statement shows ${tx.balance:,.2f} (discrepancy {'+' if diff_val >= 0 else '-'}${abs(diff_val):,.2f})."
                    ),
                    bbox=target_bbox,
                )
            )
            score += 45 if row_breaks == 1 else 15

        prev_tx = tx

    # Also verify each page's printed closing balance matches its last transaction row (catches spliced last-row errors)
    for p_num in sorted_pages:
        meta = meta_by_page[p_num]
        ptxs = txs_by_page.get(p_num, [])
        if meta.printed_closing is not None and ptxs:
            diff_close = ptxs[-1].balance - meta.printed_closing
            if abs(diff_close) > TOLERANCE:
                anomalies.append(
                    Anomaly(
                        id=f"l3-closing-mismatch-p{p_num}",
                        layer="L3_MATH",
                        severity="critical",
                        title=f"Page {p_num} closing summary mismatch",
                        detail=(
                            f"Last transaction balance (${ptxs[-1].balance:,.2f}) differs from "
                            f"printed Page {p_num} Closing Balance (${meta.printed_closing:,.2f})."
                        ),
                        bbox=ptxs[-1].balance_bbox or ptxs[-1].bbox,
                    )
                )
                score += 25

    reconciliation_rate = round(reconciled_count / len(transactions), 4)
    score = min(100, score)

    if any(a.severity == "critical" for a in anomalies):
        status = "flag"
    elif anomalies:
        status = "warn"
    else:
        status = "pass"

    elapsed = int((time.perf_counter() - t0) * 1000)
    if not anomalies:
        summary = (
            f"100% exact Decimal reconciliation ({reconciled_count}/{len(transactions)} rows) "
            f"and continuous balances across {len(sorted_pages)} page(s)."
        )
    else:
        summary = (
            f"Reconciled {reconciled_count}/{len(transactions)} rows ({reconciliation_rate * 100:.1f}%). "
            f"{row_breaks} balance break(s), {len(missing_gaps)} cross-page gap(s)."
        )

    return (
        LayerResult(
            layer="L3_MATH",
            status=status,
            score=score,
            latency_ms=elapsed,
            summary=summary,
            anomalies=anomalies,
        ),
        reconciliation_rate,
        continuity_ok,
        missing_gaps,
    )
