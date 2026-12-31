"""Exact Decimal financial spreader with bbox citation lineage.

Computes:
  - Total Deposits
  - Total Withdrawals
  - Average Daily Balance (ADB)
  - NSF / Overdraft Count
  - Monthly Net Cash Flow
  - Estimated DSCR (vs configurable monthly debt service, default $4,500)
  - Policy Status (>= 1.25x pass, 1.00-1.24x warn, < 1.00x flag)
"""

from __future__ import annotations

import re
from datetime import timedelta
from decimal import Decimal, ROUND_HALF_UP

from app.pipeline.l4_domain_rules import parse_tx_date
from app.schemas import BBox, SpreadMetric, TransactionRow

TWO_DP = Decimal("0.01")
NSF_RE = re.compile(r"\b(NSF|NON[- ]?SUFFICIENT|OVERDRAFT|OD\s*FEE|RETURNED\s*ITEM|INSUFFICIENT\s*FUNDS)\b", re.IGNORECASE)


def _q(v: Decimal) -> Decimal:
    return v.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def _fmt_usd(v: Decimal) -> str:
    v = _q(v)
    sign = "-" if v < 0 else ""
    return f"{sign}${abs(v):,.2f}"


def compute_spread(
    transactions: list[TransactionRow],
    monthly_debt_service: Decimal = Decimal("4500.00"),
) -> list[SpreadMetric]:
    debt_service = _q(monthly_debt_service)
    if debt_service <= Decimal("0.00"):
        debt_service = Decimal("4500.00")

    credit_txs = [tx for tx in transactions if tx.credit > Decimal("0.00")]
    debit_txs = [tx for tx in transactions if tx.debit > Decimal("0.00")]
    nsf_txs = [
        tx
        for tx in transactions
        if NSF_RE.search(tx.description) or tx.balance < Decimal("0.00")
    ]

    total_deposits = _q(sum((tx.credit for tx in credit_txs), Decimal("0.00")))
    total_withdrawals = _q(sum((tx.debit for tx in debit_txs), Decimal("0.00")))
    net_cash_flow = _q(total_deposits - total_withdrawals)

    # Exact Decimal Average Daily Balance across calendar days spanned by transactions
    dated_bal: list[tuple] = []
    for tx in transactions:
        d = parse_tx_date(tx.date)
        if d is not None:
            dated_bal.append((d, tx.balance))

    if dated_bal:
        daily_end_bal: dict = {}
        for d, bal in dated_bal:
            daily_end_bal[d] = bal  # last balance of day wins
        min_d = min(daily_end_bal.keys())
        max_d = max(daily_end_bal.keys())
        running = daily_end_bal[min_d]
        total_days = 0
        bal_sum = Decimal("0.00")
        cur = min_d
        while cur <= max_d:
            if cur in daily_end_bal:
                running = daily_end_bal[cur]
            bal_sum += running
            total_days += 1
            cur += timedelta(days=1)
        adb = _q(bal_sum / Decimal(max(total_days, 1)))
    elif transactions:
        adb = _q(sum((tx.balance for tx in transactions), Decimal("0.00")) / Decimal(len(transactions)))
    else:
        adb = Decimal("0.00")

    dscr = _q(net_cash_flow / debt_service)
    if dscr >= Decimal("1.25"):
        dscr_status = "ok"
        policy_label = "APPROVE (≥ 1.25x)"
        policy_status = "ok"
    elif dscr >= Decimal("1.00"):
        dscr_status = "warn"
        policy_label = "REVIEW (1.00x–1.24x)"
        policy_status = "warn"
    else:
        dscr_status = "flag"
        policy_label = "DECLINE (< 1.00x)"
        policy_status = "flag"

    def uniq_bboxes(items: list[TransactionRow], col_attr: str = "") -> list[BBox]:
        seen = set()
        out: list[BBox] = []
        for tx in items:
            bb = getattr(tx, col_attr, None) if col_attr else None
            bb = bb or tx.bbox
            key = (bb.page, bb.x0, bb.y0, bb.x1, bb.y1)
            if key not in seen:
                seen.add(key)
                out.append(bb)
        return out

    all_citations = uniq_bboxes(transactions)
    balance_citations = uniq_bboxes(transactions, "balance_bbox")

    return [
        SpreadMetric(
            key="total_deposits",
            label="Total Deposits",
            value=_fmt_usd(total_deposits),
            status="ok" if total_deposits > 0 else "warn",
            citations=uniq_bboxes(credit_txs, "credit_bbox"),
            raw_value=str(total_deposits),
        ),
        SpreadMetric(
            key="total_withdrawals",
            label="Total Withdrawals",
            value=_fmt_usd(total_withdrawals),
            status="ok",
            citations=uniq_bboxes(debit_txs, "debit_bbox"),
            raw_value=str(total_withdrawals),
        ),
        SpreadMetric(
            key="avg_daily_balance",
            label="Average Daily Balance",
            value=_fmt_usd(adb),
            status="ok" if adb > 0 else "flag",
            citations=balance_citations[:10] if balance_citations else all_citations[:10],
            raw_value=str(adb),
        ),
        SpreadMetric(
            key="nsf_count",
            label="NSF / Overdraft Count",
            value=str(len(nsf_txs)),
            status="ok" if len(nsf_txs) == 0 else ("warn" if len(nsf_txs) == 1 else "flag"),
            citations=uniq_bboxes(nsf_txs),
            raw_value=str(len(nsf_txs)),
        ),
        SpreadMetric(
            key="net_cash_flow",
            label="Monthly Net Cash Flow",
            value=_fmt_usd(net_cash_flow),
            status="ok" if net_cash_flow > 0 else "flag",
            citations=all_citations[:12],
            raw_value=str(net_cash_flow),
        ),
        SpreadMetric(
            key="estimated_dscr",
            label="Estimated DSCR",
            value=f"{dscr:.2f}x",
            status=dscr_status,
            citations=all_citations[:8],
            raw_value=str(dscr),
        ),
        SpreadMetric(
            key="policy_status",
            label="Policy Status (≥ 1.25x)",
            value=policy_label,
            status=policy_status,
            citations=all_citations[:6],
            raw_value=str(dscr),
        ),
    ]
