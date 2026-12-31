"""Layer 4: Domain & Bank-Underwriting Anomaly Rules (pure Decimal math).

Detects:
  1. ACH / Wire / Payroll items dated on Sundays (US banking holiday/non-clearing day)
  2. Round-number deposit spikes (``credit % Decimal('1000') == 0``)
  3. Repeated daily/weekly debits matching MCA / loan-stacking keywords
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from datetime import datetime
from decimal import Decimal

from app.schemas import Anomaly, LayerResult, TransactionRow

# Theoretical Benford's Law first-digit probabilities for digits 1..9
_BENFORD_PROBS = {d: math.log10(1.0 + 1.0 / d) for d in range(1, 10)}

# Match both spaced text (digital PDFs) and OCR-collapsed text (e.g. "GUSTOPAYROLL", "MERCHANTCASHADVANCE")
SUNDAY_CLEARING_RE = re.compile(
    r"(?:\b(?:ACH|WIRE|PAYROLL|DIRECT\s*DEP|NACHA|FEDWIRE)\b|PAYROLL|FEDWIRE|NACHA|DIRECTDEP)",
    re.IGNORECASE,
)
MCA_KEYWORD_RE = re.compile(
    r"(?:\b(?:MCA|MERCHANT\s*CASH|CASH\s*ADV|ADVANCE|KABBAGE|ONDECK|ON\s*DECK|FUNDBOX|CREDIBLY|CAPYTAL|FORA\s*FIN|DAILY\s*DEBIT|ACH\s*ADV|LOAN\s*STACK|WORKING\s*CAP)\b"
    r"|MERCHANTCASH|CASHADV|KABBAGE|ONDECK|FUNDBOX|CREDIBLY|CAPYTAL|DAILYDEBIT|LOANSTACK|WORKINGCAP)",
    re.IGNORECASE,
)


def parse_tx_date(raw: str):
    cleaned = raw.strip().replace(".", "")
    for fmt in ("%b %d, %Y", "%b %d %Y", "%d %b %Y", "%B %d, %Y", "%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def _vendor_key(desc: str) -> str:
    tokens = re.sub(r"[^A-Z0-9 ]+", " ", desc.upper()).split()
    return " ".join(tokens[:3]) if tokens else desc.upper()


def run_l4_domain_rules(transactions: list[TransactionRow]) -> LayerResult:
    t0 = time.perf_counter()
    anomalies: list[Anomaly] = []
    score = 0

    round_deposits: list[TransactionRow] = []
    mca_hits: list[TransactionRow] = []
    sunday_hits: list[TransactionRow] = []

    for tx in transactions:
        d = parse_tx_date(tx.date)
        if d is not None and d.weekday() == 6 and SUNDAY_CLEARING_RE.search(tx.description):
            sunday_hits.append(tx)
            anomalies.append(
                Anomaly(
                    id=f"l4-sunday-{tx.row_id}",
                    layer="L4_DOMAIN",
                    severity="critical",
                    title="Sunday ACH/Wire/Payroll clearing date",
                    detail=f"{tx.date} is a Sunday; '{tx.description}' cannot settle via standard ACH/Wire/Payroll rails.",
                    bbox=tx.bbox,
                )
            )
            score += 35

        if tx.credit > Decimal("0.00") and (tx.credit % Decimal("1000.00")) == Decimal("0.00"):
            round_deposits.append(tx)

        if tx.debit > Decimal("0.00") and MCA_KEYWORD_RE.search(tx.description):
            mca_hits.append(tx)

    total_credits = sum(1 for tx in transactions if tx.credit > Decimal("0.00"))
    if len(round_deposits) >= 2 and (total_credits == 0 or len(round_deposits) / total_credits >= 0.15):
        for tx in round_deposits:
            anomalies.append(
                Anomaly(
                    id=f"l4-round-{tx.row_id}",
                    layer="L4_DOMAIN",
                    severity="warn",
                    title="Round-number deposit spike",
                    detail=f"Exact round-$1,000 credit (${tx.credit:,.2f}) on {tx.date} ({tx.description}). {len(round_deposits)} round deposits detected.",
                    bbox=tx.credit_bbox or tx.bbox,
                )
            )
        score += min(35, 12 * len(round_deposits))

    if mca_hits:
        counts = Counter(_vendor_key(tx.description) for tx in mca_hits)
        repeated = [k for k, v in counts.items() if v >= 2]
        sev = "critical" if repeated or len(mca_hits) >= 2 else "warn"
        for tx in mca_hits:
            anomalies.append(
                Anomaly(
                    id=f"l4-mca-{tx.row_id}",
                    layer="L4_DOMAIN",
                    severity=sev,
                    title="Potential MCA / loan-stacking debit",
                    detail=f"Debit ${tx.debit:,.2f} on {tx.date} matches MCA/advance keyword pattern ('{tx.description}').",
                    bbox=tx.debit_bbox or tx.bbox,
                )
            )
        score += 40 if repeated else 20

    # 4. Benford's Law first-digit chi-square test across positive transaction amounts (>= 20 items)
    # Catches fabricated statements with unnatural repeated leading digits (df=8, p<0.01 -> chi2 > 20.09)
    pos_amounts = [
        tx.credit if tx.credit > Decimal("0.00") else tx.debit
        for tx in transactions
        if (tx.credit > Decimal("0.00") or tx.debit > Decimal("0.00"))
    ]
    benford_chi2 = 0.0
    if len(pos_amounts) >= 20:
        first_digits: Counter[int] = Counter()
        for amt in pos_amounts:
            s = str(abs(amt)).lstrip("0").replace(".", "")
            if s and s[0].isdigit() and s[0] != "0":
                first_digits[int(s[0])] += 1
        n_fd = sum(first_digits.values())
        if n_fd >= 20:
            benford_chi2 = sum(
                ((first_digits.get(d, 0) - n_fd * _BENFORD_PROBS[d]) ** 2) / (n_fd * _BENFORD_PROBS[d])
                for d in range(1, 10)
            )
            if benford_chi2 > 20.09:
                anomalies.append(
                    Anomaly(
                        id="l4-benford-spike",
                        layer="L4_DOMAIN",
                        severity="warn",
                        title=f"Benford's Law deviation (χ²={benford_chi2:.1f}, p<0.01)",
                        detail=(
                            f"Leading-digit distribution across {n_fd} amounts deviates significantly "
                            f"from Benford's Law (χ²={benford_chi2:.2f} > 20.09 critical threshold, df=8)."
                        ),
                        bbox=None,
                    )
                )
                score += 18

    score = min(100, score)
    if any(a.severity == "critical" for a in anomalies):
        status = "flag"
    elif anomalies:
        status = "warn"
    else:
        status = "pass"

    elapsed = int((time.perf_counter() - t0) * 1000)
    if not anomalies:
        bf_note = f" Benford χ²={benford_chi2:.2f}." if len(pos_amounts) >= 20 else ""
        summary = f"No Sunday clearing dates, round-$1k deposit spikes, or MCA loan-stacking debits detected.{bf_note}"
    else:
        summary = (
            f"Detected {len(sunday_hits)} Sunday rail item(s), "
            f"{len(round_deposits)} round-$1k deposit(s), "
            f"{len(mca_hits)} MCA/advance pattern debit(s)."
        )

    return LayerResult(
        layer="L4_DOMAIN",
        status=status,
        score=score,
        latency_ms=elapsed,
        summary=summary,
        anomalies=anomalies,
    )
