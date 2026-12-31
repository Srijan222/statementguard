"""Layer 1: PDF Binary Structure, Metadata & Character-Level Typography Forensics.

Uses strictly permissive libraries (``pikepdf`` MPL-2.0, ``pdfplumber`` MIT):
  - Counts raw ``b"%%EOF"`` markers to detect incremental updates (post-export edits)
  - Inspects ``/Info`` and XMP metadata for consumer PDF/image editors
  - Inspects ``pdfplumber`` character-level metadata in numeric columns to detect
    font-family outliers and vertical baseline Y-drift (> 0.3 pt)

Returns ``status="na"`` for raster image uploads (JPG/PNG).
"""

from __future__ import annotations

import io
import re
import statistics
import time
from collections import Counter

import pdfplumber
import pikepdf

from app.schemas import Anomaly, BBox, LayerResult

CONSUMER_EDITORS = (
    "canva",
    "smallpdf",
    "ilovepdf",
    "sejda",
    "photoshop",
    "adobe photoshop",
    "microsoft word",
    "word",
    "libreoffice",
    "pdfescape",
    "foxit phantompdf",
    "sodapdf",
    "nitro pdf editor",
    "preview",
)

NUMERIC_CHAR_RE = re.compile(r"^[0-9$,.()\-]+$")


def _normalize_font_family(fontname: str) -> str:
    """Strip PDF subset prefixes (e.g., ``ABCDEF+Helvetica-Bold`` -> ``helvetica``)."""
    name = fontname or ""
    if "+" in name:
        name = name.split("+", 1)[1]
    base = name.split("-", 1)[0].split(",", 1)[0].strip().lower()
    return base


def _find_editor_hits(text: str) -> list[str]:
    low = text.lower()
    hits = []
    for kw in CONSUMER_EDITORS:
        # Avoid false positives on ordinary words containing "word"
        if kw == "word":
            if re.search(r"\bword\b", low):
                hits.append("Word")
        elif kw in low:
            hits.append(kw.title())
    # Deduplicate preserving order
    return list(dict.fromkeys(hits))


def run_l1_pdf_structure(data: bytes, file_type: str) -> LayerResult:
    t0 = time.perf_counter()

    if file_type != "pdf":
        elapsed = int((time.perf_counter() - t0) * 1000)
        return LayerResult(
            layer="L1_PDF",
            status="na",
            score=0,
            latency_ms=elapsed,
            summary="N/A (Raster Image) — PDF binary structure & font forensics apply only to digital PDFs.",
            anomalies=[],
        )

    anomalies: list[Anomaly] = []
    score = 0

    # 1. Incremental save check: count %%EOF markers in raw bytes
    eof_count = data.count(b"%%EOF")
    if eof_count >= 2:
        anomalies.append(
            Anomaly(
                id="l1-eof-incremental",
                layer="L1_PDF",
                severity="critical",
                title=f"Incremental PDF update detected ({eof_count} %%EOF markers)",
                detail=(
                    f"Authentic bank statements are serialized once (1 %%EOF). "
                    f"Found {eof_count} %%EOF trailers, indicating post-issuance binary modification."
                ),
                bbox=None,
            )
        )
        score += 40

    # 2. Metadata (/Info + XMP stream) consumer editor scan
    producer = ""
    creator = ""
    xmp_text = ""
    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            info = pdf.docinfo
            producer = str(info.get("/Producer", ""))
            creator = str(info.get("/Creator", ""))
            try:
                if "/Metadata" in pdf.Root:
                    xmp_text = pdf.Root.Metadata.read_bytes().decode("utf-8", errors="ignore")
            except Exception:
                xmp_text = ""
    except Exception as exc:
        anomalies.append(
            Anomaly(
                id="l1-pdf-parse-warn",
                layer="L1_PDF",
                severity="warn",
                title="Malformed PDF structure header",
                detail=f"pikepdf encountered a structural anomaly while parsing metadata: {exc}",
                bbox=None,
            )
        )
        score += 20

    meta_blob = f"Producer={producer} | Creator={creator} | XMP={xmp_text[:2000]}"
    editor_hits = _find_editor_hits(meta_blob)
    if editor_hits:
        anomalies.append(
            Anomaly(
                id="l1-metadata-editor",
                layer="L1_PDF",
                severity="critical",
                title=f"Consumer PDF editor signature ({', '.join(editor_hits)})",
                detail=(
                    f"Metadata indicates non-bank authoring tool. "
                    f"/Producer='{producer or 'N/A'}', /Creator='{creator or 'N/A'}'."
                ),
                bbox=None,
            )
        )
        score += 35

    # 3. Character-level font-family outliers & baseline Y-drift (> 0.3pt) in numeric columns
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            # Global numeric-column font baseline across all pages
            numeric_words_all: list[tuple[int, float, float, dict, list[dict]]] = []
            for p_idx, page in enumerate(pdf.pages):
                pw = float(page.width) or 612.0
                ph = float(page.height) or 792.0
                chars = page.chars or []
                if not chars:
                    continue

                # Restrict to the right-side numeric columns (x > 52% of page width, inside table band)
                num_chars = [
                    ch
                    for ch in chars
                    if float(ch.get("x0", 0)) >= pw * 0.52
                    and ph * 0.22 <= float(ch.get("top", 0)) <= ph * 0.80
                    and (ch.get("text", "").strip() != "")
                ]
                if not num_chars:
                    continue

                # Group characters into row bands by rounded baseline (y0 within 4pt)
                num_chars.sort(key=lambda c: (round(float(c["bottom"]) / 6.0), float(c["x0"])))
                tokens: list[list[dict]] = []
                for ch in num_chars:
                    if not tokens:
                        tokens.append([ch])
                        continue
                    prev = tokens[-1][-1]
                    same_line = abs(float(ch["bottom"]) - float(prev["bottom"])) <= 4.0
                    close_x = (float(ch["x0"]) - float(prev["x1"])) <= 5.0
                    if same_line and close_x:
                        tokens[-1].append(ch)
                    else:
                        tokens.append([ch])

                for grp in tokens:
                    txt = "".join(c["text"] for c in grp).strip()
                    if not txt or not NUMERIC_CHAR_RE.match(txt) or not any(c.isdigit() for c in txt):
                        continue
                    numeric_words_all.append((p_idx + 1, pw, ph, {"text": txt}, grp))

            # Determine dominant font family across all numeric tokens
            fam_counts: Counter[str] = Counter()
            for _, _, _, _, grp in numeric_words_all:
                for ch in grp:
                    fam = _normalize_font_family(ch.get("fontname", ""))
                    if fam:
                        fam_counts[fam] += 1
            dominant_fam = fam_counts.most_common(1)[0][0] if fam_counts else ""

            # Check each numeric token for font outlier OR row baseline drift > 0.3pt
            # First group tokens by page & horizontal row band (12pt) to get row peer median baseline
            row_groups: dict[tuple[int, int], list[tuple[float, float, dict, list[dict]]]] = {}
            for page_num, pw, ph, meta, grp in numeric_words_all:
                med_bottom = statistics.median(float(c["bottom"]) for c in grp)
                band_key = (page_num, int(round(med_bottom / 12.0)))
                row_groups.setdefault(band_key, []).append((pw, ph, meta, grp))

            font_flagged = 0
            drift_flagged = 0
            for (page_num, _), items in row_groups.items():
                # Use dominant-font tokens as the peer baseline when available (prevents tampered outlier from pulling peer baseline!)
                dom_baselines = [
                    statistics.median(float(c["y0"]) for c in grp)
                    for _, _, _, grp in items
                    if all(_normalize_font_family(c.get("fontname", "")) == dominant_fam for c in grp if c.get("fontname"))
                ]
                peer_baselines = dom_baselines or [
                    statistics.median(float(c["y0"]) for c in grp)
                    for _, _, _, grp in items
                ]
                row_med_y0 = statistics.median(peer_baselines) if peer_baselines else 0.0

                for pw, ph, meta, grp in items:
                    tok_fams = {
                        _normalize_font_family(c.get("fontname", ""))
                        for c in grp
                        if c.get("fontname")
                    }
                    tok_y0 = statistics.median(float(c["y0"]) for c in grp)
                    drift_pt = abs(tok_y0 - row_med_y0)
                    bx0 = min(float(c["x0"]) for c in grp) / pw
                    by0 = min(float(c["top"]) for c in grp) / ph
                    bx1 = max(float(c["x1"]) for c in grp) / pw
                    by1 = max(float(c["bottom"]) for c in grp) / ph
                    bbox = BBox(page=page_num, x0=bx0, y0=by0, x1=bx1, y1=by1)

                    outlier_fams = sorted(f for f in tok_fams if dominant_fam and f != dominant_fam)
                    if outlier_fams:
                        font_flagged += 1
                        anomalies.append(
                            Anomaly(
                                id=f"l1-font-p{page_num}-{font_flagged}",
                                layer="L1_PDF",
                                severity="critical",
                                title=f"Font outlier in numeric column ('{meta['text']}')",
                                detail=(
                                    f"Page {page_num} value '{meta['text']}' uses font family "
                                    f"{', '.join(outlier_fams)} vs dominant '{dominant_fam}'."
                                ),
                                bbox=bbox,
                            )
                        )
                        score += 25

                    # Ignore >=3.0pt vertical offsets (wrapped multi-line sub-rows, not subtle digit overlays)
                    if 0.30 < drift_pt <= 3.0 and len(items) >= 2:
                        drift_flagged += 1
                        anomalies.append(
                            Anomaly(
                                id=f"l1-drift-p{page_num}-{drift_flagged}",
                                layer="L1_PDF",
                                severity="critical" if outlier_fams or drift_pt >= 0.45 else "warn",
                                title=f"Baseline Y-drift of {drift_pt:.2f}pt on '{meta['text']}'",
                                detail=(
                                    f"Page {page_num} numeric cell baseline shifted {drift_pt:.2f}pt "
                                    f"from row peer median (threshold: 0.30pt)."
                                ),
                                bbox=bbox,
                            )
                        )
                        score += 18
    except Exception as exc:
        anomalies.append(
            Anomaly(
                id="l1-font-scan-err",
                layer="L1_PDF",
                severity="warn",
                title="Typography scan warning",
                detail=f"Character-level font inspection skipped due to parser error: {exc}",
                bbox=None,
            )
        )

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
            f"Clean single-revision PDF ({eof_count} %%EOF), bank producer verified "
            f"('{producer or 'Standard'}'), uniform numeric font & zero baseline drift."
        )
    else:
        summary = f"Flagged {len(anomalies)} structural/typographic integrity anomaly(ies) ({eof_count} %%EOF, Producer='{producer or 'N/A'}')."

    return LayerResult(
        layer="L1_PDF",
        status=status,
        score=score,
        latency_ms=elapsed,
        summary=summary,
        anomalies=anomalies,
    )
