"""Evaluate MIT-licensed ``Jason37437/SEED`` (DINOv3 ViT-L/16 + LoRA + EoMT) across 4 benchmarks.

Strictly separates **ZERO-SHOT unseen tests** from **in-domain reference ceiling**:
  1. **Zero-Shot Synthetic Bank Statements** (Presets A, B, C, D, L4, Copy-Move Clone)
     — checks detection AND zero false positives on clean bank statements!
  2. **Zero-Shot Clean Real Bank Statements (FPR Audit)** — rendered Page 1 of
     ``Bankstatemently`` (5 PDFs) + ``AgamiAI`` (5 PDFs).
  3. **Zero-Shot Cross-Domain Forgery Eval** — ``practice/`` (50 labeled receipts & forms
     with pixel masks from the CIT PS13 / Find-It-Again mirror, unseen by StatementGuard).
  4. **Reference Ceiling on ``RealText-V2`` 46-doc split** — transparently marked
     ``in_domain_external_sota`` because SEED's README states it was trained on RealText-V2!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from app.pipeline.seed_adapter import SEEDAdapter

BACKEND_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BACKEND_DIR / "samples"
BENCH_DIR = BACKEND_DIR / "benchmarks"
MODELS_DIR = BACKEND_DIR / "models"


def _render_pdf_p1(pdf_path: Path, dpi: int = 120) -> np.ndarray:
    doc = pdfium.PdfDocument(str(pdf_path))
    bm = doc[0].render(scale=dpi / 72.0)
    rgb = np.array(bm.to_pil().convert("RGB"))
    doc.close()
    return rgb


def _eval_binary(y_true: list[int], scores: list[float], mask_peaks: list[float] | None = None, thresh: float = 0.5) -> dict:
    yt = np.array(y_true, dtype=int)
    sc = np.array(scores, dtype=float)
    out = {
        "n": int(len(yt)),
        "pos": int(yt.sum()),
        "neg": int(len(yt) - yt.sum()),
        "roc_auc": round(float(roc_auc_score(yt, sc)), 4) if len(set(yt)) > 1 else None,
        "pr_auc": round(float(average_precision_score(yt, sc)), 4) if len(set(yt)) > 1 else None,
    }
    pred = (sc >= thresh).astype(int)
    fp = int(np.sum((pred == 1) & (yt == 0)))
    tn = int(np.sum((pred == 0) & (yt == 0)))
    out["at_0_50"] = {
        "f1": round(float(f1_score(yt, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(yt, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, pred, zero_division=0)), 4),
        "fpr": round(fp / max(fp + tn, 1), 4),
    }
    if len(set(yt)) > 1:
        bf1, bth, bp, br, bfpr = 0.0, 0.5, 0.0, 0.0, 0.0
        for t in np.linspace(0.05, 0.95, 91):
            pr = (sc >= t).astype(int)
            fv = float(f1_score(yt, pr, zero_division=0))
            if fv > bf1:
                bf1, bth = fv, float(t)
                bp = float(precision_score(yt, pr, zero_division=0))
                br = float(recall_score(yt, pr, zero_division=0))
                fp2 = int(np.sum((pr == 1) & (yt == 0)))
                tn2 = int(np.sum((pr == 0) & (yt == 0)))
                bfpr = fp2 / max(fp2 + tn2, 1)
        out["best_f1"] = {"threshold": round(bth, 3), "f1": round(bf1, 4), "precision": round(bp, 4), "recall": round(br, 4), "fpr": round(bfpr, 4)}
    if mask_peaks is not None and len(set(yt)) > 1:
        out["mask_peak_roc_auc"] = round(float(roc_auc_score(yt, np.array(mask_peaks))), 4)
    return out


def main() -> None:
    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Jason37437/SEED (MIT, DINOv3 ViT-L/16 + LoRA + EoMT) on {dev}...", flush=True)
    ok = SEEDAdapter.ensure_loaded(device=dev)
    assert ok, f"SEED load failed: {SEEDAdapter._load_error}"
    vram_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1) if dev == "cuda" else 0.0
    print(f"SEED ready ({SEEDAdapter._device_label}) | load_stats={SEEDAdapter._load_stats} | VRAM={vram_mb} MB", flush=True)

    # 1. Zero-Shot Synthetic Bank Statements
    preset_cases = [
        ("A_clean_p1", "preset_a_clean.pdf", "pdf", False),
        ("B_vector_edit_p2", "preset_b_vector_edit.pdf", "pdf_p2", True),
        ("C_photo_splice", "preset_c_photo_splice.jpg", "img", True),
        ("D_missing_p1", "preset_d_missing_page.pdf", "pdf", False),
        ("L4_domain_p1", "eval_l4_domain_risk.pdf", "pdf", False),
        ("CM_clone", "eval_copy_move_clone.jpg", "img", True),
    ]
    presets_out = []
    for label, fname, kind, expected in preset_cases:
        fp = SAMPLES_DIR / fname
        if kind == "img":
            rgb = np.array(Image.open(fp).convert("RGB"))
        elif kind == "pdf_p2":
            d = pdfium.PdfDocument(str(fp))
            rgb = np.array(d[1].render(scale=120 / 72.0).to_pil().convert("RGB"))
            d.close()
        else:
            rgb = _render_pdf_p1(fp, dpi=120)
        ti = time.perf_counter()
        prob, mask = SEEDAdapter.infer_rgb(rgb)
        ms = int((time.perf_counter() - ti) * 1000)
        presets_out.append({
            "case": label,
            "expected_forged": expected,
            "seed_image_prob": round(prob, 4),
            "mask_max": round(float(np.max(mask)), 4),
            "mask_area_gt50": round(float(np.mean(mask >= 0.5)), 5),
            "latency_ms": ms,
        })
        print(f"  [Preset {label}] expected={expected} prob={prob:.4f} mask_max={np.max(mask):.4f} ({ms} ms)", flush=True)

    # 2. Zero-Shot Clean External Bank Statements (FPR Audit)
    clean_ext = []
    ext_pdfs = sorted((BENCH_DIR / "bankstatemently").rglob("*.pdf")) + sorted((BENCH_DIR / "agami_indian").rglob("*.pdf"))[:5]
    for p in ext_pdfs:
        rgb = _render_pdf_p1(p, dpi=120)
        prob, mask = SEEDAdapter.infer_rgb(rgb)
        clean_ext.append({"file": p.name, "seed_prob": round(prob, 4), "mask_max": round(float(np.max(mask)), 4), "fp_at_0_50": prob >= 0.5})
    ext_fpr = sum(1 for x in clean_ext if x["fp_at_0_50"]) / max(len(clean_ext), 1)
    print(f"  [Clean Bank FPR @ 0.50]: {ext_fpr*100:.1f}% ({sum(x['fp_at_0_50'] for x in clean_ext)}/{len(clean_ext)})", flush=True)

    # 3. Zero-Shot Cross-Domain: CIT PS13 / practice/ (50 receipts & forms with pixel masks + harmless ops!)
    prac_out = {}
    prac_lbl = BENCH_DIR / "find_it_again" / "practice" / "labels.jsonl"
    if prac_lbl.is_file():
        yt, sc, mp, ious = [], [], [], []
        harmless_fps = harmless_tot = 0
        for line in prac_lbl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            stem = Path(r["doc"]).stem
            ip = None
            for ext in (".jpg", ".png", ".jpeg"):
                cand = BENCH_DIR / "find_it_again" / "practice" / "images" / f"{stem}{ext}"
                if cand.is_file():
                    ip = cand
                    break
            if ip is None:
                continue
            rgb = np.array(Image.open(ip).convert("RGB"))
            prob, mask = SEEDAdapter.infer_rgb(rgb)
            is_alt = int(bool(r.get("altered", False)))
            yt.append(is_alt)
            sc.append(prob)
            mp.append(float(np.max(mask)))
            if (not is_alt) and r.get("harmless_ops"):
                harmless_tot += 1
                if prob >= 0.5:
                    harmless_fps += 1
            if is_alt:
                mp_file = BENCH_DIR / "find_it_again" / "practice" / "masks" / f"{stem}.png"
                if mp_file.is_file():
                    gt_m = cv2.resize(np.array(Image.open(mp_file).convert("L")), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
                    pr_m = mask >= 0.5
                    inter = float(np.sum(gt_m & pr_m))
                    union = float(np.sum(gt_m | pr_m))
                    ious.append(inter / max(union, 1.0))
        prac_out = _eval_binary(yt, sc, mp)
        if harmless_tot:
            prac_out["harmless_scan_fpr_at_0_50"] = round(harmless_fps / harmless_tot, 4)
        if ious:
            prac_out["mean_pixel_iou_on_forged"] = round(float(np.mean(ious)), 4)
        print(f"  [Practice 50 docs zero-shot]: {json.dumps(prac_out)}", flush=True)

    # 4. Find-It-Again! Official ICDAR 2023 test split (CSV w/ forged 0/1)
    fia_out = {}
    fia_txt = BENCH_DIR / "find_it_again" / "train_findit" / "findit2" / "test.txt"
    if fia_txt.is_file():
        import csv

        yt, sc, mp = [], [], []
        with fia_txt.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                fname = (row.get("image") or "").strip()
                ip = BENCH_DIR / "find_it_again" / "train_findit" / "findit2" / "test" / fname
                if not ip.is_file():
                    continue
                is_alt = int((row.get("forged") or "0").strip())
                rgb = np.array(Image.open(ip).convert("RGB"))
                prob, mask = SEEDAdapter.infer_rgb(rgb)
                yt.append(is_alt)
                sc.append(prob)
                mp.append(float(np.max(mask)))
        if len(yt) >= 10:
            fia_out = _eval_binary(yt, sc, mp)
            print(f"  [Find-It-Again test ({len(yt)} docs)]: {json.dumps(fia_out)}", flush=True)

    # 5. RealText-V2 46-doc split (labeled IN-DOMAIN external SOTA reference ceiling!)
    rt_dir = BENCH_DIR / "realtext_v2_balanced"
    rt_docs = json.loads((rt_dir / "heldout_test_split.json").read_text(encoding="utf-8"))
    rt_yt, rt_sc, rt_mp, rt_ious = [], [], [], []
    for r in rt_docs:
        rgb = np.array(Image.open(rt_dir / r["image"]).convert("RGB"))
        prob, mask = SEEDAdapter.infer_rgb(rgb)
        rt_yt.append(1 if r["is_forged"] else 0)
        rt_sc.append(prob)
        rt_mp.append(float(np.max(mask)))
        if r["is_forged"] and r.get("mask"):
            gt_m = cv2.resize(np.array(Image.open(rt_dir / r["mask"]).convert("L")), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 100
            pr_m = mask >= 0.5
            rt_ious.append(float(np.sum(gt_m & pr_m)) / max(float(np.sum(gt_m | pr_m)), 1.0))
    rt_out = _eval_binary(rt_yt, rt_sc, rt_mp)
    rt_out["mean_pixel_iou_on_forged"] = round(float(np.mean(rt_ious)), 4) if rt_ious else None
    rt_out["leakage_disclosure"] = "SEED README states training included vankey/RealText-V2; treat as SOTA reference ceiling, NOT zero-shot."
    print(f"  [RealText-V2 46 docs (SEED ref ceiling)]: {json.dumps(rt_out)}", flush=True)

    out = {
        "model": "Jason37437/SEED (MIT, DINOv3 ViT-L/16 + LoRA + EoMT)",
        "device": SEEDAdapter._device_label,
        "peak_vram_mb": vram_mb,
        "load_stats": SEEDAdapter._load_stats,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "zero_shot_presets": presets_out,
        "zero_shot_clean_external_bank_fpr": round(ext_fpr, 4),
        "zero_shot_clean_external_bank": clean_ext,
        "zero_shot_practice_50": prac_out,
        "zero_shot_find_it_again_test": fia_out,
        "realtext_v2_ref_ceiling": rt_out,
    }
    (MODELS_DIR / "seed_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {MODELS_DIR / 'seed_benchmark.json'}!", flush=True)


if __name__ == "__main__":
    main()
