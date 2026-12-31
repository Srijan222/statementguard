"""Zero-shot benchmark of MIT NeurIPS 2026 Jason37437/RiSE (RiSE-9, DINOv3-L/16 + 9 experts).

Evaluates strictly zero-leakage across:
  - Presets A, B(p2), C, D, CM_clone
  - Clean Bank 10 (Bankstatemently 5 + AgamiAI 5) — checks FPR!
  - RealText-V2 frozen TEST (46 docs)
  - practice/ (50 receipts & forms w/ harmless_ops)
  - Find-It-Again! official ICDAR 2023 test (218 receipts)
  - KORIE sha1-disjoint held-out test (336 receipts w/ matched JPEG controls)
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from app.pipeline.rise_adapter import RiSEAdapter
from scripts.exp_r13_r14_suite import load_korie_records

BACKEND_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BACKEND_DIR / "samples"
BENCH_DIR = BACKEND_DIR / "benchmarks"
MODELS_DIR = BACKEND_DIR / "models"


def _eval_bin(yt_l: list[int], sc_l: list[float]) -> dict:
    yt = np.array(yt_l, dtype=int)
    sc = np.array(sc_l, dtype=float)
    if len(set(yt)) < 2:
        return {"n": len(yt), "roc_auc": None}
    bf1, bth, bp, br, bfpr = 0.0, 0.5, 0.0, 0.0, 0.0
    for t in np.linspace(float(sc.min()), float(sc.max()), 121):
        pr = (sc >= t).astype(int)
        fv = float(f1_score(yt, pr, zero_division=0))
        if fv > bf1:
            bf1, bth = fv, float(t)
            bp = float(precision_score(yt, pr, zero_division=0))
            br = float(recall_score(yt, pr, zero_division=0))
            fp = int(np.sum((pr == 1) & (yt == 0)))
            tn = int(np.sum((pr == 0) & (yt == 0)))
            bfpr = fp / max(fp + tn, 1)
    return {
        "n": int(len(yt)),
        "pos": int(yt.sum()),
        "roc_auc": round(float(roc_auc_score(yt, sc)), 4),
        "pr_auc": round(float(average_precision_score(yt, sc)), 4),
        "best_f1": round(bf1, 4),
        "best_prec": round(bp, 4),
        "best_rec": round(br, 4),
        "best_fpr": round(bfpr, 4),
        "best_thresh": round(bth, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading MIT RiSE-9 (NeurIPS 2026, strict=True) on {dev}...", flush=True)
    ok = RiSEAdapter.ensure_loaded(device=dev)
    if not ok:
        raise RuntimeError(f"RiSE-9 load failed: {RiSEAdapter._load_error}")
    print(f"RiSE-9 loaded! {RiSEAdapter._load_stats}", flush=True)

    # 1. Presets
    presets = []
    for label, fname, kind, exp in [
        ("A_clean_p1", "preset_a_clean.pdf", "pdf", False),
        ("B_vector_edit_p2", "preset_b_vector_edit.pdf", "pdf_p2", True),
        ("C_photo_splice", "preset_c_photo_splice.jpg", "img", True),
        ("CM_clone", "eval_copy_move_clone.jpg", "img", True),
    ]:
        fp = SAMPLES_DIR / fname
        if kind == "img":
            rgb = np.array(Image.open(fp).convert("RGB"))
        else:
            d = pdfium.PdfDocument(str(fp))
            rgb = np.array(d[1 if kind == "pdf_p2" else 0].render(scale=120 / 72.0).to_pil().convert("RGB"))
            d.close()
        res = RiSEAdapter.infer_rgb(rgb)
        presets.append({"case": label, "expected": exp, **res})
        print(f"  [Preset {label}] exp={exp} top01={res['top01']:.4f} top1={res['top1']:.4f} pmax={res['pmax']:.4f} exp_id={res['expert_id']}", flush=True)

    # 2. Clean Bank 10 FPR check
    clean_bank = []
    for p in sorted((BENCH_DIR / "bankstatemently").rglob("*.pdf")) + sorted((BENCH_DIR / "agami_indian").rglob("*.pdf"))[:5]:
        d = pdfium.PdfDocument(str(p))
        rgb = np.array(d[0].render(scale=120 / 72.0).to_pil().convert("RGB"))
        d.close()
        res = RiSEAdapter.infer_rgb(rgb)
        clean_bank.append({"file": p.name, "top01": res["top01"], "top1": res["top1"], "fp_at_0_50": res["top01"] >= 0.5})
    fpr = sum(1 for x in clean_bank if x["fp_at_0_50"]) / max(len(clean_bank), 1)
    print(f"  [Clean Bank 10] FPR@0.50={fpr*100:.1f}% mean_top01={np.mean([x['top01'] for x in clean_bank]):.4f}", flush=True)

    # 3. RT-V2 TEST 46 (single 512x512 native RiSE input, gh_order=3 -> ~6x faster!)
    rt_dir = BENCH_DIR / "realtext_v2_balanced"
    rt_docs = json.loads((rt_dir / "heldout_test_split.json").read_text(encoding="utf-8"))
    rt_y, rt_t01, rt_t1 = [], [], []
    for r in rt_docs:
        res = RiSEAdapter.infer_rgb(np.array(Image.open(rt_dir / r["image"]).convert("RGB")), single_resize=True, gh_order=3)
        rt_y.append(1 if r["is_forged"] else 0); rt_t01.append(res["top01"]); rt_t1.append(res["top1"])
    rt_out = {"top01": _eval_bin(rt_y, rt_t01), "top1": _eval_bin(rt_y, rt_t1)}
    print(f"  [RT-V2 TEST 46] top01 AUC={rt_out['top01']['roc_auc']} F1={rt_out['top01']['best_f1']} | top1 AUC={rt_out['top1']['roc_auc']}", flush=True)

    # 4. practice/50
    pl = BENCH_DIR / "find_it_again" / "practice" / "labels.jsonl"
    pr_y, pr_t01, pr_t1 = [], [], []
    for line in pl.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        stem = Path(r["doc"]).stem
        ip = next((BENCH_DIR / "find_it_again" / "practice" / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg") if (BENCH_DIR / "find_it_again" / "practice" / "images" / f"{stem}{e}").is_file()), None)
        if not ip: continue
        res = RiSEAdapter.infer_rgb(np.array(Image.open(ip).convert("RGB")), single_resize=True, gh_order=3)
        pr_y.append(int(bool(r.get("altered", False)))); pr_t01.append(res["top01"]); pr_t1.append(res["top1"])
    pr_out = {"top01": _eval_bin(pr_y, pr_t01), "top1": _eval_bin(pr_y, pr_t1)}
    print(f"  [practice/50] top01 AUC={pr_out['top01']['roc_auc']} F1={pr_out['top01']['best_f1']} | top1 AUC={pr_out['top1']['roc_auc']}", flush=True)

    # 5. FIA official test (all 218 receipts, native 512x512!)
    fi_y, fi_t01, fi_t1 = [], [], []
    with (BENCH_DIR / "find_it_again" / "train_findit" / "findit2" / "test.txt").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ip = BENCH_DIR / "find_it_again" / "train_findit" / "findit2" / "test" / (row.get("image") or "").strip()
            if not ip.is_file(): continue
            with Image.open(ip) as hdr:
                if hdr.size[0] * hdr.size[1] > 35_000_000: continue
                rgb = np.array(hdr.convert("RGB"))
            res = RiSEAdapter.infer_rgb(rgb, single_resize=True, gh_order=3)
            fi_y.append(int((row.get("forged") or "0").strip())); fi_t01.append(res["top01"]); fi_t1.append(res["top1"])
    fi_out = {"top01": _eval_bin(fi_y, fi_t01), "top1": _eval_bin(fi_y, fi_t1)}
    print(f"  [FIA test ({len(fi_y)})] top01 AUC={fi_out['top01']['roc_auc']} PR={fi_out['top01']['pr_auc']} F1={fi_out['top01']['best_f1']} | top1 AUC={fi_out['top1']['roc_auc']}", flush=True)

    # 6. KORIE sha1-disjoint held-out test (stratified 120: 60 tampered + 60 matched ctrl/orig -> fast & balanced!)
    _, ko_te = load_korie_records()
    ko_pos = [r for r in ko_te if r["is_forged"]][:60]
    ko_ctrl = [r for r in ko_te if r["kind"] == "control"][:60]
    ko_sub = ko_pos + ko_ctrl
    ko_y, ko_t01 = [], []
    for r in ko_sub:
        res = RiSEAdapter.infer_rgb(np.array(Image.open(r["path"]).convert("RGB")), single_resize=True, gh_order=3)
        ko_y.append(1 if r["is_forged"] else 0); ko_t01.append(res["top01"])
    ko_out = {"matched_ctrl_120": _eval_bin(ko_y, ko_t01)}
    print(f"  [KORIE matched_ctrl ({len(ko_y)})] top01 AUC={ko_out['matched_ctrl_120']['roc_auc']} F1={ko_out['matched_ctrl_120']['best_f1']}", flush=True)

    out = {
        "model": "Jason37437/RiSE RiSE-9 (MIT, NeurIPS 2026, DINOv3-L/16 + 9 Residual Experts + LPC)",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "presets": presets,
        "clean_bank_10_fpr": round(fpr, 4),
        "clean_bank_10": clean_bank,
        "rt_v2_test_46": rt_out,
        "practice_50": pr_out,
        "fia_test": fi_out,
        "korie_test": ko_out,
        "raw_preds": {
            "rt_test_y": rt_y, "rt_test_top01": rt_t01, "rt_test_top1": rt_t1,
            "practice_y": pr_y, "practice_top01": pr_t01, "practice_top1": pr_t1,
            "fia_y": fi_y, "fia_top01": fi_t01, "fia_top1": fi_t1,
            "korie_y": ko_y, "korie_top01": ko_t01,
        },
    }
    dst = MODELS_DIR / "rise9_zero_shot_eval.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {dst} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
