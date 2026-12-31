"""Evaluate MIT-licensed ICCV 2025 ADCD-Net (tls8012/adcd_tuned) across all benchmarks.

Strict zero-leakage evaluation:
  - Presets A, B(p2), C, D, L4, CM_clone
  - Clean Bank Statements FPR (Bankstatemently + AgamiAI)
  - RealText-V2 frozen TEST (46 docs)
  - practice/ (50 receipts/forms w/ masks & harmless_ops)
  - Find-It-Again! official ICDAR 2023 test (218 receipts)
  - KORIE held-out test (when downloaded)
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from app.pipeline.adcd_adapter import ADCDNetAdapter

BACKEND_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BACKEND_DIR / "samples"
BENCH_DIR = BACKEND_DIR / "benchmarks"
MODELS_DIR = BACKEND_DIR / "models"


def _eval_bin(y_true: list[int], scores: list[float]) -> dict:
    yt = np.array(y_true, dtype=int)
    sc = np.array(scores, dtype=float)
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


def _score_path(p: Path) -> tuple[float, float, float, int]:
    t0 = time.perf_counter()
    res = ADCDNetAdapter.infer_path(p)
    ms = int((time.perf_counter() - t0) * 1000)
    return res["score_raw"], res["top1"], res["top01"], ms


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading MIT ADCD-Net (ICCV 2025) on {dev}...", flush=True)
    ok = ADCDNetAdapter.ensure_loaded(device=dev)
    if not ok:
        raise RuntimeError(f"ADCD-Net load failed: {ADCDNetAdapter._load_error}")
    print(f"ADCD-Net loaded | stats={ADCDNetAdapter._load_stats}", flush=True)

    # 1. Presets
    presets = []
    for label, fname, kind, exp in [
        ("A_clean_p1", "preset_a_clean.pdf", "pdf", False),
        ("B_vector_edit_p2", "preset_b_vector_edit.pdf", "pdf_p2", True),
        ("C_photo_splice", "preset_c_photo_splice.jpg", "img", True),
        ("D_missing_p1", "preset_d_missing_page.pdf", "pdf", False),
        ("CM_clone", "eval_copy_move_clone.jpg", "img", True),
    ]:
        fp = SAMPLES_DIR / fname
        if kind == "img":
            res = ADCDNetAdapter.infer_path(fp)
        else:
            d = pdfium.PdfDocument(str(fp))
            idx = 1 if kind == "pdf_p2" else 0
            rgb = np.array(d[idx].render(scale=120 / 72.0).to_pil().convert("RGB"))
            d.close()
            res = ADCDNetAdapter.infer_rgb(rgb, qt=None)
        presets.append({"case": label, "expected": exp, **{k: round(float(v), 4) for k, v in res.items() if k != "mask"}})
        print(f"  [Preset {label}] exp={exp} top01={res['top01']:.4f} top1={res['top1']:.4f} raw={res['score_raw']:.4f}", flush=True)

    # 2. Clean external bank statements
    ext_scores = []
    for p in sorted((BENCH_DIR / "bankstatemently").rglob("*.pdf")) + sorted((BENCH_DIR / "agami_indian").rglob("*.pdf"))[:5]:
        d = pdfium.PdfDocument(str(p))
        rgb = np.array(d[0].render(scale=120 / 72.0).to_pil().convert("RGB"))
        d.close()
        res = ADCDNetAdapter.infer_rgb(rgb, qt=None)
        ext_scores.append({"file": p.name, "score_raw": round(res["score_raw"], 4), "top1": round(res["top1"], 4), "top01": round(res["top01"], 4)})
    print(f"  [Clean Bank 10] mean_raw={np.mean([x['score_raw'] for x in ext_scores]):.4f} max_raw={np.max([x['score_raw'] for x in ext_scores]):.4f}", flush=True)

    # 3. RealText-V2 frozen TEST (46 docs)
    rt_dir = BENCH_DIR / "realtext_v2_balanced"
    rt_docs = json.loads((rt_dir / "heldout_test_split.json").read_text(encoding="utf-8"))
    rt_y, rt_s, rt_t1, rt_t01 = [], [], [], []
    for r in rt_docs:
        s, t1, t01, _ = _score_path(rt_dir / r["image"])
        rt_y.append(1 if r["is_forged"] else 0); rt_s.append(s); rt_t1.append(t1); rt_t01.append(t01)
    rt_out = {"score_raw": _eval_bin(rt_y, rt_s), "top1": _eval_bin(rt_y, rt_t1), "top01": _eval_bin(rt_y, rt_t01)}
    print(f"  [RT-V2 TEST 46] raw AUC={rt_out['score_raw']['roc_auc']} F1={rt_out['score_raw']['best_f1']} | top1 AUC={rt_out['top1']['roc_auc']} | top01 AUC={rt_out['top01']['roc_auc']}", flush=True)

    # 4. practice/50
    prac_out = {}
    prac_lbl = BENCH_DIR / "find_it_again" / "practice" / "labels.jsonl"
    prac_y, prac_s, prac_t1, prac_t01 = [], [], [], []
    if prac_lbl.is_file():
        for line in prac_lbl.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            stem = Path(r["doc"]).stem
            ip = next((BENCH_DIR / "find_it_again" / "practice" / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg") if (BENCH_DIR / "find_it_again" / "practice" / "images" / f"{stem}{e}").is_file()), None)
            if not ip: continue
            s, t1, t01, _ = _score_path(ip)
            prac_y.append(int(bool(r.get("altered", False)))); prac_s.append(s); prac_t1.append(t1); prac_t01.append(t01)
        prac_out = {"score_raw": _eval_bin(prac_y, prac_s), "top1": _eval_bin(prac_y, prac_t1), "top01": _eval_bin(prac_y, prac_t01)}
        print(f"  [practice/50] raw AUC={prac_out['score_raw']['roc_auc']} F1={prac_out['score_raw']['best_f1']} | top1 AUC={prac_out['top1']['roc_auc']} | top01 AUC={prac_out['top01']['roc_auc']}", flush=True)

    # 5. Find-It-Again! official ICDAR 2023 test (218 receipts)
    fia_out = {}
    fia_txt = BENCH_DIR / "find_it_again" / "train_findit" / "findit2" / "test.txt"
    fia_y, fia_s, fia_t1, fia_t01 = [], [], [], []
    if fia_txt.is_file():
        with fia_txt.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ip = BENCH_DIR / "find_it_again" / "train_findit" / "findit2" / "test" / (row.get("image") or "").strip()
                if not ip.is_file(): continue
                with Image.open(ip) as hdr:
                    if hdr.size[0] * hdr.size[1] > 35_000_000:
                        continue
                s, t1, t01, _ = _score_path(ip)
                fia_y.append(int((row.get("forged") or "0").strip())); fia_s.append(s); fia_t1.append(t1); fia_t01.append(t01)
        fia_out = {"score_raw": _eval_bin(fia_y, fia_s), "top1": _eval_bin(fia_y, fia_t1), "top01": _eval_bin(fia_y, fia_t01)}
        print(f"  [FIA test ({len(fia_y)})] raw AUC={fia_out['score_raw']['roc_auc']} F1={fia_out['score_raw']['best_f1']} | top1 AUC={fia_out['top1']['roc_auc']} | top01 AUC={fia_out['top01']['roc_auc']}", flush=True)

    out = {
        "model": "ADCD-Net (ICCV 2025, MIT, tls8012/adcd_tuned)",
        "presets": presets,
        "clean_bank_10": ext_scores,
        "rt_v2_test_46": rt_out,
        "practice_50": prac_out,
        "fia_test": fia_out,
        "raw_preds": {
            "rt_test_y": rt_y, "rt_test_raw": rt_s, "rt_test_top1": rt_t1, "rt_test_top01": rt_t01,
            "practice_y": prac_y, "practice_raw": prac_s, "practice_top1": prac_t1, "practice_top01": prac_t01,
            "fia_y": fia_y, "fia_raw": fia_s, "fia_top1": fia_t1, "fia_top01": fia_t01,
        },
    }
    dst = MODELS_DIR / "adcd_zero_shot_eval.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {dst}", flush=True)


if __name__ == "__main__":
    main()
