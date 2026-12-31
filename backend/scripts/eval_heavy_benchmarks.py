"""Benchmark ALL StatementGuard L2 models on the two newly downloaded heavy corpora:

1. **``vankey/RealText-V1`` Balanced 400** (200 forged ``black`` / 200 authentic ``white``,
   Chinese text-centric documents, 0 ID overlap vs ``RT-V2 VAL 87`` / ``TEST 46``)
   -> Document-level ``ROC-AUC``, ``PR-AUC``, ``best F1``.
2. **``MohamedDhouib1/TDoc-2.8M`` (MIT, CVPR Findings 2026) — 100 full-res scanned corporate docs**
   (mean tampered area = 0.07%, ultra-subtle single-word/number surgical edits!)
   -> Pixel-level localization ``ROC-AUC``, ``IoU``, ``Mean Pixel Peak Ratio`` (forged / background).

Supports ``--models r3,adcd,r15,rise9,r14b`` (runs one model at a time on GPU cleanly).
Saves incremental results to ``backend/models/heavy_benchmarks_eval.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from app.pipeline.adcd_adapter import ADCDNetAdapter
from app.pipeline.rise_adapter import RiSEAdapter
from scripts.exp_finetune_r9_r13 import _score_doc, create_r3_arch
from scripts.exp_r13_r14_suite import ForensicUNetR34, infer_unet_page

BACKEND_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = BACKEND_DIR / "benchmarks"
MODELS_DIR = BACKEND_DIR / "models"
OUT_JSON = MODELS_DIR / "heavy_benchmarks_eval.json"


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
    }


def _load_rtv1_balanced(n_each: int = 120) -> list[dict]:
    """Deterministic balanced RealText-V1 split (200 max authentic -> up to 200 each)."""
    df = pd.read_parquet(BENCH_DIR / "realtext_v1" / "metadata.parquet")
    tr = df[df["split"] == "train"].copy()
    bl = tr[tr["type"] == "black"].sample(n=min(n_each, 800), random_state=2026)
    wh = tr[tr["type"] == "white"].sample(n=min(n_each, 200), random_state=2026)
    sub = pd.concat([bl, wh], axis=0).reset_index(drop=True)
    out = []
    for _, r in sub.iterrows():
        ip = BENCH_DIR / "realtext_v1" / str(r["image_file"])
        if ip.is_file():
            out.append({"path": ip, "is_forged": r["type"] == "black"})
    return out


def _load_tdoc_pos(n: int = 60) -> list[tuple[Path, Path]]:
    idir = BENCH_DIR / "tdoc_sample" / "extracted" / "images"
    mdir = BENCH_DIR / "tdoc_sample" / "extracted" / "masks"
    pairs = []
    for ip in sorted(idir.glob("*.png")):
        mp = mdir / ip.name
        if not mp.is_file():
            continue
        m = np.array(Image.open(mp).convert("L"))
        if int((m > 127).sum()) >= 50:  # ensure real edited pixels exist
            pairs.append((ip, mp))
        if len(pairs) >= n:
            break
    return pairs


def _tdoc_metrics(mask_fn, pairs: list[tuple[Path, Path]]) -> dict:
    """Pixel-level localization metrics on ultra-subtle 0.07%-area TDoc-2.8M edits."""
    pix_aucs, contrast_ratios, hit_top1pct = [], [], []
    for ip, mp in pairs:
        rgb = np.array(Image.open(ip).convert("RGB"))
        pmap = mask_fn(ip, rgb)  # [H, W] float32 [0..1]
        gt = (cv2.resize(np.array(Image.open(mp).convert("L")), (pmap.shape[1], pmap.shape[0]), interpolation=cv2.INTER_NEAREST) > 127)
        if gt.sum() < 5 or gt.sum() == gt.size:
            continue
        # Subsample cleanly for fast exact pixel AUC
        pf, gf = pmap.reshape(-1), gt.reshape(-1).astype(np.uint8)
        pos_mean = float(pf[gf == 1].mean())
        neg_mean = float(pf[gf == 0].mean())
        contrast_ratios.append(pos_mean / max(neg_mean, 1e-4))
        thr99 = float(np.percentile(pf, 99.0))
        hit_top1pct.append(1.0 if float(pf[gf == 1].max()) >= thr99 else 0.0)
        if len(pf) > 60000:
            rng = np.random.default_rng(42)
            pos_idx = np.where(gf == 1)[0]
            neg_idx = rng.choice(np.where(gf == 0)[0], size=min(30000, int((gf == 0).sum())), replace=False)
            idx = np.concatenate([pos_idx, neg_idx])
            pix_aucs.append(float(roc_auc_score(gf[idx], pf[idx])))
        else:
            pix_aucs.append(float(roc_auc_score(gf, pf)))
    return {
        "n_docs": len(pix_aucs),
        "mean_pixel_roc_auc": round(float(np.mean(pix_aucs)), 4) if pix_aucs else None,
        "median_pixel_roc_auc": round(float(np.median(pix_aucs)), 4) if pix_aucs else None,
        "top1pct_localization_hit_rate": round(float(np.mean(hit_top1pct)), 4) if hit_top1pct else None,
        "mean_forged_over_bg_ratio": round(float(np.mean(contrast_ratios)), 3) if contrast_ratios else None,
    }


def _save_res(key: str, data: dict) -> None:
    cur = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.is_file() else {}
    cur[key] = data
    OUT_JSON.write_text(json.dumps(cur, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="r3,adcd,r15,r14b,rise9")
    ap.add_argument("--rtv1-each", type=int, default=120)
    ap.add_argument("--tdoc-n", type=int, default=60)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rtv1 = _load_rtv1_balanced(args.rtv1_each)
    tdoc = _load_tdoc_pos(args.tdoc_n)
    print(f"Loaded RT-V1 balanced={len(rtv1)} | TDoc-2.8M pixel-mask pairs={len(tdoc)} | dev={dev}", flush=True)

    for name in [x.strip() for x in args.models.split(",") if x.strip()]:
        t0 = time.perf_counter()
        print(f"\n=== Benchmarking {name} ===", flush=True)
        entry: dict = {}

        if name == "r3":
            m = create_r3_arch(pretrained=False).to(dev)
            m.load_state_dict(torch.load(MODELS_DIR / "round3_model.pt", map_location=dev))
            m.eval()
            yt, sc = [], []
            for r in rtv1:
                rgb = np.array(Image.open(r["path"]).convert("RGB"))
                sc.append(_score_doc(m, rgb, dev, stride=56, tta=True)["lse_logit"])
                yt.append(int(r["is_forged"]))
            entry["rt_v1"] = _eval_bin(yt, sc)
            del m

        elif name in ("adcd", "r15"):
            # Reset singleton cleanly so ZS vs R15-FT never cross-contaminate!
            ADCDNetAdapter._model = None
            ADCDNetAdapter._load_error = None
            assert ADCDNetAdapter.ensure_loaded(device=dev, use_r15_ft=(name == "r15")), ADCDNetAdapter._load_error
            yt, sc = [], []
            for r in rtv1:
                res = ADCDNetAdapter.infer_path(r["path"])
                sc.append(res["top01"]); yt.append(int(r["is_forged"]))
            entry["rt_v1"] = _eval_bin(yt, sc)
            entry["tdoc_2_8m_pixel"] = _tdoc_metrics(lambda ip, rgb: ADCDNetAdapter.infer_path(ip)["mask"], tdoc)
            ADCDNetAdapter._model = None

        elif name == "r14b":
            ckpt = MODELS_DIR / "round14b_unet_r34_fixed.pt"
            if not ckpt.is_file():
                print("  [skip] round14b_unet_r34_fixed.pt missing")
                continue
            m = ForensicUNetR34(in_freq_ch=7, pretrained=False).to(dev)
            m.load_state_dict(torch.load(ckpt, map_location=dev))
            m.eval()
            yt, sc = [], []
            for r in rtv1:
                rgb = np.array(Image.open(r["path"]).convert("RGB"))
                s, _ = infer_unet_page(m, rgb, dev)
                sc.append(s); yt.append(int(r["is_forged"]))
            entry["rt_v1"] = _eval_bin(yt, sc)
            entry["tdoc_2_8m_pixel"] = _tdoc_metrics(lambda ip, rgb: infer_unet_page(m, rgb, dev)[1], tdoc)
            del m

        elif name == "rise9":
            RiSEAdapter._model = None
            assert RiSEAdapter.ensure_loaded(device=dev), RiSEAdapter._load_error
            yt, sc = [], []
            for r in rtv1:
                rgb = np.array(Image.open(r["path"]).convert("RGB"))
                res = RiSEAdapter.infer_rgb(rgb, single_resize=True, gh_order=3)
                sc.append(res["top01"]); yt.append(int(r["is_forged"]))
            entry["rt_v1"] = _eval_bin(yt, sc)
            RiSEAdapter._model = None

        entry["elapsed_s"] = round(time.perf_counter() - t0, 1)
        print(f"  [{name}] {json.dumps(entry)}", flush=True)
        _save_res(name, entry)
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
