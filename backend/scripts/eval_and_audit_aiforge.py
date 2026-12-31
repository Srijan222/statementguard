"""Audit AIForge-Doc-v2.0.2 for zero leakage + run true zero-shot baseline benchmarks.

Key scientific safeguards built directly from Scam.AI's v2.0.2 README:
  1. Drops all ``duplicate_of_training_page == true`` test rows (6 rows) -> clean unpaired test!
  2. Audits ``source_mapping.csv`` SROIE IDs against ``Find-It-Again! test 218`` so cross-dataset
     receipt eval stays 100% blind.
  3. Splits ``TrainingSet`` strictly by ``page_group`` into ``train`` (~90%) & ``val`` (~10%)
     for checkpoint selection & calibration (zero test peeking!).
  4. Benchmarks detectors on **three views**:
       - ``rgb``  (raw released lossless PNGs)
       - ``gray`` (3-channel greyscale — defeats the 150-page chroma shortcut!)
       - ``q85``  (JPEG Q85 recompressed — simulates real browser/WhatsApp upload!)
  5. Also records pixel-level localization AUC + top-1% hit rate + forged/bg contrast
     for pixel segmenters (``R14b``, ``R14c``, ``ADCD-Net``).
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from app.pipeline.adcd_adapter import ADCDNetAdapter
from scripts.exp_finetune_r9_r13 import _score_doc, create_r3_arch
from scripts.exp_r13_r14_suite import ForensicUNetR34, infer_unet_page

BACKEND_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = BACKEND_DIR / "benchmarks"
AIF_DIR = BENCH_DIR / "aiforge_doc_v2"
FIA_DIR = BENCH_DIR / "find_it_again"
MODEL_DIR = BACKEND_DIR / "models"
SPLITS_JSON = AIF_DIR / "splits_clean.json"
OUT_JSON = MODEL_DIR / "aiforge_v2_eval.json"


def _to_gray3(rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.stack([g, g, g], axis=2)


def _to_jpeg(rgb: np.ndarray, q: int = 85) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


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


def _ela_score(rgb: np.ndarray) -> float:
    recomp = _to_jpeg(rgb, q=90)
    diff = np.mean(np.abs(rgb.astype(np.float32) - recomp.astype(np.float32)), axis=2)
    h, w = diff.shape
    wh, ww = max(16, int(h * 0.03)), max(32, int(w * 0.08))
    vals = []
    for y in range(0, max(1, h - wh + 1), max(8, wh // 2)):
        for x in range(0, max(1, w - ww + 1), max(16, ww // 2)):
            p = diff[y : y + wh, x : x + ww]
            vals.append(float(np.mean(p) * 0.65 + np.percentile(p, 95) * 0.35))
    if len(vals) < 6:
        return float(np.percentile(diff, 99.5))
    arr = np.array(vals, dtype=np.float32)
    med = float(np.median(arr))
    mad = max(float(np.median(np.abs(arr - med))) * 1.4826, 0.25)
    return float((np.percentile(arr, 99.5) - med) / mad)


def build_and_audit_splits() -> dict:
    """Build deterministic zero-leakage train/val/test splits grouped by page_group."""
    fia_te_ids: set[str] = set()
    ft = FIA_DIR / "train_findit" / "findit2" / "test.txt"
    if ft.is_file():
        with ft.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                fia_te_ids.add(Path((row.get("image") or "").strip()).stem)

    src_map = {}
    with (AIF_DIR / "source_mapping.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            src_map[row["spec_id"]] = row

    train_recs, val_recs, test_recs = [], [], []
    dup_dropped = 0
    sroie_fia_overlap = 0
    grey_auth = 0
    grey_forg = 0

    for line in (AIF_DIR / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sm = src_map[r["spec_id"]]
        split = r["split"]
        forged_rel = sm["forged"]
        auth_rel = sm["authentic"]
        mask_rel = sm["mask"]
        if not ((AIF_DIR / forged_rel).is_file() and (AIF_DIR / auth_rel).is_file() and (AIF_DIR / mask_rel).is_file()):
            continue

        # Audit SROIE overlap against FIA test 218
        is_fia_overlap = False
        if r["source_dataset"] == "sroie":
            sf_stem = Path(sm.get("source_file") or "").stem
            if sf_stem in fia_te_ids:
                sroie_fia_overlap += 1
                is_fia_overlap = True

        rec = {
            "spec_id": r["spec_id"],
            "new_id": r["new_id"],
            "page_group": r["page_group"],
            "source_dataset": r["source_dataset"],
            "doc_type": r["doc_type"],
            "language": r["language"],
            "bbox_xyxy": r["bbox_xyxy"],
            "forged": forged_rel,
            "authentic": auth_rel,
            "mask": mask_rel,
            "sroie_fia_overlap": is_fia_overlap,
        }

        if split == "testing":
            if r.get("duplicate_of_training_page", False):
                dup_dropped += 1
                continue
            test_recs.append(rec)
        else:
            # Exclude overlapping SROIE pages from train so FIA test 218 remains 100% blind!
            if is_fia_overlap:
                continue
            b = int(hashlib.sha1(r["page_group"].encode("utf-8")).hexdigest()[:8], 16) % 10
            if b == 0:
                val_recs.append(rec)
            else:
                train_recs.append(rec)

    # Verify ZERO page_group overlap across train/val/test!
    g_tr = {x["page_group"] for x in train_recs}
    g_va = {x["page_group"] for x in val_recs}
    g_te = {x["page_group"] for x in test_recs}
    assert len(g_tr & g_va) == 0, "train/val page_group leak!"
    assert len(g_tr & g_te) == 0, "train/test page_group leak!"
    assert len(g_va & g_te) == 0, "val/test page_group leak!"

    # Also build a deterministic stratified 150-pair fast-eval subset from TestingSet (covering all 4 sources!)
    rng = np.random.default_rng(20260428)
    by_src: dict[str, list[dict]] = {}
    for rec in test_recs:
        by_src.setdefault(rec["source_dataset"], []).append(rec)
    fast_ids = []
    # Proportional stratified 150 pairs (~300 images)
    quotas = {"wildreceipt": 64, "cord": 48, "xfund": 22, "sroie": 16}
    for src, q in quotas.items():
        pool = by_src.get(src, [])
        if pool:
            idx = rng.choice(len(pool), size=min(q, len(pool)), replace=False)
            fast_ids.extend([pool[int(i)]["spec_id"] for i in idx])

    # Quick chroma audit on fast_ids (counts pure greyscale authentic vs forged)
    fast_set = set(fast_ids)
    for rec in test_recs:
        if rec["spec_id"] in fast_set:
            a = np.array(Image.open(AIF_DIR / rec["authentic"]).convert("RGB"))
            f = np.array(Image.open(AIF_DIR / rec["forged"]).convert("RGB"))
            if np.array_equal(a[:, :, 0], a[:, :, 1]) and np.array_equal(a[:, :, 1], a[:, :, 2]):
                grey_auth += 1
            if np.array_equal(f[:, :, 0], f[:, :, 1]) and np.array_equal(f[:, :, 1], f[:, :, 2]):
                grey_forg += 1

    payload = {
        "stats": {
            "train_pairs": len(train_recs),
            "val_pairs": len(val_recs),
            "test_pairs_clean": len(test_recs),
            "test_fast_pairs": len(fast_ids),
            "test_dups_dropped": dup_dropped,
            "sroie_fia_test_overlaps_excluded_from_train": sroie_fia_overlap,
            "fast_pure_grey_auth": grey_auth,
            "fast_pure_grey_forged": grey_forg,
            "page_group_overlaps": {"tr_va": 0, "tr_te": 0, "va_te": 0},
        },
        "train": train_recs,
        "val": val_recs,
        "test": test_recs,
        "test_fast_ids": fast_ids,
    }
    SPLITS_JSON.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {SPLITS_JSON.name}: {json.dumps(payload['stats'], indent=2)}", flush=True)
    return payload


def _pixel_loc_metrics(pmap: np.ndarray, mask_path: Path) -> tuple[float, float, float]:
    gt = cv2.resize(
        np.array(Image.open(mask_path).convert("L")),
        (pmap.shape[1], pmap.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ) > 127
    if gt.sum() < 5 or gt.sum() == gt.size:
        return 0.5, 0.0, 1.0
    pf, gf = pmap.reshape(-1), gt.reshape(-1).astype(np.uint8)
    ratio = float(pf[gf == 1].mean()) / max(float(pf[gf == 0].mean()), 1e-4)
    hit1 = 1.0 if float(pf[gf == 1].max()) >= float(np.percentile(pf, 99.0)) else 0.0
    if len(pf) > 60000:
        rng = np.random.default_rng(42)
        pos_i = np.where(gf == 1)[0]
        neg_i = rng.choice(np.where(gf == 0)[0], size=min(30000, int((gf == 0).sum())), replace=False)
        idx = np.concatenate([pos_i, neg_i])
        auc = float(roc_auc_score(gf[idx], pf[idx]))
    else:
        auc = float(roc_auc_score(gf, pf))
    return auc, hit1, ratio


def _run_eval(model_name: str, recs: list[dict], dev: str, views: list[str]) -> dict:
    t0 = time.perf_counter()
    res: dict = {"n_pairs": len(recs), "views": {}}

    if model_name == "ela":
        score_fn = lambda rgb: (_ela_score(rgb), None)
        cleanup = lambda: None
    elif model_name == "r3":
        m = create_r3_arch(pretrained=False).to(dev)
        m.load_state_dict(torch.load(MODEL_DIR / "round3_model.pt", map_location=dev))
        m.eval()
        score_fn = lambda rgb: (_score_doc(m, rgb, dev, stride=56, tta=True)["lse_logit"], None)
        cleanup = lambda: None
    elif model_name in ("r14b", "r14c"):
        ck = MODEL_DIR / ("round14b_unet_r34_fixed.pt" if model_name == "r14b" else "round14c_unet_r34_ft.pt")
        m = ForensicUNetR34(in_freq_ch=7, pretrained=False).to(dev)
        m.load_state_dict(torch.load(ck, map_location=dev), strict=True)
        m.eval()
        score_fn = lambda rgb: infer_unet_page(m, rgb, dev)
        cleanup = lambda: None
    elif model_name in ("adcd", "r15"):
        ADCDNetAdapter._model = None
        ADCDNetAdapter._load_error = None
        assert ADCDNetAdapter.ensure_loaded(device=dev, use_r15_ft=(model_name == "r15")), ADCDNetAdapter._load_error
        def _adcd_fn(rgb: np.ndarray):
            o = ADCDNetAdapter.infer_rgb(rgb, tile=512, stride=384)
            return float(o["top01"]), o["mask"]
        score_fn = _adcd_fn
        def cleanup():
            ADCDNetAdapter._model = None
    else:
        raise ValueError(model_name)

    for vw in views:
        yt, sc = [], []
        by_src: dict[str, tuple[list[int], list[float]]] = {}
        pix_aucs, hits, ratios = [], [], []
        for rec in recs:
            src = rec["source_dataset"]
            by_src.setdefault(src, ([], []))
            for is_f, key in ((0, "authentic"), (1, "forged")):
                rgb = np.array(Image.open(AIF_DIR / rec[key]).convert("RGB"))
                if vw == "gray":
                    rgb = _to_gray3(rgb)
                elif vw == "q85":
                    rgb = _to_jpeg(rgb, q=85)
                val, pmap = score_fn(rgb)
                yt.append(is_f)
                sc.append(float(val))
                by_src[src][0].append(is_f)
                by_src[src][1].append(float(val))
                if is_f == 1 and pmap is not None:
                    a, h1, r = _pixel_loc_metrics(pmap, AIF_DIR / rec["mask"])
                    pix_aucs.append(a)
                    hits.append(h1)
                    ratios.append(r)

        vw_entry = _eval_bin(yt, sc)
        vw_entry["by_source"] = {
            s: _eval_bin(ys, ss)["roc_auc"] for s, (ys, ss) in sorted(by_src.items())
        }
        if pix_aucs:
            vw_entry["pixel_loc"] = {
                "mean_pix_auc": round(float(np.mean(pix_aucs)), 4),
                "median_pix_auc": round(float(np.median(pix_aucs)), 4),
                "top1pct_hit": round(float(np.mean(hits)), 4),
                "mean_contrast": round(float(np.mean(ratios)), 3),
            }
        res["views"][vw] = vw_entry
        print(f"  [{model_name} | {vw}] {json.dumps(vw_entry)}", flush=True)

    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    cleanup()
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--models", default="ela,r3,r14b,r14c,adcd,r15")
    ap.add_argument("--views", default="rgb,gray,q85")
    ap.add_argument("--full", action="store_true", help="Eval all 607 clean pairs instead of 150-pair stratified set")
    args = ap.parse_args()

    splits = build_and_audit_splits() if (args.audit_only or not SPLITS_JSON.is_file()) else json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    if args.audit_only:
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.full:
        recs = splits["test"]
    else:
        fset = set(splits["test_fast_ids"])
        recs = [r for r in splits["test"] if r["spec_id"] in fset]
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    cur = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.is_file() else {}
    tag = "full607" if args.full else "fast150"
    cur.setdefault(tag, {})

    print(f"\n=== AIForge-Doc-v2.0.2 Zero-Shot Benchmark ({tag}: {len(recs)} pairs = {len(recs)*2} imgs, dev={dev}) ===", flush=True)
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        cur[tag][m] = _run_eval(m, recs, dev, views)
        OUT_JSON.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name}!", flush=True)


if __name__ == "__main__":
    main()
