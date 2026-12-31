"""R14c — Fine-tune ForensicUNetR34 (10ch, from R14b) on TDoc-2.8M + KORIE + RealText-V1.

Strict ZERO-LEAKAGE splits (all held-out benchmarks stay 100% blind):
  - RT-V2 VAL 87 (selection) & RT-V2 TEST 46 (frozen test) -> EXCLUDED from train
  - TDoc-2.8M first 60 pos (exact eval_heavy_benchmarks.py set) -> EXCLUDED from train
    (next 30 pos carved as internal tdoc_val for model selection; remaining 720 pos + 190 neg train!)
  - RealText-V1 balanced 240 (seed=2026, eval_heavy_benchmarks.py) -> EXCLUDED from train
    (remaining 680 black + 80 white = 760 docs train!)
  - KORIE sha1(parent_id) % 5 == 0 test fold (336 docs) -> EXCLUDED from train
  - FIA test 218 + practice/50 -> NEVER in train (+ 137 T-SROIE overlaps removed)

Saves:
  - backend/models/round14c_unet_r34_ft.pt
  - backend/models/round14c_preds.json
  - updates backend/models/heavy_benchmarks_eval.json under key "r14c"
  - appends round 146 to backend/models/rounds_log.json
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from scripts.eval_heavy_benchmarks import (
    OUT_JSON as HEAVY_JSON,
    _eval_bin,
    _load_rtv1_balanced,
    _load_tdoc_pos,
    _tdoc_metrics,
)
from scripts.exp_r13_r14_suite import (
    KRIYAM_DIR,
    WIN_SIZE,
    ForensicUNetR34,
    MultiCorpusSegDataset,
    _fia_records,
    _load_val_test_docs,
    eval_unet_all,
    infer_unet_page,
    load_doc_protocol_train_safe,
    load_korie_records,
    lovasz_hinge_loss,
    swa_average_states,
)
from scripts.exp_r14b_unet_fixed import _doc_pool_logit
from scripts.exp_rounds import BENCH_DIR, MODEL_DIR, RT_500, RT_1200, RT_BAL, _save_round_log
from scripts.exp_rounds_6_7 import RT_1500B

RTV1_DIR = BENCH_DIR / "realtext_v1"
TDOC_DIR = BENCH_DIR / "tdoc_sample" / "extracted"


def _refinement_loss(
    logits: torch.Tensor,
    aux_logits: torch.Tensor,
    gt_mask: torch.Tensor,
    y_img: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Compound segmentation refinement loss (never zeroes authentic gradients!)."""
    z = logits.float()
    za = aux_logits.float()
    y = gt_mask.float()
    yi = y_img.float()

    # Strong positive weight for surgical ~0.07%-area TDoc edits + crisp boundary focus
    pw = torch.tensor(4.0, device=z.device)
    dil = F.max_pool2d(y, kernel_size=5, stride=1, padding=2)
    ero = -F.max_pool2d(-y, kernel_size=5, stride=1, padding=2)
    edge = (dil - ero).clamp(0.0, 1.0)
    w = 1.0 + 4.0 * edge
    ebce = (F.binary_cross_entropy_with_logits(z, y, pos_weight=pw, reduction="none") * w).sum() / w.sum().clamp(min=1.0)

    ya = F.interpolate(y, size=za.shape[2:], mode="nearest")
    abce = F.binary_cross_entropy_with_logits(za, ya, pos_weight=pw)

    p = torch.sigmoid(z)
    tp = (p * y).sum(dim=(1, 2, 3))
    fp = (p * (1.0 - y)).sum(dim=(1, 2, 3))
    fn = ((1.0 - p) * y).sum(dim=(1, 2, 3))
    has_pos = (y.sum(dim=(1, 2, 3)) > 0).float()
    dice = 1.0 - (2.0 * tp + 1.0) / (2.0 * tp + fp + fn + 1.0)
    dice_pos = (dice * has_pos).sum() / has_pos.sum().clamp(min=1.0)

    zl = F.interpolate(z, size=(128, 128), mode="bilinear", align_corners=False)
    yl = F.interpolate(y, size=(128, 128), mode="nearest")
    lov = lovasz_hinge_loss(zl.squeeze(1), yl.squeeze(1), per_image=True)

    z_doc = _doc_pool_logit(z)
    img_bce = F.binary_cross_entropy_with_logits(z_doc, yi)

    pos = z_doc[yi > 0.5]
    neg = z_doc[yi <= 0.5]
    if len(pos) > 0 and len(neg) > 0:
        auc_l = F.softplus((1.5 - (pos[:, None] - neg[None, :])) / 0.85).mean()
    else:
        auc_l = z_doc.sum() * 0.0

    total = 0.38 * ebce + 0.14 * abce + 0.24 * dice_pos + 0.18 * lov + 0.24 * img_bce + 0.26 * auc_l
    with torch.no_grad():
        pm = float(torch.sigmoid(z).mean().item())
    return total, pm


def _load_rtv1_disjoint_train() -> list[dict]:
    """Load RealText-V1 train split strictly excluding eval_heavy_benchmarks.py's 240 eval images."""
    eval_paths = {r["path"].resolve() for r in _load_rtv1_balanced(120)}
    df = pd.read_parquet(RTV1_DIR / "metadata.parquet")
    tr = df[df["split"] == "train"].copy()
    items = []
    for _, row in tr.iterrows():
        ip = RTV1_DIR / str(row["image_file"])
        if not ip.is_file() or ip.resolve() in eval_paths:
            continue
        is_forged = str(row["type"]).lower() == "black"
        mp = (RTV1_DIR / str(row["mask_file"])) if (bool(row.get("has_mask")) and row.get("mask_file")) else None
        if is_forged and (mp is None or not mp.is_file()):
            continue
        items.append({"path": ip, "mask": mp, "is_forged": is_forged, "dom": "rtv1"})
    return items


def _load_tdoc_splits() -> tuple[list[dict], list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Split TDoc-2.8M (1,000 docs) cleanly:
      - eval_60: exact first 60 positive docs used by eval_heavy_benchmarks.py (BLIND TEST!)
      - val_30:  next 30 positive docs (internal checkpoint selection only!)
      - train:   remaining ~720 positive + ~190 negative docs
    """
    idir = TDOC_DIR / "images"
    mdir = TDOC_DIR / "masks"
    eval_60 = _load_tdoc_pos(60)
    eval_set = {ip.resolve() for ip, _ in eval_60}

    val_30: list[tuple[Path, Path]] = []
    train_items: list[dict] = []
    for ip in sorted(idir.glob("*.png")):
        if ip.resolve() in eval_set:
            continue
        mp = mdir / ip.name
        is_pos = False
        if mp.is_file():
            m = np.array(Image.open(mp).convert("L"))
            is_pos = int((m > 127).sum()) >= 50
        if is_pos and len(val_30) < 30:
            val_30.append((ip, mp))
            continue
        train_items.append({"path": ip, "mask": mp if is_pos else None, "is_forged": is_pos, "dom": "tdoc"})
    return train_items, val_30, eval_60


def _sample_balanced(src: list[dict], n: int, rng: np.random.Generator, pos_frac: float = 0.5) -> list[dict]:
    if not src or n <= 0:
        return []
    pos = [x for x in src if x["is_forged"]]
    neg = [x for x in src if not x["is_forged"]]
    n_pos = int(round(n * pos_frac)) if pos else 0
    out: list[dict] = []
    if pos and n_pos > 0:
        out.extend([pos[int(i)] for i in rng.integers(0, len(pos), size=n_pos)])
    if neg and len(out) < n:
        out.extend([neg[int(i)] for i in rng.integers(0, len(neg), size=n - len(out))])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--crops-per-epoch", type=int, default=1200)
    ap.add_argument("--enc-lr", type=float, default=3.0e-5)
    ap.add_argument("--dec-lr", type=float, default=1.2e-4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"\n=== R14c: Fine-tune ForensicUNetR34 (10ch, from R14b) on TDoc-2.8M + KORIE + RT-V1 "
        f"({args.epochs} ep, {args.crops_per_epoch} crops/ep) ===",
        flush=True,
    )

    # Strict zero-leakage pools
    val_docs, test_docs = _load_val_test_docs()
    exclude_rt = {r["sample_id"] for _, r in val_docs} | {r["sample_id"] for _, r in test_docs}
    seen = set(exclude_rt)
    rt_items = []
    for root in (RT_BAL, RT_500, RT_1200, RT_1500B):
        mp = root / "manifest.jsonl"
        if not mp.is_file():
            continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["sample_id"] not in seen:
                seen.add(r["sample_id"])
                rt_items.append({
                    "path": root / r["image"],
                    "mask": (root / r["mask"]) if r.get("mask") else None,
                    "is_forged": bool(r["is_forged"]),
                    "dom": "rt",
                })

    ko_tr, ko_te = load_korie_records()
    ko_items = [{"path": r["path"], "mask": r["mask"], "is_forged": r["is_forged"], "dom": "korie"} for r in ko_tr]
    fia_tr = _fia_records(("train", "val"))
    fia_items = [{"path": r["path"], "boxes": r["boxes"], "is_forged": r["is_forged"], "dom": "fia"} for r in fia_tr]
    rtm_etc, ts_safe = load_doc_protocol_train_safe()
    rtv1_tr = _load_rtv1_disjoint_train()
    rtv1_eval = _load_rtv1_balanced(120)
    tdoc_tr, tdoc_val, tdoc_eval = _load_tdoc_splits()

    # Double-check zero overlap programmatically!
    assert len({x["path"].resolve() for x in tdoc_tr} & {ip.resolve() for ip, _ in tdoc_eval}) == 0
    assert len({x["path"].resolve() for x in rtv1_tr} & {x["path"].resolve() for x in rtv1_eval}) == 0
    assert len({x["path"].resolve() for x in ko_tr} & {x["path"].resolve() for x in ko_te}) == 0
    print(
        f"Pools (0 leakage verified): TDoc-tr={len(tdoc_tr)} (val={len(tdoc_val)}, te={len(tdoc_eval)}) | "
        f"RT-V1-tr={len(rtv1_tr)} (te={len(rtv1_eval)}) | KORIE-tr={len(ko_items)} (te={len(ko_te)}) | "
        f"RT-V2={len(rt_items)} | FIA-tr={len(fia_items)} | RTM+OSTF+IC13={len(rtm_etc)} | TSROIE-safe={len(ts_safe)}",
        flush=True,
    )

    model = ForensicUNetR34(in_freq_ch=7, pretrained=False).to(device)
    base_ckpt = MODEL_DIR / "round14b_unet_r34_fixed.pt"
    assert base_ckpt.is_file(), f"Missing base checkpoint: {base_ckpt}"
    model.load_state_dict(torch.load(base_ckpt, map_location=device), strict=True)
    print(f"Loaded starting checkpoint: {base_ckpt.name}", flush=True)

    # Differential LR: gentle on pretrained ResNet34 RGB encoder, higher on freq encoder + UNet decoder
    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(("stem.", "enc1.", "enc2.", "enc3.", "enc4.")):
            enc_params.append(p)
        else:
            dec_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.enc_lr},
            {"params": dec_params, "lr": args.dec_lr},
        ],
        weight_decay=2e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-6)
    rng = np.random.default_rng(2026143)

    best_sel = -1.0
    best_state = None
    swa_states = []
    hist = []

    for ep in range(1, args.epochs + 1):
        n = args.crops_per_epoch
        pool = []
        pool.extend(_sample_balanced(tdoc_tr, int(n * 0.26), rng, pos_frac=0.65))   # heavy TDoc surgical edits!
        pool.extend(_sample_balanced(ko_items, int(n * 0.20), rng, pos_frac=0.45))  # thermal receipts
        pool.extend(_sample_balanced(rtv1_tr, int(n * 0.16), rng, pos_frac=0.55))   # Chinese docs
        pool.extend(_sample_balanced(rt_items, int(n * 0.20), rng, pos_frac=0.40))  # preserve RT-V2 sharpness
        pool.extend(_sample_balanced(fia_items, int(n * 0.08), rng, pos_frac=0.45)) # crumpled receipt boxes
        if rtm_etc:
            pool.extend([rtm_etc[int(i)] for i in rng.integers(0, len(rtm_etc), size=int(n * 0.06))])
        if ts_safe:
            pool.extend([ts_safe[int(i)] for i in rng.integers(0, len(ts_safe), size=int(n * 0.04))])
        rng.shuffle(pool)

        # Keep num_workers=0 (zero extra RAM commit) + micro-batch 4 x accum 2 (fits inside ~2.2 GB VRAM!)
        dl = DataLoader(
            MultiCorpusSegDataset(pool, win=WIN_SIZE, augment=True, seed=ep * 1337),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )
        model.train()
        tot_l, tot_p = 0.0, 0.0
        opt.zero_grad(set_to_none=True)
        for b_idx, (bx, by, yi) in enumerate(dl, 1):
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            yi = yi.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                lg, aux = model(bx)
                loss, pm = _refinement_loss(lg, aux, by, yi)
            (loss / args.grad_accum).backward()
            if b_idx % args.grad_accum == 0 or b_idx == len(dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot_l += float(loss.item())
            tot_p += pm
            if b_idx % 50 == 0 or b_idx == len(dl):
                print(
                    f"    ep{ep} batch {b_idx}/{len(dl)} loss={tot_l/b_idx:.4f} p={tot_p/b_idx:.4f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
        sched.step()
        avg_l = tot_l / max(len(dl), 1)
        avg_p = tot_p / max(len(dl), 1)
        print(
            f"  [R14c ep {ep}/{args.epochs}] loss={avg_l:.4f} mean_p={avg_p:.4f} "
            f"lr_dec={sched.get_last_lr()[1]:.2e} ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )

        # Evaluate strictly on INTERNAL validation sets (RT-VAL 87 + TDoc val 30 — zero test peeking!)
        if ep in (2, 4, args.epochs):
            ev_v = eval_unet_all(model, device, f"R14c-ep{ep}", full=False)
            rt_v = ev_v["rt_val"]["roc_auc"] or 0.0
            td_v_m = _tdoc_metrics(lambda ip, rgb: infer_unet_page(model, rgb, device)[1], tdoc_val)
            td_v = td_v_m["mean_pixel_roc_auc"] or 0.0
            sel_score = 0.55 * rt_v + 0.45 * td_v
            print(
                f"  [R14c-ep{ep}] tdoc_val(30) mean_pix={td_v:.4f} med_pix={td_v_m['median_pixel_roc_auc']} "
                f"top1%={td_v_m['top1pct_localization_hit_rate']} | sel={sel_score:.4f}",
                flush=True,
            )
            hist.append({
                "ep": ep,
                "loss": round(avg_l, 4),
                "mean_p": round(avg_p, 4),
                "rt_val_auc": rt_v,
                "tdoc_val_mean_pix": td_v,
                "tdoc_val_med_pix": td_v_m["median_pixel_roc_auc"],
                "sel_score": round(sel_score, 4),
            })
            if ep >= args.epochs - 4:
                swa_states.append({k: v.cpu().clone() for k, v in model.state_dict().items()})
            if sel_score > best_sel:
                best_sel = sel_score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    chosen = best_state
    chosen_tag = "best_ep"
    if len(swa_states) >= 2:
        sw = swa_average_states(swa_states)
        model.load_state_dict(sw)
        ev_sw = eval_unet_all(model, device, "R14c-SWA", full=False)
        td_sw = _tdoc_metrics(lambda ip, rgb: infer_unet_page(model, rgb, device)[1], tdoc_val)
        sw_sel = 0.55 * (ev_sw["rt_val"]["roc_auc"] or 0.0) + 0.45 * (td_sw["mean_pixel_roc_auc"] or 0.0)
        print(f"  [R14c-SWA] tdoc_val(30) mean_pix={td_sw['mean_pixel_roc_auc']} | sel={sw_sel:.4f} (vs best={best_sel:.4f})", flush=True)
        if sw_sel >= best_sel:
            chosen = sw
            chosen_tag = "SWA"

    ckpt = MODEL_DIR / "round14c_unet_r34_ft.pt"
    torch.save(chosen, ckpt)
    model.load_state_dict(chosen)

    # === Full strictly-blind held-out evaluation ===
    final_ev = eval_unet_all(model, device, f"R14c-FINAL({chosen_tag})", full=True)

    # Held-out RealText-V1 240 + TDoc-2.8M 60 (exact same sets as eval_heavy_benchmarks.py!)
    yt_rv1, sc_rv1 = [], []
    for r in rtv1_eval:
        rgb = np.array(Image.open(r["path"]).convert("RGB"))
        s, _ = infer_unet_page(model, rgb, device)
        yt_rv1.append(int(r["is_forged"]))
        sc_rv1.append(s)
    rv1_res = _eval_bin(yt_rv1, sc_rv1)
    td_res = _tdoc_metrics(lambda ip, rgb: infer_unet_page(model, rgb, device)[1], tdoc_eval)

    # Save heavy benchmark entry cleanly
    heavy_cur = json.loads(HEAVY_JSON.read_text(encoding="utf-8")) if HEAVY_JSON.is_file() else {}
    heavy_cur["r14c"] = {
        "rt_v1": rv1_res,
        "tdoc_2_8m_pixel": td_res,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "chosen": chosen_tag,
    }
    HEAVY_JSON.write_text(json.dumps(heavy_cur, indent=2), encoding="utf-8")

    (MODEL_DIR / "round14c_preds.json").write_text(
        json.dumps({
            "val_scores": final_ev.pop("rt_val_scores", []),
            "test_scores": final_ev.pop("rt_test_scores", []),
            "practice_scores": final_ev.pop("practice_scores", []),
            "fia_scores": final_ev.pop("fia_scores", []),
            "korie_scores": final_ev.pop("korie_scores", []),
            "korie_y": final_ev.pop("korie_y", []),
            "rtv1_scores": [round(x, 5) for x in sc_rv1],
            "rtv1_y": yt_rv1,
        }),
        encoding="utf-8",
    )
    final_ev["rt_v1_240"] = rv1_res
    final_ev["tdoc_2_8m_60"] = td_res
    _save_round_log({
        "round": 146,
        "name": f"R14c — ForensicUNetR34 (10ch) FT on TDoc-2.8M + KORIE + RT-V1 ({chosen_tag})",
        "formula": "From R14b | enc 3e-5 / dec 1.2e-4 | EdgeBCE(pw=4)+Dice+Lovasz128+DocSoftAUC+ImgBCE | SWA",
        "backbone": "resnet34-unet",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": hist,
        "metrics": final_ev,
    })

    print(f"\n=== R14c HEAVY EVAL ===\n  RT-V1(240): {rv1_res}\n  TDoc-2.8M(60): {td_res}", flush=True)
    print(f"=== R14c COMPLETE in {time.perf_counter()-t0:.1f}s -> saved {ckpt.name} ===", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
